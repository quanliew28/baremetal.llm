//! AArch64 NEON / FEAT_DotProd / FEAT_FP16 kernels.
//!
//! Every function here is `unsafe` and carries the relevant
//! `#[target_feature(enable = ...)]`. The safe `Backend` methods in `lib.rs`
//! are the only callers and gate each call on the runtime `CpuFeatures`
//! flags; see the crate-level safety argument.
//!
//! Blocks are read directly from the GGML byte layout (zero-copy): `Q8_0` is
//! `f16 d + i8[32]` (34 bytes) and `Q4_0` is `f16 d + u8[16]` (18 bytes, low
//! nibble first half, high nibble second half).

use compute::f16::{f16_to_f32, f32_to_f16};
use compute::{WeightMatrix, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K};
use core::arch::aarch64::*;
use core::arch::asm;
use core::mem::MaybeUninit;
use core::ops::Range;

use backend_scalar::{expf, sqrtf};

// ---------------------------------------------------------------- helpers

// Vector loads/stores as explicit LD1/ST1. With `+strict-align` (the
// bare-metal `aarch64-unknown-none` target, needed because boot code runs
// with the MMU off) LLVM splits `vld1q_*`/`vst1q_*` it cannot prove aligned
// into byte loads and ORs - ~2.8x slower matvec. LD1/ST1 only require
// element alignment, which every caller provides; the engine runs with the
// MMU on (Normal memory), where these accesses are architecturally fine.

#[inline(always)]
pub(crate) unsafe fn ld_u8x16(p: *const u8) -> uint8x16_t {
    let r: uint8x16_t;
    // SAFETY: caller guarantees 16 readable bytes at `p`.
    unsafe {
        asm!("ld1 {{{0:v}.16b}}, [{1}]", out(vreg) r, in(reg) p,
             options(pure, readonly, nostack, preserves_flags))
    };
    r
}

#[inline(always)]
pub(crate) unsafe fn ld_s8x16(p: *const i8) -> int8x16_t {
    // SAFETY: as `ld_u8x16`.
    unsafe { vreinterpretq_s8_u8(ld_u8x16(p.cast::<u8>())) }
}

/// # Safety
/// `p` must be valid for 8 readable bytes. Byte elements: no alignment.
#[inline(always)]
pub(crate) unsafe fn ld_u8x8(p: *const u8) -> uint8x8_t {
    let r: uint8x8_t;
    // SAFETY: caller guarantees 8 readable bytes at `p`.
    unsafe {
        asm!("ld1 {{{0:v}.8b}}, [{1}]", out(vreg) r, in(reg) p,
             options(pure, readonly, nostack, preserves_flags))
    };
    r
}

/// The two bytes at `p` as one little-endian `u16`, loaded at once.
///
/// # Safety
/// `p` must be valid for 2 readable bytes of Normal memory (SCTLR.A clear, so
/// any alignment).
#[inline(always)]
pub(crate) unsafe fn ld_u16(p: *const u8) -> u16 {
    let bits: u32;
    // SAFETY: caller guarantees 2 readable bytes at `p`; LDRH of Normal
    // memory needs no alignment with the MMU on.
    unsafe {
        asm!("ldrh {w:w}, [{p}]", w = out(reg) bits, p = in(reg) p,
             options(pure, readonly, nostack, preserves_flags))
    };
    bits as u16
}

/// # Safety
/// `p` must be valid for 4 readable, aligned `f32`.
#[inline(always)]
pub(crate) unsafe fn ld_f32x4(p: *const f32) -> float32x4_t {
    let r: float32x4_t;
    // SAFETY: caller guarantees 4 readable, f32-aligned values at `p`.
    unsafe {
        asm!("ld1 {{{0:v}.4s}}, [{1}]", out(vreg) r, in(reg) p,
             options(pure, readonly, nostack, preserves_flags))
    };
    r
}

#[inline(always)]
unsafe fn ld_u16x4(p: *const u16) -> uint16x4_t {
    let r: uint16x4_t;
    // SAFETY: caller guarantees 4 readable, u16-aligned values at `p`.
    unsafe {
        asm!("ld1 {{{0:v}.4h}}, [{1}]", out(vreg) r, in(reg) p,
             options(pure, readonly, nostack, preserves_flags))
    };
    r
}

#[inline(always)]
pub(crate) unsafe fn st_f32x4(p: *mut f32, v: float32x4_t) {
    // SAFETY: caller guarantees 4 writable, f32-aligned values at `p`.
    unsafe {
        asm!("st1 {{{0:v}.4s}}, [{1}]", in(vreg) v, in(reg) p,
             options(nostack, preserves_flags))
    };
}

#[inline(always)]
pub(crate) unsafe fn st_s8x16(p: *mut i8, v: int8x16_t) {
    // SAFETY: caller guarantees 16 writable bytes at `p`.
    unsafe {
        asm!("st1 {{{0:v}.16b}}, [{1}]", in(vreg) v, in(reg) p,
             options(nostack, preserves_flags))
    };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f32x4(p: *const f32) -> float32x4_t {
    // SAFETY: the caller guarantees 16 readable bytes (4 f32) at `p`, with
    // f32 alignment (all callers load from `&[f32]` or a stack array).
    unsafe { ld_f32x4(p) }
}

/// Unaligned little-endian f32x4 load from a byte stream.
///
/// # Safety
/// `p` must be valid for 16 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f32_bytes(p: *const u8) -> float32x4_t {
    // SAFETY: `vld1q_u8` requires 1-byte alignment and `p` has 16 bytes.
    unsafe { vreinterpretq_f32_u8(ld_u8x16(p)) }
}

/// Read the `f16` scale in bytes 0..2 of a block.
///
/// # Safety
/// `p` must be valid for 2 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_scale(p: *const u8) -> f32 {
    let out: f32;
    // SAFETY: the caller guarantees two readable bytes at `p`. One 16-bit FP
    // load (any alignment: inference runs with the MMU on, Normal memory and
    // SCTLR.A clear; under `+strict-align` the compiler would otherwise split
    // it into two byte loads), then FCVT half -> single (exact, identical to
    // the software `f16_to_f32`). Little-endian, as the block format.
    unsafe {
        asm!(
            "ldr {t:h}, [{p}]",
            "fcvt {o:s}, {t:h}",
            p = in(reg) p,
            t = out(vreg) _,
            o = out(vreg) out,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    out
}

/// `acc + Σ x[i]·y[i]` per 4-byte group (i8 × i8 -> i32), i.e. `SDOT`.
///
/// The `vdotq_s32` intrinsic is unstable on stable Rust 1.94
/// (`stdarch_neon_dotprod`, rust-lang/rust#117224), so the one instruction is
/// emitted directly with the same operand constraints.
///
/// # Safety
/// Requires `neon` + `dotprod` on the calling core.
#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn sdot(acc: int32x4_t, x: int8x16_t, y: int8x16_t) -> int32x4_t {
    let mut r = acc;
    // SAFETY: register-only instruction; `dotprod` is enabled for this
    // function, so the running core is known to implement it. There is no
    // memory or stack access.
    unsafe {
        asm!(
            "sdot {r:v}.4s, {x:v}.16b, {y:v}.16b",
            r = inout(vreg) r,
            x = in(vreg) x,
            y = in(vreg) y,
            options(pure, nomem, nostack),
        );
    }
    r
}

/// [`sdot`] without `FEAT_DotProd`: the sixteen i8 x i8 products fit `i16`
/// (`-128 * -128 = 16384`) and are only ever added after widening to `i32`.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_neon(acc: int32x4_t, x: int8x16_t, y: int8x16_t) -> int32x4_t {
    let lo = vpaddlq_s16(vmull_s8(vget_low_s8(x), vget_low_s8(y)));
    let hi = vpaddlq_s16(vmull_high_s8(x, y));
    vaddq_s32(acc, vpaddq_s32(lo, hi))
}

/// Four `f16` values (as bits) widened exactly to f32.
///
/// # Safety
/// Requires `neon`.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_f16x4(h: [u16; 4]) -> float32x4_t {
    let p = h.as_ptr();
    // SAFETY: `h` holds four halves.
    unsafe { load_scales4(p.cast(), p.add(1).cast(), p.add(2).cast(), p.add(3).cast()) }
}

/// Row/token tiling for the `$kernel::<R, N>` functions: four rows (then
/// single rows) by four tokens (then two, then one). Writes
/// `out[t * rows.len() + i]`.
///
/// Must expand inside an `unsafe fn` whose contract validates the shapes.
macro_rules! drive {
    ($kernel:ident, $w:ident, $xq:ident, $nb:ident, $tokens:ident, $rows:ident, $out:ident) => {{
        let row_count = $rows.len();
        let qrow = $nb * compute::Q8_K_BLOCK_BYTES;
        assert_eq!($xq.len(), $tokens * qrow);
        assert_eq!($out.len(), $tokens * row_count);
        macro_rules! pass {
            ($r:literal, $n:literal, $i:ident, $t:ident) => {{
                let rp: [*const u8; $r] =
                    core::array::from_fn(|k| $w.row($rows.start + $i + k).as_ptr());
                let xp: [*const u8; $n] =
                    core::array::from_fn(|k| $xq[($t + k) * qrow..($t + k + 1) * qrow].as_ptr());
                // SAFETY: every row pointer covers one whole weight row and
                // every token pointer one whole Q8_K row.
                let f = unsafe { $kernel::<$r, $n>(rp, xp, $nb) };
                for n in 0..$n {
                    for r in 0..$r {
                        $out[($t + n) * row_count + $i + r] = f[n][r];
                    }
                }
            }};
        }
        macro_rules! all_rows {
            ($n:literal, $t:ident) => {{
                let mut i = 0;
                while i + 4 <= row_count {
                    pass!(4, $n, i, $t);
                    i += 4;
                }
                while i < row_count {
                    pass!(1, $n, i, $t);
                    i += 1;
                }
            }};
        }
        let mut t = 0;
        while t + 4 <= $tokens {
            all_rows!(4, t);
            t += 4;
        }
        if t + 2 <= $tokens {
            all_rows!(2, t);
            t += 2;
        }
        if t < $tokens {
            all_rows!(1, t);
        }
    }};
}
pub(crate) use drive;

/// Exact i32 sum of one 32-element i8 pair using SDOT.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn block_sum_sdot(w0: int8x16_t, w1: int8x16_t, x0: int8x16_t, x1: int8x16_t) -> i32 {
    // SAFETY: register-only SDOT on the already-loaded halves of a block.
    unsafe {
        let acc = sdot(vdupq_n_s32(0), w0, x0);
        let acc = sdot(acc, w1, x1);
        vaddvq_s32(acc)
    }
}

/// Four `f16` block scales (two bytes each at `p0..p3`) widened to f32
/// lanes `[d0, d1, d2, d3]`: four lane loads + one FCVTL instead of four
/// scalar FCVTs and three lane inserts. Each half -> single conversion is
/// exact, so the lanes equal [`load_scale`] of each pointer.
///
/// # Safety
/// Requires `neon`; each pointer must be valid for 2 readable bytes. Same
/// alignment assumption as [`load_scale`] (16-bit element loads at any
/// address: Normal memory, SCTLR.A clear).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_scales4(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: the caller guarantees two readable bytes at each pointer;
    // `t` is a scratch vector register fully defined by the four lane loads
    // before FCVTL reads its low 64 bits.
    unsafe {
        asm!(
            "ld1 {{{t:v}.h}}[0], [{p0}]",
            "ld1 {{{t:v}.h}}[1], [{p1}]",
            "ld1 {{{t:v}.h}}[2], [{p2}]",
            "ld1 {{{t:v}.h}}[3], [{p3}]",
            "fcvtl {o:v}.4s, {t:v}.4h",
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            p2 = in(reg) p2,
            p3 = in(reg) p3,
            t = out(vreg) _,
            o = out(vreg) out,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    out
}

/// Q4_0 block quants pre-scaled by 16 as signed bytes: with
/// `s = raw ^ 0x88`, each nibble `n` becomes `n ^ 8`, the 4-bit two's
/// complement of `n - 8`, so `s << 4` holds `16 * (lo - 8)` and
/// `s & 0xF0` holds `16 * (hi - 8)` exactly (both fit in i8). SDOT sums of
/// these are exactly `16 *` the [`unpack_q4_0`] sums (|sum| <= 2^19, no
/// overflow), and [`scaled16_to_f32`] removes the factor exactly.
///
/// # Safety
/// Requires `neon`; `qp` must be valid for 16 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q4_0_x16(qp: *const u8) -> (int8x16_t, int8x16_t) {
    // SAFETY: `qp` points at the 16 packed bytes of a block.
    let raw = unsafe { ld_u8x16(qp) };
    let s = veorq_u8(raw, vdupq_n_u8(0x88));
    let lo = vreinterpretq_s8_u8(vshlq_n_u8::<4>(s));
    let hi = vreinterpretq_s8_u8(vandq_u8(s, vdupq_n_u8(0xF0)));
    (lo, hi)
}

/// `float(sums16 / 16)` exactly: SCVTF with 4 fractional bits. `sums16` is
/// a multiple of 16 below 2^24 in magnitude, so the result equals
/// `vcvtq_f32_s32(sums16 / 16)` bit for bit.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn scaled16_to_f32(sums16: int32x4_t) -> float32x4_t {
    vcvtq_n_f32_s32::<4>(sums16)
}

/// Exact per-row i32 sums of one block for four weight rows against the same
/// activation block, as lanes `[r0, r1, r2, r3]` (SDOT + two pairwise adds
/// instead of four horizontal reductions).
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn quad_sum_sdot(w: [(int8x16_t, int8x16_t); 4], x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    // SAFETY: register-only SDOT.
    unsafe {
        let z = vdupq_n_s32(0);
        let p0 = sdot(sdot(z, w[0].0, x0), w[0].1, x1);
        let p1 = sdot(sdot(z, w[1].0, x0), w[1].1, x1);
        let p2 = sdot(sdot(z, w[2].0, x0), w[2].1, x1);
        let p3 = sdot(sdot(z, w[3].0, x0), w[3].1, x1);
        vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3))
    }
}

/// [`quad_sum_sdot`] of signed bytes without `FEAT_DotProd`, exact for every
/// byte value: SADDLP / SADALP widen each product pair to i32 at once.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn quad_sum_neon(w: [(int8x16_t, int8x16_t); 4], x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    let row = |(a, b): (int8x16_t, int8x16_t)| {
        let s = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(x0)));
        let s = vpadalq_s16(s, vmull_high_s8(a, x0));
        let s = vpadalq_s16(s, vmull_s8(vget_low_s8(b), vget_low_s8(x1)));
        vpadalq_s16(s, vmull_high_s8(b, x1))
    };
    let (p0, p1, p2, p3) = (row(w[0]), row(w[1]), row(w[2]), row(w[3]));
    vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3))
}

/// [`quad_sum_neon`] for weights in `-8..=7` (Q4_0). A product is at most
/// `8 * 128 = 1024` in magnitude and an i16 lane adds up 16 of them before
/// SADDLP widens it (4 by multiply-add, then two pairwise adds), so 16384 at
/// most: exact for every activation byte, in half the steps.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn quad_sum4_neon(
    w: [(int8x16_t, int8x16_t); 4],
    x0: int8x16_t,
    x1: int8x16_t,
) -> int32x4_t {
    let row = |(a, b): (int8x16_t, int8x16_t)| {
        let s = vmull_s8(vget_low_s8(a), vget_low_s8(x0));
        let s = vmlal_high_s8(s, a, x0);
        let s = vmlal_s8(s, vget_low_s8(b), vget_low_s8(x1));
        vmlal_high_s8(s, b, x1)
    };
    let (p0, p1, p2, p3) = (row(w[0]), row(w[1]), row(w[2]), row(w[3]));
    vpaddlq_s16(vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3)))
}

/// `acc + f32(sums) * (d * dx)` lane-wise, with the same per-lane
/// operations and rounding as the scalar `acc += (isum as f32) * (dw * dx)`
/// (separate multiply and add, no FMA).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn scale_acc(acc: float32x4_t, sums: int32x4_t, d: float32x4_t, dx: f32) -> float32x4_t {
    let dv = vmulq_n_f32(d, dx);
    vaddq_f32(acc, vmulq_f32(vcvtq_f32_s32(sums), dv))
}

/// `[d0, d1, d2, d3]` built in registers (lane inserts). Going through a
/// stack array and an LD1 forced four narrow stores followed by a wide
/// reload on every use, which cannot be store-forwarded and stalled the
/// quantized kernels' inner loops.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn f32x4_from(d0: f32, d1: f32, d2: f32, d3: f32) -> float32x4_t {
    let v = vdupq_n_f32(d0);
    let v = vsetq_lane_f32::<1>(d1, v);
    let v = vsetq_lane_f32::<2>(d2, v);
    vsetq_lane_f32::<3>(d3, v)
}

/// Exact i32 sum of one 32-element i8 pair by widening multiplies (no
/// `FEAT_DotProd`). Products fit in i16 (`-128 * -128 = 16384`); they are
/// widened to i32 before summation, so only the final lane sum can exceed
/// i16 and it stays within i32 (32 * 16384 = 524288).
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn block_sum_neon(w0: int8x16_t, w1: int8x16_t, x0: int8x16_t, x1: int8x16_t) -> i32 {
    let p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    let p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    let p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    let p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
    let a0 = vaddq_s32(vmovl_s16(vget_low_s16(p0)), vmovl_s16(vget_high_s16(p0)));
    let a1 = vaddq_s32(vmovl_s16(vget_low_s16(p1)), vmovl_s16(vget_high_s16(p1)));
    let a2 = vaddq_s32(vmovl_s16(vget_low_s16(p2)), vmovl_s16(vget_high_s16(p2)));
    let a3 = vaddq_s32(vmovl_s16(vget_low_s16(p3)), vmovl_s16(vget_high_s16(p3)));
    vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)))
}

/// Unpack the 16 packed bytes of a Q4_0 block into two signed i8x16 vectors,
/// elements `0..16` (low nibbles - 8) and `16..32` (high nibbles - 8).
///
/// # Safety
/// `qp` must be valid for 16 readable bytes and `neon` must be available.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q4_0(qp: *const u8) -> (int8x16_t, int8x16_t) {
    // SAFETY: `qp` points at the 16 packed bytes of a block.
    let raw = unsafe { ld_u8x16(qp) };
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let lo = vreinterpretq_s8_u8(vandq_u8(raw, mask));
    let hi = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
    (vsubq_s8(lo, eight), vsubq_s8(hi, eight))
}

#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_s8x16(p: *const u8) -> int8x16_t {
    // SAFETY: 1-byte alignment is sufficient for `vld1q_s8`; caller bounds
    // the 16-byte read.
    unsafe { ld_s8x16(p.cast::<i8>()) }
}

// ---------------------------------------------------------------- matvec

/// F32 GEMV with NEON FMA, four independent accumulators per row.
///
/// # Safety
/// Requires `neon`; `w` has shape `rows × cols`, `x.len() == cols`. The
/// caller validated `out.len() == rows.len()` and `rows.end <= w.rows()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_f32(
    w: &WeightMatrix<'_>,
    x: &[f32],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let xp = x.as_ptr();
    for (idx, o) in out.iter_mut().enumerate() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 16 <= cols {
            // SAFETY: c + 16 <= cols, so both slices have 16 f32 readable at
            // offset c (`row` is cols * 4 bytes of little-endian f32).
            unsafe {
                let x0 = load_f32x4(xp.add(c));
                let x1 = load_f32x4(xp.add(c + 4));
                let x2 = load_f32x4(xp.add(c + 8));
                let x3 = load_f32x4(xp.add(c + 12));
                a0 = vfmaq_f32(a0, load_f32_bytes(rp.add(c * 4)), x0);
                a1 = vfmaq_f32(a1, load_f32_bytes(rp.add((c + 4) * 4)), x1);
                a2 = vfmaq_f32(a2, load_f32_bytes(rp.add((c + 8) * 4)), x2);
                a3 = vfmaq_f32(a3, load_f32_bytes(rp.add((c + 12) * 4)), x3);
            }
            c += 16;
        }
        while c + 4 <= cols {
            // SAFETY: c + 4 <= cols.
            unsafe {
                let xv = load_f32x4(xp.add(c));
                a0 = vfmaq_f32(a0, load_f32_bytes(rp.add(c * 4)), xv);
            }
            c += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        while c < cols {
            // SAFETY: c < cols and `row` holds `cols` f32 values.
            sum += unsafe { load_f32_le(row.as_ptr().add(c * 4)) } * x[c];
            c += 1;
        }
        *o = sum;
    }
}

/// F16 GEMV with NEON FMA; weights are widened by software `f16_to_f32`
/// (used when NEON is present but `FEAT_FP16` is not).
///
/// # Safety
/// Requires `neon`; shapes as for [`matvec_f32`].
#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_f16_neon(
    w: &WeightMatrix<'_>,
    x: &[f32],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let xp = x.as_ptr();
    for (idx, o) in out.iter_mut().enumerate() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= cols {
            let mut tmp = [0f32; 8];
            for (j, t) in tmp.iter_mut().enumerate() {
                let off = (c + j) * 2;
                // SAFETY: c + 8 <= cols, so off + 2 <= cols * 2 == row.len().
                let bits = unsafe { ld_u16(rp.add(off)) };
                *t = f16_to_f32(bits);
            }
            // SAFETY: `tmp` is 8 f32; c + 8 <= cols and x has cols f32.
            unsafe {
                let w0 = load_f32x4(tmp.as_ptr());
                let w1 = load_f32x4(tmp.as_ptr().add(4));
                acc0 = vfmaq_f32(acc0, w0, load_f32x4(xp.add(c)));
                acc1 = vfmaq_f32(acc1, w1, load_f32x4(xp.add(c + 4)));
            }
            c += 8;
        }
        while c + 4 <= cols {
            let mut tmp = [0f32; 4];
            for (j, t) in tmp.iter_mut().enumerate() {
                let off = (c + j) * 2;
                // SAFETY: off + 2 <= cols * 2.
                let bits = unsafe { ld_u16(rp.add(off)) };
                *t = f16_to_f32(bits);
            }
            // SAFETY: `tmp` has 4 f32; c + 4 <= cols.
            unsafe {
                acc0 = vfmaq_f32(acc0, load_f32x4(tmp.as_ptr()), load_f32x4(xp.add(c)));
            }
            c += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while c < cols {
            let off = c * 2;
            // SAFETY: off + 2 <= cols * 2 == row.len().
            let bits = unsafe { ld_u16(rp.add(off)) };
            sum += f16_to_f32(bits) * x[c];
            c += 1;
        }
        *o = sum;
    }
}

/// F16 GEMV with hardware half->single conversion (`FCVTL`/`FCVTL2`) and
/// NEON FMA. Selected only when `CpuFeatures::fp16` is set.
///
/// # Safety
/// Requires `neon` + `fp16`; shapes as for [`matvec_f32`].
#[target_feature(enable = "neon,fp16")]
pub(crate) unsafe fn matvec_f16_fp16(
    w: &WeightMatrix<'_>,
    x: &[f32],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let xp = x.as_ptr();
    for (idx, o) in out.iter_mut().enumerate() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c + 8 <= cols {
            // SAFETY: c + 8 <= cols, so the row has 8 halfs (16 bytes) at
            // byte offset c*2; x has 8 f32 at c.
            unsafe {
                let raw = ld_u8x16(rp.add(c * 2));
                let h = vreinterpretq_f16_u8(raw);
                let lo = vcvt_f32_f16(vget_low_f16(h));
                let hi = vcvt_high_f32_f16(h);
                acc0 = vfmaq_f32(acc0, lo, load_f32x4(xp.add(c)));
                acc1 = vfmaq_f32(acc1, hi, load_f32x4(xp.add(c + 4)));
            }
            c += 8;
        }
        while c + 4 <= cols {
            // SAFETY: c + 4 <= cols; 8 bytes of halfs and 4 f32 readable.
            unsafe {
                // Read four halfs (64-bit vector) and widen to f32x4.
                let raw = ld_u16x4(rp.add(c * 2).cast::<u16>());
                let h4 = vcvt_f32_f16(vreinterpret_f16_u16(raw));
                acc0 = vfmaq_f32(acc0, h4, load_f32x4(xp.add(c)));
            }
            c += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while c < cols {
            let off = c * 2;
            // SAFETY: off + 2 <= cols * 2 == row.len().
            let bits = unsafe { ld_u16(rp.add(off)) };
            sum += f16_to_f32(bits) * x[c];
            c += 1;
        }
        *o = sum;
    }
}

/// Q8_0 weight × Q8_0 activation GEMV with SDOT, four rows at a time to reuse
/// the activation block loads. Each block's integer dot is an exact i32 and
/// the block scale multiply matches the scalar expression.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` rows are `cols / 32 * 34` bytes, `xq.len()
/// == cols / 32 * 34`, `out.len() == rows.len()`, `rows.end <= w.rows()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q8_0_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK;
    let xp = xq.as_ptr();
    let mut idx = 0usize;
    while idx + 4 <= out.len() {
        let r0 = w.row(rows.start + idx);
        let r1 = w.row(rows.start + idx + 1);
        let r2 = w.row(rows.start + idx + 2);
        let r3 = w.row(rows.start + idx + 3);
        let (p0, p1, p2, p3) = (r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr());
        let mut s = [0f32; 4];
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            // SAFETY: `xq` is `nb * 34` bytes and each row was checked by
            // `WeightMatrix` to be `nb * 34` bytes; all block offsets are
            // inside those slices.
            unsafe {
                let xb = xp.add(xo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let dx = load_scale(xb);
                let rp = [p0, p1, p2, p3];
                for (lane, rptr) in rp.iter().enumerate() {
                    let wb = rptr.add(xo);
                    let w0 = load_s8x16(wb.add(2));
                    let w1 = load_s8x16(wb.add(18));
                    let dw = load_scale(wb);
                    let isum = block_sum_sdot(w0, w1, x0, x1);
                    s[lane] += (isum as f32) * (dw * dx);
                }
            }
        }
        out[idx..idx + 4].copy_from_slice(&s);
        idx += 4;
    }
    while idx < out.len() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut s = 0f32;
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the `nb * 34` byte slices.
            unsafe {
                let xb = xp.add(xo);
                let wb = rp.add(xo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let w0 = load_s8x16(wb.add(2));
                let w1 = load_s8x16(wb.add(18));
                let isum = block_sum_sdot(w0, w1, x0, x1);
                s += (isum as f32) * (load_scale(wb) * load_scale(xb));
            }
        }
        out[idx] = s;
        idx += 1;
    }
}

/// Q4_0 weight × Q8_0 activation GEMV with SDOT.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` rows are `cols / 32 * 18` bytes, `xq.len()
/// == cols / 32 * 34`, `out.len() == rows.len()`, `rows.end <= w.rows()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q4_0_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK;
    let xp = xq.as_ptr();
    let mut idx = 0usize;
    while idx + 4 <= out.len() {
        let r0 = w.row(rows.start + idx);
        let r1 = w.row(rows.start + idx + 1);
        let r2 = w.row(rows.start + idx + 2);
        let r3 = w.row(rows.start + idx + 3);
        let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            let wo = b * Q4_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the validated slices.
            unsafe {
                let xb = xp.add(xo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let dx = load_scale(xb);
                let wq = [
                    unpack_q4_0_x16(rp[0].add(wo + 2)),
                    unpack_q4_0_x16(rp[1].add(wo + 2)),
                    unpack_q4_0_x16(rp[2].add(wo + 2)),
                    unpack_q4_0_x16(rp[3].add(wo + 2)),
                ];
                let d = load_scales4(rp[0].add(wo), rp[1].add(wo), rp[2].add(wo), rp[3].add(wo));
                // Same float operations as `scale_acc` on the exact sums.
                let sums = scaled16_to_f32(quad_sum_sdot(wq, x0, x1));
                acc = vaddq_f32(acc, vmulq_f32(sums, vmulq_n_f32(d, dx)));
            }
        }
        // SAFETY: `idx + 4 <= out.len()`.
        unsafe { st_f32x4(out[idx..idx + 4].as_mut_ptr(), acc) };
        idx += 4;
    }
    while idx < out.len() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut s = 0f32;
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            let wo = b * Q4_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the validated slices.
            unsafe {
                let xb = xp.add(xo);
                let wb = rp.add(wo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let (wlo, whi) = unpack_q4_0(wb.add(2));
                let isum = block_sum_sdot(wlo, whi, x0, x1);
                s += (isum as f32) * (load_scale(wb) * load_scale(xb));
            }
        }
        out[idx] = s;
        idx += 1;
    }
}

/// Q8_0 weight × Q8_0 activation GEMV with plain NEON widening multiplies
/// (cores without `FEAT_DotProd`).
///
/// # Safety
/// Requires `neon`; shapes as for [`matvec_q8_0_sdot`].
#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_q8_0_neon(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK;
    let xp = xq.as_ptr();
    let next = 4 * nb * Q8_0_BLOCK_BYTES;
    let mut idx = 0usize;
    while idx + 4 <= out.len() {
        let r0 = w.row(rows.start + idx);
        let r1 = w.row(rows.start + idx + 1);
        let r2 = w.row(rows.start + idx + 2);
        let r3 = w.row(rows.start + idx + 3);
        let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let wo = b * Q8_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the validated slices.
            unsafe {
                let (x0, x1, dx) = load_q8_block(xp.add(b * Q8_0_BLOCK_BYTES));
                let p = [rp[0].add(wo), rp[1].add(wo), rp[2].add(wo), rp[3].add(wo)];
                for p in p {
                    prefetch(p.wrapping_add(next));
                }
                let w = [q8_pair(p[0]), q8_pair(p[1]), q8_pair(p[2]), q8_pair(p[3])];
                let d = load_scales4(p[0], p[1], p[2], p[3]);
                acc = scale_acc(acc, quad_sum_neon(w, x0, x1), d, dx);
            }
        }
        // SAFETY: `idx + 4 <= out.len()`.
        unsafe { st_f32x4(out.as_mut_ptr().add(idx), acc) };
        idx += 4;
    }
    while idx < out.len() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut s = 0f32;
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the validated slices.
            unsafe {
                let xb = xp.add(xo);
                let wb = rp.add(xo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let w0 = load_s8x16(wb.add(2));
                let w1 = load_s8x16(wb.add(18));
                let isum = block_sum_neon(w0, w1, x0, x1);
                s += (isum as f32) * (load_scale(wb) * load_scale(xb));
            }
        }
        out[idx] = s;
        idx += 1;
    }
}

/// Blocks a pass of [`matvec_q4_0_neon`] takes: the activation sums of one
/// pass stay on the stack.
const Q4_0_PASS_BLOCKS: usize = 128;

/// Four halfwords at `p0..p3` as f32 lanes, like [`load_scales4`], put
/// together in general registers: chips without `FEAT_DotProd` have few
/// vector units, and a lane load takes one each.
///
/// # Safety
/// As for [`load_scales4`].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_scales4_gpr(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: the caller guarantees two readable bytes at each pointer; the
    // scratch registers are written before they are read.
    unsafe {
        asm!(
            "ldrh {a:w}, [{p0}]",
            "ldrh {b:w}, [{p1}]",
            "ldrh {c:w}, [{p2}]",
            "ldrh {d:w}, [{p3}]",
            "orr {a:w}, {a:w}, {b:w}, lsl #16",
            "orr {c:w}, {c:w}, {d:w}, lsl #16",
            "orr {a}, {a}, {c}, lsl #32",
            "fmov {o:d}, {a}",
            "fcvtl {o:v}.4s, {o:v}.4h",
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            p2 = in(reg) p2,
            p3 = in(reg) p3,
            a = out(reg) _,
            b = out(reg) _,
            c = out(reg) _,
            d = out(reg) _,
            o = out(vreg) out,
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    out
}

/// Q4_0 weight × Q8_0 activation GEMV with plain NEON widening multiplies.
///
/// The stored nibbles `0..=15` are multiplied as they are and `8 * sum(x)` is
/// taken off per block, which leaves the exact sum: a product is at most
/// `15 * 128 = 1920` in magnitude and an i16 lane adds up 16 of them, 30720.
///
/// # Safety
/// Requires `neon`; shapes as for [`matvec_q4_0_sdot`].
#[target_feature(enable = "neon")]
pub(crate) unsafe fn matvec_q4_0_neon(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK;
    let xp = xq.as_ptr();
    let next = 4 * nb * Q4_0_BLOCK_BYTES;
    let quads = out.len() / 4;
    let mask = vdupq_n_u8(0x0F);
    let mut b0 = 0usize;
    while b0 < nb && quads > 0 {
        let b1 = core::cmp::min(b0 + Q4_0_PASS_BLOCKS, nb);
        // `-8 * sum(x)` a block, which every row's sum starts from.
        let mut bias = [0i32; Q4_0_PASS_BLOCKS];
        for (b, v) in (b0..b1).zip(bias.iter_mut()) {
            // SAFETY: `b < nb`, and `xq` has `nb` blocks.
            let (x0, x1) = unsafe { q8_pair(xp.add(b * Q8_0_BLOCK_BYTES)) };
            *v = -8 * (i32::from(vaddlvq_s8(x0)) + i32::from(vaddlvq_s8(x1)));
        }
        for q in 0..quads {
            let r = rows.start + 4 * q;
            let rp = [
                w.row(r).as_ptr(),
                w.row(r + 1).as_ptr(),
                w.row(r + 2).as_ptr(),
                w.row(r + 3).as_ptr(),
            ];
            // SAFETY: `4 * q + 4 <= out.len()`; block offsets stay inside the
            // validated rows and activations.
            unsafe {
                let op = out.as_mut_ptr().add(4 * q);
                let mut acc = if b0 == 0 {
                    vdupq_n_f32(0.0)
                } else {
                    ld_f32x4(op)
                };
                for (b, v) in (b0..b1).zip(bias.iter()) {
                    let (x0, x1, dx) = load_q8_block(xp.add(b * Q8_0_BLOCK_BYTES));
                    let wo = b * Q4_0_BLOCK_BYTES;
                    let p = [rp[0].add(wo), rp[1].add(wo), rp[2].add(wo), rp[3].add(wo)];
                    for p in p {
                        prefetch(p.wrapping_add(next));
                    }
                    let row = |p: *const u8| {
                        let raw = ld_u8x16(p.add(2));
                        let a = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                        let c = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                        let s = vmull_s8(vget_low_s8(a), vget_low_s8(x0));
                        let s = vmlal_high_s8(s, a, x0);
                        let s = vmlal_s8(s, vget_low_s8(c), vget_low_s8(x1));
                        vmlal_high_s8(s, c, x1)
                    };
                    let s01 = vpaddq_s16(row(p[0]), row(p[1]));
                    let s23 = vpaddq_s16(row(p[2]), row(p[3]));
                    let sums = vpadalq_s16(vld1q_dup_s32(v), vpaddq_s16(s01, s23));
                    let d = load_scales4_gpr(p[0], p[1], p[2], p[3]);
                    acc = scale_acc(acc, sums, d, dx);
                }
                st_f32x4(op, acc);
            }
        }
        b0 = b1;
    }
    let mut idx = 4 * quads;
    while idx < out.len() {
        let row = w.row(rows.start + idx);
        let rp = row.as_ptr();
        let mut s = 0f32;
        for b in 0..nb {
            let xo = b * Q8_0_BLOCK_BYTES;
            let wo = b * Q4_0_BLOCK_BYTES;
            // SAFETY: block offsets stay inside the validated slices.
            unsafe {
                let xb = xp.add(xo);
                let wb = rp.add(wo);
                let x0 = load_s8x16(xb.add(2));
                let x1 = load_s8x16(xb.add(18));
                let (wlo, whi) = unpack_q4_0(wb.add(2));
                let isum = block_sum_neon(wlo, whi, x0, x1);
                s += (isum as f32) * (load_scale(wb) * load_scale(xb));
            }
        }
        out[idx] = s;
        idx += 1;
    }
}

// ------------------------------------------------------------ K quant
//
// Q4_K / Q5_K / Q6_K weights x Q8_K activations. All integer partials are
// exact i32 (SDOT lanes, then lane-wise scale accumulation); the f32 update
// per super-block uses separate lane-wise multiply and add/sub (no FMA) in
// the same order as `backend_scalar::dot_row_q{4,5,6}_k`, so every output is
// bit-identical to the scalar reference. The matvec kernel processes four
// weight rows concurrently; the matmul kernel processes a four-token tile so
// weight blocks/scales are unpacked once per tile. Non-DotProd targets use the
// scalar fallback in `lib.rs`; tails below four rows/tokens are computed by
// the scalar reference.

const Q4K_BLOCK: usize = 144;
const Q5K_BLOCK: usize = 176;
const Q6K_BLOCK: usize = 210;

/// Unaligned little-endian f32 load used inside the K kernels (the Q8_K
/// block starts at a 4-byte multiple, but slice bases are only byte-aligned).
///
/// # Safety
/// `p` must be valid for 4 readable bytes.
#[inline(always)]
pub(crate) unsafe fn load_f32_le(p: *const u8) -> f32 {
    let bits: u32;
    // SAFETY: caller guarantees 4 readable bytes at `p`.
    unsafe {
        asm!("ldr {w:w}, [{p}]", w = out(reg) bits, p = in(reg) p,
             options(pure, readonly, nostack, preserves_flags));
    }
    f32::from_bits(bits)
}

/// Decode the packed 6-bit scales/mins of Q4_K/Q5_K into eight i32 values.
///
/// # Safety
/// `p` must be valid for 12 readable bytes (bytes 4..16 of the block).
#[inline]
unsafe fn decode_qk_scales(p: *const u8) -> ([i32; 8], [i32; 8]) {
    let mut sc = [0i32; 8];
    let mut mn = [0i32; 8];
    // SAFETY: the caller's 12 bytes, three words.
    let (w0, w4, w8) = unsafe { (ld_u32(p), ld_u32(p.add(4)), ld_u32(p.add(8))) };
    let (b0s, b4s, b8s) = (w0.to_le_bytes(), w4.to_le_bytes(), w8.to_le_bytes());
    for j in 0..4 {
        let (b0, b4, b8) = (b0s[j], b4s[j], b8s[j]);
        sc[j] = i32::from(b0 & 63);
        mn[j] = i32::from(b4 & 63);
        sc[j + 4] = i32::from((b8 & 15) | ((b0 >> 6) << 4));
        mn[j + 4] = i32::from((b8 >> 4) | ((b4 >> 6) << 4));
    }
    (sc, mn)
}

/// Pair sums of the 16 Q8_K `bsums` entries: `out[j] = bsums[2j]+bsums[2j+1]`.
///
/// # Safety
/// `xb` must point at a complete 292-byte Q8_K block.
#[inline]
unsafe fn q8k_bsum_pairs(xb: *const u8) -> [i32; 8] {
    let mut out = [0i32; 8];
    for (j, slot) in out.iter_mut().enumerate() {
        let o = 4 + compute::QK_K + 4 * j;
        // SAFETY: o+3 < 4+256+32 == 292; the word holds two i16 values.
        let pair = unsafe { ld_u32(xb.add(o)) };
        *slot = i32::from(pair as u16 as i16) + i32::from((pair >> 16) as u16 as i16);
    }
    out
}

#[inline]
fn qk_bias(mins: &[i32; 8], bsum_pairs: &[i32; 8]) -> i32 {
    let mut bias = 0i32;
    for j in 0..8 {
        bias += mins[j] * bsum_pairs[j];
    }
    bias
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn i32x4_from(a: i32, b: i32, c: i32, d: i32) -> int32x4_t {
    let v = vdupq_n_s32(a);
    let v = vsetq_lane_s32::<1>(b, v);
    let v = vsetq_lane_s32::<2>(c, v);
    vsetq_lane_s32::<3>(d, v)
}

/// Four independent SDOTs for one packed Q4_K/Q5_K 64-element chunk.
/// `wlo*`/`whi*` are already unpacked signed weights (0..15 or 0..31).
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_nibbles4(
    wlo0: int8x16_t,
    wlo1: int8x16_t,
    whi0: int8x16_t,
    whi1: int8x16_t,
    x0: int8x16_t,
    x1: int8x16_t,
    x2: int8x16_t,
    x3: int8x16_t,
) -> (int32x4_t, int32x4_t) {
    let z = vdupq_n_s32(0);
    // SAFETY: register-only SDOT.
    unsafe {
        let a = sdot(z, wlo0, x0);
        let b = sdot(z, wlo1, x1);
        let c = sdot(z, whi0, x2);
        let d = sdot(z, whi1, x3);
        (vaddq_s32(a, b), vaddq_s32(c, d))
    }
}

/// Unpack one Q5_K 64-element chunk into four signed weight vectors (values
/// 0..31), adding the `qh` fifth bit selected by `bit_lo`/`bit_hi`.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q5k_chunk(
    w0: uint8x16_t,
    w1: uint8x16_t,
    qh0: uint8x16_t,
    qh1: uint8x16_t,
    bit_lo: u8,
    bit_hi: u8,
) -> (int8x16_t, int8x16_t, int8x16_t, int8x16_t) {
    let m4 = vdupq_n_u8(0x0f);
    let add = vdupq_n_u8(0x10);
    let blo = vdupq_n_u8(bit_lo);
    let bhi = vdupq_n_u8(bit_hi);
    let lo_add0 = vandq_u8(vtstq_u8(qh0, blo), add);
    let lo_add1 = vandq_u8(vtstq_u8(qh1, blo), add);
    let hi_add0 = vandq_u8(vtstq_u8(qh0, bhi), add);
    let hi_add1 = vandq_u8(vtstq_u8(qh1, bhi), add);
    (
        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(w0, m4), lo_add0)),
        vreinterpretq_s8_u8(vorrq_u8(vandq_u8(w1, m4), lo_add1)),
        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(w0, 4), hi_add0)),
        vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(w1, 4), hi_add1)),
    )
}

/// Unpack one Q6_K 64-element half-group (16 l values x 4 positions) into
/// four unsigned weight vectors (values 0..63, also valid positive s8 values
/// for SDOT when the `-32` bias is handled via `bsums`).
///
/// Uses masks at the destination bit position (`0x03<<4`, `0x0c<<2`, `0x30`,
/// `0xc0>>2`) instead of shift-mask-shift chains.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q6k_group_u(
    ql_a: uint8x16_t,
    ql_b: uint8x16_t,
    qh: uint8x16_t,
) -> (int8x16_t, int8x16_t, int8x16_t, int8x16_t) {
    let m4 = vdupq_n_u8(0x0f);
    let q1 = vorrq_u8(
        vandq_u8(ql_a, m4),
        vshlq_n_u8(vandq_u8(qh, vdupq_n_u8(0x03)), 4),
    );
    let q2 = vorrq_u8(
        vandq_u8(ql_b, m4),
        vshlq_n_u8(vandq_u8(qh, vdupq_n_u8(0x0c)), 2),
    );
    let q3 = vorrq_u8(vshrq_n_u8(ql_a, 4), vandq_u8(qh, vdupq_n_u8(0x30)));
    let q4 = vorrq_u8(
        vshrq_n_u8(ql_b, 4),
        vshrq_n_u8(vandq_u8(qh, vdupq_n_u8(0xc0)), 2),
    );
    (
        vreinterpretq_s8_u8(q1),
        vreinterpretq_s8_u8(q2),
        vreinterpretq_s8_u8(q3),
        vreinterpretq_s8_u8(q4),
    )
}

/// Unpack one Q6_K 64-element half-group into four **signed** weight vectors
/// (values -32..31) by subtracting the 32 bias from the unsigned values.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q6k_group(
    ql_a: uint8x16_t,
    ql_b: uint8x16_t,
    qh: uint8x16_t,
) -> (int8x16_t, int8x16_t, int8x16_t, int8x16_t) {
    // SAFETY: register-only unpack.
    let (q1, q2, q3, q4) = unsafe { unpack_q6k_group_u(ql_a, ql_b, qh) };
    let bias = vdupq_n_s8(32);
    (
        vsubq_s8(q1, bias),
        vsubq_s8(q2, bias),
        vsubq_s8(q3, bias),
        vsubq_s8(q4, bias),
    )
}

// ---------------------------------------------------------------- K matvec

/// Unpack a 32-byte Q4_K chunk (64 elements) into low/high nibble pairs.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn extract_q4_both(
    raw0: uint8x16_t,
    raw1: uint8x16_t,
) -> ((int8x16_t, int8x16_t), (int8x16_t, int8x16_t)) {
    let m4 = vdupq_n_u8(0x0f);
    let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, m4));
    let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, m4));
    let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
    let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
    ((lo0, lo1), (hi0, hi1))
}

/// One unaligned little-endian u32 (LDR W; no byte-wise split under
/// `+strict-align`).
///
/// # Safety
/// `p` must be valid for 4 readable bytes.
#[inline(always)]
pub(crate) unsafe fn ld_u32(p: *const u8) -> u32 {
    let bits: u32;
    // SAFETY: caller guarantees 4 readable bytes at `p`.
    unsafe {
        asm!("ldr {w:w}, [{p}]", w = out(reg) bits, p = in(reg) p,
             options(pure, readonly, nostack, preserves_flags));
    }
    bits
}

/// One little-endian f16 block scale widened to f32 (exact, base Armv8 FCVT).
///
/// # Safety
/// Requires `neon`; `p` must be valid for 2 readable bytes.
#[inline(always)]
pub(crate) unsafe fn ld_f16_scale(p: *const u8) -> f32 {
    let r: f32;
    // SAFETY: caller guarantees 2 readable bytes at `p`.
    unsafe {
        asm!("ldr {v:h}, [{p}]", "fcvt {v:s}, {v:h}", v = out(vreg) r, p = in(reg) p,
             options(pure, readonly, nostack, preserves_flags));
    }
    r
}

/// Lane `i` of the result is the horizontal sum of `d[i]`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn hsum4(d0: int32x4_t, d1: int32x4_t, d2: int32x4_t, d3: int32x4_t) -> int32x4_t {
    vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3))
}

/// Q4_K x Q8_K GEMV, one row at a time.
///
/// Rows are read strictly in memory order, so a decode step walks the matrix
/// as a single sequential stream. Each 32-element sub-block becomes one i32
/// (pairwise adds), and all eight are scaled with two vector multiplies. The
/// i32 sums are exact and the per-block f32 update keeps the scalar no-FMA
/// order, so results are bit-identical to the scalar reference.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is a validated Q4_K matrix,
/// `xq.len() == cols / 256 * 292`, `out.len() == rows.len()`,
/// `rows.end <= w.rows()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q4_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK_K;
    for (r, o) in rows.zip(out.iter_mut()) {
        // SAFETY: the row holds nb complete Q4_K blocks and xq nb complete
        // Q8_K blocks (caller contract).
        *o = unsafe { dot_row_q4_k_sdot(w.row(r).as_ptr(), xq.as_ptr(), nb) };
    }
}

/// # Safety
/// Requires `neon` + `dotprod`; `rp` is readable for `nb * 144` bytes and
/// `xp` for `nb * 292` bytes.
#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn dot_row_q4_k_sdot(rp: *const u8, xp: *const u8, nb: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        // SAFETY: b < nb; every offset below stays inside the 144-byte weight
        // block or the 292-byte activation block.
        unsafe {
            let wb = rp.add(b * Q4K_BLOCK);
            let xb = xp.add(b * Q8_K_BLOCK_BYTES);
            let mut g = [vdupq_n_s32(0); 8];
            for c in 0..4 {
                let wp = wb.add(16 + c * 32);
                let x = xb.add(4 + c * 64);
                let (lo, hi) = extract_q4_both(ld_u8x16(wp), ld_u8x16(wp.add(16)));
                g[2 * c] = pair_sdot(lo, load_s8x16(x), load_s8x16(x.add(16)));
                g[2 * c + 1] = pair_sdot(hi, load_s8x16(x.add(32)), load_s8x16(x.add(48)));
            }
            // Packed 6-bit scales and mins, four bytes at a time (same fields
            // as `decode_qk_scales`).
            let (u0, u1, u2) = (ld_u32(wb.add(4)), ld_u32(wb.add(8)), ld_u32(wb.add(12)));
            let (m6, m4, m2) = (0x3f3f_3f3fu32, 0x0f0f_0f0fu32, 0x0303_0303u32);
            let sc_hi = (u2 & m4) | (((u0 >> 6) & m2) << 4);
            let mn_hi = ((u2 >> 4) & m4) | (((u1 >> 6) & m2) << 4);
            let widen = |lo: u32, hi: u32| {
                vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(u64::from(lo) | (u64::from(hi) << 32))))
            };
            let sc = widen(u0 & m6, sc_hi);
            let mn = widen(u1 & m6, mn_hi);
            let q = vmulq_s32(hsum4(g[0], g[1], g[2], g[3]), vmovl_s16(vget_low_s16(sc)));
            let q = vmlaq_s32(
                q,
                hsum4(g[4], g[5], g[6], g[7]),
                vmovl_s16(vget_high_s16(sc)),
            );
            // Pairs of bsums are at most 32 * 127 in magnitude: exact in i16.
            let bs = vpaddq_s16(
                vreinterpretq_s16_u8(ld_u8x16(xb.add(260))),
                vreinterpretq_s16_u8(ld_u8x16(xb.add(276))),
            );
            let bias = vmull_s16(vget_low_s16(bs), vget_low_s16(mn));
            let bias = vmlal_s16(bias, vget_high_s16(bs), vget_high_s16(mn));
            let yd = load_f32_le(xb);
            acc += (ld_f16_scale(wb) * yd) * vaddvq_s32(q) as f32;
            acc -= (ld_f16_scale(wb.add(2)) * yd) * vaddvq_s32(bias) as f32;
        }
    }
    acc
}

/// Q5_K x Q8_K GEMV in four-row groups, with the `qh` fifth bit included.
/// Tails below four rows use the scalar reference.
///
/// # Safety
/// Requires `neon` + `dotprod`; validated Q5_K matrix and Q8_K activation.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q5_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let xp = xq.as_ptr();
    let row_count = out.len();
    let mut idx = 0usize;
    while idx + 4 <= row_count {
        let r0 = w.row(rows.start + idx);
        let r1 = w.row(rows.start + idx + 1);
        let r2 = w.row(rows.start + idx + 2);
        let r3 = w.row(rows.start + idx + 3);
        let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..nb {
            let wb = b * Q5K_BLOCK;
            // SAFETY: b < nb and the activation has nb complete blocks.
            let xb = unsafe { xp.add(b * Q8_K_BLOCK_BYTES) };
            // SAFETY: xb points at a complete Q8_K block (qs at +4).
            let xraw = unsafe { xb.add(4) };
            let mut scs = [[0i32; 8]; 4];
            let mut mns = [[0i32; 8]; 4];
            for r in 0..4 {
                // SAFETY: block offsets inside validated row.
                let (sc, mn) = unsafe { decode_qk_scales(rp[r].add(wb + 4)) };
                scs[r] = sc;
                mns[r] = mn;
            }
            let mut qsum_vec = [vdupq_n_s32(0); 4];
            for c in 0..4 {
                // SAFETY: activation offsets inside this block.
                let (x0, x1, x2, x3) = unsafe {
                    (
                        load_s8x16(xraw.add(c * 64)),
                        load_s8x16(xraw.add(c * 64 + 16)),
                        load_s8x16(xraw.add(c * 64 + 32)),
                        load_s8x16(xraw.add(c * 64 + 48)),
                    )
                };
                let bit_lo = 1u8 << (2 * c);
                let bit_hi = 1u8 << (2 * c + 1);
                for r in 0..4 {
                    // SAFETY: weight offsets inside validated row.
                    let (lo, hi) = unsafe {
                        let wp = rp[r].add(wb + 48 + c * 32);
                        let qp = rp[r].add(wb + 16);
                        let (wlo0, wlo1, whi0, whi1) = unpack_q5k_chunk(
                            ld_u8x16(wp),
                            ld_u8x16(wp.add(16)),
                            ld_u8x16(qp),
                            ld_u8x16(qp.add(16)),
                            bit_lo,
                            bit_hi,
                        );
                        sdot_nibbles4(wlo0, wlo1, whi0, whi1, x0, x1, x2, x3)
                    };
                    let sl = vdupq_n_s32(scs[r][2 * c]);
                    let sh = vdupq_n_s32(scs[r][2 * c + 1]);
                    qsum_vec[r] = vmlaq_s32(qsum_vec[r], lo, sl);
                    qsum_vec[r] = vmlaq_s32(qsum_vec[r], hi, sh);
                }
            }
            // SAFETY: xb points at complete Q8_K block.
            let bsum_pairs = unsafe { q8k_bsum_pairs(xb) };
            let mut qsum = [0i32; 4];
            let mut bias = [0i32; 4];
            for r in 0..4 {
                qsum[r] = vaddvq_s32(qsum_vec[r]);
                bias[r] = qk_bias(&mns[r], &bsum_pairs);
            }
            // SAFETY: block offsets valid.
            let yd = unsafe { load_f32_le(xb) };
            // SAFETY: register-only NEON operation on validated operands.
            let (dvec, dmvec) = unsafe {
                (
                    load_scales4(rp[0].add(wb), rp[1].add(wb), rp[2].add(wb), rp[3].add(wb)),
                    load_scales4(
                        rp[0].add(wb + 2),
                        rp[1].add(wb + 2),
                        rp[2].add(wb + 2),
                        rp[3].add(wb + 2),
                    ),
                )
            };
            let wd = vmulq_n_f32(dvec, yd);
            let wmin = vmulq_n_f32(dmvec, yd);
            // SAFETY: register-only NEON operation on validated operands.
            let qf = vcvtq_f32_s32(unsafe { i32x4_from(qsum[0], qsum[1], qsum[2], qsum[3]) });
            // SAFETY: register-only NEON operation on validated operands.
            let bf = vcvtq_f32_s32(unsafe { i32x4_from(bias[0], bias[1], bias[2], bias[3]) });
            acc = vaddq_f32(acc, vmulq_f32(wd, qf));
            acc = vsubq_f32(acc, vmulq_f32(wmin, bf));
        }
        // SAFETY: idx + 4 <= out.len().
        unsafe { st_f32x4(out.as_mut_ptr().add(idx), acc) };
        idx += 4;
    }
    while idx < row_count {
        let row = w.row(rows.start + idx);
        out[idx] = backend_scalar::dot_row_q5_k(row, &xq[..qrow]);
        idx += 1;
    }
}

/// Q6_K x Q8_K GEMV, one row at a time.
///
/// Like [`matvec_q4_k`], rows are read as one sequential stream and the
/// sixteen group sums of a block are scaled with four vector multiplies.
/// Weights are unpacked unsigned (0..63); the exact signed sum is recovered
/// as `qsum_unsigned - 32 * Σ scale_g * bsum_g` (i32 arithmetic, equal to the
/// scalar signed `q-32` sum). The per-block f32 update keeps the scalar
/// no-FMA order.
///
/// # Safety
/// Requires `neon` + `dotprod`; validated Q6_K matrix and Q8_K activation,
/// `out.len() == rows.len()`, `rows.end <= w.rows()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q6_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK_K;
    for (r, o) in rows.zip(out.iter_mut()) {
        // SAFETY: the row holds nb complete Q6_K blocks and xq nb complete
        // Q8_K blocks (caller contract).
        *o = unsafe { dot_row_q6_k_sdot(w.row(r).as_ptr(), xq.as_ptr(), nb) };
    }
}

/// # Safety
/// Requires `neon` + `dotprod`; `rp` is readable for `nb * 210` bytes and
/// `xp` for `nb * 292` bytes.
#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn dot_row_q6_k_sdot(rp: *const u8, xp: *const u8, nb: usize) -> f32 {
    let mut acc = 0.0f32;
    let z = vdupq_n_s32(0);
    for b in 0..nb {
        // SAFETY: b < nb; every offset below stays inside the 210-byte weight
        // block or the 292-byte activation block.
        unsafe {
            let wb = rp.add(b * Q6K_BLOCK);
            let xb = xp.add(b * Q8_K_BLOCK_BYTES);
            let s = vreinterpretq_s8_u8(ld_u8x16(wb.add(192)));
            let sc = [vmovl_s8(vget_low_s8(s)), vmovl_s8(vget_high_s8(s))];
            let mut q = z;
            for (half, sh) in sc.iter().enumerate() {
                let lp = wb.add(half * 64);
                let hp = wb.add(128 + half * 32);
                let x = xb.add(4 + half * 128);
                // Group g covers the 16 activations at x + 16 * g.
                let (w0, w2, w4, w6) =
                    unpack_q6k_group_u(ld_u8x16(lp), ld_u8x16(lp.add(32)), ld_u8x16(hp));
                let (w1, w3, w5, w7) = unpack_q6k_group_u(
                    ld_u8x16(lp.add(16)),
                    ld_u8x16(lp.add(48)),
                    ld_u8x16(hp.add(16)),
                );
                let lo = hsum4(
                    sdot(z, w0, load_s8x16(x)),
                    sdot(z, w1, load_s8x16(x.add(16))),
                    sdot(z, w2, load_s8x16(x.add(32))),
                    sdot(z, w3, load_s8x16(x.add(48))),
                );
                let hi = hsum4(
                    sdot(z, w4, load_s8x16(x.add(64))),
                    sdot(z, w5, load_s8x16(x.add(80))),
                    sdot(z, w6, load_s8x16(x.add(96))),
                    sdot(z, w7, load_s8x16(x.add(112))),
                );
                q = vmlaq_s32(q, lo, vmovl_s16(vget_low_s16(*sh)));
                q = vmlaq_s32(q, hi, vmovl_s16(vget_high_s16(*sh)));
            }
            let b0 = vreinterpretq_s16_u8(ld_u8x16(xb.add(260)));
            let b1 = vreinterpretq_s16_u8(ld_u8x16(xb.add(276)));
            let m = vmull_s16(vget_low_s16(sc[0]), vget_low_s16(b0));
            let m = vmlal_s16(m, vget_high_s16(sc[0]), vget_high_s16(b0));
            let m = vmlal_s16(m, vget_low_s16(sc[1]), vget_low_s16(b1));
            let m = vmlal_s16(m, vget_high_s16(sc[1]), vget_high_s16(b1));
            let qsum = vaddvq_s32(vsubq_s32(q, vshlq_n_s32(m, 5)));
            let wd = ld_f16_scale(wb.add(208)) * load_f32_le(xb);
            acc += wd * qsum as f32;
        }
    }
    acc
}

// ---------------------------------------------------------------- K matmul

/// Load one 32-element Q4_K sub-block (`32` packed bytes) as two signed
/// i8x16 vectors, taking the low nibbles (`hi == false`) or high nibbles.
///
/// # Safety
/// Requires `neon`; `p` must be valid for 32 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_q4_subblock(p: *const u8, hi: bool) -> (int8x16_t, int8x16_t) {
    // SAFETY: caller bounds the 32-byte read.
    let raw0 = unsafe { ld_u8x16(p) };
    // SAFETY: caller bounds the 32-byte read.
    let raw1 = unsafe { ld_u8x16(p.add(16)) };
    if hi {
        (
            vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4)),
            vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4)),
        )
    } else {
        let m4 = vdupq_n_u8(0x0f);
        (
            vreinterpretq_s8_u8(vandq_u8(raw0, m4)),
            vreinterpretq_s8_u8(vandq_u8(raw1, m4)),
        )
    }
}

/// Exact i32 dot of one 32-element Q4_K sub-block: two chained SDOTs.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn pair_sdot(w: (int8x16_t, int8x16_t), x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    // SAFETY: register-only SDOT.
    unsafe {
        let z = vdupq_n_s32(0);
        sdot(sdot(z, w.0, x0), w.1, x1)
    }
}

/// Transpose four 16-byte row vectors made of four 32-bit words each into
/// four lane-ordered vectors: output word `w` holds the four rows' word `w`
/// in order (row0, row1, row2, row3) as 32-bit words.
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose_rows4(
    a: int8x16_t,
    b: int8x16_t,
    c: int8x16_t,
    d: int8x16_t,
) -> [int8x16_t; 4] {
    let ai = vreinterpretq_s32_s8(a);
    let bi = vreinterpretq_s32_s8(b);
    let ci = vreinterpretq_s32_s8(c);
    let di = vreinterpretq_s32_s8(d);
    let t0 = vzip1q_s32(ai, bi);
    let t1 = vzip1q_s32(ci, di);
    let t2 = vzip2q_s32(ai, bi);
    let t3 = vzip2q_s32(ci, di);
    let o0 = vreinterpretq_s32_s64(vtrn1q_s64(
        vreinterpretq_s64_s32(t0),
        vreinterpretq_s64_s32(t1),
    ));
    let o1 = vreinterpretq_s32_s64(vtrn2q_s64(
        vreinterpretq_s64_s32(t0),
        vreinterpretq_s64_s32(t1),
    ));
    let o2 = vreinterpretq_s32_s64(vtrn1q_s64(
        vreinterpretq_s64_s32(t2),
        vreinterpretq_s64_s32(t3),
    ));
    let o3 = vreinterpretq_s32_s64(vtrn2q_s64(
        vreinterpretq_s64_s32(t2),
        vreinterpretq_s64_s32(t3),
    ));
    [
        vreinterpretq_s8_s32(o0),
        vreinterpretq_s8_s32(o1),
        vreinterpretq_s8_s32(o2),
        vreinterpretq_s8_s32(o3),
    ]
}

/// SDOT with the second operand taken from a 4-byte lane of `x`
/// (`sdot v.4s, w.16b, x.4b[LANE]`): each 4-byte group of `w` is dotted with
/// the selected 4 bytes of `x` and accumulated into the matching i32 lane.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values and `LANE < 4`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn sdot_lane<const LANE: u8>(
    acc: int32x4_t,
    w: int8x16_t,
    x: int8x16_t,
) -> int32x4_t {
    let mut r = acc;
    // SAFETY: register-only instruction; `dotprod` is enabled for this
    // function and `LANE` is one of the four 4-byte lanes (callers use 0..=3).
    unsafe {
        asm!(
            "sdot {r:v}.4s, {w:v}.16b, {x:v}.4b[{lane}]",
            r = inout(vreg) r,
            w = in(vreg) w,
            x = in(vreg) x,
            lane = const LANE,
            options(pure, nomem, nostack),
        );
    }
    r
}

/// Unpack one Q4_K super-block of four weight rows into a lane-ordered
/// 1024-byte buffer: `4*element` is the byte offset, and each 16-byte group
/// holds the four rows' next four columns (4 bytes row0, 4 bytes row1, 4
/// bytes row2, 4 bytes row3) as positive i8 nibbles.
///
/// # Safety
/// Requires `neon`; each `rp[r]` must point at a validated Q4_K row with a
/// readable 144-byte block at `wb`, and `dst` must be writable for 1024 bytes.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn unpack_q4_k_block4(rp: [*const u8; 4], wb: usize, dst: *mut u8) {
    let m4 = vdupq_n_u8(0x0f);
    for c in 0..4 {
        let p = wb + 16 + c * 32;
        // SAFETY: c < 4 and each rp[r] points at a validated Q4_K row with a
        // complete 144-byte block at wb, so p..p+32 is readable in every row.
        let (a0, a1, a2, a3) = unsafe {
            (
                ld_u8x16(rp[0].add(p)),
                ld_u8x16(rp[1].add(p)),
                ld_u8x16(rp[2].add(p)),
                ld_u8x16(rp[3].add(p)),
            )
        };
        // SAFETY: packed bytes p+16..p+32 are inside the same validated block.
        let (b0, b1, b2, b3) = unsafe {
            (
                ld_u8x16(rp[0].add(p + 16)),
                ld_u8x16(rp[1].add(p + 16)),
                ld_u8x16(rp[2].add(p + 16)),
                ld_u8x16(rp[3].add(p + 16)),
            )
        };
        // SAFETY: register-only 4x4 transpose of the loaded packed rows.
        let lo = unsafe {
            transpose_rows4(
                vreinterpretq_s8_u8(a0),
                vreinterpretq_s8_u8(a1),
                vreinterpretq_s8_u8(a2),
                vreinterpretq_s8_u8(a3),
            )
        };
        // SAFETY: register-only 4x4 transpose of the loaded packed rows.
        let hi = unsafe {
            transpose_rows4(
                vreinterpretq_s8_u8(b0),
                vreinterpretq_s8_u8(b1),
                vreinterpretq_s8_u8(b2),
                vreinterpretq_s8_u8(b3),
            )
        };
        for w in 0..4 {
            let lo_off = c * 256 + w * 16;
            let vlo = vreinterpretq_u8_s8(lo[w]);
            let vhi = vreinterpretq_u8_s8(hi[w]);
            let lo_low = vreinterpretq_s8_u8(vandq_u8(vlo, m4));
            let lo_high = vreinterpretq_s8_u8(vshrq_n_u8(vlo, 4));
            let hi_low = vreinterpretq_s8_u8(vandq_u8(vhi, m4));
            let hi_high = vreinterpretq_s8_u8(vshrq_n_u8(vhi, 4));
            // SAFETY: lo_off <= 816, so lo_off + 192 + 16 <= 1024; all four
            // stores land inside the 1024-byte destination buffer.
            unsafe {
                st_s8x16(dst.add(lo_off).cast::<i8>(), lo_low);
                st_s8x16(dst.add(lo_off + 128).cast::<i8>(), lo_high);
                st_s8x16(dst.add(lo_off + 64).cast::<i8>(), hi_low);
                st_s8x16(dst.add(lo_off + 192).cast::<i8>(), hi_high);
            }
        }
    }
}

/// Unpack one Q6_K super-block of four weight rows into a lane-ordered
/// 1024-byte buffer: `4*element` is the byte offset, and each 16-byte group
/// holds the four rows' next four columns (4 bytes row0, 4 bytes row1, 4
/// bytes row2, 4 bytes row3) as positive unsigned 0..63 values.
///
/// # Safety
/// Requires `neon`; each `rp[r]` must point at a validated Q6_K row with a
/// readable 210-byte block at `wb`, and `dst` must be writable for 1024 bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn unpack_q6_k_block4(rp: [*const u8; 4], wb: usize, dst: *mut u8) {
    for half in 0..2 {
        for lh in 0..2 {
            let a_off = wb + half * 64 + lh * 16;
            let b_off = a_off + 32;
            let h_off = wb + 128 + half * 32 + lh * 16;
            // SAFETY: half < 2 and lh < 2; all three 16-byte offsets stay
            // inside the validated 210-byte Q6_K block of each row.
            let (a0, a1, a2, a3) = unsafe {
                (
                    ld_u8x16(rp[0].add(a_off)),
                    ld_u8x16(rp[1].add(a_off)),
                    ld_u8x16(rp[2].add(a_off)),
                    ld_u8x16(rp[3].add(a_off)),
                )
            };
            // SAFETY: as above, `b_off` and `h_off` are inside the block.
            let (b0, b1, b2, b3) = unsafe {
                (
                    ld_u8x16(rp[0].add(b_off)),
                    ld_u8x16(rp[1].add(b_off)),
                    ld_u8x16(rp[2].add(b_off)),
                    ld_u8x16(rp[3].add(b_off)),
                )
            };
            // SAFETY: as above, `h_off` is inside the block.
            let (h0, h1, h2, h3) = unsafe {
                (
                    ld_u8x16(rp[0].add(h_off)),
                    ld_u8x16(rp[1].add(h_off)),
                    ld_u8x16(rp[2].add(h_off)),
                    ld_u8x16(rp[3].add(h_off)),
                )
            };
            // SAFETY: register-only 4x4 transposes of the loaded rows.
            let (ta, tb, th) = unsafe {
                (
                    transpose_rows4(
                        vreinterpretq_s8_u8(a0),
                        vreinterpretq_s8_u8(a1),
                        vreinterpretq_s8_u8(a2),
                        vreinterpretq_s8_u8(a3),
                    ),
                    transpose_rows4(
                        vreinterpretq_s8_u8(b0),
                        vreinterpretq_s8_u8(b1),
                        vreinterpretq_s8_u8(b2),
                        vreinterpretq_s8_u8(b3),
                    ),
                    transpose_rows4(
                        vreinterpretq_s8_u8(h0),
                        vreinterpretq_s8_u8(h1),
                        vreinterpretq_s8_u8(h2),
                        vreinterpretq_s8_u8(h3),
                    ),
                )
            };
            for w in 0..4 {
                // SAFETY: register-only byte-wise Q6_K unpack; inputs are the
                // lane-ordered ql_a, ql_b and qh words for 4 columns.
                let (q0, q1, q2, q3) = unsafe {
                    unpack_q6k_group_u(
                        vreinterpretq_u8_s8(ta[w]),
                        vreinterpretq_u8_s8(tb[w]),
                        vreinterpretq_u8_s8(th[w]),
                    )
                };
                let base = half * 512 + lh * 64 + w * 16;
                // SAFETY: base <= 512 + 64 + 48 = 624, so base + 384 + 16 <=
                // 1024; all four stores land inside the 1024-byte buffer.
                unsafe {
                    st_s8x16(dst.add(base).cast::<i8>(), q0);
                    st_s8x16(dst.add(base + 128).cast::<i8>(), q1);
                    st_s8x16(dst.add(base + 256).cast::<i8>(), q2);
                    st_s8x16(dst.add(base + 384).cast::<i8>(), q3);
                }
            }
        }
    }
}

/// Pair sums of the 16 Q8_K `bsums` entries as two i32x4 vectors: lanes of the
/// first are `bsums[0]+bsums[1]`, ..., the second `bsums[8]+bsums[9]`, ...
///
/// # Safety
/// Requires `neon`; `xb` must point at a complete 292-byte Q8_K block.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q8k_bsum_pair_vecs(xb: *const u8) -> (int32x4_t, int32x4_t) {
    // SAFETY: bsums occupy bytes 260..292 of a complete block.
    let a = vreinterpretq_s16_u8(unsafe { ld_u8x16(xb.add(260)) });
    // SAFETY: bsums occupy bytes 260..292 of a complete block.
    let b = vreinterpretq_s16_u8(unsafe { ld_u8x16(xb.add(276)) });
    (vpaddlq_s16(a), vpaddlq_s16(b))
}

/// Most tokens that share one unpacking of four K-quant rows. Unpacking costs
/// about as much as two tokens' products, and every tile reads the rows again.
const K_TILE: usize = 64;

/// Q4_K x Q8_K GEMM: tiles of 16 to [`K_TILE`] tokens with four-row groups, plus the old
/// four-token path for token and row tails. For each 256-element block the
/// four rows' nibbles are unpacked once into a lane-ordered stack buffer
/// (lane = row) and reused by all tokens in the tile; scale and min vectors
/// are decoded once per block. Four tokens share each weight load and use
/// by-element SDOTs, then one VMLA with the four row scales per 32-element
/// sub-block. Per-token f32 block updates use separate multiply/add/sub (no
/// FMA) in the scalar canonical order. Row tails use the one-row kernel, token
/// tails the one-token GEMV.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` validated Q4_K, `xq.len() ==
/// tokens * cols / 256 * 292`, `out.len() == tokens * rows.len()`.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q4_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let row_count = rows.len();
    let xp = xq.as_ptr();
    let out_p = out.as_mut_ptr();
    let mut t0 = 0usize;
    let mut wbuf = [0u8; 1024];
    while t0 + 16 <= tokens {
        let tile = ((tokens - t0) / 16 * 16).min(K_TILE);
        let mut idx = 0usize;
        while idx + 4 <= row_count {
            let r0 = w.row(rows.start + idx);
            let r1 = w.row(rows.start + idx + 1);
            let r2 = w.row(rows.start + idx + 2);
            let r3 = w.row(rows.start + idx + 3);
            let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
            let mut acc = [vdupq_n_f32(0.0); K_TILE];
            for b in 0..nb {
                let wb = b * Q4K_BLOCK;
                let mut scs = [[0i32; 8]; 4];
                let mut mns = [[0i32; 8]; 4];
                for r in 0..4 {
                    // SAFETY: block offsets inside each validated row.
                    let (sc, mn) = unsafe { decode_qk_scales(rp[r].add(wb + 4)) };
                    scs[r] = sc;
                    mns[r] = mn;
                }
                let scv: [int32x4_t; 8] = core::array::from_fn(|s| {
                    // SAFETY: register-only vector construction.
                    unsafe { i32x4_from(scs[0][s], scs[1][s], scs[2][s], scs[3][s]) }
                });
                let mnv: [int32x4_t; 8] = core::array::from_fn(|s| {
                    // SAFETY: register-only vector construction.
                    unsafe { i32x4_from(mns[0][s], mns[1][s], mns[2][s], mns[3][s]) }
                });
                // SAFETY: block scale offsets inside validated rows.
                let (dvec, dmvec) = unsafe {
                    (
                        load_scales4(rp[0].add(wb), rp[1].add(wb), rp[2].add(wb), rp[3].add(wb)),
                        load_scales4(
                            rp[0].add(wb + 2),
                            rp[1].add(wb + 2),
                            rp[2].add(wb + 2),
                            rp[3].add(wb + 2),
                        ),
                    )
                };
                // SAFETY: `wbuf` is 1024 bytes and the four rows have a
                // complete Q4_K block at `wb`.
                unsafe { unpack_q4_k_block4(rp, wb, wbuf.as_mut_ptr()) };
                for tg in 0..tile / 4 {
                    let mut qsum = [vdupq_n_s32(0); 4];
                    for s in 0..8 {
                        let wp = wbuf.as_ptr();
                        // SAFETY: `s < 8`, so s*128+127 < 1024 = wbuf.len().
                        let (w0, w1, w2, w3) = unsafe {
                            (
                                load_s8x16(wp.add(s * 128)),
                                load_s8x16(wp.add(s * 128 + 16)),
                                load_s8x16(wp.add(s * 128 + 32)),
                                load_s8x16(wp.add(s * 128 + 48)),
                            )
                        };
                        let mut sub = [vdupq_n_s32(0); 4];
                        for ti in 0..4 {
                            let tt = t0 + tg * 4 + ti;
                            // SAFETY: tt < tokens; the activation block and
                            // 32 activation bytes at +4+s*32 are in `xq`.
                            let xa = unsafe {
                                load_s8x16(xp.add(tt * qrow + b * Q8_K_BLOCK_BYTES + 4 + s * 32))
                            };
                            // SAFETY: register-only by-element SDOTs.
                            sub[ti] = unsafe {
                                let z = vdupq_n_s32(0);
                                let v = sdot_lane::<0>(z, w0, xa);
                                let v = sdot_lane::<1>(v, w1, xa);
                                let v = sdot_lane::<2>(v, w2, xa);
                                sdot_lane::<3>(v, w3, xa)
                            };
                        }
                        // SAFETY: `s < 8`, so s*128+127 < 1024 = wbuf.len().
                        let (w4, w5, w6, w7) = unsafe {
                            (
                                load_s8x16(wp.add(s * 128 + 64)),
                                load_s8x16(wp.add(s * 128 + 80)),
                                load_s8x16(wp.add(s * 128 + 96)),
                                load_s8x16(wp.add(s * 128 + 112)),
                            )
                        };
                        for ti in 0..4 {
                            let tt = t0 + tg * 4 + ti;
                            // SAFETY: tt < tokens; activation bytes at
                            // +4+s*32+16..+4+s*32+32 are in the block.
                            let xb = unsafe {
                                load_s8x16(
                                    xp.add(tt * qrow + b * Q8_K_BLOCK_BYTES + 4 + s * 32 + 16),
                                )
                            };
                            // SAFETY: register-only by-element SDOTs.
                            let v = unsafe {
                                let v = sdot_lane::<0>(sub[ti], w4, xb);
                                let v = sdot_lane::<1>(v, w5, xb);
                                let v = sdot_lane::<2>(v, w6, xb);
                                sdot_lane::<3>(v, w7, xb)
                            };
                            qsum[ti] = vmlaq_s32(qsum[ti], v, scv[s]);
                        }
                    }
                    for ti in 0..4 {
                        let tt = t0 + tg * 4 + ti;
                        // SAFETY: tt < tokens and b < nb; `xb` points at a
                        // complete 292-byte Q8_K block.
                        let (yd, (bp_lo, bp_hi)) = unsafe {
                            let xb = xp.add(tt * qrow + b * Q8_K_BLOCK_BYTES);
                            (load_f32_le(xb), q8k_bsum_pair_vecs(xb))
                        };
                        let mut bias = vdupq_n_s32(0);
                        bias = vmlaq_laneq_s32::<0>(bias, mnv[0], bp_lo);
                        bias = vmlaq_laneq_s32::<1>(bias, mnv[1], bp_lo);
                        bias = vmlaq_laneq_s32::<2>(bias, mnv[2], bp_lo);
                        bias = vmlaq_laneq_s32::<3>(bias, mnv[3], bp_lo);
                        bias = vmlaq_laneq_s32::<0>(bias, mnv[4], bp_hi);
                        bias = vmlaq_laneq_s32::<1>(bias, mnv[5], bp_hi);
                        bias = vmlaq_laneq_s32::<2>(bias, mnv[6], bp_hi);
                        bias = vmlaq_laneq_s32::<3>(bias, mnv[7], bp_hi);
                        let qf = vcvtq_f32_s32(qsum[ti]);
                        let bf = vcvtq_f32_s32(bias);
                        let wd = vmulq_n_f32(dvec, yd);
                        let wmin = vmulq_n_f32(dmvec, yd);
                        acc[tg * 4 + ti] = vaddq_f32(acc[tg * 4 + ti], vmulq_f32(wd, qf));
                        acc[tg * 4 + ti] = vsubq_f32(acc[tg * 4 + ti], vmulq_f32(wmin, bf));
                    }
                }
            }
            for t in 0..tile {
                // SAFETY: out has tokens * row_count entries; four contiguous
                // rows for token t0 + t starting at idx are in bounds.
                unsafe { st_f32x4(out_p.add((t0 + t) * row_count + idx), acc[t]) };
            }
            idx += 4;
        }
        while idx < row_count {
            let row = w.row(rows.start + idx);
            for t in 0..tile {
                out[(t0 + t) * row_count + idx] =
                    // SAFETY: a whole row, and token `t0 + t` < tokens.
                    unsafe { dot_row_q4_k_sdot(row.as_ptr(), xp.add((t0 + t) * qrow), nb) };
            }
            idx += 1;
        }
        t0 += tile;
    }
    while t0 + 4 <= tokens {
        let mut idx = 0usize;
        while idx + 4 <= row_count {
            let r0 = w.row(rows.start + idx);
            let r1 = w.row(rows.start + idx + 1);
            let r2 = w.row(rows.start + idx + 2);
            let r3 = w.row(rows.start + idx + 3);
            let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
            // `acc[t]` lanes are the four rows for token `t0 + t`.
            let mut acc = [vdupq_n_f32(0.0); 4];
            for b in 0..nb {
                let wb = b * Q4K_BLOCK;
                let mut scs = [[0i32; 8]; 4];
                let mut mns = [[0i32; 8]; 4];
                for r in 0..4 {
                    // SAFETY: block offsets inside each validated row.
                    let (sc, mn) = unsafe { decode_qk_scales(rp[r].add(wb + 4)) };
                    scs[r] = sc;
                    mns[r] = mn;
                }
                let mut min_lo = [vdupq_n_s32(0); 4];
                let mut min_hi = [vdupq_n_s32(0); 4];
                for r in 0..4 {
                    // SAFETY: register-only vector construction.
                    min_lo[r] = unsafe { i32x4_from(mns[r][0], mns[r][1], mns[r][2], mns[r][3]) };
                    // SAFETY: register-only vector construction.
                    min_hi[r] = unsafe { i32x4_from(mns[r][4], mns[r][5], mns[r][6], mns[r][7]) };
                }
                // SAFETY: block scale offsets inside validated rows.
                let (dvec, dmvec) = unsafe {
                    (
                        load_scales4(rp[0].add(wb), rp[1].add(wb), rp[2].add(wb), rp[3].add(wb)),
                        load_scales4(
                            rp[0].add(wb + 2),
                            rp[1].add(wb + 2),
                            rp[2].add(wb + 2),
                            rp[3].add(wb + 2),
                        ),
                    )
                };
                let mut qsum = [vdupq_n_s32(0); 4];
                for c in 0..4 {
                    // Low nibbles: 32 elements at x offset c*64.
                    let wl = [
                        // SAFETY: 32 packed bytes inside validated row/block.
                        unsafe { load_q4_subblock(rp[0].add(wb + 16 + c * 32), false) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[1].add(wb + 16 + c * 32), false) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[2].add(wb + 16 + c * 32), false) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[3].add(wb + 16 + c * 32), false) },
                    ];
                    // SAFETY: register-only scale vector construction.
                    let sc_lo = unsafe {
                        i32x4_from(scs[0][2 * c], scs[1][2 * c], scs[2][2 * c], scs[3][2 * c])
                    };
                    for t in 0..4 {
                        // SAFETY: t < 4 and t0 + t < tokens; block offset in xq.
                        let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                        // SAFETY: activation bytes inside validated xq block.
                        let (x0, x1) = unsafe {
                            (
                                load_s8x16(xb.add(4 + c * 64)),
                                load_s8x16(xb.add(4 + c * 64 + 16)),
                            )
                        };
                        // SAFETY: register-only SDOTs.
                        let (p0, p1, p2, p3) = unsafe {
                            (
                                pair_sdot(wl[0], x0, x1),
                                pair_sdot(wl[1], x0, x1),
                                pair_sdot(wl[2], x0, x1),
                                pair_sdot(wl[3], x0, x1),
                            )
                        };
                        let r01 = vpaddq_s32(p0, p1);
                        let r23 = vpaddq_s32(p2, p3);
                        let rows_sums = vpaddq_s32(r01, r23);
                        qsum[t] = vmlaq_s32(qsum[t], rows_sums, sc_lo);
                    }
                    // High nibbles: same packed bytes, x offset c*64 + 32.
                    let wh = [
                        // SAFETY: 32 packed bytes inside validated row/block.
                        unsafe { load_q4_subblock(rp[0].add(wb + 16 + c * 32), true) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[1].add(wb + 16 + c * 32), true) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[2].add(wb + 16 + c * 32), true) },
                        // SAFETY: as above.
                        unsafe { load_q4_subblock(rp[3].add(wb + 16 + c * 32), true) },
                    ];
                    // SAFETY: register-only scale vector construction.
                    let sc_hi = unsafe {
                        i32x4_from(
                            scs[0][2 * c + 1],
                            scs[1][2 * c + 1],
                            scs[2][2 * c + 1],
                            scs[3][2 * c + 1],
                        )
                    };
                    for t in 0..4 {
                        // SAFETY: t < 4 and t0 + t < tokens; block offset in xq.
                        let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                        // SAFETY: activation bytes inside validated xq block.
                        let (x0, x1) = unsafe {
                            (
                                load_s8x16(xb.add(4 + c * 64 + 32)),
                                load_s8x16(xb.add(4 + c * 64 + 48)),
                            )
                        };
                        // SAFETY: register-only SDOTs.
                        let (p0, p1, p2, p3) = unsafe {
                            (
                                pair_sdot(wh[0], x0, x1),
                                pair_sdot(wh[1], x0, x1),
                                pair_sdot(wh[2], x0, x1),
                                pair_sdot(wh[3], x0, x1),
                            )
                        };
                        let r01 = vpaddq_s32(p0, p1);
                        let r23 = vpaddq_s32(p2, p3);
                        let rows_sums = vpaddq_s32(r01, r23);
                        qsum[t] = vmlaq_s32(qsum[t], rows_sums, sc_hi);
                    }
                }
                for t in 0..4 {
                    // SAFETY: t < 4 and t0 + t < tokens; block inside xq.
                    let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                    // SAFETY: xb points at a complete Q8_K block (bsums + d).
                    let (bp_lo, bp_hi) = unsafe { q8k_bsum_pair_vecs(xb) };
                    // SAFETY: register-only NEON operation on validated operands.
                    let yd = unsafe { load_f32_le(xb) };
                    let mut bvals = [0i32; 4];
                    for r in 0..4 {
                        // SAFETY: register-only multiply/add.
                        let lo = vmulq_s32(bp_lo, min_lo[r]);
                        let hi = vmulq_s32(bp_hi, min_hi[r]);
                        bvals[r] = vaddvq_s32(vaddq_s32(lo, hi));
                    }
                    // SAFETY: register-only vector construction/conversion.
                    let bf = unsafe {
                        vcvtq_f32_s32(i32x4_from(bvals[0], bvals[1], bvals[2], bvals[3]))
                    };
                    let qf = vcvtq_f32_s32(qsum[t]);
                    let wd = vmulq_n_f32(dvec, yd);
                    let wmin = vmulq_n_f32(dmvec, yd);
                    acc[t] = vaddq_f32(acc[t], vmulq_f32(wd, qf));
                    acc[t] = vsubq_f32(acc[t], vmulq_f32(wmin, bf));
                }
            }
            for t in 0..4 {
                // SAFETY: out has tokens * row_count entries; four contiguous
                // rows for token t0 + t starting at idx are in bounds.
                unsafe {
                    st_f32x4(out_p.add((t0 + t) * row_count + idx), acc[t]);
                }
            }
            idx += 4;
        }
        // Remaining rows (1..3): scalar canonical row per token.
        while idx < row_count {
            let row = w.row(rows.start + idx);
            for t in 0..4 {
                out[(t0 + t) * row_count + idx] =
                    // SAFETY: a whole row, and token `t0 + t` < tokens.
                    unsafe { dot_row_q4_k_sdot(row.as_ptr(), xp.add((t0 + t) * qrow), nb) };
            }
            idx += 1;
        }
        t0 += 4;
    }
    // The last one to three tokens: the one-token kernel.
    while t0 < tokens {
        let xrow = &xq[t0 * qrow..(t0 + 1) * qrow];
        let slot = &mut out[t0 * row_count..(t0 + 1) * row_count];
        // SAFETY: the same features, matrix and rows; `xrow` is one token.
        unsafe { matvec_q4_k(w, xrow, rows.clone(), slot) };
        t0 += 1;
    }
}

/// Q5_K x Q8_K GEMM with four-token weight reuse.
///
/// # Safety
/// Requires `neon` + `dotprod`; validated Q5_K matrix and Q8_K activations.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q5_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let row_count = rows.len();
    let xp = xq.as_ptr();
    let mut t0 = 0usize;
    while t0 + 4 <= tokens {
        let mut idx = 0usize;
        while idx < row_count {
            let row = w.row(rows.start + idx);
            let rp = row.as_ptr();
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..nb {
                let wb = b * Q5K_BLOCK;
                // SAFETY: block offset inside validated row.
                let (sc, mn) = unsafe { decode_qk_scales(rp.add(wb + 4)) };
                let mut qsum_vec = [vdupq_n_s32(0); 4];
                for c in 0..4 {
                    let bit_lo = 1u8 << (2 * c);
                    let bit_hi = 1u8 << (2 * c + 1);
                    // SAFETY: weight bytes inside validated row block.
                    let (wlo0, wlo1, whi0, whi1) = unsafe {
                        let wp = rp.add(wb + 48 + c * 32);
                        let qp = rp.add(wb + 16);
                        unpack_q5k_chunk(
                            ld_u8x16(wp),
                            ld_u8x16(wp.add(16)),
                            ld_u8x16(qp),
                            ld_u8x16(qp.add(16)),
                            bit_lo,
                            bit_hi,
                        )
                    };
                    let sl = vdupq_n_s32(sc[2 * c]);
                    let sh = vdupq_n_s32(sc[2 * c + 1]);
                    for t in 0..4 {
                        // SAFETY: t < 4 and t0 + t < tokens.
                        let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                        // SAFETY: activation offsets inside validated xq.
                        let (x0, x1, x2, x3) = unsafe {
                            (
                                load_s8x16(xb.add(4 + c * 64)),
                                load_s8x16(xb.add(4 + c * 64 + 16)),
                                load_s8x16(xb.add(4 + c * 64 + 32)),
                                load_s8x16(xb.add(4 + c * 64 + 48)),
                            )
                        };
                        let (lo, hi) =
                            // SAFETY: register-only NEON operation on validated operands.
                            unsafe { sdot_nibbles4(wlo0, wlo1, whi0, whi1, x0, x1, x2, x3) };
                        qsum_vec[t] = vmlaq_s32(qsum_vec[t], lo, sl);
                        qsum_vec[t] = vmlaq_s32(qsum_vec[t], hi, sh);
                    }
                }
                // SAFETY: d/dmin offsets inside block.
                let (dw, dwmin) = unsafe { (load_scale(rp.add(wb)), load_scale(rp.add(wb + 2))) };
                let mut qsum = [0i32; 4];
                let mut bias = [0i32; 4];
                let mut yds = [0f32; 4];
                for t in 0..4 {
                    qsum[t] = vaddvq_s32(qsum_vec[t]);
                    // SAFETY: t < 4 and t0 + t < tokens.
                    let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                    // SAFETY: complete Q8_K block.
                    let bp = unsafe { q8k_bsum_pairs(xb) };
                    bias[t] = qk_bias(&mn, &bp);
                    // SAFETY: register-only NEON operation on validated operands.
                    yds[t] = unsafe { load_f32_le(xb) };
                }
                // SAFETY: register-only NEON operation on validated operands.
                let yd = unsafe { f32x4_from(yds[0], yds[1], yds[2], yds[3]) };
                let wd = vmulq_n_f32(yd, dw);
                let wmin = vmulq_n_f32(yd, dwmin);
                // SAFETY: register-only NEON operation on validated operands.
                let qf = vcvtq_f32_s32(unsafe { i32x4_from(qsum[0], qsum[1], qsum[2], qsum[3]) });
                // SAFETY: register-only NEON operation on validated operands.
                let bf = vcvtq_f32_s32(unsafe { i32x4_from(bias[0], bias[1], bias[2], bias[3]) });
                acc = vaddq_f32(acc, vmulq_f32(wd, qf));
                acc = vsubq_f32(acc, vmulq_f32(wmin, bf));
            }
            let mut vals = [0f32; 4];
            // SAFETY: vals has 4 f32.
            unsafe { st_f32x4(vals.as_mut_ptr(), acc) };
            for t in 0..4 {
                out[(t0 + t) * row_count + idx] = vals[t];
            }
            idx += 1;
        }
        t0 += 4;
    }
    // The last one to three tokens: the one-token kernel.
    while t0 < tokens {
        let xrow = &xq[t0 * qrow..(t0 + 1) * qrow];
        let slot = &mut out[t0 * row_count..(t0 + 1) * row_count];
        // SAFETY: the same features, matrix and rows; `xrow` is one token.
        unsafe { matvec_q5_k(w, xrow, rows.clone(), slot) };
        t0 += 1;
    }
}

/// Q6_K x Q8_K GEMM: tiles of 16 to [`K_TILE`] tokens with four-row groups, plus the old
/// four-token path for token tails. For each block the four rows' unsigned
/// 0..63 weights are unpacked once into a lane-ordered 1024-byte stack buffer
/// and reused by all tokens; scales are decoded once per block. Four tokens
/// share each weight load and use by-element SDOTs (four per 16-element
/// group), one VMLA with the four row scales, and the existing bsums identity
/// corrects the -32 weight bias as exact i32. Per-block f32 updates keep the
/// scalar no-FMA order. Row and token tails use the scalar reference / old
/// four-token path.
///
/// # Safety
/// Requires `neon` + `dotprod`; validated Q6_K matrix and Q8_K activations.
#[allow(clippy::needless_range_loop)]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q6_k(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let nb = cols / QK_K;
    let qrow = nb * Q8_K_BLOCK_BYTES;
    let row_count = rows.len();
    let xp = xq.as_ptr();
    let out_p = out.as_mut_ptr();
    let mut t0 = 0usize;
    let mut wbuf = [0u8; 1024];
    while t0 + 16 <= tokens {
        let tile = ((tokens - t0) / 16 * 16).min(K_TILE);
        let mut idx = 0usize;
        while idx + 4 <= row_count {
            let r0 = w.row(rows.start + idx);
            let r1 = w.row(rows.start + idx + 1);
            let r2 = w.row(rows.start + idx + 2);
            let r3 = w.row(rows.start + idx + 3);
            let rp = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
            let mut acc = [vdupq_n_f32(0.0); K_TILE];
            for b in 0..nb {
                let wb = b * Q6K_BLOCK;
                let mut scales = [[0i32; 16]; 4];
                for r in 0..4 {
                    for i in 0..16 {
                        // SAFETY: scales at bytes 192..208 of the block.
                        scales[r][i] = i32::from(unsafe { *rp[r].add(wb + 192 + i) } as i8);
                    }
                }
                let scv: [int32x4_t; 16] = core::array::from_fn(|c| {
                    // SAFETY: register-only vector construction.
                    unsafe { i32x4_from(scales[0][c], scales[1][c], scales[2][c], scales[3][c]) }
                });
                // SAFETY: d/dmin offsets inside validated row blocks.
                let dvec = unsafe {
                    load_scales4(
                        rp[0].add(wb + 208),
                        rp[1].add(wb + 208),
                        rp[2].add(wb + 208),
                        rp[3].add(wb + 208),
                    )
                };
                // SAFETY: `wbuf` is 1024 bytes and the four rows have a
                // complete Q6_K block at `wb`.
                unsafe { unpack_q6_k_block4(rp, wb, wbuf.as_mut_ptr()) };
                for tg in 0..tile / 4 {
                    let mut qsum = [vdupq_n_s32(0); 4];
                    for c in 0..16 {
                        let wp = wbuf.as_ptr();
                        // SAFETY: `c < 16`, so c*64+63 < 1024 = wbuf.len().
                        let (w0, w1, w2, w3) = unsafe {
                            (
                                load_s8x16(wp.add(c * 64)),
                                load_s8x16(wp.add(c * 64 + 16)),
                                load_s8x16(wp.add(c * 64 + 32)),
                                load_s8x16(wp.add(c * 64 + 48)),
                            )
                        };
                        let z = vdupq_n_s32(0);
                        for ti in 0..4 {
                            let tt = t0 + tg * 4 + ti;
                            // SAFETY: tt < tokens; the activation block and
                            // 16 activation bytes at +4+c*16 are in `xq`.
                            let xa = unsafe {
                                load_s8x16(xp.add(tt * qrow + b * Q8_K_BLOCK_BYTES + 4 + c * 16))
                            };
                            // SAFETY: register-only by-element SDOTs.
                            let v = unsafe {
                                let v = sdot_lane::<0>(z, w0, xa);
                                let v = sdot_lane::<1>(v, w1, xa);
                                let v = sdot_lane::<2>(v, w2, xa);
                                sdot_lane::<3>(v, w3, xa)
                            };
                            qsum[ti] = vmlaq_s32(qsum[ti], v, scv[c]);
                        }
                    }
                    for ti in 0..4 {
                        let tt = t0 + tg * 4 + ti;
                        // SAFETY: tt < tokens and b < nb; `xb` points at a
                        // complete 292-byte Q8_K block with bsums at +260.
                        let (yd, b0, b1, b2, b3) = unsafe {
                            let xb = xp.add(tt * qrow + b * Q8_K_BLOCK_BYTES);
                            let blo = vreinterpretq_s16_u8(ld_u8x16(xb.add(260)));
                            let bhi = vreinterpretq_s16_u8(ld_u8x16(xb.add(276)));
                            (
                                load_f32_le(xb),
                                vmovl_s16(vget_low_s16(blo)),
                                vmovl_s16(vget_high_s16(blo)),
                                vmovl_s16(vget_low_s16(bhi)),
                                vmovl_s16(vget_high_s16(bhi)),
                            )
                        };
                        let mut corr = vdupq_n_s32(0);
                        corr = vmlaq_laneq_s32::<0>(corr, scv[0], b0);
                        corr = vmlaq_laneq_s32::<1>(corr, scv[1], b0);
                        corr = vmlaq_laneq_s32::<2>(corr, scv[2], b0);
                        corr = vmlaq_laneq_s32::<3>(corr, scv[3], b0);
                        corr = vmlaq_laneq_s32::<0>(corr, scv[4], b1);
                        corr = vmlaq_laneq_s32::<1>(corr, scv[5], b1);
                        corr = vmlaq_laneq_s32::<2>(corr, scv[6], b1);
                        corr = vmlaq_laneq_s32::<3>(corr, scv[7], b1);
                        corr = vmlaq_laneq_s32::<0>(corr, scv[8], b2);
                        corr = vmlaq_laneq_s32::<1>(corr, scv[9], b2);
                        corr = vmlaq_laneq_s32::<2>(corr, scv[10], b2);
                        corr = vmlaq_laneq_s32::<3>(corr, scv[11], b2);
                        corr = vmlaq_laneq_s32::<0>(corr, scv[12], b3);
                        corr = vmlaq_laneq_s32::<1>(corr, scv[13], b3);
                        corr = vmlaq_laneq_s32::<2>(corr, scv[14], b3);
                        corr = vmlaq_laneq_s32::<3>(corr, scv[15], b3);
                        // SAFETY: exact i32 identity: unsigned dot minus
                        // 32 * Σ scale[c] * bsum[c]; bound < 4e8, no overflow.
                        let qsigned = vsubq_s32(qsum[ti], vmulq_n_s32(corr, 32));
                        let qf = vcvtq_f32_s32(qsigned);
                        let wd = vmulq_n_f32(dvec, yd);
                        acc[tg * 4 + ti] = vaddq_f32(acc[tg * 4 + ti], vmulq_f32(wd, qf));
                    }
                }
            }
            for t in 0..tile {
                // SAFETY: out has tokens * row_count entries; four contiguous
                // rows for token t0 + t starting at idx are in bounds.
                unsafe { st_f32x4(out_p.add((t0 + t) * row_count + idx), acc[t]) };
            }
            idx += 4;
        }
        while idx < row_count {
            let row = w.row(rows.start + idx);
            for t in 0..tile {
                out[(t0 + t) * row_count + idx] =
                    // SAFETY: a whole row, and token `t0 + t` < tokens.
                    unsafe { dot_row_q6_k_sdot(row.as_ptr(), xp.add((t0 + t) * qrow), nb) };
            }
            idx += 1;
        }
        t0 += tile;
    }
    while t0 + 4 <= tokens {
        let mut idx = 0usize;
        while idx < row_count {
            let row = w.row(rows.start + idx);
            let rp = row.as_ptr();
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..nb {
                let wb = b * Q6K_BLOCK;
                let mut scales = [0i32; 16];
                for i in 0..16 {
                    // SAFETY: scales at bytes 192..208 of block.
                    scales[i] = i32::from(unsafe { *rp.add(wb + 192 + i) } as i8);
                }
                let mut qsum_vec = [vdupq_n_s32(0); 4];
                let z = vdupq_n_s32(0);
                for half in 0..2 {
                    let sc_base = half * 8;
                    for lh in 0..2 {
                        let l0 = lh * 16;
                        let is = lh;
                        // SAFETY: weight unpack offsets inside validated row block.
                        let (q1, q2, q3, q4) = unsafe {
                            unpack_q6k_group(
                                ld_u8x16(rp.add(wb + half * 64 + l0)),
                                ld_u8x16(rp.add(wb + half * 64 + 32 + l0)),
                                ld_u8x16(rp.add(wb + 128 + half * 32 + l0)),
                            )
                        };
                        let s1 = vdupq_n_s32(scales[sc_base + is]);
                        let s2 = vdupq_n_s32(scales[sc_base + is + 2]);
                        let s3 = vdupq_n_s32(scales[sc_base + is + 4]);
                        let s4 = vdupq_n_s32(scales[sc_base + is + 6]);
                        for t in 0..4 {
                            // SAFETY: t < 4 and t0 + t < tokens.
                            let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                            // SAFETY: activation offsets inside validated Q8_K block.
                            let (x1, x2, x3, x4) = unsafe {
                                (
                                    load_s8x16(xb.add(4 + half * 128 + l0)),
                                    load_s8x16(xb.add(4 + half * 128 + l0 + 32)),
                                    load_s8x16(xb.add(4 + half * 128 + l0 + 64)),
                                    load_s8x16(xb.add(4 + half * 128 + l0 + 96)),
                                )
                            };
                            // SAFETY: register-only NEON operation on validated operands.
                            let (d1, d2, d3, d4) = unsafe {
                                (
                                    sdot(z, q1, x1),
                                    sdot(z, q2, x2),
                                    sdot(z, q3, x3),
                                    sdot(z, q4, x4),
                                )
                            };
                            let v = qsum_vec[t];
                            let v = vmlaq_s32(v, d1, s1);
                            let v = vmlaq_s32(v, d2, s2);
                            let v = vmlaq_s32(v, d3, s3);
                            qsum_vec[t] = vmlaq_s32(v, d4, s4);
                        }
                    }
                }
                // SAFETY: d offset at 208..210 inside block.
                let dw = unsafe { load_scale(rp.add(wb + 208)) };
                let mut qsum = [0i32; 4];
                let mut yds = [0f32; 4];
                for t in 0..4 {
                    qsum[t] = vaddvq_s32(qsum_vec[t]);
                    // SAFETY: t < 4 and t0 + t < tokens.
                    let xb = unsafe { xp.add((t0 + t) * qrow + b * Q8_K_BLOCK_BYTES) };
                    // SAFETY: block start valid.
                    yds[t] = unsafe { load_f32_le(xb) };
                }
                // SAFETY: register-only NEON operation on validated operands.
                let yd = unsafe { f32x4_from(yds[0], yds[1], yds[2], yds[3]) };
                let wd = vmulq_n_f32(yd, dw);
                // SAFETY: register-only NEON operation on validated operands.
                let qf = vcvtq_f32_s32(unsafe { i32x4_from(qsum[0], qsum[1], qsum[2], qsum[3]) });
                acc = vaddq_f32(acc, vmulq_f32(wd, qf));
            }
            let mut vals = [0f32; 4];
            // SAFETY: vals has 4 f32.
            unsafe { st_f32x4(vals.as_mut_ptr(), acc) };
            for t in 0..4 {
                out[(t0 + t) * row_count + idx] = vals[t];
            }
            idx += 1;
        }
        t0 += 4;
    }
    // The last one to three tokens: the one-token kernel.
    while t0 < tokens {
        let xrow = &xq[t0 * qrow..(t0 + 1) * qrow];
        let slot = &mut out[t0 * row_count..(t0 + 1) * row_count];
        // SAFETY: the same features, matrix and rows; `xrow` is one token.
        unsafe { matvec_q6_k(w, xrow, rows.clone(), slot) };
        t0 += 1;
    }
}

// ------------------------------------------------------------ quantize

/// GGML `quantize_row_q8_0_reference` with NEON, bit-identical to
/// `backend_scalar::quantize_row_q8_0` for finite inputs; blocks with any
/// non-finite value delegate to the scalar loop.
///
/// # Safety
/// Requires `neon`; `x.len()` is a multiple of 32 and `out.len() ==
/// x.len() / 32 * 34`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn quantize_row_q8_0(x: &[f32], out: &mut [u8]) {
    for (xb, ob) in x
        .chunks_exact(QK)
        .zip(out.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let xp = xb.as_ptr();
        let (v0, v1, v2, v3, v4, v5, v6, v7);
        // SAFETY: `xb` is a QK-element chunk (32 f32, 16-byte readable).
        unsafe {
            v0 = load_f32x4(xp);
            v1 = load_f32x4(xp.add(4));
            v2 = load_f32x4(xp.add(8));
            v3 = load_f32x4(xp.add(12));
            v4 = load_f32x4(xp.add(16));
            v5 = load_f32x4(xp.add(20));
            v6 = load_f32x4(xp.add(24));
            v7 = load_f32x4(xp.add(28));
        }
        let mut m0 = vabsq_f32(v0);
        let mut m1 = vabsq_f32(v1);
        let m2 = vabsq_f32(v2);
        let m3 = vabsq_f32(v3);
        let m4 = vabsq_f32(v4);
        let m5 = vabsq_f32(v5);
        let m6 = vabsq_f32(v6);
        let m7 = vabsq_f32(v7);
        m0 = vmaxq_f32(m0, m2);
        m1 = vmaxq_f32(m1, m3);
        let m01 = vmaxq_f32(
            vmaxq_f32(m0, m1),
            vmaxq_f32(vmaxq_f32(m4, m5), vmaxq_f32(m6, m7)),
        );
        let amax = vmaxvq_f32(vmaxq_f32(m01, vdupq_n_f32(0.0)));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        if !amax.is_finite() || !d.is_finite() || !id.is_finite() {
            // Special values (inf/NaN) or a subnormal scale whose reciprocal
            // overflows: delegate so saturating scalar casts match exactly.
            backend_scalar::quantize_row_q8_0(xb, ob);
            continue;
        }
        ob[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let vid = vdupq_n_f32(id);
        let vs = [v0, v1, v2, v3, v4, v5, v6, v7];
        for (half, vs) in vs.chunks_exact(4).enumerate() {
            let i0 = vcvtaq_s32_f32(vmulq_f32(vs[0], vid));
            let i1 = vcvtaq_s32_f32(vmulq_f32(vs[1], vid));
            let i2 = vcvtaq_s32_f32(vmulq_f32(vs[2], vid));
            let i3 = vcvtaq_s32_f32(vmulq_f32(vs[3], vid));
            let s01 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
            let s23 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
            let bytes = vcombine_s8(vmovn_s16(s01), vmovn_s16(s23));
            let off = 2 + half * 16;
            // SAFETY: `ob` is a 34-byte block; half 0 writes 2..18, half 1
            // writes 18..34.
            unsafe { st_s8x16(ob.as_mut_ptr().add(off).cast::<i8>(), bytes) };
        }
    }
}

// ---------------------------------------------------------- norms / math
/// Round-to-nearest-even with the GGML magic-add bit trick, applied to a
/// vector of already-scaled f32 values, then clamped to `<= 127`. Matches
/// `backend_scalar::nearest_int(v).min(127)` bit-for-bit (same f32 multiply
/// and add order, no FMA).
///
/// # Safety
/// Requires `neon`; operands are register values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn nearest_int127(iscale: float32x4_t, v: float32x4_t) -> int32x4_t {
    let magic = vdupq_n_f32(12_582_912.0);
    // Same two f32 operations as the scalar helper: `iscale * v`, then add
    // the magic constant; no FMA contraction.
    let scaled = vmulq_f32(iscale, v);
    let shifted = vaddq_f32(scaled, magic);
    let bits = vreinterpretq_s32_f32(shifted);
    let masked = vandq_s32(bits, vdupq_n_s32(0x007f_ffff));
    let n = vsubq_s32(masked, vdupq_n_s32(0x0040_0000));
    vminq_s32(n, vdupq_n_s32(127))
}

/// GGML `quantize_row_q8_K_ref` with NEON, bit-identical to
/// `backend_scalar::quantize_row_q8_k`: the same max search (first value with
/// the largest magnitude), `iscale = -127 / signed_max`, `d = 1 / iscale`,
/// magic-add nearest-int rounding, `min(127)`, zero-block fill and i16 group
/// `bsums`. Blocks with non-finite inputs or non-finite/overflowing `d` /
/// `iscale` delegate to the scalar loop, so special values match exactly.
///
/// # Safety
/// Requires `neon`; `x.len()` is a multiple of 256 and `out.len() ==
/// x.len() / 256 * 292`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn quantize_row_q8_k(x: &[f32], out: &mut [u8]) {
    for (xb, ob) in x
        .chunks_exact(QK_K)
        .zip(out.chunks_exact_mut(Q8_K_BLOCK_BYTES))
    {
        let xp = xb.as_ptr();
        let mut abs_sum = vdupq_n_f32(0.0);
        let mut amax = vdupq_n_f32(0.0);
        for g in 0..16 {
            // SAFETY: xb is 256 f32; g*16 + 12 + 4 <= 256.
            let v0 = unsafe { load_f32x4(xp.add(g * 16)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v1 = unsafe { load_f32x4(xp.add(g * 16 + 4)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v2 = unsafe { load_f32x4(xp.add(g * 16 + 8)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v3 = unsafe { load_f32x4(xp.add(g * 16 + 12)) };
            let ax0 = vabsq_f32(v0);
            let ax1 = vabsq_f32(v1);
            let ax2 = vabsq_f32(v2);
            let ax3 = vabsq_f32(v3);
            abs_sum = vaddq_f32(abs_sum, vaddq_f32(vaddq_f32(ax0, ax1), vaddq_f32(ax2, ax3)));
            let m01 = vmaxq_f32(ax0, ax1);
            let m23 = vmaxq_f32(ax2, ax3);
            amax = vmaxq_f32(amax, vmaxq_f32(m01, m23));
        }
        let total = vaddvq_f32(abs_sum);
        let amax_s = vmaxvq_f32(amax);
        if !total.is_finite() || !amax_s.is_finite() {
            backend_scalar::quantize_row_q8_k(xb, ob);
            continue;
        }
        if amax_s == 0.0 {
            ob.fill(0);
            continue;
        }
        // Reproduce the scalar first-maximum selection exactly (important
        // when +x and -x tie for the largest magnitude: the sign decides the
        // direction of the quantizer).
        let mut signed_max = 0f32;
        for &v in xb {
            if v.abs() == amax_s {
                signed_max = v;
                break;
            }
        }
        let iscale = -127.0f32 / signed_max;
        let d = 1.0f32 / iscale;
        if !iscale.is_finite() || !d.is_finite() {
            backend_scalar::quantize_row_q8_k(xb, ob);
            continue;
        }
        let vis = vdupq_n_f32(iscale);
        for g in 0..16 {
            // SAFETY: xb is 256 f32; g*16 + 12 + 4 <= 256.
            let v = unsafe { load_f32x4(xp.add(g * 16)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v1 = unsafe { load_f32x4(xp.add(g * 16 + 4)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v2 = unsafe { load_f32x4(xp.add(g * 16 + 8)) };
            // SAFETY: register-only NEON operation on validated operands.
            let v3 = unsafe { load_f32x4(xp.add(g * 16 + 12)) };
            // SAFETY: register-only NEON operation on validated operands.
            let i0 = unsafe { nearest_int127(vis, v) };
            // SAFETY: register-only NEON operation on validated operands.
            let i1 = unsafe { nearest_int127(vis, v1) };
            // SAFETY: register-only NEON operation on validated operands.
            let i2 = unsafe { nearest_int127(vis, v2) };
            // SAFETY: register-only NEON operation on validated operands.
            let i3 = unsafe { nearest_int127(vis, v3) };
            let s01 = vcombine_s16(vmovn_s32(i0), vmovn_s32(i1));
            let s23 = vcombine_s16(vmovn_s32(i2), vmovn_s32(i3));
            let bytes = vcombine_s8(vmovn_s16(s01), vmovn_s16(s23));
            // `bytes` holds 16 signed i8 quant values at qs[g*16..g*16+16].
            // Sum them in i16, matching the scalar group `bsums` loop.
            let bsum: i16 = vaddvq_s16(vpaddlq_s8(bytes));
            // SAFETY: qs is 256 bytes at ob+4, bsums are 32 bytes at ob+260.
            unsafe {
                st_s8x16(ob.as_mut_ptr().add(4 + g * 16).cast::<i8>(), bytes);
            }
            let bb = bsum.to_le_bytes();
            let bo = 4 + QK_K + 2 * g;
            ob[bo] = bb[0];
            ob[bo + 1] = bb[1];
        }
        ob[..4].copy_from_slice(&d.to_le_bytes());
    }
}

/// RMSNorm: `out = x / sqrt(mean(x²) + eps) * weight`. The sum of squares is
/// accumulated in NEON FMA lanes (order differs from scalar); the scale and
/// per-element `(x * scale) * weight` follow the scalar arithmetic.
///
/// # Safety
/// Requires `neon`; `out.len() == x.len() == weight.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let xp = x.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n, so both 4-lane loads are inside `x`.
        unsafe {
            let a = load_f32x4(xp.add(i));
            let b = load_f32x4(xp.add(i + 4));
            acc0 = vfmaq_f32(acc0, a, a);
            acc1 = vfmaq_f32(acc1, b, b);
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let a = load_f32x4(xp.add(i));
            acc0 = vfmaq_f32(acc0, a, a);
        }
        i += 4;
    }
    let mut ss = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        ss += x[i] * x[i];
        i += 1;
    }
    let scale = 1.0 / sqrtf(ss / n as f32 + eps);
    let vs = vdupq_n_f32(scale);
    let op = out.as_mut_ptr();
    let wp = weight.as_ptr();
    i = 0;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for all three slices.
        unsafe {
            let xv = load_f32x4(xp.add(i));
            let wv = load_f32x4(wp.add(i));
            let r = vmulq_f32(vmulq_f32(xv, vs), wv);
            st_f32x4(op.add(i), r);
        }
        i += 4;
    }
    while i < n {
        out[i] = x[i] * scale * weight[i];
        i += 1;
    }
}

/// Vectorised `exp(f32)` matching the scalar Cody–Waite algorithm: range
/// reduction by `LN_2`, degree-7 Taylor polynomial, two-step `2^k` scaling,
/// with the same overflow/underflow thresholds (`> 88.72` -> inf,
/// `< -103.97` -> 0, NaN propagates).
///
/// # Safety
/// `neon` must be available (register-only function).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn exp_ps(x: float32x4_t) -> float32x4_t {
    // SAFETY: `neon` is enabled.
    unsafe { exp_ps_n::<1, false, false>([x])[0] }
}

/// Largest magnitude for which `2^k * p` is a normal number whatever `p`,
/// so that the scaling is an integer add into the exponent of `p`.
const EXP_DIRECT_LIMIT: f32 = 86.0;

/// [`exp_ps`] of `N` vectors, each step done for all of them before the next,
/// so that their long chains of dependent operations overlap.
///
/// `NONPOS` says that no lane is above zero (or that only a NaN result is
/// possible): `x / LN_2` is then a multiply by `1 / LN_2`. That rounds `k`
/// differently for 21 such `f32`, and the softmax bits are still the same for
/// each (`tests/phase28_review2_kernels.rs`). Above zero, the SiLU bits differ
/// between the two for exactly [`SILU_NEEDS_DIVIDE`].
///
/// `FAST` lets a batch whose lanes are all within [`EXP_DIRECT_LIMIT`] skip
/// the two-step scaling and the overflow and underflow selects. The bits are
/// the same: both multiplies are then exact.
///
/// # Safety
/// `neon` must be available (register-only function).
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
unsafe fn exp_ps_n<const N: usize, const NONPOS: bool, const FAST: bool>(
    x: [float32x4_t; N],
) -> [float32x4_t; N] {
    const LN2: f32 = core::f32::consts::LN_2;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let mut k = [vdupq_n_s32(0); N];
    let mut r = x;
    for i in 0..N {
        let kf = if NONPOS {
            vmulq_f32(x[i], vdupq_n_f32(core::f32::consts::LOG2_E))
        } else {
            vdivq_f32(x[i], vdupq_n_f32(LN2))
        };
        // FCVTAS: round to nearest, ties away from zero == scalar `kf ± 0.5` cast.
        k[i] = vcvtaq_s32_f32(kf);
    }
    for i in 0..N {
        let kf = vcvtq_f32_s32(k[i]);
        // `LN2_HI` has few enough bits that `kf * LN2_HI` is exact, so the
        // fused subtract rounds as a multiply and a subtract do.
        let hi = vfmsq_f32(x[i], kf, vdupq_n_f32(LN2_HI));
        r[i] = vsubq_f32(hi, vmulq_f32(kf, vdupq_n_f32(LN2_LO)));
    }
    let mut p = [vdupq_n_f32(1.0 / 5040.0); N];
    for c in [
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        for i in 0..N {
            p[i] = vaddq_f32(vmulq_f32(p[i], r[i]), vdupq_n_f32(c));
        }
    }
    if FAST {
        // False for a NaN, which takes the long way.
        let mut near = vdupq_n_u32(u32::MAX);
        for i in 0..N {
            near = vandq_u32(near, vcaleq_f32(x[i], vdupq_n_f32(EXP_DIRECT_LIMIT)));
        }
        if vminvq_u32(near) != 0 {
            for i in 0..N {
                let bits = vreinterpretq_s32_f32(p[i]);
                p[i] = vreinterpretq_f32_s32(vaddq_s32(bits, vshlq_n_s32::<23>(k[i])));
            }
            return p;
        }
    }
    let bias = vdupq_n_s32(127);
    for i in 0..N {
        // Arithmetic shift right == floor(k/2); both halves stay well inside
        // normal exponent range for the thresholds below.
        let k1 = vshrq_n_s32::<1>(k[i]);
        let k2 = vsubq_s32(k[i], k1);
        let scale = |k| vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(k, bias)));
        let res = vmulq_f32(vmulq_f32(p[i], scale(k1)), scale(k2));
        let inf = vcgtq_f32(x[i], vdupq_n_f32(88.72));
        let zero = vcltq_f32(x[i], vdupq_n_f32(-103.97));
        let res = vbslq_f32(inf, vdupq_n_f32(f32::INFINITY), res);
        p[i] = vbslq_f32(zero, vdupq_n_f32(0.0), res);
    }
    p
}

/// [`compute::kv::weights_scalar`] with NEON.
///
/// # Safety
/// Requires `neon`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn weights(x: &mut [f32], floor: f32) -> (f32, f32) {
    let n = x.len();
    let p = x.as_mut_ptr();
    let inf = vdupq_n_f32(f32::INFINITY);
    let least = vdupq_n_f32(f32::NEG_INFINITY);
    let mut most = vdupq_n_f32(floor);
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        let v = unsafe { ld_f32x4(p.add(i)) };
        // `|v| < inf` is false for a NaN too.
        most = vmaxq_f32(most, vbslq_f32(vcaltq_f32(v, inf), v, least));
        i += 4;
    }
    let mut top = vmaxvq_f32(most);
    for &v in &x[i..] {
        if v.is_finite() {
            top = top.max(v);
        }
    }
    let tops = vdupq_n_f32(top);
    let mut sums = vdupq_n_f32(0.0);
    let p = x.as_mut_ptr();
    i = 0;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n and the caller has `neon`.
        unsafe {
            let v: [float32x4_t; 4] = core::array::from_fn(|c| ld_f32x4(p.add(i + 4 * c)));
            let below = core::array::from_fn(|c| vsubq_f32(v[c], tops));
            let e = exp_ps_n::<4, true, true>(below);
            for c in 0..4 {
                let kept = vandq_u32(vreinterpretq_u32_f32(e[c]), vcaltq_f32(v[c], inf));
                let w = vreinterpretq_f32_u32(kept);
                st_f32x4(p.add(i + 4 * c), w);
                sums = vaddq_f32(sums, w);
            }
        }
        i += 16;
    }
    let mut sum = vaddvq_f32(sums);
    for v in &mut x[i..] {
        *v = if v.is_finite() {
            compute::math::expf(*v - top)
        } else {
            0.0
        };
        sum += *v;
    }
    (top, sum)
}

/// In-place numerically stable softmax using [`exp_ps`].
///
/// # Safety
/// Requires `neon`; `x` is a valid mutable slice.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn softmax(x: &mut [f32]) {
    // SAFETY: the caller's features and slice.
    unsafe {
        if crate::fast_exp() {
            softmax_impl::<true, true>(x);
        } else {
            softmax_impl::<false, true>(x);
        }
    }
}

/// [`softmax`], returning the sum of the exponentials; without `NORMALIZE`
/// they are left undivided. `FAST` takes the shorter `exp` and reads the maximum four
/// vectors at a time, with the same results.
///
/// # Safety
/// As [`softmax`].
#[target_feature(enable = "neon")]
unsafe fn softmax_impl<const FAST: bool, const NORMALIZE: bool>(x: &mut [f32]) -> f32 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let p = x.as_mut_ptr();
    let mut vmax = vdupq_n_f32(f32::NEG_INFINITY);
    let mut i = 0usize;
    if FAST {
        let mut four = [vmax; 4];
        while i + 16 <= n {
            for (c, m) in four.iter_mut().enumerate() {
                // SAFETY: i + 16 <= n.
                unsafe { *m = vmaxq_f32(*m, ld_f32x4(p.add(i + 4 * c))) };
            }
            i += 16;
        }
        vmax = vmaxq_f32(vmaxq_f32(four[0], four[1]), vmaxq_f32(four[2], four[3]));
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe { vmax = vmaxq_f32(vmax, ld_f32x4(p.add(i))) };
        i += 4;
    }
    let mut max = vmaxvq_f32(vmax);
    while i < n {
        max = max.max(x[i]);
        i += 1;
    }
    let vmaxb = vdupq_n_f32(max);
    let mut vsum = vdupq_n_f32(0.0);
    i = 0;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n.
        unsafe {
            let v = core::array::from_fn(|c| vsubq_f32(ld_f32x4(p.add(i + 4 * c)), vmaxb));
            // Each value minus the largest is at most zero.
            for (c, e) in exp_ps_n::<4, true, FAST>(v).into_iter().enumerate() {
                st_f32x4(p.add(i + 4 * c), e);
                vsum = vaddq_f32(vsum, e);
            }
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let v = vsubq_f32(ld_f32x4(p.add(i)), vmaxb);
            let e = exp_ps_n::<1, true, FAST>([v])[0];
            st_f32x4(p.add(i), e);
            vsum = vaddq_f32(vsum, e);
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(vsum);
    while i < n {
        let e = expf(x[i] - max);
        x[i] = e;
        sum += e;
        i += 1;
    }
    if !NORMALIZE {
        return sum;
    }
    let inv = 1.0 / sum;
    let vinv = vdupq_n_f32(inv);
    i = 0;
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            let v = ld_f32x4(p.add(i));
            st_f32x4(p.add(i), vmulq_f32(v, vinv));
        }
        i += 4;
    }
    while i < n {
        x[i] *= inv;
        i += 1;
    }
    sum
}

/// Vector dot product, four NEON FMA accumulators.
///
/// # Safety
/// Requires `neon`; `a.len() == b.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n for both slices.
        unsafe {
            a0 = vfmaq_f32(a0, load_f32x4(ap.add(i)), load_f32x4(bp.add(i)));
            a1 = vfmaq_f32(a1, load_f32x4(ap.add(i + 4)), load_f32x4(bp.add(i + 4)));
            a2 = vfmaq_f32(a2, load_f32x4(ap.add(i + 8)), load_f32x4(bp.add(i + 8)));
            a3 = vfmaq_f32(a3, load_f32x4(ap.add(i + 12)), load_f32x4(bp.add(i + 12)));
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n.
        unsafe {
            a0 = vfmaq_f32(a0, load_f32x4(ap.add(i)), load_f32x4(bp.add(i)));
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// The only two `g` for which `g / (1 + exp(-g))` changes when [`exp_ps_n`]
/// multiplies by `1 / LN_2` (found by trying every `f32`).
const SILU_NEEDS_DIVIDE: [u32; 2] = [0xC115_B844, 0xC12B_E687];

/// In-place SwiGLU `gate[i] = gate[i] / (1 + exp(-gate[i])) * up[i]` with the
/// vectorised exp; the scalar tail uses `backend_scalar::expf`.
///
/// # Safety
/// Requires `neon`; `gate.len() == up.len()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn silu_mul(gate: &mut [f32], up: &[f32]) {
    // SAFETY: the caller's features and lengths.
    unsafe {
        if crate::fast_exp() {
            silu_mul_impl::<true>(gate, up);
        } else {
            silu_mul_impl::<false>(gate, up);
        }
    }
}

/// [`silu_mul`]; `FAST` takes the shorter `exp`, and finds the gates that
/// need the divide by a band around them instead of by their two bit
/// patterns. In the band every gate takes the divide, which is the reference.
///
/// # Safety
/// As [`silu_mul`].
#[target_feature(enable = "neon")]
unsafe fn silu_mul_impl<const FAST: bool>(gate: &mut [f32], up: &[f32]) {
    let n = gate.len();
    let gp = gate.as_mut_ptr();
    let up_ptr = up.as_ptr();
    let one = vdupq_n_f32(1.0);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n for both slices.
        unsafe {
            let g: [float32x4_t; 4] = core::array::from_fn(|c| ld_f32x4(gp.add(i + 4 * c)));
            // The exponentials are worked out with a multiply where the
            // divide would not change a bit of the result.
            let rare = if FAST {
                // Both gates of `SILU_NEEDS_DIVIDE` are within 1 of -10.
                g.map(|g| vcaltq_f32(vaddq_f32(g, vdupq_n_f32(10.0)), vdupq_n_f32(1.0)))
            } else {
                g.map(|g| {
                    let bits = vreinterpretq_u32_f32(g);
                    vorrq_u32(
                        vceqq_u32(bits, vdupq_n_u32(SILU_NEEDS_DIVIDE[0])),
                        vceqq_u32(bits, vdupq_n_u32(SILU_NEEDS_DIVIDE[1])),
                    )
                })
            };
            let rare = vorrq_u32(vorrq_u32(rare[0], rare[1]), vorrq_u32(rare[2], rare[3]));
            let neg = g.map(|g| vnegq_f32(g));
            let e = if vmaxvq_u32(rare) == 0 {
                exp_ps_n::<4, true, FAST>(neg)
            } else {
                exp_ps_n::<4, false, FAST>(neg)
            };
            for c in 0..4 {
                let silu = vdivq_f32(g[c], vaddq_f32(one, e[c]));
                st_f32x4(
                    gp.add(i + 4 * c),
                    vmulq_f32(silu, ld_f32x4(up_ptr.add(i + 4 * c))),
                );
            }
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n for both slices.
        unsafe {
            let g = ld_f32x4(gp.add(i));
            let u = ld_f32x4(up_ptr.add(i));
            let e = exp_ps(vnegq_f32(g));
            let silu = vdivq_f32(g, vaddq_f32(one, e));
            st_f32x4(gp.add(i), vmulq_f32(silu, u));
        }
        i += 4;
    }
    while i < n {
        let g = gate[i];
        gate[i] = g / (1.0 + expf(-g)) * up[i];
        i += 1;
    }
}

/// Causal depthwise conv + SiLU across channels (kernel == 4, so history
/// length 3). Each NEON lane is one independent channel: weights are loaded
/// with LD4 (tap-major) and history/state with LD3/ST3 (channel-major
/// `[channel][3]`). Per-channel arithmetic is exactly the scalar default:
/// `sum = 0; sum += h0*w0; sum += h1*w1; sum += h2*w2; sum += x*w3` using
/// separate `vmulq`+`vaddq` (no FMA), followed by SiLU with [`exp_ps`], which
/// equals the scalar `expf` for every input but a NaN's payload, so data and
/// state are bit-identical to the scalar implementation. Odd tails up to 3
/// channels run scalar.
///
/// # Safety
/// Requires `neon`; `channels > 0`, `data.len() >= channels`,
/// `weights.len() == channels * 4`, `state.len() >= channels * 3`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn conv_silu(
    data: &mut [f32],
    state: &mut [f32],
    weights: &[f32],
    channels: usize,
) {
    let dp = data.as_mut_ptr();
    let sp = state.as_mut_ptr();
    let wp = weights.as_ptr();
    let mut c = 0usize;
    while c + 4 <= channels {
        // SAFETY: c + 4 <= channels; the weights span [c*4, (c+4)*4),
        // history spans [c*3, (c+4)*3), and data spans [c, c+4).
        let (w0, w1, w2, w3, h0, h1, h2, x) = unsafe {
            let w = vld4q_f32(wp.add(c * 4));
            let h = vld3q_f32(sp.add(c * 3));
            let x = ld_f32x4(dp.add(c));
            (w.0, w.1, w.2, w.3, h.0, h.1, h.2, x)
        };
        // Same order and separate mul/add as conv_step (no FMA).
        let mut acc = vdupq_n_f32(0.0);
        acc = vaddq_f32(acc, vmulq_f32(h0, w0));
        acc = vaddq_f32(acc, vmulq_f32(h1, w1));
        acc = vaddq_f32(acc, vmulq_f32(h2, w2));
        acc = vaddq_f32(acc, vmulq_f32(x, w3));
        // SAFETY: c + 4 <= channels and state has at least channels*3.
        unsafe {
            vst3q_f32(sp.add(c * 3), float32x4x3_t(h1, h2, x));
            let e = exp_ps(vnegq_f32(acc));
            st_f32x4(dp.add(c), vdivq_f32(acc, vaddq_f32(vdupq_n_f32(1.0), e)));
        }
        c += 4;
    }
    while c < channels {
        // SAFETY: c < channels; kernel == 4 so each channel has 4 weights
        // and 3 history entries.
        let (x, h0, h1, h2, w0, w1, w2, w3) = unsafe {
            (
                *dp.add(c),
                *sp.add(c * 3),
                *sp.add(c * 3 + 1),
                *sp.add(c * 3 + 2),
                *wp.add(c * 4),
                *wp.add(c * 4 + 1),
                *wp.add(c * 4 + 2),
                *wp.add(c * 4 + 3),
            )
        };
        let mut sum = 0.0f32;
        sum += h0 * w0;
        sum += h1 * w1;
        sum += h2 * w2;
        sum += x * w3;
        // SAFETY: c < channels.
        unsafe {
            *sp.add(c * 3) = h1;
            *sp.add(c * 3 + 1) = h2;
            *sp.add(c * 3 + 2) = x;
            *dp.add(c) = sum / (1.0 + expf(-sum));
        }
        c += 1;
    }
}

/// Test-only wrapper to measure the vector exponential's error against
/// `backend_scalar::expf` lane by lane.
#[cfg(test)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exp_test(x: [f32; 4]) -> [f32; 4] {
    // SAFETY: `v` is a local 4-element array and `neon` is enabled.
    unsafe {
        let v = exp_ps(ld_f32x4(x.as_ptr()));
        let mut out = [0f32; 4];
        st_f32x4(out.as_mut_ptr(), v);
        out
    }
}

// ------------------------------------------------------ batched matmul

/// Maximum tokens accumulated together by a batched kernel tile. Bounds the
/// stack accumulator arrays; larger `tokens` are processed in tiles (all
/// arithmetic per token stays in the same order as single-token matvec).
const MATMUL_BATCH: usize = 16;

/// Batched F32 matmul: 4 tokens reuse each loaded weight vector. Per-token
/// FMA sequence and accumulator order equal [`matvec_f32`], so results are
/// bit-identical to token-by-token matvec.
///
/// # Safety
/// Requires `neon`; shapes as for [`matvec_f32`] with `out.len() == tokens *
/// rows.len()`, `x.len() == tokens * w.cols()`.
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn matmul_f32(
    w: &WeightMatrix<'_>,
    x: &[f32],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let row_count = rows.len();
    let xp = x.as_ptr();
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(4, tokens - t0);
        for idx in 0..row_count {
            let row = w.row(rows.start + idx);
            let rp = row.as_ptr();
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            let mut c = 0usize;
            while c + 16 <= cols {
                // SAFETY: c + 16 <= cols for every token row and the weight
                // row; tokens t0..t0+tile are inside `x`.
                unsafe {
                    let w0 = load_f32_bytes(rp.add(c * 4));
                    let w1 = load_f32_bytes(rp.add((c + 4) * 4));
                    let w2 = load_f32_bytes(rp.add((c + 8) * 4));
                    let w3 = load_f32_bytes(rp.add((c + 12) * 4));
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                        acc[k][1] = vfmaq_f32(acc[k][1], w1, load_f32x4(xb.add(4)));
                        acc[k][2] = vfmaq_f32(acc[k][2], w2, load_f32x4(xb.add(8)));
                        acc[k][3] = vfmaq_f32(acc[k][3], w3, load_f32x4(xb.add(12)));
                    }
                }
                c += 16;
            }
            while c + 4 <= cols {
                // SAFETY: c + 4 <= cols for all tokens and the weight row.
                unsafe {
                    let w0 = load_f32_bytes(rp.add(c * 4));
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                    }
                }
                c += 4;
            }
            for k in 0..tile {
                let mut sum = vaddvq_f32(vaddq_f32(
                    vaddq_f32(acc[k][0], acc[k][1]),
                    vaddq_f32(acc[k][2], acc[k][3]),
                ));
                let mut cc = c;
                while cc < cols {
                    // SAFETY: cc < cols and `row` holds `cols` f32 values.
                    sum += unsafe { load_f32_le(rp.add(cc * 4)) } * x[(t0 + k) * cols + cc];
                    cc += 1;
                }
                out[(t0 + k) * row_count + idx] = sum;
            }
        }
        t0 += tile;
    }
}

/// Batched F16 matmul with software widening + NEON FMA (widening is done
/// once per weight vector and reused across 4 token rows).
///
/// # Safety
/// Requires `neon`; shapes as for [`matmul_f32`].
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn matmul_f16_neon(
    w: &WeightMatrix<'_>,
    x: &[f32],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let row_count = rows.len();
    let xp = x.as_ptr();
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(4, tokens - t0);
        for idx in 0..row_count {
            let row = w.row(rows.start + idx);
            let rp = row.as_ptr();
            let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
            let mut c = 0usize;
            while c + 8 <= cols {
                let mut tmp = [0f32; 8];
                for (j, t) in tmp.iter_mut().enumerate() {
                    let off = (c + j) * 2;
                    // SAFETY: off + 2 <= cols * 2 == row.len().
                    let bits = unsafe { ld_u16(rp.add(off)) };
                    *t = f16_to_f32(bits);
                }
                // SAFETY: tmp has 8 f32; c + 8 <= cols for all token rows.
                unsafe {
                    let w0 = load_f32x4(tmp.as_ptr());
                    let w1 = load_f32x4(tmp.as_ptr().add(4));
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                        acc[k][1] = vfmaq_f32(acc[k][1], w1, load_f32x4(xb.add(4)));
                    }
                }
                c += 8;
            }
            while c + 4 <= cols {
                let mut tmp = [0f32; 4];
                for (j, t) in tmp.iter_mut().enumerate() {
                    let off = (c + j) * 2;
                    // SAFETY: off + 2 <= cols * 2.
                    let bits = unsafe { ld_u16(rp.add(off)) };
                    *t = f16_to_f32(bits);
                }
                // SAFETY: tmp has 4 f32; c + 4 <= cols.
                unsafe {
                    let w0 = load_f32x4(tmp.as_ptr());
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                    }
                }
                c += 4;
            }
            for k in 0..tile {
                let mut sum = vaddvq_f32(vaddq_f32(acc[k][0], acc[k][1]));
                let mut cc = c;
                while cc < cols {
                    let off = cc * 2;
                    // SAFETY: off + 2 <= cols * 2 == row.len().
                    let bits = unsafe { ld_u16(rp.add(off)) };
                    sum += f16_to_f32(bits) * x[(t0 + k) * cols + cc];
                    cc += 1;
                }
                out[(t0 + k) * row_count + idx] = sum;
            }
        }
        t0 += tile;
    }
}

/// Batched F16 matmul with hardware half->single widening (`FEAT_FP16`).
///
/// # Safety
/// Requires `neon` + `fp16`; shapes as for [`matmul_f32`].
#[target_feature(enable = "neon,fp16")]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn matmul_f16_fp16(
    w: &WeightMatrix<'_>,
    x: &[f32],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let cols = w.cols();
    let row_count = rows.len();
    let xp = x.as_ptr();
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(4, tokens - t0);
        for idx in 0..row_count {
            let row = w.row(rows.start + idx);
            let rp = row.as_ptr();
            let mut acc = [[vdupq_n_f32(0.0); 2]; 4];
            let mut c = 0usize;
            while c + 8 <= cols {
                // SAFETY: c + 8 <= cols; 16 bytes of halfs and 8 f32 readable.
                unsafe {
                    let raw = ld_u8x16(rp.add(c * 2));
                    let h = vreinterpretq_f16_u8(raw);
                    let w0 = vcvt_f32_f16(vget_low_f16(h));
                    let w1 = vcvt_high_f32_f16(h);
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                        acc[k][1] = vfmaq_f32(acc[k][1], w1, load_f32x4(xb.add(4)));
                    }
                }
                c += 8;
            }
            while c + 4 <= cols {
                // SAFETY: c + 4 <= cols; 8 bytes of halfs and 4 f32 readable.
                unsafe {
                    let raw = ld_u16x4(rp.add(c * 2).cast::<u16>());
                    let w0 = vcvt_f32_f16(vreinterpret_f16_u16(raw));
                    for k in 0..tile {
                        let xb = xp.add((t0 + k) * cols + c);
                        acc[k][0] = vfmaq_f32(acc[k][0], w0, load_f32x4(xb));
                    }
                }
                c += 4;
            }
            for k in 0..tile {
                let mut sum = vaddvq_f32(vaddq_f32(acc[k][0], acc[k][1]));
                let mut cc = c;
                while cc < cols {
                    let off = cc * 2;
                    // SAFETY: off + 2 <= cols * 2 == row.len().
                    let bits = unsafe { ld_u16(rp.add(off)) };
                    sum += f16_to_f32(bits) * x[(t0 + k) * cols + cc];
                    cc += 1;
                }
                out[(t0 + k) * row_count + idx] = sum;
            }
        }
        t0 += tile;
    }
}

/// Asks for the cache line at `p`; a hint, so any address is allowed.
///
/// The loops below read four rows side by side, and after one row's length
/// jump to the next four. Older cores (Apple A8) do not foresee that jump and
/// waited for memory about half the time, so the loops without dot product
/// ask for the same place in the next four rows.
#[inline(always)]
fn prefetch(p: *const u8) {
    // SAFETY: PRFM never faults and changes no register or memory contents.
    unsafe {
        asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, preserves_flags, readonly));
    }
}

/// Load one Q8_0 block as `(quants_lo, quants_hi, scale)`.
///
/// # Safety
/// `p` must be valid for 34 readable bytes and `neon` must be available.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_q8_block(p: *const u8) -> (int8x16_t, int8x16_t, f32) {
    // SAFETY: `p` points at a complete 34-byte Q8_0 block.
    unsafe { (load_s8x16(p.add(2)), load_s8x16(p.add(18)), load_scale(p)) }
}

/// The 32 values of the Q8_0 block at `p`.
///
/// # Safety
/// `p` must be valid for 34 readable bytes and `neon` must be available.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q8_pair(p: *const u8) -> (int8x16_t, int8x16_t) {
    // SAFETY: the values are bytes 2..34 of the block.
    unsafe { (load_s8x16(p.add(2)), load_s8x16(p.add(18))) }
}

/// Load one Q4_0 block as `(low_quants, high_quants, scale)`.
///
/// # Safety
/// `p` must be valid for 18 readable bytes and `neon` must be available.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_q4_block(p: *const u8) -> (int8x16_t, int8x16_t, f32) {
    // SAFETY: `p` points at a complete 18-byte Q4_0 block.
    unsafe {
        let (lo, hi) = unpack_q4_0(p.add(2));
        (lo, hi, load_scale(p))
    }
}

macro_rules! matmul_quant_body {
    ($load:ident, $block_sum:ident, $quad:ident, $feature:literal, $bb:expr, $ahead:expr, $name:ident) => {
        /// # Safety
        /// Requires the feature in the expansion (`neon` or
        /// `neon,dotprod`); shapes as for [`matmul_f32`], with weight blocks
        /// of `$bb` bytes and `xq` as Q8_0 activation rows. `$ahead` turns on
        /// [`prefetch`] of the next four rows.
        #[target_feature(enable = $feature)]
        pub(crate) unsafe fn $name(
            w: &WeightMatrix<'_>,
            xq: &[u8],
            tokens: usize,
            rows: Range<usize>,
            out: &mut [f32],
        ) {
            let cols = w.cols();
            let nb = cols / QK;
            let qrow = nb * Q8_0_BLOCK_BYTES;
            let row_count = rows.len();
            let xp = xq.as_ptr();
            // One accumulator array per call; each 4-row group starts its
            // accumulators from zero at block 0 instead of re-zeroing the
            // array (which compiled to a `memset` call per group on the
            // bare-metal target). `0 + x` keeps results bit-identical.
            let mut acc = [vdupq_n_f32(0.0); MATMUL_BATCH];
            let mut t0 = 0usize;
            while t0 < tokens {
                let tile = core::cmp::min(MATMUL_BATCH, tokens - t0);
                let mut idx = 0usize;
                while idx + 4 <= row_count {
                    let p0 = w.row(rows.start + idx).as_ptr();
                    let p1 = w.row(rows.start + idx + 1).as_ptr();
                    let p2 = w.row(rows.start + idx + 2).as_ptr();
                    let p3 = w.row(rows.start + idx + 3).as_ptr();
                    for b in 0..nb {
                        let wo = b * $bb;
                        if $ahead {
                            for p in [p0, p1, p2, p3] {
                                prefetch(p.wrapping_add(4 * nb * $bb + wo));
                            }
                        }
                        // SAFETY: every weight/activation block offset stays
                        // inside the validated row (`nb * block_bytes`) and
                        // activation (`tokens * nb * 34`) slices.
                        unsafe {
                            let (w0a, w0b, d0) = $load(p0.add(wo));
                            let (w1a, w1b, d1) = $load(p1.add(wo));
                            let (w2a, w2b, d2) = $load(p2.add(wo));
                            let (w3a, w3b, d3) = $load(p3.add(wo));
                            let wq = [(w0a, w0b), (w1a, w1b), (w2a, w2b), (w3a, w3b)];
                            let d = f32x4_from(d0, d1, d2, d3);
                            for (t, a) in acc.iter_mut().enumerate().take(tile) {
                                let xb = xp.add((t0 + t) * qrow + b * Q8_0_BLOCK_BYTES);
                                let x0 = load_s8x16(xb.add(2));
                                let x1 = load_s8x16(xb.add(18));
                                let dx = load_scale(xb);
                                let prev = if b == 0 { vdupq_n_f32(0.0) } else { *a };
                                *a = scale_acc(prev, $quad(wq, x0, x1), d, dx);
                            }
                        }
                    }
                    for (t, a) in acc.iter().enumerate().take(tile) {
                        let o = (t0 + t) * row_count + idx;
                        // SAFETY: `o + 4 <= out.len()` (4 rows of this tile).
                        unsafe { st_f32x4(out.as_mut_ptr().add(o), *a) };
                    }
                    idx += 4;
                }
                while idx < row_count {
                    let rp = w.row(rows.start + idx).as_ptr();
                    let mut acc = [0f32; MATMUL_BATCH];
                    for b in 0..nb {
                        let wo = b * $bb;
                        // SAFETY: block offsets stay inside the validated slices.
                        unsafe {
                            let (w0, w1, dw) = $load(rp.add(wo));
                            for t in 0..tile {
                                let xb = xp.add((t0 + t) * qrow + b * Q8_0_BLOCK_BYTES);
                                let x0 = load_s8x16(xb.add(2));
                                let x1 = load_s8x16(xb.add(18));
                                let dx = load_scale(xb);
                                let isum = $block_sum(w0, w1, x0, x1);
                                acc[t] += (isum as f32) * (dw * dx);
                            }
                        }
                    }
                    for t in 0..tile {
                        out[(t0 + t) * row_count + idx] = acc[t];
                    }
                    idx += 1;
                }
                t0 += tile;
            }
        }
    };
}

matmul_quant_body!(
    load_q8_block,
    block_sum_sdot,
    quad_sum_sdot,
    "neon,dotprod",
    Q8_0_BLOCK_BYTES,
    false,
    matmul_q8_0_sdot
);
matmul_quant_body!(
    load_q8_block,
    block_sum_neon,
    quad_sum_neon,
    "neon",
    Q8_0_BLOCK_BYTES,
    true,
    matmul_q8_0_neon
);
matmul_quant_body!(
    load_q4_block,
    block_sum_sdot,
    quad_sum_sdot,
    "neon,dotprod",
    Q4_0_BLOCK_BYTES,
    false,
    matmul_q4_0_sdot
);
matmul_quant_body!(
    load_q4_block,
    block_sum_neon,
    quad_sum4_neon,
    "neon",
    Q4_0_BLOCK_BYTES,
    true,
    matmul_q4_0_neon
);

// ---------------------------------------------------------- attention

/// V rows summed at a time. Going through all rows for every 16 columns reads
/// a long cache from L3 or memory `head_dim / 16` times; a block of 32 rows of
/// 256 floats (32 KiB) stays in the 64 KiB L1.
const V_BLOCK_ROWS: usize = 32;

/// `out[t] += sum over rows j of scores[t][j] * v[j]` for `N` tokens, one FMA
/// a row in increasing `j`. The partial sums are kept in `out` between blocks,
/// so the result does not depend on how the rows are cut.
///
/// # Safety
/// Requires `neon`; `v` holds the rows `rows` of `head_dim`, `scores[t *
/// scores_stride ..]` a value for each, `out[t * out_stride ..]` a row.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
unsafe fn add_v_rows<const N: usize>(
    v: &[f32],
    rows: Range<usize>,
    head_dim: usize,
    scores: &[f32],
    scores_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    if rows.is_empty() {
        return;
    }
    assert!(v.len() >= rows.end * head_dim);
    assert!(scores.len() >= (N - 1) * scores_stride + rows.end);
    assert!(out.len() >= (N - 1) * out_stride + head_dim);
    let (vp, sp, op) = (v.as_ptr(), scores.as_ptr(), out.as_mut_ptr());
    let mut d = 0usize;
    while d + 16 <= head_dim {
        // SAFETY: `t < N`, `j` in `rows` and `d + 16 <= head_dim`: inside the
        // lengths asserted above.
        unsafe {
            let mut a: [[float32x4_t; 4]; N] = core::array::from_fn(|t| {
                core::array::from_fn(|c| ld_f32x4(op.add(t * out_stride + d + c * 4)))
            });
            for j in rows.clone() {
                let base = vp.add(j * head_dim + d);
                let r: [float32x4_t; 4] = core::array::from_fn(|c| ld_f32x4(base.add(c * 4)));
                for t in 0..N {
                    let p = vdupq_n_f32(*sp.add(t * scores_stride + j));
                    for c in 0..4 {
                        a[t][c] = vfmaq_f32(a[t][c], p, r[c]);
                    }
                }
            }
            for t in 0..N {
                for c in 0..4 {
                    st_f32x4(op.add(t * out_stride + d + c * 4), a[t][c]);
                }
            }
        }
        d += 16;
    }
    while d + 4 <= head_dim {
        for t in 0..N {
            // SAFETY: as above, with `d + 4 <= head_dim`.
            unsafe {
                let mut a = ld_f32x4(op.add(t * out_stride + d));
                for j in rows.clone() {
                    let p = vdupq_n_f32(*sp.add(t * scores_stride + j));
                    a = vfmaq_f32(a, p, ld_f32x4(vp.add(j * head_dim + d)));
                }
                st_f32x4(op.add(t * out_stride + d), a);
            }
        }
        d += 4;
    }
    while d < head_dim {
        for t in 0..N {
            for j in rows.clone() {
                out[t * out_stride + d] += scores[t * scores_stride + j] * v[j * head_dim + d];
            }
        }
        d += 1;
    }
}

/// One-head attention with contiguous per-head K/V blocks. QK dots reuse
/// [`dot`] (same arithmetic as `Backend::dot`), softmax is [`softmax`], and
/// V accumulation is vectorised over `head_dim` with NEON FMA in increasing
/// `t` (documented tolerance vs the mul+add scalar `axpy` reference). `out`
/// is overwritten (no aliasing with `q`).
///
/// # Safety
/// Requires `neon`; `q.len() == out.len() == head_dim`, `k.len() == v.len()
/// == kv_len * head_dim`, `scores.len() >= kv_len`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn attention_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    for t in 0..kv_len {
        let kr = &k[t * head_dim..(t + 1) * head_dim];
        // SAFETY: `neon` is enabled; `q` has `head_dim` elements and `kr`
        // has `head_dim` elements; dot only reads both slices.
        let d = unsafe { dot(q, kr) };
        scores[t] = d * scale;
    }
    // SAFETY: `neon` is enabled and `scores[..kv_len]` is a valid mutable
    // slice (kv_len <= scores.len()).
    unsafe { softmax(&mut scores[..kv_len]) };
    out[..head_dim].fill(0.0);
    for j0 in (0..kv_len).step_by(V_BLOCK_ROWS) {
        let rows = j0..kv_len.min(j0 + V_BLOCK_ROWS);
        // SAFETY: `neon` is enabled; `rows` is inside `0..kv_len`, `v` has
        // `kv_len` rows, `scores` a value for each and `out` one row.
        unsafe { add_v_rows::<1>(v, rows, head_dim, scores, 0, out, 0) };
    }
}

/// The longest token group of [`attention_head_batch`].
const MAX_BATCH: usize = 8;

/// K rows one group of queries reads before the next group reads them, so that
/// every group after the first finds them in the L1 cache.
const K_BLOCK_ROWS: usize = 16;

/// Scaled q·k of `N` (1..=4) queries of one head with the K rows in `rows`.
/// Every dot keeps the four accumulators and horizontal reduction tree of
/// [`dot`]; only the loads of the K row are shared.
///
/// # Safety
/// Requires `neon`; `q` has `(N-1) * q_stride + head_dim` elements, `k` has
/// `rows.end * head_dim` and `scores` `(N-1) * scores_stride + rows.end`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
unsafe fn qk_rows<const N: usize>(
    q: &[f32],
    q_stride: usize,
    k: &[f32],
    rows: Range<usize>,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    scores_stride: usize,
) {
    let qp = q.as_ptr();
    let kp = k.as_ptr();
    for j in rows {
        let mut a0 = [vdupq_n_f32(0.0); N];
        let mut a1 = [vdupq_n_f32(0.0); N];
        let mut a2 = [vdupq_n_f32(0.0); N];
        let mut a3 = [vdupq_n_f32(0.0); N];
        let mut i = 0usize;
        // SAFETY: `neon` is enabled; for each token `t < N` the query row is
        // `head_dim` elements at `t * q_stride` and for `j` in `rows` the K row is `head_dim` elements at `j * head_dim`; the
        // loads below stay within those rows.
        unsafe {
            while i + 16 <= head_dim {
                let k0 = ld_f32x4(kp.add(j * head_dim + i));
                let k1 = ld_f32x4(kp.add(j * head_dim + i + 4));
                let k2 = ld_f32x4(kp.add(j * head_dim + i + 8));
                let k3 = ld_f32x4(kp.add(j * head_dim + i + 12));
                for t in 0..N {
                    let row = qp.add(t * q_stride + i);
                    a0[t] = vfmaq_f32(a0[t], ld_f32x4(row), k0);
                    a1[t] = vfmaq_f32(a1[t], ld_f32x4(row.add(4)), k1);
                    a2[t] = vfmaq_f32(a2[t], ld_f32x4(row.add(8)), k2);
                    a3[t] = vfmaq_f32(a3[t], ld_f32x4(row.add(12)), k3);
                }
                i += 16;
            }
            while i + 4 <= head_dim {
                let k0 = ld_f32x4(kp.add(j * head_dim + i));
                for t in 0..N {
                    let row = qp.add(t * q_stride + i);
                    a0[t] = vfmaq_f32(a0[t], ld_f32x4(row), k0);
                }
                i += 4;
            }
        }
        for t in 0..N {
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0[t], a1[t]), vaddq_f32(a2[t], a3[t])));
            let qrow = &q[t * q_stride..t * q_stride + head_dim];
            let krow = &k[j * head_dim..(j + 1) * head_dim];
            for d in i..head_dim {
                sum += qrow[d] * krow[d];
            }
            scores[t * scores_stride + j] = sum * scale;
        }
    }
}

/// Multi-token (1..=8) F32 attention of one head. Each token's result is
/// bit-identical to [`attention_head`] on its own `kv_len` prefix: its QK
/// dots, softmax and V accumulation use the same operation order and lanes.
/// The prefix all tokens share (`0..min_kv`) is read a block of rows at a
/// time by groups of four tokens, which share each load; each token's tail
/// (`min_kv..kv_lens[i]`) is its own.
///
/// # Safety
/// Requires `neon`; `n` is `1..=8`, `q` has `(n-1) * q_stride + head_dim`
/// elements, `k`/`v` have `max(kv_lens) * head_dim`, each `scores` row has
/// room for its `kv_lens[i]`, and each `out` row has room for `head_dim`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn attention_head_batch(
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
    assert!((1..=MAX_BATCH).contains(&n));
    if n == 1 {
        let kv_len = kv_lens[0];
        // SAFETY: `neon` is enabled; the caller guarantees the per-token
        // slice lengths and the stride offsets for one token are zero.
        unsafe {
            attention_head(
                &q[..head_dim],
                &k[..kv_len * head_dim],
                &v[..kv_len * head_dim],
                kv_len,
                head_dim,
                scale,
                &mut scores[..kv_len],
                &mut out[..head_dim],
            );
        }
        return;
    }
    let min_kv = kv_lens.iter().copied().min().unwrap_or(0);

    // Calls `$f::<N>` for the group of up to four tokens from `$first`.
    macro_rules! group {
        ($first:expr, $f:ident($($arg:expr),*)) => {
            match (n - $first).min(4) {
                1 => $f::<1>($($arg),*),
                2 => $f::<2>($($arg),*),
                3 => $f::<3>($($arg),*),
                _ => $f::<4>($($arg),*),
            }
        };
    }

    for j0 in (0..min_kv).step_by(K_BLOCK_ROWS) {
        for first in (0..n).step_by(4) {
            let rows = j0..min_kv.min(j0 + K_BLOCK_ROWS);
            let q = &q[first * q_stride..];
            let scores = &mut scores[first * scores_stride..];
            // SAFETY: `neon` is enabled; the group's tokens are among the `n`
            // the caller sized `q` and `scores` for, and `rows` is in `k`.
            unsafe {
                group!(
                    first,
                    qk_rows(q, q_stride, k, rows, head_dim, scale, scores, scores_stride)
                )
            };
        }
    }
    // Tail rows per token use the exact per-token dot; softmax is per token,
    // over its own prefix.
    for t in 0..n {
        let qrow = &q[t * q_stride..t * q_stride + head_dim];
        let kv_len = kv_lens[t];
        let sc = &mut scores[t * scores_stride..t * scores_stride + kv_len];
        for j in min_kv..kv_len {
            let krow = &k[j * head_dim..(j + 1) * head_dim];
            // SAFETY: `neon` is enabled; `qrow` and `krow` both have
            // `head_dim` elements.
            sc[j] = unsafe { dot(qrow, krow) } * scale;
        }
        // SAFETY: `neon` is enabled.
        unsafe { softmax(sc) };
        out[t * out_stride..t * out_stride + head_dim].fill(0.0);
    }

    // V: the shared rows a block at a time, then each token's own tail.
    for j0 in (0..min_kv).step_by(V_BLOCK_ROWS) {
        for first in (0..n).step_by(4) {
            let rows = j0..min_kv.min(j0 + V_BLOCK_ROWS);
            let sc = &scores[first * scores_stride..];
            let o = &mut out[first * out_stride..];
            // SAFETY: `neon` is enabled; every token has at least `min_kv`
            // rows, and the group's tokens are among the `n`.
            unsafe {
                group!(
                    first,
                    add_v_rows(v, rows, head_dim, sc, scores_stride, o, out_stride)
                )
            };
        }
    }
    for t in 0..n {
        let (sc, o) = (&scores[t * scores_stride..], &mut out[t * out_stride..]);
        // SAFETY: `neon` is enabled; token `t` has `kv_lens[t]` rows.
        unsafe { add_v_rows::<1>(v, min_kv..kv_lens[t], head_dim, sc, 0, o, 0) };
    }
}

/// Eight halves at `p`, widened to two f32 vectors (FCVTL, FCVTL2).
///
/// # Safety
/// Requires `neon`; `p` is valid for 8 reads.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_f16x8(p: *const u16) -> [float32x4_t; 2] {
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: the caller guarantees 16 readable bytes. FCVTL belongs to the
    // base ISA; only the intrinsics' vector type asks for `fp16`.
    unsafe {
        let h = ld_u8x16(p.cast::<u8>());
        asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            h = in(vreg) h,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    [lo, hi]
}

/// Scaled q·k of `N` queries with `R` consecutive binary16 K rows, the first
/// of them row `j`. Every dot keeps its two accumulators, the lanes of the
/// scalar widening and the scalar tail; the queries share each widened row,
/// and several rows at once fill the FMA pipes when there are few queries.
///
/// # Safety
/// Requires `neon`; `q` has `(N-1) * q_stride + head_dim` elements,
/// `k` has `(j + R) * head_dim` and `scores` `(N-1) * scores_stride + j + R`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
unsafe fn qk_f16<const N: usize, const R: usize>(
    q: &[f32],
    q_stride: usize,
    k: &[u16],
    j: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    scores_stride: usize,
) {
    let qp = q.as_ptr();
    // SAFETY: row `j` starts inside `k`.
    let kp = unsafe { k.as_ptr().add(j * head_dim) };
    let mut a = [[[vdupq_n_f32(0.0); 2]; R]; N];
    let mut d = 0usize;
    while d + 8 <= head_dim {
        // SAFETY: d + 8 <= head_dim, for each of the `R` rows and `N` queries.
        unsafe {
            let h: [[float32x4_t; 2]; R] =
                core::array::from_fn(|r| load_f16x8(kp.add(r * head_dim + d)));
            for t in 0..N {
                let q0 = load_f32x4(qp.add(t * q_stride + d));
                let q1 = load_f32x4(qp.add(t * q_stride + d + 4));
                for r in 0..R {
                    a[t][r][0] = vfmaq_f32(a[t][r][0], h[r][0], q0);
                    a[t][r][1] = vfmaq_f32(a[t][r][1], h[r][1], q1);
                }
            }
        }
        d += 8;
    }
    while d + 4 <= head_dim {
        // SAFETY: d + 4 <= head_dim.
        unsafe {
            for r in 0..R {
                let h = vcvt_f32_f16(vreinterpret_f16_u16(ld_u16x4(kp.add(r * head_dim + d))));
                for t in 0..N {
                    a[t][r][0] = vfmaq_f32(a[t][r][0], h, load_f32x4(qp.add(t * q_stride + d)));
                }
            }
        }
        d += 4;
    }
    for t in 0..N {
        for r in 0..R {
            let mut s = vaddvq_f32(vaddq_f32(a[t][r][0], a[t][r][1]));
            for d in d..head_dim {
                s += q[t * q_stride + d] * f16_to_f32(k[(j + r) * head_dim + d]);
            }
            scores[t * scores_stride + j + r] = s * scale;
        }
    }
}

/// [`qk_f16`] of `N` queries over `rows`.
///
/// # Safety
/// As [`qk_f16`] for every row of `rows`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn qk_rows_f16<const N: usize>(
    q: &[f32],
    q_stride: usize,
    k: &[u16],
    rows: Range<usize>,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    scores_stride: usize,
) {
    let mut j = rows.start;
    // SAFETY: each call stays inside `rows`.
    unsafe {
        if N == 1 {
            while j + 4 <= rows.end {
                qk_f16::<N, 4>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
                j += 4;
            }
        }
        if N <= 2 {
            while j + 2 <= rows.end {
                qk_f16::<N, 2>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
                j += 2;
            }
        }
        while j < rows.end {
            qk_f16::<N, 1>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
            j += 1;
        }
    }
}

/// [`add_v_rows`] for binary16 V rows: `out[t] += scores[t][j] * v[j]` for the
/// rows `j` in `rows`, in order.
///
/// # Safety
/// Requires `neon`.
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
unsafe fn add_v_rows_f16<const N: usize>(
    v: &[u16],
    rows: Range<usize>,
    head_dim: usize,
    scores: &[f32],
    scores_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    if rows.is_empty() {
        return;
    }
    assert!(v.len() >= rows.end * head_dim);
    assert!(scores.len() >= (N - 1) * scores_stride + rows.end);
    assert!(out.len() >= (N - 1) * out_stride + head_dim);
    let (vp, sp, op) = (v.as_ptr(), scores.as_ptr(), out.as_mut_ptr());
    let mut d = 0usize;
    while d + 16 <= head_dim {
        // SAFETY: `t < N`, `j` in `rows` and `d + 16 <= head_dim`: inside the
        // lengths asserted above.
        unsafe {
            let mut a: [[float32x4_t; 4]; N] = core::array::from_fn(|t| {
                core::array::from_fn(|c| ld_f32x4(op.add(t * out_stride + d + c * 4)))
            });
            for j in rows.clone() {
                let lo = load_f16x8(vp.add(j * head_dim + d));
                let hi = load_f16x8(vp.add(j * head_dim + d + 8));
                let r = [lo[0], lo[1], hi[0], hi[1]];
                for t in 0..N {
                    let p = vdupq_n_f32(*sp.add(t * scores_stride + j));
                    for c in 0..4 {
                        a[t][c] = vfmaq_f32(a[t][c], p, r[c]);
                    }
                }
            }
            for t in 0..N {
                for c in 0..4 {
                    st_f32x4(op.add(t * out_stride + d + c * 4), a[t][c]);
                }
            }
        }
        d += 16;
    }
    while d + 4 <= head_dim {
        for t in 0..N {
            // SAFETY: as above, with `d + 4 <= head_dim`.
            unsafe {
                let mut a = ld_f32x4(op.add(t * out_stride + d));
                for j in rows.clone() {
                    let p = vdupq_n_f32(*sp.add(t * scores_stride + j));
                    let h = ld_u16x4(vp.add(j * head_dim + d));
                    a = vfmaq_f32(a, p, vcvt_f32_f16(vreinterpret_f16_u16(h)));
                }
                st_f32x4(op.add(t * out_stride + d), a);
            }
        }
        d += 4;
    }
    while d < head_dim {
        for t in 0..N {
            for j in rows.clone() {
                out[t * out_stride + d] +=
                    scores[t * scores_stride + j] * f16_to_f32(v[j * head_dim + d]);
            }
        }
        d += 1;
    }
}

/// The longest head [`attention_head_f16_batch`] widens into its own stack.
const WIDE_HEAD_MAX: usize = 128;

/// K or V rows the dot and sum kernels read: halves as cached, or a block of
/// them already widened.
trait Rows: Copy {
    /// Elements `d..d + 8` of row `r`.
    ///
    /// # Safety
    /// Requires `neon`; row `r` is readable and has them.
    unsafe fn load8(self, r: usize, d: usize) -> [float32x4_t; 2];
    /// Elements `d..d + 4` of row `r`.
    ///
    /// # Safety
    /// As [`Self::load8`].
    unsafe fn load4(self, r: usize, d: usize) -> float32x4_t;
    /// Element `d` of row `r`.
    ///
    /// # Safety
    /// As [`Self::load8`].
    unsafe fn get(self, r: usize, d: usize) -> f32;
}

#[derive(Clone, Copy)]
struct HalfRows {
    p: *const u16,
    head_dim: usize,
}

impl Rows for HalfRows {
    /// # Safety
    /// As [`Rows::load8`].
    #[inline(always)]
    unsafe fn load8(self, r: usize, d: usize) -> [float32x4_t; 2] {
        // SAFETY: the caller's row and elements.
        unsafe { load_f16x8(self.p.add(r * self.head_dim + d)) }
    }
    /// # Safety
    /// As [`Rows::load4`].
    #[inline(always)]
    unsafe fn load4(self, r: usize, d: usize) -> float32x4_t {
        // SAFETY: as above.
        unsafe {
            let h = ld_u16x4(self.p.add(r * self.head_dim + d));
            vcvt_f32_f16(vreinterpret_f16_u16(h))
        }
    }
    /// # Safety
    /// As [`Rows::get`].
    #[inline(always)]
    unsafe fn get(self, r: usize, d: usize) -> f32 {
        // SAFETY: as above.
        f16_to_f32(unsafe { *self.p.add(r * self.head_dim + d) })
    }
}

/// Rows `first..` widened to f32 at `p`.
#[derive(Clone, Copy)]
struct WideRows {
    p: *const f32,
    first: usize,
    head_dim: usize,
}

impl Rows for WideRows {
    /// # Safety
    /// As [`Rows::load8`].
    #[inline(always)]
    unsafe fn load8(self, r: usize, d: usize) -> [float32x4_t; 2] {
        // SAFETY: the caller's row and elements, `r >= first`.
        unsafe {
            let p = self.p.add((r - self.first) * self.head_dim + d);
            [ld_f32x4(p), ld_f32x4(p.add(4))]
        }
    }
    /// # Safety
    /// As [`Rows::load4`].
    #[inline(always)]
    unsafe fn load4(self, r: usize, d: usize) -> float32x4_t {
        // SAFETY: as above.
        unsafe { ld_f32x4(self.p.add((r - self.first) * self.head_dim + d)) }
    }
    /// # Safety
    /// As [`Rows::get`].
    #[inline(always)]
    unsafe fn get(self, r: usize, d: usize) -> f32 {
        // SAFETY: as above.
        unsafe { *self.p.add((r - self.first) * self.head_dim + d) }
    }
}

/// Widens `len` halves from `from` to `to`.
///
/// # Safety
/// Requires `neon`; `from` takes `len` reads and `to` writes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn widen_f16(from: *const u16, to: *mut f32, len: usize) {
    let mut i = 0;
    while i + 8 <= len {
        // SAFETY: i + 8 <= len.
        unsafe {
            let h = load_f16x8(from.add(i));
            st_f32x4(to.add(i), h[0]);
            st_f32x4(to.add(i + 4), h[1]);
        }
        i += 8;
    }
    while i < len {
        // SAFETY: i < len.
        unsafe { to.add(i).write(f16_to_f32(*from.add(i))) };
        i += 1;
    }
}

/// [`qk_f16`] over `k`: the same two accumulators a dot, the same lanes and
/// scalar tail; the `N` horizontal sums of a row are taken together with the
/// pairwise adds `vaddvq` makes for each.
///
/// # Safety
/// Requires `neon`; the lengths of [`qk_f16`].
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
unsafe fn qk<S: Rows, const N: usize, const R: usize>(
    q: &[f32],
    q_stride: usize,
    k: S,
    j: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    scores_stride: usize,
) {
    let qp = q.as_ptr();
    let mut a = [[[vdupq_n_f32(0.0); 2]; R]; N];
    let mut d = 0usize;
    while d + 8 <= head_dim {
        // SAFETY: d + 8 <= head_dim, for each of the `R` rows and `N` queries.
        unsafe {
            let h: [[float32x4_t; 2]; R] = core::array::from_fn(|r| k.load8(j + r, d));
            for t in 0..N {
                let q0 = load_f32x4(qp.add(t * q_stride + d));
                let q1 = load_f32x4(qp.add(t * q_stride + d + 4));
                for r in 0..R {
                    a[t][r][0] = vfmaq_f32(a[t][r][0], h[r][0], q0);
                    a[t][r][1] = vfmaq_f32(a[t][r][1], h[r][1], q1);
                }
            }
        }
        d += 8;
    }
    while d + 4 <= head_dim {
        // SAFETY: d + 4 <= head_dim.
        unsafe {
            for r in 0..R {
                let h = k.load4(j + r, d);
                for t in 0..N {
                    a[t][r][0] = vfmaq_f32(a[t][r][0], h, load_f32x4(qp.add(t * q_stride + d)));
                }
            }
        }
        d += 4;
    }
    for r in 0..R {
        let mut lanes = [vdupq_n_f32(0.0); 4];
        for t in 0..N {
            lanes[t] = vaddq_f32(a[t][r][0], a[t][r][1]);
        }
        let sums = vpaddq_f32(
            vpaddq_f32(lanes[0], lanes[1]),
            vpaddq_f32(lanes[2], lanes[3]),
        );
        let mut s = [0f32; 4];
        // SAFETY: four values on the stack.
        unsafe { st_f32x4(s.as_mut_ptr(), sums) };
        for t in 0..N {
            let mut s = s[t];
            for d in d..head_dim {
                // SAFETY: element `d < head_dim` of row `j + r`.
                s += q[t * q_stride + d] * unsafe { k.get(j + r, d) };
            }
            scores[t * scores_stride + j + r] = s * scale;
        }
    }
}

/// [`qk`] of `N` queries over `rows`, four rows a step for one query and two
/// for more, which shares each load of the queries between the rows.
///
/// # Safety
/// As [`qk`] for every row of `rows`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn qk_over<S: Rows, const N: usize>(
    q: &[f32],
    q_stride: usize,
    k: S,
    rows: Range<usize>,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    scores_stride: usize,
) {
    let mut j = rows.start;
    // SAFETY: each call stays inside `rows`.
    unsafe {
        if N == 1 {
            while j + 4 <= rows.end {
                qk::<S, N, 4>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
                j += 4;
            }
        }
        while j + 2 <= rows.end {
            qk::<S, N, 2>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
            j += 2;
        }
        if j < rows.end {
            qk::<S, N, 1>(q, q_stride, k, j, head_dim, scale, scores, scores_stride);
        }
    }
}

/// [`attention_head_f16_batch`] with more than four queries reading a block of
/// K and V rows widened once, and two K rows a step. Same bits.
///
/// # Safety
/// As [`attention_head_f16_batch`].
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_f16_shared(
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
    let min_kv = kv_lens.iter().copied().min().unwrap_or(0);
    // Widening once pays where two groups of queries read the rows.
    let widen = n > 4 && head_dim <= WIDE_HEAD_MAX;
    let mut buf = [const { MaybeUninit::<f32>::uninit() }; V_BLOCK_ROWS * WIDE_HEAD_MAX];
    let buf = buf.as_mut_ptr().cast::<f32>();
    let halves = HalfRows {
        p: k.as_ptr(),
        head_dim,
    };

    // Calls `$f::<N>`, or `$f::<$s, N>`, for the group of up to four tokens
    // from `$first`.
    macro_rules! group {
        ($first:expr, $f:ident($($arg:expr),*)) => {
            match (n - $first).min(4) {
                1 => $f::<1>($($arg),*),
                2 => $f::<2>($($arg),*),
                3 => $f::<3>($($arg),*),
                _ => $f::<4>($($arg),*),
            }
        };
        ($first:expr, $s:ty, $f:ident($($arg:expr),*)) => {
            match (n - $first).min(4) {
                1 => $f::<$s, 1>($($arg),*),
                2 => $f::<$s, 2>($($arg),*),
                3 => $f::<$s, 3>($($arg),*),
                _ => $f::<$s, 4>($($arg),*),
            }
        };
    }

    for j0 in (0..min_kv).step_by(K_BLOCK_ROWS) {
        let rows = j0..min_kv.min(j0 + K_BLOCK_ROWS);
        if widen {
            // SAFETY: the rows are in `k`, and `K_BLOCK_ROWS <= V_BLOCK_ROWS`
            // of them fit the buffer.
            unsafe { widen_f16(k.as_ptr().add(j0 * head_dim), buf, rows.len() * head_dim) };
        }
        for first in (0..n).step_by(4) {
            let q = &q[first * q_stride..];
            let scores = &mut scores[first * scores_stride..];
            let rows = rows.clone();
            // SAFETY: the group's tokens are among the `n` the caller sized
            // `q` and `scores` for; `rows` is in `k`, or in the buffer.
            unsafe {
                if widen {
                    let w = WideRows {
                        p: buf,
                        first: j0,
                        head_dim,
                    };
                    group!(
                        first,
                        WideRows,
                        qk_over(q, q_stride, w, rows, head_dim, scale, scores, scores_stride)
                    );
                } else {
                    group!(
                        first,
                        HalfRows,
                        qk_over(
                            q,
                            q_stride,
                            halves,
                            rows,
                            head_dim,
                            scale,
                            scores,
                            scores_stride
                        )
                    );
                }
            }
        }
    }
    for t in 0..n {
        let q = &q[t * q_stride..];
        let kv_len = kv_lens[t];
        let sc = &mut scores[t * scores_stride..t * scores_stride + kv_len];
        // SAFETY: token `t` has `kv_len` rows.
        unsafe {
            qk_over::<HalfRows, 1>(q, 0, halves, min_kv..kv_len, head_dim, scale, sc, 0);
            softmax(sc);
        }
        out[t * out_stride..t * out_stride + head_dim].fill(0.0);
    }
    for j0 in (0..min_kv).step_by(V_BLOCK_ROWS) {
        let rows = j0..min_kv.min(j0 + V_BLOCK_ROWS);
        let len = rows.len();
        if widen {
            // SAFETY: the rows are in `v`, and they fit the buffer.
            unsafe { widen_f16(v.as_ptr().add(j0 * head_dim), buf, len * head_dim) };
        }
        for first in (0..n).step_by(4) {
            let o = &mut out[first * out_stride..];
            // SAFETY: every token has at least `min_kv` rows, the group's
            // tokens are among the `n`, and `buf` holds `len` widened rows.
            unsafe {
                if widen {
                    let v = core::slice::from_raw_parts(buf, len * head_dim);
                    let sc = &scores[first * scores_stride + j0..];
                    group!(
                        first,
                        add_v_rows(v, 0..len, head_dim, sc, scores_stride, o, out_stride)
                    );
                } else {
                    let sc = &scores[first * scores_stride..];
                    let rows = rows.clone();
                    group!(
                        first,
                        add_v_rows_f16(v, rows, head_dim, sc, scores_stride, o, out_stride)
                    );
                }
            }
        }
    }
    for t in 0..n {
        let (sc, o) = (&scores[t * scores_stride..], &mut out[t * out_stride..]);
        for j0 in (min_kv..kv_lens[t]).step_by(V_BLOCK_ROWS) {
            let rows = j0..kv_lens[t].min(j0 + V_BLOCK_ROWS);
            // SAFETY: token `t` has `kv_lens[t]` rows.
            unsafe { add_v_rows_f16::<1>(v, rows, head_dim, sc, 0, o, 0) };
        }
    }
}

/// [`attention_head_batch`] over IEEE half (`u16`) K/V rows, widened with
/// `FCVTL` as they are read. Each token's bits do not depend on the number of
/// tokens in the call.
///
/// # Safety
/// Requires `neon`; the lengths of [`attention_head_batch`].
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn attention_head_f16_batch(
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
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    // The register kernel takes heads it can pack and scores it can fill for
    // every token.
    let gemm = crate::gemm_attention()
        && gemm_takes(head_dim)
        && scores_stride >= max_kv
        && scores.len() >= n.saturating_sub(1) * scores_stride + max_kv;
    // SAFETY: the caller's features and lengths, and those just checked.
    unsafe {
        if gemm {
            attention_f16_gemm(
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
        } else {
            attention_f16_exact(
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
}

/// K rows the register kernel takes a step.
const PANEL_ROWS: usize = 4;
/// Dimensions a set of accumulators of [`qk_panel`] takes before it is added
/// up: short sums keep the rounding error at the other kernels' level.
const PANEL_SEGMENT: usize = 32;

/// Packs `rows` (at most [`PANEL_ROWS`], zeros for the rest) of `k` by
/// column: element `d` of row `r` at `to[d * PANEL_ROWS + r]`.
///
/// # Safety
/// Requires `neon`; `head_dim % 4 == 0`, `k` holds `rows` of
/// `head_dim`, and `to` takes `head_dim * PANEL_ROWS` values.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn pack_panel(k: HalfRows, rows: Range<usize>, head_dim: usize, to: *mut f32) {
    let len = rows.len();
    let mut d = 0;
    while d < head_dim {
        // SAFETY: a row inside `rows` has elements `d..d + 4`; the four
        // vectors written are inside `to`.
        unsafe {
            let a: [float32x4_t; 4] = core::array::from_fn(|i| {
                if i < len {
                    k.load4(rows.start + i, d)
                } else {
                    vdupq_n_f32(0.0)
                }
            });
            // A 4x4 transpose.
            let lo = [vtrn1q_f32(a[0], a[1]), vtrn2q_f32(a[0], a[1])];
            let hi = [vtrn1q_f32(a[2], a[3]), vtrn2q_f32(a[2], a[3])];
            let pair = |x, y, upper| {
                let (x, y) = (vreinterpretq_f64_f32(x), vreinterpretq_f64_f32(y));
                vreinterpretq_f32_f64(if upper {
                    vtrn2q_f64(x, y)
                } else {
                    vtrn1q_f64(x, y)
                })
            };
            let columns = [
                pair(lo[0], hi[0], false),
                pair(lo[1], hi[1], false),
                pair(lo[0], hi[0], true),
                pair(lo[1], hi[1], true),
            ];
            for (c, column) in columns.into_iter().enumerate() {
                st_f32x4(to.add((d + c) * PANEL_ROWS), column);
            }
        }
        d += 4;
    }
}

/// `q · k` of `N` queries and the [`PANEL_ROWS`] rows of a packed panel, the
/// queries in registers and the rows along the vector. A score adds, for each
/// [`PANEL_SEGMENT`] dimensions in order, four accumulators, one for each
/// dimension `mod 4`.
///
/// # Safety
/// Requires `neon`; `q` holds `N` rows of `head_dim % 4 == 0` values
/// `q_stride` apart, `panel` is a [`pack_panel`] of that `head_dim`, and
/// `out[t * out_stride ..]` takes [`PANEL_ROWS`] values.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
unsafe fn qk_panel<const N: usize>(
    q: *const f32,
    q_stride: usize,
    panel: *const f32,
    head_dim: usize,
    scale: f32,
    out: *mut f32,
    out_stride: usize,
) {
    let mut sums = [vdupq_n_f32(0.0); N];
    let mut d = 0;
    while d < head_dim {
        let end = head_dim.min(d + PANEL_SEGMENT);
        let mut a = [[vdupq_n_f32(0.0); 4]; N];
        while d < end {
            // SAFETY: `d + 4 <= head_dim`: inside the queries and the panel.
            unsafe {
                let x: [float32x4_t; N] =
                    core::array::from_fn(|t| ld_f32x4(q.add(t * q_stride + d)));
                macro_rules! column {
                    ($lane:literal) => {{
                        let k = ld_f32x4(panel.add((d + $lane) * PANEL_ROWS));
                        for t in 0..N {
                            a[t][$lane] = vfmaq_laneq_f32::<$lane>(a[t][$lane], k, x[t]);
                        }
                    }};
                }
                column!(0);
                column!(1);
                column!(2);
                column!(3);
            }
            d += 4;
        }
        for t in 0..N {
            let pairs = [vaddq_f32(a[t][0], a[t][1]), vaddq_f32(a[t][2], a[t][3])];
            sums[t] = vaddq_f32(sums[t], vaddq_f32(pairs[0], pairs[1]));
        }
    }
    for t in 0..N {
        let s = vmulq_n_f32(sums[t], scale);
        // SAFETY: the token's four values.
        unsafe { st_f32x4(out.add(t * out_stride), s) };
    }
}

/// Whether the register kernel takes a head of `head_dim`.
pub(crate) fn gemm_takes(head_dim: usize) -> bool {
    head_dim.is_multiple_of(4) && head_dim <= WIDE_HEAD_MAX
}

/// The scores of [`qk_panel`] for one query and `R` rows from row `j`, with a
/// row along the vector instead of a panel column: lane `l` of a row's
/// accumulator takes the dimensions `l mod 4`, in order, and is added up every
/// [`PANEL_SEGMENT`] dimensions as `(0 + 1) + (2 + 3)`. No transpose, and the
/// `R` chains of fused multiply-adds run beside each other.
///
/// # Safety
/// Requires `neon`; `head_dim % 4 == 0`, `q` holds `head_dim`
/// values, `k` has rows `j..j + R`, and `scores` has `j + R` elements.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::needless_range_loop)]
unsafe fn qk_one<const R: usize>(
    q: *const f32,
    k: HalfRows,
    j: usize,
    head_dim: usize,
    scale: f32,
    scores: *mut f32,
) {
    // Up to eight rows: two sets of four sums.
    let mut sums = [vdupq_n_f32(0.0); 2];
    let mut d = 0;
    while d < head_dim {
        let end = head_dim.min(d + PANEL_SEGMENT);
        let mut a = [vdupq_n_f32(0.0); R];
        while d + 8 <= end {
            // SAFETY: `d + 8 <= head_dim`: inside the query and each row.
            unsafe {
                let (q0, q1) = (ld_f32x4(q.add(d)), ld_f32x4(q.add(d + 4)));
                for r in 0..R {
                    let h = k.load8(j + r, d);
                    a[r] = vfmaq_f32(vfmaq_f32(a[r], h[0], q0), h[1], q1);
                }
            }
            d += 8;
        }
        if d < end {
            // SAFETY: `end - d` is four: `head_dim % 4 == 0`.
            unsafe {
                let q0 = ld_f32x4(q.add(d));
                for r in 0..R {
                    a[r] = vfmaq_f32(a[r], k.load4(j + r, d), q0);
                }
            }
            d += 4;
        }
        for c in 0..R.div_ceil(4) {
            let row = |i: usize| {
                if 4 * c + i < R {
                    a[4 * c + i]
                } else {
                    vdupq_n_f32(0.0)
                }
            };
            let four = vpaddq_f32(vpaddq_f32(row(0), row(1)), vpaddq_f32(row(2), row(3)));
            sums[c] = vaddq_f32(sums[c], four);
        }
    }
    let mut s = [0.0f32; 8];
    // SAFETY: eight values on the stack; `j..j + R` is inside `scores`.
    unsafe {
        st_f32x4(s.as_mut_ptr(), vmulq_n_f32(sums[0], scale));
        st_f32x4(s.as_mut_ptr().add(4), vmulq_n_f32(sums[1], scale));
        core::ptr::copy_nonoverlapping(s.as_ptr(), scores.add(j), R);
    }
}

/// [`attention_f16_gemm`] of one token, bit for bit (`scores` too, which are
/// left undivided): the step that writes a token.
///
/// # Safety
/// Requires `neon`; [`gemm_takes`] the head, `q` and `out` hold
/// `head_dim` values, `k` and `v` `kv_len` rows, and `scores` `kv_len`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn attention_f16_gemm_one(
    q: &[f32],
    k: &[u16],
    v: &[u16],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert!(gemm_takes(head_dim) && q.len() >= head_dim && out.len() >= head_dim);
    assert!(k.len() >= kv_len * head_dim && v.len() >= kv_len * head_dim);
    let scores = &mut scores[..kv_len];
    let halves = HalfRows {
        p: k.as_ptr(),
        head_dim,
    };
    let (qp, sp) = (q.as_ptr(), scores.as_mut_ptr());
    let mut j = 0;
    // SAFETY: each call takes rows below `kv_len`.
    unsafe {
        while j + 8 <= kv_len {
            qk_one::<8>(qp, halves, j, head_dim, scale, sp);
            j += 8;
        }
        if j + 4 <= kv_len {
            qk_one::<4>(qp, halves, j, head_dim, scale, sp);
            j += 4;
        }
        while j < kv_len {
            qk_one::<1>(qp, halves, j, head_dim, scale, sp);
            j += 1;
        }
    }
    // SAFETY: `neon` is enabled.
    let sum = unsafe {
        if crate::fast_exp() {
            softmax_impl::<true, false>(scores)
        } else {
            softmax_impl::<false, false>(scores)
        }
    };
    let out = &mut out[..head_dim];
    out.fill(0.0);
    for j0 in (0..kv_len).step_by(V_BLOCK_ROWS) {
        let rows = j0..kv_len.min(j0 + V_BLOCK_ROWS);
        // SAFETY: the rows are in `v`.
        unsafe { add_v_rows_f16::<1>(v, rows, head_dim, scores, 0, out, 0) };
    }
    let inv = 1.0 / sum;
    for o in out {
        *o *= inv;
    }
}

/// [`attention_head_f16_batch`] with the K rows packed by column for
/// [`qk_panel`], and the softmax left undivided until the V sum is done.
///
/// Its bits differ from [`attention_f16_exact`]'s. They do not depend on `n`:
/// a score is a sum of one query and one row, and rows past a token's own
/// have a zero weight.
///
/// # Safety
/// As [`attention_head_f16_batch`], with `head_dim % 4 == 0`, at most
/// [`WIDE_HEAD_MAX`], and `scores` holding the longest token's rows for each.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_f16_gemm(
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
    let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
    assert!(k.len() >= max_kv * head_dim && v.len() >= max_kv * head_dim);
    assert!(n >= 1 && q.len() >= (n - 1) * q_stride + head_dim);
    assert!(out.len() >= (n - 1) * out_stride + head_dim);
    let mut buf = [const { MaybeUninit::<f32>::uninit() }; V_BLOCK_ROWS * WIDE_HEAD_MAX];
    let buf = buf.as_mut_ptr().cast::<f32>();
    let halves = HalfRows {
        p: k.as_ptr(),
        head_dim,
    };

    // Calls `$f::<N>` for the group of up to four tokens from `$first`.
    macro_rules! group {
        ($first:expr, $f:ident($($arg:expr),*)) => {
            match (n - $first).min(4) {
                1 => $f::<1>($($arg),*),
                2 => $f::<2>($($arg),*),
                3 => $f::<3>($($arg),*),
                _ => $f::<4>($($arg),*),
            }
        };
    }

    for j0 in (0..max_kv).step_by(PANEL_ROWS) {
        let rows = j0..max_kv.min(j0 + PANEL_ROWS);
        let len = rows.len();
        // SAFETY: the rows are in `k`; a panel fits the buffer.
        unsafe { pack_panel(halves, rows, head_dim, buf) };
        // A last, short panel goes by way of the stack.
        let mut short = [0.0f32; 4 * PANEL_ROWS];
        for first in (0..n).step_by(4) {
            // SAFETY: the group's queries are among the `n`; a whole panel's
            // scores end by `max_kv` in every token's row, and `short` holds
            // four rows of them.
            unsafe {
                let q = q.as_ptr().add(first * q_stride);
                let (to, stride) = if len == PANEL_ROWS {
                    let to = scores.as_mut_ptr().add(first * scores_stride + j0);
                    (to, scores_stride)
                } else {
                    (short.as_mut_ptr(), PANEL_ROWS)
                };
                group!(
                    first,
                    qk_panel(q, q_stride, buf, head_dim, scale, to, stride)
                );
            }
            if len < PANEL_ROWS {
                for t in first..n.min(first + 4) {
                    let from = (t - first) * PANEL_ROWS;
                    scores[t * scores_stride + j0..t * scores_stride + max_kv]
                        .copy_from_slice(&short[from..from + len]);
                }
            }
        }
    }
    let mut sums = [0.0f32; MAX_BATCH];
    for t in 0..n {
        let row = &mut scores[t * scores_stride..t * scores_stride + max_kv];
        let (own, later) = row.split_at_mut(kv_lens[t]);
        // SAFETY: `neon` is enabled.
        sums[t] = unsafe {
            if crate::fast_exp() {
                softmax_impl::<true, false>(own)
            } else {
                softmax_impl::<false, false>(own)
            }
        };
        later.fill(0.0);
        out[t * out_stride..t * out_stride + head_dim].fill(0.0);
    }
    for j0 in (0..max_kv).step_by(V_BLOCK_ROWS) {
        let len = max_kv.min(j0 + V_BLOCK_ROWS) - j0;
        // SAFETY: rows `j0..j0 + len` are in `v`, and fit the buffer.
        let v = unsafe {
            widen_f16(v.as_ptr().add(j0 * head_dim), buf, len * head_dim);
            core::slice::from_raw_parts(buf, len * head_dim)
        };
        for first in (0..n).step_by(4) {
            let o = &mut out[first * out_stride..];
            let sc = &scores[first * scores_stride + j0..];
            // SAFETY: the group's tokens are among the `n`, each with `len`
            // weights from `j0`.
            unsafe {
                group!(
                    first,
                    add_v_rows(v, 0..len, head_dim, sc, scores_stride, o, out_stride)
                );
            }
        }
    }
    for t in 0..n {
        // An empty prefix has no probability mass. Match the scalar zero output.
        if kv_lens[t] == 0 {
            out[t * out_stride..t * out_stride + head_dim].fill(0.0);
            continue;
        }
        let inv = 1.0 / sums[t];
        for o in &mut out[t * out_stride..t * out_stride + head_dim] {
            *o *= inv;
        }
    }
}

/// [`attention_head_f16_batch`] with the bits of the plain order, which the
/// one-token call takes unless the register kernel is selected.
///
/// # Safety
/// As [`attention_head_f16_batch`].
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn attention_f16_exact(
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
    assert!((1..=MAX_BATCH).contains(&n));
    if crate::shared_attention() {
        // SAFETY: the caller's features and lengths.
        unsafe {
            attention_f16_shared(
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
    let min_kv = kv_lens.iter().copied().min().unwrap_or(0);

    // Calls `$f::<N>` for the group of up to four tokens from `$first`.
    macro_rules! group {
        ($first:expr, $f:ident($($arg:expr),*)) => {
            match (n - $first).min(4) {
                1 => $f::<1>($($arg),*),
                2 => $f::<2>($($arg),*),
                3 => $f::<3>($($arg),*),
                _ => $f::<4>($($arg),*),
            }
        };
    }

    for j0 in (0..min_kv).step_by(K_BLOCK_ROWS) {
        for first in (0..n).step_by(4) {
            let rows = j0..min_kv.min(j0 + K_BLOCK_ROWS);
            let q = &q[first * q_stride..];
            let scores = &mut scores[first * scores_stride..];
            // SAFETY: the group's tokens are among the `n` the caller sized
            // `q` and `scores` for, and `rows` is in `k`.
            unsafe {
                group!(
                    first,
                    qk_rows_f16(q, q_stride, k, rows, head_dim, scale, scores, scores_stride)
                )
            };
        }
    }
    for t in 0..n {
        let q = &q[t * q_stride..];
        let kv_len = kv_lens[t];
        let sc = &mut scores[t * scores_stride..t * scores_stride + kv_len];
        // SAFETY: token `t` has `kv_len` rows.
        unsafe {
            qk_rows_f16::<1>(q, 0, k, min_kv..kv_len, head_dim, scale, sc, 0);
            softmax(sc);
        }
        out[t * out_stride..t * out_stride + head_dim].fill(0.0);
    }
    for j0 in (0..min_kv).step_by(V_BLOCK_ROWS) {
        for first in (0..n).step_by(4) {
            let rows = j0..min_kv.min(j0 + V_BLOCK_ROWS);
            let sc = &scores[first * scores_stride..];
            let o = &mut out[first * out_stride..];
            // SAFETY: every token has at least `min_kv` rows, and the group's
            // tokens are among the `n`.
            unsafe {
                group!(
                    first,
                    add_v_rows_f16(v, rows, head_dim, sc, scores_stride, o, out_stride)
                )
            };
        }
    }
    for t in 0..n {
        let (sc, o) = (&scores[t * scores_stride..], &mut out[t * out_stride..]);
        for j0 in (min_kv..kv_lens[t]).step_by(V_BLOCK_ROWS) {
            let rows = j0..kv_lens[t].min(j0 + V_BLOCK_ROWS);
            // SAFETY: token `t` has `kv_lens[t]` rows.
            unsafe { add_v_rows_f16::<1>(v, rows, head_dim, sc, 0, o, 0) };
        }
    }
}

/// One-head attention over GGML `Q8_0` K/V rows (`f16 d` + `i8[32]` blocks)
/// with NEON widening of `i8` lanes to f32 and FMA accumulation. Same
/// structure/tolerance as [`attention_head_f16_fp16`] vs the scalar Q8
/// reference.
///
/// # Safety
/// Requires `neon`; `head_dim` is a multiple of 32, `q.len() == out.len() ==
/// head_dim`, `k.len() == v.len() == kv_len * (head_dim / 32) * 34`,
/// `scores.len() >= kv_len`.
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub(crate) unsafe fn attention_head_q8(
    q: &[f32],
    k: &[u8],
    v: &[u8],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let nb = head_dim / QK;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let qp = q.as_ptr();
    for t in 0..kv_len {
        let row = &k[t * row_bytes..(t + 1) * row_bytes];
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let blk = &row[b * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
            let d = {
                // SAFETY: a block starts with its two scale bytes.
                f16_to_f32(unsafe { ld_u16(blk[..2].as_ptr()) })
            };
            let sc = vdupq_n_f32(d);
            let qs = blk.as_ptr();
            for half in 0..2 {
                // SAFETY: b < nb, half < 2, so qs + half*16 reads 16 bytes
                // inside the block's 32 quantized values; q has head_dim f32
                // and the four 4-lane groups stay within head_dim.
                unsafe {
                    let raw = ld_s8x16(qs.add(2 + half * 16).cast::<i8>());
                    let lo16 = vmovl_s8(vget_low_s8(raw));
                    let hi16 = vmovl_s8(vget_high_s8(raw));
                    let g0 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
                    let g1 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
                    let g2 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
                    let g3 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
                    let base = b * QK + half * 16;
                    acc0 = vfmaq_f32(acc0, load_f32x4(qp.add(base)), g0);
                    acc1 = vfmaq_f32(acc1, load_f32x4(qp.add(base + 4)), g1);
                    acc2 = vfmaq_f32(acc2, load_f32x4(qp.add(base + 8)), g2);
                    acc3 = vfmaq_f32(acc3, load_f32x4(qp.add(base + 12)), g3);
                }
            }
        }
        let s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        scores[t] = s * scale;
    }
    // SAFETY: `neon` is enabled and `scores[..kv_len]` is valid.
    unsafe { softmax(&mut scores[..kv_len]) };
    out[..head_dim].fill(0.0);
    let op = out.as_mut_ptr();
    // A block of V rows at a time, each adding to the sums in `out`, so that
    // the rows are read in order instead of once for every 16 columns.
    for j0 in (0..kv_len).step_by(V_BLOCK_ROWS) {
        let rows = j0..kv_len.min(j0 + V_BLOCK_ROWS);
        let mut d = 0usize;
        while d + 16 <= head_dim {
            // SAFETY: d + 16 <= head_dim == out.len().
            let (mut a0, mut a1, mut a2, mut a3) = unsafe {
                (
                    ld_f32x4(op.add(d)),
                    ld_f32x4(op.add(d + 4)),
                    ld_f32x4(op.add(d + 8)),
                    ld_f32x4(op.add(d + 12)),
                )
            };
            let b = d / QK;
            let qs_off = d % QK;
            for t in rows.clone() {
                let pv = vdupq_n_f32(scores[t]);
                let row = &v[t * row_bytes..(t + 1) * row_bytes];
                let blk = &row[b * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
                let sc = vdupq_n_f32({
                    // SAFETY: a block starts with its two scale bytes.
                    f16_to_f32(unsafe { ld_u16(blk[..2].as_ptr()) })
                });
                // SAFETY: b < nb and qs_off is 0 or 16, so 16 bytes at
                // blk[2 + qs_off..] stay inside the 32 quantized values.
                unsafe {
                    let raw = ld_s8x16(blk.as_ptr().add(2 + qs_off).cast::<i8>());
                    let lo16 = vmovl_s8(vget_low_s8(raw));
                    let hi16 = vmovl_s8(vget_high_s8(raw));
                    let g0 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
                    let g1 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))));
                    let g2 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
                    let g3 = vmulq_f32(sc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))));
                    a0 = vfmaq_f32(a0, pv, g0);
                    a1 = vfmaq_f32(a1, pv, g1);
                    a2 = vfmaq_f32(a2, pv, g2);
                    a3 = vfmaq_f32(a3, pv, g3);
                }
            }
            // SAFETY: d + 16 <= head_dim == out.len().
            unsafe {
                st_f32x4(op.add(d), a0);
                st_f32x4(op.add(d + 4), a1);
                st_f32x4(op.add(d + 8), a2);
                st_f32x4(op.add(d + 12), a3);
            }
            d += 16;
        }
    }
}

// ------------------------------------------------------ DeltaNet recurrence

/// `dot(row * decay, k)` of `R` consecutive state rows of `s` values, four
/// accumulators a row. Nothing is stored: [`delta_update`] rounds
/// `row * decay` again, to the same value. The rows share each load of `k`,
/// and `4 * R` independent accumulators keep the FMA pipes busy. `AHEAD`
/// prefetches the `R` rows after these: with short rows side by side, the A8
/// does not see it coming.
///
/// # Safety
/// Requires `neon`; `rows` is valid for `R * s` reads and `k.len() == s`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn delta_scan<const R: usize, const AHEAD: bool>(
    rows: *const f32,
    k: &[f32],
    decay: f32,
) -> [f32; R] {
    let s = k.len();
    let kp = k.as_ptr();
    let vdecay = vdupq_n_f32(decay);
    let mut a = [[vdupq_n_f32(0.0); 4]; R];
    let mut i = 0usize;
    while i + 16 <= s {
        // SAFETY: i + 16 <= s for `k` and for each of the `R` rows.
        unsafe {
            let kv: [float32x4_t; 4] = core::array::from_fn(|c| load_f32x4(kp.add(i + 4 * c)));
            for r in 0..R {
                if AHEAD {
                    prefetch(rows.wrapping_add((r + R) * s + i).cast());
                }
                for c in 0..4 {
                    let x = vmulq_f32(load_f32x4(rows.add(r * s + i + 4 * c)), vdecay);
                    a[r][c] = vfmaq_f32(a[r][c], x, kv[c]);
                }
            }
        }
        i += 16;
    }
    while i + 4 <= s {
        // SAFETY: i + 4 <= s.
        unsafe {
            let kv = load_f32x4(kp.add(i));
            for r in 0..R {
                let x = vmulq_f32(load_f32x4(rows.add(r * s + i)), vdecay);
                a[r][0] = vfmaq_f32(a[r][0], x, kv);
            }
        }
        i += 4;
    }
    core::array::from_fn(|r| {
        let mut sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(a[r][0], a[r][1]),
            vaddq_f32(a[r][2], a[r][3]),
        ));
        for i in i..s {
            // SAFETY: i < s.
            let x = unsafe { *rows.add(r * s + i) } * decay;
            sum += x * k[i];
        }
        sum
    })
}

/// `row = row * decay + k * d[r]` for `R` consecutive state rows, and each new
/// row's dot with `q`.
///
/// # Safety
/// Requires `neon`; `rows` is valid for `R * s` reads and writes and
/// `k.len() == q.len() == s`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn delta_update<const R: usize>(
    rows: *mut f32,
    k: &[f32],
    q: &[f32],
    decay: f32,
    d: &[f32],
) -> [f32; R] {
    let s = k.len();
    let (kp, qp) = (k.as_ptr(), q.as_ptr());
    let vdecay = vdupq_n_f32(decay);
    let vd: [float32x4_t; R] = core::array::from_fn(|r| vdupq_n_f32(d[r]));
    let mut b = [[vdupq_n_f32(0.0); 4]; R];
    let mut i = 0usize;
    while i + 16 <= s {
        // SAFETY: i + 16 <= s for `k`, `q` and each of the `R` rows.
        unsafe {
            let kv: [float32x4_t; 4] = core::array::from_fn(|c| load_f32x4(kp.add(i + 4 * c)));
            let qv: [float32x4_t; 4] = core::array::from_fn(|c| load_f32x4(qp.add(i + 4 * c)));
            for r in 0..R {
                for c in 0..4 {
                    let at = rows.add(r * s + i + 4 * c);
                    let x = vfmaq_f32(vmulq_f32(load_f32x4(at), vdecay), kv[c], vd[r]);
                    st_f32x4(at, x);
                    b[r][c] = vfmaq_f32(b[r][c], x, qv[c]);
                }
            }
        }
        i += 16;
    }
    while i + 4 <= s {
        // SAFETY: i + 4 <= s.
        unsafe {
            let (kv, qv) = (load_f32x4(kp.add(i)), load_f32x4(qp.add(i)));
            for r in 0..R {
                let at = rows.add(r * s + i);
                let x = vfmaq_f32(vmulq_f32(load_f32x4(at), vdecay), kv, vd[r]);
                st_f32x4(at, x);
                b[r][0] = vfmaq_f32(b[r][0], x, qv);
            }
        }
        i += 4;
    }
    core::array::from_fn(|r| {
        let mut sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(b[r][0], b[r][1]),
            vaddq_f32(b[r][2], b[r][3]),
        ));
        for i in i..s {
            // SAFETY: i < s, and row `r` has `s` values.
            unsafe {
                let at = rows.add(r * s + i);
                let x = *at * decay + k[i] * d[r];
                *at = x;
                sum += x * q[i];
            }
        }
        sum
    })
}

/// Single-token gated DeltaNet recurrence
/// (`M[j * S + i] = S[i][j]`, see `compute::delta_net_step_scalar`). Rows of
/// the state are independent and are stepped four at a time; each row's
/// arithmetic, and so its bits, is that of one row alone.
///
/// # Safety
/// Requires `neon`; `state.len() == S*S`, `q.len() == k.len() == v.len() == S`,
/// `delta.len() >= S`, `out.len() >= S`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn delta_net_step<const AHEAD: bool>(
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
    assert!(state.len() >= s * s && q.len() == s && k.len() == s);
    let decay = expf(gate);
    let scale = 1.0 / sqrtf(s as f32);
    let sp = state.as_mut_ptr();
    let mut j = 0usize;
    while j + 4 <= s {
        // SAFETY: rows j..j + 4 are inside the `s * s` state.
        unsafe {
            let sum = delta_scan::<4, AHEAD>(sp.add(j * s), k, decay);
            for r in 0..4 {
                delta[j + r] = (v[j + r] - sum[r]) * beta;
            }
            // Two rows at a time: the update also holds `q` in registers.
            for r in [0, 2] {
                let at = j + r;
                let o = delta_update::<2>(sp.add(at * s), k, q, decay, &delta[at..at + 2]);
                out[at] = o[0] * scale;
                out[at + 1] = o[1] * scale;
            }
        }
        j += 4;
    }
    while j < s {
        // SAFETY: row j is inside the state.
        unsafe {
            let sum = delta_scan::<1, false>(sp.add(j * s), k, decay);
            delta[j] = (v[j] - sum[0]) * beta;
            out[j] = delta_update::<1>(sp.add(j * s), k, q, decay, &delta[j..=j])[0] * scale;
        }
        j += 1;
    }
}

/// [`delta_net_step`] a row at a time, the reference for the blocked rows.
///
/// # Safety
/// As [`delta_net_step`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn delta_net_step_by_row(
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
    let decay = expf(gate);
    let scale = 1.0 / sqrtf(s as f32);
    for j in 0..s {
        let row = state[j * s..(j + 1) * s].as_mut_ptr();
        // SAFETY: `row` has `s` values.
        unsafe {
            delta[j] = (v[j] - delta_scan::<1, false>(row, k, decay)[0]) * beta;
            out[j] = delta_update::<1>(row, k, q, decay, &delta[j..=j])[0] * scale;
        }
    }
}

// ------------------------------------------------- Q4_0x4 (interleaved)

/// `sdot acc.4s, w.16b, x.4b[LANE]`: lane `r` of `acc` gains the dot of
/// bytes `4r..4r+4` of `w` with bytes `4*LANE..4*LANE+4` of `x`.
macro_rules! sdot_lane {
    ($acc:expr, $w:expr, $x:expr, $lane:literal) => {{
        let mut r = $acc;
        // SAFETY: register-only instruction; callers enable `dotprod`.
        unsafe {
            asm!(
                concat!("sdot {r:v}.4s, {w:v}.16b, {x:v}.4b[", $lane, "]"),
                r = inout(vreg) r,
                w = in(vreg) $w,
                x = in(vreg) $x,
                options(pure, nomem, nostack),
            );
        }
        r
    }};
}

/// One interleaved block of a 4-row group, unpacked: the eight 16-byte
/// weight vectors (`lo[k]`, `hi[k]`, values ×16) and the four row scales.
#[derive(Clone, Copy)]
pub(crate) struct Q4x4Block {
    pub(crate) lo: [int8x16_t; 4],
    pub(crate) hi: [int8x16_t; 4],
    pub(crate) d: float32x4_t,
}

/// Loads block `bp` of a [`compute::GgmlType::Q4_0x4`] group (72 bytes:
/// four f16 scales, then four chunks already XORed with 0x88 at repack
/// time, so a shift or a mask yields `(nibble - 8) * 16` as i8).
///
/// # Safety
/// Requires `neon`; `bp` must be valid for 72 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_q4x4_block(bp: *const u8) -> Q4x4Block {
    let m = vdupq_n_u8(0xF0);
    let d: float32x4_t;
    // SAFETY: the caller guarantees 72 readable bytes at `bp`. `bp` may be
    // unaligned (group blocks are 72 bytes inside GGUF tensor data): the
    // 8-byte LDR relies on weights living in Normal memory with SCTLR_EL1.A
    // clear, the same assumption as `load_scale` above (true for host OSes,
    // Android, and the kernel's MMU setup). The scales
    // are four consecutive f16 (8 bytes); FCVTL widens each exactly, so lane
    // `i` equals `load_scale` of row `i`'s original block.
    unsafe {
        asm!(
            "ldr {t:d}, [{p}]",
            "fcvtl {o:v}.4s, {t:v}.4h",
            p = in(reg) bp,
            t = out(vreg) _,
            o = out(vreg) d,
            options(pure, readonly, nostack, preserves_flags),
        );
        let q = [
            ld_u8x16(bp.add(8)),
            ld_u8x16(bp.add(24)),
            ld_u8x16(bp.add(40)),
            ld_u8x16(bp.add(56)),
        ];
        let lo = q.map(|v| vreinterpretq_s8_u8(vshlq_n_u8::<4>(v)));
        let hi = q.map(|v| vreinterpretq_s8_u8(vandq_u8(v, m)));
        Q4x4Block { lo, hi, d }
    }
}

/// Exact per-row block sums ×16 of a 4-row group against one Q8_0
/// activation block (`x0` = elements 0..16, `x1` = 16..32), as lanes
/// `[r0, r1, r2, r3]`: eight lane-indexed SDOTs, no horizontal adds.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn group_sum_q4x4(w: &Q4x4Block, x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    let s = vdupq_n_s32(0);
    let s = sdot_lane!(s, w.lo[0], x0, "0");
    let s = sdot_lane!(s, w.lo[1], x0, "1");
    let s = sdot_lane!(s, w.lo[2], x0, "2");
    let s = sdot_lane!(s, w.lo[3], x0, "3");
    let s = sdot_lane!(s, w.hi[0], x1, "0");
    let s = sdot_lane!(s, w.hi[1], x1, "1");
    let s = sdot_lane!(s, w.hi[2], x1, "2");
    sdot_lane!(s, w.hi[3], x1, "3")
}

/// One row of a `Q4_0x4` matrix against `tokens` activation rows, through
/// gathered GGUF blocks (rows outside whole aligned groups). Same float
/// operations as the Q4_0 per-row paths.
///
/// # Safety
/// Requires `neon` + `dotprod`; `xq` holds `tokens` Q8_0 rows of `w.cols()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn q4x4_row(
    w: &WeightMatrix<'_>,
    r: usize,
    xq: &[u8],
    tokens: usize,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let mut acc = [0f32; MATMUL_BATCH];
    debug_assert!(tokens <= MATMUL_BATCH && out.len() >= tokens);
    for b in 0..nb {
        let blk = w.q4_0_block(r, b);
        // SAFETY: `blk` is a complete 18-byte block on the stack; activation
        // offsets stay inside `xq` (`tokens * qrow` bytes).
        unsafe {
            let (w0, w1) = unpack_q4_0(blk.as_ptr().add(2));
            let dw = load_scale(blk.as_ptr());
            for (t, a) in acc.iter_mut().enumerate().take(tokens) {
                let xb = xq.as_ptr().add(t * qrow + b * Q8_0_BLOCK_BYTES);
                let isum = block_sum_sdot(w0, w1, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                *a += (isum as f32) * (dw * load_scale(xb));
            }
        }
    }
    out[..tokens].copy_from_slice(&acc[..tokens]);
}

/// `Q4_0x4` weight × Q8_0 activation GEMV. Bit-identical to
/// [`matvec_q4_0_sdot`] on the original layout: the integer block sums are
/// exact and every row accumulates `f32(isum) * (d * dx)` in block order.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q4_0x4`, shapes as for
/// [`matvec_q4_0_sdot`].
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q4_0x4_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let gbytes = w.row_bytes() * 4;
    let full = w.rows() / 4 * 4;
    let base = w.data().as_ptr();
    let xp = xq.as_ptr();
    let mut idx = 0usize;
    while idx < out.len() {
        let r = rows.start + idx;
        if r.is_multiple_of(4) && r + 4 <= full && idx + 4 <= out.len() {
            // SAFETY: group `r / 4` lies inside `w.data()` (`r + 4 <= full`);
            // block and activation offsets stay inside their slices.
            unsafe {
                let gp = base.add(r / 4 * gbytes);
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..nb {
                    let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
                    let xb = xp.add(b * Q8_0_BLOCK_BYTES);
                    let sums = group_sum_q4x4(&blk, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                    acc = vaddq_f32(
                        acc,
                        vmulq_f32(scaled16_to_f32(sums), vmulq_n_f32(blk.d, load_scale(xb))),
                    );
                }
                st_f32x4(out.as_mut_ptr().add(idx), acc);
            }
            idx += 4;
        } else {
            // SAFETY: features as required; one activation row.
            unsafe { q4x4_row(w, r, xq, 1, &mut out[idx..idx + 1]) };
            idx += 1;
        }
    }
}

/// Token rows per register-blocked Q4_0x4 GEMM tile. Each tile computes
/// `Q4X4_TILE_T` tokens × one 4-weight-row interleaved group across all
/// blocks, keeping only `Q4X4_TILE_T` f32x4 accumulators live instead of
/// `MATMUL_BATCH`. The arithmetic per output is identical to the legacy
/// per-token loop (see `q4x4_acc_token!`).
const Q4X4_TILE_T: usize = 8;

/// Accumulate one token's block contribution into a named f32x4 accumulator.
/// Same operation order as the legacy kernel: scale = d * dx
/// (`vmulq_n_f32`), product = sums * scale (`vmulq_f32`), then add to the
/// previous accumulator (`vaddq_f32`); no FMA contraction.
macro_rules! q4x4_acc_token {
    ($acc:ident, $blk:expr, $xq:expr, $qrow:expr, $b:expr, $t:literal) => {{
        let xb = $xq.add($t * $qrow + $b * Q8_0_BLOCK_BYTES);
        let sums = group_sum_q4x4($blk, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
        let prod = vmulq_f32(scaled16_to_f32(sums), vmulq_n_f32($blk.d, load_scale(xb)));
        $acc = vaddq_f32($acc, prod);
    }};
}

/// Register-blocked tile bodies with named accumulator variables so LLVM
/// keeps them in NEON registers across the block loop (a `[float32x4_t; T]`
/// indexed by a loop stayed in memory when measured). Each tile writes
/// `out[t * out_stride..][..4]` for tokens `t in 0..T`.
///
/// # Safety
/// Requires `neon` + `dotprod`; `gp` points at a full group for `nb` blocks
/// (`nb * 72` bytes), `xq` at `T` activation rows of `nb` blocks (`T * qrow`
/// bytes, `qrow >= nb * 34`), and `out` at `T` token rows of at least 4 f32
/// each with stride `out_stride`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_tile1(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    out: *mut f32,
    _out_stride: usize,
) {
    let mut a0 = vdupq_n_f32(0.0);
    // SAFETY: caller guarantees the pointer bounds above.
    unsafe {
        for b in 0..nb {
            let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
            q4x4_acc_token!(a0, &blk, xq, qrow, b, 0);
        }
        st_f32x4(out, a0);
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_tile2(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    // SAFETY: caller guarantees the pointer bounds above.
    unsafe {
        for b in 0..nb {
            let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
            q4x4_acc_token!(a0, &blk, xq, qrow, b, 0);
            q4x4_acc_token!(a1, &blk, xq, qrow, b, 1);
        }
        st_f32x4(out.add(out_stride), a1);
        st_f32x4(out, a0);
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_tile3(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    // SAFETY: caller guarantees the pointer bounds above.
    unsafe {
        for b in 0..nb {
            let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
            q4x4_acc_token!(a0, &blk, xq, qrow, b, 0);
            q4x4_acc_token!(a1, &blk, xq, qrow, b, 1);
            q4x4_acc_token!(a2, &blk, xq, qrow, b, 2);
        }
        st_f32x4(out.add(2 * out_stride), a2);
        st_f32x4(out.add(out_stride), a1);
        st_f32x4(out, a0);
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_tile4(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    // SAFETY: caller guarantees the pointer bounds above.
    unsafe {
        for b in 0..nb {
            let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
            q4x4_acc_token!(a0, &blk, xq, qrow, b, 0);
            q4x4_acc_token!(a1, &blk, xq, qrow, b, 1);
            q4x4_acc_token!(a2, &blk, xq, qrow, b, 2);
            q4x4_acc_token!(a3, &blk, xq, qrow, b, 3);
        }
        st_f32x4(out.add(3 * out_stride), a3);
        st_f32x4(out.add(2 * out_stride), a2);
        st_f32x4(out.add(out_stride), a1);
        st_f32x4(out, a0);
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_tile8(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    // SAFETY: caller guarantees the pointer bounds above.
    unsafe {
        for b in 0..nb {
            let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
            q4x4_acc_token!(a0, &blk, xq, qrow, b, 0);
            q4x4_acc_token!(a1, &blk, xq, qrow, b, 1);
            q4x4_acc_token!(a2, &blk, xq, qrow, b, 2);
            q4x4_acc_token!(a3, &blk, xq, qrow, b, 3);
            q4x4_acc_token!(a4, &blk, xq, qrow, b, 4);
            q4x4_acc_token!(a5, &blk, xq, qrow, b, 5);
            q4x4_acc_token!(a6, &blk, xq, qrow, b, 6);
            q4x4_acc_token!(a7, &blk, xq, qrow, b, 7);
        }
        st_f32x4(out.add(7 * out_stride), a7);
        st_f32x4(out.add(6 * out_stride), a6);
        st_f32x4(out.add(5 * out_stride), a5);
        st_f32x4(out.add(4 * out_stride), a4);
        st_f32x4(out.add(3 * out_stride), a3);
        st_f32x4(out.add(2 * out_stride), a2);
        st_f32x4(out.add(out_stride), a1);
        st_f32x4(out, a0);
    }
}

/// Processes one aligned `Q4_0x4` group for `tile` tokens (1..=16) in
/// register-blocked tiles of [`Q4X4_TILE_T`] tokens plus a small tail.
///
/// # Safety
/// Requires `neon` + `dotprod`; pointers/lengths as for
/// [`gemm_q4x4_tile1`] with `tile` token rows starting at `xq`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q4x4_group(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    tile: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut t = 0usize;
    while t + Q4X4_TILE_T <= tile {
        // SAFETY: caller guarantees `tile` token rows and the pointers/lengths
        // required by the tile helpers; `t + Q4X4_TILE_T <= tile`.
        unsafe {
            if Q4X4_TILE_T == 8 {
                gemm_q4x4_tile8(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
            } else if Q4X4_TILE_T == 4 {
                gemm_q4x4_tile4(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
            } else {
                gemm_q4x4_tile1(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
            }
        }
        t += Q4X4_TILE_T;
    }
    while t < tile {
        let rem = tile - t;
        // SAFETY: caller guarantees the pointer/length bounds; `rem <= tile - t`
        // tokens remain valid and each branch advances exactly by its tile.
        unsafe {
            if rem >= 4 {
                gemm_q4x4_tile4(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 4;
            } else if rem == 3 {
                gemm_q4x4_tile3(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 3;
            } else if rem == 2 {
                gemm_q4x4_tile2(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 2;
            } else {
                gemm_q4x4_tile1(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 1;
            }
        }
    }
}

/// `Q4_0x4` batched matvec (prefill): register-blocked GEMM over
/// [`Q4X4_TILE_T`] tokens × 4 weight rows per group. Bit-identical to
/// [`matmul_q4_0_sdot`] on the original layout.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q4_0x4`, shapes as for
/// [`matmul_q4_0_sdot`].
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q4_0x4_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let row_count = rows.len();
    let gbytes = w.row_bytes() * 4;
    let full = w.rows() / 4 * 4;
    let base = w.data().as_ptr();
    let xp = xq.as_ptr();
    let mut col = [0f32; MATMUL_BATCH];
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(MATMUL_BATCH, tokens - t0);
        let xt = &xq[t0 * qrow..(t0 + tile) * qrow];
        let mut idx = 0usize;
        while idx < row_count {
            let r = rows.start + idx;
            if r.is_multiple_of(4) && r + 4 <= full && idx + 4 <= row_count {
                // SAFETY: group `r / 4` lies inside `w.data()`; activation
                // offsets stay inside `xq` (`tokens * qrow` bytes); `out` has
                // `tokens * row_count` f32 and `idx + 4 <= row_count`.
                unsafe {
                    let gp = base.add(r / 4 * gbytes);
                    gemm_q4x4_group(
                        gp,
                        nb,
                        xp.add(t0 * qrow),
                        qrow,
                        tile,
                        out.as_mut_ptr().add(t0 * row_count + idx),
                        row_count,
                    );
                }
                idx += 4;
            } else {
                // SAFETY: features as required; `xt` holds `tile` rows.
                unsafe { q4x4_row(w, r, xt, tile, &mut col) };
                for t in 0..tile {
                    out[(t0 + t) * row_count + idx] = col[t];
                }
                idx += 1;
            }
        }
        t0 += tile;
    }
}

/// Legacy per-token Q4_0x4 batched matvec, kept only as the differential
/// reference for tests. Bit-identical contract as before the G2 kernel.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q4_0x4`, shapes as for
/// [`matmul_q4_0_sdot`].
#[cfg(test)]
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q4_0x4_sdot_legacy(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let row_count = rows.len();
    let gbytes = w.row_bytes() * 4;
    let full = w.rows() / 4 * 4;
    let base = w.data().as_ptr();
    let xp = xq.as_ptr();
    let mut acc = [vdupq_n_f32(0.0); MATMUL_BATCH];
    let mut col = [0f32; MATMUL_BATCH];
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(MATMUL_BATCH, tokens - t0);
        let xt = &xq[t0 * qrow..(t0 + tile) * qrow];
        let mut idx = 0usize;
        while idx < row_count {
            let r = rows.start + idx;
            if r.is_multiple_of(4) && r + 4 <= full && idx + 4 <= row_count {
                // SAFETY: group `r / 4` lies inside `w.data()`; activation
                // offsets stay inside `xq` (`tokens * qrow` bytes).
                unsafe {
                    let gp = base.add(r / 4 * gbytes);
                    for b in 0..nb {
                        let blk = load_q4x4_block(gp.add(b * compute::Q4_0X4_GROUP_BLOCK_BYTES));
                        for (t, a) in acc.iter_mut().enumerate().take(tile) {
                            let xb = xp.add((t0 + t) * qrow + b * Q8_0_BLOCK_BYTES);
                            let sums =
                                group_sum_q4x4(&blk, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                            let prev = if b == 0 { vdupq_n_f32(0.0) } else { *a };
                            *a = vaddq_f32(
                                prev,
                                vmulq_f32(
                                    scaled16_to_f32(sums),
                                    vmulq_n_f32(blk.d, load_scale(xb)),
                                ),
                            );
                        }
                    }
                    for (t, a) in acc.iter().enumerate().take(tile) {
                        st_f32x4(out.as_mut_ptr().add((t0 + t) * row_count + idx), *a);
                    }
                }
                idx += 4;
            } else {
                // SAFETY: features as required; `xt` holds `tile` rows.
                unsafe { q4x4_row(w, r, xt, tile, &mut col) };
                for t in 0..tile {
                    out[(t0 + t) * row_count + idx] = col[t];
                }
                idx += 1;
            }
        }
        t0 += tile;
    }
}

// ------------------------------------------------- Q8_0x4 (interleaved)

/// One interleaved Q8_0 block of a 4-row group: eight 16-byte chunks of
/// four 4-byte row slices and the four row scales.
#[derive(Clone, Copy)]
pub(crate) struct Q8x4Block {
    pub(crate) q: [int8x16_t; 8],
    pub(crate) d: float32x4_t,
}

/// Loads block `bp` of a [`compute::GgmlType::Q8_0x4`] group (136 bytes:
/// four f16 scales, then eight 16-byte chunks; chunk `k` holds qs bytes
/// `4k..4k+4` of rows 0..4 in order).
///
/// # Safety
/// Requires `neon`; `bp` must be valid for 136 readable bytes.
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn load_q8x4_block(bp: *const u8) -> Q8x4Block {
    let d: float32x4_t;
    let q: [int8x16_t; 8];
    // SAFETY: the caller guarantees 136 readable bytes at `bp`. The 8-byte
    // scale load uses the same Normal-memory unaligned access assumption as
    // `load_scale` / `load_q4x4_block`; FCVTL widens each f16 exactly.
    unsafe {
        asm!(
            "ldr {t:d}, [{p}]",
            "fcvtl {o:v}.4s, {t:v}.4h",
            p = in(reg) bp,
            t = out(vreg) _,
            o = out(vreg) d,
            options(pure, readonly, nostack, preserves_flags),
        );
        q = [
            load_s8x16(bp.add(8)),
            load_s8x16(bp.add(8 + 16)),
            load_s8x16(bp.add(8 + 32)),
            load_s8x16(bp.add(8 + 48)),
            load_s8x16(bp.add(8 + 64)),
            load_s8x16(bp.add(8 + 80)),
            load_s8x16(bp.add(8 + 96)),
            load_s8x16(bp.add(8 + 112)),
        ];
    }
    Q8x4Block { q, d }
}

/// Exact per-row block sums of a 4-row Q8_0x4 group against one Q8_0
/// activation block (`x0` = elements 0..16, `x1` = 16..32), as lanes
/// `[r0, r1, r2, r3]`: eight lane-indexed SDOTs, no horizontal adds.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn group_sum_q8x4(w: &Q8x4Block, x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    let s = vdupq_n_s32(0);
    let s = sdot_lane!(s, w.q[0], x0, "0");
    let s = sdot_lane!(s, w.q[1], x0, "1");
    let s = sdot_lane!(s, w.q[2], x0, "2");
    let s = sdot_lane!(s, w.q[3], x0, "3");
    let s = sdot_lane!(s, w.q[4], x1, "0");
    let s = sdot_lane!(s, w.q[5], x1, "1");
    let s = sdot_lane!(s, w.q[6], x1, "2");
    sdot_lane!(s, w.q[7], x1, "3")
}

/// Same exact per-row sums as [`group_sum_q8x4`] but as two independent
/// four-SDOT chains added together, for the decode matvec's single live
/// accumulator chain.
///
/// # Safety
/// Requires `neon` + `dotprod`; operands are register values.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn group_sum_q8x4_split(w: &Q8x4Block, x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    let z = vdupq_n_s32(0);
    let a = sdot_lane!(z, w.q[0], x0, "0");
    let a = sdot_lane!(a, w.q[1], x0, "1");
    let a = sdot_lane!(a, w.q[2], x0, "2");
    let a = sdot_lane!(a, w.q[3], x0, "3");
    let b = sdot_lane!(z, w.q[4], x1, "0");
    let b = sdot_lane!(b, w.q[5], x1, "1");
    let b = sdot_lane!(b, w.q[6], x1, "2");
    let b = sdot_lane!(b, w.q[7], x1, "3");
    vaddq_s32(a, b)
}

/// One row of a `Q8_0x4` matrix against `tokens` activation rows, through
/// gathered GGUF blocks (rows outside whole aligned groups). Same float
/// operations as the Q8_0 per-row paths.
///
/// # Safety
/// Requires `neon` + `dotprod`; `xq` holds `tokens` Q8_0 rows of `w.cols()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn q8x4_row(
    w: &WeightMatrix<'_>,
    r: usize,
    xq: &[u8],
    tokens: usize,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let mut acc = [0f32; MATMUL_BATCH];
    debug_assert!(tokens <= MATMUL_BATCH && out.len() >= tokens);
    for b in 0..nb {
        let blk = w.q8_0_block(r, b);
        // SAFETY: `blk` is a complete 34-byte block on the stack; activation
        // offsets stay inside `xq` (`tokens * qrow` bytes).
        unsafe {
            let dw = load_scale(blk.as_ptr());
            let w0 = load_s8x16(blk.as_ptr().add(2));
            let w1 = load_s8x16(blk.as_ptr().add(18));
            for (t, a) in acc.iter_mut().enumerate().take(tokens) {
                let xb = xq.as_ptr().add(t * qrow + b * Q8_0_BLOCK_BYTES);
                let isum = block_sum_sdot(w0, w1, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                *a += (isum as f32) * (dw * load_scale(xb));
            }
        }
    }
    out[..tokens].copy_from_slice(&acc[..tokens]);
}

/// `Q8_0x4` weight × Q8_0 activation GEMV. Bit-identical to
/// [`matvec_q8_0_sdot`] on the original layout: the integer block sums are
/// exact and every row accumulates `f32(isum) * (d * dx)` in block order.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q8_0x4`, shapes as for
/// [`matvec_q8_0_sdot`].
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec_q8_0x4_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let gbytes = w.row_bytes() * 4;
    let full = w.rows() / 4 * 4;
    let base = w.data().as_ptr();
    let xp = xq.as_ptr();
    let mut idx = 0usize;
    while idx < out.len() {
        let r = rows.start + idx;
        if r.is_multiple_of(4) && r + 4 <= full && idx + 4 <= out.len() {
            // SAFETY: group `r / 4` lies inside `w.data()` (`r + 4 <= full`);
            // block and activation offsets stay inside their slices.
            unsafe {
                let gp = base.add(r / 4 * gbytes);
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..nb {
                    let blk = load_q8x4_block(gp.add(b * compute::Q8_0X4_GROUP_BLOCK_BYTES));
                    let xb = xp.add(b * Q8_0_BLOCK_BYTES);
                    let sums =
                        group_sum_q8x4_split(&blk, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                    acc = vaddq_f32(
                        acc,
                        vmulq_f32(vcvtq_f32_s32(sums), vmulq_n_f32(blk.d, load_scale(xb))),
                    );
                }
                st_f32x4(out.as_mut_ptr().add(idx), acc);
            }
            idx += 4;
        } else {
            // SAFETY: features as required; one activation row.
            unsafe { q8x4_row(w, r, xq, 1, &mut out[idx..idx + 1]) };
            idx += 1;
        }
    }
}

/// Token rows per register-blocked Q8_0x4 GEMM tile (`Q4X4_TILE_T`).
const Q8X4_TILE_T: usize = 8;

/// Accumulate one token's block contribution into a named f32x4 accumulator
/// with the same operation order as the Q8_0 kernels: scale = d * dx,
/// product = f32(sums) * scale, then add to the previous accumulator.
macro_rules! q8x4_acc_token {
    ($acc:ident, $blk:expr, $xq:expr, $qrow:expr, $b:expr, $t:literal) => {{
        let xb = $xq.add($t * $qrow + $b * Q8_0_BLOCK_BYTES);
        let sums = group_sum_q8x4($blk, load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
        let prod = vmulq_f32(vcvtq_f32_s32(sums), vmulq_n_f32($blk.d, load_scale(xb)));
        $acc = vaddq_f32($acc, prod);
    }};
}

macro_rules! q8x4_tile {
    ($name:ident, $(($acc:ident, $t:literal)),+) => {
        /// # Safety
        /// Requires `neon` + `dotprod`; `gp` points at a full group for
        /// `nb` blocks, `xq` at the token activation rows, and `out` at the
        /// token output rows with stride `out_stride`.
        #[inline]
        #[target_feature(enable = "neon,dotprod")]
        unsafe fn $name(
            gp: *const u8,
            nb: usize,
            xq: *const u8,
            qrow: usize,
            out: *mut f32,
            out_stride: usize,
        ) {
            $(let mut $acc = vdupq_n_f32(0.0);)+
            // SAFETY: caller guarantees the pointer bounds above.
            unsafe {
                for b in 0..nb {
                    let blk = load_q8x4_block(gp.add(b * compute::Q8_0X4_GROUP_BLOCK_BYTES));
                    $(q8x4_acc_token!($acc, &blk, xq, qrow, b, $t);)+
                }
                $(st_f32x4(out.add($t * out_stride), $acc);)+
            }
        }
    };
}

q8x4_tile!(gemm_q8x4_tile1, (a0, 0));
q8x4_tile!(gemm_q8x4_tile2, (a0, 0), (a1, 1));
q8x4_tile!(gemm_q8x4_tile3, (a0, 0), (a1, 1), (a2, 2));
q8x4_tile!(gemm_q8x4_tile4, (a0, 0), (a1, 1), (a2, 2), (a3, 3));
q8x4_tile!(
    gemm_q8x4_tile8,
    (a0, 0),
    (a1, 1),
    (a2, 2),
    (a3, 3),
    (a4, 4),
    (a5, 5),
    (a6, 6),
    (a7, 7)
);

/// Processes one aligned `Q8_0x4` group for `tile` tokens in
/// register-blocked tiles of [`Q8X4_TILE_T`] tokens plus a small tail.
///
/// # Safety
/// Requires `neon` + `dotprod`; pointers/lengths as for
/// [`gemm_q8x4_tile1`] with `tile` token rows starting at `xq`.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn gemm_q8x4_group(
    gp: *const u8,
    nb: usize,
    xq: *const u8,
    qrow: usize,
    tile: usize,
    out: *mut f32,
    out_stride: usize,
) {
    let mut t = 0usize;
    while t + Q8X4_TILE_T <= tile {
        // SAFETY: caller guarantees `tile` token rows and the pointers/lengths
        // required by the tile helpers.
        unsafe {
            gemm_q8x4_tile8(
                gp,
                nb,
                xq.add(t * qrow),
                qrow,
                out.add(t * out_stride),
                out_stride,
            );
        }
        t += Q8X4_TILE_T;
    }
    while t < tile {
        let rem = tile - t;
        // SAFETY: caller guarantees the pointer/length bounds; each branch
        // advances exactly by its tile.
        unsafe {
            if rem >= 4 {
                gemm_q8x4_tile4(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 4;
            } else if rem == 3 {
                gemm_q8x4_tile3(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 3;
            } else if rem == 2 {
                gemm_q8x4_tile2(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 2;
            } else {
                gemm_q8x4_tile1(
                    gp,
                    nb,
                    xq.add(t * qrow),
                    qrow,
                    out.add(t * out_stride),
                    out_stride,
                );
                t += 1;
            }
        }
    }
}

/// `Q8_0x4` batched matvec (prefill): register-blocked GEMM over
/// [`Q8X4_TILE_T`] tokens × 4 weight rows per group. Bit-identical to
/// [`matmul_q8_0_sdot`] on the original layout.
///
/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q8_0x4`, shapes as for
/// [`matmul_q8_0_sdot`].
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matmul_q8_0x4_sdot(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let row_count = rows.len();
    let gbytes = w.row_bytes() * 4;
    let full = w.rows() / 4 * 4;
    let base = w.data().as_ptr();
    let xp = xq.as_ptr();
    let mut col = [0f32; MATMUL_BATCH];
    let mut t0 = 0usize;
    while t0 < tokens {
        let tile = core::cmp::min(MATMUL_BATCH, tokens - t0);
        let xt = &xq[t0 * qrow..(t0 + tile) * qrow];
        let mut idx = 0usize;
        while idx < row_count {
            let r = rows.start + idx;
            if r.is_multiple_of(4) && r + 4 <= full && idx + 4 <= row_count {
                // SAFETY: group `r / 4` lies inside `w.data()`; activation
                // offsets stay inside `xq` (`tokens * qrow` bytes); `out` has
                // `tokens * row_count` f32 and `idx + 4 <= row_count`.
                unsafe {
                    let gp = base.add(r / 4 * gbytes);
                    gemm_q8x4_group(
                        gp,
                        nb,
                        xp.add(t0 * qrow),
                        qrow,
                        tile,
                        out.as_mut_ptr().add(t0 * row_count + idx),
                        row_count,
                    );
                }
                idx += 4;
            } else {
                // SAFETY: features as required; `xt` holds `tile` rows.
                unsafe { q8x4_row(w, r, xt, tile, &mut col) };
                for t in 0..tile {
                    out[(t0 + t) * row_count + idx] = col[t];
                }
                idx += 1;
            }
        }
        t0 += tile;
    }
}

#[cfg(test)]
mod exp_scaling_tests {
    use super::*;

    /// Every `f32`: the direct scaling gives the two-step scaling's bits.
    /// Run with `--release -- --ignored`.
    #[test]
    #[ignore = "exhaustive: all 2^32 inputs"]
    fn direct_exp_scaling_matches_for_every_f32() {
        // SAFETY: NEON is part of the AArch64 baseline; values on the stack.
        unsafe {
            let bits = |v| {
                let mut out = [0f32; 4];
                st_f32x4(out.as_mut_ptr(), v);
                out.map(f32::to_bits)
            };
            for at in (0..1u64 << 32).step_by(4) {
                let x: [f32; 4] = core::array::from_fn(|i| f32::from_bits(at as u32 + i as u32));
                let v = ld_f32x4(x.as_ptr());
                assert_eq!(
                    bits(exp_ps_n::<1, false, true>([v])[0]),
                    bits(exp_ps_n::<1, false, false>([v])[0]),
                    "{at:08x}"
                );
                assert_eq!(
                    bits(exp_ps_n::<1, true, true>([v])[0]),
                    bits(exp_ps_n::<1, true, false>([v])[0]),
                    "nonpos {at:08x}"
                );
            }
        }
    }
}
