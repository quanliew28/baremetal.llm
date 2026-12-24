//! `Q4_0x4` / `Q8_0x4` prompt GEMM with four tokens' activations interleaved:
//! 16 tokens × 4 rows a step in assembly, then 4 × 4 in intrinsics.
//!
//! The kernel shape follows `ggml_gemm_q4_0_4x4_q8_0` /
//! `ggml_gemm_q8_0_4x4_q8_0` and `ggml_quantize_mat_q8_0_4x4` of llama.cpp
//! (`ggml/src/ggml-cpu/arch/arm/repack.cpp`, MIT License, Copyright (c)
//! 2023-2024 The ggml authors), rewritten for this crate. Unlike there, the
//! activations are interleaved from the ordinary per-token `Q8_0` rows, and
//! each block's product and sum stay separate operations, so the results are
//! bit-identical to the scalar reference.

use crate::neon::{
    ld_f32x4, load_q4x4_block, load_q8x4_block, load_s8x16, load_scale, matvec_q4_0x4_sdot,
    matvec_q8_0x4_sdot, q4x4_row, q8x4_row, scaled16_to_f32, sdot_lane, st_f32x4,
};
use compute::{
    WeightMatrix, Q4_0X4_GROUP_BLOCK_BYTES, Q8_0X4_GROUP_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK,
};
use core::arch::aarch64::*;
use core::mem::MaybeUninit;
use core::ops::Range;

/// Longest row, in blocks, the interleave buffer holds; longer rows go to
/// the older kernel.
const MAX_BLOCKS: usize = 128;

/// One block of four tokens: their scales, then eight vectors, vector `k`
/// holding each token's elements `4k..4k+4`.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Quad {
    d: [f32; 4],
    q: [[i8; 16]; 8],
}

/// Interleaves the four `Q8_0` rows at `rows`; block `b` goes to
/// `out[b * stride]`.
///
/// # Safety
/// Requires `neon`; each of `rows` must hold `nb` blocks and `out` take
/// `(nb - 1) * stride + 1` quads.
#[target_feature(enable = "neon")]
unsafe fn interleave(rows: [*const u8; 4], nb: usize, out: *mut Quad, stride: usize) {
    for b in 0..nb {
        // SAFETY: block `b` of each of the four rows; one quad of `out`.
        unsafe {
            let quad = &mut *out.add(b * stride);
            let p = rows.map(|row| row.add(b * Q8_0_BLOCK_BYTES));
            for (t, d) in quad.d.iter_mut().enumerate() {
                *d = load_scale(p[t]);
            }
            for h in 0..2 {
                let v = p.map(|p| vreinterpretq_s32_s8(load_s8x16(p.add(2 + 16 * h))));
                let lo01 = vreinterpretq_s64_s32(vtrn1q_s32(v[0], v[1]));
                let hi01 = vreinterpretq_s64_s32(vtrn2q_s32(v[0], v[1]));
                let lo23 = vreinterpretq_s64_s32(vtrn1q_s32(v[2], v[3]));
                let hi23 = vreinterpretq_s64_s32(vtrn2q_s32(v[2], v[3]));
                let words = [
                    vtrn1q_s64(lo01, lo23),
                    vtrn1q_s64(hi01, hi23),
                    vtrn2q_s64(lo01, lo23),
                    vtrn2q_s64(hi01, hi23),
                ];
                for (k, word) in words.into_iter().enumerate() {
                    vst1q_s8(quad.q[4 * h + k].as_mut_ptr(), vreinterpretq_s8_s64(word));
                }
            }
        }
    }
}

/// Four tokens (one quad) of the 16-token loop: eight activation vectors into
/// four integer sums, then the block's scaled product added to the four float
/// sums. `fmul` then `fadd`, not `fmla`, keeps the reference's rounding.
macro_rules! quad_asm {
    ($at:literal, $cvt:literal, $a0:literal, $a1:literal, $a2:literal, $a3:literal) => {
        concat!(
            "movi v24.4s, #0\n movi v25.4s, #0\n movi v26.4s, #0\n movi v27.4s, #0\n",
            vec_asm!($at, "16", "v16"),
            vec_asm!($at, "32", "v17"),
            vec_asm!($at, "48", "v18"),
            vec_asm!($at, "64", "v19"),
            vec_asm!($at, "80", "v20"),
            vec_asm!($at, "96", "v21"),
            vec_asm!($at, "112", "v22"),
            vec_asm!($at, "128", "v23"),
            "ldr q30, [{x}, #",
            $at,
            "]\n",
            "scvtf v24.4s, v24.4s",
            $cvt,
            "\n",
            "scvtf v25.4s, v25.4s",
            $cvt,
            "\n",
            "scvtf v26.4s, v26.4s",
            $cvt,
            "\n",
            "scvtf v27.4s, v27.4s",
            $cvt,
            "\n",
            "fmul v29.4s, v28.4s, v30.s[0]\n",
            "fmul v31.4s, v28.4s, v30.s[1]\n",
            "fmul v24.4s, v24.4s, v29.4s\n",
            "fmul v25.4s, v25.4s, v31.4s\n",
            "fmul v29.4s, v28.4s, v30.s[2]\n",
            "fmul v31.4s, v28.4s, v30.s[3]\n",
            "fmul v26.4s, v26.4s, v29.4s\n",
            "fmul v27.4s, v27.4s, v31.4s\n",
            "fadd ",
            $a0,
            ".4s, ",
            $a0,
            ".4s, v24.4s\n",
            "fadd ",
            $a1,
            ".4s, ",
            $a1,
            ".4s, v25.4s\n",
            "fadd ",
            $a2,
            ".4s, ",
            $a2,
            ".4s, v26.4s\n",
            "fadd ",
            $a3,
            ".4s, ",
            $a3,
            ".4s, v27.4s\n",
        )
    };
}

/// One activation vector against one weight vector, for four tokens.
macro_rules! vec_asm {
    ($at:literal, $off:literal, $w:literal) => {
        concat!(
            "ldr q29, [{x}, #(",
            $at,
            " + ",
            $off,
            ")]\n",
            "sdot v24.4s, ",
            $w,
            ".16b, v29.4b[0]\n",
            "sdot v25.4s, ",
            $w,
            ".16b, v29.4b[1]\n",
            "sdot v26.4s, ",
            $w,
            ".16b, v29.4b[2]\n",
            "sdot v27.4s, ",
            $w,
            ".16b, v29.4b[3]\n",
        )
    };
}

/// Sixteen interleaved tokens against one row group, the weights loaded once
/// a block. `$load` puts them in `v16`-`v23` and the row scales in `v28`;
/// the float sums stay in `v0`-`v15`.
macro_rules! group16 {
    ($name:ident, $bytes:ident, $cvt:literal, $($load:literal),+) => {
        /// Token `t`'s four results go to `out + t * stride`.
        ///
        /// # Safety
        /// Requires `neon` + `dotprod`; `gp` is a group of `nb > 0` blocks,
        /// `x` holds four quads for each of them, block by block, and `out`
        /// takes the sixteen tokens' four rows.
        #[inline(never)]
        #[target_feature(enable = "neon,dotprod")]
        unsafe fn $name(gp: *const u8, x: *const Quad, nb: usize, out: *mut f32, stride: usize) {
            // SAFETY: the loop reads `nb` blocks of the group and `4 * nb`
            // quads, and stores four values at each of the sixteen places
            // the caller gave; it uses no stack.
            unsafe {
                core::arch::asm!(
                    "movi v0.4s, #0\n movi v1.4s, #0\n movi v2.4s, #0\n movi v3.4s, #0",
                    "movi v4.4s, #0\n movi v5.4s, #0\n movi v6.4s, #0\n movi v7.4s, #0",
                    "movi v8.4s, #0\n movi v9.4s, #0\n movi v10.4s, #0\n movi v11.4s, #0",
                    "movi v12.4s, #0\n movi v13.4s, #0\n movi v14.4s, #0\n movi v15.4s, #0",
                    "2:",
                    "ldr d28, [{g}]",
                    "fcvtl v28.4s, v28.4h",
                    "add {t}, {g}, #8",
                    $($load,)+
                    quad_asm!("0", $cvt, "v0", "v1", "v2", "v3"),
                    quad_asm!("144", $cvt, "v4", "v5", "v6", "v7"),
                    quad_asm!("288", $cvt, "v8", "v9", "v10", "v11"),
                    quad_asm!("432", $cvt, "v12", "v13", "v14", "v15"),
                    "add {g}, {g}, #{bytes}",
                    "add {x}, {x}, #576",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "st1 {{v0.4s}}, [{o}], {step}",
                    "st1 {{v1.4s}}, [{o}], {step}",
                    "st1 {{v2.4s}}, [{o}], {step}",
                    "st1 {{v3.4s}}, [{o}], {step}",
                    "st1 {{v4.4s}}, [{o}], {step}",
                    "st1 {{v5.4s}}, [{o}], {step}",
                    "st1 {{v6.4s}}, [{o}], {step}",
                    "st1 {{v7.4s}}, [{o}], {step}",
                    "st1 {{v8.4s}}, [{o}], {step}",
                    "st1 {{v9.4s}}, [{o}], {step}",
                    "st1 {{v10.4s}}, [{o}], {step}",
                    "st1 {{v11.4s}}, [{o}], {step}",
                    "st1 {{v12.4s}}, [{o}], {step}",
                    "st1 {{v13.4s}}, [{o}], {step}",
                    "st1 {{v14.4s}}, [{o}], {step}",
                    "st1 {{v15.4s}}, [{o}], {step}",
                    g = inout(reg) gp => _,
                    x = inout(reg) x => _,
                    n = inout(reg) nb => _,
                    o = inout(reg) out => _,
                    step = in(reg) stride * 4,
                    t = out(reg) _,
                    bytes = const $bytes,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v8") _, out("v9") _, out("v10") _, out("v11") _,
                    out("v12") _, out("v13") _, out("v14") _, out("v15") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                    out("v24") _, out("v25") _, out("v26") _, out("v27") _,
                    out("v28") _, out("v29") _, out("v30") _, out("v31") _,
                    options(nostack),
                );
            }
        }
    };
}

group16!(
    group16_q4,
    Q4_0X4_GROUP_BLOCK_BYTES,
    ", #4",
    "ld1 {{v24.16b, v25.16b, v26.16b, v27.16b}}, [{t}]",
    "movi v29.16b, #0xf0",
    "shl v16.16b, v24.16b, #4",
    "shl v17.16b, v25.16b, #4",
    "shl v18.16b, v26.16b, #4",
    "shl v19.16b, v27.16b, #4",
    "and v20.16b, v24.16b, v29.16b",
    "and v21.16b, v25.16b, v29.16b",
    "and v22.16b, v26.16b, v29.16b",
    "and v23.16b, v27.16b, v29.16b"
);
group16!(
    group16_q8,
    Q8_0X4_GROUP_BLOCK_BYTES,
    "",
    "ld1 {{v16.16b, v17.16b, v18.16b, v19.16b}}, [{t}], #64",
    "ld1 {{v20.16b, v21.16b, v22.16b, v23.16b}}, [{t}]"
);

macro_rules! kernel {
    ($group:ident, $group16:ident, $matmul:ident, $ty:ident, $gbytes:ident, $load:ident, $row:ident, $vec:ident,
     |$blk:ident| $w:expr, |$s:ident| $cvt:expr) => {
        /// Four interleaved tokens against one row group; token `t`'s four
        /// results go to `out + t * stride`.
        ///
        /// # Safety
        /// Requires `neon` + `dotprod`; `gp` is a group of `x.len()` blocks
        /// and `out` takes the four rows described.
        #[inline(never)]
        #[target_feature(enable = "neon,dotprod")]
        unsafe fn $group(gp: *const u8, x: &[Quad], out: *mut f32, stride: usize) {
            let mut acc = [vdupq_n_f32(0.0); 4];
            for (b, quad) in x.iter().enumerate() {
                // SAFETY: block `b` of the group and of the interleaved quad.
                unsafe {
                    let $blk = $load(gp.add(b * $gbytes));
                    let w: [int8x16_t; 8] = $w;
                    let mut s = [vdupq_n_s32(0); 4];
                    for (w, q) in w.into_iter().zip(&quad.q) {
                        let x = load_s8x16(q.as_ptr().cast());
                        s[0] = sdot_lane::<0>(s[0], w, x);
                        s[1] = sdot_lane::<1>(s[1], w, x);
                        s[2] = sdot_lane::<2>(s[2], w, x);
                        s[3] = sdot_lane::<3>(s[3], w, x);
                    }
                    let dx = ld_f32x4(quad.d.as_ptr());
                    macro_rules! add {
                        ($t:literal) => {
                            let $s = s[$t];
                            let scale = vmulq_laneq_f32::<$t>($blk.d, dx);
                            acc[$t] = vaddq_f32(acc[$t], vmulq_f32($cvt, scale));
                        };
                    }
                    add!(0);
                    add!(1);
                    add!(2);
                    add!(3);
                }
            }
            for (t, a) in acc.into_iter().enumerate() {
                // SAFETY: the caller's four rows of token `t`.
                unsafe { st_f32x4(out.add(t * stride), a) };
            }
        }

        /// The prompt GEMM: sixteen tokens a step, then four; two or three
        /// left over fill a quad with copies whose results are dropped, and
        /// one left over takes the reply kernel. Rows outside whole groups
        /// go one at a time.
        ///
        /// # Safety
        /// Requires `neon` + `dotprod`; `w` has the interleaved layout, `xq`
        /// holds `tokens` `Q8_0` rows and `out` `tokens * rows.len()` values.
        /// Its frame holds the interleave buffer (72 KiB), so it is not
        /// inlined into the dispatcher.
        #[inline(never)]
        #[target_feature(enable = "neon,dotprod")]
        pub(crate) unsafe fn $matmul(
            w: &WeightMatrix<'_>,
            xq: &[u8],
            tokens: usize,
            rows: Range<usize>,
            out: &mut [f32],
        ) {
            assert_eq!(w.ty(), compute::GgmlType::$ty);
            let nb = w.cols() / QK;
            let qrow = nb * Q8_0_BLOCK_BYTES;
            let n = rows.len();
            assert_eq!(xq.len(), tokens * qrow);
            assert_eq!(out.len(), tokens * n);
            assert!(rows.end <= w.rows() && nb <= MAX_BLOCKS);
            let gbytes = 4 * w.row_bytes();
            let first = rows.start.next_multiple_of(4).min(rows.end);
            let groups = (rows.end.min(w.rows() / 4 * 4).saturating_sub(first)) / 4;
            // Sixteen tokens' quads, block by block; a lone quad uses the
            // front of it. Only what `interleave` wrote is read.
            let mut buf = [const { MaybeUninit::<Quad>::uninit() }; 4 * MAX_BLOCKS];
            let buf = buf.as_mut_ptr().cast::<Quad>();
            // Row group `g`'s first row, its blocks, and token `t0`'s output.
            let group = |g: usize| {
                let r = first + 4 * g;
                let gp = w.data()[r / 4 * gbytes..(r / 4 + 1) * gbytes].as_ptr();
                (gp, r - rows.start)
            };
            // The `Q8_0` rows of four tokens from `t0`; past the end, the last.
            let quad_rows = |t0: usize| -> [*const u8; 4] {
                core::array::from_fn(|t| {
                    let t = (t0 + t).min(tokens - 1);
                    xq[t * qrow..(t + 1) * qrow].as_ptr()
                })
            };
            let wide = tokens / 16 * 16;
            for t0 in (0..wide).step_by(16) {
                for q in 0..4 {
                    // SAFETY: four rows; quad `q` of each of `nb` blocks.
                    unsafe { interleave(quad_rows(t0 + 4 * q), nb, buf.add(q), 4) };
                }
                for g in 0..groups {
                    let (gp, col) = group(g);
                    let at = t0 * n + col;
                    let o = out[at..at + 15 * n + 4].as_mut_ptr();
                    // SAFETY: a whole group; all `4 * nb` quads are written;
                    // `o` covers the sixteen tokens' rows.
                    unsafe { $group16(gp, buf, nb, o, n) };
                }
            }
            for t0 in (wide..tokens).step_by(4) {
                let count = (tokens - t0).min(4);
                if groups == 0 {
                    break;
                }
                if count == 1 {
                    let at = t0 * n + first - rows.start;
                    let xt = &xq[t0 * qrow..(t0 + 1) * qrow];
                    let o = &mut out[at..at + 4 * groups];
                    // SAFETY: one row of `xq` against `groups` whole groups.
                    unsafe { $vec(w, xt, first..first + 4 * groups, o) };
                    continue;
                }
                // SAFETY: four rows, `nb` quads, which are then initialised.
                let x = unsafe {
                    interleave(quad_rows(t0), nb, buf, 1);
                    core::slice::from_raw_parts(buf, nb)
                };
                for g in 0..groups {
                    let (gp, col) = group(g);
                    let at = t0 * n + col;
                    if count == 4 {
                        let o = out[at..at + 3 * n + 4].as_mut_ptr();
                        // SAFETY: a whole group; `o` covers the four tokens' rows.
                        unsafe { $group(gp, x, o, n) };
                    } else {
                        let mut four = [0f32; 16];
                        // SAFETY: a whole group; `four` takes 4 x 4 results.
                        unsafe { $group(gp, x, four.as_mut_ptr(), 4) };
                        for (t, row) in four.chunks_exact(4).take(count).enumerate() {
                            out[at + t * n..at + t * n + 4].copy_from_slice(row);
                        }
                    }
                }
            }
            // Rows outside whole groups, one at a time.
            let mut col = [0f32; 16];
            for r in (rows.start..first).chain(first + 4 * groups..rows.end) {
                for t0 in (0..tokens).step_by(16) {
                    let count = (tokens - t0).min(16);
                    // SAFETY: `count` rows of `xq` from token `t0`.
                    unsafe { $row(w, r, &xq[t0 * qrow..(t0 + count) * qrow], count, &mut col) };
                    for t in 0..count {
                        out[(t0 + t) * n + r - rows.start] = col[t];
                    }
                }
            }
        }
    };
}

kernel!(
    group_q4,
    group16_q4,
    matmul_q4_0x4,
    Q4_0x4,
    Q4_0X4_GROUP_BLOCK_BYTES,
    load_q4x4_block,
    q4x4_row,
    matvec_q4_0x4_sdot,
    |blk| [blk.lo[0], blk.lo[1], blk.lo[2], blk.lo[3], blk.hi[0], blk.hi[1], blk.hi[2], blk.hi[3]],
    |s| scaled16_to_f32(s)
);
kernel!(
    group_q8,
    group16_q8,
    matmul_q8_0x4,
    Q8_0x4,
    Q8_0X4_GROUP_BLOCK_BYTES,
    load_q8x4_block,
    q8x4_row,
    matvec_q8_0x4_sdot,
    |blk| blk.q,
    |s| vcvtq_f32_s32(s)
);

/// Whether [`matmul_q4_0x4`] / [`matmul_q8_0x4`] can take a matrix this wide.
pub(crate) fn fits(cols: usize) -> bool {
    cols / QK <= MAX_BLOCKS
}
