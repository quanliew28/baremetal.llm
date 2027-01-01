//! `Q4_0r4` weights × `Q8_0` activations with plain NEON widening multiplies,
//! for chips without `FEAT_DotProd` (Cortex-A53/A57/A72, Apple A7 to A10).
//!
//! Four rows lie together, block by block, so one pointer reads them and the
//! four half scales load as one doubleword. The loop is laid out for the Apple
//! A8, which looks only so far ahead: written block after block it takes 4.7
//! cycles a block and row, because the sums of a block wait for each other.
//! Here five blocks are in work at a time, each at another step, and it takes
//! 3.3 (`docs/kernels.md`, "Chips without dot product").
//!
//! The products use the nibbles as stored, `0..=15`, and `8 * sum(x)` is taken
//! off a block, which leaves the exact sum: a product is at most
//! `15 * 128 = 1920` in magnitude, and an i16 lane adds up 16 of them, 30720.
//! Scale, product and sum stay separate operations in block order, so results
//! are bit-identical to the scalar reference.

use crate::neon::{load_s8x16, load_scale, st_f32x4};
use compute::{
    GgmlType, WeightMatrix, Q4_0R4_GROUP_BLOCK_BYTES, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK,
};
use core::arch::aarch64::*;
use core::arch::asm;
use core::mem::MaybeUninit;
use core::ops::Range;

/// Prepared blocks the stack buffer holds (24 KiB, which stays in the first
/// cache next to a group's weights).
const BUF: usize = 512;

/// Blocks in work at once in [`group_asm`]; shorter runs take [`group_short`].
const DEPTH: usize = 5;

/// One activation block as the loop reads it.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Block {
    q: [i8; 32],
    /// `-8 * sum(q)`.
    bias: i32,
    d: f32,
    pad: [u32; 2],
}

/// Prepares `n` blocks of a `Q8_0` row.
///
/// # Safety
/// Requires `neon`; `xq` holds `n` blocks and `out` takes `n`.
#[target_feature(enable = "neon")]
unsafe fn prepare(xq: *const u8, n: usize, out: *mut Block) {
    for b in 0..n {
        // SAFETY: block `b` of both, as the caller promises.
        unsafe {
            let p = xq.add(b * Q8_0_BLOCK_BYTES);
            let (x0, x1) = (load_s8x16(p.add(2)), load_s8x16(p.add(18)));
            let sum = vaddq_s16(vpaddlq_s8(x0), vpaddlq_s8(x1));
            let o = out.add(b);
            let q = (&raw mut (*o).q).cast::<i8>();
            vst1q_s8(q, x0);
            vst1q_s8(q.add(16), x1);
            (&raw mut (*o).bias).write(-8 * vaddlvq_s16(sum));
            (&raw mut (*o).d).write(load_scale(p));
        }
    }
}

/// Adds `n` blocks of a row group to the four sums.
///
/// # Safety
/// Requires `neon`; `g` holds `n >= DEPTH` blocks of a group, `x` as many
/// prepared blocks.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn group_asm(g: *const u8, x: *const Block, n: usize, acc: float32x4_t) -> float32x4_t {
    debug_assert!(n >= DEPTH);
    let mut acc = acc;
    // Each block goes through five steps: load and split the nibbles; multiply;
    // add up the rows; take off the bias and make the scale; scale and add to
    // the sums. Registers are read by the older block before the newer one
    // writes them.
    // SAFETY: `n` blocks of 72 and 48 bytes are read, at offsets of at most
    // three blocks behind the pointers; nothing is written and no stack used.
    unsafe {
        asm!(
            "movi v0.16b, #15",
            // Block 0 begins; the blocks before it go on.
            "ldp q4, q5, [{x}, #0]", "ldur q16, [{r}, #8]", "ldur q17, [{r}, #24]",
            "ldur q18, [{r}, #40]", "ldur q19, [{r}, #56]", "and v20.16b, v16.16b, v0.16b",
            "ushr v16.16b, v16.16b, #4", "and v21.16b, v17.16b, v0.16b",
            "ushr v17.16b, v17.16b, #4", "and v22.16b, v18.16b, v0.16b",
            "ushr v18.16b, v18.16b, #4", "and v23.16b, v19.16b, v0.16b",
            "ushr v19.16b, v19.16b, #4", "add {r}, {r}, #72", "add {x}, {x}, #48",
            // Block 1 begins; the blocks before it go on.
            "smull v24.8h, v20.8b, v4.8b", "smull v25.8h, v21.8b, v4.8b",
            "smull v26.8h, v22.8b, v4.8b", "smull v27.8h, v23.8b, v4.8b",
            "smlal2 v24.8h, v20.16b, v4.16b", "smlal2 v25.8h, v21.16b, v4.16b",
            "smlal2 v26.8h, v22.16b, v4.16b", "smlal2 v27.8h, v23.16b, v4.16b",
            "smlal v24.8h, v16.8b, v5.8b", "smlal v25.8h, v17.8b, v5.8b",
            "smlal v26.8h, v18.8b, v5.8b", "smlal v27.8h, v19.8b, v5.8b",
            "smlal2 v24.8h, v16.16b, v5.16b", "smlal2 v25.8h, v17.16b, v5.16b",
            "smlal2 v26.8h, v18.16b, v5.16b", "smlal2 v27.8h, v19.16b, v5.16b",
            "ldp q4, q5, [{x}, #0]", "ldur q16, [{r}, #8]", "ldur q17, [{r}, #24]",
            "ldur q18, [{r}, #40]", "ldur q19, [{r}, #56]", "and v20.16b, v16.16b, v0.16b",
            "ushr v16.16b, v16.16b, #4", "and v21.16b, v17.16b, v0.16b",
            "ushr v17.16b, v17.16b, #4", "and v22.16b, v18.16b, v0.16b",
            "ushr v18.16b, v18.16b, #4", "and v23.16b, v19.16b, v0.16b",
            "ushr v19.16b, v19.16b, #4", "add {r}, {r}, #72", "add {x}, {x}, #48",
            // Block 2 begins; the blocks before it go on.
            "addp v24.8h, v24.8h, v25.8h", "addp v26.8h, v26.8h, v27.8h",
            "addp v29.8h, v24.8h, v26.8h", "smull v24.8h, v20.8b, v4.8b",
            "smull v25.8h, v21.8b, v4.8b", "smull v26.8h, v22.8b, v4.8b",
            "smull v27.8h, v23.8b, v4.8b", "smlal2 v24.8h, v20.16b, v4.16b",
            "smlal2 v25.8h, v21.16b, v4.16b", "smlal2 v26.8h, v22.16b, v4.16b",
            "smlal2 v27.8h, v23.16b, v4.16b", "smlal v24.8h, v16.8b, v5.8b",
            "smlal v25.8h, v17.8b, v5.8b", "smlal v26.8h, v18.8b, v5.8b",
            "smlal v27.8h, v19.8b, v5.8b", "smlal2 v24.8h, v16.16b, v5.16b",
            "smlal2 v25.8h, v17.16b, v5.16b", "smlal2 v26.8h, v18.16b, v5.16b",
            "smlal2 v27.8h, v19.16b, v5.16b", "ldp q4, q5, [{x}, #0]", "ldur q16, [{r}, #8]",
            "ldur q17, [{r}, #24]", "ldur q18, [{r}, #40]", "ldur q19, [{r}, #56]",
            "and v20.16b, v16.16b, v0.16b", "ushr v16.16b, v16.16b, #4",
            "and v21.16b, v17.16b, v0.16b", "ushr v17.16b, v17.16b, #4",
            "and v22.16b, v18.16b, v0.16b", "ushr v18.16b, v18.16b, #4",
            "and v23.16b, v19.16b, v0.16b", "ushr v19.16b, v19.16b, #4", "add {r}, {r}, #72",
            "add {x}, {x}, #48",
            // Block 3 begins; the blocks before it go on.
            "ldur d7, [{r}, #-216]", "ldur q6, [{x}, #-112]", "dup v28.4s, v6.s[0]",
            "fcvtl v7.4s, v7.4h", "sadalp v28.4s, v29.8h", "fmul v30.4s, v7.4s, v6.s[1]",
            "addp v24.8h, v24.8h, v25.8h", "addp v26.8h, v26.8h, v27.8h",
            "addp v29.8h, v24.8h, v26.8h", "smull v24.8h, v20.8b, v4.8b",
            "smull v25.8h, v21.8b, v4.8b", "smull v26.8h, v22.8b, v4.8b",
            "smull v27.8h, v23.8b, v4.8b", "smlal2 v24.8h, v20.16b, v4.16b",
            "smlal2 v25.8h, v21.16b, v4.16b", "smlal2 v26.8h, v22.16b, v4.16b",
            "smlal2 v27.8h, v23.16b, v4.16b", "smlal v24.8h, v16.8b, v5.8b",
            "smlal v25.8h, v17.8b, v5.8b", "smlal v26.8h, v18.8b, v5.8b",
            "smlal v27.8h, v19.8b, v5.8b", "smlal2 v24.8h, v16.16b, v5.16b",
            "smlal2 v25.8h, v17.16b, v5.16b", "smlal2 v26.8h, v18.16b, v5.16b",
            "smlal2 v27.8h, v19.16b, v5.16b", "ldp q4, q5, [{x}, #0]", "ldur q16, [{r}, #8]",
            "ldur q17, [{r}, #24]", "ldur q18, [{r}, #40]", "ldur q19, [{r}, #56]",
            "and v20.16b, v16.16b, v0.16b", "ushr v16.16b, v16.16b, #4",
            "and v21.16b, v17.16b, v0.16b", "ushr v17.16b, v17.16b, #4",
            "and v22.16b, v18.16b, v0.16b", "ushr v18.16b, v18.16b, #4",
            "and v23.16b, v19.16b, v0.16b", "ushr v19.16b, v19.16b, #4", "add {r}, {r}, #72",
            "add {x}, {x}, #48",
            "2:",
            "ldur q6, [{x}, #-112]", "scvtf v28.4s, v28.4s", "addp v24.8h, v24.8h, v25.8h",
            "addp v26.8h, v26.8h, v27.8h", "ldur d7, [{r}, #-216]",
            "smull v25.8h, v21.8b, v4.8b", "smull v27.8h, v23.8b, v4.8b",
            "smlal2 v25.8h, v21.16b, v4.16b", "smlal2 v27.8h, v23.16b, v4.16b",
            "fmul v31.4s, v28.4s, v30.4s", "dup v28.4s, v6.s[0]", "smlal v25.8h, v17.8b, v5.8b",
            "smlal v27.8h, v19.8b, v5.8b", "fcvtl v7.4s, v7.4h", "sadalp v28.4s, v29.8h",
            "smlal2 v25.8h, v17.16b, v5.16b", "addp v29.8h, v24.8h, v26.8h",
            "ldur q17, [{r}, #24]", "smlal2 v27.8h, v19.16b, v5.16b",
            "smull v24.8h, v20.8b, v4.8b", "smull v26.8h, v22.8b, v4.8b",
            "ldur q19, [{r}, #56]", "fadd v1.4s, v1.4s, v31.4s", "fmul v30.4s, v7.4s, v6.s[1]",
            "smlal2 v24.8h, v20.16b, v4.16b", "smlal2 v26.8h, v22.16b, v4.16b",
            "smlal v24.8h, v16.8b, v5.8b", "smlal v26.8h, v18.8b, v5.8b",
            "and v21.16b, v17.16b, v0.16b", "ushr v17.16b, v17.16b, #4",
            "and v23.16b, v19.16b, v0.16b", "smlal2 v24.8h, v16.16b, v5.16b",
            "smlal2 v26.8h, v18.16b, v5.16b", "ushr v19.16b, v19.16b, #4",
            "ldur q16, [{r}, #8]", "ldur q18, [{r}, #40]", "ldp q4, q5, [{x}, #0]",
            "and v20.16b, v16.16b, v0.16b", "ushr v16.16b, v16.16b, #4",
            "and v22.16b, v18.16b, v0.16b", "ushr v18.16b, v18.16b, #4", "add {r}, {r}, #72",
            "add {x}, {x}, #48", "subs {n}, {n}, #1", "b.ne 2b",
            // Nothing begins; 4 blocks left.
            "scvtf v28.4s, v28.4s", "fmul v31.4s, v28.4s, v30.4s", "fadd v1.4s, v1.4s, v31.4s",
            "ldur d7, [{r}, #-216]", "ldur q6, [{x}, #-112]", "dup v28.4s, v6.s[0]",
            "fcvtl v7.4s, v7.4h", "sadalp v28.4s, v29.8h", "fmul v30.4s, v7.4s, v6.s[1]",
            "addp v24.8h, v24.8h, v25.8h", "addp v26.8h, v26.8h, v27.8h",
            "addp v29.8h, v24.8h, v26.8h", "smull v24.8h, v20.8b, v4.8b",
            "smull v25.8h, v21.8b, v4.8b", "smull v26.8h, v22.8b, v4.8b",
            "smull v27.8h, v23.8b, v4.8b", "smlal2 v24.8h, v20.16b, v4.16b",
            "smlal2 v25.8h, v21.16b, v4.16b", "smlal2 v26.8h, v22.16b, v4.16b",
            "smlal2 v27.8h, v23.16b, v4.16b", "smlal v24.8h, v16.8b, v5.8b",
            "smlal v25.8h, v17.8b, v5.8b", "smlal v26.8h, v18.8b, v5.8b",
            "smlal v27.8h, v19.8b, v5.8b", "smlal2 v24.8h, v16.16b, v5.16b",
            "smlal2 v25.8h, v17.16b, v5.16b", "smlal2 v26.8h, v18.16b, v5.16b",
            "smlal2 v27.8h, v19.16b, v5.16b", "add {r}, {r}, #72", "add {x}, {x}, #48",
            // Nothing begins; 3 blocks left.
            "scvtf v28.4s, v28.4s", "fmul v31.4s, v28.4s, v30.4s", "fadd v1.4s, v1.4s, v31.4s",
            "ldur d7, [{r}, #-216]", "ldur q6, [{x}, #-112]", "dup v28.4s, v6.s[0]",
            "fcvtl v7.4s, v7.4h", "sadalp v28.4s, v29.8h", "fmul v30.4s, v7.4s, v6.s[1]",
            "addp v24.8h, v24.8h, v25.8h", "addp v26.8h, v26.8h, v27.8h",
            "addp v29.8h, v24.8h, v26.8h", "add {r}, {r}, #72", "add {x}, {x}, #48",
            // Nothing begins; 2 blocks left.
            "scvtf v28.4s, v28.4s", "fmul v31.4s, v28.4s, v30.4s", "fadd v1.4s, v1.4s, v31.4s",
            "ldur d7, [{r}, #-216]", "ldur q6, [{x}, #-112]", "dup v28.4s, v6.s[0]",
            "fcvtl v7.4s, v7.4h", "sadalp v28.4s, v29.8h", "fmul v30.4s, v7.4s, v6.s[1]",
            "add {r}, {r}, #72", "add {x}, {x}, #48",
            // Nothing begins; 1 blocks left.
            "scvtf v28.4s, v28.4s", "fmul v31.4s, v28.4s, v30.4s", "fadd v1.4s, v1.4s, v31.4s",
            r = inout(reg) g => _,
            x = inout(reg) x => _,
            n = inout(reg) n - (DEPTH - 1) => _,
            inout("v1") acc,
            out("v0") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _, out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _, out("v29") _, out("v30") _, out("v31") _,
            options(readonly, nostack),
        );
    }
    acc
}

/// [`group_asm`] for any number of blocks.
///
/// # Safety
/// Requires `neon`; `g` holds `n` blocks of a group, `x` as many prepared
/// blocks.
#[target_feature(enable = "neon")]
unsafe fn group_short(g: *const u8, x: *const Block, n: usize, acc: float32x4_t) -> float32x4_t {
    let mask = vdupq_n_u8(0x0F);
    let mut acc = acc;
    for b in 0..n {
        // SAFETY: block `b` of both, as the caller promises.
        unsafe {
            let p = g.add(b * Q4_0R4_GROUP_BLOCK_BYTES);
            let x = &*x.add(b);
            let (x0, x1) = (vld1q_s8(x.q.as_ptr()), vld1q_s8(x.q.as_ptr().add(16)));
            let row = |i: usize| {
                let raw = vreinterpretq_u8_s8(load_s8x16(p.add(8 + 16 * i)));
                let a = vreinterpretq_s8_u8(vandq_u8(raw, mask));
                let c = vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw));
                let s = vmull_s8(vget_low_s8(a), vget_low_s8(x0));
                let s = vmlal_high_s8(s, a, x0);
                let s = vmlal_s8(s, vget_low_s8(c), vget_low_s8(x1));
                vpadalq_s16(vdupq_n_s32(0), vmlal_high_s8(s, c, x1))
            };
            let s = vpaddq_s32(vpaddq_s32(row(0), row(1)), vpaddq_s32(row(2), row(3)));
            let s = vcvtq_f32_s32(vaddq_s32(s, vdupq_n_s32(x.bias)));
            let d = [0, 2, 4, 6].map(|i| load_scale(p.add(i)));
            let scale = vmulq_n_f32(vld1q_f32(d.as_ptr()), x.d);
            acc = vaddq_f32(acc, vmulq_f32(s, scale));
        }
    }
    acc
}

/// One row outside the whole groups, or beside the group a range starts in.
///
/// # Safety
/// Requires `neon`.
#[target_feature(enable = "neon")]
unsafe fn single(w: &WeightMatrix<'_>, r: usize, xq: &[u8]) -> f32 {
    let nb = w.cols() / QK;
    assert_eq!(xq.len(), nb * Q8_0_BLOCK_BYTES);
    // Where the row starts, from there to its nibbles, and to its next block.
    let (at, nibbles, step) = if r < w.rows() / 4 * 4 {
        (
            r / 4 * 4 * w.row_bytes() + 2 * (r % 4),
            8 + 14 * (r % 4),
            Q4_0R4_GROUP_BLOCK_BYTES,
        )
    } else {
        (r * w.row_bytes(), 2, Q4_0_BLOCK_BYTES)
    };
    let mask = vdupq_n_u8(0x0F);
    let mut s = 0f32;
    for (b, x) in xq.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let p = &w.data()[at + b * step..][..nibbles + 16];
        // SAFETY: two bytes of scale and 16 of nibbles in `p`, a whole block
        // in `x`.
        unsafe {
            let raw = vreinterpretq_u8_s8(load_s8x16(p.as_ptr().add(nibbles)));
            let eight = vdupq_n_s8(8);
            let a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), eight);
            let c = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), eight);
            let (x0, x1) = (
                load_s8x16(x.as_ptr().add(2)),
                load_s8x16(x.as_ptr().add(18)),
            );
            let sum = vmull_s8(vget_low_s8(a), vget_low_s8(x0));
            let sum = vmlal_high_s8(sum, a, x0);
            let sum = vmlal_s8(sum, vget_low_s8(c), vget_low_s8(x1));
            let sum = vaddlvq_s16(vmlal_high_s8(sum, c, x1));
            s += sum as f32 * (load_scale(p.as_ptr()) * load_scale(x.as_ptr()));
        }
    }
    s
}

/// `tokens` activation rows against the rows `rows`; `out` holds
/// `rows.len()` values a token. Replies come here with one token.
///
/// # Safety
/// Requires `neon`. The shapes are checked.
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn matmul(
    w: &WeightMatrix<'_>,
    xq: &[u8],
    tokens: usize,
    rows: Range<usize>,
    out: &mut [f32],
) {
    assert_eq!(w.ty(), GgmlType::Q4_0r4);
    let nb = w.cols() / QK;
    let qrow = nb * Q8_0_BLOCK_BYTES;
    let n = rows.len();
    assert!(rows.end <= w.rows());
    assert_eq!(xq.len(), tokens * qrow);
    assert_eq!(out.len(), tokens * n);
    let gbytes = 4 * w.row_bytes();
    let first = rows.start.next_multiple_of(4).min(rows.end);
    let groups = (rows.end.min(w.rows() / 4 * 4).saturating_sub(first)) / 4;
    let mut buf = [const { MaybeUninit::<Block>::uninit() }; BUF];
    let buf = buf.as_mut_ptr().cast::<Block>();
    // Several short rows fill the buffer together, so a group's weights stay
    // in the first cache for all of them; a longer row goes in parts.
    let (many, part) = if nb <= BUF {
        (BUF / nb.max(1), nb)
    } else {
        (1, BUF)
    };
    for t0 in (0..if groups == 0 { 0 } else { tokens }).step_by(many) {
        let many = many.min(tokens - t0);
        for b0 in (0..nb).step_by(part) {
            let len = part.min(nb - b0);
            for t in 0..many {
                let x = &xq[(t0 + t) * qrow + b0 * Q8_0_BLOCK_BYTES..][..len * Q8_0_BLOCK_BYTES];
                // SAFETY: `len` blocks of `x`; `many * len <= BUF`.
                unsafe { prepare(x.as_ptr(), len, buf.add(t * len)) };
            }
            for g in 0..groups {
                let r = first + 4 * g;
                let at = r / 4 * gbytes + b0 * Q4_0R4_GROUP_BLOCK_BYTES;
                let gp = w.data()[at..at + len * Q4_0R4_GROUP_BLOCK_BYTES].as_ptr();
                for t in 0..many {
                    let o = (t0 + t) * n + r - rows.start;
                    let o = out[o..o + 4].as_mut_ptr();
                    // SAFETY: `len` blocks of a whole group and as many
                    // prepared ones, written above; four values at `o`.
                    unsafe {
                        let x = buf.add(t * len);
                        let acc = if b0 == 0 {
                            vdupq_n_f32(0.0)
                        } else {
                            vld1q_f32(o)
                        };
                        let acc = if len >= DEPTH {
                            group_asm(gp, x, len, acc)
                        } else {
                            group_short(gp, x, len, acc)
                        };
                        st_f32x4(o, acc);
                    }
                }
            }
        }
    }
    for r in (rows.start..first).chain(first + 4 * groups..rows.end) {
        for t in 0..tokens {
            // SAFETY: `neon`, as the caller promises.
            let s = unsafe { single(w, r, &xq[t * qrow..(t + 1) * qrow]) };
            out[t * n + r - rows.start] = s;
        }
    }
}
