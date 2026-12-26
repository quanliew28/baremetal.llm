//! `Q4_1` weights times `Q8_0` activations with SDOT. A few tensors of many
//! "Q4_0" files are of this type, so there is one kernel for a row and no
//! token tile. Every output has the bits of the scalar reference.

use core::arch::aarch64::*;
use core::ops::Range;

use compute::{WeightMatrix, Q4_1_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK};

use crate::neon::{ld_u8x16, load_s8x16, load_scale, load_scales4, sdot, st_f32x4};

/// The integer dot of one weight block with one activation block, in lanes
/// that add up to it.
///
/// # Safety
/// Requires `neon` + `dotprod`; `qs` is readable for 16 bytes.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn lanes(qs: *const u8, x0: int8x16_t, x1: int8x16_t) -> int32x4_t {
    // SAFETY: the caller's 16 bytes; the rest is in registers.
    unsafe {
        let raw = ld_u8x16(qs);
        let low = vreinterpretq_s8_u8(vandq_u8(raw, vdupq_n_u8(0x0F)));
        let high = vreinterpretq_s8_u8(vshrq_n_u8(raw, 4));
        sdot(sdot(vdupq_n_s32(0), low, x0), high, x1)
    }
}

/// # Safety
/// Requires `neon` + `dotprod`; `w` is `Q4_1`, `xq.len() == cols / 32 * 34`,
/// `out.len() == rows.len()` and `rows.end <= w.rows()`.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn matvec(w: &WeightMatrix<'_>, xq: &[u8], rows: Range<usize>, out: &mut [f32]) {
    let blocks = w.cols() / QK;
    let mut at = 0;
    while at + 4 <= out.len() {
        let r = [0, 1, 2, 3].map(|i| w.row(rows.start + at + i).as_ptr());
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..blocks {
            // SAFETY: block `b` is inside each row and inside `xq`.
            unsafe {
                let xb = xq.as_ptr().add(b * Q8_0_BLOCK_BYTES);
                let (x0, x1) = (load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                let dx = load_scale(xb);
                let sum = i32::from(vaddlvq_s8(x0)) + i32::from(vaddlvq_s8(x1));
                let wo = b * Q4_1_BLOCK_BYTES;
                let a = vpaddq_s32(
                    lanes(r[0].add(wo + 4), x0, x1),
                    lanes(r[1].add(wo + 4), x0, x1),
                );
                let c = vpaddq_s32(
                    lanes(r[2].add(wo + 4), x0, x1),
                    lanes(r[3].add(wo + 4), x0, x1),
                );
                let ints = vcvtq_f32_s32(vpaddq_s32(a, c));
                let d = load_scales4(r[0].add(wo), r[1].add(wo), r[2].add(wo), r[3].add(wo));
                let min = load_scales4(
                    r[0].add(wo + 2),
                    r[1].add(wo + 2),
                    r[2].add(wo + 2),
                    r[3].add(wo + 2),
                );
                // The reference's order of rounding, and no FMA.
                let term = vaddq_f32(
                    vmulq_f32(vmulq_n_f32(d, dx), ints),
                    vmulq_n_f32(min, dx * sum as f32),
                );
                acc = vaddq_f32(acc, term);
            }
        }
        // SAFETY: `at + 4 <= out.len()`.
        unsafe { st_f32x4(out[at..at + 4].as_mut_ptr(), acc) };
        at += 4;
    }
    // The last rows one by one, rounded as above.
    for (o, row) in out[at..].iter_mut().zip(rows.start + at..rows.end) {
        let r = w.row(row).as_ptr();
        *o = 0.0;
        for b in 0..blocks {
            // SAFETY: block `b` is inside the row and inside `xq`.
            unsafe {
                let xb = xq.as_ptr().add(b * Q8_0_BLOCK_BYTES);
                let (x0, x1) = (load_s8x16(xb.add(2)), load_s8x16(xb.add(18)));
                let dx = load_scale(xb);
                let sum = i32::from(vaddlvq_s8(x0)) + i32::from(vaddlvq_s8(x1));
                let wb = r.add(b * Q4_1_BLOCK_BYTES);
                let ints = vaddvq_s32(lanes(wb.add(4), x0, x1));
                let (d, min) = (load_scale(wb), load_scale(wb.add(2)));
                *o += d * dx * ints as f32 + min * (dx * sum as f32);
            }
        }
    }
}
