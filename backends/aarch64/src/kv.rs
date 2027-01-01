//! NEON kernels for the KV row codecs of [`compute::kv`].
//!
//! Every codec is read eight values at a time (groups are multiples of eight,
//! so eight values never cross a group). The dimensions left over are copied
//! into a zeroed buffer and go through the same loader, so no kernel reads
//! past a row. Rows have no alignment and are loaded as bytes. `F16` widens
//! with `FCVTL`, which every AArch64 NEON has, so it needs no `fp16` flag.
//!
//! As in the scalar reference a stored NaN reads as zero and a scale that is
//! not finite counts as zero.

use crate::neon::{ld_f32x4, ld_u8x16, ld_u8x8, load_scales4, st_f32x4};
use compute::kv::KvCodec;
use core::arch::aarch64::*;
use core::arch::asm;

/// Rows summed into one block of `out` before the next block, so that they
/// stay in L1 while every block of columns reads them.
const ROW_BLOCK: usize = 64;

/// How eight stored values become two vectors.
trait Lanes {
    /// Bytes of eight values.
    const BYTES: usize;
    /// Groups start with an `f16` scale.
    const SCALED: bool;

    /// Bytes of the first `n < 8` values.
    fn tail_bytes(n: usize) -> usize {
        (n * Self::BYTES).div_ceil(8)
    }

    /// # Safety
    /// Requires `neon`; `p` is valid for `BYTES` reads.
    unsafe fn load(p: *const u8) -> [float32x4_t; 2];
}

/// NaN lanes become zero.
///
/// # Safety
/// Requires `neon`.
#[inline(always)]
unsafe fn no_nan(v: float32x4_t) -> float32x4_t {
    // SAFETY: the callers run with `neon`.
    unsafe { vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), vceqq_f32(v, v))) }
}

/// Eight signed bytes as two f32 vectors.
///
/// # Safety
/// Requires `neon`.
#[inline(always)]
unsafe fn widen_s8(v: int8x8_t) -> [float32x4_t; 2] {
    // SAFETY: the callers run with `neon`.
    unsafe {
        let w = vmovl_s8(v);
        [
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))),
            vcvtq_f32_s32(vmovl_high_s16(w)),
        ]
    }
}

struct F32;
impl Lanes for F32 {
    const BYTES: usize = 32;
    const SCALED: bool = false;
    /// # Safety
    /// As [`Lanes::load`].
    #[inline(always)]
    unsafe fn load(p: *const u8) -> [float32x4_t; 2] {
        // SAFETY: the caller guarantees 32 readable bytes.
        unsafe {
            [
                no_nan(vreinterpretq_f32_u8(ld_u8x16(p))),
                no_nan(vreinterpretq_f32_u8(ld_u8x16(p.add(16)))),
            ]
        }
    }
}

struct F16;
impl Lanes for F16 {
    const BYTES: usize = 16;
    const SCALED: bool = false;
    /// # Safety
    /// As [`Lanes::load`].
    #[inline(always)]
    unsafe fn load(p: *const u8) -> [float32x4_t; 2] {
        let (lo, hi): (float32x4_t, float32x4_t);
        // SAFETY: the caller guarantees 16 readable bytes; FCVTL and FCVTL2
        // are base Advanced SIMD and write only the two outputs.
        unsafe {
            let h = ld_u8x16(p);
            asm!(
                "fcvtl {lo:v}.4s, {h:v}.4h",
                "fcvtl2 {hi:v}.4s, {h:v}.8h",
                h = in(vreg) h,
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack, preserves_flags),
            );
            [no_nan(lo), no_nan(hi)]
        }
    }
}

struct Q8;
impl Lanes for Q8 {
    const BYTES: usize = 8;
    const SCALED: bool = true;
    /// # Safety
    /// As [`Lanes::load`].
    #[inline(always)]
    unsafe fn load(p: *const u8) -> [float32x4_t; 2] {
        // SAFETY: the caller guarantees 8 readable bytes.
        unsafe { widen_s8(vreinterpret_s8_u8(ld_u8x8(p))) }
    }
}

struct Q4;
impl Lanes for Q4 {
    const BYTES: usize = 4;
    const SCALED: bool = true;
    /// # Safety
    /// As [`Lanes::load`].
    #[inline(always)]
    unsafe fn load(p: *const u8) -> [float32x4_t; 2] {
        // SAFETY: the caller guarantees 4 readable bytes.
        unsafe {
            let b = vcreate_u8(u64::from(crate::neon::ld_u32(p)));
            let low = vand_u8(b, vdup_n_u8(15));
            let high = vshr_n_u8::<4>(b);
            // Low half first: lo0, hi0, lo1, hi1, ...
            let both = vreinterpret_s8_u8(vzip1_u8(low, high));
            widen_s8(vsub_s8(both, vdup_n_s8(8)))
        }
    }
}

/// Where the values of a row are.
#[derive(Clone, Copy)]
struct Layout {
    /// Values in a group; the whole row where there are no scales.
    group: usize,
    /// Bytes of a full group with its scale.
    stride: usize,
    /// Bytes of a scale.
    head: usize,
}

impl Layout {
    fn new<L: Lanes>(codec: KvCodec, dims: usize) -> Self {
        let group = match codec {
            KvCodec::Q8 { group } | KvCodec::Q4 { group } => group as usize,
            KvCodec::F32 | KvCodec::F16 => dims,
        };
        let head = if L::SCALED { 2 } else { 0 };
        Self {
            group,
            stride: group / 8 * L::BYTES + head,
            head,
        }
    }

    /// Byte offsets of the scale and of the eight values from column `col`.
    #[inline(always)]
    fn at<L: Lanes>(&self, col: usize) -> (usize, usize) {
        let n = col / self.group;
        let base = n * self.stride;
        (
            base,
            base + self.head + (col - n * self.group) / 8 * L::BYTES,
        )
    }
}

/// The four scales at `p`, zero where one is not finite.
///
/// # Safety
/// Requires `neon`; each pointer is valid for 2 reads.
#[inline(always)]
unsafe fn scales(p: [*const u8; 4]) -> float32x4_t {
    // SAFETY: the caller guarantees two readable bytes at each pointer.
    unsafe {
        let d = load_scales4(p[0], p[1], p[2], p[3]);
        let finite = vcaltq_f32(d, vdupq_n_f32(f32::INFINITY));
        vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(d), finite))
    }
}

/// `dot(q, row)` of `R <= 4` rows, row `r` in lane `r`; other lanes are zero.
///
/// # Safety
/// Requires `neon`; `q` has `dims` values and every row is valid for the bytes
/// of a row of `dims` values laid out as `lay`.
#[inline(always)]
unsafe fn dot_rows<L: Lanes, const R: usize>(
    q: *const f32,
    rows: [*const u8; R],
    lay: Layout,
    dims: usize,
) -> float32x4_t {
    // SAFETY: (whole body) `start + len <= dims`, so the chunks and the tail
    // of a group lie inside `q` and inside each row.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut total = zero;
        let (mut start, mut base) = (0usize, 0usize);
        while start < dims {
            let len = lay.group.min(dims - start);
            let mut acc = [[zero; 2]; R];
            for c in 0..len / 8 {
                let q0 = ld_f32x4(q.add(start + 8 * c));
                let q1 = ld_f32x4(q.add(start + 8 * c + 4));
                for r in 0..R {
                    let [a, b] = L::load(rows[r].add(base + lay.head + c * L::BYTES));
                    acc[r][0] = vfmaq_f32(acc[r][0], q0, a);
                    acc[r][1] = vfmaq_f32(acc[r][1], q1, b);
                }
            }
            let rem = len % 8;
            if rem > 0 {
                let done = len - rem;
                let mut qt = [0f32; 8];
                core::ptr::copy_nonoverlapping(q.add(start + done), qt.as_mut_ptr(), rem);
                let q0 = ld_f32x4(qt.as_ptr());
                let q1 = ld_f32x4(qt.as_ptr().add(4));
                for r in 0..R {
                    let mut t = [0u8; 32];
                    let from = rows[r].add(base + lay.head + done / 8 * L::BYTES);
                    core::ptr::copy_nonoverlapping(from, t.as_mut_ptr(), L::tail_bytes(rem));
                    let [a, b] = L::load(t.as_ptr());
                    acc[r][0] = vfmaq_f32(acc[r][0], q0, a);
                    acc[r][1] = vfmaq_f32(acc[r][1], q1, b);
                }
            }
            let mut s = [zero; 4];
            for r in 0..R {
                s[r] = vaddq_f32(acc[r][0], acc[r][1]);
            }
            let sums = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3]));
            total = if L::SCALED {
                let mut p = [rows[0].add(base); 4];
                for r in 0..R {
                    p[r] = rows[r].add(base);
                }
                vfmaq_f32(total, sums, scales(p))
            } else {
                vaddq_f32(total, sums)
            };
            start += len;
            base += lay.stride;
        }
        total
    }
}

/// # Safety
/// Requires `neon`; `q` has `dims` values and `rows` holds `out.len()` rows of
/// `rb` bytes, the row size of `lay` at `dims`.
#[inline(always)]
unsafe fn scores_as<L: Lanes>(
    codec: KvCodec,
    q: &[f32],
    rows: &[u8],
    rb: usize,
    scale: f32,
    out: &mut [f32],
) {
    let dims = q.len();
    let lay = Layout::new::<L>(codec, dims);
    let (n, qp, rp, op) = (out.len(), q.as_ptr(), rows.as_ptr(), out.as_mut_ptr());
    let mut t = 0;
    // SAFETY: row `t < n` starts `t * rb` bytes into `rows` and is whole;
    // `t + 4 <= n` before four scores are stored.
    unsafe {
        while t + 4 <= n {
            let four = [0, 1, 2, 3].map(|r| rp.add((t + r) * rb));
            let s = dot_rows::<L, 4>(qp, four, lay, dims);
            st_f32x4(op.add(t), vmulq_n_f32(s, scale));
            t += 4;
        }
        while t < n {
            let s = dot_rows::<L, 1>(qp, [rp.add(t * rb)], lay, dims);
            *op.add(t) = vgetq_lane_f32::<0>(s) * scale;
            t += 1;
        }
    }
}

/// Adds the rows to the `8 * N` values of `out` from column `col`, which stay
/// in registers over all of them.
///
/// # Safety
/// Requires `neon`; `col` is a multiple of 8, `out` is valid for `8 * N` reads
/// and writes, and `rows` holds `p.len()` rows of `rb` bytes that have the
/// columns `col..col + 8 * N`.
#[inline(always)]
unsafe fn add_columns<L: Lanes, const N: usize>(
    p: &[f32],
    rows: *const u8,
    rb: usize,
    lay: Layout,
    col: usize,
    out: *mut f32,
) {
    let mut at = [(0usize, 0usize); N];
    for (k, a) in at.iter_mut().enumerate() {
        *a = lay.at::<L>(col + 8 * k);
    }
    // SAFETY: (whole body) the offsets are those of columns every row has.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 2]; N];
        for k in 0..N {
            acc[k] = [ld_f32x4(out.add(8 * k)), ld_f32x4(out.add(8 * k + 4))];
        }
        for (t, &pt) in p.iter().enumerate() {
            let row = rows.add(t * rb);
            let pv = vdupq_n_f32(pt);
            // Chunks of one group share `p * scale`; load it once.
            let (mut scaled_at, mut m) = (usize::MAX, pv);
            for k in 0..N {
                let (scale_at, data_at) = at[k];
                if L::SCALED && scale_at != scaled_at {
                    m = vmulq_f32(pv, scales([row.add(scale_at); 4]));
                    scaled_at = scale_at;
                }
                let [a, b] = L::load(row.add(data_at));
                acc[k][0] = vfmaq_f32(acc[k][0], m, a);
                acc[k][1] = vfmaq_f32(acc[k][1], m, b);
            }
        }
        for k in 0..N {
            st_f32x4(out.add(8 * k), acc[k][0]);
            st_f32x4(out.add(8 * k + 4), acc[k][1]);
        }
    }
}

/// Adds the rows to the last `rem < 8` values of `out`, from column `col`.
///
/// # Safety
/// As [`add_columns`], with `out` valid for `rem` values and `col + rem` the
/// length of a row.
#[inline(always)]
unsafe fn add_tail<L: Lanes>(
    p: &[f32],
    rows: *const u8,
    rb: usize,
    lay: Layout,
    col: usize,
    rem: usize,
    out: *mut f32,
) {
    let (scale_at, data_at) = lay.at::<L>(col);
    let mut sums = [0f32; 8];
    // SAFETY: (whole body) only `rem` values of `out` and `tail_bytes(rem)`
    // bytes of a row are touched; the rest is in the local buffers.
    unsafe {
        core::ptr::copy_nonoverlapping(out, sums.as_mut_ptr(), rem);
        let mut a0 = ld_f32x4(sums.as_ptr());
        let mut a1 = ld_f32x4(sums.as_ptr().add(4));
        for (t, &pt) in p.iter().enumerate() {
            let row = rows.add(t * rb);
            let mut bytes = [0u8; 32];
            core::ptr::copy_nonoverlapping(
                row.add(data_at),
                bytes.as_mut_ptr(),
                L::tail_bytes(rem),
            );
            let pv = vdupq_n_f32(pt);
            let m = if L::SCALED {
                vmulq_f32(pv, scales([row.add(scale_at); 4]))
            } else {
                pv
            };
            let [a, b] = L::load(bytes.as_ptr());
            a0 = vfmaq_f32(a0, m, a);
            a1 = vfmaq_f32(a1, m, b);
        }
        st_f32x4(sums.as_mut_ptr(), a0);
        st_f32x4(sums.as_mut_ptr().add(4), a1);
        core::ptr::copy_nonoverlapping(sums.as_ptr(), out, rem);
    }
}

/// # Safety
/// Requires `neon`; `rows` holds `p.len()` rows of `rb` bytes, the row size of
/// `codec` at `out.len()`.
#[inline(always)]
unsafe fn accumulate_as<L: Lanes>(
    codec: KvCodec,
    p: &[f32],
    rows: &[u8],
    rb: usize,
    out: &mut [f32],
) {
    let dims = out.len();
    let lay = Layout::new::<L>(codec, dims);
    let op = out.as_mut_ptr();
    for (i, block) in p.chunks(ROW_BLOCK).enumerate() {
        // SAFETY: (whole body) the block's rows start `i * ROW_BLOCK` rows in,
        // and every column range ends at or before `dims`.
        unsafe {
            let base = rows.as_ptr().add(i * ROW_BLOCK * rb);
            let mut col = 0;
            while col + 32 <= dims {
                add_columns::<L, 4>(block, base, rb, lay, col, op.add(col));
                col += 32;
            }
            if col + 16 <= dims {
                add_columns::<L, 2>(block, base, rb, lay, col, op.add(col));
                col += 16;
            }
            if col + 8 <= dims {
                add_columns::<L, 1>(block, base, rb, lay, col, op.add(col));
                col += 8;
            }
            if col < dims {
                add_tail::<L>(block, base, rb, lay, col, dims - col, op.add(col));
            }
        }
    }
}

/// Bytes of one row, after checking that `rows` holds `count` of them.
fn row_size(codec: KvCodec, dims: usize, rows: &[u8], count: usize) -> usize {
    let rb = codec.row_bytes(dims);
    assert_eq!(Some(rows.len()), rb.checked_mul(count));
    rb
}

/// [`compute::kv::scores_scalar`] with NEON.
///
/// # Safety
/// Requires `neon`; `codec.is_valid()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn scores(codec: KvCodec, q: &[f32], rows: &[u8], scale: f32, out: &mut [f32]) {
    let rb = row_size(codec, q.len(), rows, out.len());
    if q.is_empty() {
        out.fill(0.0);
        return;
    }
    // SAFETY: the sizes are checked above and the codec is valid.
    unsafe {
        match codec {
            KvCodec::F32 => scores_as::<F32>(codec, q, rows, rb, scale, out),
            KvCodec::F16 => scores_as::<F16>(codec, q, rows, rb, scale, out),
            KvCodec::Q8 { .. } => scores_as::<Q8>(codec, q, rows, rb, scale, out),
            KvCodec::Q4 { .. } => scores_as::<Q4>(codec, q, rows, rb, scale, out),
        }
    }
}

/// [`compute::kv::accumulate_scalar`] with NEON.
///
/// # Safety
/// Requires `neon`; `codec.is_valid()`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn accumulate(codec: KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
    let rb = row_size(codec, out.len(), rows, p.len());
    if out.is_empty() {
        return;
    }
    // SAFETY: the sizes are checked above and the codec is valid.
    unsafe {
        match codec {
            KvCodec::F32 => accumulate_as::<F32>(codec, p, rows, rb, out),
            KvCodec::F16 => accumulate_as::<F16>(codec, p, rows, rb, out),
            KvCodec::Q8 { .. } => accumulate_as::<Q8>(codec, p, rows, rb, out),
            KvCodec::Q4 { .. } => accumulate_as::<Q4>(codec, p, rows, rb, out),
        }
    }
}

/// Whether the kernels for four queries take rows of `dims` values.
pub(crate) fn four_fit(dims: usize) -> bool {
    dims > 0 && dims.is_multiple_of(16)
}

/// `dot(q[i], row r)` into `out[r][i]` for four queries and `R` rows; each
/// stored value is decoded once.
///
/// # Safety
/// Requires `neon`; as [`dot_rows`], with `dims` a multiple of 16.
#[inline(always)]
unsafe fn dot_four<L: Lanes, const R: usize>(
    q: [*const f32; 4],
    rows: [*const u8; R],
    lay: Layout,
    dims: usize,
) -> [float32x4_t; R] {
    // SAFETY: (whole body) groups and `dims` are multiples of eight, so every
    // chunk of eight lies inside a group, a row and each query.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut total = [zero; R];
        let (mut start, mut base) = (0usize, 0usize);
        while start < dims {
            let len = lay.group.min(dims - start);
            let mut acc = [[[zero; 2]; 4]; R];
            for c in 0..len / 8 {
                let at = start + 8 * c;
                for r in 0..R {
                    let [a, b] = L::load(rows[r].add(base + lay.head + c * L::BYTES));
                    for i in 0..4 {
                        acc[r][i][0] = vfmaq_f32(acc[r][i][0], ld_f32x4(q[i].add(at)), a);
                        acc[r][i][1] = vfmaq_f32(acc[r][i][1], ld_f32x4(q[i].add(at + 4)), b);
                    }
                }
            }
            for r in 0..R {
                let s = acc[r].map(|[a, b]| vaddq_f32(a, b));
                let sums = vpaddq_f32(vpaddq_f32(s[0], s[1]), vpaddq_f32(s[2], s[3]));
                total[r] = if L::SCALED {
                    vfmaq_f32(total[r], sums, scales([rows[r].add(base); 4]))
                } else {
                    vaddq_f32(total[r], sums)
                };
            }
            start += len;
            base += lay.stride;
        }
        total
    }
}

/// # Safety
/// Requires `neon`; as [`scores_as`] for each query and quarter of `out`,
/// with a query length that [`four_fit`] accepts.
#[inline(always)]
unsafe fn scores4_as<L: Lanes>(
    codec: KvCodec,
    q: [&[f32]; 4],
    rows: &[u8],
    rb: usize,
    scale: f32,
    out: &mut [f32],
) {
    let dims = q[0].len();
    let lay = Layout::new::<L>(codec, dims);
    let n = out.len() / 4;
    let (qp, rp, op) = (q.map(<[f32]>::as_ptr), rows.as_ptr(), out.as_mut_ptr());
    let put = |t: usize, s: float32x4_t| {
        let mut four = [0f32; 4];
        // SAFETY: `t < n`, so `i * n + t` is inside `out`.
        unsafe {
            st_f32x4(four.as_mut_ptr(), vmulq_n_f32(s, scale));
            for (i, v) in four.into_iter().enumerate() {
                *op.add(i * n + t) = v;
            }
        }
    };
    let mut t = 0;
    // SAFETY: row `t < n` starts `t * rb` bytes into `rows` and is whole.
    unsafe {
        while t + 2 <= n {
            let two = [rp.add(t * rb), rp.add((t + 1) * rb)];
            let [a, b] = dot_four::<L, 2>(qp, two, lay, dims);
            put(t, a);
            put(t + 1, b);
            t += 2;
        }
        if t < n {
            let [a] = dot_four::<L, 1>(qp, [rp.add(t * rb)], lay, dims);
            put(t, a);
        }
    }
}

/// Adds the rows to columns `col..col + 16` of four outputs.
///
/// # Safety
/// Requires `neon`; as [`add_columns`] for each output, `p` has four times
/// `n` weights and `out` is valid for `4 * dims` values.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn add_columns4<L: Lanes>(
    p: *const f32,
    stride: usize,
    n: usize,
    rows: *const u8,
    rb: usize,
    lay: Layout,
    col: usize,
    out: *mut f32,
    dims: usize,
) {
    let at = [lay.at::<L>(col), lay.at::<L>(col + 8)];
    // SAFETY: (whole body) row `t < n` has the columns, and weight
    // `i * stride + t` and output `i * dims + col..+16` are in range.
    unsafe {
        let mut acc: [[float32x4_t; 4]; 4] = core::array::from_fn(|i| {
            core::array::from_fn(|k| ld_f32x4(out.add(i * dims + col + 4 * k)))
        });
        for t in 0..n {
            let row = rows.add(t * rb);
            let mut m: [f32; 4] = core::array::from_fn(|i| *p.add(i * stride + t));
            let mut w = ld_f32x4(m.as_mut_ptr());
            let plain = w;
            if L::SCALED {
                w = vmulq_f32(plain, scales([row.add(at[0].0); 4]));
            }
            for k in 0..2 {
                if k == 1 && L::SCALED && at[1].0 != at[0].0 {
                    w = vmulq_f32(plain, scales([row.add(at[1].0); 4]));
                }
                let [a, b] = L::load(row.add(at[k].1));
                acc[0][2 * k] = vfmaq_laneq_f32::<0>(acc[0][2 * k], a, w);
                acc[0][2 * k + 1] = vfmaq_laneq_f32::<0>(acc[0][2 * k + 1], b, w);
                acc[1][2 * k] = vfmaq_laneq_f32::<1>(acc[1][2 * k], a, w);
                acc[1][2 * k + 1] = vfmaq_laneq_f32::<1>(acc[1][2 * k + 1], b, w);
                acc[2][2 * k] = vfmaq_laneq_f32::<2>(acc[2][2 * k], a, w);
                acc[2][2 * k + 1] = vfmaq_laneq_f32::<2>(acc[2][2 * k + 1], b, w);
                acc[3][2 * k] = vfmaq_laneq_f32::<3>(acc[3][2 * k], a, w);
                acc[3][2 * k + 1] = vfmaq_laneq_f32::<3>(acc[3][2 * k + 1], b, w);
            }
        }
        for (i, acc) in acc.iter().enumerate() {
            for (k, &v) in acc.iter().enumerate() {
                st_f32x4(out.add(i * dims + col + 4 * k), v);
            }
        }
    }
}

/// # Safety
/// Requires `neon`; as [`accumulate_as`] for each quarter of `p` and `out`,
/// with an output length that [`four_fit`] accepts.
#[inline(always)]
unsafe fn accumulate4_as<L: Lanes>(
    codec: KvCodec,
    p: &[f32],
    rows: &[u8],
    rb: usize,
    out: &mut [f32],
) {
    let (n, dims) = (p.len() / 4, out.len() / 4);
    let lay = Layout::new::<L>(codec, dims);
    let op = out.as_mut_ptr();
    for from in (0..n).step_by(ROW_BLOCK) {
        let count = ROW_BLOCK.min(n - from);
        for col in (0..dims).step_by(16) {
            // SAFETY: rows `from..from + count` are inside `rows`, their
            // weights inside each quarter, and `col + 16 <= dims`.
            unsafe {
                let base = rows.as_ptr().add(from * rb);
                let p = p.as_ptr().add(from);
                add_columns4::<L>(p, n, count, base, rb, lay, col, op, dims);
            }
        }
    }
}

/// [`scores`] of four queries over the same rows.
///
/// # Safety
/// Requires `neon`; `codec.is_valid()` and `four_fit(q[0].len())`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn scores4(
    codec: KvCodec,
    q: [&[f32]; 4],
    rows: &[u8],
    scale: f32,
    out: &mut [f32],
) {
    assert!(q.iter().all(|v| v.len() == q[0].len()));
    let rb = row_size(codec, q[0].len(), rows, out.len() / 4);
    // SAFETY: the sizes are checked above and the codec is valid.
    unsafe {
        match codec {
            KvCodec::F32 => scores4_as::<F32>(codec, q, rows, rb, scale, out),
            KvCodec::F16 => scores4_as::<F16>(codec, q, rows, rb, scale, out),
            KvCodec::Q8 { .. } => scores4_as::<Q8>(codec, q, rows, rb, scale, out),
            KvCodec::Q4 { .. } => scores4_as::<Q4>(codec, q, rows, rb, scale, out),
        }
    }
}

/// [`accumulate`] of four queries over the same rows.
///
/// # Safety
/// Requires `neon`; `codec.is_valid()` and `four_fit(out.len() / 4)`.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn accumulate4(codec: KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
    let rb = row_size(codec, out.len() / 4, rows, p.len() / 4);
    // SAFETY: the sizes are checked above and the codec is valid.
    unsafe {
        match codec {
            KvCodec::F32 => accumulate4_as::<F32>(codec, p, rows, rb, out),
            KvCodec::F16 => accumulate4_as::<F16>(codec, p, rows, rb, out),
            KvCodec::Q8 { .. } => accumulate4_as::<Q8>(codec, p, rows, rb, out),
            KvCodec::Q4 { .. } => accumulate4_as::<Q4>(codec, p, rows, rb, out),
        }
    }
}
