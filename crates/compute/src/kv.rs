//! Row codecs of the KV cache. A row is one head's `dims` values; `Q8` and
//! `Q4` cut it into groups of `group` values (the last may be shorter), each
//! an `f16` scale followed by the values. Rows are plain bytes with no
//! alignment, so a page read from storage is attended as it is.
//!
//! The encoder writes finite bytes only, but a row may come back damaged. A
//! stored NaN therefore decodes to zero and a scale that is not finite counts
//! as zero, so decoding gives finite values or infinities and never NaN.
//! Callers pass a codec for which [`KvCodec::is_valid`] holds.

use crate::f16::{f16_to_f32, f32_to_f16};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCodec {
    F32,
    F16,
    /// Signed bytes, `|q| <= 127`.
    Q8 {
        group: u8,
    },
    /// Two values a byte, low half first, stored as `q + 8`, `|q| <= 7`.
    Q4 {
        group: u8,
    },
}

impl KvCodec {
    /// Bytes of a row of `dims` values.
    pub const fn row_bytes(self, dims: usize) -> usize {
        match self {
            Self::F32 => dims * 4,
            Self::F16 => dims * 2,
            Self::Q8 { group } => dims.div_ceil(group as usize) * 2 + dims,
            Self::Q4 { group } => dims.div_ceil(group as usize) * 2 + dims.div_ceil(2),
        }
    }

    /// Groups are multiples of 8 and not empty.
    pub const fn is_valid(self) -> bool {
        match self {
            Self::F32 | Self::F16 => true,
            Self::Q8 { group } | Self::Q4 { group } => group >= 8 && group.is_multiple_of(8),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 { .. } => "int8",
            Self::Q4 { .. } => "int4",
        }
    }
}

fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// A stored value: NaN can only come from damage.
fn value(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v
    }
}

/// A group's scale: the encoder never stores one that is not finite.
fn group_scale(b: &[u8]) -> f32 {
    let d = half(b, 0);
    if d.is_finite() {
        d
    } else {
        0.0
    }
}

/// Encodes one row. Values that are not finite are stored as zero and
/// counted; the caller decides whether that is an error.
pub fn encode_row(codec: KvCodec, src: &[f32], dst: &mut [u8]) -> usize {
    assert_eq!(dst.len(), codec.row_bytes(src.len()));
    let mut bad = 0;
    let mut clean = |v: f32| {
        if v.is_finite() {
            v
        } else {
            bad += 1;
            0.0
        }
    };
    // The largest finite half, so that a scale never becomes infinite.
    const HALF_MAX: f32 = 65504.0;
    let scale = |g: &[f32], steps: f32| {
        let top = g
            .iter()
            .filter(|v| v.is_finite())
            .fold(0f32, |m, v| m.max(v.abs()));
        let mut bits = f32_to_f16((top / steps).min(HALF_MAX));
        // Subnormal halves are coarse: rounding such a scale down would clip
        // the largest values by many steps, so take the next one up.
        if top > f16_to_f32(bits) * (steps + 0.5) && bits < 0x7BFF {
            bits += 1;
        }
        (bits, f16_to_f32(bits))
    };
    let step = |v: f32, d: f32, most: f32| {
        if d == 0.0 {
            return 0i32;
        }
        let x = (v / d).clamp(-most, most);
        (if x >= 0.0 { x + 0.5 } else { x - 0.5 }) as i32
    };
    match codec {
        KvCodec::F32 => {
            for (d, &v) in dst.chunks_exact_mut(4).zip(src) {
                d.copy_from_slice(&clean(v).to_le_bytes());
            }
        }
        KvCodec::F16 => {
            for (d, &v) in dst.chunks_exact_mut(2).zip(src) {
                let v = clean(v).clamp(-HALF_MAX, HALF_MAX);
                d.copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        KvCodec::Q8 { group } => {
            let g = group as usize;
            for (d, s) in dst.chunks_mut(g + 2).zip(src.chunks(g)) {
                let (bits, f) = scale(s, 127.0);
                d[..2].copy_from_slice(&bits.to_le_bytes());
                for (o, &v) in d[2..].iter_mut().zip(s) {
                    *o = step(clean(v), f, 127.0) as i8 as u8;
                }
            }
        }
        KvCodec::Q4 { group } => {
            let g = group as usize;
            for (d, s) in dst.chunks_mut(g / 2 + 2).zip(src.chunks(g)) {
                let (bits, f) = scale(s, 7.0);
                d[..2].copy_from_slice(&bits.to_le_bytes());
                for (o, p) in d[2..].iter_mut().zip(s.chunks(2)) {
                    let lo = step(clean(p[0]), f, 7.0) + 8;
                    let hi = p.get(1).map_or(8, |&v| step(clean(v), f, 7.0) + 8);
                    *o = (lo | (hi << 4)) as u8;
                }
            }
        }
    }
    bad
}

/// Calls `f(index, value)` for each value of a row: the scalar reference that
/// every faster kernel is tested against.
#[inline]
fn each(codec: KvCodec, dims: usize, row: &[u8], mut f: impl FnMut(usize, f32)) {
    match codec {
        KvCodec::F32 => {
            for (i, b) in row.chunks_exact(4).enumerate() {
                f(i, value(f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            }
        }
        KvCodec::F16 => (0..dims).for_each(|i| f(i, value(half(row, 2 * i)))),
        KvCodec::Q8 { group } => {
            let g = group as usize;
            for (n, b) in row.chunks(g + 2).enumerate() {
                let d = group_scale(b);
                for (i, &q) in b[2..].iter().enumerate() {
                    f(n * g + i, d * f32::from(q as i8));
                }
            }
        }
        KvCodec::Q4 { group } => {
            let g = group as usize;
            for (n, b) in row.chunks(g / 2 + 2).enumerate() {
                let d = group_scale(b);
                for (i, &q) in b[2..].iter().enumerate() {
                    f(n * g + 2 * i, d * (f32::from(q & 15) - 8.0));
                    if n * g + 2 * i + 1 < dims {
                        f(n * g + 2 * i + 1, d * (f32::from(q >> 4) - 8.0));
                    }
                }
            }
        }
    }
}

pub fn decode_row(codec: KvCodec, row: &[u8], out: &mut [f32]) {
    assert_eq!(row.len(), codec.row_bytes(out.len()));
    each(codec, out.len(), row, |i, v| out[i] = v);
}

/// `out[t] = scale * dot(q, row t)`.
pub fn scores_scalar(codec: KvCodec, q: &[f32], rows: &[u8], scale: f32, out: &mut [f32]) {
    let rb = codec.row_bytes(q.len());
    assert_eq!(rows.len(), out.len() * rb);
    if rb == 0 {
        out.fill(0.0);
        return;
    }
    for (o, row) in out.iter_mut().zip(rows.chunks_exact(rb)) {
        let mut s = 0f32;
        each(codec, q.len(), row, |i, v| s += q[i] * v);
        *o = s * scale;
    }
}

/// `out += p[t] * row t`, for every row.
pub fn accumulate_scalar(codec: KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
    let rb = codec.row_bytes(out.len());
    assert_eq!(rows.len(), p.len() * rb);
    if rb == 0 {
        return;
    }
    for (&p, row) in p.iter().zip(rows.chunks_exact(rb)) {
        each(codec, out.len(), row, |i, v| out[i] += p * v);
    }
}

/// Turns logits into weights against the larger of `floor` and their own
/// largest finite value: `exp(logit - top)`, zero where a logit is not finite.
/// Returns `top` and the sum of the weights. With no finite value at all and
/// `floor` at minus infinity every weight is zero.
pub fn weights_scalar(logits: &mut [f32], floor: f32) -> (f32, f32) {
    let top = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(floor, f32::max);
    let mut sum = 0.0;
    for v in logits {
        *v = if v.is_finite() {
            crate::math::expf(*v - top)
        } else {
            0.0
        };
        sum += *v;
    }
    (top, sum)
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    const DIMS: [usize; 5] = [8, 30, 64, 96, 128];
    const GROUPS: [u8; 4] = [8, 16, 32, 64];

    fn codecs() -> Vec<KvCodec> {
        let mut c = vec![KvCodec::F32, KvCodec::F16];
        for group in GROUPS {
            c.push(KvCodec::Q8 { group });
            c.push(KvCodec::Q4 { group });
        }
        c
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// In `[-1, 1)`.
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
        }
    }

    fn roundtrip(codec: KvCodec, src: &[f32]) -> (Vec<u8>, Vec<f32>, usize) {
        let mut row = vec![0u8; codec.row_bytes(src.len())];
        let bad = encode_row(codec, src, &mut row);
        let mut out = vec![7.0f32; src.len()];
        decode_row(codec, &row, &mut out);
        (row, out, bad)
    }

    /// Scale of group `n` of an integer row.
    fn scale_of(codec: KvCodec, row: &[u8], n: usize) -> f32 {
        let stride = match codec {
            KvCodec::Q8 { group } => group as usize + 2,
            KvCodec::Q4 { group } => group as usize / 2 + 2,
            _ => unreachable!(),
        };
        half(row, n * stride)
    }

    /// Every value within half a step (`F16`: half an ulp) of its source.
    fn check_bounds(codec: KvCodec, src: &[f32]) {
        let (row, out, bad) = roundtrip(codec, src);
        assert_eq!(bad, 0);
        match codec {
            KvCodec::F32 => assert_eq!(out, src),
            KvCodec::F16 => {
                for (&a, &b) in src.iter().zip(&out) {
                    let most = (a.abs() / 2048.0).max(1.0 / 33_554_432.0);
                    assert!((a - b).abs() <= most, "{a} {b}");
                }
            }
            KvCodec::Q8 { group } | KvCodec::Q4 { group } => {
                let steps = if matches!(codec, KvCodec::Q8 { .. }) {
                    127.0f32
                } else {
                    7.0
                };
                for (n, (a, b)) in src
                    .chunks(group as usize)
                    .zip(out.chunks(group as usize))
                    .enumerate()
                {
                    let d = scale_of(codec, &row, n);
                    let top = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let want = (top / steps).min(65504.0);
                    assert!(d <= want * (1.0 + 1.0 / 1024.0) + 1.2e-7, "{d} {want}");
                    for (&a, &b) in a.iter().zip(b) {
                        assert!((a - b).abs() <= d * 0.501 + 1e-30, "{a} {b} {d}");
                    }
                }
            }
        }
    }

    #[test]
    fn round_trips_stay_within_half_a_step() {
        let mut rng = Rng(0x1234_5678);
        for dims in DIMS {
            for codec in codecs() {
                for magnitude in [1e-3f32, 1.0, 300.0] {
                    let src: Vec<f32> = (0..dims).map(|_| rng.unit() * magnitude).collect();
                    check_bounds(codec, &src);
                }
            }
        }
    }

    #[test]
    fn row_sizes_count_the_short_last_group() {
        assert_eq!(KvCodec::Q8 { group: 8 }.row_bytes(30), 4 * 2 + 30);
        assert_eq!(KvCodec::Q4 { group: 8 }.row_bytes(30), 4 * 2 + 15);
        assert_eq!(KvCodec::Q8 { group: 64 }.row_bytes(96), 2 * 2 + 96);
        assert_eq!(KvCodec::Q4 { group: 64 }.row_bytes(30), 2 + 15);
    }

    #[test]
    fn zero_rows_stay_zero() {
        for dims in DIMS {
            for codec in codecs() {
                let (row, out, bad) = roundtrip(codec, &vec![0.0; dims]);
                assert_eq!(bad, 0);
                assert!(out.iter().all(|&v| v == 0.0), "{codec:?}");
                // All-zero bytes, as in an unwritten buffer.
                let mut out = vec![7.0; dims];
                decode_row(codec, &vec![0; row.len()], &mut out);
                assert!(out.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn denormals_and_tiny_groups_do_not_clip() {
        let mut rng = Rng(99);
        for dims in DIMS {
            for codec in codecs() {
                // f32 subnormals, then tops whose step is a subnormal half.
                for top in [1e-40f32, 1e-9, 3e-6, 5.6e-6, 1.1e-5, 4e-4, 7e-3] {
                    let mut src: Vec<f32> = (0..dims).map(|_| rng.unit() * top).collect();
                    src[0] = top;
                    src[dims - 1] = -top;
                    check_bounds(codec, &src);
                }
            }
        }
    }

    #[test]
    fn values_that_are_not_finite_are_counted_and_stored_as_zero() {
        for dims in DIMS {
            for codec in codecs() {
                let mut src = vec![0.5f32; dims];
                src[0] = f32::INFINITY;
                src[3] = f32::NEG_INFINITY;
                src[dims - 1] = f32::NAN;
                let (_, out, bad) = roundtrip(codec, &src);
                assert_eq!(bad, 3, "{codec:?}");
                assert_eq!((out[0], out[3], out[dims - 1]), (0.0, 0.0, 0.0));
                assert!((out[1] - 0.5).abs() < 0.05);
                let (_, out, bad) = roundtrip(codec, &vec![f32::NAN; dims]);
                assert_eq!(bad, dims);
                assert!(out.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn values_above_the_half_range_saturate() {
        for dims in DIMS {
            for codec in codecs() {
                let mut src = vec![0.0f32; dims];
                src[0] = 1e9;
                src[1] = -1e9;
                src[2] = 1e5;
                let (_, out, bad) = roundtrip(codec, &src);
                assert_eq!(bad, 0);
                let most = match codec {
                    KvCodec::F32 => 1e9,
                    KvCodec::F16 => 65504.0,
                    KvCodec::Q8 { .. } => 127.0 * 65504.0,
                    KvCodec::Q4 { .. } => 7.0 * 65504.0,
                };
                assert_eq!((out[0], out[1]), (most, -most), "{codec:?}");
                assert!(out.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn integer_codes_stay_in_range() {
        let src: Vec<f32> = (0..64)
            .map(|i| if i % 2 == 0 { 3.0 } else { -3.0 })
            .collect();
        let (row, ..) = roundtrip(KvCodec::Q8 { group: 64 }, &src);
        assert!(row[2..].iter().all(|&b| (b as i8).unsigned_abs() == 127));
        let (row, ..) = roundtrip(KvCodec::Q4 { group: 64 }, &src);
        // +7 in the low half, -7 in the high half.
        assert!(row[2..].iter().all(|&b| b == (15 | (1 << 4))));
    }

    /// Decodes and attends `rows`; no NaN may come out of the decoder.
    fn check_damaged(codec: KvCodec, dims: usize, row: &[u8]) {
        let mut out = vec![0.0; dims];
        decode_row(codec, row, &mut out);
        assert!(out.iter().all(|v| !v.is_nan()), "{codec:?} {row:?}");
        let q = vec![1.0; dims];
        let mut s = [0.0];
        scores_scalar(codec, &q, row, 1.0, &mut s);
        let mut acc = vec![0.0; dims];
        accumulate_scalar(codec, &[1.0], row, &mut acc);
    }

    #[test]
    fn damaged_rows_decode_without_nan_or_panic() {
        let mut rng = Rng(7);
        for dims in DIMS {
            for codec in codecs() {
                let n = codec.row_bytes(dims);
                for byte in 0..=255u8 {
                    check_damaged(codec, dims, &vec![byte; n]);
                }
                for _ in 0..200 {
                    let row: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
                    check_damaged(codec, dims, &row);
                }
            }
        }
    }

    #[test]
    fn every_half_pattern_is_safe_as_a_scale_and_as_a_value() {
        for h in 0..=u16::MAX {
            for codec in [
                KvCodec::F16,
                KvCodec::Q8 { group: 8 },
                KvCodec::Q4 { group: 8 },
            ] {
                let mut row = vec![0u8; codec.row_bytes(8)];
                row[..2].copy_from_slice(&h.to_le_bytes());
                let mut out = [0.0; 8];
                decode_row(codec, &row, &mut out);
                assert!(out.iter().all(|v| !v.is_nan()), "{h:#06x} {codec:?}");
            }
        }
    }

    #[test]
    fn empty_heads_do_not_panic() {
        let mut s = [1.0; 3];
        scores_scalar(KvCodec::F16, &[], &[], 1.0, &mut s);
        assert_eq!(s, [0.0; 3]);
        accumulate_scalar(KvCodec::F16, &[1.0], &[], &mut []);
    }
}
