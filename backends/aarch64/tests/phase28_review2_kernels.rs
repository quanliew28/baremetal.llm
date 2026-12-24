//! Review 2: inputs the other phase 28 tests do not reach.
//! `cargo test --release -p backend-aarch64 --test phase28_review2_kernels -- --include-ignored`
#![cfg(target_arch = "aarch64")]

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::{Activation, Backend, GgmlType, WeightMatrix};
use platform_api::CpuFeatures;

fn neon() -> Aarch64 {
    Aarch64::new(CpuFeatures {
        neon: true,
        dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        fp16: std::arch::is_aarch64_feature_detected!("fp16"),
        ..Default::default()
    })
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| (self.next() >> 24) as u8).collect()
    }
}

/// Bit equality, any NaN equal to any NaN.
fn same(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
            "{what}: [{i}] {g:e} ({:08x}) != {w:e} ({:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// Every `f32` through the vector SiLU (the exponential `conv_silu` now uses
/// too) against the scalar `expf` one.
#[test]
#[ignore = "4 billion inputs; run in release"]
fn silu_matches_scalar_for_every_f32() {
    const CHUNK: u64 = 1 << 16;
    let threads = 3u64;
    let bad: Vec<u32> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|th| {
                s.spawn(move || {
                    let backend = neon();
                    let one = vec![1.0f32; CHUNK as usize];
                    let mut bad = Vec::new();
                    for c in (th..(1u64 << 32) / CHUNK).step_by(threads as usize) {
                        let base = c * CHUNK;
                        let mut got: Vec<f32> = (0..CHUNK)
                            .map(|i| f32::from_bits((base + i) as u32))
                            .collect();
                        let mut want = got.clone();
                        backend.silu_mul(&mut got, &one);
                        Scalar.silu_mul(&mut want, &one);
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            if g.to_bits() != w.to_bits()
                                && !(g.is_nan() && w.is_nan())
                                && bad.len() < 8
                            {
                                bad.push((base + i as u64) as u32);
                            }
                        }
                    }
                    bad
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(bad.is_empty(), "inputs (bits) that differ: {bad:08x?}");
}

/// Softmax as `crate::neon::softmax` sums it, with the scalar `expf`.
fn softmax_reference(x: &[f32]) -> Vec<f32> {
    let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut e: Vec<f32> = x.iter().map(|&v| compute::math::expf(v - max)).collect();
    let whole = x.len() / 4 * 4;
    let mut lanes = [0.0f32; 4];
    for (i, &v) in e[..whole].iter().enumerate() {
        lanes[i % 4] += v;
    }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for &v in &e[whole..] {
        sum += v;
    }
    let inv = 1.0 / sum;
    e.iter_mut().for_each(|v| *v *= inv);
    e
}

/// The softmax exponential now takes `k` from `x * log2(e)`, not `x / ln 2`.
/// Every non-positive input where the two round differently must still give
/// the scalar `expf` bits, in the 16-wide and the 4-wide loop.
#[test]
#[ignore = "1.1 billion inputs; run in release"]
fn softmax_keeps_expf_bits_where_the_rounding_differs() {
    let (first, last) = ((-0.0f32).to_bits(), (-103.97f32).to_bits());
    let inputs: Vec<f32> = (first..=last)
        .map(f32::from_bits)
        .filter(|x| {
            (x / core::f32::consts::LN_2).round() != (x * core::f32::consts::LOG2_E).round()
        })
        .collect();
    let backend = neon();
    let mut bad = Vec::new();
    for &v in &inputs {
        for len in [32usize, 8] {
            let mut x = vec![v; len];
            x[0] = 0.0;
            let want = softmax_reference(&x);
            backend.softmax(&mut x);
            if x[1].to_bits() != want[1].to_bits() {
                bad.push((v.to_bits(), len, x[1].to_bits(), want[1].to_bits()));
            }
        }
    }
    println!("{} inputs round differently", inputs.len());
    assert!(bad.is_empty(), "(input, len, got, want): {bad:08x?}");
}

/// `Q4_0x4` / `Q8_0x4` prompt GEMM with raw weight and activation bytes (any
/// f16 scale, infinities and NaNs included), token counts to 130, row counts
/// and ranges off multiples of four, and widths each side of 4096 columns.
#[test]
fn x4_raw_bytes_match_scalar() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let backend = neon();
    let mut rng = Rng(0x5EED_2028);
    for ty in [GgmlType::Q4_0, GgmlType::Q8_0] {
        for (rows, cols) in [(5usize, 32usize), (11, 64), (6, 4096), (6, 4128)] {
            let plain = rng.bytes(rows * ty.row_bytes(cols).unwrap());
            let mut packed = plain.clone();
            let mut scratch = vec![0u8; 4 * ty.row_bytes(cols).unwrap()];
            let x4 = if ty == GgmlType::Q4_0 {
                assert!(compute::repack_q4_0x4(
                    &mut packed,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                GgmlType::Q4_0x4
            } else {
                assert!(compute::repack_q8_0x4(
                    &mut packed,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                GgmlType::Q8_0x4
            };
            let want_w = WeightMatrix::new(ty, rows, cols, &plain).unwrap();
            let w = WeightMatrix::new(x4, rows, cols, &packed).unwrap();
            let qrow = cols / 32 * 34;
            for tokens in (1usize..=20).chain([31, 33, 63, 65, 127, 129, 130]) {
                let x = vec![0.0f32; tokens * cols];
                let xq = rng.bytes(tokens * qrow);
                for range in [0..rows, 1..rows, 4..rows, 0..3, rows - 1..rows] {
                    let n = range.len();
                    let mut want = vec![0.0; tokens * n];
                    let mut got = vec![7.0; tokens * n];
                    Scalar.matmul(
                        &want_w,
                        &x,
                        Some(&xq),
                        None,
                        tokens,
                        range.clone(),
                        &mut want,
                    );
                    backend.matmul(&w, &x, Some(&xq), None, tokens, range.clone(), &mut got);
                    same(
                        &got,
                        &want,
                        &format!("{x4:?} {rows}x{cols} t={tokens} {range:?}"),
                    );
                }
            }
        }
    }
}

/// `Q4_Kx4` / `Q6_Kx4` against the scalar reference on the plain bytes, with
/// raw weight bytes (any scale) and activation scales that are zero, huge,
/// infinite or NaN.
#[test]
fn kx4_raw_bytes_and_extreme_scales_match_scalar() {
    let backend = neon();
    let mut rng = Rng(0x5EED_4B34);
    for (ty, x4) in [
        (GgmlType::Q4_K, GgmlType::Q4_Kx4),
        (GgmlType::Q6_K, GgmlType::Q6_Kx4),
    ] {
        for (rows, cols) in [(5usize, 256usize), (11, 768)] {
            let plain = rng.bytes(rows * ty.row_bytes(cols).unwrap());
            let mut packed = plain.clone();
            let mut scratch = vec![0u8; 4 * ty.row_bytes(cols).unwrap()];
            assert!(compute::repack_kx4(
                x4,
                &mut packed,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
            let want_w = WeightMatrix::new(ty, rows, cols, &plain).unwrap();
            let w = WeightMatrix::new(x4, rows, cols, &packed).unwrap();
            let blocks = cols / 256;
            for tokens in [1usize, 2, 3, 5, 63, 64, 65, 130] {
                let mut xq = Vec::new();
                for i in 0..tokens * blocks {
                    let d = [
                        0.0,
                        -0.0,
                        1.0,
                        3.0e38,
                        f32::INFINITY,
                        f32::NAN,
                        1.0e-45,
                        -2.5,
                    ][(i + tokens) % 8];
                    let q: Vec<i8> = (0..256).map(|_| rng.next() as i8).collect();
                    xq.extend_from_slice(&d.to_le_bytes());
                    xq.extend(q.iter().map(|&v| v as u8));
                    for g in q.chunks_exact(16) {
                        let sum: i16 = g.iter().map(|&v| i16::from(v)).sum();
                        xq.extend_from_slice(&sum.to_le_bytes());
                    }
                }
                let x = vec![0.0f32; tokens * cols];
                for range in [0..rows, 1..rows, 3..6.min(rows), rows - 1..rows] {
                    let n = range.len();
                    let what = format!("{x4:?} {rows}x{cols} t={tokens} {range:?}");
                    let mut want = vec![0.0; tokens * n];
                    let mut got = vec![7.0; tokens * n];
                    Scalar.matmul(
                        &want_w,
                        &x,
                        None,
                        Some(&xq),
                        tokens,
                        range.clone(),
                        &mut want,
                    );
                    backend.matmul(&w, &x, None, Some(&xq), tokens, range.clone(), &mut got);
                    same(&got, &want, &what);
                    let act = Activation {
                        f32: &x[..cols],
                        q8: None,
                        q8_k: Some(&xq[..blocks * 292]),
                    };
                    let mut one = vec![7.0; n];
                    backend.matvec(&w, &act, range.clone(), &mut one);
                    same(&one, &want[..n], &what);
                }
            }
        }
    }
}

/// Four four-lane accumulators over 16-value steps, then the first alone over
/// 4-value steps, summed as `vaddq` + `vaddvq` sum them.
#[derive(Default)]
struct Lanes([[f32; 4]; 4]);

impl Lanes {
    fn add(&mut self, i: usize, s: usize, a: f32, b: f32) {
        let acc = if i < s / 16 * 16 { i % 16 / 4 } else { 0 };
        self.0[acc][i % 4] = a.mul_add(b, self.0[acc][i % 4]);
    }
    fn sum(&self) -> f32 {
        let a = self.0;
        let l: [f32; 4] = std::array::from_fn(|i| (a[0][i] + a[1][i]) + (a[2][i] + a[3][i]));
        (l[0] + l[1]) + (l[2] + l[3])
    }
}

/// The DeltaNet step of 04119b4e (one row at a time, decayed row stored
/// before the update), against the four-row blocks.
#[test]
fn delta_net_rows_keep_the_one_row_arithmetic() {
    let backend = neon();
    let mut rng = Rng(0x5EED_DE17);
    for s in [1usize, 3, 4, 5, 7, 8, 15, 16, 19, 20, 36, 128, 131] {
        let mut value = || (rng.next() % 20001) as f32 / 1000.0 - 10.0;
        let mut state: Vec<f32> = (0..s * s).map(|_| value()).collect();
        let [q, k, v]: [Vec<f32>; 3] = std::array::from_fn(|_| (0..s).map(|_| value()).collect());
        let (beta, gate) = (0.37f32, -0.21f32);
        let decay = compute::math::expf(gate);
        let scale = 1.0 / compute::math::sqrtf(s as f32);
        let mut want_state = state.clone();
        let mut want = vec![0.0f32; s];
        let vector = s / 4 * 4;
        for (j, row) in want_state.chunks_exact_mut(s).enumerate() {
            let mut a = Lanes::default();
            for i in 0..vector {
                row[i] *= decay;
                a.add(i, s, row[i], k[i]);
            }
            let mut sum = a.sum();
            for i in vector..s {
                row[i] *= decay;
                sum += row[i] * k[i];
            }
            let d = (v[j] - sum) * beta;
            let mut b = Lanes::default();
            for i in 0..vector {
                row[i] = k[i].mul_add(d, row[i]);
                b.add(i, s, row[i], q[i]);
            }
            let mut sum = b.sum();
            for i in vector..s {
                row[i] += k[i] * d;
                sum += row[i] * q[i];
            }
            want[j] = sum * scale;
        }
        let (mut delta, mut out) = (vec![0.0; s], vec![0.0; s]);
        backend.delta_net_step(&mut state, &q, &k, &v, beta, gate, &mut delta, &mut out);
        same(&out, &want, &format!("out s={s}"));
        same(&state, &want_state, &format!("state s={s}"));
    }
}
