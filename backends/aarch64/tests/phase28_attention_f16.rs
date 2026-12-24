//! The F16-KV attention kernels read K and V a block of rows at a time and
//! serve several tokens at once. Every token must get the bits of the plain
//! order: two four-lane accumulators over eight values at a time for q·k, the
//! next four into the first, then a scalar tail; the V sum over all rows in
//! order, fused for the columns taken four at a time.
#![cfg(target_arch = "aarch64")]

use backend_aarch64::Aarch64;
use compute::f16::{f16_to_f32, f32_to_f16};
use compute::Backend;
use platform_api::CpuFeatures;

fn value(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    if seed.is_multiple_of(11) {
        return 0.0;
    }
    let unit = ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
    unit * f32::powi(2.0, ((*seed >> 8) % 6) as i32 - 3)
}

fn dot(q: &[f32], k: &[u16]) -> f32 {
    let mut a = [0.0f32; 8];
    let eight = q.len() / 8 * 8;
    for d in 0..eight {
        a[d % 8] = f16_to_f32(k[d]).mul_add(q[d], a[d % 8]);
    }
    let four = q.len() / 4 * 4;
    for d in eight..four {
        a[d - eight] = f16_to_f32(k[d]).mul_add(q[d], a[d - eight]);
    }
    let l: [f32; 4] = core::array::from_fn(|i| a[i] + a[i + 4]);
    let mut sum = (l[0] + l[1]) + (l[2] + l[3]);
    for d in four..q.len() {
        sum += q[d] * f16_to_f32(k[d]);
    }
    sum
}

fn reference(
    be: &Aarch64,
    q: &[f32],
    k: &[u16],
    v: &[u16],
    kv_len: usize,
    scale: f32,
) -> (Vec<u32>, Vec<u32>) {
    let hd = q.len();
    let mut scores: Vec<f32> = (0..kv_len)
        .map(|j| dot(q, &k[j * hd..(j + 1) * hd]) * scale)
        .collect();
    be.softmax(&mut scores);
    let out = (0..hd)
        .map(|d| {
            let fused = d < hd / 4 * 4;
            let sum = scores.iter().enumerate().fold(0.0f32, |sum, (j, &p)| {
                let x = f16_to_f32(v[j * hd + d]);
                if fused {
                    p.mul_add(x, sum)
                } else {
                    sum + p * x
                }
            });
            sum.to_bits()
        })
        .collect();
    (scores.iter().map(|s| s.to_bits()).collect(), out)
}

#[test]
fn f16_attention_keeps_the_bits_of_the_plain_order() {
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        ..CpuFeatures::default()
    });
    let mut seed = 0xF16u64;
    for hd in [1usize, 3, 4, 7, 8, 12, 13, 24, 64, 256] {
        for base in [1usize, 2, 3, 5, 15, 16, 17, 31, 33, 70, 500] {
            for n in 1..=8usize {
                let max = base + n - 1;
                let (qs, ss, os) = (hd + 3, max + 2, hd + 1);
                let q: Vec<f32> = (0..n * qs).map(|_| value(&mut seed)).collect();
                let k: Vec<u16> = (0..max * hd)
                    .map(|_| f32_to_f16(value(&mut seed)))
                    .collect();
                let v: Vec<u16> = (0..max * hd)
                    .map(|_| f32_to_f16(value(&mut seed)))
                    .collect();
                let lens: Vec<usize> = (0..n).map(|i| base + i).collect();
                let scale = 0.125;
                let (mut scores, mut out) = (vec![0.0f32; n * ss], vec![0.0f32; n * os]);
                be.attention_head_f16_batch(
                    n,
                    &q,
                    qs,
                    &k,
                    &v,
                    &lens,
                    hd,
                    scale,
                    &mut scores,
                    ss,
                    &mut out,
                    os,
                );
                for (t, &len) in lens.iter().enumerate() {
                    let q = &q[t * qs..t * qs + hd];
                    let (k, v) = (&k[..len * hd], &v[..len * hd]);
                    let want = reference(&be, q, k, v, len, scale);
                    let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    let got = (
                        bits(&scores[t * ss..t * ss + len]),
                        bits(&out[t * os..t * os + hd]),
                    );
                    assert_eq!(got, want, "batch hd={hd} base={base} n={n} t={t}");
                    let (mut sc, mut o) = (vec![0.0f32; len], vec![0.0f32; hd]);
                    be.attention_head_f16(q, k, v, len, hd, scale, &mut sc, &mut o);
                    assert_eq!((bits(&sc), bits(&o)), want, "one hd={hd} len={len}");
                }
            }
        }
    }
}

/// The Q8_0 V sum, a block of rows at a time, is the plain sum of the
/// dequantized rows in order, fused.
#[test]
fn q8_v_sum_keeps_the_bits_of_the_plain_order() {
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        ..CpuFeatures::default()
    });
    let mut seed = 0x80u64;
    for hd in [32usize, 64, 256] {
        for len in [1usize, 2, 31, 32, 33, 64, 65, 500] {
            let row = hd / compute::QK * compute::Q8_0_BLOCK_BYTES;
            let mut quantize = |n: usize| {
                let mut bytes = vec![0u8; n * row];
                for r in bytes.chunks_mut(row) {
                    let x: Vec<f32> = (0..hd).map(|_| value(&mut seed)).collect();
                    be.quantize_row_q8_0(&x, r);
                }
                bytes
            };
            let (k, v) = (quantize(len), quantize(len));
            let q: Vec<f32> = (0..hd).map(|_| value(&mut seed)).collect();
            let (mut scores, mut out) = (vec![0.0f32; len], vec![1.0f32; hd]);
            be.attention_head_q8(&q, &k, &v, len, hd, 0.125, &mut scores, &mut out);
            for d in 0..hd {
                let want = scores.iter().enumerate().fold(0.0f32, |sum, (j, &p)| {
                    let block = &v[j * row + d / compute::QK * compute::Q8_0_BLOCK_BYTES..];
                    let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    let x = scale * f32::from(block[2 + d % compute::QK] as i8);
                    p.mul_add(x, sum)
                });
                assert_eq!(out[d].to_bits(), want.to_bits(), "hd={hd} len={len} d={d}");
            }
        }
    }
}
