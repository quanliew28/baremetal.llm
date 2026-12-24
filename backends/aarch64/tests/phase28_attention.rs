//! The F32 attention V sum is taken a block of 32 cached rows at a time. It
//! must give the bits of the plain sum over all rows in order: fused
//! multiply-adds for the columns the kernel takes four at a time, separate
//! multiply and add for the last `head_dim % 4`.
#![cfg(target_arch = "aarch64")]

use backend_aarch64::Aarch64;
use compute::Backend;
use platform_api::CpuFeatures;

fn value(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    // Mixed signs and magnitudes from 2^-12 to 2^11, and some exact zeros.
    if seed.is_multiple_of(11) {
        return 0.0;
    }
    let unit = ((*seed >> 40) as f32 / (1u64 << 23) as f32) - 1.0;
    unit * f32::powi(2.0, ((*seed >> 8) % 24) as i32 - 12)
}

fn reference(scores: &[f32], v: &[f32], head_dim: usize) -> Vec<u32> {
    (0..head_dim)
        .map(|d| {
            let fused = d < head_dim / 4 * 4;
            let sum = scores.iter().enumerate().fold(0.0f32, |sum, (j, &p)| {
                let x = v[j * head_dim + d];
                if fused {
                    p.mul_add(x, sum)
                } else {
                    sum + p * x
                }
            });
            sum.to_bits()
        })
        .collect()
}

#[test]
fn blocked_v_sum_is_the_plain_sum_in_row_order() {
    let neon = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let mut seed = 0x28_u64;
    for head_dim in [1usize, 3, 4, 5, 15, 16, 17, 20, 31, 64, 255, 256] {
        for kv in [1usize, 2, 31, 32, 33, 63, 64, 65, 97] {
            for n in 1..=4usize {
                let lens: Vec<usize> = (0..n).map(|i| kv + i).collect();
                let max = kv + n - 1;
                let q: Vec<f32> = (0..n * head_dim).map(|_| value(&mut seed)).collect();
                let k: Vec<f32> = (0..max * head_dim).map(|_| value(&mut seed)).collect();
                let v: Vec<f32> = (0..max * head_dim).map(|_| value(&mut seed)).collect();
                let mut scores = vec![f32::NAN; n * max];
                let mut out = vec![f32::NAN; n * head_dim];
                neon.attention_head_batch(
                    n,
                    &q,
                    head_dim,
                    &k,
                    &v,
                    &lens,
                    head_dim,
                    0.01,
                    &mut scores,
                    max,
                    &mut out,
                    head_dim,
                );
                for (t, &len) in lens.iter().enumerate() {
                    let got: Vec<u32> = out[t * head_dim..(t + 1) * head_dim]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect();
                    let want = reference(&scores[t * max..t * max + len], &v, head_dim);
                    assert_eq!(got, want, "head_dim={head_dim} kv={len} token {t} of {n}");
                }
            }
        }
    }
}
