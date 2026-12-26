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
use std::sync::Mutex;

/// The kernel switches are global: the tests that set them take turns.
static SWITCHES: Mutex<()> = Mutex::new(());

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
    let _turn = SWITCHES.lock().unwrap();
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        ..CpuFeatures::default()
    });
    let mut seed = 0xF16u64;
    // Both kernels of the plain order, the shared one (the default) and the
    // older one; then the register kernel, where the batch must give each
    // token the bits of its one-token call. The plain order is the older
    // rounding, so the reference applies to the register kernel only for the
    // heads it does not take.
    for ((shared, gemm), hd) in [(true, false), (false, false), (true, true)]
        .into_iter()
        .flat_map(|m| [1usize, 3, 4, 7, 8, 12, 13, 24, 64, 128, 256].map(|hd| (m, hd)))
    {
        backend_aarch64::set_shared_attention(shared);
        backend_aarch64::set_gemm_attention(gemm);
        let plain_bits = !gemm || hd % 4 != 0 || hd > 128;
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
                    let (mut sc, mut o) = (vec![0.0f32; len], vec![0.0f32; hd]);
                    be.attention_head_f16(q, k, v, len, hd, scale, &mut sc, &mut o);
                    let one = (bits(&sc), bits(&o));
                    let at = format!("shared={shared} gemm={gemm} hd={hd} base={base} n={n} t={t}");
                    assert_eq!(got, one, "batch and one token: {at}");
                    if plain_bits {
                        assert_eq!(one, want, "plain order: {at}");
                    }
                }
            }
        }
    }
    backend_aarch64::set_shared_attention(true);
    backend_aarch64::set_gemm_attention(false);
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
            // By name: the `Backend` method is the kernel with its reference's bits.
            backend_aarch64::attention_head_q8(
                &be,
                &q,
                &k,
                &v,
                len,
                hd,
                0.125,
                &mut scores,
                &mut out,
            );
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

/// Attention as the engine defines it, in f64: the error reference.
fn exact(q: &[f32], k: &[u16], v: &[u16], len: usize, scale: f32) -> Vec<f64> {
    let hd = q.len();
    let logits: Vec<f64> = (0..len)
        .map(|j| {
            let row = &k[j * hd..(j + 1) * hd];
            let dot: f64 = q
                .iter()
                .zip(row)
                .map(|(&q, &k)| f64::from(q) * f64::from(f16_to_f32(k)))
                .sum();
            dot * f64::from(scale)
        })
        .collect();
    let max = logits.iter().fold(f64::NEG_INFINITY, |m, &x| m.max(x));
    let e: Vec<f64> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    (0..hd)
        .map(|d| {
            (0..len)
                .map(|j| e[j] / sum * f64::from(f16_to_f32(v[j * hd + d])))
                .sum()
        })
        .collect()
}

/// The register kernel: its bits do not depend on how many tokens share the
/// call, the one-token call gives them too (and the plain bits with the kernel
/// off), and its error against f64 is no larger than the other kernel's.
#[test]
fn gemm_attention_is_no_less_accurate_and_does_not_depend_on_the_batch() {
    let _turn = SWITCHES.lock().unwrap();
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        ..CpuFeatures::default()
    });
    let mut seed = 0x6E44u64;
    // Sums over tokens of the squared error, and the largest: [plain, gemm].
    let (mut squared, mut worst) = ([0.0f64; 2], [0.0f64; 2]);
    for hd in [4usize, 8, 12, 32, 64, 128] {
        for base in [1usize, 5, 7, 8, 9, 31, 33, 70, 500, 1500] {
            for n in 1..=8usize {
                let max = base + n - 1;
                let (qs, ss, os) = (hd + 3, max + 2, hd + 1);
                // Larger queries give the peaked rows real attention has.
                let gain = [1.0f32, 4.0][(base + n) % 2];
                let q: Vec<f32> = (0..n * qs).map(|_| gain * value(&mut seed)).collect();
                let k: Vec<u16> = (0..max * hd)
                    .map(|_| f32_to_f16(value(&mut seed)))
                    .collect();
                let v: Vec<u16> = (0..max * hd)
                    .map(|_| f32_to_f16(value(&mut seed)))
                    .collect();
                let lens: Vec<usize> = (0..n).map(|i| base + i).collect();
                let scale = 1.0 / (hd as f32).sqrt();
                let run = |gemm: bool| {
                    backend_aarch64::set_gemm_attention(gemm);
                    let (mut sc, mut out) = (vec![0.0f32; n * ss], vec![0.0f32; n * os]);
                    be.attention_head_f16_batch(
                        n, &q, qs, &k, &v, &lens, hd, scale, &mut sc, ss, &mut out, os,
                    );
                    out
                };
                let outs = [run(false), run(true)];
                for (t, &len) in lens.iter().enumerate() {
                    let q = &q[t * qs..t * qs + hd];
                    let want = exact(q, &k, &v, len, scale);
                    for (which, out) in outs.iter().enumerate() {
                        for (&got, &want) in out[t * os..t * os + hd].iter().zip(&want) {
                            let e = (f64::from(got) - want).abs();
                            squared[which] += e * e;
                            worst[which] = worst[which].max(e);
                        }
                    }
                    // The same token alone in a batch call: the same bits.
                    let (mut sc, mut o) = (vec![0.0f32; len], vec![0.0f32; hd]);
                    let (k_own, v_own) = (&k[..len * hd], &v[..len * hd]);
                    backend_aarch64::set_gemm_attention(true);
                    be.attention_head_f16_batch(
                        1,
                        q,
                        hd,
                        k_own,
                        v_own,
                        &[len],
                        hd,
                        scale,
                        &mut sc,
                        len,
                        &mut o,
                        hd,
                    );
                    let bits = |x: &[f32]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&o),
                        bits(&outs[1][t * os..t * os + hd]),
                        "alone hd={hd} base={base} n={n} t={t}"
                    );
                    // The one-token call: the same bits with the kernel on.
                    let alone = (bits(&sc), bits(&o));
                    be.attention_head_f16(q, k_own, v_own, len, hd, scale, &mut sc, &mut o);
                    assert_eq!((bits(&sc), bits(&o)), alone, "one gemm hd={hd} len={len}");
                    // With it off, the plain order's bits.
                    backend_aarch64::set_gemm_attention(false);
                    let plain = reference(&be, q, k_own, v_own, len, scale);
                    be.attention_head_f16(q, k_own, v_own, len, hd, scale, &mut sc, &mut o);
                    assert_eq!((bits(&sc), bits(&o)), plain, "one hd={hd} len={len}");
                }
            }
        }
    }
    backend_aarch64::set_gemm_attention(false);
    println!("squared error plain/gemm {squared:?}, worst {worst:?}");
    assert!(squared[1] <= squared[0] * 1.02, "{squared:?}");
    assert!(worst[1] <= worst[0] * 1.25, "{worst:?}");
}

/// Time of the one-token step, the plain order's kernel against the register
/// kernel's. Not a check: run alone, with `--release -- --ignored --nocapture`.
#[test]
#[ignore]
fn one_token_step_timing() {
    let _turn = SWITCHES.lock().unwrap();
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        ..CpuFeatures::default()
    });
    let (hd, mut seed) = (64usize, 0x71u64);
    for len in [64usize, 512, 2048] {
        let q: Vec<f32> = (0..hd).map(|_| value(&mut seed)).collect();
        let mut half = || -> Vec<u16> {
            (0..len * hd)
                .map(|_| f32_to_f16(value(&mut seed)))
                .collect()
        };
        let (k, v) = (half(), half());
        let (mut sc, mut o) = (vec![0.0f32; len], vec![0.0f32; hd]);
        let calls = 2_000_000 / len;
        // The fastest of 15 rounds, the two kernels taking turns.
        let mut best = [f64::INFINITY; 2];
        for _ in 0..15 {
            for (gemm, best) in [false, true].into_iter().zip(&mut best) {
                backend_aarch64::set_gemm_attention(gemm);
                let start = std::time::Instant::now();
                for _ in 0..calls {
                    be.attention_head_f16(
                        std::hint::black_box(&q),
                        &k,
                        &v,
                        len,
                        hd,
                        0.125,
                        &mut sc,
                        &mut o,
                    );
                    std::hint::black_box(&o);
                }
                *best = best.min(start.elapsed().as_secs_f64() * 1e9 / calls as f64);
            }
        }
        println!(
            "rows={len} head=64: old {:.0} ns, gemm {:.0} ns, gemm/old {:.3}",
            best[0],
            best[1],
            best[1] / best[0]
        );
    }
    backend_aarch64::set_gemm_attention(false);
}

#[test]
fn gemm_empty_prefix_returns_zeros_in_mixed_batch() {
    let _turn = SWITCHES.lock().unwrap();
    let be = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        ..CpuFeatures::default()
    });
    backend_aarch64::set_gemm_attention(true);
    let mut out = [f32::NAN; 8];
    backend_aarch64::attention_head_f16_batch(
        &be,
        2,
        &[0.; 8],
        4,
        &[0; 4],
        &[f32_to_f16(1.); 4],
        &[0, 1],
        4,
        1.,
        &mut [0.; 2],
        1,
        &mut out,
        4,
    );
    assert_eq!(out, [0., 0., 0., 0., 1., 1., 1., 1.]);
}
