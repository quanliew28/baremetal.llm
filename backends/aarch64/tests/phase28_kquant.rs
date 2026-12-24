//! Q4_K / Q6_K prompt kernels, old and `fast`, against the scalar reference on
//! bytes a real quantizer would rarely write: all fields at their ends, random
//! scales (subnormal, huge, inf, NaN), zero blocks, and token counts around the
//! 64-token tile. This file has its own process, so it may set the switch.
#![cfg(target_arch = "aarch64")]

use backend_aarch64::{set_fast_kquant, Aarch64};
use backend_scalar::Scalar;
use compute::{Backend, GgmlType, WeightMatrix, Q8_K_BLOCK_BYTES, QK_K};
use platform_api::CpuFeatures;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Equal bits, or both NaN (the payload of a NaN is not part of the result).
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

#[test]
fn prompt_kernels_match_scalar_on_any_bytes() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        eprintln!("SKIPPED: no dotprod");
        return;
    }
    let neon = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let mut rng = Rng(0x28);
    for ty in [GgmlType::Q4_K, GgmlType::Q6_K] {
        // Bytes every weight field is filled with; None is random.
        for fill in [None, Some(0x00u8), Some(0xff), Some(0x80), Some(0x7f)] {
            for (rows, cols) in [(1usize, QK_K), (5, QK_K), (11, 3 * QK_K)] {
                let blocks = rows * cols / QK_K;
                let data: Vec<u8> = (0..blocks * ty.block_bytes())
                    .map(|_| fill.unwrap_or((rng.next() >> 24) as u8))
                    .collect();
                let w = WeightMatrix::new(ty, rows, cols, &data).expect("shape");
                for tokens in [1usize, 2, 3, 15, 16, 17, 63, 64, 65, 129] {
                    let x = vec![0f32; tokens * cols];
                    // Activation blocks written directly: scale d, 256 int8
                    // and the sums of each 16, at the ends of their ranges.
                    let mut xq = vec![0u8; tokens * cols / QK_K * Q8_K_BLOCK_BYTES];
                    for (i, block) in xq.chunks_exact_mut(Q8_K_BLOCK_BYTES).enumerate() {
                        let d = [0.0f32, 1.0, -3.5e-3, 1.0e30][i % 4];
                        block[..4].copy_from_slice(&d.to_le_bytes());
                        for (j, q) in block[4..260].iter_mut().enumerate() {
                            *q = match i % 3 {
                                0 => (rng.next() >> 24) as u8,
                                1 => 0x81, // -127
                                _ => [0x7f, 0x81][j % 2],
                            };
                        }
                        for g in 0..16 {
                            let sum: i16 = block[4 + 16 * g..4 + 16 * (g + 1)]
                                .iter()
                                .map(|&v| i16::from(v as i8))
                                .sum();
                            block[260 + 2 * g..262 + 2 * g].copy_from_slice(&sum.to_le_bytes());
                        }
                    }
                    for range in [0..rows, rows.min(1)..rows] {
                        let n = range.len();
                        if n == 0 {
                            continue;
                        }
                        let mut want = vec![0f32; tokens * n];
                        Scalar.matmul(&w, &x, None, Some(&xq), tokens, range.clone(), &mut want);
                        for fast in [false, true] {
                            set_fast_kquant(fast);
                            let mut got = vec![f32::MIN; tokens * n];
                            neon.matmul(&w, &x, None, Some(&xq), tokens, range.clone(), &mut got);
                            let bad = want.iter().zip(&got).position(|(a, b)| !same(*a, *b));
                            assert!(
                                bad.is_none(),
                                "{ty:?} fast={fast} fill={fill:?} {rows}x{cols} tokens={tokens} \
                                 rows={range:?}: value {bad:?} differs"
                            );
                        }
                    }
                }
            }
        }
    }
}
