//! Parity tests against `backend-scalar`.
//!
//! Every test builds each feature path separately by constructing
//! `CpuFeatures` with only the flags under test set (so the plain-NEON path
//! is exercised even on a host that has DotProd/FP16). A path whose hardware
//! feature is absent on an AArch64 test host is skipped rather than executed;
//! on non-AArch64 hosts every path safely falls back to scalar and runs.
//!
//! Documented tolerances (all relative to the scalar result):
//! * `MATVEC` (F32/F16): `|a-b| <= 1e-4 * Σ|w_c x_c| + 1e-5`.
//!   FMA + 4-lane accumulation changes only f32 rounding/order.
//! * Q8_0/Q4_0 matvec: **bit-identical** to scalar (integer block sums are
//!   exact i32 and blocks are added in the same order).
//! * `quantize_row_q8_0`: **bit-identical** to scalar for finite, infinite
//!   and NaN inputs.
//! * `RMSNORM`: `|a-b| <= 1e-4 * |scalar| + 1e-6` (sum-of-squares order).
//! * `SOFTMAX`: `|a-b| <= 2e-5` absolute.
//! * `DOT`: `|a-b| <= 1e-4 * Σ|a_i b_i| + 1e-6`.
//! * `AXPY`: `|a-b| <= 1e-4 * (|a x_i| + |y_i|) + 1e-6`; currently the
//!   backend forwards to scalar (the NEON variant was not faster), so this is
//!   in fact bit-identical.
//! * `SILU_MUL`: `|a-b| <= 1e-4 * max(1, |scalar|)` (vectorised exp).
//! * `EXP_PS` vs `backend_scalar::expf`: relative error <= 1e-5 over
//!   `[-103.9, 88.72]` (measured max is far smaller; see `docs/kernels.md`).
//! * `ATTENTION_HEAD`: `|a-b| <= 1e-5 * max(1, |scalar|) + 1e-6` (NEON FMA V
//!   accumulation vs the default mul+add axpy loop).

extern crate std;

use super::Aarch64;
#[cfg(target_arch = "aarch64")]
use backend_scalar::expf;
use backend_scalar::{dot_block_q4_0, dot_block_q8_0, Scalar};
use compute::f16::{f16_to_f32, f32_to_f16};
use compute::{
    read_f32, Activation, Backend, GgmlType, WeightMatrix, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES,
    Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK, QK_K,
};

use core::ops::Range;
use platform_api::CpuFeatures;
use std::vec;
use std::vec::Vec;

const MATVEC_REL: f32 = 1e-4;
const MATVEC_ABS: f32 = 1e-5;
const RMSNORM_REL: f32 = 1e-4;
const RMSNORM_ABS: f32 = 1e-6;
const SOFTMAX_ABS: f32 = 2e-5;
const DOT_REL: f32 = 1e-4;
const DOT_ABS: f32 = 1e-6;
const SILU_REL: f32 = 1e-4;
#[cfg(target_arch = "aarch64")]
const EXP_REL: f32 = 1e-5;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Uniform in `[-amp, amp]`.
    fn sym(&mut self, amp: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * amp
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn features(neon: bool, dotprod: bool, fp16: bool, i8mm: bool) -> CpuFeatures {
    CpuFeatures {
        neon,
        fp16,
        dotprod,
        i8mm,
        sve: false,
    }
}

/// The feature paths tested independently. On AArch64, paths requiring a
/// feature not present on the test host are skipped (`host_ok`).
fn feature_paths() -> Vec<(&'static str, Aarch64)> {
    vec![
        ("scalar", Aarch64::new(CpuFeatures::default())),
        ("neon", Aarch64::new(features(true, false, false, false))),
        (
            "neon-dotprod",
            Aarch64::new(features(true, true, false, false)),
        ),
        (
            "neon-fp16",
            Aarch64::new(features(true, false, true, false)),
        ),
        (
            "neon-dotprod-fp16",
            Aarch64::new(features(true, true, true, false)),
        ),
        (
            "neon-dotprod-fp16-i8mm-ignored",
            Aarch64::new(features(true, true, true, true)),
        ),
    ]
}

fn host_ok(b: &Aarch64) -> bool {
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = b;
        true // non-AArch64 always falls back to scalar
    }
    #[cfg(target_arch = "aarch64")]
    {
        if b.features.neon
            && b.features.dotprod
            && !std::arch::is_aarch64_feature_detected!("dotprod")
        {
            return false;
        }
        if b.features.neon && b.features.fp16 && !std::arch::is_aarch64_feature_detected!("fp16") {
            return false;
        }
        true
    }
}

/// Wrapper that exposes only the required `Backend` methods, so the new
/// `matmul` / `attention_head` trait defaults are exercised (it does not
/// override them).
struct DefaultOnly<'a>(&'a dyn Backend);

impl Backend for DefaultOnly<'_> {
    fn lost(&self) -> bool {
        self.0.lost()
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.0.matvec(w, x, rows, out)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.0.quantize_row_q8_0(x, out)
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.0.quantize_row_q8_k(x, out)
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.0.rmsnorm(out, x, weight, eps)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.0.softmax(x)
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.0.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.0.axpy(a, x, y)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.0.silu_mul(gate, up)
    }
}

fn f16_bytes(f: f32) -> [u8; 2] {
    f32_to_f16(f).to_le_bytes()
}

fn k_block_bytes(ty: GgmlType) -> usize {
    match ty {
        GgmlType::Q4_K => Q4_K_BLOCK_BYTES,
        GgmlType::Q5_K => Q5_K_BLOCK_BYTES,
        GgmlType::Q6_K => Q6_K_BLOCK_BYTES,
        GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => ty.block_bytes(),
        _ => panic!("not a K quant type: {ty:?}"),
    }
}

fn f32_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn make_weights(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    match ty {
        GgmlType::F32 => {
            let mut v = Vec::with_capacity(rows * cols);
            for _ in 0..rows * cols {
                v.extend_from_slice(&rng.sym(1.0).to_le_bytes());
            }
            v
        }
        GgmlType::F16 => {
            let mut v = Vec::with_capacity(rows * cols * 2);
            for _ in 0..rows * cols {
                v.extend_from_slice(&f16_bytes(rng.sym(1.0)));
            }
            v
        }
        GgmlType::Q8_0 => {
            let mut v = vec![0u8; rows * cols / QK * Q8_0_BLOCK_BYTES];
            let mut row = vec![0f32; cols];
            for r in 0..rows {
                for x in row.iter_mut() {
                    *x = rng.sym(1.0);
                }
                let ob = &mut v
                    [r * cols / QK * Q8_0_BLOCK_BYTES..(r + 1) * cols / QK * Q8_0_BLOCK_BYTES];
                backend_scalar::quantize_row_q8_0(&row, ob);
            }
            v
        }
        // Any bytes are values; scales and minima of both signs.
        GgmlType::Q4_1 => {
            let mut v = Vec::new();
            for _ in 0..rows * cols / QK {
                v.extend_from_slice(&f16_bytes(0.0005 + rng.unit() * 0.05));
                v.extend_from_slice(&f16_bytes(rng.sym(0.5)));
                for _ in 0..QK / 2 {
                    v.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            v
        }
        GgmlType::Q4_0x4 | GgmlType::Q4_0r4 => panic!("make Q4_0 weights and repack them"),
        GgmlType::Q8_0x4 => panic!("make Q8_0 weights and repack them"),
        GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => panic!("make K weights and repack them"),
        GgmlType::Q4_0 => {
            let mut v = Vec::with_capacity(rows * cols / QK * Q4_0_BLOCK_BYTES);
            let blocks = rows * cols / QK;
            for _ in 0..blocks {
                let scale = 0.0005 + rng.unit() * 0.05;
                v.extend_from_slice(&f16_bytes(scale));
                for _ in 0..QK / 2 {
                    v.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            v
        }
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
            let block = k_block_bytes(ty);
            assert_eq!(cols % QK_K, 0);
            let mut v = Vec::with_capacity(rows * cols / QK_K * block);
            for _ in 0..rows * cols / QK_K {
                match ty {
                    GgmlType::Q4_K | GgmlType::Q5_K => {
                        v.extend_from_slice(&f16_bytes(0.002 + rng.unit() * 0.05));
                        v.extend_from_slice(&f16_bytes(0.001 + rng.unit() * 0.03));
                        for _ in 0..compute::K_SCALE_SIZE {
                            v.push((rng.next_u64() & 0xFF) as u8);
                        }
                        if ty == GgmlType::Q5_K {
                            for _ in 0..QK_K / 8 {
                                v.push((rng.next_u64() & 0xFF) as u8);
                            }
                        }
                        for _ in 0..QK_K / 2 {
                            v.push((rng.next_u64() & 0xFF) as u8);
                        }
                    }
                    _ => {
                        for _ in 0..QK_K / 2 + QK_K / 4 + QK_K / 16 {
                            v.push((rng.next_u64() & 0xFF) as u8);
                        }
                        v.extend_from_slice(&f16_bytes(0.002 + rng.unit() * 0.05));
                    }
                }
                assert_eq!(v.len() % block, 0);
            }
            assert_eq!(v.len(), rows * cols / QK_K * block);
            v
        }
        GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
            assert_eq!(cols % QK_K, 0);
            let mut v = Vec::new();
            for _ in 0..rows * cols / QK_K {
                let start = v.len();
                for _ in 0..ty.block_bytes() {
                    v.push((rng.next_u64() & 0xFF) as u8);
                }
                let d = f16_bytes(0.002 + rng.unit() * 0.05);
                set_block_scales(ty, &mut v[start..], d, f16_bytes(0.001 + rng.unit() * 0.03));
            }
            v
        }
    }
}

/// Writes the f16 scales of one `Q2_K`, `Q3_K` or `TQ1_0` block (`dmin` only
/// exists in `Q2_K`).
fn set_block_scales(ty: GgmlType, block: &mut [u8], d: [u8; 2], dmin: [u8; 2]) {
    let at = match ty {
        GgmlType::Q2_K => 80,
        GgmlType::Q3_K => 108,
        _ => 52,
    };
    block[at..at + 2].copy_from_slice(&d);
    if ty == GgmlType::Q2_K {
        block[82..84].copy_from_slice(&dmin);
    }
}

/// Σ|w·x| per output row (used as the error scale for F32/F16 parity).
fn term_abs_sums(w: &WeightMatrix<'_>, x: &[f32], xq: &[u8], rows: Range<usize>) -> Vec<f32> {
    rows.map(|r| {
        let row = w.row(r);
        match w.ty() {
            GgmlType::F32 => (0..w.cols()).map(|c| (read_f32(row, c) * x[c]).abs()).sum(),
            GgmlType::F16 => row
                .chunks_exact(2)
                .zip(x)
                .map(|(h, &xv)| (f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * xv).abs())
                .sum(),
            GgmlType::Q8_0 => row
                .chunks_exact(Q8_0_BLOCK_BYTES)
                .zip(xq.chunks_exact(Q8_0_BLOCK_BYTES))
                .map(|(wb, xb)| dot_block_q8_0(wb, xb).abs())
                .sum(),
            GgmlType::Q4_0 => row
                .chunks_exact(Q4_0_BLOCK_BYTES)
                .zip(xq.chunks_exact(Q8_0_BLOCK_BYTES))
                .map(|(wb, xb)| dot_block_q4_0(wb, xb).abs())
                .sum(),
            GgmlType::Q4_1 => row
                .chunks_exact(compute::Q4_1_BLOCK_BYTES)
                .zip(xq.chunks_exact(Q8_0_BLOCK_BYTES))
                .map(|(wb, xb)| backend_scalar::dot_block_q4_1(wb, xb).abs())
                .sum(),
            GgmlType::Q4_0x4
            | GgmlType::Q4_0r4
            | GgmlType::Q8_0x4
            | GgmlType::Q4_Kx4
            | GgmlType::Q6_Kx4 => {
                unreachable!("row() refuses interleaved layout")
            }
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
                let mut wf = vec![0f32; w.cols()];
                w.dequantize_row(r, &mut wf);
                wf.iter().zip(x).map(|(a, b)| (a * b).abs()).sum()
            }
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                unreachable!(
                    "K-quant matvec parity is bit-identical; term_abs_sums is F32/F16 only"
                )
            }
        }
    })
    .collect()
}

fn check_matvec(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) {
    let data = make_weights(ty, rows, cols, rng);
    let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| rng.sym(1.5)).collect();
    let mut xq = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
    if cols.is_multiple_of(QK) {
        backend_scalar::quantize_row_q8_0(&x, &mut xq);
    }
    let act = Activation {
        f32: &x,
        q8: if cols.is_multiple_of(QK) {
            Some(&xq)
        } else {
            None
        },
        q8_k: None,
    };
    let mut ranges: Vec<Range<usize>> = vec![0..rows, 0..1];
    if rows > 1 {
        ranges.push(1..rows);
    }
    if rows > 2 {
        ranges.push(0..rows - 1);
    }
    if rows > 4 {
        ranges.push(1..rows.min(5));
    }
    for range in ranges {
        let mut want = vec![0f32; range.len()];
        Scalar.matvec(&w, &act, range.clone(), &mut want);
        let abs_sums = term_abs_sums(&w, &x, &xq, range.clone());
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = vec![0f32; range.len()];
            b.matvec(&w, &act, range.clone(), &mut got);
            for i in 0..range.len() {
                if matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1) {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "{label} {ty:?} rows={rows} cols={cols} range={range:?} row {}: {} vs {}",
                        range.start + i,
                        got[i],
                        want[i]
                    );
                } else {
                    let tol = MATVEC_REL * abs_sums[i] + MATVEC_ABS;
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label} {ty:?} rows={rows} cols={cols} range={range:?} row {}: {} vs {} (tol {tol})",
                        range.start + i,
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

#[test]
fn matvec_parity_all_types_and_shapes() {
    let mut rng = Rng::new(0xA11CE);
    for &cols in &[32usize, 4096, 11008] {
        for &rows in &[1usize, 3, 4, 5, 7] {
            for &ty in &[GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0] {
                check_matvec(ty, rows, cols, &mut rng);
            }
        }
    }
}

/// Every row count round the 4-row loop, odd widths in blocks, and several
/// tokens at once: the bits of the scalar reference.
#[test]
fn q4_1_matvec_and_matmul_have_the_scalar_bits() {
    let mut rng = Rng::new(0x0041);
    for &cols in &[32usize, 64, 96, 576, 1536] {
        for &rows in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 33] {
            check_matvec(GgmlType::Q4_1, rows, cols, &mut rng);

            let data = make_weights(GgmlType::Q4_1, rows, cols, &mut rng);
            let w = WeightMatrix::new(GgmlType::Q4_1, rows, cols, &data).unwrap();
            let tokens = 3;
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.5)).collect();
            let qrow = cols / QK * Q8_0_BLOCK_BYTES;
            let mut xq = vec![0u8; tokens * qrow];
            for (row, out) in x.chunks_exact(cols).zip(xq.chunks_exact_mut(qrow)) {
                backend_scalar::quantize_row_q8_0(row, out);
            }
            let mut want = vec![0f32; tokens * rows];
            Scalar.matmul(&w, &x, Some(&xq), None, tokens, 0..rows, &mut want);
            for (label, b) in feature_paths() {
                if host_ok(&b) {
                    let mut got = vec![0f32; tokens * rows];
                    b.matmul(&w, &x, Some(&xq), None, tokens, 0..rows, &mut got);
                    assert!(
                        got.iter()
                            .zip(&want)
                            .all(|(g, w)| g.to_bits() == w.to_bits()),
                        "{label} {rows}x{cols}"
                    );
                }
            }
        }
    }
}

#[test]
fn matvec_tails_f32_f16() {
    let mut rng = Rng::new(0x7A11);
    for &cols in &[1usize, 2, 3, 5, 7, 15, 16, 17, 31, 33, 63, 65] {
        for &rows in &[1usize, 4, 5] {
            check_matvec(GgmlType::F32, rows, cols, &mut rng);
            check_matvec(GgmlType::F16, rows, cols, &mut rng);
        }
    }
}

#[test]
fn q4_0_extreme_nibbles_exact() {
    // All nibbles -8 (0x00 low/high) and all +7 (0xFF low/high), plus every
    // byte pattern repeated, exercise exact i32 sums at the extremes.
    let rows = 5;
    let cols = 64;
    let blocks = cols / QK;
    let mut data = Vec::new();
    for r in 0..rows {
        for b in 0..blocks {
            data.extend_from_slice(&f16_bytes(0.25 + 0.125 * (r * blocks + b) as f32));
            let fill: u8 = match (r + b) % 4 {
                0 => 0x00,
                1 => 0xFF,
                2 => 0x80,
                _ => 0x7F,
            };
            for j in 0..QK / 2 {
                data.push(fill ^ if j == 0 { 0x11 } else { 0 });
            }
        }
    }
    let w = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &data).unwrap();
    let x: Vec<f32> = (0..cols)
        .map(|i| match i {
            0..=15 => -1.0,
            16..=31 => 0.75,
            32..=47 => -0.5,
            _ => 1.0,
        })
        .collect();
    let mut xq = vec![0u8; blocks * Q8_0_BLOCK_BYTES];
    backend_scalar::quantize_row_q8_0(&x, &mut xq);
    let act = Activation {
        f32: &x,
        q8: Some(&xq),
        q8_k: None,
    };
    let mut want = vec![0f32; rows];
    Scalar.matvec(&w, &act, 0..rows, &mut want);
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        let mut got = vec![0f32; rows];
        b.matvec(&w, &act, 0..rows, &mut got);
        for r in 0..rows {
            assert_eq!(got[r].to_bits(), want[r].to_bits(), "{label} row {r}");
        }
    }
}

/// The widest sums each byte value allows, over rows that take more than one
/// pass, and over whole and partial groups of rows: every path must have the
/// scalar bits.
#[test]
fn quantized_byte_extremes_have_the_scalar_bits() {
    let q4_bytes = [0x00u8, 0xFF, 0x0F, 0xF0, 0x88];
    let q8_bytes = [0x80u8, 0x7F, 0x81, 0x00, 0xFF];
    let x_bytes = [0x80u8, 0x7F, 0x81, 0x01];
    for (ty, bb, bytes) in [
        (GgmlType::Q4_0, Q4_0_BLOCK_BYTES, q4_bytes),
        (GgmlType::Q8_0, Q8_0_BLOCK_BYTES, q8_bytes),
    ] {
        for (rows, blocks) in [(5usize, 1usize), (7, 128), (4, 129), (9, 300)] {
            for xb in x_bytes {
                let mut data = Vec::new();
                for r in 0..rows {
                    for b in 0..blocks {
                        let scale = 0.01 * ((r + 2 * b) % 7 + 1) as f32;
                        data.extend_from_slice(&f16_bytes(scale));
                        data.resize(data.len() + bb - 2, bytes[(r + b / 3) % bytes.len()]);
                    }
                }
                let tokens = 3usize;
                let mut xq = Vec::new();
                for b in 0..tokens * blocks {
                    xq.extend_from_slice(&f16_bytes(0.02 * (b % 5 + 1) as f32));
                    xq.resize(xq.len() + 32, xb);
                }
                let cols = blocks * QK;
                let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
                let f = vec![0f32; tokens * cols];
                let one = Activation {
                    f32: &f[..cols],
                    q8: Some(&xq[..blocks * Q8_0_BLOCK_BYTES]),
                    q8_k: None,
                };
                let (mut v0, mut m0) = (vec![0f32; rows], vec![0f32; rows * tokens]);
                Scalar.matvec(&w, &one, 0..rows, &mut v0);
                Scalar.matmul(&w, &f, Some(&xq), None, tokens, 0..rows, &mut m0);
                for (name, b) in feature_paths() {
                    if !host_ok(&b) {
                        continue;
                    }
                    let (mut v, mut m) = (vec![1f32; rows], vec![1f32; rows * tokens]);
                    b.matvec(&w, &one, 0..rows, &mut v);
                    b.matmul(&w, &f, Some(&xq), None, tokens, 0..rows, &mut m);
                    assert_eq!(
                        f32_bits(&v),
                        f32_bits(&v0),
                        "{name} {ty:?} {rows}x{cols} {xb}"
                    );
                    assert_eq!(
                        f32_bits(&m),
                        f32_bits(&m0),
                        "{name} {ty:?} {rows}x{cols} {xb}"
                    );
                }
            }
        }
    }
}

#[test]
fn quantize_row_q8_0_bit_identical() {
    let mut rng = Rng::new(0x0808);
    for &len in &[32usize, 64, 96, 1024, 4096, 11008] {
        let mut x: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
        // Deterministic edge blocks: zeros, denormals, huge finite, ties,
        // infinities and NaNs.
        if len >= 64 {
            for v in &mut x[0..32] {
                *v = 0.0;
            }
            for (j, v) in x[32..64].iter_mut().enumerate() {
                *v = if j % 8 == 0 { -0.0 } else { (j as f32) * 1e-42 };
            }
        }
        if len >= 128 {
            for (j, v) in x[64..96].iter_mut().enumerate() {
                *v = if j == 0 { 1.0 } else { 0.5 + j as f32 * 0.25 };
            }
            for (j, v) in x[96..128].iter_mut().enumerate() {
                *v = match j % 4 {
                    0 => f32::INFINITY,
                    1 => f32::NEG_INFINITY,
                    2 => f32::NAN,
                    _ => 3.0,
                };
            }
        }
        let mut want = vec![0u8; len / QK * Q8_0_BLOCK_BYTES];
        Scalar.quantize_row_q8_0(&x, &mut want);
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = vec![0u8; want.len()];
            b.quantize_row_q8_0(&x, &mut got);
            assert_eq!(got, want, "{label} len={len}");
        }
    }
}

#[test]
fn quantize_exact_ties_and_widths() {
    // Values whose x * id lands exactly on ±0.5 and ±127.5 boundaries in f32
    // check round-half-away-from-zero against scalar.
    let mut rng = Rng::new(0x71E5);
    let mut x = vec![0f32; 256];
    for (i, v) in x.iter_mut().enumerate() {
        *v = match i % 6 {
            0 => 127.0,
            1 => 0.5,
            2 => -0.5,
            3 => 1.5,
            4 => -1.5,
            _ => rng.sym(1.0),
        };
    }
    let mut want = vec![0u8; x.len() / QK * Q8_0_BLOCK_BYTES];
    Scalar.quantize_row_q8_0(&x, &mut want);
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        let mut got = vec![0u8; want.len()];
        b.quantize_row_q8_0(&x, &mut got);
        assert_eq!(got, want, "{label}");
    }
}

#[test]
fn rmsnorm_parity() {
    let mut rng = Rng::new(0x925);
    for &len in &[1usize, 3, 4, 7, 31, 32, 127, 4096] {
        let x: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
        let w: Vec<f32> = (0..len).map(|_| 0.5 + rng.unit()).collect();
        for &eps in &[1e-6f32, 1e-5, 1e-2] {
            let mut want = vec![0f32; len];
            Scalar.rmsnorm(&mut want, &x, &w, eps);
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let mut got = vec![0f32; len];
                b.rmsnorm(&mut got, &x, &w, eps);
                for i in 0..len {
                    let tol = RMSNORM_REL * want[i].abs() + RMSNORM_ABS;
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label} len={len} eps={eps} i={i}: {} vs {}",
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

/// The NEON softmax is a fixed function of the scalar `expf`: the maximum off
/// each value, the sum in four lanes then the tail, one reciprocal. This pins
/// its bits for every length around the four-vector step.
#[cfg(target_arch = "aarch64")]
#[test]
fn softmax_keeps_its_bits() {
    let mut rng = Rng::new(0x50F7);
    for len in (1usize..=72).chain([257, 2048]) {
        for range in [1.0f32, 40.0, 200.0] {
            let x: Vec<f32> = (0..len).map(|_| rng.sym(range)).collect();
            let max = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mut want: Vec<f32> = x.iter().map(|&v| compute::math::expf(v - max)).collect();
            let whole = len / 4 * 4;
            let mut lanes = [0.0f32; 4];
            for (i, &e) in want[..whole].iter().enumerate() {
                lanes[i % 4] += e;
            }
            let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            for &e in &want[whole..] {
                sum += e;
            }
            let inv = 1.0 / sum;
            want.iter_mut().for_each(|e| *e *= inv);
            let mut got = x.clone();
            // SAFETY: NEON is part of the AArch64 baseline.
            unsafe { crate::neon::softmax(&mut got) };
            for i in 0..len {
                assert_eq!(got[i].to_bits(), want[i].to_bits(), "len={len} i={i}");
            }
        }
    }
}

#[test]
fn softmax_parity() {
    let mut rng = Rng::new(0x50F7);
    for &len in &[0usize, 1, 2, 3, 4, 7, 31, 128, 1000] {
        let mut base: Vec<f32> = (0..len).map(|_| rng.sym(12.0)).collect();
        if len >= 4 {
            base[0] = 1e30;
            base[1] = -1e30;
        }
        let mut want = base.clone();
        Scalar.softmax(&mut want);
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = base.clone();
            b.softmax(&mut got);
            for i in 0..len {
                assert!(
                    (got[i] - want[i]).abs() <= SOFTMAX_ABS,
                    "{label} len={len} i={i}: {} vs {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
fn dot_parity() {
    let mut rng = Rng::new(0xD07);
    for &len in &[0usize, 1, 3, 4, 5, 15, 16, 17, 31, 4096] {
        let a: Vec<f32> = (0..len).map(|_| rng.sym(1.5)).collect();
        let b: Vec<f32> = (0..len).map(|_| rng.sym(1.5)).collect();
        let want = Scalar.dot(&a, &b);
        let abs_sum: f32 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
        for (label, bk) in feature_paths() {
            if !host_ok(&bk) {
                continue;
            }
            let got = bk.dot(&a, &b);
            let tol = DOT_REL * abs_sum + DOT_ABS;
            assert!(
                (got - want).abs() <= tol,
                "{label} len={len}: {got} vs {want} (tol {tol})"
            );
        }
    }
}

#[test]
fn axpy_parity() {
    let mut rng = Rng::new(0xA7B1);
    for &len in &[0usize, 1, 3, 4, 5, 17, 4096] {
        let x: Vec<f32> = (0..len).map(|_| rng.sym(1.5)).collect();
        let y: Vec<f32> = (0..len).map(|_| rng.sym(1.5)).collect();
        let a = rng.sym(2.0);
        let mut want = y.clone();
        Scalar.axpy(a, &x, &mut want);
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = y.clone();
            b.axpy(a, &x, &mut got);
            for i in 0..len {
                let tol = 1e-4 * ((a * x[i]).abs() + y[i].abs()) + 1e-6;
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "{label} len={len} i={i}: {} vs {} (tol {tol})",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

/// The engine splits one row over workers in pieces a multiple of 4 long: the
/// vector and the tail code differ in the last bits, so each value must meet
/// the same one as in a call over the whole row.
#[test]
fn silu_mul_in_pieces_gives_the_same_bits() {
    let mut rng = Rng::new(0x5111);
    for &len in &[5usize, 64, 1023, 1024, 1026, 4099] {
        let gate: Vec<f32> = (0..len).map(|_| rng.sym(12.0)).collect();
        let up: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut whole = gate.clone();
            b.silu_mul(&mut whole, &up);
            for piece in [4usize, 12, 128, 516] {
                let mut pieces = gate.clone();
                for (gate, up) in pieces.chunks_mut(piece).zip(up.chunks(piece)) {
                    b.silu_mul(gate, up);
                }
                let same = whole
                    .iter()
                    .zip(&pieces)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{label} len={len} piece={piece}");
            }
        }
    }
}

/// Qwen's gate relies on this: the vector kernel and its scalar tail give the
/// bits of the scalar reference, over a wide range of gates.
#[test]
fn silu_mul_bit_identical_to_scalar() {
    let mut rng = Rng::new(0x5112);
    for &len in &[1usize, 7, 4099] {
        for range in [1.0f32, 12.0, 120.0] {
            let gate: Vec<f32> = (0..len).map(|_| rng.sym(range)).collect();
            let up: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
            let mut want = gate.clone();
            Scalar.silu_mul(&mut want, &up);
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let mut got = gate.clone();
                b.silu_mul(&mut got, &up);
                for i in 0..len {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "{label} len={len} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn silu_mul_parity() {
    let mut rng = Rng::new(0x5110);
    for &len in &[0usize, 1, 3, 4, 5, 17, 1024] {
        let gate: Vec<f32> = (0..len).map(|_| rng.sym(12.0)).collect();
        let up: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
        let mut want = gate.clone();
        Scalar.silu_mul(&mut want, &up);
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = gate.clone();
            b.silu_mul(&mut got, &up);
            for i in 0..len {
                let tol = SILU_REL * want[i].abs().max(1.0);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "{label} len={len} i={i}: {} vs {} (tol {tol})",
                    got[i],
                    want[i]
                );
            }
        }
    }
    // Extreme finite inputs.
    let gate = vec![-1000.0f32, -100.0, -20.0, 0.0, 20.0, 100.0, 1000.0];
    let up = vec![1.0f32; 7];
    let mut want = gate.clone();
    Scalar.silu_mul(&mut want, &up);
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        let mut got = gate.clone();
        b.silu_mul(&mut got, &up);
        for i in 0..gate.len() {
            assert!(
                (got[i] - want[i]).abs() <= 1e-4 * want[i].abs().max(1.0),
                "{label} extreme i={i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }
}

#[test]
fn conv_silu_bit_identical_to_scalar() {
    let mut rng = Rng::new(0xC04F_5110);
    for &(channels, kernel) in &[
        (1usize, 4usize),
        (3, 4),
        (4, 4),
        (5, 4),
        (17, 4),
        (64, 4),
        (512, 4),
        (6144, 4),
        (7, 1),
        (7, 2),
        (7, 3),
    ] {
        let weights: Vec<f32> = (0..channels * kernel).map(|_| rng.sym(1.5)).collect();
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut want_state: Vec<f32> =
                (0..channels * (kernel - 1)).map(|_| rng.sym(1.0)).collect();
            let mut got_state = want_state.clone();
            for step in 0..5 {
                let x: Vec<f32> = (0..channels).map(|_| rng.sym(3.0)).collect();
                let mut want = x.clone();
                let mut got = x.clone();
                Scalar.conv_silu(&mut want, &mut want_state, &weights, channels);
                b.conv_silu(&mut got, &mut got_state, &weights, channels);
                for i in 0..channels {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "{label} channels={channels} kernel={kernel} step={step} data[{i}]: {} vs {}",
                        got[i],
                        want[i]
                    );
                }
                for i in 0..want_state.len() {
                    assert_eq!(
                        got_state[i].to_bits(),
                        want_state[i].to_bits(),
                        "{label} channels={channels} kernel={kernel} step={step} state[{i}]: {} vs {}",
                        got_state[i],
                        want_state[i]
                    );
                }
            }
        }
    }
}

/// Q8_K quantization is byte-identical across every feature path and the
/// scalar reference, including zero blocks, signed zero, ties, subnormals,
/// inf/NaN and huge finite blocks (magic-add rounding / scalar fallback).
#[test]
fn kquant_quantize_row_q8_k_bit_identical() {
    let mut rng = Rng::new(0x8C0DE);
    let mut x: Vec<f32> = (0..4 * QK_K).map(|_| rng.sym(3.0)).collect();
    // Block 0: zero with signed zeros.
    for (i, v) in x[0..QK_K].iter_mut().enumerate() {
        *v = if i % 2 == 0 { 0.0 } else { -0.0 };
    }
    // Block 1: exact ties around iscale = 1 (signed_max = -127).
    let tie_vals = [
        -127.0f32, 0.5, 1.5, 790.0f32, -0.5, -1.5, -790.0, 126.5, -126.5, 2.5, -2.5, 13.0,
    ];
    for (i, v) in x[QK_K..2 * QK_K].iter_mut().enumerate() {
        *v = match i {
            0 => -127.0,
            1 => 0.5,
            2 => 1.5,
            4 => -0.5,
            5 => -1.5,
            7 => 126.5,
            8 => -126.5,
            9 => 2.5,
            10 => -2.5,
            _ => tie_vals[i % tie_vals.len()],
        };
    }
    // Block 2: subnormals (reciprocal may overflow -> scalar fallback) and
    // huge finite values whose abs sum overflows f32 in the NEON pre-scan.
    for (i, v) in x[2 * QK_K..3 * QK_K].iter_mut().enumerate() {
        *v = match i % 4 {
            0 => 1e-42,
            1 => -3e-42,
            2 => 3.0e38,
            _ => -3.0e38,
        };
    }
    // Block 3: non-finite mix.
    for (i, v) in x[3 * QK_K..4 * QK_K].iter_mut().enumerate() {
        *v = match i % 5 {
            0 => f32::INFINITY,
            1 => f32::NEG_INFINITY,
            2 => f32::NAN,
            3 => 0.5,
            _ => -1.5,
        };
    }
    let mut want = vec![0u8; x.len() / QK_K * Q8_K_BLOCK_BYTES];
    Scalar.quantize_row_q8_k(&x, &mut want);
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        let mut got = vec![0u8; want.len()];
        b.quantize_row_q8_k(&x, &mut got);
        assert_eq!(got, want, "{label} concatenated Q8_K blocks");
    }
}

#[cfg(target_arch = "aarch64")]
fn check_k_matvec_shape(ty: GgmlType, rows: usize, cols: usize, rng: &mut Rng) {
    let data = make_weights(ty, rows, cols, rng);
    let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| rng.sym(2.0)).collect();
    let mut xq = vec![0u8; cols / QK_K * Q8_K_BLOCK_BYTES];
    Scalar.quantize_row_q8_k(&x, &mut xq);
    let act = Activation {
        f32: &x,
        q8: None,
        q8_k: Some(&xq),
    };
    let mut ranges: Vec<Range<usize>> = Vec::new();
    ranges.push(0..rows);
    if rows > 1 {
        ranges.push(1..rows);
    }
    if rows >= 5 {
        ranges.push(2..rows - 1);
        ranges.push(rows - 3..rows);
    }
    ranges.push(0..rows.min(4));
    let mut seen: Vec<(usize, usize)> = Vec::new();
    for range in ranges {
        if range.start >= range.end || seen.contains(&(range.start, range.end)) {
            continue;
        }
        seen.push((range.start, range.end));
        let mut want = vec![0f32; range.len()];
        Scalar.matvec(&w, &act, range.clone(), &mut want);
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = vec![0f32; range.len()];
            b.matvec(&w, &act, range.clone(), &mut got);
            assert_eq!(
                f32_bits(&got),
                f32_bits(&want),
                "{label} {ty:?} matvec rows={rows} cols={cols} range={range:?}"
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn check_k_matmul_tokens(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    tokens: usize,
    ranges: &[Range<usize>],
    rng: &mut Rng,
) {
    let data = make_weights(ty, rows, cols, rng);
    let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(2.0)).collect();
    check_k_matmul_tokens_bytes(ty, rows, cols, tokens, ranges, &data, &x);
}

/// Extreme K weights: every nibble/6-bit value at its maximum, all 6-bit
/// scales and mins at 63 (Q4_K/Q5_K), alternating max/min signed scales
/// (Q6_K).
#[cfg(target_arch = "aarch64")]
fn make_extreme_k_weights(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let block = k_block_bytes(ty);
    assert_eq!(cols % QK_K, 0);
    let mut v = Vec::with_capacity(rows * cols / QK_K * block);
    for _ in 0..rows * cols / QK_K {
        match ty {
            GgmlType::Q4_K | GgmlType::Q5_K => {
                v.extend_from_slice(&f16_bytes(0.01));
                v.extend_from_slice(&f16_bytes(0.01));
                let extra = compute::K_SCALE_SIZE
                    + if ty == GgmlType::Q5_K { QK_K / 8 } else { 0 }
                    + QK_K / 2;
                v.resize(v.len() + extra, 0xFF);
            }
            GgmlType::Q6_K => {
                v.resize(v.len() + QK_K / 2 + QK_K / 4, 0xFF);
                for i in 0..QK_K / 16 {
                    v.push(if i % 2 == 0 { 0x7F } else { 0x80 });
                }
                v.extend_from_slice(&f16_bytes(0.01));
            }
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
                let start = v.len();
                v.resize(start + block, 0xFF);
                let d = f16_bytes(0.01);
                set_block_scales(ty, &mut v[start..], d, d);
            }
            _ => unreachable!("K weights only"),
        }
        assert_eq!(v.len() % block, 0);
    }
    v
}

/// Extreme activations: each 16-element group is all +1 or all -1, so Q8_K
/// quantization produces only -127 and +127 entries and extreme bsums.
#[cfg(target_arch = "aarch64")]
fn make_extreme_k_activations(tokens: usize, cols: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(tokens * cols);
    for t in 0..tokens {
        for c in 0..cols {
            let group = c / 16;
            x.push(if (group + t) % 2 == 0 { 1.0 } else { -1.0 });
        }
    }
    x
}

#[cfg(target_arch = "aarch64")]
fn check_k_matmul_tokens_bytes(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    tokens: usize,
    ranges: &[Range<usize>],
    data: &[u8],
    x: &[f32],
) {
    let w = WeightMatrix::new(ty, rows, cols, data).unwrap();
    let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
    let mut xq = vec![0u8; tokens * qrow];
    for t in 0..tokens {
        Scalar.quantize_row_q8_k(
            &x[t * cols..(t + 1) * cols],
            &mut xq[t * qrow..(t + 1) * qrow],
        );
    }
    for range in ranges {
        if range.start >= range.end {
            continue;
        }
        let n = range.len();
        let mut want = vec![0f32; tokens * n];
        Scalar.matmul(&w, x, None, Some(&xq), tokens, range.clone(), &mut want);
        // The newer Q4_K / Q6_K prompt kernels, called directly so that the
        // process-wide switch is left alone.
        if std::arch::is_aarch64_feature_detected!("dotprod")
            && matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K)
        {
            let mut got = vec![f32::NAN; tokens * n];
            // SAFETY: DotProd was just detected; shapes are those above.
            unsafe {
                if ty == GgmlType::Q4_K {
                    crate::kquant_fast::matmul_q4_k(&w, &xq, tokens, range.clone(), &mut got);
                } else {
                    crate::kquant_fast::matmul_q6_k(&w, &xq, tokens, range.clone(), &mut got);
                }
            }
            assert_eq!(
                f32_bits(&got),
                f32_bits(&want),
                "fast {ty:?} matmul rows={rows} cols={cols} tokens={tokens} range={range:?}"
            );
        }
        for (label, b) in feature_paths() {
            if !host_ok(&b) {
                continue;
            }
            let mut got = vec![0f32; tokens * n];
            b.matmul(&w, x, None, Some(&xq), tokens, range.clone(), &mut got);
            assert_eq!(
                f32_bits(&got),
                f32_bits(&want),
                "{label} {ty:?} matmul rows={rows} cols={cols} tokens={tokens} range={range:?}"
            );
            // Batched matmul must equal the same backend's per-token matvec.
            let mut per_token = vec![0f32; tokens * n];
            for t in 0..tokens {
                let act = Activation {
                    f32: &x[t * cols..(t + 1) * cols],
                    q8: None,
                    q8_k: Some(&xq[t * qrow..(t + 1) * qrow]),
                };
                b.matvec(&w, &act, range.clone(), &mut per_token[t * n..(t + 1) * n]);
            }
            assert_eq!(
                f32_bits(&got),
                f32_bits(&per_token),
                "{label} {ty:?} matmul vs per-token matvec rows={rows} cols={cols} tokens={tokens} range={range:?}"
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kquant_matvec_matmul_bit_identical_to_scalar() {
    let mut rng = Rng::new(0x4B51_2021);
    for ty in [
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::TQ1_0,
    ] {
        for &(rows, cols) in &[
            (1usize, 256usize),
            (3, 256),
            (4, 256),
            (5, 256),
            (7, 1024),
            (13, 3584),
            (65, 4096),
            (5, 2048),
        ] {
            check_k_matvec_shape(ty, rows, cols, &mut rng);
        }
        // Tokens 1..=17, 33 and 64 with row tail/misaligned ranges.
        let all_tokens: Vec<usize> = (1..=17).chain([33, 63, 64, 65, 130]).collect();
        for &tokens in &all_tokens {
            check_k_matmul_tokens(
                ty,
                7,
                256,
                tokens,
                &[0..7, 1..7, 2..6, 0..4, 5..7],
                &mut rng,
            );
        }
        for &(rows, cols, tokens, ranges) in &[
            (5usize, 1024usize, 1usize, &[0..5, 1..5, 2..4][..]),
            (5, 1024, 4, &[0..5, 1..4][..]),
            (4, 2048, 16, &[0..4, 1..4][..]),
            (4, 2048, 17, &[0..4, 1..4][..]),
            (3, 4096, 4, &[0..3, 1..3][..]),
            (3, 4096, 33, &[0..3, 1..3][..]),
            (6, 256, 64, &[0..6, 1..6, 2..5][..]),
        ] {
            check_k_matmul_tokens(ty, rows, cols, tokens, ranges, &mut rng);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn kquant_matmul_extreme_bit_identical_to_scalar() {
    for ty in [
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::TQ1_0,
    ] {
        for rows in 1usize..=9 {
            for cols in [QK_K, 3 * QK_K] {
                let data = make_extreme_k_weights(ty, rows, cols);
                for tokens in (1usize..=17).chain([32, 48, 64, 84, 128]) {
                    let x = make_extreme_k_activations(tokens, cols);
                    let range = 0..rows;
                    check_k_matmul_tokens_bytes(
                        ty,
                        rows,
                        cols,
                        tokens,
                        core::slice::from_ref(&range),
                        &data,
                        &x,
                    );
                }
            }
        }
    }
}

#[test]
fn names_report_active_path() {
    let cases = [
        (features(true, false, false, false), "aarch64-neon"),
        (features(true, true, false, false), "aarch64-neon-dotprod"),
        (features(true, false, true, false), "aarch64-neon-fp16"),
        (
            features(true, true, true, false),
            "aarch64-neon-dotprod-fp16",
        ),
        // I8MM must never enable a path or change the name.
        (
            features(true, true, true, true),
            "aarch64-neon-dotprod-fp16",
        ),
    ];
    let off = Aarch64::new(CpuFeatures::default());
    if cfg!(target_arch = "aarch64") {
        assert_eq!(off.name(), "aarch64-scalar");
        for (f, want) in cases {
            assert_eq!(Aarch64::new(f).name(), want);
        }
        // dotprod without neon must not select the dotprod path.
        let bad = Aarch64::new(features(false, true, true, false));
        assert_eq!(bad.name(), "aarch64-scalar");
    } else {
        assert_eq!(off.name(), "aarch64-scalar");
        for (f, _) in cases {
            assert_eq!(Aarch64::new(f).name(), "aarch64-scalar");
        }
    }
}

#[test]
fn exp_vector_max_error_vs_scalar() {
    #[cfg(target_arch = "aarch64")]
    {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let mut max_rel = 0f32;
        let mut max_abs_small = 0f32;
        let mut worst_x = 0f32;
        let mut i = 0i32;
        // Dense sweep across the finite expf range.
        while i <= 19_270 {
            let x = -103.9f32 + i as f32 * 0.01;
            // SAFETY: NEON is detected on this AArch64 test host; `array` is
            // a local 4-lane input fully initialized with finite values.
            let out = unsafe { crate::neon::exp_test([x, x + 0.25, x - 0.25, x]) };
            let refs = [expf(x), expf(x + 0.25), expf(x - 0.25), expf(x)];
            for j in 0..4 {
                // Keep the reference in the test's sweep range.
                if refs[j] == 0.0 || !refs[j].is_finite() {
                    continue;
                }
                let abs = (out[j] - refs[j]).abs();
                let rel = abs / refs[j].abs();
                if rel > max_rel {
                    max_rel = rel;
                    worst_x = [x, x + 0.25, x - 0.25, x][j];
                }
                if refs[j].abs() <= 1.0 {
                    max_abs_small = max_abs_small.max(abs);
                }
            }
            i += 1;
        }
        // Special values behave like scalar expf.
        for &x in &[
            f32::NEG_INFINITY,
            -1000.0,
            -104.0,
            -103.97,
            88.73,
            1000.0,
            f32::INFINITY,
        ] {
            // SAFETY: as above.
            let got = unsafe { crate::neon::exp_test([x; 4]) }[0];
            let want = expf(x);
            if want.is_infinite() || want == 0.0 {
                assert_eq!(got.to_bits(), want.to_bits(), "x={x}");
            }
        }
        // SAFETY: as above.
        let nan = unsafe { crate::neon::exp_test([f32::NAN; 4]) }[0];
        assert!(nan.is_nan());
        std::eprintln!(
            "exp_ps max relative error {max_rel:e} at x={worst_x}, max abs error on [0,1] {max_abs_small:e}"
        );
        assert!(max_rel <= EXP_REL, "max rel error {max_rel}");
    }
}

#[test]
fn batched_matmul_matches_default_trait_impl() {
    let mut rng = Rng::new(0xBA7C);
    for &ty in &[GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0] {
        for &(rows, cols) in &[(1usize, 32usize), (5, 64), (4, 4096)] {
            for &tokens in &[1usize, 3, 5, 8, 16, 17] {
                let data = make_weights(ty, rows, cols, &mut rng);
                let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
                let mut x = vec![0f32; tokens * cols];
                for v in x.iter_mut() {
                    *v = rng.sym(1.5);
                }
                let mut xq = vec![0u8; tokens * cols / QK * Q8_0_BLOCK_BYTES];
                let qrow = cols / QK * Q8_0_BLOCK_BYTES;
                if cols.is_multiple_of(QK) && matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0) {
                    for t in 0..tokens {
                        backend_scalar::quantize_row_q8_0(
                            &x[t * cols..(t + 1) * cols],
                            &mut xq[t * qrow..(t + 1) * qrow],
                        );
                    }
                }
                let xq_slice = if matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0) {
                    Some(xq.as_slice())
                } else {
                    None
                };
                let ranges: Vec<Range<usize>> = vec![0..rows, 0..1, 1..rows];
                for range in ranges {
                    let rc = range.len();
                    for (label, b) in feature_paths() {
                        if !host_ok(&b) {
                            continue;
                        }
                        let default = DefaultOnly(&b);
                        let mut want = vec![0f32; tokens * rc];
                        default.matmul(&w, &x, xq_slice, None, tokens, range.clone(), &mut want);
                        let mut got = vec![0f32; tokens * rc];
                        crate::matmul(&b, &w, &x, xq_slice, None, tokens, range.clone(), &mut got);
                        for t in 0..tokens {
                            let row_sums = if matches!(ty, GgmlType::F32 | GgmlType::F16) {
                                Some(term_abs_sums(
                                    &w,
                                    &x[t * cols..(t + 1) * cols],
                                    &xq[t * qrow..(t + 1) * qrow],
                                    range.clone(),
                                ))
                            } else {
                                None
                            };
                            for i in 0..rc {
                                let idx = t * rc + i;
                                if matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0) {
                                    assert_eq!(
                                        got[idx].to_bits(),
                                        want[idx].to_bits(),
                                        "{label} {ty:?} rows={rows} cols={cols} tokens={tokens} range={range:?} t={t} i={i}: {} vs {}",
                                        got[idx],
                                        want[idx]
                                    );
                                } else {
                                    let tol =
                                        MATVEC_REL * row_sums.as_ref().unwrap()[i] + MATVEC_ABS;
                                    assert!(
                                        (got[idx] - want[idx]).abs() <= tol,
                                        "{label} {ty:?} rows={rows} cols={cols} tokens={tokens} range={range:?} t={t} i={i}: {} vs {} (tol {tol})",
                                        got[idx],
                                        want[idx]
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn attention_head_matches_default_trait_impl() {
    let mut rng = Rng::new(0xA77E);
    for &head_dim in &[1usize, 3, 4, 7, 48, 96] {
        for &kv_len in &[1usize, 2, 5, 17, 64] {
            let q: Vec<f32> = (0..head_dim).map(|_| rng.sym(1.0)).collect();
            let k: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let v: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let scale = 0.7f32;
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let default = DefaultOnly(&b);
                let mut want_scores = vec![0f32; kv_len];
                let mut want = vec![0f32; head_dim];
                default.attention_head(
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut want_scores,
                    &mut want,
                );
                let mut scores = vec![0f32; kv_len];
                let mut got = vec![0f32; head_dim];
                crate::attention_head(
                    &b,
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut scores,
                    &mut got,
                );
                for i in 0..head_dim {
                    // Attention uses documented tolerance: V accumulation is
                    // NEON FMA vs the default mul+add axpy loop.
                    let tol = 1e-5 * want[i].abs().max(1.0) + 1e-6;
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label} head_dim={head_dim} kv_len={kv_len} d={i}: {} vs {} (tol {tol})",
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

#[test]
fn attention_head_f16_matches_scalar() {
    let mut rng = Rng::new(0xF16A);
    for &head_dim in &[1usize, 3, 4, 7, 48, 96] {
        for &kv_len in &[1usize, 2, 5, 17, 64] {
            let q: Vec<f32> = (0..head_dim).map(|_| rng.sym(1.0)).collect();
            let k32: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let v32: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let k: Vec<u16> = k32.iter().map(|&x| f32_to_f16(x)).collect();
            let v: Vec<u16> = v32.iter().map(|&x| f32_to_f16(x)).collect();
            let scale = 0.7f32;
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let mut want_scores = vec![0f32; kv_len];
                let mut want = vec![0f32; head_dim];
                backend_scalar::attention_head_f16(
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut want_scores,
                    &mut want,
                );
                let mut scores = vec![0f32; kv_len];
                let mut got = vec![0f32; head_dim];
                crate::attention_head_f16(
                    &b,
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut scores,
                    &mut got,
                );
                for i in 0..head_dim {
                    let tol = 1e-5 * want[i].abs().max(1.0) + 1e-6;
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label} head_dim={head_dim} kv_len={kv_len} d={i}: {} vs {} (tol {tol})",
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

#[test]
fn attention_head_q8_matches_scalar() {
    let mut rng = Rng::new(0x08080);
    for &head_dim in &[32usize, 64, 96, 128] {
        for &kv_len in &[1usize, 2, 5, 17, 64] {
            let q: Vec<f32> = (0..head_dim).map(|_| rng.sym(1.0)).collect();
            let k32: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let v32: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
            let row_bytes = head_dim / QK * Q8_0_BLOCK_BYTES;
            let mut k = vec![0u8; kv_len * row_bytes];
            let mut v = vec![0u8; kv_len * row_bytes];
            for t in 0..kv_len {
                backend_scalar::quantize_row_q8_0(
                    &k32[t * head_dim..(t + 1) * head_dim],
                    &mut k[t * row_bytes..(t + 1) * row_bytes],
                );
                backend_scalar::quantize_row_q8_0(
                    &v32[t * head_dim..(t + 1) * head_dim],
                    &mut v[t * row_bytes..(t + 1) * row_bytes],
                );
            }
            let scale = 0.7f32;
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let mut want_scores = vec![0f32; kv_len];
                let mut want = vec![0f32; head_dim];
                backend_scalar::attention_head_q8(
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut want_scores,
                    &mut want,
                );
                let mut scores = vec![0f32; kv_len];
                let mut got = vec![0f32; head_dim];
                crate::attention_head_q8(
                    &b,
                    &q,
                    &k,
                    &v,
                    kv_len,
                    head_dim,
                    scale,
                    &mut scores,
                    &mut got,
                );
                for i in 0..head_dim {
                    let tol = 1e-5 * want[i].abs().max(1.0) + 1e-6;
                    assert!(
                        (got[i] - want[i]).abs() <= tol,
                        "{label} head_dim={head_dim} kv_len={kv_len} d={i}: {} vs {} (tol {tol})",
                        got[i],
                        want[i]
                    );
                }
            }
        }
    }
}

/// Runs one batched group of `kv_lens.len()` tokens through
/// `Backend::attention_head_batch` and asserts every score and output word is
/// bit-identical to the per-token `attention_head` kernel on the same
/// backend, with padded strides left untouched.
#[allow(clippy::too_many_arguments)]
fn check_attention_batch(
    b: &Aarch64,
    label: &str,
    rng: &mut Rng,
    head_dim: usize,
    kv_lens: &[usize],
    q_stride: usize,
    scores_stride: usize,
    out_stride: usize,
) {
    let n = kv_lens.len();
    assert!((1..=8).contains(&n));
    let max_kv = kv_lens.iter().copied().max().unwrap();
    let q_len = (n - 1) * q_stride + head_dim;
    let q: Vec<f32> = (0..q_len).map(|_| rng.sym(1.0)).collect();
    let k: Vec<f32> = (0..max_kv * head_dim).map(|_| rng.sym(1.0)).collect();
    let v: Vec<f32> = (0..max_kv * head_dim).map(|_| rng.sym(1.0)).collect();
    let scale = 0.7f32;
    let sentinel = -777.5f32;
    let mut scores = vec![sentinel; (n - 1) * scores_stride + max_kv];
    let mut out = vec![sentinel; (n - 1) * out_stride + head_dim];
    b.attention_head_batch(
        n,
        &q,
        q_stride,
        &k,
        &v,
        kv_lens,
        head_dim,
        scale,
        &mut scores,
        scores_stride,
        &mut out,
        out_stride,
    );
    for (i, &kv_len) in kv_lens.iter().enumerate() {
        let mut want_scores = vec![0f32; kv_len];
        let mut want_out = vec![0f32; head_dim];
        crate::attention_head(
            b,
            &q[i * q_stride..i * q_stride + head_dim],
            &k[..kv_len * head_dim],
            &v[..kv_len * head_dim],
            kv_len,
            head_dim,
            scale,
            &mut want_scores,
            &mut want_out,
        );
        let s_off = i * scores_stride;
        let o_off = i * out_stride;
        for d in 0..kv_len {
            let got = scores[s_off + d];
            let want = want_scores[d];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label} head_dim={head_dim} kv_lens={kv_lens:?} token={i} score {d}: {got:?} vs {want:?}"
            );
        }
        for d in 0..head_dim {
            let got = out[o_off + d];
            let want = want_out[d];
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{label} head_dim={head_dim} kv_lens={kv_lens:?} token={i} out {d}: {got:?} vs {want:?}"
            );
        }
    }
    // Padding between token rows and after the last row is untouched.
    for (i, &kv_len) in kv_lens.iter().enumerate() {
        let used_end = i * scores_stride + kv_len;
        let check_end = if i + 1 < n {
            (i + 1) * scores_stride
        } else {
            scores.len()
        };
        for (idx, &val) in scores.iter().enumerate().take(check_end).skip(used_end) {
            assert_eq!(
                val.to_bits(),
                sentinel.to_bits(),
                "{label} scores padding written at {idx}"
            );
        }
        let o_used_end = i * out_stride + head_dim;
        let o_check_end = if i + 1 < n {
            (i + 1) * out_stride
        } else {
            out.len()
        };
        for (idx, &val) in out.iter().enumerate().take(o_check_end).skip(o_used_end) {
            assert_eq!(
                val.to_bits(),
                sentinel.to_bits(),
                "{label} out padding written at {idx}"
            );
        }
    }
}

#[test]
fn attention_head_batch_bit_identical_to_per_token() {
    let paths = feature_paths();
    // The plain NEON path is exhaustive over the prescribed grid; every
    // feature path shares this kernel and is checked separately below.
    let (_label, neon) = paths
        .iter()
        .find(|(label, _)| *label == "neon")
        .expect("neon feature path");
    let mut rng = Rng::new(0xBA7C);
    let head_dims = [16usize, 32, 48, 64, 72, 128];
    // Every kv_len in 1..=130, four consecutive-token lengths per group.
    for &head_dim in &head_dims {
        for kv_len in 1..=130usize {
            let kv_lens = [kv_len, kv_len + 1, kv_len + 2, kv_len + 3];
            let scores_stride = kv_lens[3] + 5;
            check_attention_batch(
                neon,
                "neon",
                &mut rng,
                head_dim,
                &kv_lens,
                head_dim + 7,
                scores_stride,
                head_dim + 3,
            );
        }
    }
    // 1..=9 tokens grouped into batches of at most 4, like attention_forward.
    for &head_dim in &head_dims {
        for total_tokens in 1..=9usize {
            let base = 5 + head_dim % 7;
            let mut done = 0usize;
            while done < total_tokens {
                let n = (total_tokens - done).min(4);
                let kv_lens: [usize; 4] = [
                    base + done + 1,
                    base + done + 2,
                    base + done + 3,
                    base + done + 4,
                ];
                check_attention_batch(
                    neon,
                    "grouped",
                    &mut rng,
                    head_dim,
                    &kv_lens[..n],
                    head_dim + 3,
                    base + total_tokens + 4,
                    head_dim,
                );
                done += n;
            }
        }
    }
    // Two groups of four or fewer, over prefixes shorter and longer than a
    // block of K rows.
    for &head_dim in &[1usize, 7, 16, 72, 128, 256] {
        for base in [1usize, 14, 15, 16, 17, 31, 33, 100, 130] {
            for n in 5..=8usize {
                let kv_lens: [usize; 8] = core::array::from_fn(|i| base + i);
                check_attention_batch(
                    neon,
                    "two groups",
                    &mut rng,
                    head_dim,
                    &kv_lens[..n],
                    head_dim + 7,
                    base + 8 + 5,
                    head_dim + 3,
                );
            }
        }
    }
    // Equal lengths and odd head dimensions (scalar tails in dot / V).
    for &head_dim in &[1usize, 3, 5, 7, 13, 17, 33] {
        for &kv_len in &[1usize, 2, 3, 4, 5, 17, 64, 130] {
            for n in 1..=4usize {
                let kv_lens: [usize; 4] = [kv_len; 4];
                check_attention_batch(
                    neon,
                    "odd",
                    &mut rng,
                    head_dim,
                    &kv_lens[..n],
                    head_dim + 1,
                    kv_len + 2,
                    head_dim + 2,
                );
            }
        }
    }
    // Every feature path (scalar fallback and all NEON feature sets).
    for (label, b) in &paths {
        if !host_ok(b) {
            continue;
        }
        for &head_dim in &[16usize, 33, 64, 72, 128] {
            for &kv_len in &[1usize, 3, 17, 129] {
                let kv_lens = [kv_len, kv_len + 1, kv_len + 2, kv_len + 3];
                check_attention_batch(
                    b,
                    label,
                    &mut rng,
                    head_dim,
                    &kv_lens,
                    head_dim + 5,
                    kv_len + 8,
                    head_dim + 1,
                );
                let kv_lens: [usize; 8] = core::array::from_fn(|i| kv_len + i);
                for n in 5..=8usize {
                    check_attention_batch(
                        b,
                        label,
                        &mut rng,
                        head_dim,
                        &kv_lens[..n],
                        head_dim + 5,
                        kv_len + 12,
                        head_dim + 1,
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn delta_net_step_row_blocks_match_single_rows_bit_for_bit() {
    for s in [1usize, 3, 4, 5, 7, 8, 20, 35, 128, 131] {
        let mut rng = Rng::new(0xB10C + s as u64);
        let mut state: Vec<f32> = (0..s * s).map(|_| rng.sym(0.2)).collect();
        let mut want_state = state.clone();
        let (mut delta, mut out) = (vec![0.0f32; s], vec![0.0f32; s]);
        let (mut want_delta, mut want_out) = (delta.clone(), out.clone());
        for step in 0..4 {
            let q: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
            let k: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
            let v: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
            let (beta, gate) = (0.25 + 0.1 * step as f32, -0.2 - 0.05 * step as f32);
            // SAFETY: NEON is part of the AArch64 baseline; lengths are s, s*s.
            unsafe {
                crate::neon::delta_net_step::<true>(
                    &mut state, &q, &k, &v, beta, gate, &mut delta, &mut out,
                );
                crate::neon::delta_net_step_by_row(
                    &mut want_state,
                    &q,
                    &k,
                    &v,
                    beta,
                    gate,
                    &mut want_delta,
                    &mut want_out,
                );
            }
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&state), bits(&want_state), "s={s} step={step} state");
            assert_eq!(bits(&delta), bits(&want_delta), "s={s} step={step} delta");
            assert_eq!(bits(&out), bits(&want_out), "s={s} step={step} out");
        }
    }
}

#[test]
fn delta_net_step_matches_scalar() {
    // Qwen3.5 state_size 128 (multiple of 16) plus tail cases, in rows that
    // do not fill a block of four and values that do not fill a vector.
    for &s in &[128usize, 35, 10, 7, 1] {
        for (name, backend) in feature_paths() {
            if !host_ok(&backend) {
                continue;
            }
            let mut rng = Rng::new(0xD317 + s as u64);
            let mut state_scalar: Vec<f32> = (0..s * s).map(|_| rng.sym(0.2)).collect();
            let mut state_neon = state_scalar.clone();
            let mut delta_ref = vec![0.0f32; s];
            let mut delta_got = vec![0.0f32; s];
            let mut out_ref = vec![0.0f32; s];
            let mut out_got = vec![0.0f32; s];
            let mut max_state_diff = 0.0f32;
            let mut max_out_diff = 0.0f32;
            for step in 0..3 {
                let q: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
                let k: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
                let v: Vec<f32> = (0..s).map(|_| rng.sym(0.5)).collect();
                let beta = 0.25 + 0.1 * step as f32;
                let gate = -0.2 - 0.05 * step as f32;
                Scalar.delta_net_step(
                    &mut state_scalar,
                    &q,
                    &k,
                    &v,
                    beta,
                    gate,
                    &mut delta_ref,
                    &mut out_ref,
                );
                backend.delta_net_step(
                    &mut state_neon,
                    &q,
                    &k,
                    &v,
                    beta,
                    gate,
                    &mut delta_got,
                    &mut out_got,
                );
                for (i, (&a, &b)) in state_scalar.iter().zip(&state_neon).enumerate() {
                    let diff = (a - b).abs();
                    max_state_diff = max_state_diff.max(diff);
                    assert!(
                        diff <= 1e-4 * a.abs().max(1.0) + 1e-6,
                        "{name} s={s} step={step} state[{i}]: scalar={a} got={b} diff={diff}"
                    );
                }
                for (i, (&a, &b)) in out_ref.iter().zip(&out_got).enumerate() {
                    let diff = (a - b).abs();
                    max_out_diff = max_out_diff.max(diff);
                    assert!(
                        diff <= 1e-4 * a.abs().max(1.0) + 1e-6,
                        "{name} s={s} step={step} out[{i}]: scalar={a} got={b} diff={diff}"
                    );
                }
                for (i, (&a, &b)) in delta_ref.iter().zip(&delta_got).enumerate() {
                    let diff = (a - b).abs();
                    assert!(
                        diff <= 1e-4 * a.abs().max(1.0) + 1e-6,
                        "{name} s={s} step={step} delta[{i}]: scalar={a} got={b} diff={diff}"
                    );
                }
            }
            std::println!(
                "delta_net_step {name} s={s}: max state diff {max_state_diff:.3e}, max out diff {max_out_diff:.3e}"
            );
        }
    }
}

/// Q4_0x4 (interleaved) kernels are bit-identical to the Q4_0 kernels and to
/// the scalar gather path, for matvec and matmul, any row count (tails of
/// 1-3 rows), unaligned row ranges (worker splits) and token counts.
#[test]
fn q4_0x4_bit_identical_to_q4_0() {
    let neon = Aarch64::new(features(true, true, true, false));
    let mut rng = Rng::new(0x4A4A);
    for &(rows, cols) in &[(4usize, 32usize), (7, 64), (13, 96), (64, 256), (37, 1024)] {
        let orig = make_weights(GgmlType::Q4_0, rows, cols, &mut rng);
        let mut packed = orig.clone();
        let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
        assert!(compute::repack_q4_0x4(
            &mut packed,
            rows,
            cols,
            0..rows / 4,
            &mut scratch
        ));
        let wq = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &orig).unwrap();
        let wx = WeightMatrix::new(GgmlType::Q4_0x4, rows, cols, &packed).unwrap();
        for tokens in [1usize, 3, 17] {
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.0)).collect();
            let qrow = cols / QK * Q8_0_BLOCK_BYTES;
            let mut xq = vec![0u8; tokens * qrow];
            for t in 0..tokens {
                backend_scalar::quantize_row_q8_0(
                    &x[t * cols..(t + 1) * cols],
                    &mut xq[t * qrow..(t + 1) * qrow],
                );
            }
            for range in [0..rows, 1..rows, 2..rows.min(6), rows / 2..rows] {
                let n = range.len();
                let mut a = vec![0f32; tokens * n];
                let mut b = vec![0f32; tokens * n];
                let mut c = vec![0f32; tokens * n];
                neon.matmul(&wq, &x, Some(&xq), None, tokens, range.clone(), &mut a);
                neon.matmul(&wx, &x, Some(&xq), None, tokens, range.clone(), &mut b);
                backend_scalar::Scalar.matmul(
                    &wx,
                    &x,
                    Some(&xq),
                    None,
                    tokens,
                    range.clone(),
                    &mut c,
                );
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&a),
                    bits(&b),
                    "{rows}x{cols} t{tokens} {range:?} neon q4_0 vs q4_0x4"
                );
                assert_eq!(
                    bits(&a),
                    bits(&c),
                    "{rows}x{cols} t{tokens} {range:?} neon vs scalar q4_0x4"
                );
            }
        }
    }
}

/// The same for `Q4_0r4`, the layout for chips without DotProd: every row
/// count, row range, token count and length its loop treats differently.
#[test]
fn q4_0r4_bit_identical_to_q4_0() {
    let neon = Aarch64::new(features(true, false, false, false));
    let mut rng = Rng::new(0x4B4B);
    for (rows, cols) in [
        (4usize, 32usize),
        (7, 64),
        (13, 128),
        (9, 160),
        (12, 192),
        (37, 1024),
        (8, 32 * 513),
        (8, 32 * 518),
    ] {
        let orig = make_weights(GgmlType::Q4_0, rows, cols, &mut rng);
        let mut packed = orig.clone();
        let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
        let groups = 0..rows / 4;
        assert!(compute::repack_q4_0r4(
            &mut packed,
            rows,
            cols,
            groups,
            &mut scratch
        ));
        let wq = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &orig).unwrap();
        let wr = WeightMatrix::new(GgmlType::Q4_0r4, rows, cols, &packed).unwrap();
        for r in 0..rows {
            for b in 0..cols / QK {
                assert_eq!(wq.q4_0_block(r, b), wr.q4_0_block(r, b));
            }
        }
        for tokens in [1usize, 3, 37] {
            let mut x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.0)).collect();
            // The largest products: every activation of a block at an end.
            for (i, v) in x.iter_mut().take(32).enumerate() {
                *v = if i < 16 { -1.0 } else { 1.0 };
            }
            let qrow = cols / QK * Q8_0_BLOCK_BYTES;
            let mut xq = vec![0u8; tokens * qrow];
            for (x, q) in x.chunks_exact(cols).zip(xq.chunks_exact_mut(qrow)) {
                backend_scalar::quantize_row_q8_0(x, q);
            }
            for range in [0..rows, 1..rows, 2..rows.min(6), rows / 2..rows] {
                let run = |be: &dyn Fn(&mut [f32])| {
                    let mut out = vec![0f32; tokens * range.len()];
                    be(&mut out);
                    out.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
                };
                let r = || range.clone();
                let a = run(&|o| neon.matmul(&wq, &x, Some(&xq), None, tokens, r(), o));
                let b = run(&|o| neon.matmul(&wr, &x, Some(&xq), None, tokens, r(), o));
                let c = run(&|o| {
                    backend_scalar::Scalar.matmul(&wr, &x, Some(&xq), None, tokens, r(), o)
                });
                assert!(a == b, "{rows}x{cols} t{tokens} {range:?} q4_0 vs q4_0r4");
                assert!(a == c, "{rows}x{cols} t{tokens} {range:?} scalar vs q4_0r4");
            }
        }
    }
}

/// G2 differential gate: the register-blocked Q4_0x4 GEMM must be
/// bit-identical to the legacy per-token kernel, the plain Q4_0 kernel,
/// scalar Q4_0x4 and the no-DotProd fallback for every token count, aligned
/// and unaligned row range, row tail and column width tested.
#[test]
fn q4_0x4_gemm_bit_identical_to_legacy_q4_0_and_scalar() {
    let neon = Aarch64::new(features(true, true, true, false));
    let no_dot = Aarch64::new(features(true, false, true, false));
    let mut rng = Rng::new(0x6E45);
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for &(rows, cols) in &[(4usize, 32usize), (7, 64), (13, 96), (64, 256), (37, 1024)] {
        let orig = make_weights(GgmlType::Q4_0, rows, cols, &mut rng);
        let mut packed = orig.clone();
        let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
        assert!(compute::repack_q4_0x4(
            &mut packed,
            rows,
            cols,
            0..rows / 4,
            &mut scratch
        ));
        let wq = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &orig).unwrap();
        let wx = WeightMatrix::new(GgmlType::Q4_0x4, rows, cols, &packed).unwrap();
        for tokens in [1usize, 2, 3, 4, 5, 7, 8, 15, 16, 17, 33] {
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.0)).collect();
            let qrow = cols / QK * Q8_0_BLOCK_BYTES;
            let mut xq = vec![0u8; tokens * qrow];
            for t in 0..tokens {
                backend_scalar::quantize_row_q8_0(
                    &x[t * cols..(t + 1) * cols],
                    &mut xq[t * qrow..(t + 1) * qrow],
                );
            }
            for range in [0..rows, 1..rows, 2..rows.min(6), rows / 2..rows] {
                let n = range.len();
                let mut plain = vec![0f32; tokens * n];
                let mut new = vec![0f32; tokens * n];
                let mut scalar = vec![0f32; tokens * n];
                let mut nodot = vec![0f32; tokens * n];
                neon.matmul(&wq, &x, Some(&xq), None, tokens, range.clone(), &mut plain);
                neon.matmul(&wx, &x, Some(&xq), None, tokens, range.clone(), &mut new);
                backend_scalar::Scalar.matmul(
                    &wx,
                    &x,
                    Some(&xq),
                    None,
                    tokens,
                    range.clone(),
                    &mut scalar,
                );
                no_dot.matmul(&wx, &x, Some(&xq), None, tokens, range.clone(), &mut nodot);
                assert_eq!(
                    bits(&new),
                    bits(&plain),
                    "{rows}x{cols} t{tokens} {range:?} new vs plain q4_0"
                );
                assert_eq!(
                    bits(&new),
                    bits(&scalar),
                    "{rows}x{cols} t{tokens} {range:?} new vs scalar q4_0x4"
                );
                assert_eq!(
                    bits(&new),
                    bits(&nodot),
                    "{rows}x{cols} t{tokens} {range:?} new vs no-dotprod fallback"
                );
                #[cfg(target_arch = "aarch64")]
                {
                    use crate::neon::matmul_q4_0x4_sdot_legacy;
                    let mut legacy = vec![0f32; tokens * n];
                    // SAFETY: the dotprod features are requested; shapes match
                    // the validated slices above and `legacy` has tokens*n.
                    unsafe {
                        matmul_q4_0x4_sdot_legacy(&wx, &xq, tokens, range.clone(), &mut legacy)
                    };
                    assert_eq!(
                        bits(&new),
                        bits(&legacy),
                        "{rows}x{cols} t{tokens} {range:?} new vs legacy q4_0x4"
                    );
                }
            }
        }
    }
}

/// G4: Q8_0x4 (interleaved) matvec and register-blocked GEMM kernels are
/// bit-identical to the plain Q8_0 kernels, scalar Q8_0x4 gather and the
/// no-DotProd fallback for every token count, aligned/unaligned row range,
/// odd row tail and column width tested.
#[test]
fn q8_0x4_bit_identical_to_q8_0() {
    let neon = Aarch64::new(features(true, true, true, false));
    let no_dot = Aarch64::new(features(true, false, true, false));
    let mut rng = Rng::new(0x8A8A);
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for &(rows, cols) in &[(4usize, 32usize), (7, 64), (13, 96), (64, 256), (37, 1024)] {
        let orig = make_weights(GgmlType::Q8_0, rows, cols, &mut rng);
        let mut packed = orig.clone();
        let mut scratch = vec![0u8; compute::q8_0x4_scratch_bytes(cols).unwrap()];
        assert!(compute::repack_q8_0x4(
            &mut packed,
            rows,
            cols,
            0..rows / 4,
            &mut scratch
        ));
        assert_eq!(orig.len(), packed.len());
        let wq = WeightMatrix::new(GgmlType::Q8_0, rows, cols, &orig).unwrap();
        let wx = WeightMatrix::new(GgmlType::Q8_0x4, rows, cols, &packed).unwrap();
        for tokens in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33] {
            let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.0)).collect();
            let qrow = cols / QK * Q8_0_BLOCK_BYTES;
            let mut xq = vec![0u8; tokens * qrow];
            for t in 0..tokens {
                backend_scalar::quantize_row_q8_0(
                    &x[t * cols..(t + 1) * cols],
                    &mut xq[t * qrow..(t + 1) * qrow],
                );
            }
            for range in [0..rows, 1..rows, 2..rows.min(6), rows / 2..rows] {
                let n = range.len();
                let mut plain = vec![0f32; tokens * n];
                let mut new = vec![0f32; tokens * n];
                let mut scalar = vec![0f32; tokens * n];
                let mut nodot = vec![0f32; tokens * n];
                neon.matmul(&wq, &x, Some(&xq), None, tokens, range.clone(), &mut plain);
                neon.matmul(&wx, &x, Some(&xq), None, tokens, range.clone(), &mut new);
                backend_scalar::Scalar.matmul(
                    &wx,
                    &x,
                    Some(&xq),
                    None,
                    tokens,
                    range.clone(),
                    &mut scalar,
                );
                no_dot.matmul(&wx, &x, Some(&xq), None, tokens, range.clone(), &mut nodot);
                assert_eq!(
                    bits(&new),
                    bits(&plain),
                    "{rows}x{cols} t{tokens} {range:?} new vs plain q8_0"
                );
                assert_eq!(
                    bits(&new),
                    bits(&scalar),
                    "{rows}x{cols} t{tokens} {range:?} new vs scalar q8_0x4"
                );
                assert_eq!(
                    bits(&new),
                    bits(&nodot),
                    "{rows}x{cols} t{tokens} {range:?} new vs no-dotprod fallback"
                );
            }
        }
    }
}

/// P231-Lb-3: a token count whose length products wrap to zero must be
/// rejected before any kernel runs, in release builds too.
#[test]
fn matmul_rejects_wrapping_lengths() {
    let (rows, cols) = (4usize, QK);
    let data = vec![0u8; rows * Q8_0_BLOCK_BYTES];
    let w = WeightMatrix::new(GgmlType::Q8_0, rows, cols, &data).unwrap();
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut out: [f32; 0] = [];
            b.matmul(&w, &[], Some(&[]), None, 1usize << 63, 0..rows, &mut out);
        }));
        let msg = match r {
            Ok(()) => panic!("{label}: wrapping token count was accepted"),
            Err(e) => e
                .downcast_ref::<std::string::String>()
                .cloned()
                .or_else(|| {
                    e.downcast_ref::<&str>()
                        .map(|s| std::string::String::from(*s))
                })
                .unwrap_or_default(),
        };
        // The guard's own message: an incidental overflow panic in a debug
        // build (the pre-fix behaviour) does not satisfy this test.
        assert!(
            msg.contains("matmul: length overflows usize"),
            "{label}: rejected for the wrong reason: {msg}"
        );
    }
}

/// Every `TQ1_0` kernel variant, with and without `SDOT`, against the scalar
/// reference: all 256 packed byte values, extreme and random blocks, row and
/// token remainders, and more tokens than one tile.
#[cfg(target_arch = "aarch64")]
#[test]
fn tq1_every_kernel_variant_bit_identical_to_scalar() {
    use crate::ternary::{matmul_tq1_0_with, Tq1Kernel};
    use compute::TQ1_0_BLOCK_BYTES;

    let dotprod_here = std::arch::is_aarch64_feature_detected!("dotprod");
    let mut rng = Rng::new(0x7121_0000);
    let check = |rows: usize, cols: usize, tokens: usize, w: &[u8], xq: &[u8]| {
        let m = WeightMatrix::new(GgmlType::TQ1_0, rows, cols, w).unwrap();
        let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
        let rb = cols / QK_K * TQ1_0_BLOCK_BYTES;
        let range = usize::from(rows > 2)..rows;
        let mut want = Vec::new();
        for t in 0..tokens {
            for r in range.clone() {
                let x = &xq[t * qrow..(t + 1) * qrow];
                want.push(backend_scalar::dot_row_tq1_0(&w[r * rb..(r + 1) * rb], x).to_bits());
            }
        }
        for dotprod in [false, true] {
            if dotprod && !dotprod_here {
                continue;
            }
            // The kernel choice by token count, which splits some counts.
            let mut out = vec![f32::NAN; want.len()];
            // SAFETY: as for the single kernels below.
            unsafe {
                crate::ternary::matmul_tq1_0(dotprod, &m, xq, tokens, range.clone(), &mut out);
            }
            assert_eq!(
                f32_bits(&out),
                want,
                "dispatch dotprod={dotprod} tokens={tokens}"
            );
            for kernel in [Tq1Kernel::Inter2, Tq1Kernel::Tiled4x4] {
                let mut out = vec![f32::NAN; want.len()];
                // SAFETY: NEON is baseline here, dotprod was detected, and
                // the shapes are those the matrix and slices were built for.
                unsafe {
                    matmul_tq1_0_with(kernel, dotprod, &m, xq, tokens, range.clone(), &mut out);
                }
                assert_eq!(
                    f32_bits(&out),
                    want,
                    "{kernel:?} dotprod={dotprod} {rows}x{cols} tokens={tokens}"
                );
            }
        }
    };
    let activations = |tokens: usize, cols: usize, fill: Option<u8>, rng: &mut Rng| {
        let mut x = vec![0u8; tokens * cols / QK_K * Q8_K_BLOCK_BYTES];
        for block in x.chunks_exact_mut(Q8_K_BLOCK_BYTES) {
            block[..4].copy_from_slice(&(0.001 + rng.unit()).to_le_bytes());
            for v in &mut block[4..4 + QK_K] {
                *v = fill.unwrap_or(rng.next_u64() as u8);
            }
        }
        x
    };

    // Each row one repeated byte value, so every value meets every position.
    let cols = 2 * QK_K;
    let mut every_byte = Vec::new();
    for b in 0..=255u8 {
        for _ in 0..cols / QK_K {
            every_byte.extend_from_slice(&[b; 52]);
            every_byte.extend_from_slice(&0x3c00u16.to_le_bytes());
        }
    }
    for fill in [Some(0x80), Some(0x7f), None] {
        for tokens in [1, 4, 5] {
            let x = activations(tokens, cols, fill, &mut rng);
            check(256, cols, tokens, &every_byte, &x);
        }
    }
    for (rows, cols) in [
        (1usize, 256usize),
        (3, 512),
        (4, 1024),
        (9, 1280),
        (6, 5120),
    ] {
        let mut w = vec![0u8; rows * cols / QK_K * TQ1_0_BLOCK_BYTES];
        for block in w.chunks_exact_mut(TQ1_0_BLOCK_BYTES) {
            for b in &mut block[..52] {
                *b = rng.next_u64() as u8;
            }
            block[52..].copy_from_slice(&f16_bytes(0.001 + rng.unit()));
        }
        for tokens in (1usize..=17).chain([31, 32, 33, 34, 36, 37, 65, 128]) {
            for fill in [Some(0x80), None] {
                let x = activations(tokens, cols, fill, &mut rng);
                check(rows, cols, tokens, &w, &x);
            }
        }
    }
}

/// Prompt batches that leave one to three tokens after the groups of four, on
/// matrices with rows left over after the groups of four rows.
#[cfg(target_arch = "aarch64")]
#[test]
fn kquant_matmul_token_and_row_tails_bit_identical() {
    let mut rng = Rng::new(0x7A11);
    for ty in [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K] {
        for tokens in [1usize, 2, 3, 5, 6, 7, 17, 18, 19, 67] {
            for rows in [1usize, 3, 4, 7, 9] {
                let all = 0..rows;
                let ranges = [all, rows / 2..rows];
                check_k_matmul_tokens(ty, rows, 3 * QK_K, tokens, &ranges, &mut rng);
            }
        }
    }
}

/// The interleaved `Q4_Kx4` / `Q6_Kx4` GEMM and GEMV against the scalar
/// reference on the plain layout: tail rows, partly covered groups, every
/// token remainder, extreme values.
#[cfg(target_arch = "aarch64")]
#[test]
fn kx4_bit_identical_to_scalar() {
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    let mut rng = Rng::new(0x4B34);
    for (ty, x4) in [
        (GgmlType::Q4_K, GgmlType::Q4_Kx4),
        (GgmlType::Q6_K, GgmlType::Q6_Kx4),
    ] {
        for (rows, cols) in [(1usize, 256usize), (4, 256), (7, 768), (13, 1024)] {
            for extreme in [false, true] {
                let plain = if extreme {
                    make_extreme_k_weights(ty, rows, cols)
                } else {
                    make_weights(ty, rows, cols, &mut rng)
                };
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
                let pw = WeightMatrix::new(ty, rows, cols, &plain).unwrap();
                let w = WeightMatrix::new(x4, rows, cols, &packed).unwrap();
                let qrow = cols / QK_K * Q8_K_BLOCK_BYTES;
                for tokens in [1usize, 2, 3, 4, 7, 64, 67] {
                    let x: Vec<f32> = if extreme {
                        make_extreme_k_activations(tokens, cols)
                    } else {
                        (0..tokens * cols).map(|_| rng.sym(2.0)).collect()
                    };
                    let mut xq = vec![0u8; tokens * qrow];
                    for (xr, qr) in x.chunks(cols).zip(xq.chunks_mut(qrow)) {
                        Scalar.quantize_row_q8_k(xr, qr);
                    }
                    for range in [0..rows, rows / 3..rows, 0..rows - rows / 3, 1..2.min(rows)] {
                        if range.is_empty() {
                            continue;
                        }
                        let n = range.len();
                        let mut want = vec![0f32; tokens * n];
                        let r = range.clone();
                        Scalar.matmul(&pw, &x, None, Some(&xq), tokens, r, &mut want);
                        let label = std::format!("{x4:?} {rows}x{cols} t={tokens} {range:?}");
                        let mut got = vec![f32::NAN; tokens * n];
                        let r = range.clone();
                        Scalar.matmul(&w, &x, None, Some(&xq), tokens, r, &mut got);
                        assert_eq!(f32_bits(&got), f32_bits(&want), "scalar {label}");
                        if !dotprod {
                            continue;
                        }
                        let q4 = x4 == GgmlType::Q4_Kx4;
                        got.fill(f32::NAN);
                        // SAFETY: DotProd was detected; shapes are those above.
                        unsafe {
                            let f = if q4 {
                                crate::kquant_fast::matmul_q4_kx4
                            } else {
                                crate::kquant_fast::matmul_q6_kx4
                            };
                            f(&w, &xq, tokens, range.clone(), &mut got);
                        }
                        assert_eq!(f32_bits(&got), f32_bits(&want), "gemm {label}");
                        got.fill(f32::NAN);
                        for (t, o) in got.chunks_mut(n).enumerate() {
                            let q = &xq[t * qrow..(t + 1) * qrow];
                            // SAFETY: as above, one token.
                            unsafe {
                                if q4 {
                                    crate::kquant_fast::matvec_q4_kx4(&w, q, range.clone(), o);
                                } else {
                                    crate::kquant_fast::matvec_q6_kx4(&w, q, range.clone(), o);
                                }
                            }
                        }
                        assert_eq!(f32_bits(&got), f32_bits(&want), "gemv {label}");
                    }
                }
            }
        }
    }
}

/// The interleaved-activation `Q4_0x4` / `Q8_0x4` GEMMs against the scalar
/// reference on the plain layout: token remainders, partly covered groups,
/// tail rows and the widest row the buffer holds.
#[cfg(target_arch = "aarch64")]
#[test]
fn x4_interleaved_bit_identical_to_scalar() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let mut rng = Rng::new(0x0404);
    for ty in [GgmlType::Q4_0, GgmlType::Q8_0] {
        for (rows, cols) in [(1usize, 32usize), (4, 64), (9, 96), (13, 320), (8, 4096)] {
            let plain = make_weights(ty, rows, cols, &mut rng);
            let mut packed = plain.clone();
            let mut scratch = vec![0u8; 4 * ty.row_bytes(cols).unwrap()];
            let (x4, ok) = if ty == GgmlType::Q4_0 {
                let ok = compute::repack_q4_0x4(&mut packed, rows, cols, 0..rows / 4, &mut scratch);
                (GgmlType::Q4_0x4, ok)
            } else {
                let ok = compute::repack_q8_0x4(&mut packed, rows, cols, 0..rows / 4, &mut scratch);
                (GgmlType::Q8_0x4, ok)
            };
            assert!(ok);
            let want_w = WeightMatrix::new(ty, rows, cols, &plain).unwrap();
            let w = WeightMatrix::new(x4, rows, cols, &packed).unwrap();
            for tokens in [1usize, 2, 3, 4, 5, 6, 7, 8, 16, 17, 18, 32, 39, 48, 64, 67] {
                let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(2.0)).collect();
                let qrow = cols / QK * Q8_0_BLOCK_BYTES;
                let mut xq = vec![0u8; tokens * qrow];
                for (xr, qr) in x.chunks(cols).zip(xq.chunks_mut(qrow)) {
                    Scalar.quantize_row_q8_0(xr, qr);
                }
                for range in [0..rows, rows / 3..rows, 0..rows - rows / 3, 1..2.min(rows)] {
                    if range.is_empty() {
                        continue;
                    }
                    let n = range.len();
                    let mut want = vec![0f32; tokens * n];
                    let r = range.clone();
                    Scalar.matmul(&want_w, &x, Some(&xq), None, tokens, r, &mut want);
                    let mut got = vec![f32::NAN; tokens * n];
                    // SAFETY: DotProd was detected; shapes are those above.
                    unsafe {
                        let f = if x4 == GgmlType::Q4_0x4 {
                            crate::x4_il::matmul_q4_0x4
                        } else {
                            crate::x4_il::matmul_q8_0x4
                        };
                        f(&w, &xq, tokens, range.clone(), &mut got);
                    }
                    assert_eq!(
                        f32_bits(&got),
                        f32_bits(&want),
                        "{x4:?} {rows}x{cols} t={tokens} {range:?}"
                    );
                    got.fill(f32::NAN);
                    // SAFETY: as above; the 8-token tile kernels.
                    unsafe {
                        let f = if x4 == GgmlType::Q4_0x4 {
                            crate::neon::matmul_q4_0x4_sdot
                        } else {
                            crate::neon::matmul_q8_0x4_sdot
                        };
                        f(&w, &xq, tokens, range.clone(), &mut got);
                    }
                    assert_eq!(f32_bits(&got), f32_bits(&want), "tile {x4:?} {range:?}");
                }
            }
        }
    }
}

/// Every `f32` as a gate, so also the two that must take the divide inside
/// `exp` and all their neighbours. Run with `--release -- --ignored`.
#[test]
#[ignore = "exhaustive: all 2^32 gates"]
fn silu_mul_matches_scalar_for_every_gate() {
    let mut gate = std::vec![0f32; 1 << 16];
    let up = std::vec![1.0f32; 1 << 16];
    for (label, b) in feature_paths() {
        if !host_ok(&b) {
            continue;
        }
        for high in 0..1u32 << 16 {
            for (low, g) in gate.iter_mut().enumerate() {
                *g = f32::from_bits(high << 16 | low as u32);
            }
            let mut want = gate.clone();
            Scalar.silu_mul(&mut want, &up);
            let mut got = gate.clone();
            b.silu_mul(&mut got, &up);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                    "{label} gate={:08x}",
                    gate[i].to_bits()
                );
            }
        }
    }
}

/// The gates that must take the divide inside `exp`, among ordinary ones.
#[test]
fn silu_mul_matches_scalar_at_the_rounding_exceptions() {
    for bits in [0xC115_B844u32, 0xC12B_E687] {
        for at in [0usize, 5, 15, 16] {
            let mut gate: Vec<f32> = (0..40).map(|i| i as f32 * 0.3 - 6.0).collect();
            gate[at] = f32::from_bits(bits);
            let up = std::vec![1.0f32; gate.len()];
            let mut want = gate.clone();
            Scalar.silu_mul(&mut want, &up);
            for (label, b) in feature_paths() {
                if !host_ok(&b) {
                    continue;
                }
                let mut got = gate.clone();
                b.silu_mul(&mut got, &up);
                assert_eq!(got[at].to_bits(), want[at].to_bits(), "{label} at={at}");
            }
        }
    }
}
