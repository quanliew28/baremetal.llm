//! Host micro-benchmarks for `backend-aarch64` versus `backend-scalar`.
//!
//! Run with:
//!
//! ```text
//! cargo run --release -p backend-aarch64 --example kbench
//! ```
//!
//! Evidence level: **HostDevelopment** only (the developer Mac or any other
//! hosted machine); these numbers are not device measurements. Each
//! optimized path is constructed explicitly from `CpuFeatures` so its
//! speedup can be checked independently; a path whose hardware feature is
//! absent on this host is skipped. `GB/s` counts the bytes touched per call
//! (weights + activations for matvec, read+write for vector kernels) and
//! `GFLOP/s` uses the operation counts listed in `docs/kernels.md`.

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::f16::f32_to_f16;
use compute::{
    Activation, Backend, GgmlType, WeightMatrix, Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES,
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK,
    QK_K,
};
use platform_api::CpuFeatures;
use std::hint::black_box;
use std::time::Instant;
use std::vec;
use std::vec::Vec;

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
    fn sym(&mut self, amp: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        (u * 2.0 - 1.0) * amp
    }
    fn byte(&mut self) -> u8 {
        (self.next_u64() >> 32) as u8
    }
}

fn measure<F: FnMut()>(mut f: F) -> f64 {
    f();
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        let secs = t.elapsed().as_secs_f64();
        if secs >= 0.04 || iters >= (1 << 20) {
            break;
        }
        let target = (0.04 / secs.max(1e-9)).ceil() as u64;
        iters = target.max(iters.saturating_mul(2)).min(1 << 20);
    }
    // Best of five batches reduces OS scheduling/frequency noise.
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        let secs = t.elapsed().as_secs_f64();
        best = best.min(secs);
    }
    best * 1e9 / iters as f64
}

fn print_row(kernel: &str, path: &str, ns: f64, bytes: f64, flops: f64, base_ns: f64) {
    let gbs = bytes / ns;
    let gflops = flops / ns;
    let speedup = if base_ns > 0.0 { base_ns / ns } else { 0.0 };
    println!("{kernel:<30} {path:<24} {ns:>10.1} {gbs:>9.2} {gflops:>10.2} {speedup:>8.2}x");
}

struct MatvecCase {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    x: Vec<f32>,
    xq: Vec<u8>,
    xq_k: Vec<u8>,
}

impl MatvecCase {
    fn new(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let data = match ty {
            GgmlType::F32 => {
                let mut v = Vec::with_capacity(rows * cols * 4);
                for _ in 0..rows * cols {
                    v.extend_from_slice(&rng.sym(1.0).to_le_bytes());
                }
                v
            }
            GgmlType::F16 => {
                let mut v = Vec::with_capacity(rows * cols * 2);
                for _ in 0..rows * cols {
                    v.extend_from_slice(&f32_to_f16(rng.sym(1.0)).to_le_bytes());
                }
                v
            }
            GgmlType::Q8_0 => {
                let mut v = Vec::with_capacity(rows * cols / QK * Q8_0_BLOCK_BYTES);
                for _ in 0..rows {
                    for b in 0..cols / QK {
                        let s = 0.001 + (rng.byte() as f32) * 1e-4 + (b as f32) * 1e-6;
                        v.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                        for _ in 0..QK {
                            v.push(rng.byte());
                        }
                    }
                }
                v
            }
            GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4 => {
                panic!("the interleaved K layouts are not benchmarked here")
            }
            GgmlType::Q4_0x4 => {
                // Same weights as the Q4_0 case of this seed, repacked.
                let mut v = Self::new(GgmlType::Q4_0, rows, cols, seed).data;
                let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
                assert!(compute::repack_q4_0x4(
                    &mut v,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                v
            }
            GgmlType::Q4_0r4 => {
                // Same weights as the Q4_0 case of this seed, repacked.
                let mut v = Self::new(GgmlType::Q4_0, rows, cols, seed).data;
                let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
                assert!(compute::repack_q4_0r4(
                    &mut v,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                v
            }
            GgmlType::Q8_0x4 => {
                // Same weights as the Q8_0 case of this seed, repacked.
                let mut v = Self::new(GgmlType::Q8_0, rows, cols, seed).data;
                let mut scratch = vec![0u8; compute::q8_0x4_scratch_bytes(cols).unwrap()];
                assert!(compute::repack_q8_0x4(
                    &mut v,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                v
            }
            GgmlType::Q4_1 => {
                let mut v = Vec::with_capacity(rows * cols / QK * Q4_1_BLOCK_BYTES);
                for _ in 0..rows {
                    for b in 0..cols / QK {
                        let s = 0.001 + (rng.byte() as f32) * 1e-4 + (b as f32) * 1e-6;
                        v.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                        v.extend_from_slice(&f32_to_f16(-8.0 * s).to_le_bytes());
                        for _ in 0..QK / 2 {
                            v.push(rng.byte());
                        }
                    }
                }
                v
            }
            GgmlType::Q4_0 => {
                let mut v = Vec::with_capacity(rows * cols / QK * Q4_0_BLOCK_BYTES);
                for _ in 0..rows {
                    for b in 0..cols / QK {
                        let s = 0.001 + (rng.byte() as f32) * 1e-4 + (b as f32) * 1e-6;
                        v.extend_from_slice(&f32_to_f16(s).to_le_bytes());
                        for _ in 0..QK / 2 {
                            v.push(rng.byte());
                        }
                    }
                }
                v
            }
            GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
                let block = match ty {
                    GgmlType::Q4_K => Q4_K_BLOCK_BYTES,
                    GgmlType::Q5_K => Q5_K_BLOCK_BYTES,
                    _ => Q6_K_BLOCK_BYTES,
                };
                let mut v = Vec::with_capacity(rows * cols / QK_K * block);
                for _ in 0..rows * cols / QK_K {
                    match ty {
                        GgmlType::Q4_K | GgmlType::Q5_K => {
                            v.extend_from_slice(&f32_to_f16(0.002 + rng.sym(0.01)).to_le_bytes());
                            v.extend_from_slice(&f32_to_f16(0.001 + rng.sym(0.005)).to_le_bytes());
                            for _ in 0..compute::K_SCALE_SIZE {
                                v.push(rng.byte());
                            }
                            if ty == GgmlType::Q5_K {
                                for _ in 0..QK_K / 8 {
                                    v.push(rng.byte());
                                }
                            }
                            for _ in 0..QK_K / 2 {
                                v.push(rng.byte());
                            }
                        }
                        _ => {
                            for _ in 0..QK_K / 2 + QK_K / 4 + QK_K / 16 {
                                v.push(rng.byte());
                            }
                            v.extend_from_slice(&f32_to_f16(0.002 + rng.sym(0.01)).to_le_bytes());
                        }
                    }
                }
                v
            }
            GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::TQ1_0 => {
                // Random quants with a moderate f16 `d` (and `dmin`).
                let d_at = match ty {
                    GgmlType::Q2_K => 80,
                    GgmlType::Q3_K => 108,
                    _ => 52,
                };
                let mut v = Vec::new();
                for _ in 0..rows * cols / QK_K {
                    let start = v.len();
                    for _ in 0..ty.block_bytes() {
                        v.push(rng.byte());
                    }
                    let d = f32_to_f16(0.002 + rng.sym(0.01)).to_le_bytes();
                    v[start + d_at..start + d_at + 2].copy_from_slice(&d);
                    if ty == GgmlType::Q2_K {
                        let dmin = f32_to_f16(0.001 + rng.sym(0.005)).to_le_bytes();
                        v[start + 82..start + 84].copy_from_slice(&dmin);
                    }
                }
                v
            }
        };
        let x: Vec<f32> = (0..cols).map(|_| rng.sym(1.0)).collect();
        let mut xq = vec![0u8; cols / QK * Q8_0_BLOCK_BYTES];
        Scalar.quantize_row_q8_0(&x, &mut xq);
        let mut xq_k = vec![0u8; cols / QK_K * Q8_K_BLOCK_BYTES];
        if ty.is_q8_k_activated() {
            Scalar.quantize_row_q8_k(&x, &mut xq_k);
        }
        Self {
            ty,
            rows,
            cols,
            data,
            x,
            xq,
            xq_k,
        }
    }

    fn weight(&self) -> WeightMatrix<'_> {
        WeightMatrix::new(self.ty, self.rows, self.cols, &self.data).unwrap()
    }

    /// Bytes actually streamed per matvec call: weights + activation.
    fn bytes(&self) -> f64 {
        let wb = self.rows * self.ty.row_bytes(self.cols).unwrap();
        let xb = match self.ty {
            GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q4_0x4
            | GgmlType::Q4_0r4
            | GgmlType::Q8_0x4 => self.xq.len(),
            GgmlType::F32 => self.cols * 4,
            GgmlType::F16 => self.cols * 4,
            GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::Q4_Kx4
            | GgmlType::Q6_Kx4
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::TQ1_0 => self.xq_k.len(),
        };
        (wb + xb) as f64
    }

    fn flops(&self) -> f64 {
        2.0 * (self.rows as f64) * (self.cols as f64)
    }
}

fn bench_matvec(b: &dyn Backend, c: &MatvecCase, out: &mut [f32]) -> f64 {
    let w = c.weight();
    let act = Activation {
        f32: &c.x,
        q8: if matches!(
            c.ty,
            GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q4_0x4 | GgmlType::Q8_0x4
        ) {
            Some(&c.xq)
        } else {
            None
        },
        q8_k: if c.ty.is_q8_k_activated() {
            Some(&c.xq_k)
        } else {
            None
        },
    };
    measure(|| {
        b.matvec(&w, &act, 0..c.rows, out);
        black_box(&out[0]);
    })
}

fn report_matvec(label: &str, case: &MatvecCase, paths: &[(&str, &dyn Backend)]) {
    let mut out = vec![0f32; case.rows];
    let scalar_ns = bench_matvec(&Scalar, case, &mut out);
    let bytes = case.bytes();
    let flops = case.flops();
    print_row(label, "scalar", scalar_ns, bytes, flops, scalar_ns);
    for (name, backend) in paths {
        let ns = bench_matvec(*backend, case, &mut out);
        print_row(label, name, ns, bytes, flops, scalar_ns);
    }
}

fn report_quantize(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0x9A11);
    let x: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
    let mut out = vec![0u8; len / QK * Q8_0_BLOCK_BYTES];
    let bytes = (len * 4 + out.len()) as f64;
    let flops = (3 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.quantize_row_q8_0(&x, &mut out);
        black_box(out[0]);
    });
    print_row(
        "quantize_row_q8_0 (1M)",
        "scalar",
        scalar_ns,
        bytes,
        flops,
        scalar_ns,
    );
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.quantize_row_q8_0(&x, &mut out);
            black_box(out[0]);
        });
        print_row("quantize_row_q8_0 (1M)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_quantize_k(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0x9A12);
    let x: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
    let mut out = vec![0u8; len / QK_K * Q8_K_BLOCK_BYTES];
    let bytes = (len * 4 + out.len()) as f64;
    let flops = (3 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.quantize_row_q8_k(&x, &mut out);
        black_box(out[0]);
    });
    print_row(
        "quantize_row_q8_k (1M)",
        "scalar",
        scalar_ns,
        bytes,
        flops,
        scalar_ns,
    );
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.quantize_row_q8_k(&x, &mut out);
            black_box(out[0]);
        });
        print_row("quantize_row_q8_k (1M)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_rmsnorm(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0x925);
    let x: Vec<f32> = (0..len).map(|_| rng.sym(2.0)).collect();
    let w: Vec<f32> = (0..len).map(|_| 1.0).collect();
    let mut out = vec![0f32; len];
    let bytes = (len * 12) as f64;
    let flops = (4 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.rmsnorm(&mut out, &x, &w, 1e-5);
        black_box(out[0]);
    });
    print_row("rmsnorm (1M)", "scalar", scalar_ns, bytes, flops, scalar_ns);
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.rmsnorm(&mut out, &x, &w, 1e-5);
            black_box(out[0]);
        });
        print_row("rmsnorm (1M)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_softmax(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 18;
    let mut rng = Rng::new(0x50F7);
    let mut x: Vec<f32> = (0..len).map(|_| rng.sym(10.0)).collect();
    let bytes = (len * 8) as f64;
    let flops = (5 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.softmax(&mut x);
        black_box(x[0]);
    });
    print_row(
        "softmax (256K)",
        "scalar",
        scalar_ns,
        bytes,
        flops,
        scalar_ns,
    );
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.softmax(&mut x);
            black_box(x[0]);
        });
        print_row("softmax (256K)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_dot(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0xD07);
    let a: Vec<f32> = (0..len).map(|_| rng.sym(1.0)).collect();
    let b: Vec<f32> = (0..len).map(|_| rng.sym(1.0)).collect();
    let bytes = (len * 8) as f64;
    let flops = (2 * len) as f64;
    let scalar_ns = measure(|| {
        black_box(Scalar.dot(&a, &b));
    });
    print_row("dot (1M)", "scalar", scalar_ns, bytes, flops, scalar_ns);
    for (name, backend) in paths {
        let ns = measure(|| {
            black_box(backend.dot(&a, &b));
        });
        print_row("dot (1M)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_axpy(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0xA7B1);
    let x: Vec<f32> = (0..len).map(|_| rng.sym(1.0)).collect();
    let mut y: Vec<f32> = (0..len).map(|_| rng.sym(1.0)).collect();
    let bytes = (len * 12) as f64;
    let flops = (2 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.axpy(0.5, &x, &mut y);
        black_box(y[0]);
    });
    print_row("axpy (1M)", "scalar", scalar_ns, bytes, flops, scalar_ns);
    // The NEON axpy variant was removed after measuring <= 1.0x vs the
    // scalar backend (LLVM auto-vectorises it and the op is bandwidth-bound);
    // the optimized backend forwards `axpy` to scalar.
    if let Some((_, backend)) = paths.first() {
        let ns = measure(|| {
            backend.axpy(0.5, &x, &mut y);
            black_box(y[0]);
        });
        print_row(
            "axpy (1M)",
            "aarch64-neon->scalar",
            ns,
            bytes,
            flops,
            scalar_ns,
        );
    }
}

fn report_silu_mul(paths: &[(&str, &dyn Backend)]) {
    let len = 1 << 20;
    let mut rng = Rng::new(0x5110);
    let mut gate: Vec<f32> = (0..len).map(|_| rng.sym(8.0)).collect();
    let up: Vec<f32> = (0..len).map(|_| rng.sym(1.0)).collect();
    let bytes = (len * 12) as f64;
    let flops = (5 * len) as f64;
    let scalar_ns = measure(|| {
        Scalar.silu_mul(&mut gate, &up);
        black_box(gate[0]);
    });
    print_row(
        "silu_mul (1M)",
        "scalar",
        scalar_ns,
        bytes,
        flops,
        scalar_ns,
    );
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.silu_mul(&mut gate, &up);
            black_box(gate[0]);
        });
        print_row("silu_mul (1M)", name, ns, bytes, flops, scalar_ns);
    }
}

fn report_batched_matmul(ty: GgmlType, label: &str, paths: &[(&str, &dyn Backend)]) {
    let rows = 512usize;
    let cols = 2048usize;
    let tokens = 8usize;
    let mut rng = Rng::new(0xBA7C + rows as u64 + ty.id() as u64);
    let is_k = matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K);
    let mut data = Vec::new();
    if is_k {
        let block = match ty {
            GgmlType::Q4_K => Q4_K_BLOCK_BYTES,
            GgmlType::Q5_K => Q5_K_BLOCK_BYTES,
            _ => Q6_K_BLOCK_BYTES,
        };
        for _ in 0..rows * cols / QK_K {
            match ty {
                GgmlType::Q4_K | GgmlType::Q5_K => {
                    data.extend_from_slice(&f32_to_f16(0.002 + rng.sym(0.01)).to_le_bytes());
                    data.extend_from_slice(&f32_to_f16(0.001 + rng.sym(0.005)).to_le_bytes());
                    for _ in 0..compute::K_SCALE_SIZE {
                        data.push(rng.byte());
                    }
                    if ty == GgmlType::Q5_K {
                        for _ in 0..QK_K / 8 {
                            data.push(rng.byte());
                        }
                    }
                    for _ in 0..QK_K / 2 {
                        data.push(rng.byte());
                    }
                }
                _ => {
                    for _ in 0..QK_K / 2 + QK_K / 4 + QK_K / 16 {
                        data.push(rng.byte());
                    }
                    data.extend_from_slice(&f32_to_f16(0.002 + rng.sym(0.01)).to_le_bytes());
                }
            }
            debug_assert_eq!(data.len() % block, 0);
        }
    } else {
        let bb = ty.block_bytes();
        for _ in 0..rows * cols / QK {
            let s = 0.001 + (rng.byte() as f32) * 1e-4;
            data.extend_from_slice(&f32_to_f16(s).to_le_bytes());
            for _ in 0..bb - 2 {
                data.push(rng.byte());
            }
        }
        if ty == GgmlType::Q4_0x4 {
            let mut scratch = vec![0u8; compute::q4_0x4_scratch_bytes(cols).unwrap()];
            assert!(compute::repack_q4_0x4(
                &mut data,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
        } else if ty == GgmlType::Q8_0x4 {
            let mut scratch = vec![0u8; compute::q8_0x4_scratch_bytes(cols).unwrap()];
            assert!(compute::repack_q8_0x4(
                &mut data,
                rows,
                cols,
                0..rows / 4,
                &mut scratch
            ));
        }
    }
    let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
    let x: Vec<f32> = (0..tokens * cols).map(|_| rng.sym(1.0)).collect();
    let qrow = cols / QK * Q8_0_BLOCK_BYTES;
    let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
    let mut xq = vec![0u8; tokens * qrow];
    let mut xq_k = vec![0u8; tokens * qrow_k];
    for t in 0..tokens {
        Scalar.quantize_row_q8_0(
            &x[t * cols..(t + 1) * cols],
            &mut xq[t * qrow..(t + 1) * qrow],
        );
        if is_k {
            Scalar.quantize_row_q8_k(
                &x[t * cols..(t + 1) * cols],
                &mut xq_k[t * qrow_k..(t + 1) * qrow_k],
            );
        }
    }
    let mut out = vec![0f32; tokens * rows];
    let bytes = (data.len() + if is_k { xq_k.len() } else { xq.len() }) as f64;
    let flops = 2.0 * (tokens * rows * cols) as f64;
    let scalar_ns = measure(|| {
        if is_k {
            Scalar.matmul(&w, &x, None, Some(&xq_k), tokens, 0..rows, &mut out);
        } else {
            Scalar.matmul(&w, &x, Some(&xq), None, tokens, 0..rows, &mut out);
        }
        black_box(&out[0]);
    });
    print_row(label, "scalar", scalar_ns, bytes, flops, scalar_ns);
    for (name, backend) in paths {
        let ns = measure(|| {
            if is_k {
                backend.matmul(&w, &x, None, Some(&xq_k), tokens, 0..rows, &mut out);
            } else {
                backend.matmul(&w, &x, Some(&xq), None, tokens, 0..rows, &mut out);
            }
            black_box(&out[0]);
        });
        print_row(label, name, ns, bytes, flops, scalar_ns);
    }
}

fn report_attention(paths: &[(&str, &dyn Backend)]) {
    let head_dim = 64usize;
    let kv_len = 128usize;
    let mut rng = Rng::new(0xA77E);
    let q: Vec<f32> = (0..head_dim).map(|_| rng.sym(1.0)).collect();
    let k: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
    let v: Vec<f32> = (0..kv_len * head_dim).map(|_| rng.sym(1.0)).collect();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0f32; kv_len];
    let mut out = vec![0f32; head_dim];
    let bytes = ((2 * kv_len * head_dim + 2 * head_dim + kv_len) * 4) as f64;
    let flops = (4 * kv_len * head_dim + 5 * kv_len) as f64;
    let scalar_ns = measure(|| {
        Scalar.attention_head(&q, &k, &v, kv_len, head_dim, scale, &mut scores, &mut out);
        black_box(out[0]);
    });
    print_row(
        "attention_head (kv=128,hd=64)",
        "scalar",
        scalar_ns,
        bytes,
        flops,
        scalar_ns,
    );
    for (name, backend) in paths {
        let ns = measure(|| {
            backend.attention_head(&q, &k, &v, kv_len, head_dim, scale, &mut scores, &mut out);
            black_box(out[0]);
        });
        print_row(
            "attention_head (kv=128,hd=64)",
            name,
            ns,
            bytes,
            flops,
            scalar_ns,
        );
    }
}

fn report_attention_batch(paths: &[(&str, &dyn Backend)]) {
    let head_dim = 64usize;
    let kv_lens = [128usize, 129, 130, 131];
    let max_kv = kv_lens[3];
    let n = kv_lens.len();
    let mut rng = Rng::new(0xBA7C);
    let q: Vec<f32> = (0..n * head_dim).map(|_| rng.sym(1.0)).collect();
    let k: Vec<f32> = (0..max_kv * head_dim).map(|_| rng.sym(1.0)).collect();
    let v: Vec<f32> = (0..max_kv * head_dim).map(|_| rng.sym(1.0)).collect();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let scores_stride = max_kv + 2;
    let mut scores = vec![0f32; n * scores_stride];
    let mut out = vec![0f32; n * head_dim];
    let bytes: f64 = kv_lens
        .iter()
        .map(|&kv_len| ((2 * kv_len * head_dim + 2 * head_dim + kv_len) * 4) as f64)
        .sum();
    let flops: f64 = kv_lens
        .iter()
        .map(|&kv_len| (4 * kv_len * head_dim + 5 * kv_len) as f64)
        .sum();
    let label = "attention_batch 4tok kv128 hd64";
    let scalar_ns = measure(|| {
        Scalar.attention_head_batch(
            n,
            &q,
            head_dim,
            &k,
            &v,
            &kv_lens,
            head_dim,
            scale,
            &mut scores,
            scores_stride,
            &mut out,
            head_dim,
        );
        black_box(out[0]);
    });
    print_row(label, "scalar", scalar_ns, bytes, flops, scalar_ns);
    for (name, backend) in paths {
        let per_ns = measure(|| {
            for (i, &kv_len) in kv_lens.iter().enumerate() {
                let q_off = i * head_dim;
                let s_off = i * scores_stride;
                let o_off = i * head_dim;
                backend.attention_head(
                    &q[q_off..q_off + head_dim],
                    &k[..kv_len * head_dim],
                    &v[..kv_len * head_dim],
                    kv_len,
                    head_dim,
                    scale,
                    &mut scores[s_off..s_off + kv_len],
                    &mut out[o_off..o_off + head_dim],
                );
            }
            black_box(out[0]);
        });
        print_row(
            label,
            &format!("{name} per-token"),
            per_ns,
            bytes,
            flops,
            scalar_ns,
        );
        let batch_ns = measure(|| {
            backend.attention_head_batch(
                n,
                &q,
                head_dim,
                &k,
                &v,
                &kv_lens,
                head_dim,
                scale,
                &mut scores,
                scores_stride,
                &mut out,
                head_dim,
            );
            black_box(out[0]);
        });
        print_row(label, name, batch_ns, bytes, flops, scalar_ns);
    }
}

fn main() {
    println!("backend-aarch64 host micro-benchmarks (HostDevelopment evidence only)");
    #[cfg(target_arch = "aarch64")]
    let (neon_ok, dot_ok, fp16_ok) = (
        std::arch::is_aarch64_feature_detected!("neon"),
        std::arch::is_aarch64_feature_detected!("dotprod"),
        std::arch::is_aarch64_feature_detected!("fp16"),
    );
    #[cfg(not(target_arch = "aarch64"))]
    let (neon_ok, dot_ok, fp16_ok) = (false, false, false);
    let neon_ok = cfg!(target_arch = "aarch64") && neon_ok;
    println!(
        "host: {} {} | neon={} dotprod={} fp16={} (i8mm never enabled)",
        std::env::consts::ARCH,
        std::env::consts::OS,
        neon_ok,
        dot_ok,
        fp16_ok
    );
    println!(
        "{:<30} {:<24} {:>10} {:>9} {:>10} {:>8}",
        "kernel", "path", "ns/iter", "GB/s", "GFLOP/s", "vs scalar"
    );

    let neon = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: false,
        dotprod: false,
        i8mm: false,
        sve: false,
    });
    let dotprod = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: false,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let fp16 = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: false,
        i8mm: false,
        sve: false,
    });

    let rows = 1024usize;
    let cols = 4096usize;
    let vec_paths: Vec<(&str, &dyn Backend)> = if neon_ok {
        vec![("aarch64-neon", &neon)]
    } else {
        Vec::new()
    };

    let f32_case = MatvecCase::new(GgmlType::F32, rows, cols, 1);
    report_matvec(&format!("matvec F32 {rows}x{cols}"), &f32_case, &vec_paths);

    let f16_case = MatvecCase::new(GgmlType::F16, rows, cols, 2);
    let mut f16_paths: Vec<(&str, &dyn Backend)> = Vec::new();
    if neon_ok {
        f16_paths.push(("aarch64-neon", &neon));
    }
    if neon_ok && fp16_ok {
        f16_paths.push(("aarch64-neon-fp16", &fp16));
    }
    report_matvec(&format!("matvec F16 {rows}x{cols}"), &f16_case, &f16_paths);

    let q8_case = MatvecCase::new(GgmlType::Q8_0, rows, cols, 3);
    let mut q_paths: Vec<(&str, &dyn Backend)> = Vec::new();
    if neon_ok {
        q_paths.push(("aarch64-neon", &neon));
    }
    if neon_ok && dot_ok {
        q_paths.push(("aarch64-neon-dotprod", &dotprod));
    }
    report_matvec(&format!("matvec Q8_0 {rows}x{cols}"), &q8_case, &q_paths);
    let q8x4_case = MatvecCase::new(GgmlType::Q8_0x4, rows, cols, 3);
    report_matvec(
        &format!("matvec Q8_0x4 {rows}x{cols}"),
        &q8x4_case,
        &q_paths,
    );

    let q4_case = MatvecCase::new(GgmlType::Q4_0, rows, cols, 4);
    report_matvec(&format!("matvec Q4_0 {rows}x{cols}"), &q4_case, &q_paths);
    let q41_case = MatvecCase::new(GgmlType::Q4_1, rows, cols, 4);
    report_matvec(&format!("matvec Q4_1 {rows}x{cols}"), &q41_case, &q_paths);
    let q4x4_case = MatvecCase::new(GgmlType::Q4_0x4, rows, cols, 4);
    report_matvec(
        &format!("matvec Q4_0x4 {rows}x{cols}"),
        &q4x4_case,
        &q_paths,
    );

    for (ty, name, seed) in [
        (GgmlType::Q4_K, "Q4_K", 5u64),
        (GgmlType::Q5_K, "Q5_K", 6),
        (GgmlType::Q6_K, "Q6_K", 7),
    ] {
        let case = MatvecCase::new(ty, rows, cols, seed);
        report_matvec(&format!("matvec {name} {rows}x{cols}"), &case, &q_paths);
    }

    report_batched_matmul(GgmlType::Q8_0, "matmul Q8_0 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q8_0x4, "matmul Q8_0x4 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q4_0, "matmul Q4_0 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q4_0x4, "matmul Q4_0x4 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q4_K, "matmul Q4_K 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q5_K, "matmul Q5_K 8x512x2048", &q_paths);
    report_batched_matmul(GgmlType::Q6_K, "matmul Q6_K 8x512x2048", &q_paths);
    report_attention(&vec_paths);
    report_attention_batch(&vec_paths);
    report_quantize(&vec_paths);
    report_quantize_k(&q_paths);
    report_rmsnorm(&vec_paths);
    report_softmax(&vec_paths);
    report_dot(&vec_paths);
    report_axpy(&vec_paths);
    report_silu_mul(&vec_paths);
}
