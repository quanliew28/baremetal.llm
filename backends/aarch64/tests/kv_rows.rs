//! The `kv_scores` / `kv_accumulate` overrides against the scalar reference,
//! and their timing (`cargo test --release -p backend-aarch64 --test kv_rows
//! -- --ignored --nocapture`).

use backend_aarch64::Aarch64;
use compute::kv::{accumulate_scalar, encode_row, scores_scalar, weights_scalar, KvCodec};
use compute::Backend;
use platform_api::CpuFeatures;
use std::hint::black_box;
use std::time::Instant;

fn backend() -> Aarch64 {
    Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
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
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

fn codecs() -> Vec<KvCodec> {
    let mut c = vec![KvCodec::F32, KvCodec::F16];
    for group in [8, 16, 32, 64, 248] {
        c.push(KvCodec::Q8 { group });
        c.push(KvCodec::Q4 { group });
    }
    c
}

fn encoded(rng: &mut Rng, codec: KvCodec, dims: usize, count: usize) -> Vec<u8> {
    let rb = codec.row_bytes(dims);
    let mut rows = vec![0u8; rb * count];
    for row in rows.chunks_exact_mut(rb) {
        encode_row(codec, &rng.floats(dims), row);
    }
    rows
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Compares both calls on `rows`, which start at an odd address. Returns the
/// largest score error over `|q||k|` and the largest accumulate error over the
/// sum of magnitudes.
fn compare(codec: KvCodec, q: &[f32], p: &[f32], rows: &[u8]) -> (f32, f32) {
    let (dims, count) = (q.len(), p.len());
    let rb = codec.row_bytes(dims);
    let mut shifted = vec![0u8; rows.len() + 1];
    shifted[1..].copy_from_slice(rows);
    // The end of the slice is the end of the allocation.
    let odd = &shifted[1..];
    let scale = 0.125;

    let mut want = vec![0.0; count];
    scores_scalar(codec, q, odd, scale, &mut want);
    let mut got = vec![9.0; count];
    backend().kv_scores(codec, q, odd, scale, &mut got);
    let mut worst = (0f32, 0f32);
    let mut row_values = vec![0.0; dims];
    for t in 0..count {
        compute::kv::decode_row(codec, &odd[t * rb..(t + 1) * rb], &mut row_values);
        let unit = norm(q) * norm(&row_values) * scale;
        if !want[t].is_finite() {
            assert!(!got[t].is_finite(), "{codec:?} {dims} {t}");
        } else if unit.is_finite() {
            let err = (got[t] - want[t]).abs();
            assert!(
                err <= 1e-5 * unit.max(1.0),
                "{codec:?} dims {dims} row {t}/{count}: {} {}",
                got[t],
                want[t]
            );
            worst.0 = worst.0.max(err / unit.max(1e-30));
        }
    }

    let start: Vec<f32> = (0..dims).map(|d| d as f32 * 0.01 - 0.3).collect();
    let mut want = start.clone();
    accumulate_scalar(codec, p, odd, &mut want);
    let mut got = start.clone();
    backend().kv_accumulate(codec, p, odd, &mut got);
    let mut magnitude: Vec<f32> = start.iter().map(|v| v.abs()).collect();
    for (t, &pt) in p.iter().enumerate() {
        compute::kv::decode_row(codec, &odd[t * rb..(t + 1) * rb], &mut row_values);
        for (m, v) in magnitude.iter_mut().zip(&row_values) {
            *m += (pt * v).abs();
        }
    }
    for d in 0..dims {
        if !want[d].is_finite() {
            assert!(!got[d].is_finite(), "{codec:?} {dims} {d}");
        } else if magnitude[d].is_finite() {
            let err = (got[d] - want[d]).abs();
            assert!(
                err <= 1e-5 * magnitude[d].max(1.0),
                "{codec:?} dims {dims} col {d} rows {count}: {} {}",
                got[d],
                want[d]
            );
            worst.1 = worst.1.max(err / magnitude[d].max(1e-30));
        }
    }
    worst
}

#[test]
fn random_rows_match_the_scalar_reference() {
    let mut rng = Rng(0xC0DE);
    let mut worst = (0f32, 0f32);
    for dims in [1, 7, 8, 9, 30, 33, 40, 56, 64, 96, 128, 130, 256] {
        for codec in codecs() {
            for count in [0, 1, 3, 4, 5, 31, 256] {
                let q = rng.floats(dims);
                let p: Vec<f32> = rng.floats(count).iter().map(|v| v.abs()).collect();
                let rows = encoded(&mut rng, codec, dims, count);
                let w = compare(codec, &q, &p, &rows);
                worst = (worst.0.max(w.0), worst.1.max(w.1));
            }
        }
    }
    println!(
        "worst relative error: scores {:e}, accumulate {:e}",
        worst.0, worst.1
    );
}

/// Random bytes and special patterns: NaN and infinite scales and values.
#[test]
fn damaged_rows_match_the_scalar_reference() {
    let mut rng = Rng(0xBAD);
    for dims in [8, 30, 64, 96, 128] {
        for codec in codecs() {
            let rb = codec.row_bytes(dims);
            for fill in [None, Some(0xFF), Some(0x7C), Some(0x00), Some(0x80)] {
                for count in [1, 5, 31] {
                    let rows: Vec<u8> = (0..rb * count)
                        .map(|_| fill.unwrap_or(rng.next() as u8))
                        .collect();
                    let q = rng.floats(dims);
                    let p = vec![0.5; count];
                    compare(codec, &q, &p, &rows);
                }
            }
        }
    }
}

#[test]
fn a_damaged_scale_or_value_reads_as_zero() {
    for codec in [KvCodec::Q8 { group: 8 }, KvCodec::Q4 { group: 8 }] {
        let rb = codec.row_bytes(8);
        for scale in [0x7C00u16, 0xFC00, 0x7E01] {
            let mut rows = vec![0x55u8; rb * 4];
            for row in rows.chunks_exact_mut(rb) {
                row[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let mut s = [1.0; 4];
            backend().kv_scores(codec, &[1.0; 8], &rows, 1.0, &mut s);
            assert_eq!(s, [0.0; 4]);
            let mut out = [2.0; 8];
            backend().kv_accumulate(codec, &[1.0; 4], &rows, &mut out);
            assert_eq!(out, [2.0; 8]);
        }
    }
    let nan = 0x7E00u16.to_le_bytes();
    let rows: Vec<u8> = nan.iter().copied().cycle().take(16).collect();
    let mut s = [1.0];
    backend().kv_scores(KvCodec::F16, &[1.0; 8], &rows, 1.0, &mut s);
    assert_eq!(s, [0.0]);
}

#[test]
#[should_panic]
fn a_short_row_buffer_is_refused() {
    let mut s = [0.0; 2];
    backend().kv_scores(KvCodec::F16, &[1.0; 8], &[0; 31], 1.0, &mut s);
}

/// Four queries together give what each gives alone, also for row lengths
/// the joint kernel does not take, and rows with damaged bytes.
#[test]
fn four_queries_match_the_scalar_reference() {
    let (b, mut rng) = (backend(), Rng(77));
    for codec in codecs() {
        for dims in [8, 16, 48, 64, 80, 128] {
            for count in [0, 1, 2, 7, 65, 130] {
                let mut rows = encoded(&mut rng, codec, dims, count);
                if count == 7 {
                    for _ in 0..4 {
                        let at = rng.next() as usize % rows.len();
                        rows[at] = rng.next() as u8;
                    }
                }
                let q: Vec<Vec<f32>> = (0..4).map(|_| rng.floats(dims)).collect();
                let quads = [&q[0][..], &q[1], &q[2], &q[3]];
                let mut got = vec![0f32; 4 * count];
                b.kv_scores4(codec, quads, &rows, 0.3, &mut got);
                let p = rng.floats(4 * count);
                let start = rng.floats(4 * dims);
                let mut sums = start.clone();
                b.kv_accumulate4(codec, &p, &rows, &mut sums);
                for i in 0..4 {
                    let mut want = vec![0f32; count];
                    scores_scalar(codec, &q[i], &rows, 0.3, &mut want);
                    for (g, w) in got[i * count..].iter().zip(&want) {
                        let same = (g - w).abs() <= 2e-5 * w.abs().max(1.0) * dims as f32;
                        assert!(
                            same || g == w || (g.is_nan() && w.is_nan()),
                            "{codec:?} {dims} {g} {w}"
                        );
                    }
                    let mut want = start[i * dims..(i + 1) * dims].to_vec();
                    accumulate_scalar(codec, &p[i * count..(i + 1) * count], &rows, &mut want);
                    for (g, w) in sums[i * dims..].iter().zip(&want) {
                        let same = (g - w).abs() <= 2e-5 * w.abs().max(1.0) * count.max(1) as f32;
                        assert!(
                            same || g == w || (g.is_nan() && w.is_nan()),
                            "{codec:?} {dims} {g} {w}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn weights_match_the_scalar_reference() {
    let (b, mut rng) = (backend(), Rng(5));
    let odd = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
        -200.0,
        -90.0,
    ];
    for n in [0, 1, 3, 4, 15, 16, 17, 33, 256] {
        for floor in [f32::NEG_INFINITY, -3.0, 25.0] {
            for damaged in [false, true] {
                let mut x: Vec<f32> = rng.floats(n).iter().map(|v| v * 20.0).collect();
                if damaged {
                    for v in x.iter_mut().step_by(3) {
                        *v = odd[rng.next() as usize % odd.len()];
                    }
                }
                let mut want = x.clone();
                let (top, sum) = b.kv_weights(&mut x, floor);
                let (top_w, sum_w) = weights_scalar(&mut want, floor);
                assert_eq!(top, top_w);
                assert!(
                    (sum - sum_w).abs() <= 2e-5 * sum_w.max(1.0),
                    "{n} {sum} {sum_w}"
                );
                for (g, w) in x.iter().zip(&want) {
                    assert!((g - w).abs() <= 1e-6, "{n} {floor} {g} {w}");
                }
            }
        }
    }
    let mut none = [f32::NAN; 20];
    assert_eq!(
        b.kv_weights(&mut none, f32::NEG_INFINITY),
        (f32::NEG_INFINITY, 0.0)
    );
    assert_eq!(none, [0.0; 20]);
}

/// Median, lowest and highest ns per row of 5 repeats.
fn time(rows: usize, mut call: impl FnMut()) -> (f64, f64, f64) {
    let mut times = [0f64; 5];
    for t in &mut times {
        let begin = Instant::now();
        let mut calls = 0u32;
        while begin.elapsed().as_millis() < 20 {
            call();
            calls += 1;
        }
        *t = begin.elapsed().as_nanos() as f64 / (f64::from(calls) * rows as f64);
    }
    times.sort_by(f64::total_cmp);
    (times[2], times[0], times[4])
}

#[test]
#[ignore = "timing; run in release with --nocapture"]
fn timing() {
    let mut rng = Rng(1);
    let b = backend();
    println!("ns per row: median [min..max] of 5 repeats; group 32");
    for dims in [64, 128] {
        for count in [256usize, 4096] {
            for codec in [
                KvCodec::F32,
                KvCodec::F16,
                KvCodec::Q8 { group: 32 },
                KvCodec::Q4 { group: 32 },
            ] {
                let q = rng.floats(dims);
                let p: Vec<f32> = rng.floats(count).iter().map(|v| v.abs()).collect();
                let rows = encoded(&mut rng, codec, dims, count);
                let mut s = vec![0.0; count];
                let mut out = vec![0.0; dims];
                let scalar = time(count, || {
                    scores_scalar(codec, black_box(&q), black_box(&rows), 0.1, &mut s);
                    black_box(&mut s);
                });
                let neon = time(count, || {
                    b.kv_scores(codec, black_box(&q), black_box(&rows), 0.1, &mut s);
                    black_box(&mut s);
                });
                print("scores", codec, dims, count, scalar, neon);
                let scalar = time(count, || {
                    out.fill(0.0);
                    accumulate_scalar(codec, black_box(&p), black_box(&rows), &mut out);
                    black_box(&mut out);
                });
                let neon = time(count, || {
                    out.fill(0.0);
                    b.kv_accumulate(codec, black_box(&p), black_box(&rows), &mut out);
                    black_box(&mut out);
                });
                print("accumulate", codec, dims, count, scalar, neon);
            }
        }
    }
}

fn print(
    what: &str,
    codec: KvCodec,
    dims: usize,
    count: usize,
    scalar: (f64, f64, f64),
    neon: (f64, f64, f64),
) {
    println!(
        "{what:10} {:5} dim {dims:3} rows {count:4}: scalar {:7.2} [{:.2}..{:.2}]  neon {:6.2} [{:.2}..{:.2}]  x{:.1}",
        codec.name(),
        scalar.0,
        scalar.1,
        scalar.2,
        neon.0,
        neon.1,
        neon.2,
        scalar.0 / neon.0,
    );
}
