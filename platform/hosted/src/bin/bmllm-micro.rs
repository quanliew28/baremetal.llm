//! `bmllm-micro`: memory bandwidth, the cost of a worker round and the
//! GEMV/GEMM kernels on synthetic matrices, as JSON for `tools/bench/roofline.py`.
//!
//! ```text
//! taskset f0 ./bmllm-micro --threads 1,4 --json micro.json
//! ```
//!
//! It needs no model. Weights are random but well formed (finite scales). Run
//! it at held clocks; numbers from another machine say nothing about the phone.

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::f16::f32_to_f16;
use compute::{Activation, Backend, GgmlType, WeightMatrix, QK, QK_K};
use platform_api::WorkerPool;
use platform_hosted::{detect_cpu_features, ThreadPool};

const TYPES: [GgmlType; 7] = [
    GgmlType::Q4_0,
    GgmlType::Q4_0x4,
    GgmlType::Q8_0,
    GgmlType::Q8_0x4,
    GgmlType::Q4_K,
    GgmlType::Q6_K,
    GgmlType::TQ1_0,
];
/// (name, rows, cols): one that stays in the caches, one streamed from memory.
const SIZES: [(&str, usize, usize); 2] = [("hot", 256, 1024), ("large", 8192, 2048)];
const USAGE: &str = "usage: bmllm-micro [--threads 1,2,4] [--tokens 1,4,16,64] \
[--only bandwidth,rounds,kernels] [--json FILE] [--verify] [--quick]";

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// Writes a small positive f16 scale at `at`.
fn scale(block: &mut [u8], at: usize, rng: &mut Rng) {
    let d = f32_to_f16(0.002 + 0.001 * rng.unit());
    block[at..at + 2].copy_from_slice(&d.to_le_bytes());
}

/// Random blocks of `ty` with the scales where that type keeps them.
fn weights(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let base = match ty {
        GgmlType::Q4_0x4 => GgmlType::Q4_0,
        GgmlType::Q8_0x4 => GgmlType::Q8_0,
        t => t,
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let blocks = rows * cols / base.block_elems();
    let size = base.block_bytes();
    let mut data = vec![0u8; blocks * size];
    for block in data.chunks_exact_mut(size) {
        for b in block.iter_mut() {
            *b = (rng.next() >> 32) as u8;
        }
        match base {
            GgmlType::Q4_K => {
                scale(block, 0, &mut rng);
                scale(block, 2, &mut rng);
            }
            GgmlType::Q6_K => scale(block, size - 2, &mut rng),
            GgmlType::TQ1_0 => scale(block, 52, &mut rng),
            _ => scale(block, 0, &mut rng),
        }
    }
    let groups = 0..rows / 4;
    let repacked = match ty {
        GgmlType::Q4_0x4 => {
            let mut scratch = vec![0; compute::q4_0x4_scratch_bytes(cols).unwrap_or(0)];
            compute::repack_q4_0x4(&mut data, rows, cols, groups, &mut scratch)
        }
        GgmlType::Q8_0x4 => {
            let mut scratch = vec![0; compute::q8_0x4_scratch_bytes(cols).unwrap_or(0)];
            compute::repack_q8_0x4(&mut data, rows, cols, groups, &mut scratch)
        }
        _ => true,
    };
    assert!(repacked, "repack refused {rows}x{cols}");
    data
}

/// One matrix with its activations for `tokens` tokens.
struct Case {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    tokens: usize,
    x: Vec<f32>,
    q8: Vec<u8>,
    q8_k: Vec<u8>,
}

impl Case {
    fn new(ty: GgmlType, rows: usize, cols: usize, tokens: usize) -> Self {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let x: Vec<f32> = (0..tokens * cols).map(|_| rng.unit()).collect();
        let (mut q8, mut q8_k) = (Vec::new(), Vec::new());
        if ty.is_q8_k_activated() {
            let n = cols / QK_K * compute::Q8_K_BLOCK_BYTES;
            q8_k = vec![0; tokens * n];
            for (x, q) in x.chunks_exact(cols).zip(q8_k.chunks_exact_mut(n)) {
                Scalar.quantize_row_q8_k(x, q);
            }
        } else {
            let n = cols / QK * compute::Q8_0_BLOCK_BYTES;
            q8 = vec![0; tokens * n];
            for (x, q) in x.chunks_exact(cols).zip(q8.chunks_exact_mut(n)) {
                Scalar.quantize_row_q8_0(x, q);
            }
        }
        Self {
            ty,
            rows,
            cols,
            data: weights(ty, rows, cols),
            tokens,
            x,
            q8,
            q8_k,
        }
    }

    fn matrix(&self) -> WeightMatrix<'_> {
        WeightMatrix::new(self.ty, self.rows, self.cols, &self.data).expect("shape")
    }

    /// `tokens x rows` results of rows `rows`; one token is a matvec, as in
    /// the engine.
    fn compute(&self, backend: &dyn Backend, rows: std::ops::Range<usize>, out: &mut [f32]) {
        let w = self.matrix();
        let q8 = (!self.q8.is_empty()).then_some(&self.q8[..]);
        let q8_k = (!self.q8_k.is_empty()).then_some(&self.q8_k[..]);
        if self.tokens == 1 {
            let act = Activation {
                f32: &self.x,
                q8,
                q8_k,
            };
            backend.matvec(&w, &act, rows, out);
        } else {
            backend.matmul(&w, &self.x, q8, q8_k, self.tokens, rows, out);
        }
    }

    fn activation_bytes(&self) -> usize {
        (self.q8.len() + self.q8_k.len()) / self.tokens
    }

    /// Largest difference from the scalar reference, over its largest value.
    fn error_against_scalar(&self, backend: &dyn Backend) -> f32 {
        let mut a = vec![0.0; self.tokens * self.rows];
        let mut b = a.clone();
        self.compute(&Scalar, 0..self.rows, &mut a);
        self.compute(backend, 0..self.rows, &mut b);
        let max = a.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
        a.iter()
            .zip(&b)
            .fold(0.0, |m: f32, (x, y)| m.max((x - y).abs() / max))
    }
}

/// Median and best ns of one call to `f`, over `batches` batches of at least
/// `target` each.
fn measure(target: Duration, batches: usize, mut f: impl FnMut()) -> (f64, f64) {
    f();
    let mut iters = 1u32;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        if t.elapsed() >= target || iters >= 1 << 20 {
            break;
        }
        iters *= 2;
    }
    let mut ns: Vec<f64> = (0..batches)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            t.elapsed().as_nanos() as f64 / f64::from(iters)
        })
        .collect();
    ns.sort_by(f64::total_cmp);
    (ns[ns.len() / 2], ns[0])
}

/// The matrix over the pool: rows in blocks of a multiple of 4, four per
/// worker, each with its own output buffer. One thread computes it directly.
fn kernel_time(
    case: &Case,
    backend: &dyn Backend,
    pool: &ThreadPool,
    target: Duration,
) -> (f64, f64) {
    let threads = pool.workers();
    let step = if threads == 1 {
        case.rows
    } else {
        (case.rows / (threads * 4)).next_multiple_of(4).max(4)
    };
    let outs: Vec<Mutex<Vec<f32>>> = (0..case.rows.div_ceil(step))
        .map(|i| {
            let n = step.min(case.rows - i * step);
            Mutex::new(vec![0.0; case.tokens * n])
        })
        .collect();
    let task = |i: usize| {
        let mut out = outs[i].lock().unwrap_or_else(|e| e.into_inner());
        let lo = i * step;
        case.compute(backend, lo..(lo + step).min(case.rows), &mut out);
        black_box(out[0]);
    };
    measure(target, 5, || {
        if threads == 1 {
            task(0);
        } else {
            pool.run(outs.len(), &task);
        }
    })
}

fn read_all(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        backend_aarch64::probe::stream_read(bytes)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        black_box(bytes.iter().map(|&b| u64::from(b)).sum::<u64>());
        bytes.len()
    }
}

/// GB/s reading, and GB/s copied (the traffic of a copy is twice that), with
/// `total` bytes split over the workers.
fn bandwidth(pool: &ThreadPool, total: usize, target: Duration) -> (f64, f64) {
    let threads = pool.workers();
    let part = (total / threads).max(4096) & !255;
    // Small buffers are passed over many times, so a round's cost is small.
    let passes = ((8 << 20) / part).max(1);
    let bufs: Vec<Mutex<(Vec<u8>, Vec<u8>)>> = (0..threads)
        .map(|i| Mutex::new((vec![i as u8 + 1; part], vec![0; part / 2])))
        .collect();
    let read = |i: usize| {
        let b = bufs[i].lock().unwrap_or_else(|e| e.into_inner());
        for _ in 0..passes {
            black_box(read_all(black_box(&b.0)));
        }
    };
    let copy = |i: usize| {
        let mut b = bufs[i].lock().unwrap_or_else(|e| e.into_inner());
        let (src, dst) = &mut *b;
        for _ in 0..passes {
            dst.copy_from_slice(black_box(&src[..part / 2]));
            black_box(dst.first());
        }
    };
    let (r, _) = measure(target, 5, || pool.run(threads, &read));
    let (c, _) = measure(target, 5, || pool.run(threads, &copy));
    let read_bytes = (part * passes * threads) as f64;
    (read_bytes / r, read_bytes / 2.0 / c)
}

/// ns of an empty round with the workers polling, and after they have slept.
fn round_cost(pool: &ThreadPool, target: Duration) -> (f64, f64) {
    let nothing = |i: usize| {
        black_box(i);
    };
    let (warm, _) = measure(target, 5, || pool.run(pool.workers(), &nothing));
    let mut asleep: Vec<f64> = (0..30)
        .map(|_| {
            std::thread::sleep(Duration::from_millis(20));
            let t = Instant::now();
            pool.run(pool.workers(), &nothing);
            t.elapsed().as_nanos() as f64
        })
        .collect();
    asleep.sort_by(f64::total_cmp);
    (warm, asleep[asleep.len() / 2])
}

/// Current clock of each core in kHz; empty where it cannot be read.
fn cpu_khz() -> Vec<u32> {
    (0..64)
        .map_while(|i| {
            let p = format!("/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_cur_freq");
            std::fs::read_to_string(p).ok()?.trim().parse().ok()
        })
        .collect()
}

struct Options {
    threads: Vec<usize>,
    tokens: Vec<usize>,
    only: Vec<String>,
    json: Option<String>,
    verify: bool,
    quick: bool,
}

fn options(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut o = Options {
        threads: vec![1, 2, 4],
        tokens: vec![1, 4, 16, 64],
        only: ["bandwidth", "rounds", "kernels"]
            .map(String::from)
            .to_vec(),
        json: None,
        verify: false,
        quick: false,
    };
    let numbers = |v: String| -> Result<Vec<usize>, String> {
        v.split(',')
            .map(|x| match x.parse() {
                Ok(n) if (1..=256).contains(&n) => Ok(n),
                _ => Err(format!("not a count from 1 to 256: {x}")),
            })
            .collect()
    };
    let mut args = args;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--threads" => o.threads = numbers(value()?)?,
            "--tokens" => o.tokens = numbers(value()?)?,
            "--only" => o.only = value()?.split(',').map(String::from).collect(),
            "--json" => o.json = Some(value()?),
            "--verify" => o.verify = true,
            "--quick" => o.quick = true,
            _ => return Err(format!("unknown argument {a}\n{USAGE}")),
        }
    }
    Ok(o)
}

fn run(o: &Options) -> Result<String, String> {
    let features = detect_cpu_features();
    let backend = Aarch64::new(features);
    let target = Duration::from_millis(if o.quick { 1 } else { 20 });
    let has = |w: &str| o.only.iter().any(|x| x == w);
    let (mut bw, mut rounds, mut kernels) = (Vec::new(), Vec::new(), Vec::new());
    for &threads in &o.threads {
        let pool = ThreadPool::new(threads);
        pool.set_stats_enabled(false);
        if has("bandwidth") {
            let sizes: &[usize] = if o.quick {
                &[32 << 10, 1 << 20]
            } else {
                &[32 << 10, 256 << 10, 2 << 20, 9 << 20, 64 << 20]
            };
            for &total in sizes {
                let (read, copy) = bandwidth(&pool, total, target);
                eprintln!("bandwidth {total} B x{threads}: read {read:.2} copy {copy:.2} GB/s");
                for (op, v) in [("read", read), ("copy", copy)] {
                    bw.push(format!(
                        r#"{{"op":"{op}","bytes":{total},"threads":{threads},"gb_s":{v:.4}}}"#
                    ));
                }
            }
        }
        if has("rounds") && threads > 1 {
            let (warm, asleep) = round_cost(&pool, target);
            eprintln!("round x{threads}: warm {warm:.0} ns, asleep {asleep:.0} ns");
            rounds.push(format!(
                r#"{{"workers":{threads},"warm_ns":{warm:.1},"asleep_ns":{asleep:.1}}}"#
            ));
        }
        if !has("kernels") {
            continue;
        }
        for ty in TYPES {
            for (size, rows, cols) in SIZES {
                if o.quick && size == "large" {
                    continue;
                }
                for &tokens in &o.tokens {
                    let case = Case::new(ty, rows, cols, tokens);
                    if o.verify && size == "hot" {
                        let e = case.error_against_scalar(&backend);
                        if e.is_nan() || e > 1e-4 {
                            return Err(format!(
                                "{} x{tokens}: differs from scalar by {e}",
                                ty.name()
                            ));
                        }
                    }
                    let (ns, best) = kernel_time(&case, &backend, &pool, target);
                    eprintln!(
                        "{} {size} x{tokens} tokens x{threads}: {:.2} GMAC/s",
                        ty.name(),
                        (rows * cols * tokens) as f64 / ns
                    );
                    kernels.push(format!(
                        r#"{{"type":"{}","size":"{size}","rows":{rows},"cols":{cols},"tokens":{tokens},"threads":{threads},"ns":{ns:.1},"best_ns":{best:.1},"weight_bytes":{},"activation_bytes":{},"output_bytes":{}}}"#,
                        ty.name(),
                        case.data.len(),
                        case.activation_bytes(),
                        rows * 4,
                    ));
                }
            }
        }
    }
    let mut out = String::new();
    let khz = cpu_khz()
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let _ = write!(
        out,
        concat!(
            r#"{{"schema":"bmllm-micro-v1","git_commit":"{}","compiler":"{}","backend":"{}","#,
            r#""dotprod":{},"i8mm":{},"cpu_khz":[{}],"bandwidth":[{}],"rounds":[{}],"kernels":[{}]}}"#
        ),
        benchmark::git_commit(),
        benchmark::compiler_version(),
        backend.name(),
        features.dotprod,
        features.i8mm,
        khz,
        bw.join(","),
        rounds.join(","),
        kernels.join(",")
    );
    Ok(out)
}

fn main() {
    let result = options(std::env::args().skip(1)).and_then(|o| {
        let json = run(&o)?;
        match &o.json {
            Some(path) => std::fs::write(path, format!("{json}\n"))
                .map_err(|e| format!("cannot write {path}: {e}")),
            None => {
                println!("{json}");
                Ok(())
            }
        }
    });
    if let Err(e) = result {
        eprintln!("bmllm-micro: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_scalar_on_the_synthetic_weights() {
        let backend = Aarch64::new(detect_cpu_features());
        for ty in TYPES {
            for tokens in [1, 4, 16, 64, 65] {
                let case = Case::new(ty, 32, 512, tokens);
                let e = case.error_against_scalar(&backend);
                assert!(e <= 1e-4, "{} x{tokens}: {e}", ty.name());
            }
        }
    }

    #[test]
    fn row_blocks_over_the_pool_give_the_whole_result() {
        let backend = Aarch64::new(detect_cpu_features());
        for ty in [GgmlType::Q4_0x4, GgmlType::Q4_K] {
            let case = Case::new(ty, 64, 256, 4);
            let mut whole = vec![0.0; 4 * 64];
            case.compute(&backend, 0..64, &mut whole);
            let mut part = vec![0.0; 4 * 8];
            case.compute(&backend, 8..16, &mut part);
            for t in 0..4 {
                assert_eq!(part[t * 8..(t + 1) * 8], whole[t * 64 + 8..t * 64 + 16]);
            }
        }
    }

    #[test]
    fn options_refuse_bad_values() {
        let args = |a: &[&str]| options(a.iter().map(|s| s.to_string()));
        assert!(args(&["--threads", "0"]).is_err());
        assert!(args(&["--tokens"]).is_err());
        assert_eq!(args(&["--threads", "1,4"]).unwrap().threads, [1, 4]);
    }
}
