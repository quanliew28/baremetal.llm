//! The offload backend against a simulated GPU that computes real results:
//! matmuls, whole-model token identity, faults and bounds. HOST TESTED only.

#[path = "support/models.rs"]
mod models;
#[path = "support/sim.rs"]
mod sim;
#[path = "../../inference-core/tests/support/tq1_fixture.rs"]
#[allow(dead_code)]
mod tq1_fixture;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use compute::{Backend, GgmlType, Phase, WeightMatrix};
use gpu_offload::{Config, GpuBackend, Loads, Stats, Ternary};
use inference_core::{InferenceError, KvType, Model, NoHook, Session, SessionOptions, StepHook};
use kgsl::gpu::{load, Device, Job, Runner};
use model_format::{Gguf, Limits};
use platform_hosted::ThreadPool;
use sim::{Fault, Sim};

fn cpu() -> Box<dyn Backend> {
    let features = platform_hosted::detect_cpu_features();
    Box::new(backend_aarch64::Aarch64::new(features))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Activations of `tokens` tokens of `cols` values, with one all-zero block.
fn activations(tokens: usize, cols: usize, k: bool) -> (Vec<f32>, Vec<u8>) {
    let x: Vec<f32> = (0..tokens * cols)
        .map(|i| {
            if i < 32 {
                0.0
            } else {
                ((i * 2_654_435_761) % 1999) as f32 / 500.0 - 2.0
            }
        })
        .collect();
    let block = if k { 256 } else { 32 };
    let bytes = if k { 292 } else { 34 };
    let mut q = vec![0; tokens * cols / block * bytes];
    for (x, q) in x.chunks(cols).zip(q.chunks_mut(cols / block * bytes)) {
        if k {
            backend_scalar::quantize_row_q8_k(x, q);
        } else {
            backend_scalar::quantize_row_q8_0(x, q);
        }
    }
    (x, q)
}

/// Every type, with the end marker and the counter in each stream.
fn all_types() -> Config {
    Config {
        all_types: true,
        spin: Duration::from_millis(1),
        timestamps: true,
        ..Config::default()
    }
}

type Mismatches = Arc<Mutex<Vec<String>>>;

fn check_config() -> (Config, Mismatches) {
    let found = Mismatches::default();
    let sink = found.clone();
    let config = Config {
        check: Some(Box::new(move |m| sink.lock().unwrap().push(m.to_string()))),
        ..all_types()
    };
    (config, found)
}

#[test]
fn matmuls_match_the_scalar_reference_for_every_type_token_count_and_range() {
    let cpu = cpu();
    for ty in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::TQ1_0] {
        for (rows, cols) in [(1, 256), (67, 512), (200, 1024)] {
            let data = models::matrix_bytes(rows as u64, ty, rows, cols);
            let w = WeightMatrix::new(ty, rows, cols, &data).unwrap();
            let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
            gpu.upload(&w);
            assert!(gpu.takes_whole(&w));
            let k = ty == GgmlType::TQ1_0;
            for tokens in [1, 2, 3, 5] {
                let (x, q) = activations(tokens, cols, k);
                let (xq, xq_k) = if k {
                    (None, Some(&q[..]))
                } else {
                    (Some(&q[..]), None)
                };
                for range in [0..rows, rows / 3..rows] {
                    let mut want = vec![0.0; tokens * range.len()];
                    backend_scalar::matmul(&w, &x, xq, xq_k, tokens, range.clone(), &mut want);
                    let mut got = vec![7.0; want.len()];
                    gpu.matmul(&w, &x, xq, xq_k, tokens, range.clone(), &mut got);
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{ty:?} {rows}x{cols} {tokens} {range:?}"
                    );
                }
            }
            let stats = gpu.stats();
            assert_eq!((stats.gpu_calls, stats.cpu_calls), (8, 0));
        }
    }
}

#[test]
fn only_ternary_matrices_are_taken_unless_all_types_is_set() {
    let cpu = cpu();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), Config::default()).unwrap();
    for (ty, taken) in [
        (GgmlType::Q4_0, false),
        (GgmlType::Q8_0, false),
        (GgmlType::TQ1_0, true),
    ] {
        let data = models::matrix_bytes(3, ty, 8, 256);
        let w = WeightMatrix::new(ty, 8, 256, &data).unwrap();
        assert_eq!(gpu.upload(&w), taken, "{ty:?}");
        assert_eq!(gpu.takes_whole(&w), taken, "{ty:?}");
    }
}

#[test]
fn a_shared_input_is_one_submission_and_never_serves_other_activations() {
    let cpu = cpu();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), Config::default()).unwrap();
    let data = [1, 2].map(|seed| models::matrix_bytes(seed, GgmlType::TQ1_0, 70, 512));
    let w = [0, 1].map(|i| WeightMatrix::new(GgmlType::TQ1_0, 70, 512, &data[i]).unwrap());
    assert!(gpu.upload(&w[0]) && gpu.upload(&w[1]));
    gpu.share_input(&[&w[0], &w[1]]);
    let call = |m: usize, q: &[u8], x: &[f32]| {
        let mut want = vec![0.0; 70];
        backend_scalar::matmul(&w[m], x, None, Some(q), 1, 0..70, &mut want);
        let mut got = vec![0.0; 70];
        gpu.matmul(&w[m], x, None, Some(q), 1, 0..70, &mut got);
        assert_eq!(bits(&got), bits(&want), "matrix {m}");
    };
    let (x, q) = activations(1, 512, true);
    call(0, &q, &x);
    call(1, &q, &x);
    assert_eq!(gpu.stats().submissions, 1);
    // The sibling computed ahead is for `q`, not for other activations.
    let mut other = q.clone();
    other[4] ^= 0x55;
    call(0, &q, &x);
    call(1, &other, &x);
    assert_eq!(gpu.stats().submissions, 3);
    assert_eq!(gpu.stats().gpu_calls, 4);
}

#[test]
fn a_large_call_is_split_into_submissions_by_rows() {
    let cpu = cpu();
    // 4224 x 4096 x 32 weight-tokens: more than one submission, five
    // dispatches.
    let (rows, cols, tokens) = (4224, 4096, 32);
    let data = models::matrix_bytes(1, GgmlType::TQ1_0, rows, cols);
    let w = WeightMatrix::new(GgmlType::TQ1_0, rows, cols, &data).unwrap();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
    gpu.upload(&w);
    let (x, q) = activations(tokens, cols, true);
    let mut want = vec![0.0; tokens * rows];
    cpu.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut want);
    let mut got = vec![0.0; want.len()];
    gpu.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut got);
    assert_eq!(bits(&got), bits(&want));
    let stats = gpu.stats();
    assert_eq!(stats.submissions, 2);
    assert_eq!(gpu.with_device(|d| d.dispatches), 5);
}

#[test]
fn wrong_shapes_and_unknown_matrices_stay_on_the_cpu() {
    let cpu = cpu();
    let data = models::matrix_bytes(1, GgmlType::Q4_0, 8, 64);
    let w = WeightMatrix::new(GgmlType::Q4_0, 8, 64, &data).unwrap();
    let other = models::matrix_bytes(2, GgmlType::Q4_0, 8, 64);
    let other = WeightMatrix::new(GgmlType::Q4_0, 8, 64, &other).unwrap();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
    gpu.upload(&w);
    // A part of an uploaded matrix is not that matrix.
    let part = WeightMatrix::new(GgmlType::Q4_0, 4, 64, &data[..data.len() / 2]).unwrap();
    assert!(!gpu.takes_whole(&part));
    assert!(!gpu.takes_whole(&other));
    let (x, q) = activations(1, 64, false);
    let mut out = [0.0; 8];
    gpu.matmul(&other, &x, Some(&q), None, 1, 0..8, &mut out);
    assert_eq!(gpu.stats().submissions, 0);
    // A short activation buffer reaches the CPU backend, which refuses it.
    let short = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gpu.matmul(&w, &x, Some(&q[..34]), None, 1, 0..8, &mut [0.0; 8]);
    }));
    assert!(short.is_err());
}

const PROMPT: [u32; 9] = [1, 5, 9, 2, 7, 3, 11, 4, 6];
const STEPS: usize = 6;

/// Prefill and greedy decode. Returns the tokens and every logit's bits.
fn generate(bytes: &[u8], backend: &dyn Backend, prompt: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    generate_loaded(&model, backend, prompt)
}

fn generate_loaded(
    model: &Model<'_>,
    backend: &dyn Backend,
    prompt: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let opts = SessionOptions {
        kv_type: KvType::F32,
        context_len: model.config.max_seq_len.min(64),
        max_bytes: u64::MAX,
    };
    let mut session =
        Session::new_with_prefill_batch(model, opts, platform_hosted::HOSTED_PREFILL_BATCH)
            .unwrap();
    let pool = ThreadPool::new(2);
    session
        .prefill(prompt, backend, &pool, &mut NoHook)
        .unwrap();
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    for _ in 0..STEPS {
        let l = session.logits();
        logits.extend(bits(l));
        let next = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
        tokens.push(next);
        session.decode(next, backend, &pool, &mut NoHook).unwrap();
    }
    (tokens, logits)
}

struct Offloaded {
    output: (Vec<u32>, Vec<u32>),
    stats: Stats,
    off: bool,
    allocs: u64,
    clock: Vec<bool>,
}

/// The same with `--gpu` over a device with `fault`.
fn offloaded(bytes: &[u8], fault: Fault, config: Config, prompt: &[u32]) -> Offloaded {
    let cpu = cpu();
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let gpu = GpuBackend::new(&*cpu, Sim::new(fault), config).unwrap();
    platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
    let output = generate_loaded(&model, &gpu, prompt);
    gpu.release();
    let (allocs, clock) = gpu.with_device(|d| (d.allocs, d.clock_requests.clone()));
    Offloaded {
        output,
        stats: gpu.stats(),
        off: gpu.is_off(),
        allocs,
        clock,
    }
}

/// Tokens and logits are the CPU's, every call word for word.
fn identical(name: &str, bytes: &[u8], prompt: &[u32]) -> Stats {
    let want = generate(bytes, &*cpu(), prompt);
    let (config, mismatches) = check_config();
    let got = offloaded(bytes, Fault::None, config, prompt);
    assert_eq!(*mismatches.lock().unwrap(), Vec::<String>::new(), "{name}");
    assert_eq!(got.output, want, "{name}");
    assert!(!got.off, "{name}");
    assert!(
        got.stats.gpu_calls > 0 && got.stats.checked_words > 0,
        "{name}"
    );
    assert_eq!(got.stats.cpu_calls, 0, "{name}");
    got.stats
}

#[test]
fn a_mixed_quantisation_model_gives_the_same_tokens() {
    let stats = identical("mixed", &models::mixed_llama(), &PROMPT);
    // Layer 1's F32 output projection is not uploaded.
    assert_eq!(stats.matrices, 14);
    // Decode groups Q/K/V and gate/up.
    assert!(stats.submissions < stats.gpu_calls);
}

#[test]
fn ternary_qwen35_models_give_the_same_tokens() {
    for (rotated, split) in [(false, false), (true, false), (true, true)] {
        let fixture = tq1_fixture::Tq1Fixture {
            rotated,
            split,
            f32_output: false,
        };
        let bytes = fixture.build();
        let stats = identical("tq1", &bytes, &PROMPT);
        // Every TQ1_0 matrix of the file, the split pair included.
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let ternary = gguf
            .tensors()
            .iter()
            .filter(|t| t.ty.name().eq_ignore_ascii_case("tq1_0"))
            .count();
        assert_eq!(stats.matrices, ternary as u64, "split {split}");
    }
}

fn model_file(name: &str) -> Option<Vec<u8>> {
    let path = format!("{}/../../models/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(path).ok();
    if bytes.is_none() {
        eprintln!("SKIPPED: models/{name} is absent");
    }
    bytes
}

#[test]
fn stories260k_gives_the_same_tokens() {
    for name in ["stories260K-q4_0.gguf", "stories260K-q8_0.gguf"] {
        if let Some(bytes) = model_file(name) {
            identical(name, &bytes, &PROMPT);
        }
    }
}

/// `cargo test --release -p gpu-offload -- --ignored`
#[test]
#[ignore = "large models; run in release"]
fn large_models_give_the_same_tokens() {
    for name in [
        "smollm2-135m-q4_0.gguf",
        "smollm2-135m-q8_0.gguf",
        "tinyllama-1.1b-q4_0.gguf",
        "qwen3.5-0.8b-q4_0.gguf",
    ] {
        if let Some(bytes) = model_file(name) {
            let stats = identical(name, &bytes, &PROMPT);
            eprintln!("{name}: {stats:?}");
        }
    }
}

/// Real Loyal weights and rotation, 4 layers (the text means nothing):
/// `python3 tools/phase26/truncate_gguf.py LOYAL.gguf target/loyal-trunc --layers 4`
/// then `cargo test --release -p gpu-offload -- --ignored truncated_loyal`.
#[test]
#[ignore = "needs a truncated Loyal file; run in release"]
fn truncated_loyal_gives_the_same_tokens() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/loyal-trunc/loyal-6gb-4l.gguf"
    );
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("SKIPPED: {path} is absent");
        return;
    };
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let ternary = gguf
        .tensors()
        .iter()
        .filter(|t| t.ty.name().eq_ignore_ascii_case("tq1_0"))
        .count();
    assert!(model_format::hadamard::from_gguf(&gguf).unwrap().is_some());
    // Token ids of the text do not matter here; more than one, so `gemm` runs.
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let (check, mismatches) = check_config();
    let half = Config {
        check: check.check,
        ..shared_config(50)
    };
    let shared = offloaded(&bytes, Fault::None, half, &PROMPT);
    assert_eq!(shared.output, want, "shared");
    assert!(!shared.off && shared.stats.checked_words > 0);
    assert!(mismatches.lock().unwrap().is_empty());
    let stats = identical("loyal-4l", &bytes, &PROMPT);
    assert_eq!(stats.matrices, ternary as u64);
    eprintln!("loyal-4l: {stats:?}");
}

fn shared_config(gpu_percent: u8) -> Config {
    Config {
        prefill_percent: gpu_percent,
        decode_percent: gpu_percent,
        ..all_types()
    }
}

/// The largest shared call is one submission of [`gpu_offload::SHARED_JOBS`]
/// dispatches, timestamps and marker included.
#[test]
fn a_full_shared_submission_fits_the_command_buffer() {
    let f = &gpu_offload::FORMATS[2];
    let loaded = load(f.gemm.0, f.gemm.1).unwrap();
    let mut run = Runner::new(Sim::new(Fault::None)).unwrap();
    run.spin = Duration::from_millis(1);
    run.timestamps = true;
    run.time_jobs = true;
    let buffers: Vec<_> = [1, 13, 73, 1]
        .map(|words| (run.dev.alloc(words * 64 * 2).unwrap(), words * 64 * 2))
        .to_vec();
    let scalars = [1, 0, 64, 2, 64];
    let job = || Job {
        loaded: &loaded,
        scalars: &scalars,
        groups: [1, 1, 1],
        buffers: &buffers,
    };
    let jobs: Vec<_> = (0..gpu_offload::SHARED_JOBS).map(|_| job()).collect();
    run.batch(&jobs).unwrap();
    assert!(
        run.last_stream.len() < 16 * 1024,
        "{}",
        run.last_stream.len()
    );
    eprintln!("{} words", run.last_stream.len());
}

#[test]
fn every_share_gives_the_same_tokens_on_both_graph_executors() {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    // The Llama executor and the Qwen3.5 one.
    for (name, bytes) in [("llama", models::mixed_llama()), ("qwen35", ternary)] {
        let want = generate(&bytes, &*cpu(), &PROMPT);
        for share in [0, 25, 50, 75, 100] {
            let (check, mismatches) = check_config();
            let config = Config {
                check: check.check,
                ..shared_config(share)
            };
            let got = offloaded(&bytes, Fault::None, config, &PROMPT);
            assert_eq!(got.output, want, "{name} {share}");
            assert!(!got.off, "{name} {share}");
            assert!(
                mismatches.lock().unwrap().is_empty(),
                "{name} {share}: {:?}",
                mismatches.lock().unwrap()
            );
            // Matrices with no whole row group for the GPU stay on the CPU.
            assert_eq!(got.stats.gpu_calls == 0, got.stats.matrices == 0);
            if share == 100 {
                assert!(got.stats.matrices > 0);
            }
            if share == 0 {
                assert_eq!(got.stats.matrices, 0, "{name}");
            }
            if share == 50 {
                assert!(
                    got.stats.checked_words > 0,
                    "{name}: nothing was shared: {:?}",
                    got.stats
                );
            }
        }
    }
}

#[test]
fn a_fault_in_a_shared_call_finishes_on_the_cpu_with_the_same_tokens() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let clean = offloaded(&bytes, Fault::None, shared_config(50), &PROMPT);
    assert_eq!(clean.output, want);
    assert!(clean.stats.submissions > 0);
    for n in 1..=clean.stats.submissions {
        for fault in [
            Fault::Timeout(n),
            Fault::NoFence(n),
            Fault::NoMarker(n),
            Fault::Hot(n),
        ] {
            let got = offloaded(&bytes, fault, shared_config(50), &PROMPT);
            assert_eq!(got.output, want, "{fault:?}");
            assert!(got.off, "{fault:?}");
        }
    }
    for n in 3..=clean.allocs {
        let got = offloaded(&bytes, Fault::Alloc(n), shared_config(50), &PROMPT);
        assert_eq!(got.output, want, "allocation {n}");
        assert!(got.off, "allocation {n}");
    }
}

#[test]
fn a_fault_at_every_submission_finishes_on_the_cpu_with_the_same_tokens() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let clean = offloaded(&bytes, Fault::None, all_types(), &PROMPT);
    assert_eq!(clean.output, want);
    for n in 1..=clean.stats.submissions {
        let faults = [
            Fault::Timeout(n),
            Fault::NoFence(n),
            // Word 0 says complete, as after any earlier dispatch of a batch.
            Fault::NoMarker(n),
            Fault::Hot(n),
        ];
        for fault in faults {
            let config = Config {
                max_clock: true,
                ..all_types()
            };
            let got = offloaded(&bytes, fault, config, &PROMPT);
            assert_eq!(got.output, want, "{fault:?}");
            assert!(got.off, "{fault:?}");
            // Nothing after the failed one, and the clock is given up once.
            assert_eq!(got.stats.submissions, n - 1, "{fault:?}");
            assert_eq!(got.clock, [true, false], "{fault:?}");
            assert!(got.stats.cpu_calls > 0, "{fault:?}");
        }
    }
    for n in 1..=clean.allocs {
        // The runner's own two buffers are allocated by `new`, which fails.
        if n <= 2 {
            let cpu = cpu();
            assert!(GpuBackend::new(&*cpu, Sim::new(Fault::Alloc(n)), all_types()).is_err());
            continue;
        }
        let got = offloaded(&bytes, Fault::Alloc(n), all_types(), &PROMPT);
        assert_eq!(got.output, want, "allocation {n}");
        assert!(got.off, "allocation {n}");
    }
}

#[test]
fn the_sensors_are_read_at_the_given_interval() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let config = Config {
        heat_every: Duration::from_secs(3600),
        ..all_types()
    };
    // Hot after the first submission, noticed only when a reading is due.
    let got = offloaded(&bytes, Fault::Hot(1), config, &PROMPT);
    assert_eq!(got.output, want);
    assert!(!got.off && got.stats.submissions > 1);
}

#[test]
fn a_warm_gpu_or_a_refused_clock_request_is_not_used() {
    let cpu = cpu();
    assert!(GpuBackend::new(&*cpu, Sim::new(Fault::Warm), all_types()).is_err());
    let config = Config {
        max_clock: true,
        ..all_types()
    };
    assert!(GpuBackend::new(&*cpu, Sim::new(Fault::NoMaxClock), config).is_err());
}

#[test]
fn the_check_reports_a_wrong_word_and_keeps_the_cpu_result() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let (config, mismatches) = check_config();
    let got = offloaded(&bytes, Fault::WrongWord(1), config, &PROMPT);
    let found = mismatches.lock().unwrap();
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("GPU 0x"), "{found:?}");
    assert_eq!(got.output, want);
}

/// Cancels once, at the first layer after the first.
struct CancelOnce(bool);

impl StepHook for CancelOnce {
    fn between_layers(&mut self, layer: usize) -> bool {
        if self.0 && layer >= 1 {
            self.0 = false;
            return false;
        }
        true
    }
}

/// [`generate`] with the prompt and the second decode step cancelled once each
/// and done again.
fn generate_cancelled(bytes: &[u8], backend: &dyn Backend) -> (Vec<u32>, Vec<u32>) {
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let opts = SessionOptions {
        kv_type: KvType::F32,
        context_len: model.config.max_seq_len.min(64),
        max_bytes: u64::MAX,
    };
    let mut session =
        Session::new_with_prefill_batch(&model, opts, platform_hosted::HOSTED_PREFILL_BATCH)
            .unwrap();
    let pool = ThreadPool::new(2);
    let mut history = PROMPT.to_vec();
    let mut hook = CancelOnce(true);
    let first = session.prefill(&history, backend, &pool, &mut hook);
    assert!(matches!(first, Err(InferenceError::Cancelled)), "{first:?}");
    let at = session.position();
    session
        .prefill(&history[at..], backend, &pool, &mut hook)
        .unwrap();
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    for step in 0..STEPS {
        let l = session.logits();
        logits.extend(bits(l));
        let next = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
        tokens.push(next);
        if step == 1 {
            let mut hook = CancelOnce(true);
            let r = session.decode(next, backend, &pool, &mut hook);
            assert!(matches!(r, Err(InferenceError::Cancelled)), "{r:?}");
            // A recurrent model starts over.
            let at = session.position();
            if at < history.len() {
                session
                    .prefill(&history[at..], backend, &pool, &mut NoHook)
                    .unwrap();
            }
        }
        session.decode(next, backend, &pool, &mut NoHook).unwrap();
        history.push(next);
    }
    (tokens, logits)
}

fn phase_config(prefill: u8, decode: u8) -> Config {
    Config {
        prefill_percent: prefill,
        decode_percent: decode,
        record: true,
        ..all_types()
    }
}

/// Only matmuls move, so no state does: any mix of phases gives the CPU's
/// tokens, also when a step of either phase is cancelled and done again.
#[test]
fn every_pair_of_phase_policies_gives_the_same_tokens_and_survives_cancel() {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    for (name, bytes) in [("llama", models::mixed_llama()), ("qwen35", ternary)] {
        let want = generate(&bytes, &*cpu(), &PROMPT);
        let cancelled = generate_cancelled(&bytes, &*cpu());
        assert_eq!(cancelled.0, want.0, "{name}");
        for prefill in [0, 50, 100] {
            for decode in [0, 50, 100] {
                let label = format!("{name} {prefill}/{decode}");
                let (check, mismatches) = check_config();
                let config = Config {
                    check: check.check,
                    ..phase_config(prefill, decode)
                };
                let got = offloaded(&bytes, Fault::None, config, &PROMPT);
                assert_eq!(got.output, want, "{label}");
                assert!(!got.off, "{label}");
                assert!(mismatches.lock().unwrap().is_empty(), "{label}");

                let cpu = cpu();
                let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
                let model = Model::load(&gguf).unwrap();
                let gpu =
                    GpuBackend::new(&*cpu, Sim::new(Fault::None), phase_config(prefill, decode))
                        .unwrap();
                platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
                assert_eq!(generate_cancelled(&bytes, &gpu), cancelled, "{label}");

                // Each phase ran where it was told to.
                let records = gpu.gpu_records();
                let submissions = |phase| -> u64 {
                    records
                        .iter()
                        .filter(|r| r.phase == phase)
                        .map(|r| r.stats.submissions)
                        .sum()
                };
                assert_eq!(submissions(Phase::Prefill) > 0, prefill > 0, "{label}");
                assert_eq!(submissions(Phase::Decode) > 0, decode > 0, "{label}");
                assert_eq!(
                    submissions(Phase::Prefill) + submissions(Phase::Decode),
                    gpu.stats().submissions,
                    "{label}"
                );
                for r in gpu.cpu_records_taken() {
                    let percent = match r.phase {
                        Phase::Prefill => prefill,
                        Phase::Decode => decode,
                    };
                    assert!(percent > 0 || r.reason.is_empty(), "{label}: {r:?}");
                }
            }
        }
    }
}

#[test]
fn a_phase_that_wants_the_gpu_names_every_fallback() {
    let bytes = models::mixed_llama();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let run = |fault, config| {
        let gpu = GpuBackend::new(&*cpu, Sim::new(fault), config).unwrap();
        platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
        generate_loaded(&model, &gpu, &PROMPT);
        let records = gpu.cpu_records_taken();
        records.iter().map(|r| r.reason).collect::<Vec<_>>()
    };
    // Without records the fallbacks are still counted.
    let plain = Config {
        record: false,
        all_types: false,
        ..phase_config(100, 0)
    };
    let reasons = run(Fault::None, plain);
    assert!(reasons.contains(&"type needs --gpu-all"), "{reasons:?}");
    assert!(reasons.iter().all(|r| !r.is_empty()), "{reasons:?}");
    let reasons = run(Fault::Timeout(1), phase_config(100, 100));
    assert!(reasons.contains(&"the GPU was turned off"), "{reasons:?}");
}

#[test]
fn turning_off_frees_the_weights_unless_a_submission_may_be_running() {
    let bytes = models::mixed_llama();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let want = generate(&bytes, &*cpu, &PROMPT);
    for (fault, frees) in [(Fault::Hot(2), true), (Fault::Timeout(2), false)] {
        let gpu = GpuBackend::new(&*cpu, Sim::new(fault), all_types()).unwrap();
        platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
        assert_eq!(generate_loaded(&model, &gpu, &PROMPT), want, "{fault:?}");
        assert!(gpu.is_off());
        let freed = gpu.with_device(|d| d.freed);
        let expected = if frees { 2 * gpu.stats().matrices } else { 0 };
        assert_eq!(freed, expected, "{fault:?}");
    }
}

#[test]
fn weights_that_do_not_fit_are_refused_before_anything_is_allocated() {
    use platform_hosted::gpu::{admit_model, upload_model, GPU_RESERVE_BYTES};
    let bytes = models::mixed_llama();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
    let before = gpu.with_device(|d| d.allocs);
    let error = admit_model(
        &gpu,
        &model,
        Ternary::Tq1,
        Some(GPU_RESERVE_BYTES + 4096),
        None,
    )
    .unwrap_err();
    assert!(
        error.contains(&format!("{}", GPU_RESERVE_BYTES + 4096)),
        "{error}"
    );
    assert_eq!(gpu.with_device(|d| d.allocs), before);
    assert!(admit_model(&gpu, &model, Ternary::Tq1, Some(u64::MAX), None).is_ok());
    assert!(admit_model(&gpu, &model, Ternary::Tq1, None, None).is_ok());
    // What was planned is what the upload allocates, rounded up to pages.
    let need: u64 = error
        .split_whitespace()
        .find_map(|w| w.parse().ok())
        .unwrap();
    upload_model(&gpu, &model, |_| {}).unwrap();
    let stats = gpu.stats();
    assert!(need >= stats.weight_bytes, "{need} {stats:?}");
    assert!(need <= stats.weight_bytes + 2 * 4096 * stats.matrices);
}

#[test]
fn balancing_moves_the_share_and_not_the_tokens() {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    let want = generate(&ternary, &*cpu(), &PROMPT);
    let (check, mismatches) = check_config();
    let config = Config {
        check: check.check,
        balance: true,
        record: true,
        ..shared_config(50)
    };
    let got = offloaded(&ternary, Fault::None, config, &PROMPT);
    assert_eq!(got.output, want);
    assert!(!got.off);
    assert!(mismatches.lock().unwrap().is_empty());
    assert!(got.stats.shared_rows > 0);
}

/// What one decoded token costs once equal inputs are batched: per layer one
/// submission for Q/K/V, one for O, one for gate/up and one for down. Further
/// batching would need one operation's output on the GPU for the next.
#[test]
fn a_decoded_token_takes_one_submission_per_group_of_equal_inputs() {
    let bytes = models::mixed_llama();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), phase_config(0, 100)).unwrap();
    platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
    generate_loaded(&model, &gpu, &PROMPT);
    let records = gpu.gpu_records();
    let sum = |f: fn(&Stats) -> u64| -> u64 { records.iter().map(|r| f(&r.stats)).sum() };
    let calls: u64 = records.iter().map(|r| r.calls).sum();
    let per_token = sum(|s| s.submissions) / STEPS as u64;
    eprintln!(
        "per token: {per_token} submissions, {} calls, {} dispatches",
        calls / STEPS as u64,
        sum(|s| s.dispatches) / STEPS as u64
    );
    // Two layers, four groups each; the head stays on the CPU.
    assert_eq!(per_token, 8);
}

fn t2_config() -> Config {
    Config {
        ternary: Ternary::T2,
        ..all_types()
    }
}

/// Every row count around the group of four, and more than one workgroup.
#[test]
fn the_two_bit_layout_gives_the_reference_words() {
    let cpu = cpu();
    for (rows, cols) in [(4, 256), (5, 256), (7, 512), (66, 256), (261, 1024)] {
        let data = models::matrix_bytes(3, GgmlType::TQ1_0, rows, cols);
        let w = WeightMatrix::new(GgmlType::TQ1_0, rows, cols, &data).unwrap();
        for tokens in [1usize, 2, 3, 7] {
            let (x, q) = activations(tokens, cols, true);
            let mut want = vec![0.0; tokens * rows];
            backend_scalar::Scalar.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut want);
            for (share, loads) in [100, 50]
                .into_iter()
                .flat_map(|s| [Loads::Texel, Loads::Global, Loads::TexelBatches].map(|l| (s, l)))
            {
                let config = Config {
                    prefill_percent: share,
                    decode_percent: share,
                    loads,
                    ..t2_config()
                };
                let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), config).unwrap();
                let on = gpu.upload(&w);
                let mut got = vec![0.0; tokens * rows];
                let first = gpu.start_matmul(&w, &x, None, Some(&q), tokens);
                if first > 0 {
                    assert_eq!(first % 4, 0);
                    for (t, out) in got.chunks_mut(rows).enumerate() {
                        let mut rest = vec![0.0; rows - first];
                        let x = &x[t * cols..][..cols];
                        let q = &q[t * cols / 256 * 292..][..cols / 256 * 292];
                        cpu.matmul(&w, x, None, Some(q), 1, first..rows, &mut rest);
                        out[first..].copy_from_slice(&rest);
                    }
                    assert!(gpu.finish_matmul(&w, &x, None, Some(&q), tokens, &mut got));
                } else {
                    gpu.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut got);
                }
                assert!(!gpu.is_off());
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{rows}x{cols}, {tokens} tokens, {share}% {loads:?}"
                );
                if on {
                    assert!(gpu.stats().gpu_calls == 1, "{rows} {share}");
                    let texel = match loads {
                        Loads::Texel | Loads::Q4Texel => true,
                        Loads::Global => false,
                        Loads::TexelBatches => tokens > 1,
                    };
                    let seen = gpu.with_device(|d| d.texel_dispatches);
                    assert_eq!(seen > 0, texel, "{loads:?}, {tokens} tokens");
                }
            }
        }
    }
}

#[test]
fn both_layouts_give_the_same_tokens_at_every_share_and_with_faults() {
    let bytes = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    for share in [25, 50, 60, 100] {
        let (check, mismatches) = check_config();
        let config = Config {
            check: check.check,
            prefill_percent: share,
            decode_percent: share,
            ..t2_config()
        };
        let got = offloaded(&bytes, Fault::None, config, &PROMPT);
        assert_eq!(got.output, want, "{share}");
        assert!(!got.off, "{share}");
        assert!(mismatches.lock().unwrap().is_empty(), "{share}");
    }
    for (share, loads) in [(50, Loads::Texel), (100, Loads::Texel), (50, Loads::Global)] {
        let config = || Config {
            prefill_percent: share,
            decode_percent: share,
            loads,
            ..t2_config()
        };
        let clean = offloaded(&bytes, Fault::None, config(), &PROMPT);
        assert_eq!(clean.output, want);
        for n in 1..=clean.stats.submissions.min(12) {
            for fault in [
                Fault::Timeout(n),
                Fault::NoFence(n),
                Fault::NoMarker(n),
                Fault::Hot(n),
            ] {
                let got = offloaded(&bytes, fault, config(), &PROMPT);
                assert_eq!(got.output, want, "{share} {fault:?}");
                assert!(got.off, "{share} {fault:?}");
            }
        }
        for n in 3..=clean.allocs {
            let got = offloaded(&bytes, Fault::Alloc(n), config(), &PROMPT);
            assert_eq!(got.output, want, "{share} allocation {n}");
        }
    }
}

/// One upload serves two shares: rows up to the larger, each phase its own.
#[test]
fn two_shares_give_the_same_tokens_with_faults_and_keep_the_rows_between() {
    let bytes = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    for (prefill, decode) in [(50, 60), (60, 50), (55, 100), (100, 60)] {
        let config = || Config {
            prefill_percent: prefill,
            decode_percent: decode,
            ..t2_config()
        };
        let clean = offloaded(&bytes, Fault::None, config(), &PROMPT);
        assert_eq!(clean.output, want, "{prefill}/{decode}");
        assert!(!clean.off);
        for n in 1..=clean.stats.submissions.min(10) {
            for fault in [
                Fault::Timeout(n),
                Fault::NoFence(n),
                Fault::NoMarker(n),
                Fault::Hot(n),
            ] {
                let got = offloaded(&bytes, fault, config(), &PROMPT);
                assert_eq!(got.output, want, "{prefill}/{decode} {fault:?}");
                assert!(got.off, "{prefill}/{decode} {fault:?}");
            }
        }
    }
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let kept = |prefill, decode| {
        let config = Config {
            prefill_percent: prefill,
            decode_percent: decode,
            ..t2_config()
        };
        let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), config).unwrap();
        platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
        (gpu.kept_bytes(), gpu.stats().weight_bytes)
    };
    let (none, at_60) = kept(60, 60);
    let (some, both) = kept(50, 60);
    assert_eq!(none, 0);
    assert!(some > 0);
    // The GPU holds the larger share once.
    assert_eq!(both, at_60);
}

/// The CPU backend, noting the first row of every matmul by matrix data.
#[derive(Default)]
struct Watched(Mutex<Vec<(usize, usize)>>);

struct Watch<'a>(&'a dyn Backend, &'a Watched);

impl Backend for Watch<'_> {
    fn lost(&self) -> bool {
        self.0.lost()
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &compute::Activation<'_>,
        rows: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        let at = (w.data().as_ptr() as usize, rows.start);
        self.1 .0.lock().unwrap().push(at);
        self.0.matvec(w, x, rows, out);
    }
    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        let at = (w.data().as_ptr() as usize, rows.start);
        self.1 .0.lock().unwrap().push(at);
        self.0.matmul(w, x, xq, xq_k, tokens, rows, out);
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.0.quantize_row_q8_0(x, out);
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.0.quantize_row_q8_k(x, out);
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.0.rmsnorm(out, x, weight, eps);
    }
    fn softmax(&self, x: &mut [f32]) {
        self.0.softmax(x);
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.0.silu_mul(gate, up);
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.0.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.0.axpy(a, x, y);
    }
}

/// The pages of the rows the GPU takes in both phases are dropped for good: no
/// matmul on the CPU may start inside them while the GPU is on. The backend's
/// matmuls are the only readers of matrix data.
#[test]
fn the_cpu_never_reads_the_rows_whose_pages_are_dropped() {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    for (name, bytes) in [("qwen35", ternary), ("llama", models::mixed_llama())] {
        for (layout, prefill, decode) in [
            (Ternary::Tq1, 50, 50),
            (Ternary::T2, 50, 50),
            (Ternary::T2, 50, 60),
        ] {
            let cpu = cpu();
            let watched = Watched::default();
            let watch = Watch(&*cpu, &watched);
            let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
            let model = Model::load(&gguf).unwrap();
            let config = Config {
                ternary: layout,
                prefill_percent: prefill,
                decode_percent: decode,
                ..all_types()
            };
            let gpu = GpuBackend::new(&watch, Sim::new(Fault::None), config).unwrap();
            // The dropped range of each matrix, by its data's address.
            let mut dropped = std::collections::HashMap::new();
            platform_hosted::gpu::upload_model(&gpu, &model, |data| {
                dropped.insert(data.as_ptr() as usize, data.len());
            })
            .unwrap();
            assert!(dropped.values().any(|&n| n > 0), "{name}");
            let tokens = generate_loaded(&model, &gpu, &PROMPT);
            assert_eq!(tokens, generate(&bytes, &*self::cpu(), &PROMPT), "{name}");
            assert!(!gpu.is_off());
            let calls = watched.0.lock().unwrap();
            let mut seen = 0;
            for &(data, first) in calls.iter() {
                let Some(&len) = dropped.get(&data) else {
                    continue;
                };
                let same = |m: &WeightMatrix<'_>| m.data().as_ptr() as usize == data;
                let mut rows = None;
                model
                    .for_each_projection_matrix(&mut |m| {
                        if same(m) {
                            rows = Some((m.data().len(), m.rows()));
                        }
                        Ok(())
                    })
                    .unwrap();
                model.for_each_shared_input(&mut |mats| {
                    if let Some(m) = mats.iter().find(|m| same(m)) {
                        rows = Some((m.data().len(), m.rows()));
                    }
                });
                let (bytes_all, rows) = rows.unwrap();
                let first_byte = bytes_all / rows * first;
                assert!(
                    len == 0 || first_byte >= len,
                    "{name} {layout:?}: row {first} of {rows} read, {len} bytes dropped"
                );
                seen += 1;
            }
            assert!(seen > 0, "{name}");
        }
    }
}

#[test]
fn admission_counts_the_two_bit_layout() {
    use platform_hosted::gpu::{admit_model, TernaryChoice, GPU_RESERVE_BYTES};
    let bytes = tq1_fixture::Tq1Fixture {
        rotated: false,
        split: false,
        f32_output: false,
    }
    .build();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
    let need = |ternary| -> u64 {
        let error = admit_model(&gpu, &model, ternary, Some(0), None).unwrap_err();
        error
            .split_whitespace()
            .find_map(|w| w.parse().ok())
            .unwrap()
    };
    let (tq1, t2) = (need(Ternary::Tq1), need(Ternary::T2));
    assert!(t2 > tq1, "{t2} {tq1}");
    let pick = |available| TernaryChoice::Auto.pick(&gpu, &model, Some(available));
    assert_eq!(pick(GPU_RESERVE_BYTES + t2), Ternary::T2);
    assert_eq!(pick(GPU_RESERVE_BYTES + t2 - 1), Ternary::Tq1);
    assert_eq!(TernaryChoice::Auto.pick(&gpu, &model, None), Ternary::T2);
}

#[test]
fn both_q4_layouts_give_the_reference_words_with_each_load_strategy() {
    let cpu = cpu();
    let cols = 4096;
    for rows in [64, gpu_offload::Q4R4_MIN_WEIGHTS / cols + 3] {
        let data = models::matrix_bytes(5, GgmlType::Q4_0, rows, cols);
        let w = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &data).unwrap();
        for loads in [Loads::Texel, Loads::Q4Texel] {
            for tokens in [1usize, 3] {
                let (x, q) = activations(tokens, cols, false);
                let mut want = vec![0.0; tokens * rows];
                backend_scalar::Scalar.matmul(&w, &x, Some(&q), None, tokens, 0..rows, &mut want);
                let gpu = GpuBackend::new(
                    &*cpu,
                    Sim::new(Fault::None),
                    Config {
                        loads,
                        ..all_types()
                    },
                )
                .unwrap();
                assert!(gpu.upload(&w));
                let mut got = vec![0.0; tokens * rows];
                gpu.matmul(&w, &x, Some(&q), None, tokens, 0..rows, &mut got);
                assert!(!gpu.is_off());
                assert_eq!(
                    gpu.with_device(|d| d.texel_dispatches) > 0,
                    tokens == 1 && loads == Loads::Q4Texel
                );
                assert_eq!(gpu.stats().gpu_calls, 1);
                assert_eq!(bits(&got), bits(&want), "{tokens} tokens");
            }
        }
    }
}

/// The four-token batch kernel at every remainder, over more than one of its
/// 512-row workgroups.
#[test]
fn token_counts_around_multiples_of_four_stay_exact() {
    let cpu = cpu();
    let (rows, cols) = (517, 256);
    let data = models::matrix_bytes(9, GgmlType::TQ1_0, rows, cols);
    let w = WeightMatrix::new(GgmlType::TQ1_0, rows, cols, &data).unwrap();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), t2_config()).unwrap();
    assert!(gpu.upload(&w));
    for tokens in (1..=9).chain(61..=65) {
        let (x, q) = activations(tokens, cols, true);
        let mut want = vec![0.0; tokens * rows];
        backend_scalar::Scalar.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut want);
        let mut got = vec![0.0; tokens * rows];
        gpu.matmul(&w, &x, None, Some(&q), tokens, 0..rows, &mut got);
        assert!(!gpu.is_off());
        assert_eq!(bits(&got), bits(&want), "{tokens} tokens");
    }
    assert_eq!(gpu.stats().gpu_calls, 14);
}

#[test]
fn reading_the_sensors_beside_the_gpu_changes_no_word_and_still_stops() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    for fault in [
        Fault::None,
        Fault::Hot(1),
        Fault::Hot(7),
        Fault::Unreadable(3),
        Fault::Timeout(1),
        Fault::Timeout(7),
        Fault::NoFence(7),
    ] {
        let cpu = cpu();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let gpu = GpuBackend::new(&*cpu, Sim::new(fault), all_types()).unwrap();
        gpu.set_heat_beside(true);
        platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
        assert_eq!(generate_loaded(&model, &gpu, &PROMPT), want, "{fault:?}");
        assert_eq!(gpu.is_off(), fault != Fault::None, "{fault:?}");
    }
}

#[test]
fn the_choice_leaves_small_matrices_to_the_cpu() {
    let bytes = models::mixed_llama();
    let want = generate(&bytes, &*cpu(), &PROMPT);
    let cpu = cpu();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let gpu = GpuBackend::new(&*cpu, Sim::new(Fault::None), all_types()).unwrap();
    gpu.set_choice(true);
    platform_hosted::gpu::upload_model(&gpu, &model, |_| {}).unwrap();
    assert_eq!(generate_loaded(&model, &gpu, &PROMPT), want);
    assert_eq!(gpu.stats().submissions, 0);
}
