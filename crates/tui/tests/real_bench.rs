//! Host integration test: drives the real TUI benchmark adapter through the
//! `BenchRunner` trait with a tiny synthetic GGUF model and validates the
//! emitted JSON with benchcmp's schema-v1 parser.

use backend_scalar::Scalar;
use benchmark::prompt_sha256;
use benchmark::thermal_guard::{NoSensorPolicy, ThermalPolicy};
use compute::Backend;
use inference_core::{Model, SamplerConfig};
use model_format::{Gguf, Limits};
use platform_api::{BootEnvironment, Clock, CpuFeatures, InlinePool, PlatformInfo, ThermalSensor};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use tokenizer::Tokenizer;
use tui::bench::{evidence_for_boot_env, BenchModel, RealBenchRunner};
use tui::engine::{BenchRequest, BenchRunner, BenchStatus};

struct TestClock(AtomicU64);

impl TestClock {
    fn new() -> Self {
        Self(AtomicU64::new(1_000_000))
    }
}

impl Clock for TestClock {
    fn now_ns(&self) -> u64 {
        self.0.fetch_add(10_000, Ordering::Relaxed)
    }
}

static POOL: InlinePool = InlinePool;
static BACKEND: Scalar = Scalar;

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kv_header(out: &mut Vec<u8>, key: &str, ty: u32) {
    push_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}
fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    kv_header(out, key, 8);
    push_str(out, val);
}
fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    kv_header(out, key, 4);
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    kv_header(out, key, 6);
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_bool(out: &mut Vec<u8>, key: &str, val: bool) {
    kv_header(out, key, 7);
    out.push(val as u8);
}
fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}
fn kv_f32_array(out: &mut Vec<u8>, key: &str, vals: &[f32]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn kv_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

/// Without an embedded tokenizer GGUF header the model loader cannot infer
/// vocab_size, so this writes the same tiny tensor set as the benchmark
/// tests plus a minimal SPM tokenizer (9 base tokens + 256 byte tokens).
fn tiny_gguf() -> Vec<u8> {
    let mut toks: Vec<String> = [
        "<unk>",
        "<s>",
        "</s>",
        "\u{2581}",
        "\u{2581}h",
        "\u{2581}he",
        "\u{2581}hel",
        "\u{2581}hell",
        "\u{2581}hello",
    ]
    .iter()
    .map(|s| String::from(*s))
    .collect();
    let mut kinds = vec![2i32, 3, 3, 1, 1, 1, 1, 1, 1];
    let mut scores = vec![0.0f32, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -2.0, -1.5];
    for b in 0..=255u16 {
        toks.push(format!("<0x{:02X}>", b));
        kinds.push(6);
        scores.push(0.0);
    }
    let vocab = toks.len();

    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "llama");
    kv_str(&mut kv, "tokenizer.ggml.model", "llama");
    kv_str_array(&mut kv, "tokenizer.ggml.tokens", &toks);
    kv_f32_array(&mut kv, "tokenizer.ggml.scores", &scores);
    kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &kinds);
    kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1);
    kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2);
    kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
    kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", false);
    kv_u32(&mut kv, "llama.embedding_length", 2);
    kv_u32(&mut kv, "llama.feed_forward_length", 4);
    kv_u32(&mut kv, "llama.block_count", 1);
    kv_u32(&mut kv, "llama.attention.head_count", 1);
    kv_u32(&mut kv, "llama.attention.head_count_kv", 1);
    kv_u32(&mut kv, "llama.context_length", 128);
    kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_u32(&mut kv, "llama.rope.dimension_count", 2);

    struct T {
        name: &'static str,
        dims: [u64; 2],
        n_dims: u32,
        fill: f32,
    }
    let tensors = [
        T {
            name: "token_embd.weight",
            dims: [2, vocab as u64],
            n_dims: 2,
            fill: 0.02,
        },
        T {
            name: "output_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.attn_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.attn_q.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_k.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_v.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_output.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.ffn_gate.weight",
            dims: [2, 4],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_up.weight",
            dims: [2, 4],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_down.weight",
            dims: [4, 2],
            n_dims: 2,
            fill: 0.03,
        },
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&17u64.to_le_bytes());
    out.extend_from_slice(&kv);

    let mut offset = 0u64;
    let mut sizes = Vec::new();
    for t in &tensors {
        push_str(&mut out, t.name);
        out.extend_from_slice(&t.n_dims.to_le_bytes());
        for d in t.dims.iter().take(t.n_dims as usize) {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&offset.to_le_bytes());
        let elems: u64 = t.dims.iter().take(t.n_dims as usize).product();
        let bytes = elems * 4;
        sizes.push((elems, bytes, t.fill));
        offset = (offset + bytes).next_multiple_of(32);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (elems, bytes, fill) in sizes {
        for _ in 0..elems {
            out.extend_from_slice(&fill.to_le_bytes());
        }
        let pad = (bytes as usize).next_multiple_of(32) - bytes as usize;
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    out
}

struct Fixture {
    model: &'static Model<'static>,
    tokenizer: Tokenizer,
    model_sha256: String,
}

fn fixture() -> Fixture {
    let bytes: &'static [u8] = Box::leak(tiny_gguf().into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model = Model::load(&gguf).unwrap();
    drop(gguf);
    let model: &'static Model<'static> = Box::leak(Box::new(model));
    let mut hash = benchmark::sha256::Sha256::new();
    hash.update(bytes);
    let model_sha256 = benchmark::sha256::hex(&hash.finalize());
    Fixture {
        model,
        tokenizer,
        model_sha256,
    }
}

fn platform(boot_env: BootEnvironment) -> PlatformInfo {
    PlatformInfo {
        device: "test-host",
        boot_env,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: Some(64 * 1024 * 1024),
    }
}

fn runner_with(boot_env: BootEnvironment, budget: u64) -> RealBenchRunner {
    let fx = fixture();
    let clock: &'static TestClock = Box::leak(Box::new(TestClock::new()));
    // Sensorless host runs use the explicit bounded no-sensor opt-in, as the
    // QEMU launch scripts do; the default policy remains fail-closed.
    let policy = ThermalPolicy::default().with_no_sensor(NoSensorPolicy::BOUNDED_DEFAULT);
    let mut runner = RealBenchRunner::new(platform(boot_env), clock, &POOL)
        .with_memory_budget(budget)
        .with_thermal_policy(policy);
    runner.add_backend(&BACKEND);
    runner.add_model(BenchModel {
        name: String::from("tiny.gguf"),
        model: fx.model,
        tokenizer: fx.tokenizer,
        model_sha256: fx.model_sha256,
        model_arch: String::from("llama"),
        quantization: String::from("f32"),
        model_load_ns: Some(1234),
    });
    runner
}

fn runner_custom(
    clock: &'static dyn Clock,
    sensor: &'static dyn ThermalSensor,
    policy: ThermalPolicy,
) -> RealBenchRunner {
    let fx = fixture();
    let mut runner = RealBenchRunner::new(platform(BootEnvironment::MacosHosted), clock, &POOL)
        .with_memory_budget(64 * 1024 * 1024)
        .with_thermal_policy(policy)
        .with_thermal(sensor);
    runner.add_backend(&BACKEND);
    runner.add_model(BenchModel {
        name: String::from("tiny.gguf"),
        model: fx.model,
        tokenizer: fx.tokenizer,
        model_sha256: fx.model_sha256,
        model_arch: String::from("llama"),
        quantization: String::from("f32"),
        model_load_ns: Some(1234),
    });
    runner
}

struct JumpClock {
    now: AtomicU64,
    step: u64,
}

impl JumpClock {
    fn new(start: u64, step: u64) -> Self {
        Self {
            now: AtomicU64::new(start),
            step,
        }
    }
}

impl Clock for JumpClock {
    fn now_ns(&self) -> u64 {
        self.now.fetch_add(self.step, Ordering::Relaxed)
    }
}

struct CoolSensor;

impl ThermalSensor for CoolSensor {
    fn read_millicelsius(&self) -> Option<i32> {
        Some(30_000)
    }
}

static COOL_SENSOR: CoolSensor = CoolSensor;

struct SwitchSensor(AtomicI32);

impl ThermalSensor for SwitchSensor {
    fn read_millicelsius(&self) -> Option<i32> {
        Some(self.0.load(Ordering::Relaxed))
    }
}

fn request() -> BenchRequest {
    BenchRequest {
        model_name: String::from("tiny.gguf"),
        backend: String::from(Scalar.name()),
        context_len: 32,
        prompt_tokens: 8,
        output_tokens: 4,
        workers: 1,
        measured_runs: 2,
        warmup_runs: 1,
        stop_at_eos: false,
        ui_enabled: true,
        sampler: SamplerConfig::GREEDY,
    }
}

fn drive_to_finish(runner: &mut RealBenchRunner) -> (usize, bool, bool, tui::engine::BenchResult) {
    let mut calls = 0usize;
    let mut saw_prefill = false;
    let mut saw_decode = false;
    loop {
        calls += 1;
        assert!(calls < 100_000, "benchmark did not finish");
        match runner.step(calls as u64 * 1_000_000) {
            BenchStatus::Running { phase, .. } => {
                if phase.contains("prefill") {
                    saw_prefill = true;
                }
                if phase.contains("decode") {
                    saw_decode = true;
                }
            }
            BenchStatus::Finished(result) => return (calls, saw_prefill, saw_decode, result),
            BenchStatus::Failed(msg) => panic!("benchmark failed: {msg}"),
            BenchStatus::Cancelled => panic!("unexpected cancellation"),
            BenchStatus::Idle => panic!("unexpected idle"),
        }
    }
}

#[test]
fn the_benchmark_runs_with_the_kv_type_it_is_given() {
    use inference_core::KvType;
    for (kv, name) in [(KvType::F32, "f32"), (KvType::F16, "f16")] {
        let mut runner =
            runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024).with_kv_type(kv);
        runner.start(&request()).expect("start");
        let (.., result) = drive_to_finish(&mut runner);
        let want = format!("\"kv_type\":\"{name}\"");
        assert!(
            result.record_json.contains(&want),
            "{want} not in {}",
            result.record_json
        );
    }
}

#[test]
fn real_bench_runner_completes_through_trait_and_parses_as_current_schema() {
    let mut runner = runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024);
    runner.start(&request()).expect("start valid request");
    let (calls, saw_prefill, saw_decode, result) = drive_to_finish(&mut runner);
    assert!(
        calls > 1,
        "runner must yield one bounded unit per step, got {calls}"
    );
    assert!(saw_prefill && saw_decode);
    assert!(!result.summary.is_empty());

    let parsed = benchcmp::record::Record::from_json_str("real-bench.json", &result.record_json)
        .expect("benchcmp parses RealBenchRunner record");
    assert_eq!(parsed.schema_version, u64::from(benchmark::SCHEMA_VERSION));
    assert_eq!(parsed.device, "test-host");
    assert_eq!(parsed.boot_env, "macos-hosted");
    assert_eq!(parsed.evidence, "host-development");
    assert_eq!(parsed.backend, "scalar");
    assert!(parsed.config.ui_enabled);
    assert_eq!(parsed.config.context_len, 32);
    assert_eq!(parsed.config.workers, 1);
    assert_eq!(parsed.config.prompt_tokens.len(), 8);
    assert_eq!(parsed.config.output_tokens, 4);
    assert_eq!(parsed.config.warmup_runs, 1);
    assert_eq!(parsed.config.measured_runs, 2);
    assert_eq!(
        parsed.prompt_sha256,
        prompt_sha256(&parsed.config.prompt_tokens)
    );
    assert_eq!(parsed.model_sha256.len(), 64);
    assert_eq!(parsed.runs.len(), 2);
    for run in &parsed.runs {
        assert_eq!(run.generated.len(), 4);
        assert_eq!(run.token_latencies_ns.len(), 3);
        assert!(!run.cancelled);
    }
    assert_eq!(parsed.runs[0].generated, parsed.runs[1].generated);
    assert_eq!(parsed.failure, None);
    // After finishing the runner is idle again.
    assert_eq!(runner.step(1), BenchStatus::Idle);
}

#[test]
fn evidence_and_ui_flag_are_recorded_without_upgrade() {
    assert_eq!(
        evidence_for_boot_env(BootEnvironment::MacosHosted),
        benchmark::EvidenceLevel::HostDevelopment
    );
    assert_eq!(
        evidence_for_boot_env(BootEnvironment::LinuxHosted),
        benchmark::EvidenceLevel::HostDevelopment
    );
    assert_eq!(
        evidence_for_boot_env(BootEnvironment::AndroidHosted),
        benchmark::EvidenceLevel::HostDevelopment
    );
    for env in [
        BootEnvironment::UefiApplication,
        BootEnvironment::UefiExitedBootServices,
    ] {
        assert_eq!(
            evidence_for_boot_env(env),
            benchmark::EvidenceLevel::HostDevelopment
        );
    }
    assert_eq!(
        evidence_for_boot_env(BootEnvironment::QemuVirt),
        benchmark::EvidenceLevel::Emulated
    );
    assert_eq!(
        evidence_for_boot_env(BootEnvironment::PhysicalBareMetal),
        benchmark::EvidenceLevel::PhysicalDevice
    );

    let cases = [
        (BootEnvironment::QemuVirt, "qemu-virt", "emulated"),
        (
            BootEnvironment::PhysicalBareMetal,
            "physical-bare-metal",
            "physical-device",
        ),
    ];
    for (env, boot_env_str, evidence) in cases {
        let mut runner = runner_with(env, 64 * 1024 * 1024);
        let mut req = request();
        req.ui_enabled = false;
        req.measured_runs = 1;
        req.warmup_runs = 0;
        req.output_tokens = 2;
        req.prompt_tokens = 4;
        req.context_len = 16;
        runner.start(&req).expect("start");
        let (_, _, _, result) = drive_to_finish(&mut runner);
        let parsed =
            benchcmp::record::Record::from_json_str("evidence.json", &result.record_json).unwrap();
        assert_eq!(parsed.boot_env, boot_env_str);
        assert_eq!(parsed.evidence, evidence);
        assert!(!parsed.config.ui_enabled);
    }
}

#[test]
fn request_validation_rejects_invalid_combinations() {
    let mut runner = runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024);

    let mut ctx_too_large = request();
    ctx_too_large.context_len = 129; // model max_seq_len is 128
    let err = runner.start(&ctx_too_large).unwrap_err();
    assert!(err.contains("exceeds model limit"), "{err}");

    let mut workers_too_many = request();
    workers_too_many.workers = 2; // pool has 1 worker
    let err = runner.start(&workers_too_many).unwrap_err();
    assert!(err.contains("workers"), "{err}");

    let mut missing_model = request();
    missing_model.model_name = String::from("not-loaded.gguf");
    let err = runner.start(&missing_model).unwrap_err();
    assert!(err.contains("model not available"), "{err}");

    let mut missing_backend = request();
    missing_backend.backend = String::from("aarch64");
    let err = runner.start(&missing_backend).unwrap_err();
    assert!(err.contains("backend not available"), "{err}");

    let mut too_long = request();
    too_long.context_len = 8;
    too_long.prompt_tokens = 8;
    too_long.output_tokens = 4;
    let err = runner.start(&too_long).unwrap_err();
    assert!(err.contains("exceeds context"), "{err}");

    let mut zero_prompt = request();
    zero_prompt.prompt_tokens = 0;
    let err = runner.start(&zero_prompt).unwrap_err();
    assert!(err.contains("prompt"), "{err}");

    let mut zero_reps = request();
    zero_reps.measured_runs = 0;
    let err = runner.start(&zero_reps).unwrap_err();
    assert!(err.contains("measured"), "{err}");

    // A valid request still starts after rejected ones.
    runner
        .start(&request())
        .expect("valid request after errors");
}

#[test]
fn memory_budget_failure_is_reported_as_failed_not_oom() {
    let mut runner = runner_with(BootEnvironment::MacosHosted, 1);
    let mut req = request();
    req.measured_runs = 1;
    req.warmup_runs = 0;
    req.output_tokens = 2;
    req.prompt_tokens = 4;
    req.context_len = 16;
    runner.start(&req).expect("request config is valid");
    let status = runner.step(1_000_000);
    match status {
        BenchStatus::Failed(msg) => {
            assert!(msg.contains("OutOfMemoryBudget"), "{msg}");
        }
        other => panic!("expected Failed, got {other:?}"),
    }
    assert_eq!(runner.step(2_000_000), BenchStatus::Idle);
}

#[test]
fn cancel_drops_active_session_and_allows_restart() {
    let mut runner = runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024);
    let mut req = request();
    req.output_tokens = 16;
    req.measured_runs = 1;
    req.warmup_runs = 0;
    req.context_len = 64;
    runner.start(&req).expect("start");
    assert!(matches!(
        runner.step(1_000_000),
        BenchStatus::Running { .. }
    ));
    runner.cancel();
    assert_eq!(runner.step(2_000_000), BenchStatus::Cancelled);
    runner.start(&req).expect("restart after cancel");
    runner.cancel();
    assert_eq!(runner.step(3_000_000), BenchStatus::Cancelled);
}

#[test]
fn validated_sensor_benchmark_is_not_capped_at_30s() {
    let start = 1_000_000u64;
    let clock: &'static JumpClock = Box::leak(Box::new(JumpClock::new(start, 7_000_000_000)));
    let mut runner = runner_custom(clock, &COOL_SENSOR, ThermalPolicy::default());
    runner.start(&request()).expect("start with cool sensor");
    let (_, _, _, result) = drive_to_finish(&mut runner);
    let elapsed = clock.now.load(Ordering::Relaxed).saturating_sub(start);
    assert!(
        elapsed > 30_000_000_000,
        "benchmark must run past the old 30 s cap with a validated sensor (elapsed {elapsed} ns)"
    );
    assert!(!result.summary.is_empty());
}

#[test]
fn validated_sensor_thermal_stop_records_reason() {
    let sensor: &'static SwitchSensor = Box::leak(Box::new(SwitchSensor(AtomicI32::new(30_000))));
    let clock: &'static JumpClock = Box::leak(Box::new(JumpClock::new(1_000_000, 2_000_000_000)));
    let mut runner = runner_custom(clock, sensor, ThermalPolicy::default());
    runner.start(&request()).expect("start cool");
    sensor.0.store(90_000, Ordering::Relaxed); // over the 70 C emergency stop
    let mut outcome = None;
    for i in 0..1000 {
        match runner.step(1_000_000 * (i + 1)) {
            BenchStatus::Running { .. } => {}
            other => {
                outcome = Some(other);
                break;
            }
        }
    }
    match outcome.expect("benchmark must end") {
        BenchStatus::Failed(msg) => {
            assert_eq!(msg, "thermal stop: OverTemperature", "unexpected: {msg}");
        }
        other => panic!("expected Failed thermal stop, got {other:?}"),
    }
    assert_eq!(runner.step(1), BenchStatus::Idle);
}

#[test]
fn sensorless_benchmark_is_fail_closed_without_explicit_opt_in() {
    let fx = fixture();
    let clock: &'static TestClock = Box::leak(Box::new(TestClock::new()));
    let mut runner = RealBenchRunner::new(platform(BootEnvironment::MacosHosted), clock, &POOL)
        .with_memory_budget(64 * 1024 * 1024);
    runner.add_backend(&BACKEND);
    runner.add_model(BenchModel {
        name: String::from("tiny.gguf"),
        model: fx.model,
        tokenizer: fx.tokenizer,
        model_sha256: fx.model_sha256,
        model_arch: String::from("llama"),
        quantization: String::from("f32"),
        model_load_ns: Some(1234),
    });
    let err = runner.start(&request()).unwrap_err();
    assert!(err.contains("thermal refused: NoSensor"), "{err}");
}

#[test]
fn a_cancel_from_between_the_layers_ends_the_run_and_the_next_one_works() {
    let mut runner = runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024);
    runner.start(&request()).expect("start");
    let mut asked = 0;
    let status = loop {
        let status = runner.step_polled(1, &mut || {
            asked += 1;
            true
        });
        if !matches!(status, BenchStatus::Running { .. }) || asked > 0 {
            break status;
        }
    };
    assert!(asked > 0, "the step asked between its layers");
    assert_eq!(status, BenchStatus::Cancelled);
    assert_eq!(runner.step(2), BenchStatus::Idle);
    runner.start(&request()).expect("start again");
    let (_, _, _, result) = drive_to_finish(&mut runner);
    assert!(!result.summary.is_empty());
}

#[test]
fn a_benchmark_without_room_for_its_session_says_so() {
    let mut runner =
        runner_with(BootEnvironment::MacosHosted, 64 * 1024 * 1024).with_free_blocks_fn(|_| 0);
    runner.start(&request()).expect("start");
    let status = loop {
        match runner.step(1) {
            BenchStatus::Running { .. } => {}
            other => break other,
        }
    };
    let BenchStatus::Failed(message) = status else {
        panic!("{status:?}");
    };
    assert!(
        message.contains("OutOfMemoryBudget") && message.contains("lower the context"),
        "{message}"
    );
}
