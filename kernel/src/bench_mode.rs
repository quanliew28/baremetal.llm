//! Headless benchmark mode (`bmllm.mode=bench`): runs the shared benchmark
//! runner on the embedded model with QEMU-virt/Emulated metadata and prints
//! the schema-v2 JSON between `BMLLM-JSON-BEGIN` / `BMLLM-JSON-END`.

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;

use crate::board::KernelPlatform;
use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use benchmark::json::to_json;
use benchmark::prompt::build_prompt;
use benchmark::provenance::ProvenanceField;
use benchmark::runner::{build_record, RecordMeta, RunEnv, RunOutput};
use benchmark::sha256::Sha256;
use benchmark::BenchRecord;
use benchmark::{
    build_id, compiler_version, git_commit, BenchConfig, EnergyMethod, EnvironmentClass,
    EvidenceLevel,
};
use compute::Backend;
use inference_core::{Model, SamplerConfig};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{BootEnvironment, Clock, ResultSink, WorkerPool};
use telemetry::Profiler;
use tokenizer::Tokenizer;

use crate::infer::{emit_profile, profiling_enabled, time_model_select, ProfileGuard};
use crate::result_sink::SerialResultSink;
use crate::ALLOC;

const CORPUS: &str = include_str!("../../benchmarks/prompts/benchmark_corpus.txt");
const TIMING_LABEL: &str = "Emulated (QEMU TCG) — not a hardware measurement";

/// Derives the benchmark record's boot environment and evidence level from
/// the platform fact, never from a hard-coded QEMU assumption (H-A13).
pub(crate) fn boot_metadata(boot_env: BootEnvironment) -> (BootEnvironment, EvidenceLevel) {
    match boot_env {
        BootEnvironment::QemuVirt => (BootEnvironment::QemuVirt, EvidenceLevel::Emulated),
        BootEnvironment::PhysicalBareMetal => (
            BootEnvironment::PhysicalBareMetal,
            EvidenceLevel::PhysicalDevice,
        ),
        other => (other, EvidenceLevel::HostDevelopment),
    }
}

pub(crate) fn timing_label(boot_env: BootEnvironment) -> &'static str {
    match boot_env {
        BootEnvironment::QemuVirt => TIMING_LABEL,
        BootEnvironment::PhysicalBareMetal => "Physical bare metal (unvalidated thermal)",
        _ => "Host development (not a target measurement)",
    }
}
const PROMPT_TOKENS: usize = 32;
const OUTPUT_TOKENS: usize = 16;
const WARMUP_RUNS: usize = 1;
const MEASURED_RUNS: usize = 2;

pub(crate) fn target_features() -> String {
    let mut f: Vec<&str> = Vec::new();
    if cfg!(target_feature = "neon") {
        f.push("neon");
    }
    if cfg!(target_feature = "fp16") {
        f.push("fp16");
    }
    if cfg!(target_feature = "dotprod") {
        f.push("dotprod");
    }
    if cfg!(target_feature = "i8mm") {
        f.push("i8mm");
    }
    if cfg!(target_feature = "sve") {
        f.push("sve");
    }
    if f.is_empty() {
        String::from("none")
    } else {
        f.join(",")
    }
}

pub(crate) fn detect_quantization(gguf: &Gguf<'_>) -> String {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for t in gguf.tensors() {
        names.insert(t.ty.name().to_ascii_lowercase());
    }
    if names.is_empty() {
        String::from("unknown")
    } else {
        let mut out = String::new();
        for (i, n) in names.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(n);
        }
        out
    }
}

/// `bmllm.bench.<key>=<usize>` override of a benchmark work parameter.
fn bench_arg(platform: &KernelPlatform, key: &str, default: usize) -> usize {
    platform
        .bootargs()
        .and_then(|a| {
            a.split_whitespace().find_map(|t| {
                t.strip_prefix("bmllm.bench.")
                    .and_then(|t| t.strip_prefix(key))
                    .and_then(|t| t.strip_prefix('='))
            })
        })
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

/// Environment class for the kernel bench path. Android (and any hosted or
/// unknown boot environment) is never classified as bare metal.
fn environment_class(boot_env: BootEnvironment) -> Option<EnvironmentClass> {
    match boot_env {
        BootEnvironment::QemuVirt => Some(EnvironmentClass::QemuBareMetal),
        BootEnvironment::PhysicalBareMetal => Some(EnvironmentClass::PhysicalBareMetal),
        _ => None,
    }
}

/// Real weight layout of the loaded weights: rewrite `q4_0` -> `q4_0x4`
/// and `q8_0` -> `q8_0x4` when that load-time repack proof actually rewrote
/// tensors, otherwise keep the plain GGUF quantization layout.
fn weight_layout_name(
    quantization: &str,
    q4_repacked: bool,
    q8_repacked: bool,
    k_repacked: bool,
) -> String {
    if quantization.is_empty() {
        return String::from("unknown");
    }
    let mut out = String::new();
    for (i, part) in quantization.split(',').enumerate() {
        if i != 0 {
            out.push(',');
        }
        match part {
            "q4_0" if q4_repacked => out.push_str("q4_0x4"),
            "q8_0" if q8_repacked => out.push_str("q8_0x4"),
            "q4_k" if k_repacked => out.push_str("q4_kx4"),
            "q6_k" if k_repacked => out.push_str("q6_kx4"),
            other => out.push_str(other),
        }
    }
    out
}

/// Comma-separated list of the cores in the active worker mask (caller core
/// plus participant cores), e.g. `"0,1,2,3"`.
fn affinity_text(caller: usize, participants: u64) -> String {
    let mut mask = participants;
    if caller < 64 {
        mask |= 1u64 << caller;
    }
    let mut out = String::new();
    for core in 0..64usize {
        if mask & (1u64 << core) != 0 {
            if !out.is_empty() {
                out.push(',');
            }
            out.push_str(&format!("{}", core));
        }
    }
    if out.is_empty() {
        out.push_str(&format!("{}", caller));
    }
    out
}

/// Fills the provenance facts the kernel can observe: campaign bootarg,
/// compile-time feature list, discovered CPU topology, worker affinity and
/// the Phase 20 run provenance fields.
fn fill_bench_provenance(
    record: &mut BenchRecord,
    platform: &KernelPlatform,
    q4_repacked: bool,
    q8_repacked: bool,
    k_repacked: bool,
) {
    record.provenance.set_build_features(
        [
            ("alioth", cfg!(feature = "alioth")),
            ("alioth-smp", cfg!(feature = "alioth-smp")),
            ("alioth-stage2", cfg!(feature = "alioth-stage2")),
            ("embed-model", cfg!(feature = "embed-model")),
        ]
        .into_iter()
        .filter_map(|(name, enabled)| enabled.then_some(name)),
    );
    record
        .provenance
        .set_campaign_id(crate::bootarg_value(platform, "bmllm.campaign="));
    record
        .provenance
        .set_boot_image_sha256(crate::bootarg_value(platform, "bmllm.boot_image_sha256="));
    record
        .provenance
        .set_cpu_topology_from(platform.cpu_topology());
    record.provenance.set_worker_affinity(
        Some(crate::board::worker::caller() as u32),
        Some(crate::board::worker::participants_mask()),
        record.config.workers,
    );
    record
        .provenance
        .set_environment_class(environment_class(platform.info.boot_env));
    let fingerprint = record.model_sha256.clone();
    record.provenance.set_model_fingerprint(Some(&fingerprint));
    record
        .provenance
        .set_prompt_token_ids(&record.config.prompt_tokens);
    record
        .provenance
        .set_context_len(Some(record.config.context_len as u64));
    record.provenance.set_workers(Some(record.config.workers));
    let backend = record.backend.clone();
    record.provenance.set_backend(Some(&backend));
    let requested = crate::bootarg_value(platform, "bmllm.backend=").unwrap_or("aarch64");
    record
        .provenance
        .set_backend_fallback(Some(requested == "aarch64" && backend == "aarch64-scalar"));
    let layout = weight_layout_name(&record.quantization, q4_repacked, q8_repacked, k_repacked);
    record.provenance.set_weight_layout(Some(&layout));
    let affinity = affinity_text(
        crate::board::worker::caller(),
        crate::board::worker::participants_mask(),
    );
    record.provenance.set_cpu_affinity(Some(&affinity));
    if platform.thermal.is_some() {
        let sensor = match platform.info.device {
            "xiaomi-alioth" => "tsens0:cpu-hottest",
            _ => "platform:thermal-sensor",
        };
        record.provenance.set_thermal_sensor(Some(sensor));
        record.provenance.set_thermal_boundary(Some(
            "platform ThermalSensor sampled at repetition start, each bounded prefill/decode step boundary before timed work, and repetition end",
        ));
    } else {
        let reason = match platform.info.boot_env {
            BootEnvironment::QemuVirt => {
                "QEMU virt platform provides no validated thermal sensor (platform.thermal is None)"
            }
            _ => "platform provides no validated thermal sensor (platform.thermal is None)",
        };
        record.provenance.thermal_sensor = ProvenanceField::unavailable(reason);
        record.provenance.thermal_boundary = ProvenanceField::unavailable(
            "no thermal sensor is sampled by the kernel bench path when platform.thermal is None",
        );
    }
}

/// Runs the fixed-work benchmark and prints the JSON record. Work defaults
/// (prompt 32, gen 16, warm-up 1, measured 2, context = model) can be set to
/// the shared matrix with `bmllm.bench.prompt|gen|warmup|runs|ctx=<n>`.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let mut prof = Profiler::new(profiling_enabled(platform));
    prof.record_boot_ns(platform.clock.now_ns());
    let boot_env = platform.info.boot_env;
    let label = timing_label(boot_env);
    let prompt_req = bench_arg(platform, "prompt", PROMPT_TOKENS);
    let gen_req = bench_arg(platform, "gen", OUTPUT_TOKENS);
    let warmup_runs = bench_arg(platform, "warmup", WARMUP_RUNS);
    let measured_runs = bench_arg(platform, "runs", MEASURED_RUNS).max(1);
    let ctx_req = bench_arg(platform, "ctx", 0);
    println!(
        "BMLLM: mode=bench work=prompt{}_gen{}_ctx{} warmup={} measured={} label=\"{}\"",
        prompt_req, gen_req, ctx_req, warmup_runs, measured_runs, label
    );
    let load_t0 = platform.clock.now_ns();
    let loading = crate::thermal::loading();
    let (select_t, backing) = time_model_select(platform, &mut prof);
    let Some(mut backing) = backing else {
        println!("BMLLM: BENCH FAIL: no model available");
        emit_profile(platform, &prof, "bench");
        return false;
    };
    // The record's model hash is of the file bytes: take it before the
    // Phase 20 B2 / G4b repack rewrites Q4_0/Q8_0 weights in place.
    let mut hasher = Sha256::new();
    hasher.update(backing.bytes());
    let model_sha256 = benchmark::sha256::hex(&hasher.finalize());
    let proofs = match backing.repack(platform) {
        Ok(p) => p,
        Err(e) => {
            println!("BMLLM: BENCH FAIL: {}", e);
            return false;
        }
    };
    let k_repacked = proofs
        .as_ref()
        .and_then(|p| p.kx4.as_ref())
        .is_some_and(|proof| proof.tensors() > 0);
    let (q4_repacked, q8_repacked) = match &proofs {
        Some(p) => (
            p.q4_0x4.as_ref().is_some_and(|proof| proof.tensors() > 0),
            p.q8_0x4.as_ref().is_some_and(|proof| proof.tensors() > 0),
        ),
        None => (false, false),
    };
    let model_bytes = backing.bytes();
    let clock = &platform.clock;
    let gguf = match Gguf::parse(model_bytes, &Limits::default()) {
        Ok(g) => g,
        Err(e) => {
            println!("BMLLM: BENCH FAIL: gguf parse {:?}", e);
            return false;
        }
    };
    let tokenizer = match Tokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            println!("BMLLM: BENCH FAIL: tokenizer {:?}", e);
            return false;
        }
    };
    let mut model = match Model::load(&gguf) {
        Ok(m) => m,
        Err(e) => {
            println!("BMLLM: BENCH FAIL: model load {:?}", e);
            return false;
        }
    };
    if let Some(proofs) = &proofs {
        if let Some(p) = &proofs.q4_0x4 {
            if let Err(e) = model.adopt_q4_0x4(p) {
                println!("BMLLM: BENCH FAIL: repack adopt {:?}", e);
                return false;
            }
        }
        if let Some(p) = &proofs.q8_0x4 {
            if let Err(e) = model.adopt_q8_0x4(p) {
                println!("BMLLM: BENCH FAIL: repack adopt {:?}", e);
                return false;
            }
        }
        if let Some(p) = &proofs.kx4 {
            if let Err(e) = model.adopt_kx4(p) {
                println!("BMLLM: BENCH FAIL: repack adopt {:?}", e);
                return false;
            }
        }
    }
    // Geometry view for llama and qwen35 (Model::load validated the arch).
    let config = model.config;
    drop(loading);
    let model_load_ns = clock.now_ns().saturating_sub(load_t0);
    prof.record_model_load(
        model_bytes.len() as u64,
        clock.now_ns().saturating_sub(load_t0.min(select_t.t0)),
    );

    let context_len = if ctx_req == 0 {
        config.max_seq_len
    } else {
        ctx_req.min(config.max_seq_len)
    };
    let output_tokens = gen_req.min(context_len.saturating_sub(1)).max(1);
    let prompt_tokens_len = prompt_req
        .min(context_len.saturating_sub(output_tokens))
        .max(1);
    let tok_t0 = clock.now_ns();
    let mut corpus_tokens: Vec<u32> = Vec::new();
    let max_corpus = CORPUS.len().saturating_mul(8).saturating_add(64);
    if let Err(e) = tokenizer.encode(CORPUS, false, max_corpus, &mut corpus_tokens) {
        println!("BMLLM: BENCH FAIL: corpus tokenize {:?}", e);
        emit_profile(platform, &prof, "bench");
        return false;
    }
    if corpus_tokens.is_empty() {
        println!("BMLLM: BENCH FAIL: corpus tokenized to zero tokens");
        return false;
    }
    let bos = if tokenizer.add_bos {
        tokenizer.bos
    } else {
        None
    };
    let prompt_tokens = build_prompt(&corpus_tokens, bos, prompt_tokens_len);
    prof.record_tokenization(
        prompt_tokens.len() as u32,
        clock.now_ns().saturating_sub(tok_t0),
    );

    // `Model::load` above already requires the metadata key to be
    // "llama"; still read it from the file instead of defaulting to a made-up
    // architecture if that validation ever changes.
    let model_arch = match gguf.get("general.architecture") {
        Some(MetaValue::Str(s)) => String::from(s),
        Some(_) => {
            println!("BMLLM: BENCH FAIL: general.architecture has wrong metadata type");
            return false;
        }
        None => {
            println!("BMLLM: BENCH FAIL: general.architecture missing from model");
            return false;
        }
    };
    let quantization = detect_quantization(&gguf);

    let scalar = Scalar;
    let aarch64 = Aarch64::new(platform.info.cpu_features);
    let backend: &dyn Backend = match crate::bootarg_value(platform, "bmllm.backend=") {
        Some("scalar") => &scalar,
        Some("aarch64") | None => &aarch64,
        Some(other) => {
            println!(
                "BMLLM: BENCH FAIL: unknown bmllm.backend={} (use aarch64|scalar)",
                other
            );
            return false;
        }
    };
    let pool: &dyn WorkerPool = &platform.workers;
    let cfg = BenchConfig {
        prompt_tokens,
        output_tokens,
        context_len,
        workers: pool.workers(),
        warmup_runs,
        measured_runs,
        sampler: SamplerConfig::GREEDY,
        stop_at_eos: false,
        ui_enabled: false,
    };
    let baseline = Cell::new(0u64);
    let reset_peak = || {
        ALLOC.reset_peak();
        baseline.set(ALLOC.live_bytes());
    };
    let peak = || ALLOC.peak_bytes().saturating_sub(baseline.get());
    let env = RunEnv {
        backend,
        pool,
        clock,
        thermal: platform.thermal,
        freq: platform.frequency,
        alloc_peak: Some(&peak),
        alloc_reset_peak: Some(&reset_peak),
        free_blocks: Some(crate::board::heap::free_blocks),
    };
    let (boot_env, evidence) = boot_metadata(boot_env);
    let meta = RecordMeta {
        device: String::from(platform.info.device),
        hardware_variant: None,
        boot_env,
        firmware: None,
        git_commit: String::from(git_commit()),
        build_id: String::from(build_id()),
        compiler: String::from(compiler_version()),
        target_features: target_features(),
        cpu_features: platform.info.cpu_features,
        model_sha256,
        model_arch,
        quantization,
        model_load_ns: Some(model_load_ns),
        weight_bytes: model.weight_bytes(),
        system_available_bytes: None,
        energy_method: EnergyMethod::NotMeasured,
        energy_boundary: None,
        energy_joules: None,
        evidence,
    };
    // Bound admission counts both warmups and measured repetitions. The
    // shared StepHook cancels prefill and decode between layers. A requested
    // duration of 0 arms no fixed time cap when a validated sensor is
    // present (F16-12: never cap validated runs at the 30 s no-sensor limit);
    // runtime safety still stops on over-temperature, rapid rise or sensor
    // loss. Without a validated sensor, the explicit no-sensor policy keeps
    // its own bounded token/time envelope regardless of this value.
    let total_tokens = cfg
        .output_tokens
        .saturating_mul(cfg.warmup_runs.saturating_add(cfg.measured_runs));
    const BENCH_DURATION_NS: u64 = 0;
    let Some(mut guard) = crate::thermal::begin(platform, "bench", total_tokens, BENCH_DURATION_NS)
    else {
        println!("BMLLM: BENCH REFUSED thermal admission failed");
        return false;
    };
    crate::thermal::phase(crate::thermal::Phase::Sustained);
    // Shares the single measurement implementation: `run` drives the
    // resumable `BenchStepper` (one prefill chunk / decode token per step).
    let batch = crate::session_plan(
        &model,
        &inference_core::SessionOptions {
            kv_type: crate::kv_type(model.config.head_dim),
            context_len: cfg.context_len,
            max_bytes: u64::MAX,
        },
        model.weight_bytes(),
        cfg.workers,
        crate::board::heap::stats().largest_free_block,
    )
    // The runner plans again and reports a refusal or a bad context itself.
    .map_or(16, |(batch, _)| batch);
    println!("BMLLM: BENCH prefill_batch={}", batch);
    let run_result = {
        let mut hook = ProfileGuard::new(&mut guard, &mut prof, clock);
        let r =
            benchmark::runner::run_with_prefill_batch(&model, &cfg, &env, &mut hook, None, batch);
        hook.finish_timing();
        r
    };
    let mut record = match run_result {
        Ok(out) => {
            for run in &out.runs {
                prof.add_prefill(cfg.prompt_tokens.len() as u32, run.prefill_ns);
                let decode_ns: u64 = run.token_latencies_ns.iter().sum();
                prof.add_decode(run.token_latencies_ns.len() as u32, decode_ns);
                prof.record_ttft_ns(run.ttft_ns);
            }
            build_record(meta, &cfg, out)
        }
        Err(e) => {
            let mut r = build_record(meta, &cfg, RunOutput::default());
            r.failure = Some(format!("{:?}", e));
            r
        }
    };
    if !guard.check_now() {
        benchmark::runner::note_thermal_stop(
            &mut record,
            guard.stop_reason().map(|reason| reason.as_str()),
        );
    }
    crate::thermal::finish(&mut guard, "bench");
    record.backend = String::from(backend.name());
    fill_bench_provenance(&mut record, platform, q4_repacked, q8_repacked, k_repacked);
    prof.record_kv_cache(
        record.kv_cache_bytes,
        (record.config.prompt_tokens.len() + record.config.output_tokens) as u32,
        record.config.context_len as u32,
    );
    prof.record_peak_heap(ALLOC.peak_bytes());
    prof.record_alloc_failures(ALLOC.alloc_failures());
    let json = to_json(&record);
    println!(
        "BMLLM: BENCH label=\"{}\" env={} evidence={:?} backend={} workers={} runs={} peak_alloc={}",
        label,
        record.boot_env.as_str(),
        record.evidence,
        record.backend,
        record.config.workers,
        record.runs.len(),
        ALLOC.peak_bytes()
    );
    emit_profile(platform, &prof, "bench");
    // Export the same record through the kernel ResultSink (framed + CRC32)
    // so the host extractor (`tools/qemu-extract-results.py`) can verify it
    // from the serial log. The JSON markers stay unchanged for qemu-bench.sh.
    let mut sink = SerialResultSink::new();
    let exported = sink.export("benchmark.json", json.as_bytes());
    println!(
        "BMLLM: BENCH result_export={} status={}",
        exported,
        sink.last_export_status().unwrap_or("N/A")
    );
    println!("BMLLM-JSON-BEGIN");
    println!("{}", json);
    println!("BMLLM-JSON-END");
    if record.failure.is_some() {
        println!("BMLLM: BENCH FAIL");
        false
    } else {
        println!("BMLLM: BENCH PASS");
        true
    }
}
