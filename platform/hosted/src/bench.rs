//! `bmllm bench` — hosted benchmark CLI writing schema-v2 JSON.
//! OWNER: Agent F.

use crate::tune::Asked;
use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use benchmark::alloc_counter::CountingAlloc;
use benchmark::json::to_json;
use benchmark::prompt::build_prompt;
use benchmark::provenance::ProvenanceField;
use benchmark::runner::{build_record, run_stepper, BenchStepper, RecordMeta, RunEnv, RunOutput};
use benchmark::sha256::Sha256;
use benchmark::stats::summarize;
use benchmark::{
    build_id, compiler_version, git_commit, BenchConfig, EnergyMethod, EnvironmentClass,
    EvidenceLevel,
};
use compute::Backend;
use inference_core::{Model, NoHook, SamplerConfig};
use model_format::{Gguf, Limits, MetaValue};
use model_store::ModelIdentity;
use platform_api::{Clock, ModelStore, WorkerPool, WorkerStat};
use platform_hosted::placement::PhaseWorkers;
use platform_hosted::{
    detect_cpu_features, platform_info, FileModelStore, HostClock, HostCpuTopology, ThreadPool,
};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;

#[global_allocator]
pub(crate) static ALLOC: CountingAlloc<std::alloc::System> = CountingAlloc::new(std::alloc::System);

const CORPUS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/prompts/benchmark_corpus.txt"
));

const USAGE: &str = "\
usage:
  bmllm bench --model M [--prompt-tokens N] [--gen N] [--ctx N] [--workers N]
            [--reps N] [--warmup N] [--json OUT] [--backend scalar|aarch64]
            [--temp F] [--top-k N] [--top-p F] [--seed N] [--stop-at-eos]
            [--repack] [--gpu] [--gpu-all] [--gpu-check] [--gpu-max-clock]
          [--gpu-share PERCENT] [--gpu-head-share PERCENT] [--gpu-spin MS]
          [--prefill-backend cpu|gpu|share|auto] [--decode-backend ...]
          [--prefill-gpu-share PERCENT] [--decode-gpu-share PERCENT]
          [--gpu-balance] [--affinity auto|fast|none] [--worker-spin US]
          [--prefill-workers N] [--decode-workers N] [--batch 16..128]
          [--cpus auto|all|topN|LIST] [--pin] [--tuned FILE] [--worker-stats]
          [--kv f32|f16|q8_0]
          [--gpu-ternary tq1|t2|auto] [--gpu-loads texel|global|texel-batches|q4-texel]
          [context flags, listed by `bmllm context-lab --help`: the prompt then
          runs on that context mode and only speeds and memory are reported]
  --gpu runs the large matmuls on an Adreno 650 (see bmllm --help); the record
  then names the backend a650-kgsl+cpu. Check the `gpu:` line on stderr: a run
  that fell back to the CPU is not a GPU measurement.
  --cpus binds to CPUs picked from the topology, fastest first; --pin gives
  each worker its own, the caller the fastest. --batch: prefill chunk
  (default 64). --tuned FILE: a `bmllm tune` profile. --worker-stats: each
  worker's tasks, busy and waiting time on stderr.
  --repack interleaves Q4_0/Q8_0/Q4_K/Q6_K weights at load, as the Android app and the
  bare-metal kernel do by default on DotProd CPUs; the record names the layout.
  Desktop hosted measurements are EvidenceLevel::HostDevelopment, never
  hardware claims. Android-targeted hosted builds record PhysicalDevice with
  environment AndroidPhysicalUserspace unless getprop ro.kernel.qemu or
  ro.boot.qemu is 1 (Emulated / AndroidEmulator); if getprop cannot run they
  fall back to HostDevelopment with a provenance note.
  Defaults: prompt-tokens 128, gen 32, ctx model.context_length, workers
  available_parallelism, reps 5, warmup 1, greedy sampler, fixed-work (no EOS).";

/// Evidence classification for the hosted bench path.
///
/// Desktop hosted builds stay `host-development`. Android-targeted hosted
/// builds run on the physical phone unless the emulator properties say
/// otherwise; the `getprop` results are injected so the decision is a pure
/// function of the target OS and the two property values (`None` = the probe
/// could not run).
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostedEvidence {
    evidence: EvidenceLevel,
    environment: Option<EnvironmentClass>,
    note: Option<String>,
}

fn classify_hosted_evidence(
    target_os: &str,
    qemu_kernel: Option<&str>,
    qemu_boot: Option<&str>,
) -> HostedEvidence {
    if target_os != "android" {
        return HostedEvidence {
            evidence: EvidenceLevel::HostDevelopment,
            environment: Some(EnvironmentClass::HostDevelopment),
            note: None,
        };
    }
    let (Some(kernel), Some(boot)) = (qemu_kernel, qemu_boot) else {
        return HostedEvidence {
            evidence: EvidenceLevel::HostDevelopment,
            environment: None,
            note: Some(
                "getprop could not run the Android emulator probe (ro.kernel.qemu / ro.boot.qemu); \
                 falling back to host-development evidence"
                    .to_string(),
            ),
        };
    };
    if is_qemu_emulator_value(kernel) || is_qemu_emulator_value(boot) {
        HostedEvidence {
            evidence: EvidenceLevel::Emulated,
            environment: Some(EnvironmentClass::AndroidEmulator),
            note: None,
        }
    } else {
        HostedEvidence {
            evidence: EvidenceLevel::PhysicalDevice,
            environment: Some(EnvironmentClass::AndroidPhysicalUserspace),
            note: None,
        }
    }
}

fn is_qemu_emulator_value(value: &str) -> bool {
    value.trim() == "1"
}

fn read_getprop(name: &str) -> Option<String> {
    let output = std::process::Command::new("getprop")
        .arg(name)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn detect_hosted_evidence() -> HostedEvidence {
    let target_os = std::env::consts::OS;
    if target_os == "android" {
        classify_hosted_evidence(
            target_os,
            read_getprop("ro.kernel.qemu").as_deref(),
            read_getprop("ro.boot.qemu").as_deref(),
        )
    } else {
        classify_hosted_evidence(target_os, None, None)
    }
}

#[derive(Debug)]
struct BenchOpts {
    model: Option<String>,
    prompt_tokens: usize,
    gen: usize,
    ctx: Option<usize>,
    workers: Option<usize>,
    reps: usize,
    warmup: usize,
    json: Option<String>,
    backend: Option<String>,
    sampler: SamplerConfig,
    stop_at_eos: bool,
    repack: bool,
    gpu: platform_hosted::gpu::GpuOptions,
    asked: Asked,
    worker_stats: bool,
    context_flags: crate::context_lab::Flags,
    /// `F32` unless `--kv` says otherwise.
    kv_type: inference_core::KvType,
    help: bool,
}

impl Default for BenchOpts {
    fn default() -> Self {
        Self {
            model: None,
            prompt_tokens: 128,
            gen: 32,
            ctx: None,
            workers: None,
            reps: 5,
            warmup: 1,
            json: None,
            backend: None,
            sampler: SamplerConfig::GREEDY,
            stop_at_eos: false,
            repack: false,
            gpu: Default::default(),
            asked: Asked::default(),
            worker_stats: false,
            context_flags: Default::default(),
            kv_type: inference_core::KvType::F32,
            help: false,
        }
    }
}

fn parse_usize(flag: &str, v: &str) -> Result<usize, String> {
    v.parse::<usize>()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn parse_f32(flag: &str, v: &str) -> Result<f32, String> {
    v.parse::<f32>()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn parse_opts(args: &[String]) -> Result<BenchOpts, String> {
    let mut o = BenchOpts::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take = |flag: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "-h" | "--help" => o.help = true,
            "--model" | "-m" => o.model = Some(take(a)?),
            "--prompt-tokens" => o.prompt_tokens = parse_usize(a, &take(a)?)?,
            "--gen" | "-n" => o.gen = parse_usize(a, &take(a)?)?,
            "--ctx" | "--context" => o.ctx = Some(parse_usize(a, &take(a)?)?),
            "--workers" | "-t" => o.workers = Some(parse_usize(a, &take(a)?)?),
            "--reps" => o.reps = parse_usize(a, &take(a)?)?,
            "--warmup" => o.warmup = parse_usize(a, &take(a)?)?,
            "--json" => o.json = Some(take(a)?),
            "--backend" => o.backend = Some(take(a)?),
            "--temp" | "--temperature" => {
                let v = take(a)?;
                o.sampler.temperature = parse_f32(a, &v)?;
            }
            "--top-k" => o.sampler.top_k = parse_usize(a, &take(a)?)?,
            "--top-p" => {
                let v = take(a)?;
                o.sampler.top_p = parse_f32(a, &v)?;
            }
            "--seed" => {
                let v = take(a)?;
                o.sampler.seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid value for {a}: {v}"))?;
            }
            "--stop-at-eos" => o.stop_at_eos = true,
            "--repack" => o.repack = true,
            "--batch" => o.asked.batch = Some(parse_usize(a, &take(a)?)?),
            "--tuned" => o.asked.tuned = Some(take(a)?),
            "--worker-stats" => o.worker_stats = true,
            "--kv" => o.kv_type = crate::parse_kv_type(&take(a)?)?,
            flag if o.gpu.flag(flag, &mut || take(flag))? => {}
            flag if o.asked.placement.flag(flag, &mut || take(flag))? => {}
            flag if o.context_flags.flag(flag, &mut || take(flag))? => {}
            other => return Err(format!("unknown bench option: {other}\n{USAGE}")),
        }
        i += 1;
    }
    Ok(o)
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {path:?}: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("cannot read {path:?}: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(benchmark::sha256::hex(&hasher.finalize()))
}

pub fn detect_quantization(gguf: &Gguf<'_>) -> String {
    let mut names: BTreeSet<String> = BTreeSet::new();
    for t in gguf.tensors() {
        names.insert(t.ty.name().to_ascii_lowercase());
    }
    if names.is_empty() {
        "unknown".to_string()
    } else {
        names.into_iter().collect::<Vec<_>>().join(",")
    }
}

fn target_features() -> String {
    let mut f = Vec::new();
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
        "none".to_string()
    } else {
        f.join(",")
    }
}

fn engineering_summary(rec: &benchmark::BenchRecord) -> String {
    let mut lines = String::new();
    let prompt_len = rec.config.prompt_tokens.len();
    let prefill: Vec<u64> = rec.runs.iter().map(|r| r.prefill_ns).collect();
    let ttft: Vec<u64> = rec.runs.iter().map(|r| r.ttft_ns).collect();
    let lat: Vec<u64> = rec
        .runs
        .iter()
        .flat_map(|r| r.token_latencies_ns.iter().copied())
        .collect();
    if !prefill.is_empty() {
        let s = summarize(&prefill);
        let tps = if s.median > 0.0 {
            prompt_len as f64 * 1e9 / s.median
        } else {
            0.0
        };
        lines.push_str(&format!(
            "prefill: median {:.3} ms ({:.2} tok/s)",
            s.median / 1e6,
            tps
        ));
    }
    if !ttft.is_empty() {
        let s = summarize(&ttft);
        lines.push_str(&format!("\nttft: median {:.3} ms", s.median / 1e6));
    }
    if !lat.is_empty() {
        let s = summarize(&lat);
        let tps = if s.median > 0.0 { 1e9 / s.median } else { 0.0 };
        lines.push_str(&format!(
            "\ndecode: median {:.3} ms/tok ({:.2} tok/s), p95 {:.3} ms, MAD {:.3} ms, n={}",
            s.median / 1e6,
            tps,
            s.p95 / 1e6,
            s.mad / 1e6,
            s.n
        ));
    }
    lines.push_str(&format!(
        "\nruns: {} measured (+{} warm-up), cancelled={}, failure={}",
        rec.runs.len(),
        rec.config.warmup_runs,
        rec.runs.iter().any(|r| r.cancelled),
        rec.failure.as_deref().unwrap_or("none")
    ));
    lines
}

/// One line per thread; thread 0 is the caller, whose waiting is the time the
/// last worker finished after it ran out of tasks.
fn print_worker_stats(pool: &ThreadPool) {
    let mut stats = [WorkerStat::default(); 64];
    let n = pool.worker_stats(&mut stats);
    for s in &stats[..n] {
        eprintln!(
            "worker {}: runs={} tasks={} busy_ms={:.1} wait_ms={:.1}",
            s.worker,
            s.runs,
            s.tasks,
            s.busy_ns.unwrap_or(0) as f64 / 1e6,
            s.wait_ns.unwrap_or(0) as f64 / 1e6
        );
    }
}

/// The benchmark prompt of `len` tokens.
pub fn corpus_prompt(tokenizer: &tokenizer::Tokenizer, len: usize) -> Result<Vec<u32>, String> {
    let mut corpus_tokens = Vec::new();
    let max_corpus_tokens = CORPUS.len().saturating_mul(8).saturating_add(64);
    tokenizer
        .encode(CORPUS, false, max_corpus_tokens, &mut corpus_tokens)
        .map_err(|e| format!("corpus tokenize error: {e:?}"))?;
    if corpus_tokens.is_empty() {
        return Err("benchmark corpus tokenized to zero tokens".to_string());
    }
    let bos = if tokenizer.add_bos {
        tokenizer.bos
    } else {
        None
    };
    Ok(build_prompt(&corpus_tokens, bos, len))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let opts = parse_opts(args)?;
    if opts.help {
        println!("{USAGE}");
        return Ok(());
    }
    let model_path = opts
        .model
        .as_deref()
        .ok_or_else(|| format!("missing --model M\n{USAGE}"))?;
    if opts.prompt_tokens == 0 {
        return Err("--prompt-tokens must be >= 1".to_string());
    }
    if opts.reps == 0 {
        return Err("--reps must be >= 1".to_string());
    }
    let path = Path::new(model_path);
    let hash = sha256_file(path)?;
    // This bench path loads a single GGUF file. Its model-store identity is
    // the file SHA-256 hex; split GGUF models use `bmllm-fp-v1:<hex>` in the
    // schema/model-store contract but are not loaded by `bmllm bench` yet.
    let model_identity = ModelIdentity::Single {
        sha256: hash.clone(),
    };
    let model_fingerprint = model_identity.as_str().to_string();
    let clock = HostClock::new();
    let load_t0 = clock.now_ns();
    let read_error = |e| format!("cannot read {model_path}: {e}");
    // With `--gpu` the file is mapped, so uploaded weights need no CPU copy.
    let (store, mapped, mapped_file);
    let file_bytes: &[u8] = if opts.gpu.enabled() {
        mapped = platform_hosted::gpu::FileBytes::open(path, true).map_err(read_error)?;
        mapped_file = Some(&mapped);
        &mapped
    } else {
        store = FileModelStore::from_file(path).map_err(read_error)?;
        mapped_file = None;
        store
            .bytes(0)
            .ok_or_else(|| "model store is empty".to_string())?
    };
    // The repack rewrites weights in place, so it works on a private copy;
    // the recorded SHA-256 is always that of the file.
    let limits = Limits::default();
    let mut repacked_bytes = Vec::new();
    if opts.repack && !detect_cpu_features().dotprod {
        return Err("--repack needs a CPU with DotProd".to_string());
    }
    // With `--gpu` the file keeps its layout for the GPU and only the CPU's
    // rows are interleaved, in a copy (`GpuOptions::interleave`).
    let proofs = if opts.repack && !opts.gpu.enabled() {
        repacked_bytes = file_bytes.to_vec();
        let mut shards = [&mut repacked_bytes[..]];
        let q4 = inference_core::repack_q4_0x4(&mut shards, &limits, &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let q8 = inference_core::repack_q8_0x4(&mut shards, &limits, &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        Some((q4, q8))
    } else {
        None
    };
    // With `--repack`, Q4_K and Q6_K too unless `BMLLM_KREPACK=0`.
    let k_proof = if proofs.is_some() && platform_hosted::krepack_enabled() {
        let mut shards = [&mut repacked_bytes[..]];
        let p = inference_core::repack_kx4(&mut shards, &limits, &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        Some(p)
    } else {
        None
    };
    let bytes: &[u8] = if proofs.is_some() {
        &repacked_bytes
    } else {
        file_bytes
    };
    let gguf =
        Gguf::parse(bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    let model_arch = match gguf.get("general.architecture") {
        Some(MetaValue::Str(s)) => s.to_string(),
        _ => "llama".to_string(),
    };
    let quantization = detect_quantization(&gguf);
    // Without `--repack`, matrices keep the plain GGUF layout.
    let weight_layout = match &proofs {
        Some((q4, q8)) => quantization
            .split(',')
            .map(|t| match t {
                "q4_0" if q4.tensors() > 0 => "q4_0x4",
                "q8_0" if q8.tensors() > 0 => "q8_0x4",
                "q4_k" if k_proof.as_ref().is_some_and(|p| p.tensors() > 0) => "q4_kx4",
                "q6_k" if k_proof.as_ref().is_some_and(|p| p.tensors() > 0) => "q6_kx4",
                other => other,
            })
            .collect::<Vec<_>>()
            .join(","),
        None if opts.repack => format!("{quantization},cpu:interleaved"),
        None if quantization.split(',').any(|t| t == "q4_0") => String::from("q4_0"),
        None => quantization.clone(),
    };
    let tokenizer =
        tokenizer::Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
    let mut model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
    if let Some((q4, q8)) = &proofs {
        model
            .adopt_q4_0x4(q4)
            .and_then(|()| model.adopt_q8_0x4(q8))
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    if let Some(p) = &k_proof {
        model
            .adopt_kx4(p)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    let model_load_ns = clock.now_ns().saturating_sub(load_t0);

    let prompt_tokens = corpus_prompt(&tokenizer, opts.prompt_tokens)?;
    if opts.context_flags.active() {
        if opts.gpu.enabled() {
            return Err("context flags do not run with --gpu in bench".to_string());
        }
        return crate::context_lab::bench(
            &model,
            &opts.context_flags,
            &prompt_tokens,
            opts.gen,
            opts.reps,
            opts.workers
                .unwrap_or_else(platform_hosted::default_workers),
            opts.asked
                .batch
                .unwrap_or(platform_hosted::HOSTED_PREFILL_BATCH),
            opts.kv_type,
            file_bytes.len() as u64,
            opts.json.as_deref(),
        );
    }

    let context_len = opts.ctx.unwrap_or(model.config.max_seq_len);
    let needed = prompt_tokens.len().saturating_add(opts.gen);
    if needed > context_len {
        return Err(format!(
            "prompt_tokens ({}) + gen ({}) exceeds context ({context_len})",
            prompt_tokens.len(),
            opts.gen
        ));
    }
    let backend_name = opts
        .backend
        .as_deref()
        .unwrap_or(if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "scalar"
        });
    let scalar = Scalar;
    let aarch64 = Aarch64::new(detect_cpu_features());
    let backend: &dyn Backend = match backend_name {
        "scalar" => &scalar,
        "aarch64" => &aarch64,
        other => return Err(format!("unknown backend: {other} (use scalar|aarch64)")),
    };
    let backend_fallback = backend_name == "aarch64" && backend.name() == "aarch64-scalar";
    let mut gpu_options = opts.gpu.for_model(&model);
    gpu_options.interleave = opts.repack && backend.name() != "aarch64-scalar";
    if let Some(note) = gpu_options.auto_note() {
        eprintln!("{note}");
    }
    let gpu = gpu_options
        .enabled()
        .then(|| platform_hosted::gpu::Gpu::start(backend, &model, gpu_options, mapped_file))
        .flatten();
    let backend: &dyn Backend = gpu.as_ref().map_or(backend, |g| g.backend());
    let effective_backend = backend.name();
    let asked = Asked {
        workers: opts.workers,
        ..opts.asked
    };
    let settled = crate::tune::settle(
        &asked,
        asked.tuned.as_deref().map(Path::new),
        model_path,
        &quantization,
        backend.name(),
    )?;
    let chosen = settled.place(&mut gpu_options, gpu.is_some())?;
    let placing = settled.placement.chooses_cpus();
    let workers = chosen.threads();

    let cfg = BenchConfig {
        prompt_tokens: prompt_tokens.clone(),
        output_tokens: opts.gen,
        context_len,
        workers,
        warmup_runs: opts.warmup,
        measured_runs: opts.reps,
        sampler: opts.sampler,
        stop_at_eos: opts.stop_at_eos,
        ui_enabled: false,
    };
    let pool = settled.placement.start_pool(&chosen)?;
    let phased = PhaseWorkers {
        inner: backend,
        pool: &pool,
        prefill: chosen.prefill,
        decode: chosen.decode,
    };
    let backend: &dyn Backend = if chosen.prefill == chosen.decode {
        backend
    } else {
        &phased
    };
    eprintln!(
        "workers: prefill={} decode={} batch={} cpus={:?} pin={}",
        chosen.prefill, chosen.decode, settled.batch, chosen.cpus, settled.placement.pin
    );
    if let Some(us) = gpu_options.worker_spin_us {
        pool.set_worker_spin(std::time::Duration::from_micros(u64::from(us)));
    }
    let baseline = Cell::new(0u64);
    let reset_peak = || {
        ALLOC.reset_peak();
        baseline.set(ALLOC.live_bytes());
    };
    let peak = || ALLOC.peak_bytes().saturating_sub(baseline.get());
    let env = RunEnv {
        backend,
        pool: &pool,
        clock: &clock,
        thermal: None,
        freq: None,
        alloc_peak: Some(&peak),
        alloc_reset_peak: Some(&reset_peak),
        free_blocks: None,
    };
    let info = platform_info();
    let classification = detect_hosted_evidence();
    let meta = RecordMeta {
        device: info.device.to_string(),
        hardware_variant: None,
        boot_env: info.boot_env,
        firmware: None,
        git_commit: git_commit().to_string(),
        build_id: build_id().to_string(),
        compiler: compiler_version().to_string(),
        target_features: target_features(),
        cpu_features: info.cpu_features,
        model_sha256: hash,
        model_arch,
        quantization,
        model_load_ns: Some(model_load_ns),
        weight_bytes: model.weight_bytes(),
        system_available_bytes: None,
        energy_method: EnergyMethod::NotMeasured,
        energy_boundary: None,
        energy_joules: None,
        evidence: classification.evidence,
    };
    let mut hook = NoHook;
    // Same prefill chunk as `bmllm run` (`HOSTED_PREFILL_BATCH`), so the
    // measured prefill is the one the chat path gets.
    let stepper = BenchStepper::new(&model, &cfg, tokenizer.eos)
        .with_prefill_batch(settled.batch)
        .with_kv_type(opts.kv_type);
    eprintln!("kv_type: {}", opts.kv_type.name());
    let mut rec = match run_stepper(stepper, &env, &mut hook) {
        Ok(out) => build_record(meta, &cfg, out),
        Err(e) => {
            let mut r = build_record(meta, &cfg, RunOutput::default());
            r.failure = Some(format!("{e:?}"));
            r
        }
    };
    rec.backend = effective_backend.to_string();
    // Also for a run that failed before the engine reported them.
    rec.kv_type = Some(opts.kv_type.name().to_string());
    rec.prefill_batch = u32::try_from(settled.batch).ok();
    rec.prefill_workers = u32::try_from(chosen.prefill).ok();
    rec.decode_workers = u32::try_from(chosen.decode).ok();
    if opts.worker_stats {
        print_worker_stats(&pool);
    }
    // The record names the backend chosen before the run.
    if gpu.as_ref().is_some_and(platform_hosted::gpu::Gpu::off) && rec.failure.is_none() {
        rec.failure = Some("the GPU was turned off during the run".to_string());
    }
    // Provenance: hash the running executable and record build/host facts.
    let binary_sha = std::env::current_exe()
        .ok()
        .and_then(|exe| sha256_file(&exe).ok());
    rec.provenance.set_binary_sha256(binary_sha.as_deref());
    let campaign = std::env::var("BMLLM_CAMPAIGN_ID").ok();
    rec.provenance.set_campaign_id(campaign.as_deref());
    rec.provenance.set_cpu_topology_from(&HostCpuTopology);
    rec.provenance.set_build_features(
        cfg!(feature = "large-model-full-parity").then_some("large-model-full-parity"),
    );
    match classification.environment {
        Some(class) => rec.provenance.set_environment_class(Some(class)),
        None => {
            rec.provenance.environment_class = ProvenanceField::unavailable(
                classification
                    .note
                    .clone()
                    .unwrap_or_else(|| "environment class unavailable".to_string()),
            );
        }
    }
    rec.provenance
        .set_model_fingerprint(Some(&model_fingerprint));
    rec.provenance.set_prompt_token_ids(&cfg.prompt_tokens);
    rec.provenance.set_context_len(Some(context_len as u64));
    rec.provenance.set_workers(Some(workers));
    rec.provenance.set_backend(Some(effective_backend));
    rec.provenance.set_backend_fallback(Some(backend_fallback));
    rec.provenance.set_weight_layout(Some(&weight_layout));
    rec.provenance.cpu_affinity = if placing {
        ProvenanceField::measured(format!(
            "cpus {:?}, pin {}, prefill {} and decode {} workers",
            chosen.cpus, settled.placement.pin, chosen.prefill, chosen.decode
        ))
    } else {
        ProvenanceField::unavailable(
            "cores are set for the whole process if at all (--affinity); this record does not say",
        )
    };
    rec.provenance.thermal_sensor = ProvenanceField::unavailable(
        "hosted bench RunEnv has no thermal sensor configured (thermal: None)",
    );
    rec.provenance.thermal_boundary =
        ProvenanceField::unavailable("no thermal sensor is sampled by the hosted bench path");
    // The hosted allocator hook reports extra live bytes above the baseline
    // captured at reset_peak; nothing else to adjust.
    let json_text = to_json(&rec);
    if let Some(out) = opts.json.as_deref() {
        std::fs::write(out, format!("{json_text}\n"))
            .map_err(|e| format!("cannot write {out}: {e}"))?;
    } else {
        println!("{json_text}");
    }
    eprintln!(
        "bench: {} ({}), evidence={}\n{}",
        rec.device,
        rec.backend,
        rec.evidence.as_str(),
        engineering_summary(&rec)
    );
    if let Some(gpu) = &gpu {
        gpu.report();
    }
    if let Some(failure) = &rec.failure {
        return Err(format!("benchmark failed: {failure}"));
    }
    platform_hosted::gpu::check_outcome(&gpu_options, gpu.as_ref())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_hosted_stays_host_development() {
        for os in ["macos", "linux", "windows"] {
            let c = classify_hosted_evidence(os, None, None);
            assert_eq!(c.evidence, EvidenceLevel::HostDevelopment);
            assert_eq!(c.environment, Some(EnvironmentClass::HostDevelopment));
            assert_eq!(c.note, None);
            // Even with emulator-looking props, non-Android stays host.
            let c = classify_hosted_evidence(os, Some("1"), Some("1"));
            assert_eq!(c.evidence, EvidenceLevel::HostDevelopment);
            assert_eq!(c.environment, Some(EnvironmentClass::HostDevelopment));
        }
    }

    #[test]
    fn android_non_emulator_is_physical_device() {
        for (kernel, boot) in [("", ""), ("0", "0"), ("0", ""), ("", "0")] {
            let c = classify_hosted_evidence("android", Some(kernel), Some(boot));
            assert_eq!(c.evidence, EvidenceLevel::PhysicalDevice);
            assert_eq!(
                c.environment,
                Some(EnvironmentClass::AndroidPhysicalUserspace)
            );
            assert_eq!(c.note, None);
        }
    }

    #[test]
    fn android_emulator_props_are_emulated() {
        for (kernel, boot) in [("1", ""), ("", "1"), ("1", "0"), ("0", "1"), ("1\n", "1")] {
            let c = classify_hosted_evidence("android", Some(kernel), Some(boot));
            assert_eq!(c.evidence, EvidenceLevel::Emulated);
            assert_eq!(c.environment, Some(EnvironmentClass::AndroidEmulator));
            assert_eq!(c.note, None);
        }
    }

    #[test]
    fn android_getprop_failure_falls_back_with_note() {
        for (kernel, boot) in [(None, Some("0")), (Some("0"), None), (None, None)] {
            let c = classify_hosted_evidence("android", kernel, boot);
            assert_eq!(c.evidence, EvidenceLevel::HostDevelopment);
            assert_eq!(c.environment, None);
            let note = c.note.expect("fallback note");
            assert!(note.contains("getprop"), "note was {note:?}");
            assert!(note.contains("host-development"), "note was {note:?}");
        }
    }
}
