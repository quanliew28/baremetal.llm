//! Real benchmark runner adapter for the TUI (`tui::engine::BenchRunner`).
//!
//! Drives the shared `benchmark::runner::BenchStepper` one bounded unit per
//! [`BenchRunner::step`] call so input and Cancel stay responsive. Uses the
//! platform-provided model(s), backend(s), worker pool, clock, thermal sensor
//! and frequency source; evidence is derived from `PlatformInfo.boot_env`
//! and is never upgraded.
//!
//! OWNER: Agent E.

use crate::engine::{BenchRequest, BenchResult, BenchRunner, BenchStatus};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use benchmark::json::to_json;
use benchmark::prompt::build_prompt;
use benchmark::runner::{
    build_record, BenchStepper, RecordMeta, RunEnv, StepOutcome, StepProgress,
};
use benchmark::stats::summarize;
use benchmark::thermal_guard::{ThermalGuard, ThermalPolicy};
use benchmark::{
    build_id, compiler_version, git_commit, BenchConfig, BenchRecord, EnergyMethod, EvidenceLevel,
};
use compute::Backend;
use core::sync::atomic::{AtomicBool, Ordering};
use inference_core::{InferenceError, Model, StepHook};
use platform_api::{BootEnvironment, Clock, CpuFrequency, PlatformInfo, ThermalSensor, WorkerPool};
use tokenizer::Tokenizer;

const CORPUS: &str = include_str!("../../../benchmarks/prompts/benchmark_corpus.txt");

/// Default per-session memory budget for a UI benchmark (512 MiB, matching
/// the kernel engine session budget).
pub const DEFAULT_MEMORY_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

/// One model the runner may select. Only models registered here can be
/// benchmarked; a request naming any other model is rejected.
pub struct BenchModel {
    pub name: String,
    pub model: &'static Model<'static>,
    pub tokenizer: Tokenizer,
    pub model_sha256: String,
    pub model_arch: String,
    pub quantization: String,
    pub model_load_ns: Option<u64>,
}

impl core::fmt::Debug for BenchModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BenchModel")
            .field("name", &self.name)
            .field("model_arch", &self.model_arch)
            .field("quantization", &self.quantization)
            .field("weight_bytes", &self.model.weight_bytes())
            .finish_non_exhaustive()
    }
}

/// Maps `BootEnvironment` to benchmark evidence. Never upgrades: only
/// `QemuVirt` is `Emulated` and only `PhysicalBareMetal` is
/// `PhysicalDevice`; every hosted/UEFI environment stays `HostDevelopment`.
pub fn evidence_for_boot_env(boot_env: BootEnvironment) -> EvidenceLevel {
    match boot_env {
        BootEnvironment::QemuVirt => EvidenceLevel::Emulated,
        BootEnvironment::PhysicalBareMetal => EvidenceLevel::PhysicalDevice,
        _ => EvidenceLevel::HostDevelopment,
    }
}

fn target_features() -> String {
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

struct GateHook<'a, 'p> {
    guard: &'a mut ThermalGuard<'static>,
    cancel: &'a AtomicBool,
    poll: &'p mut dyn FnMut() -> bool,
}

impl StepHook for GateHook<'_, '_> {
    fn between_layers(&mut self, layer: usize) -> bool {
        if (self.poll)() {
            self.cancel.store(true, Ordering::Relaxed);
        }
        if self.cancel.load(Ordering::Relaxed) {
            return false;
        }
        self.guard.between_layers(layer)
    }
}

struct ActiveBench {
    stepper: BenchStepper<'static, 'static>,
    cfg: BenchConfig,
    meta: RecordMeta,
    backend: &'static dyn Backend,
    workers: usize,
    guard: ThermalGuard<'static>,
}

/// Real benchmark runner for the TUI. Registered models/backends come from
/// the platform (only actually loaded models and backends are accepted).
pub struct RealBenchRunner {
    platform: PlatformInfo,
    models: Vec<BenchModel>,
    /// With the name each was added under: what the app asks for, even if
    /// an accelerator is turned off later and the backend then renames itself.
    backends: Vec<(&'static str, &'static dyn Backend)>,
    pool: &'static dyn WorkerPool,
    clock: &'static dyn Clock,
    thermal: Option<&'static dyn ThermalSensor>,
    thermal_policy: ThermalPolicy,
    freq: Option<&'static dyn CpuFrequency>,
    memory_budget_bytes: u64,
    free_blocks: Option<inference_core::memory::FreeBlocksFn>,
    kv_type: inference_core::KvType,
    active: Option<ActiveBench>,
    cancel_requested: AtomicBool,
}

impl core::fmt::Debug for RealBenchRunner {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RealBenchRunner")
            .field("device", &self.platform.device)
            .field("boot_env", &self.platform.boot_env)
            .field("models", &self.models.len())
            .field("backends", &self.backends.len())
            .field("memory_budget_bytes", &self.memory_budget_bytes)
            .field("running", &self.active.is_some())
            .finish_non_exhaustive()
    }
}

impl RealBenchRunner {
    pub fn new(
        platform: PlatformInfo,
        clock: &'static dyn Clock,
        pool: &'static dyn WorkerPool,
    ) -> Self {
        Self {
            platform,
            models: Vec::new(),
            backends: Vec::new(),
            pool,
            clock,
            thermal: None,
            thermal_policy: ThermalPolicy::default(),
            freq: None,
            memory_budget_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
            free_blocks: None,
            kv_type: inference_core::KvType::F32,
            active: None,
            cancel_requested: AtomicBool::new(false),
        }
    }

    pub fn with_thermal(mut self, thermal: &'static dyn ThermalSensor) -> Self {
        self.thermal = Some(thermal);
        self
    }

    pub fn with_thermal_policy(mut self, policy: ThermalPolicy) -> Self {
        self.thermal_policy = policy;
        self
    }

    pub fn with_frequency(mut self, freq: &'static dyn CpuFrequency) -> Self {
        self.freq = Some(freq);
        self
    }

    pub fn with_memory_budget(mut self, bytes: u64) -> Self {
        self.memory_budget_bytes = bytes;
        self
    }

    /// The heap's largest free extent, asked before each benchmark session is
    /// allocated: it is a second session beside the conversation's.
    pub fn with_free_blocks_fn(mut self, blocks: inference_core::memory::FreeBlocksFn) -> Self {
        self.free_blocks = Some(blocks);
        self
    }

    /// The K/V storage of the benchmark's sessions (default `F32`): that of
    /// the chat it measures beside.
    pub fn with_kv_type(mut self, kv_type: inference_core::KvType) -> Self {
        self.kv_type = kv_type;
        self
    }

    pub fn add_model(&mut self, model: BenchModel) {
        self.models.push(model);
    }

    pub fn add_backend(&mut self, backend: &'static dyn Backend) {
        self.backends.push((backend.name(), backend));
    }

    fn prepare(&self, request: &BenchRequest) -> Result<ActiveBench, String> {
        if request.prompt_tokens == 0 {
            return Err(String::from("prompt tokens must be >= 1"));
        }
        if request.measured_runs == 0 {
            return Err(String::from("measured reps must be >= 1"));
        }
        if request.workers == 0 {
            return Err(String::from("workers must be >= 1"));
        }
        let pool_workers = self.pool.workers().max(1);
        if request.workers > pool_workers {
            return Err(format!(
                "workers {} exceeds worker pool {}",
                request.workers, pool_workers
            ));
        }
        if request.context_len == 0 {
            return Err(String::from("context length must be >= 1"));
        }
        let model = self
            .models
            .iter()
            .find(|m| m.name == request.model_name)
            .ok_or_else(|| format!("model not available: {}", request.model_name))?;
        let backend = self
            .backends
            .iter()
            .find(|(name, _)| *name == request.backend)
            .map(|&(_, backend)| backend)
            .ok_or_else(|| format!("backend not available: {}", request.backend))?;
        let max_ctx = model.model.config.max_seq_len;
        if request.context_len > max_ctx {
            return Err(format!(
                "context {} exceeds model limit {}",
                request.context_len, max_ctx
            ));
        }
        let needed = request.prompt_tokens.saturating_add(request.output_tokens);
        if needed > request.context_len {
            return Err(format!(
                "prompt tokens {} + output tokens {} exceeds context {}",
                request.prompt_tokens, request.output_tokens, request.context_len
            ));
        }

        let mut corpus_tokens: Vec<u32> = Vec::new();
        let max_corpus = CORPUS.len().saturating_mul(8).saturating_add(64);
        model
            .tokenizer
            .encode(CORPUS, false, max_corpus, &mut corpus_tokens)
            .map_err(|e| format!("corpus tokenize failed: {:?}", e))?;
        if corpus_tokens.is_empty() {
            return Err(String::from("benchmark corpus tokenized to zero tokens"));
        }
        let bos = if model.tokenizer.add_bos {
            model.tokenizer.bos
        } else {
            None
        };
        let prompt_tokens = build_prompt(&corpus_tokens, bos, request.prompt_tokens);
        if prompt_tokens.len() != request.prompt_tokens {
            return Err(String::from("could not build requested prompt length"));
        }

        let cfg = BenchConfig {
            prompt_tokens,
            output_tokens: request.output_tokens,
            context_len: request.context_len,
            workers: request.workers,
            warmup_runs: request.warmup_runs,
            measured_runs: request.measured_runs,
            sampler: request.sampler,
            stop_at_eos: request.stop_at_eos,
            ui_enabled: request.ui_enabled,
        };

        let boot_env = self.platform.boot_env;
        let meta = RecordMeta {
            device: self.platform.device.to_string(),
            hardware_variant: None,
            boot_env,
            firmware: None,
            git_commit: git_commit().to_string(),
            build_id: build_id().to_string(),
            compiler: compiler_version().to_string(),
            target_features: target_features(),
            cpu_features: self.platform.cpu_features,
            model_sha256: model.model_sha256.clone(),
            model_arch: model.model_arch.clone(),
            quantization: model.quantization.clone(),
            model_load_ns: model.model_load_ns,
            weight_bytes: model.model.weight_bytes(),
            system_available_bytes: None,
            energy_method: EnergyMethod::NotMeasured,
            energy_boundary: None,
            energy_joules: None,
            evidence: evidence_for_boot_env(boot_env),
        };

        let model_ref: &'static Model<'static> = model.model;
        let eos = model.tokenizer.eos;
        let mut guard = ThermalGuard::new(self.thermal_policy, self.thermal, self.clock);
        let total_tokens = cfg
            .output_tokens
            .saturating_mul(cfg.warmup_runs.saturating_add(cfg.measured_runs));
        // Sensor-backed runs have no artificial 30 s cap; the explicit
        // no-sensor opt-in policy still applies its token/time envelope.
        guard
            .begin_now(total_tokens, 0)
            .map_err(|refusal| format!("thermal refused: {}", refusal.reason()))?;
        let stepper = BenchStepper::new(model_ref, &cfg, eos)
            .with_max_bytes(self.memory_budget_bytes)
            .with_kv_type(self.kv_type);
        Ok(ActiveBench {
            stepper,
            cfg,
            meta,
            backend,
            workers: request.workers,
            guard,
        })
    }
}

fn phase_label(p: StepProgress) -> String {
    format!(
        "rep {}/{} {}",
        p.rep.saturating_add(1).min(p.total_reps.max(1)),
        p.total_reps.max(1),
        p.phase.as_str()
    )
}

fn recorded_summary(rec: &BenchRecord) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "evidence: {:?}, backend: {}, runs: {} (+{} warm-up)",
        rec.evidence,
        rec.backend,
        rec.runs.len(),
        rec.config.warmup_runs
    ));
    if let Some(f) = &rec.failure {
        out.push_str(&format!("\nfailure: {}", f));
    }
    if !rec.runs.is_empty() {
        let prompt_len = rec.config.prompt_tokens.len();
        let prefill: Vec<u64> = rec.runs.iter().map(|r| r.prefill_ns).collect();
        let ttft: Vec<u64> = rec.runs.iter().map(|r| r.ttft_ns).collect();
        let lat: Vec<u64> = rec
            .runs
            .iter()
            .flat_map(|r| r.token_latencies_ns.iter().copied())
            .collect();
        let ps = summarize(&prefill);
        if ps.median > 0.0 {
            out.push_str(&format!(
                "\nprefill: {:.2} tok/s ({:.3} ms)",
                prompt_len as f64 * 1e9 / ps.median,
                ps.median / 1e6
            ));
        } else {
            out.push_str("\nprefill: N/A");
        }
        let ts = summarize(&ttft);
        if !ttft.is_empty() && ts.median > 0.0 {
            out.push_str(&format!("\nttft: {:.3} ms", ts.median / 1e6));
        } else {
            out.push_str("\nttft: N/A");
        }
        let ls = summarize(&lat);
        if !lat.is_empty() && ls.median > 0.0 {
            out.push_str(&format!(
                "\ndecode: {:.2} tok/s (median {:.3} ms/tok, p95 {:.3} ms, n={})",
                1e9 / ls.median,
                ls.median / 1e6,
                ls.p95 / 1e6,
                ls.n
            ));
        } else {
            out.push_str("\ndecode: N/A");
        }
    }
    out
}

impl BenchRunner for RealBenchRunner {
    fn start(&mut self, request: &BenchRequest) -> Result<(), String> {
        if self.active.is_some() {
            return Err(String::from("benchmark already running"));
        }
        let active = self.prepare(request)?;
        self.cancel_requested.store(false, Ordering::Relaxed);
        self.active = Some(active);
        Ok(())
    }

    fn step(&mut self, now_ns: u64) -> BenchStatus {
        self.step_polled(now_ns, &mut || false)
    }

    fn step_polled(&mut self, _now_ns: u64, poll: &mut dyn FnMut() -> bool) -> BenchStatus {
        if self.cancel_requested.load(Ordering::Relaxed) {
            self.active = None;
            return BenchStatus::Cancelled;
        }
        let Some(mut active) = self.active.take() else {
            return BenchStatus::Idle;
        };
        let limited = crate::engine::LimitedPool::new(self.pool, active.workers);
        let env = RunEnv {
            backend: active.backend,
            pool: &limited,
            clock: self.clock,
            thermal: self.thermal,
            freq: self.freq,
            alloc_peak: None,
            alloc_reset_peak: None,
            free_blocks: self.free_blocks,
        };
        let mut hook = GateHook {
            guard: &mut active.guard,
            cancel: &self.cancel_requested,
            poll,
        };
        let outcome = active.stepper.step(&env, &mut hook);
        // Given up from inside the step.
        if self.cancel_requested.swap(false, Ordering::Relaxed) {
            return BenchStatus::Cancelled;
        }
        match outcome {
            Ok(StepOutcome::InProgress(progress)) => {
                let phase = phase_label(progress);
                self.active = Some(active);
                BenchStatus::Running {
                    completed: progress.completed,
                    total: progress.total,
                    phase,
                }
            }
            Ok(StepOutcome::Finished(out)) => {
                let end_ns = self.clock.now_ns();
                let halted = active.guard.is_halted();
                let stop_reason = active.guard.stop_reason();
                active.guard.end_run(end_ns);
                if out.cancelled {
                    return match stop_reason {
                        Some(reason) if halted => {
                            BenchStatus::Failed(format!("thermal stop: {}", reason.as_str()))
                        }
                        _ => BenchStatus::Failed(String::from("cancelled")),
                    };
                }
                let backend_name = active.backend.name();
                let cfg = active.cfg;
                let mut rec = build_record(active.meta, &cfg, out);
                rec.backend = String::from(backend_name);
                let json = to_json(&rec);
                let summary = recorded_summary(&rec);
                BenchStatus::Finished(BenchResult {
                    record_json: json,
                    summary,
                })
            }
            Err(InferenceError::OutOfMemoryBudget { requested, .. }) => {
                BenchStatus::Failed(format!(
                    "benchmark error: OutOfMemoryBudget: the benchmark needs a session of its own of {} MB beside the chat's; lower the context on Config",
                    requested >> 20
                ))
            }
            Err(e) => BenchStatus::Failed(format!("benchmark error: {:?}", e)),
        }
    }

    fn cancel(&mut self) {
        self.cancel_requested.store(true, Ordering::Relaxed);
        self.active = None;
    }
}
