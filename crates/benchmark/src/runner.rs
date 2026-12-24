//! Platform-independent benchmark runner.
//!
//! Public API frozen by the orchestrator (Agent E and the kernel code against
//! it). Everything platform-specific arrives through [`RunEnv`] trait objects.
//!
//! The measurement loop is a resumable state machine ([`BenchStepper`]) that
//! performs at most one bounded unit per [`BenchStepper::step`] call: create a
//! session, prefill one prompt chunk, or decode one token. [`run`] and
//! [`run_with_eos`] drive the same stepper, so the TUI/UI adapter, the kernel
//! headless mode and the hosted CLI all share exactly one implementation.

use crate::{
    prompt_sha256, BenchConfig, BenchRecord, EnergyMethod, RunMeasurement, SCHEMA_VERSION,
};
use alloc::string::String;
use alloc::vec::Vec;
use compute::Backend;
use inference_core::{InferenceError, Model, Sampler, Session, SessionOptions, StepHook};
use platform_api::{Clock, CpuFrequency, ThermalSensor, WorkerPool};

/// Maximum prompt tokens processed by one bounded prefill step. Chosen as a
/// multiple of `inference-core`'s internal prefill batch (16) so splitting a
/// prompt across steps does not change its numerical chunking.
pub const PREFILL_CHUNK_TOKENS: usize = 32;

/// Platform services for a benchmark run. Optional items -> recorded as null/N/A.
#[derive(Clone, Copy)]
pub struct RunEnv<'a> {
    pub backend: &'a dyn Backend,
    pub pool: &'a dyn WorkerPool,
    pub clock: &'a dyn Clock,
    pub thermal: Option<&'a dyn ThermalSensor>,
    pub freq: Option<&'a dyn CpuFrequency>,
    /// CountingAlloc hooks (benchmark::alloc_counter): peak bytes / reset peak.
    pub alloc_peak: Option<&'a dyn Fn() -> u64>,
    pub alloc_reset_peak: Option<&'a dyn Fn()>,
    /// Live provider of the heap's free blocks used by
    /// the contract-8 admission gate before each session allocation. Called at
    /// every session admission so a long-lived platform engine never acts on
    /// a stale snapshot; `None` falls back to the stepper's static value.
    pub free_blocks: Option<inference_core::memory::FreeBlocksFn>,
}

impl core::fmt::Debug for RunEnv<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("RunEnv")
            .field("backend", &self.backend.name())
            .field("workers", &self.pool.workers())
            .field("has_thermal", &self.thermal.is_some())
            .field("has_freq", &self.freq.is_some())
            .field("has_alloc_peak", &self.alloc_peak.is_some())
            .finish()
    }
}

/// Engine-side results; the caller fills the remaining `BenchRecord` metadata
/// (device, boot_env, git commit, model sha256, evidence, ...).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunOutput {
    /// Measured runs only (warm-ups discarded).
    pub runs: Vec<RunMeasurement>,
    /// `Session::new` time of the first run; `None` when no session was
    /// created (for example before the first step or after an early failure).
    pub engine_init_ns: Option<u64>,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_engine_alloc_bytes: Option<u64>,
    /// The step hook returned false; `runs` holds completed reps.
    pub cancelled: bool,
    /// The sessions' K/V cache type; `None` if no run was driven.
    pub kv_type: Option<inference_core::KvType>,
    /// The sessions' prefill chunk, likewise.
    pub prefill_batch: Option<usize>,
}

/// Every metadata field of `BenchRecord` that the engine cannot know.
#[derive(Clone, Debug, PartialEq)]
pub struct RecordMeta {
    pub device: String,
    pub hardware_variant: Option<String>,
    pub boot_env: platform_api::BootEnvironment,
    pub firmware: Option<String>,
    pub git_commit: String,
    pub build_id: String,
    pub compiler: String,
    pub target_features: String,
    pub cpu_features: platform_api::CpuFeatures,
    pub model_sha256: String,
    pub model_arch: String,
    pub quantization: String,
    pub model_load_ns: Option<u64>,
    pub weight_bytes: u64,
    pub system_available_bytes: Option<u64>,
    pub energy_method: EnergyMethod,
    pub energy_boundary: Option<String>,
    pub energy_joules: Option<f64>,
    pub evidence: crate::EvidenceLevel,
}

/// Phase of a running benchmark, for progress reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BenchPhase {
    /// Allocating the session for the next repetition.
    Init,
    /// Running one prompt-token chunk.
    Prefill,
    /// Generating/decoding one token.
    Decode,
    /// All repetitions are complete (or cancelled/failed).
    Finished,
}

impl BenchPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Finished => "finished",
        }
    }
}

/// Bounded-work progress of a [`BenchStepper`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepProgress {
    /// Bounded units completed so far (prefill chunks + generated tokens).
    pub completed: usize,
    /// Estimated total bounded units across all warm-up and measured reps.
    pub total: usize,
    pub phase: BenchPhase,
    /// Zero-based index of the active repetition.
    pub rep: usize,
    /// Total warm-up + measured repetitions requested.
    pub total_reps: usize,
}

/// Result of one [`BenchStepper::step`].
#[derive(Clone, Debug, PartialEq)]
pub enum StepOutcome {
    /// One bounded unit completed; the run is not finished yet.
    InProgress(StepProgress),
    /// The run finished (normally or cancelled); repeated calls return the
    /// same output.
    Finished(RunOutput),
}

fn read_thermal(thermal: Option<&dyn ThermalSensor>) -> Option<i32> {
    thermal.and_then(|t| t.read_millicelsius())
}

fn read_freq(freq: Option<&dyn CpuFrequency>) -> Option<u32> {
    // Sample the core executing the benchmark driver, never a hard-coded
    // CPU 0. Sources that cannot identify the current core return None and
    // the record honestly stores null.
    freq.and_then(|f| f.current_khz_this_core())
}

enum RepPhase {
    Prefill,
    Decode { next_token: u32 },
}

struct RepState<'m, 'a> {
    session: Session<'m, 'a>,
    sampler: Sampler,
    measurement: RunMeasurement,
    t0_ns: u64,
    prompt_offset: usize,
    phase: RepPhase,
}

/// Resumable stepwise benchmark runner.
///
/// Each call to [`step`](Self::step) performs at most one bounded unit of work
/// (session initialisation, one prefill chunk of at most
/// [`PREFILL_CHUNK_TOKENS`] tokens, or the session chunk when
/// [`with_prefill_batch`](Self::with_prefill_batch) set a larger one, or one
/// decode/sample token) and returns
/// progress. `run`/`run_with_eos` drive this stepper in a tight loop; the TUI
/// adapter drives it once per UI tick, yielding between units so input and
/// cancellation stay responsive. Cancellation may happen through the step
/// hook (between layers) or through [`cancel`](Self::cancel) between steps;
/// in both cases the incomplete repetition is discarded and completed
/// measured runs are kept.
pub struct BenchStepper<'m, 'a> {
    model: &'m Model<'a>,
    cfg: BenchConfig,
    eos_token: Option<u32>,
    max_bytes: u64,
    /// Session prefill chunk (`Session::new_with_prefill_batch`); `None`
    /// keeps the engine default (`Session::new`).
    prefill_batch: Option<usize>,
    kv_type: inference_core::KvType,
    /// Measured largest contiguous free block used by the admission gate;
    /// `None` leaves budget-only admission.
    largest_free_block: Option<u64>,
    /// Last contiguous-admission refusal raised by `step`, if any.
    last_admission_refusal: Option<inference_core::memory::SessionAdmissionRefusal>,
    runs: Vec<RunMeasurement>,
    engine_init_ns: Option<u64>,
    kv_cache_bytes: u64,
    scratch_bytes: u64,
    peak_engine_alloc_bytes: Option<u64>,
    cancelled: bool,
    finished: bool,
    cancel_requested: bool,
    rep_index: usize,
    total_reps: usize,
    total_units: usize,
    completed_units: usize,
    rep: Option<RepState<'m, 'a>>,
    error: Option<InferenceError>,
}

impl core::fmt::Debug for BenchStepper<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BenchStepper")
            .field("cfg", &self.cfg)
            .field("max_bytes", &self.max_bytes)
            .field("prefill_batch", &self.prefill_batch)
            .field("rep_index", &self.rep_index)
            .field("total_reps", &self.total_reps)
            .field("completed_units", &self.completed_units)
            .field("total_units", &self.total_units)
            .field("cancelled", &self.cancelled)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<'m, 'a> BenchStepper<'m, 'a> {
    /// Creates a stepper for `cfg` on `model`. `cfg` is cloned once so the
    /// stepper is self-contained and can be owned by a UI adapter.
    pub fn new(model: &'m Model<'a>, cfg: &BenchConfig, eos_token: Option<u32>) -> Self {
        let total_reps = cfg.warmup_runs.saturating_add(cfg.measured_runs);
        Self {
            model,
            cfg: cfg.clone(),
            eos_token,
            max_bytes: u64::MAX,
            prefill_batch: None,
            kv_type: inference_core::KvType::F32,
            largest_free_block: None,
            last_admission_refusal: None,
            runs: Vec::with_capacity(cfg.measured_runs),
            engine_init_ns: None,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
            peak_engine_alloc_bytes: None,
            cancelled: false,
            finished: false,
            cancel_requested: false,
            rep_index: 0,
            total_reps,
            total_units: Self::units(cfg, PREFILL_CHUNK_TOKENS),
            completed_units: 0,
            rep: None,
            error: None,
        }
    }

    /// Sets the per-session memory budget passed to [`SessionOptions::max_bytes`].
    /// Defaults to `u64::MAX` (the frozen `run` behaviour).
    pub fn with_max_bytes(mut self, max_bytes: u64) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Sets the session prefill chunk, as the platform's own chat path uses
    /// it (hosted and Android CPU: `HOSTED_PREFILL_BATCH`). Each prefill step
    /// then feeds whole chunks, so the run measures the same chunking. Must
    /// be in the engine's accepted range; `Session` rejects other values.
    pub fn with_prefill_batch(mut self, prefill_batch: usize) -> Self {
        self.prefill_batch = Some(prefill_batch);
        self.total_units = Self::units(&self.cfg, self.step_tokens());
        self
    }

    /// Sets the KV cache's number type (default `F32`).
    pub fn with_kv_type(mut self, kv_type: inference_core::KvType) -> Self {
        self.kv_type = kv_type;
        self
    }

    /// Prompt tokens fed per prefill step: [`PREFILL_CHUNK_TOKENS`], or the
    /// session chunk when that is larger.
    fn step_tokens(&self) -> usize {
        self.prefill_batch
            .map_or(PREFILL_CHUNK_TOKENS, |b| b.max(PREFILL_CHUNK_TOKENS))
    }

    fn units(cfg: &BenchConfig, step_tokens: usize) -> usize {
        let total_reps = cfg.warmup_runs.saturating_add(cfg.measured_runs);
        let per_rep = cfg
            .prompt_tokens
            .len()
            .div_ceil(step_tokens)
            .saturating_add(cfg.output_tokens);
        total_reps.saturating_mul(per_rep)
    }

    /// Records the measured largest contiguous free block used by the
    /// contract-8 admission gate before each session allocation.
    pub fn with_largest_free_block(mut self, largest_free_block: u64) -> Self {
        self.largest_free_block = Some(largest_free_block);
        self
    }

    /// Typed refusal from the last refused session admission, if any.
    pub fn last_admission_refusal(
        &self,
    ) -> Option<inference_core::memory::SessionAdmissionRefusal> {
        self.last_admission_refusal
    }

    /// The benchmark configuration this stepper is executing.
    pub fn config(&self) -> &BenchConfig {
        &self.cfg
    }

    /// Current progress (also updated between steps).
    pub fn progress(&self) -> StepProgress {
        let phase = match &self.rep {
            Some(rep) => match rep.phase {
                RepPhase::Prefill => BenchPhase::Prefill,
                RepPhase::Decode { .. } => BenchPhase::Decode,
            },
            None if self.finished => BenchPhase::Finished,
            None => BenchPhase::Init,
        };
        self.progress_for(phase)
    }

    fn progress_for(&self, phase: BenchPhase) -> StepProgress {
        StepProgress {
            completed: self.completed_units,
            total: self.total_units,
            phase,
            rep: self.rep_index,
            total_reps: self.total_reps,
        }
    }

    /// Requests cancellation between steps. The next `step` discards the
    /// in-progress repetition and returns `Finished` with `cancelled = true`.
    pub fn cancel(&mut self) {
        if !self.finished {
            self.cancel_requested = true;
        }
    }

    /// Whether the run has reached a terminal state.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    fn has_more_reps(&self) -> bool {
        self.rep_index < self.total_reps
            && !(self.rep_index >= self.cfg.warmup_runs && self.cfg.measured_runs == 0)
    }

    fn build_output(&self) -> RunOutput {
        RunOutput {
            kv_type: Some(self.kv_type),
            // `Session::new`'s chunk is 16.
            prefill_batch: Some(self.prefill_batch.unwrap_or(16)),
            runs: self.runs.clone(),
            engine_init_ns: self.engine_init_ns,
            kv_cache_bytes: self.kv_cache_bytes,
            scratch_bytes: self.scratch_bytes,
            peak_engine_alloc_bytes: self.peak_engine_alloc_bytes,
            cancelled: self.cancelled,
        }
    }

    fn record_peak(&mut self, env: &RunEnv<'_>) {
        if let Some(peak) = env.alloc_peak {
            let v = peak();
            self.peak_engine_alloc_bytes =
                Some(self.peak_engine_alloc_bytes.map_or(v, |p| p.max(v)));
        }
    }

    fn finish_cancelled(&mut self, env: &RunEnv<'_>) -> StepOutcome {
        self.record_peak(env);
        self.cancelled = true;
        self.finished = true;
        self.rep = None;
        StepOutcome::Finished(self.build_output())
    }

    fn finish_rep(&mut self, mut rep: RepState<'m, 'a>, env: &RunEnv<'_>) -> StepOutcome {
        let end_temp = read_thermal(env.thermal);
        let end_khz = read_freq(env.freq);
        rep.measurement.temperature_end_mc = end_temp;
        rep.measurement.cpu_khz_end = end_khz;
        rep.measurement.record_sample(end_temp, end_khz);
        self.record_peak(env);
        let measured = self.rep_index >= self.cfg.warmup_runs;
        if measured {
            self.runs.push(rep.measurement);
        }
        self.rep_index += 1;
        self.rep = None;
        if self.has_more_reps() {
            StepOutcome::InProgress(self.progress_for(BenchPhase::Init))
        } else {
            self.finished = true;
            StepOutcome::Finished(self.build_output())
        }
    }

    /// Performs at most one bounded unit of benchmark work.
    pub fn step(
        &mut self,
        env: &RunEnv<'_>,
        hook: &mut dyn StepHook,
    ) -> Result<StepOutcome, InferenceError> {
        if let Some(err) = self.error {
            return Err(err);
        }
        if self.finished {
            return Ok(StepOutcome::Finished(self.build_output()));
        }
        if self.cancel_requested {
            return Ok(self.finish_cancelled(env));
        }
        if self.rep.is_none() {
            if !self.has_more_reps() {
                self.finished = true;
                return Ok(StepOutcome::Finished(self.build_output()));
            }
            if let Some(reset) = env.alloc_reset_peak {
                reset();
            }
            let init_start = env.clock.now_ns();
            let opts = SessionOptions {
                kv_type: self.kv_type,
                context_len: self.cfg.context_len,
                max_bytes: self.max_bytes,
            };
            // Contract-8 gate: plan every session buffer and admit the
            // sequence against the budget and largest free block before
            // Session::new allocates state.
            let plan = match self.prefill_batch {
                Some(b) => Session::plan_with_prefill_batch(self.model, &opts, b),
                None => Session::plan(self.model, &opts),
            };
            let plan = match plan {
                Ok(plan) => plan,
                Err(e) => {
                    self.error = Some(e);
                    self.finished = true;
                    return Err(e);
                }
            };
            let admitted = match env.free_blocks {
                Some(provider) => {
                    let mut blocks = [0u64; 64];
                    let n = provider(&mut blocks).min(blocks.len());
                    inference_core::memory::admit_session_plan_in(
                        &plan,
                        Some(opts.max_bytes),
                        &mut blocks[..n],
                    )
                }
                None => inference_core::memory::admit_session_plan(
                    &plan,
                    Some(opts.max_bytes),
                    self.largest_free_block,
                ),
            };
            if let Err(refusal) = admitted {
                self.last_admission_refusal = Some(refusal);
                let e = InferenceError::OutOfMemoryBudget {
                    requested: refusal.plan_total_bytes,
                };
                self.error = Some(e);
                self.finished = true;
                return Err(e);
            }
            self.last_admission_refusal = None;
            let session = match self.prefill_batch {
                Some(b) => Session::new_with_prefill_batch(self.model, opts, b),
                None => Session::new(self.model, opts),
            };
            let session = match session {
                Ok(s) => s,
                Err(e) => {
                    self.error = Some(e);
                    self.finished = true;
                    return Err(e);
                }
            };
            let init_end = env.clock.now_ns();
            if self.engine_init_ns.is_none() {
                self.engine_init_ns = Some(init_end.saturating_sub(init_start));
            }
            if self.rep_index == 0 {
                let mem = session.memory();
                self.kv_cache_bytes = mem.kv_cache_bytes;
                self.scratch_bytes = mem.scratch_bytes;
            }
            let sampler = Sampler::new(self.cfg.sampler, self.model.config.vocab_size);
            let start_temp = read_thermal(env.thermal);
            let start_khz = read_freq(env.freq);
            let mut measurement = RunMeasurement {
                temperature_start_mc: start_temp,
                cpu_khz_start: start_khz,
                ..RunMeasurement::default()
            };
            measurement.record_sample(start_temp, start_khz);
            self.rep = Some(RepState {
                session,
                sampler,
                measurement,
                t0_ns: 0,
                prompt_offset: 0,
                phase: RepPhase::Prefill,
            });
            return Ok(StepOutcome::InProgress(self.progress_for(BenchPhase::Init)));
        }

        let mut rep = match self.rep.take() {
            Some(rep) => rep,
            None => return Ok(StepOutcome::Finished(self.build_output())),
        };
        // Sample at every bounded step boundary (before timed work), so a
        // mid-run spike or throttle is visible in min/max, not only at the
        // start and end of the repetition.
        rep.measurement
            .record_sample(read_thermal(env.thermal), read_freq(env.freq));
        match rep.phase {
            RepPhase::Prefill => {
                let prompt_len = self.cfg.prompt_tokens.len();
                if prompt_len == 0 {
                    self.error = Some(InferenceError::EmptyInput);
                    self.finished = true;
                    return Err(InferenceError::EmptyInput);
                }
                let start = rep.prompt_offset;
                let n = (prompt_len - start).min(self.step_tokens());
                let mut chunk = [0u32; inference_core::MAX_PREFILL_BATCH];
                chunk[..n].copy_from_slice(&self.cfg.prompt_tokens[start..start + n]);
                let before = env.clock.now_ns();
                if start == 0 {
                    rep.t0_ns = before;
                }
                match rep.session.prefill_part(
                    &chunk[..n],
                    start + n == prompt_len,
                    env.backend,
                    env.pool,
                    hook,
                ) {
                    Ok(()) => {
                        let after = env.clock.now_ns();
                        rep.measurement.prefill_ns = rep
                            .measurement
                            .prefill_ns
                            .saturating_add(after.saturating_sub(before));
                        rep.prompt_offset += n;
                        self.completed_units = self.completed_units.saturating_add(1);
                        if rep.prompt_offset < prompt_len {
                            self.rep = Some(rep);
                            return Ok(StepOutcome::InProgress(
                                self.progress_for(BenchPhase::Prefill),
                            ));
                        }
                        if self.cfg.output_tokens == 0 {
                            rep.measurement.ttft_ns = rep.measurement.prefill_ns;
                            return Ok(self.finish_rep(rep, env));
                        }
                        let next = rep.sampler.sample(rep.session.logits());
                        let ttft_now = env.clock.now_ns();
                        rep.measurement.ttft_ns = ttft_now.saturating_sub(rep.t0_ns);
                        rep.phase = RepPhase::Decode { next_token: next };
                        self.rep = Some(rep);
                        Ok(StepOutcome::InProgress(
                            self.progress_for(BenchPhase::Prefill),
                        ))
                    }
                    Err(InferenceError::Cancelled) => Ok(self.finish_cancelled(env)),
                    Err(e) => {
                        self.error = Some(e);
                        self.finished = true;
                        Err(e)
                    }
                }
            }
            RepPhase::Decode { next_token } => {
                if self.cfg.stop_at_eos && self.eos_token == Some(next_token) {
                    return Ok(self.finish_rep(rep, env));
                }
                rep.measurement.generated.push(next_token);
                let is_last = rep.measurement.generated.len() >= self.cfg.output_tokens;
                if is_last {
                    self.completed_units = self.completed_units.saturating_add(1);
                    return Ok(self.finish_rep(rep, env));
                }
                let d0 = env.clock.now_ns();
                match rep.session.decode(next_token, env.backend, env.pool, hook) {
                    Ok(()) => {
                        let sampled = rep.sampler.sample(rep.session.logits());
                        let dt = env.clock.now_ns().saturating_sub(d0);
                        rep.measurement.token_latencies_ns.push(dt);
                        self.completed_units = self.completed_units.saturating_add(1);
                        if self.cfg.stop_at_eos && self.eos_token == Some(sampled) {
                            return Ok(self.finish_rep(rep, env));
                        }
                        rep.phase = RepPhase::Decode {
                            next_token: sampled,
                        };
                        self.rep = Some(rep);
                        Ok(StepOutcome::InProgress(
                            self.progress_for(BenchPhase::Decode),
                        ))
                    }
                    Err(InferenceError::Cancelled) => Ok(self.finish_cancelled(env)),
                    Err(e) => {
                        self.error = Some(e);
                        self.finished = true;
                        Err(e)
                    }
                }
            }
        }
    }
}

/// Warm-ups then measured runs, fresh `Session` each rep, fixed-work per
/// `cfg.stop_at_eos`. `run` cannot know the tokenizer's EOS id; use
/// [`run_with_eos`] when `stop_at_eos` is true. When `stop_at_eos` is false
/// EOS is ignored and exactly `output_tokens` tokens are emitted.
pub fn run(
    model: &Model<'_>,
    cfg: &BenchConfig,
    env: &RunEnv<'_>,
    hook: &mut dyn StepHook,
) -> Result<RunOutput, InferenceError> {
    run_with_eos(model, cfg, env, hook, None)
}

/// As [`run_with_eos`], with the session prefill chunk set through
/// [`BenchStepper::with_prefill_batch`], and an `F32` KV cache.
pub fn run_with_prefill_batch(
    model: &Model<'_>,
    cfg: &BenchConfig,
    env: &RunEnv<'_>,
    hook: &mut dyn StepHook,
    eos_token: Option<u32>,
    prefill_batch: usize,
) -> Result<RunOutput, InferenceError> {
    let stepper = BenchStepper::new(model, cfg, eos_token).with_prefill_batch(prefill_batch);
    run_stepper(stepper, env, hook)
}

/// Drives a configured [`BenchStepper`] to its end.
pub fn run_stepper(
    mut stepper: BenchStepper<'_, '_>,
    env: &RunEnv<'_>,
    hook: &mut dyn StepHook,
) -> Result<RunOutput, InferenceError> {
    loop {
        match stepper.step(env, hook)? {
            StepOutcome::InProgress(_) => {}
            StepOutcome::Finished(out) => return Ok(out),
        }
    }
}

/// As [`run`], with an explicit EOS token id for `cfg.stop_at_eos == true`.
/// Drives the shared [`BenchStepper`] one bounded unit at a time.
pub fn run_with_eos(
    model: &Model<'_>,
    cfg: &BenchConfig,
    env: &RunEnv<'_>,
    hook: &mut dyn StepHook,
    eos_token: Option<u32>,
) -> Result<RunOutput, InferenceError> {
    let mut stepper = BenchStepper::new(model, cfg, eos_token);
    loop {
        match stepper.step(env, hook)? {
            StepOutcome::InProgress(_) => {}
            StepOutcome::Finished(out) => return Ok(out),
        }
    }
}

/// Records a thermal guard stop reason in the saved record's `failure` field,
/// replacing a generic `"cancelled"` marker. Returns `true` when a reason was
/// applied. The reason names the actual `ThermalReason` (for example
/// `OverTemperature`, `RapidRise`, `SensorLost`, `TimeBudget`), so a saved
/// JSON record distinguishes thermal stops from user cancellation.
pub fn note_thermal_stop(record: &mut BenchRecord, reason: Option<&str>) -> bool {
    match reason {
        Some(reason) if !reason.is_empty() => {
            record.failure = Some(alloc::format!("thermal stop: {reason}"));
            true
        }
        _ => false,
    }
}

/// Fills a `BenchRecord` from caller metadata + engine output (pure helper).
/// `prompt_sha256` is computed here from `cfg.prompt_tokens`.
pub fn build_record(meta: RecordMeta, cfg: &BenchConfig, out: RunOutput) -> BenchRecord {
    let failure = if out.cancelled {
        Some(String::from("cancelled"))
    } else {
        None
    };
    let prompt_sha256 = prompt_sha256(&cfg.prompt_tokens);
    let provenance = crate::provenance::Provenance::from_build_and_runs(
        &meta.model_sha256,
        &prompt_sha256,
        meta.evidence,
        &out.runs,
    );
    BenchRecord {
        schema_version: SCHEMA_VERSION,
        device: meta.device,
        hardware_variant: meta.hardware_variant,
        boot_env: meta.boot_env,
        firmware: meta.firmware,
        git_commit: meta.git_commit,
        build_id: meta.build_id,
        compiler: meta.compiler,
        target_features: meta.target_features,
        cpu_features: meta.cpu_features,
        // The frozen `RecordMeta` has no backend field; callers overwrite
        // `record.backend` with `env.backend.name()` after `build_record`.
        backend: String::from("unknown"),
        model_sha256: meta.model_sha256,
        model_arch: meta.model_arch,
        quantization: meta.quantization,
        prompt_sha256,
        config: cfg.clone(),
        model_load_ns: meta.model_load_ns,
        engine_init_ns: out.engine_init_ns,
        weight_bytes: meta.weight_bytes,
        kv_cache_bytes: out.kv_cache_bytes,
        scratch_bytes: out.scratch_bytes,
        peak_engine_alloc_bytes: out.peak_engine_alloc_bytes,
        system_available_bytes: meta.system_available_bytes,
        runs: out.runs,
        energy_method: meta.energy_method,
        energy_boundary: meta.energy_boundary,
        energy_joules: meta.energy_joules,
        evidence: meta.evidence,
        failure,
        provenance,
        workload: None,
        kv_type: out.kv_type.map(|kv| String::from(kv.name())),
        prefill_batch: out.prefill_batch.and_then(|n| u32::try_from(n).ok()),
        // One pool size for both phases; a caller that sizes them apart
        // overwrites these, as it does `backend`.
        prefill_workers: u32::try_from(cfg.workers).ok(),
        decode_workers: u32::try_from(cfg.workers).ok(),
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use alloc::vec::Vec;
    use backend_scalar::Scalar;
    use inference_core::SamplerConfig;
    use model_format::{Gguf, Limits};
    use platform_api::{Clock, InlinePool};

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn push_kv(out: &mut Vec<u8>, key: &str, ty: u32) {
        push_str(out, key);
        out.extend_from_slice(&ty.to_le_bytes());
    }
    fn push_str_kv(out: &mut Vec<u8>, key: &str, val: &str) {
        push_kv(out, key, 8);
        push_str(out, val);
    }
    fn push_u32_kv(out: &mut Vec<u8>, key: &str, val: u32) {
        push_kv(out, key, 4);
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_f32_kv(out: &mut Vec<u8>, key: &str, val: f32) {
        push_kv(out, key, 6);
        out.extend_from_slice(&val.to_le_bytes());
    }

    fn tiny_gguf() -> Vec<u8> {
        struct T {
            name: &'static str,
            dims: [u64; 2],
            n_dims: u32,
            fill: f32,
        }
        let tensors = [
            T {
                name: "token_embd.weight",
                dims: [2, 4],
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
        let mut kv = Vec::new();
        push_str_kv(&mut kv, "general.architecture", "llama");
        push_kv(&mut kv, "tokenizer.ggml.tokens", 9);
        kv.extend_from_slice(&8u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for t in ["<unk>", "<s>", "</s>", "a"] {
            push_str(&mut kv, t);
        }
        push_u32_kv(&mut kv, "llama.embedding_length", 2);
        push_u32_kv(&mut kv, "llama.feed_forward_length", 4);
        push_u32_kv(&mut kv, "llama.block_count", 1);
        push_u32_kv(&mut kv, "llama.attention.head_count", 1);
        push_u32_kv(&mut kv, "llama.attention.head_count_kv", 1);
        push_u32_kv(&mut kv, "llama.context_length", 128);
        push_f32_kv(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        push_u32_kv(&mut kv, "llama.rope.dimension_count", 2);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&10u64.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut offset = 0u64;
        let mut sizes = Vec::new();
        for t in &tensors {
            push_str(&mut out, t.name);
            out.extend_from_slice(&t.n_dims.to_le_bytes());
            for d in t.dims.iter().take(t.n_dims as usize) {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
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
            out.extend(core::iter::repeat_n(0u8, pad));
        }
        out
    }

    struct StepClock;
    impl Clock for StepClock {
        fn now_ns(&self) -> u64 {
            1
        }
    }

    #[test]
    fn stepper_admission_refusal_reports_plan_total_and_largest_free_block() {
        let bytes = tiny_gguf();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let cfg = BenchConfig {
            prompt_tokens: alloc::vec![1, 2, 3],
            output_tokens: 4,
            context_len: 32,
            workers: 1,
            warmup_runs: 0,
            measured_runs: 1,
            sampler: SamplerConfig::GREEDY,
            stop_at_eos: false,
            ui_enabled: false,
        };
        let clock = StepClock;
        let env = RunEnv {
            backend: &Scalar,
            pool: &InlinePool,
            clock: &clock,
            thermal: None,
            freq: None,
            alloc_peak: None,
            alloc_reset_peak: None,
            free_blocks: None,
        };
        let mut hook = inference_core::NoHook;
        let mut stepper = BenchStepper::new(&model, &cfg, None).with_largest_free_block(0);
        let err = stepper.step(&env, &mut hook).unwrap_err();
        let refusal = stepper.last_admission_refusal().expect("refusal recorded");
        assert_eq!(refusal.largest_free_block, Some(0));
        assert_eq!(
            err,
            InferenceError::OutOfMemoryBudget {
                requested: refusal.plan_total_bytes
            }
        );
        let message = refusal.message();
        assert!(message.contains("plan total "));
        assert!(message.contains("largest free block is 0 bytes"));
    }

    fn no_free_blocks(_: &mut [u64]) -> usize {
        0
    }

    #[test]
    fn live_free_blocks_provider_is_consulted_at_session_admission() {
        let bytes = tiny_gguf();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let cfg = BenchConfig {
            prompt_tokens: alloc::vec![1, 2, 3],
            output_tokens: 4,
            context_len: 32,
            workers: 1,
            warmup_runs: 0,
            measured_runs: 1,
            sampler: SamplerConfig::GREEDY,
            stop_at_eos: false,
            ui_enabled: false,
        };
        let clock = StepClock;
        let env = RunEnv {
            backend: &Scalar,
            pool: &InlinePool,
            clock: &clock,
            thermal: None,
            freq: None,
            alloc_peak: None,
            alloc_reset_peak: None,
            free_blocks: Some(no_free_blocks),
        };
        let mut hook = inference_core::NoHook;
        // The static value is generous, so only the live provider can refuse.
        let mut stepper = BenchStepper::new(&model, &cfg, None).with_largest_free_block(u64::MAX);
        let err = stepper.step(&env, &mut hook).unwrap_err();
        let refusal = stepper.last_admission_refusal().expect("refusal recorded");
        assert_eq!(refusal.largest_free_block, Some(0));
        assert_eq!(
            err,
            InferenceError::OutOfMemoryBudget {
                requested: refusal.plan_total_bytes
            }
        );
        assert!(refusal.message().contains("largest free block is 0 bytes"));
    }
}
