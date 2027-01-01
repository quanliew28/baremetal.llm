//! Headless inference mode (`bmllm.mode=infer`): embedded GGUF -> tokenizer ->
//! Model/Session -> greedy 64-token generation with the PSCI WorkerPool.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::board::KernelPlatform;
use backend_aarch64::Aarch64;
use backend_api::{Alignment, FallbackPolicy};
use benchmark::thermal_guard::ThermalGuard;
use compute::{Backend, GgmlType};
use inference_core::{
    AcceleratorConfig, AcceleratorDetachOutcome, Model, Sampler, SamplerConfig, Session,
    SessionOptions, StepHook,
};
use model_format::{Gguf, Limits};
use platform_api::{Clock, Console, WorkerPool};
use telemetry::{LayerTimer, Profiler};
use tokenizer::{Tokenizer, Utf8Stream};

use crate::ALLOC;

/// Runtime profiling switch (`bmllm.profile=0|off|false` disables; default is
/// enabled when the `profiling` feature was compiled in).
pub(crate) fn profiling_enabled(platform: &KernelPlatform) -> bool {
    if !Profiler::compiled_in() {
        return false;
    }
    match platform.bootargs().and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.profile="))
    }) {
        Some("0") | Some("off") | Some("false") => false,
        Some("1") | Some("on") | Some("true") => true,
        _ => true,
    }
}

/// Prints the machine-readable profile line in the existing `BMLLM:` style.
pub(crate) fn emit_profile(platform: &KernelPlatform, profiler: &Profiler, mode: &str) {
    emit_profile_with_accel(platform, profiler, mode, None);
}

/// Same line, with optional accelerator provenance appended inside the JSON
/// object when an accelerator is attached (K2/K4). Default runs keep exact
/// existing output.
fn emit_profile_with_accel(
    platform: &KernelPlatform,
    profiler: &Profiler,
    mode: &str,
    accel: Option<AccelProvenance>,
) {
    let snapshot = profiler.snapshot();
    let mut json = String::new();
    if telemetry::write_profile_json(&snapshot, &mut json).is_ok() {
        if let Some(accel) = accel {
            if json.ends_with('}') {
                json.pop();
                json.push_str(&format!(
                    ",\"accel_backend\":\"{}\",\"accel_kernel\":\"{}\"}}",
                    accel.backend, accel.kernel_id
                ));
            }
        }
        let label = crate::bench_mode::timing_label(platform.info.boot_env);
        println!("BMLLM: PROFILE mode={} label=\"{}\" {}", mode, label, json);
    }
}

fn emit_infer_profile(
    platform: &KernelPlatform,
    profiler: &Profiler,
    accel: Option<AccelProvenance>,
) {
    emit_profile_with_accel(platform, profiler, "infer", accel);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AccelProvenance {
    backend: &'static str,
    kernel_id: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AccelCounters {
    backend_id: u8,
    cpu_nodes: u64,
    accel_nodes: u64,
    cpu_matmul: u64,
    accel_matmul: u64,
    logical_matmul: u64,
    fallback_total: u64,
    schedule_fallback_nodes: u64,
    timeouts: u64,
    poison_events: u64,
    executed_nodes: u64,
    placed_nodes: u64,
    bounded_waits: u64,
}

/// Ledger-backed `BackendMemory` for the bare-metal kernel: admits each
/// accelerator allocation against the remaining session budget and the live
/// heap's largest free block before X5 makes it, and releases on detach.
struct KernelBackendMemory {
    ledger: telemetry::memory::MemoryLedger,
    charged: u64,
}

impl KernelBackendMemory {
    fn new(budget: u64) -> Self {
        let mut ledger = telemetry::memory::MemoryLedger::new();
        ledger.budget = Some(budget);
        Self { ledger, charged: 0 }
    }
}

impl inference_core::memory::BackendMemory for KernelBackendMemory {
    fn admit_and_charge(&mut self, bytes: u64) -> bool {
        let stats = crate::board::heap::stats();
        if stats.initialized {
            self.ledger.largest_free_block = Some(stats.largest_free_block);
        }
        if !self.ledger.admit(bytes) {
            return false;
        }
        self.ledger
            .add(telemetry::memory::MemCategory::BackendBuffers, bytes);
        self.charged = self.charged.saturating_add(bytes);
        true
    }

    fn release(&mut self, bytes: u64) {
        self.ledger
            .sub(telemetry::memory::MemCategory::BackendBuffers, bytes);
        self.charged = self.charged.saturating_sub(bytes);
    }
}

/// Refuses the OUNPU f32 adapter for non-Llama/non-F32 models with a typed
/// reason rather than silently running CPU.
fn accel_model_refusal(gguf: &Gguf<'_>, model: &Model<'_>) -> Option<crate::AccelRefusalReason> {
    if model.is_qwen35() || model.is_lfm3() {
        return Some(crate::AccelRefusalReason::UnsupportedArchitecture);
    }
    if model.is_paged() {
        return Some(crate::AccelRefusalReason::UnsupportedModel);
    }
    if !gguf.tensors().iter().all(|t| t.ty == GgmlType::F32) {
        return Some(crate::AccelRefusalReason::NonF32Model);
    }
    None
}

fn accel_counts(session: &Session<'_, '_>) -> AccelCounters {
    let report = session.backend_execution_report();
    let fallback = session.fallback_counts();
    let sched = session.schedule_stats();
    let op_counts = session.op_counters();
    AccelCounters {
        backend_id: report.backend_id.unwrap_or_default(),
        cpu_nodes: report.node_ops_per_backend[0],
        accel_nodes: report.node_ops_per_backend[1],
        cpu_matmul: report.matmul_ops_per_backend[0],
        accel_matmul: report.matmul_ops_per_backend[1],
        logical_matmul: op_counts.matmul,
        fallback_total: fallback.total(),
        schedule_fallback_nodes: sched.fallback_nodes,
        timeouts: sched.timeouts,
        poison_events: sched.poison_events,
        executed_nodes: sched.executed_nodes,
        placed_nodes: sched.placed_nodes,
        bounded_waits: sched.bounded_waits,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_accel_compare(
    model: &Model<'_>,
    session_opts: SessionOptions,
    accel: &mut Session<'_, '_>,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    prompt_tokens: &[u32],
    hook: &mut dyn StepHook,
    max_tokens: usize,
) -> bool {
    let mut cpu = match Session::new(model, session_opts) {
        Ok(s) => s,
        Err(e) => {
            println!("BMLLM: ACCEL_COMPARE FAIL cpu session {:?}", e);
            return false;
        }
    };
    if let Err(e) = accel.prefill(prompt_tokens, backend, pool, hook) {
        println!("BMLLM: ACCEL_COMPARE FAIL accel prefill {:?}", e);
        return false;
    }
    if let Err(e) = cpu.prefill(prompt_tokens, backend, pool, hook) {
        println!("BMLLM: ACCEL_COMPARE FAIL cpu prefill {:?}", e);
        return false;
    }
    let mut sampler_acc = Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
    let mut sampler_cpu = Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
    let mut max_diff = 0.0f32;
    let mut steps_compared = 0u64;
    let mut logits_compared = 0u64;
    let mut non_bit_equal = 0u64;
    let mut matched = 0u64;
    let mut tokens_match = true;
    for step in 0..max_tokens {
        let a = accel.logits();
        let c = cpu.logits();
        if a.len() != c.len() {
            println!(
                "BMLLM: ACCEL_COMPARE FAIL logits len {} vs {}",
                a.len(),
                c.len()
            );
            return false;
        }
        for (&x, &y) in a.iter().zip(c.iter()) {
            if x.to_bits() != y.to_bits() {
                non_bit_equal = non_bit_equal.saturating_add(1);
            }
            let d = (x - y).abs();
            if d.is_finite() {
                if d > max_diff {
                    max_diff = d;
                }
            } else {
                max_diff = f32::INFINITY;
            }
        }
        steps_compared = steps_compared.saturating_add(1);
        logits_compared = logits_compared.saturating_add(a.len() as u64);
        let ta = sampler_acc.sample(a);
        let tc = sampler_cpu.sample(c);
        if ta != tc {
            tokens_match = false;
            break;
        }
        matched = matched.saturating_add(1);
        if step + 1 < max_tokens {
            if let Err(e) = accel.decode(ta, backend, pool, hook) {
                println!("BMLLM: ACCEL_COMPARE FAIL accel decode {:?}", e);
                return false;
            }
            if let Err(e) = cpu.decode(tc, backend, pool, hook) {
                println!("BMLLM: ACCEL_COMPARE FAIL cpu decode {:?}", e);
                return false;
            }
        }
    }
    let bit_identical = non_bit_equal == 0;
    println!(
        "BMLLM: ACCEL_COMPARE tokens_match={} matched={} total={} steps_compared={} logits_compared={} max_logit_abs_diff={:.9e} non_bit_equal_logits={}/{} bit_identical={}",
        if tokens_match { 1 } else { 0 },
        matched,
        max_tokens,
        steps_compared,
        logits_compared,
        max_diff,
        non_bit_equal,
        logits_compared,
        if bit_identical { 1 } else { 0 }
    );
    tokens_match && matched == max_tokens as u64
}

/// `StepHook` wrapper that forwards to the thermal guard and times layer
/// intervals without changing inference semantics or token output.
pub(crate) struct ProfileGuard<'a, 'g, 'p> {
    guard: &'a mut ThermalGuard<'g>,
    timer: LayerTimer<'p>,
    clock: &'a dyn Clock,
}

impl<'a, 'g, 'p> ProfileGuard<'a, 'g, 'p> {
    pub(crate) fn new(
        guard: &'a mut ThermalGuard<'g>,
        profiler: &'p mut Profiler,
        clock: &'a dyn Clock,
    ) -> Self {
        Self {
            guard,
            timer: LayerTimer::new(profiler),
            clock,
        }
    }

    #[inline]
    pub(crate) fn finish_timing(&mut self) {
        if self.timer.is_enabled() {
            let now = self.clock.now_ns();
            self.timer.finish(now);
        }
    }
}

impl StepHook for ProfileGuard<'_, '_, '_> {
    fn between_layers(&mut self, layer: usize) -> bool {
        if self.timer.is_enabled() {
            let now = self.clock.now_ns();
            self.timer.before_layer(layer, now);
        }
        self.guard.between_layers(layer)
    }
}

/// Times model source selection and records storage/mount/load profile fields.
/// Returns whether the model came from a filesystem (so storage was read).
pub(crate) fn time_model_select(
    platform: &KernelPlatform,
    profiler: &mut Profiler,
) -> (SelectTiming, Option<crate::model_store::BootModel>) {
    let clock = &platform.clock;
    let t0 = clock.now_ns();
    let backing = crate::model_store::select(platform);
    let select_ns = clock.now_ns().saturating_sub(t0);
    match backing {
        Some(crate::model_store::BootModel::File {
            ref model, timing, ..
        }) => {
            // Audit P20-A-06: mount and read+verify are timed separately in
            // kernel/src/model_store.rs. A single-file boot has no catalogue
            // scan, so model discovery is left unrecorded (null).
            profiler.record_fs_mount_ns(timing.mount_ns);
            profiler.record_storage_read(model.bytes().len() as u64, timing.read_verify_ns);
        }
        Some(crate::model_store::BootModel::Embedded { .. }) => {
            profiler.record_model_discovery_ns(select_ns);
        }
        None => {}
    }
    (SelectTiming { t0 }, backing)
}

pub(crate) struct SelectTiming {
    pub t0: u64,
}

/// Formats a token/s diagnostic; a zero-ns clock delta is never advertised as
/// a numeric rate (mirrors hosted `rate_text`, H-A15).
pub(crate) fn rate_text(tokens: usize, ns: u64) -> String {
    if ns == 0 || tokens == 0 {
        String::from("N/A")
    } else {
        format!("{:.2}", tokens as f64 / (ns as f64 / 1_000_000_000.0))
    }
}

pub(crate) fn ttft_text(ns: u64) -> String {
    if ns == 0 {
        String::from("N/A")
    } else {
        format!("{:.3}", ns as f64 / 1_000_000.0)
    }
}

const PROMPT: &str = "Once upon a time";
/// `bmllm.prompt=fox`: the prompt of the SmolLM2 llama.cpp reference vectors
/// (`tests/vectors/smollm2-135m-*.json`).
const PROMPT_FOX: &str = "The quick brown fox jumps over the lazy dog.";
macro_rules! long_text {
    () => {
        "The city library opens at nine in the morning and closes at \
eight in the evening. Students often come after school to read, to borrow books and to \
work on projects together at the long tables near the windows. On weekends there are \
talks about history, science and music, and anyone can attend without paying. Last month \
the staff moved the maps and old newspapers to a quiet room on the second floor, because \
many visitors had asked for a place where they could study them without noise. A new lift \
was built at the same time, so that people who cannot use the stairs can reach every \
floor. The children's corner now has low shelves, soft chairs and a small stage, where a \
teacher reads aloud every Wednesday afternoon. Some parents stay and listen, while others \
use the hour to look for a novel or a cookbook. In spring the garden behind the building \
is open as well. It has two apple trees, a pond with a few fish and wooden benches in the \
shade. The head of the library hopes to add a workshop next year, with tools that members \
can borrow for repairs at home. To pay for it, she has written to the town council and to \
several local companies. Two of them have already answered and promised to help. In short, \
the most important changes at the library this year were"
    };
}
/// `bmllm.prompt=long`: about 250 tokens, to time the reading of a prompt.
const PROMPT_LONG: &str = long_text!();
/// `bmllm.prompt=longer`: the same text seven times, about 1,750 tokens, in a
/// context of 2,048.
const PROMPT_LONGER: &str = concat!(
    long_text!(),
    " ",
    long_text!(),
    " ",
    long_text!(),
    " ",
    long_text!(),
    " ",
    long_text!(),
    " ",
    long_text!(),
    " ",
    long_text!()
);

/// Prompt selected by `bmllm.prompt=<preset>` (`story` default, `fox`, `long`,
/// `longer`).
pub(crate) fn prompt_text(platform: &KernelPlatform) -> &'static str {
    match platform.bootargs().and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.prompt="))
    }) {
        Some("fox") => PROMPT_FOX,
        Some("long") => PROMPT_LONG,
        Some("longer") => PROMPT_LONGER,
        _ => PROMPT,
    }
}
const MAX_TOKENS: usize = 64;

/// The context of the fixed workload: 512, or 2,048 for the prompt that needs
/// it, at most the model's.
fn infer_context(platform: &KernelPlatform, max_seq_len: usize) -> usize {
    let most = if prompt_text(platform).len() > PROMPT_LONG.len() {
        2048
    } else {
        512
    };
    max_seq_len.clamp(32, most)
}

/// A fixed greedy run predicts its final token without decoding it.
/// Size only CPU sessions, preserving the ordinary context ceiling.
fn fit_workload(
    platform: &KernelPlatform,
    limit: usize,
    prompt: usize,
    tokens: usize,
) -> (usize, bool) {
    if !platform
        .bootargs()
        .is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.fit=on"))
    {
        return (limit, false);
    }
    let positions = prompt.saturating_add(tokens.saturating_sub(1)).min(limit);
    let small = prompt <= 16 && crate::prefill_batch_override().is_none();
    println!(
        "BMLLM: FIT context={} limit={} prompt={} predictions={} small_batch={}",
        positions, limit, prompt, tokens, small
    );
    (positions, small)
}

/// `bmllm.tokens=<n>` caps generated tokens in `bmllm.mode=infer` to
/// `1..=MAX_TOKENS` (default `MAX_TOKENS`). The 30 s no-sensor guest budget
/// cannot reach 64 K-quant tokens under QEMU TCG, so the Q6 stage lowers the
/// token count instead of changing thermal/time budgets.
fn infer_token_limit(platform: &KernelPlatform) -> usize {
    platform
        .bootargs()
        .and_then(|a| {
            a.split_whitespace()
                .find_map(|t| t.strip_prefix("bmllm.tokens="))
        })
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map(|n| n.min(MAX_TOKENS))
        .unwrap_or(MAX_TOKENS)
}

pub(crate) fn print_tokens(prefix: &str, tokens: &[u32]) {
    print!("{}", prefix);
    for (i, t) in tokens.iter().enumerate() {
        if i != 0 {
            print!(",");
        }
        print!("{}", t);
    }
    println!();
}

/// Runs the fixed greedy inference workload and prints tokens, text, timings
/// and memory accounting. Returns false after printing `BMLLM: INFER FAIL` on
/// any error.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let clock = &platform.clock;
    let mut prof = Profiler::new(profiling_enabled(platform));
    prof.record_boot_ns(clock.now_ns());
    // Evidence label from the platform's boot environment (QEMU = Emulated,
    // alioth = physical bare metal), shared with bench mode.
    let timing_label = crate::bench_mode::timing_label(platform.info.boot_env);
    let max_tokens = infer_token_limit(platform);
    println!(
        "BMLLM: mode=infer prompt=\"{}\" tokens={} label=\"{}\"",
        prompt_text(platform),
        max_tokens,
        timing_label
    );
    let accel_request = crate::parse_accel_request(platform.bootargs());
    let compare_requested = platform.bootargs().is_some_and(|args| {
        args.split_whitespace()
            .any(|t| t == "bmllm.accel.compare=1")
    });
    let mut accel_fallbacks: Option<u64> = None;
    let mut accel_prov: Option<AccelProvenance> = None;
    let mut accel_attach: Option<inference_core::AcceleratorAttachReport> = None;
    let mut accel_attached = false;
    let mut accel_counters: Option<AccelCounters> = None;
    let loading = crate::thermal::loading();
    let (load_t, backing) = time_model_select(platform, &mut prof);
    let Some(mut backing) = backing else {
        println!("BMLLM: INFER FAIL: no model available");
        emit_infer_profile(platform, &prof, accel_prov);
        return false;
    };
    // Phase 20 B2 / G4b: interleave Q4_0 and Q8_0 weights in place before
    // parsing (bit-identical results; disk models only, `bmllm.repack=off`
    // opts out). An explicit accelerator request keeps Q8_0 plain, because
    // the accelerator contract consumes plain Q8_0 matrices.
    let keep_q8_plain = matches!(accel_request, crate::AccelRequest::OunpuF32);
    let proofs = match backing.repack_with_q8(platform, !keep_q8_plain) {
        Ok(p) => p,
        Err(e) => {
            println!("BMLLM: INFER FAIL: {}", e);
            emit_infer_profile(platform, &prof, accel_prov);
            return false;
        }
    };
    let model_bytes = backing.bytes();
    ALLOC.reset_peak();
    let gguf = match Gguf::parse(model_bytes, &Limits::default()) {
        Ok(g) => g,
        Err(e) => {
            println!("BMLLM: INFER FAIL: gguf parse {:?}", e);
            return false;
        }
    };
    let tokenizer = match Tokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(e) => {
            println!("BMLLM: INFER FAIL: tokenizer {:?}", e);
            return false;
        }
    };
    // `Model::load` dispatches on `general.architecture` (llama or qwen35)
    // and exposes the llama-shaped geometry view in `model.config`.
    let mut model = match Model::load(&gguf) {
        Ok(m) => m,
        Err(e) => {
            println!("BMLLM: INFER FAIL: model load {:?}", e);
            emit_infer_profile(platform, &prof, accel_prov);
            return false;
        }
    };
    if let Some(proofs) = &proofs {
        if let Some(p) = &proofs.q4_0x4 {
            if let Err(e) = model.adopt_q4_0x4(p) {
                println!("BMLLM: INFER FAIL: repack adopt {:?}", e);
                emit_infer_profile(platform, &prof, accel_prov);
                return false;
            }
        }
        if let Some(p) = &proofs.q8_0x4 {
            if let Err(e) = model.adopt_q8_0x4(p) {
                println!("BMLLM: INFER FAIL: repack adopt {:?}", e);
                emit_infer_profile(platform, &prof, accel_prov);
                return false;
            }
        }
        if let Some(p) = &proofs.kx4 {
            if let Err(e) = model.adopt_kx4(p) {
                println!("BMLLM: INFER FAIL: repack adopt {:?}", e);
                emit_infer_profile(platform, &prof, accel_prov);
                return false;
            }
        }
    }
    let mut ledger_bytes = [0u64; inference_core::memory::LEDGER_LEN];
    inference_core::memory::fill_model_weights(&mut model, &mut ledger_bytes);
    inference_core::memory::fill_tokenizer_bytes(&tokenizer, &mut ledger_bytes);
    let config = model.config;
    drop(loading);
    prof.record_model_load(
        model_bytes.len() as u64,
        clock.now_ns().saturating_sub(load_t.t0),
    );
    let context_len = infer_context(platform, config.max_seq_len);
    let mut prompt_tokens: Vec<u32> = Vec::new();
    let tok_t0 = clock.now_ns();
    if let Err(e) = tokenizer.encode(
        prompt_text(platform),
        tokenizer.add_bos,
        context_len,
        &mut prompt_tokens,
    ) {
        println!("BMLLM: INFER FAIL: encode {:?}", e);
        return false;
    }
    prof.record_tokenization(
        prompt_tokens.len() as u32,
        clock.now_ns().saturating_sub(tok_t0),
    );
    if prompt_tokens.is_empty() {
        println!("BMLLM: INFER FAIL: prompt produced no tokens");
        return false;
    }
    print_tokens("BMLLM: PROMPT_TOKENS ", &prompt_tokens);

    let (context_len, small_batch) = if matches!(accel_request, crate::AccelRequest::None) {
        fit_workload(platform, context_len, prompt_tokens.len(), max_tokens)
    } else {
        (context_len, false)
    };
    let session_opts = SessionOptions {
        kv_type: crate::kv_type(config.head_dim),
        context_len,
        max_bytes: 512 * 1024 * 1024,
    };
    // Contract-8 contiguous admission gate: plan every session buffer, then
    // admit the sequence against the configured budget and the kernel heap's
    // largest free extent before Session::new allocates any state.
    let heap = crate::board::heap::stats();
    // An explicit accelerator request needs the default chunk of 16.
    let planned = if !small_batch && matches!(accel_request, crate::AccelRequest::None) {
        crate::session_plan(
            &model,
            &session_opts,
            model.weight_bytes(),
            platform.workers.workers(),
            heap.largest_free_block,
        )
    } else {
        Session::plan(&model, &session_opts).map(|plan| (16, plan))
    };
    let (batch, plan) = match planned {
        Ok(planned) => planned,
        Err(e) => {
            println!("BMLLM: INFER FAIL: session plan {:?}", e);
            return false;
        }
    };
    if let Err(refusal) = inference_core::memory::admit_session_plan(
        &plan,
        Some(session_opts.max_bytes),
        Some(heap.largest_free_block),
    ) {
        println!(
            "BMLLM: INFER FAIL: session admission refused: {}",
            refusal.message()
        );
        return false;
    }
    println!("BMLLM: INFER prefill_batch={}", batch);
    let mut session = match Session::new_with_prefill_batch(&model, session_opts, batch) {
        Ok(s) => s,
        Err(e) => {
            println!("BMLLM: INFER FAIL: session {:?}", e);
            return false;
        }
    };
    // Heap baseline after base session state and before any accelerator
    // factory/plan/attach allocations. Keep the encoded prompt alive through
    // the detach comparison because it is included in this baseline.
    let baseline_live = ALLOC.live_bytes();
    let baseline_heap = crate::board::heap::stats();

    let backend = Aarch64::new(platform.info.cpu_features);
    let pool: &dyn WorkerPool = &platform.workers;
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, config.vocab_size);
    let mut generated: Vec<u32> = Vec::new();
    if generated.try_reserve_exact(max_tokens).is_err() {
        println!("BMLLM: INFER FAIL: cannot reserve generated token buffer");
        return false;
    }

    // Explicit `bmllm.accel=` resolution. Absent/`none` leaves the default CPU
    // path and output untouched; refusals are explicit and counted; the OUNPU
    // f32 adapter is attached here only for supported F32 Llama models.
    match accel_request {
        crate::AccelRequest::None => {}
        crate::AccelRequest::Unknown(value) => {
            accel_fallbacks = Some(crate::log_accel_refusal(
                value,
                crate::AccelRefusalReason::InvalidValue,
            ));
        }
        crate::AccelRequest::OunpuF32 => match crate::accelerator_factory_hook() {
            None => {
                accel_fallbacks = Some(crate::log_accel_refusal(
                    "ounpu-f32",
                    crate::AccelRefusalReason::NoFactory,
                ));
            }
            Some(hook) => {
                if let Some(reason) = accel_model_refusal(&gguf, &model) {
                    accel_fallbacks = Some(crate::log_accel_refusal("ounpu-f32", reason));
                } else {
                    let accel_config = AcceleratorConfig {
                        allow_f32_matmul: true,
                        allow_q8_0_f32_matmul: false,
                        allow_numeric_change: true,
                        allow_tq1_q8_k: false,
                        fallback: FallbackPolicy::DISABLED,
                        max_wait_ticks: 0,
                        device_buffer_alignment: Alignment::BYTE,
                        in_flight_capacity: 1,
                    };
                    match Session::plan_with_accelerator(
                        &model,
                        &session_opts,
                        hook.backend.as_ref(),
                        &accel_config,
                    ) {
                        Err(_) => {
                            accel_fallbacks = Some(crate::log_accel_refusal(
                                "ounpu-f32",
                                crate::AccelRefusalReason::PlanFailed,
                            ));
                        }
                        Ok(accel_plan) => {
                            let expected_weights =
                                model.config.n_layers.saturating_mul(7).saturating_add(1);
                            if accel_plan.accelerator().prepared_weight_count() == 0
                                || accel_plan.accelerator().prepared_weight_count()
                                    != expected_weights
                            {
                                accel_fallbacks = Some(crate::log_accel_refusal(
                                    "ounpu-f32",
                                    crate::AccelRefusalReason::PreparedSetMismatch,
                                ));
                            } else {
                                let base_total = accel_plan.base().total_bytes();
                                let accel_total = accel_plan.accelerator().total_bytes();
                                let remaining_budget =
                                    session_opts.max_bytes.saturating_sub(base_total);
                                if accel_total > remaining_budget {
                                    accel_fallbacks = Some(crate::log_accel_refusal(
                                        "ounpu-f32",
                                        crate::AccelRefusalReason::AdmissionRefused,
                                    ));
                                } else {
                                    let kernel_id = hook.kernel_id;
                                    let backend_name = hook.backend.capabilities().name;
                                    let memory = KernelBackendMemory::new(remaining_budget);
                                    let placement =
                                        crate::infer_placement_policy(platform.bootargs());
                                    match session.attach_accelerator_with_policy(
                                        hook.backend,
                                        accel_config,
                                        Box::new(memory),
                                        placement,
                                    ) {
                                        Ok(report) => {
                                            debug_assert_eq!(
                                                session.accelerator_breakdown().total(),
                                                report.total_charged_bytes
                                            );
                                            let prov = AccelProvenance {
                                                backend: backend_name,
                                                kernel_id,
                                            };
                                            accel_prov = Some(prov);
                                            accel_attach = Some(report);
                                            accel_attached = true;
                                            println!(
                                                "BMLLM: ACCEL requested=ounpu-f32 status=attached backend=\"{}\" kernel=\"{}\" prepared_weights={} prepared_weight_bytes={} activation_device_bytes={} host_staging_bytes={} prepared_table_bytes={} device_bytes={} total_charged_bytes={} plan_total_bytes={} plan_prepared_weights={} prefill_mode={} decode_mode={}",
                                                prov.backend,
                                                prov.kernel_id,
                                                report.prepared_weights,
                                                report.prepared_weight_bytes,
                                                report.activation_device_bytes,
                                                report.host_staging_bytes,
                                                report.prepared_table_bytes,
                                                report.device_bytes,
                                                report.total_charged_bytes,
                                                accel_total,
                                                accel_plan.accelerator().prepared_weight_count(),
                                                report.prefill_mode.name(),
                                                report.decode_mode.name()
                                            );
                                        }
                                        Err(err) => {
                                            let reason = if matches!(
                                                err,
                                                inference_core::InferenceError::OutOfMemoryBudget { .. }
                                                    | inference_core::InferenceError::AllocFailed
                                            ) {
                                                crate::AccelRefusalReason::AdmissionRefused
                                            } else {
                                                crate::AccelRefusalReason::AttachFailed
                                            };
                                            accel_fallbacks =
                                                Some(crate::log_accel_refusal("ounpu-f32", reason));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
    }

    let Some(mut guard) = crate::thermal::begin(platform, "infer", max_tokens, 0) else {
        println!("BMLLM: INFER FAIL: thermal admission refused");
        return false;
    };
    if compare_requested && accel_attached {
        let ok = run_accel_compare(
            &model,
            session_opts,
            &mut session,
            &backend,
            pool,
            &prompt_tokens,
            &mut guard,
            max_tokens,
        );
        crate::thermal::finish(&mut guard, "infer");
        let _ = session.detach_accelerator();
        emit_infer_profile(platform, &prof, accel_prov);
        if ok {
            println!("BMLLM: INFER PASS");
        } else {
            println!("BMLLM: INFER FAIL");
        }
        return ok;
    }

    let t0 = platform.clock.now_ns();
    let prefill_result = {
        let mut hook = ProfileGuard::new(&mut guard, &mut prof, clock);
        let r = session.prefill(&prompt_tokens, &backend, pool, &mut hook);
        hook.finish_timing();
        r
    };
    let prefill_ns = clock.now_ns().saturating_sub(t0);
    if let Err(e) = prefill_result {
        crate::thermal::finish(&mut guard, "infer");
        println!("BMLLM: INFER FAIL: prefill {:?}", e);
        emit_infer_profile(platform, &prof, accel_prov);
        return false;
    }
    prof.add_prefill(prompt_tokens.len() as u32, prefill_ns);
    crate::thermal::phase(crate::thermal::Phase::Decode);

    let mut decode_ns = 0u64;
    let mut decode_steps = 0usize;
    let mut ttft_ns = 0u64;
    let mut decode_alloc_calls = 0u64;
    let mut decode_alloc_bytes = 0u64;
    let mut console = platform.console;

    print!("BMLLM: TEXT ");
    {
        let mut stream = Utf8Stream::default();
        let mut piece: Vec<u8> = Vec::new();
        if max_tokens > 0 {
            let mut next = sampler.sample(session.logits());
            ttft_ns = clock.now_ns().saturating_sub(t0);
            prof.record_ttft_ns(ttft_ns);
            for k in 0..max_tokens {
                if !guard.check_now() || !guard.note_token() {
                    println!();
                    crate::thermal::finish(&mut guard, "infer");
                    println!("BMLLM: INFER FAIL: thermal stop");
                    emit_infer_profile(platform, &prof, accel_prov);
                    return false;
                }
                generated.push(next);
                piece.clear();
                tokenizer.piece_bytes(next, &mut piece);
                stream.push(&piece, &mut |s| console.write_str(s));
                if k + 1 < max_tokens {
                    let d0 = clock.now_ns();
                    let decode_result = {
                        let mut hook = ProfileGuard::new(&mut guard, &mut prof, clock);
                        let calls_before = ALLOC.alloc_calls();
                        let bytes_before = ALLOC.allocated_bytes();
                        let r = session.decode(next, &backend, pool, &mut hook);
                        if accel_attached {
                            decode_alloc_calls = decode_alloc_calls
                                .saturating_add(ALLOC.alloc_calls().saturating_sub(calls_before));
                            decode_alloc_bytes = decode_alloc_bytes.saturating_add(
                                ALLOC.allocated_bytes().saturating_sub(bytes_before),
                            );
                        }
                        hook.finish_timing();
                        r
                    };
                    if let Err(e) = decode_result {
                        println!();
                        crate::thermal::finish(&mut guard, "infer");
                        println!("BMLLM: INFER FAIL: decode {:?}", e);
                        emit_infer_profile(platform, &prof, accel_prov);
                        return false;
                    }
                    decode_ns = decode_ns.saturating_add(clock.now_ns().saturating_sub(d0));
                    decode_steps += 1;
                    next = sampler.sample(session.logits());
                }
            }
        }
        println!();
    }
    crate::thermal::finish(&mut guard, "infer");
    print_tokens("BMLLM: TOKENS ", &generated);
    prof.add_decode(decode_steps as u32, decode_ns);
    let mem = session.memory();
    prof.record_kv_cache(
        mem.kv_cache_bytes,
        session.position() as u32,
        context_len as u32,
    );
    prof.record_peak_heap(ALLOC.peak_bytes());
    prof.record_alloc_failures(ALLOC.alloc_failures());
    let prompt_len = prompt_tokens.len();
    let generated_len = generated.len();

    if accel_attach.is_some() {
        let counts = accel_counts(&session);
        println!(
            "BMLLM: ACCEL_REPORT backend_id={} cpu_nodes={} accel_nodes={} cpu_matmul={} accel_matmul={} logical_matmul={} fallback_total={} schedule_fallback_nodes={} timeouts={} poison_events={} executed_nodes={} placed_nodes={} bounded_waits={}",
            counts.backend_id,
            counts.cpu_nodes,
            counts.accel_nodes,
            counts.cpu_matmul,
            counts.accel_matmul,
            counts.logical_matmul,
            counts.fallback_total,
            counts.schedule_fallback_nodes,
            counts.timeouts,
            counts.poison_events,
            counts.executed_nodes,
            counts.placed_nodes,
            counts.bounded_waits
        );
        println!(
            "BMLLM: ACCEL_ALLOC decode_alloc_calls={} decode_allocated_bytes={} decode_steps={}",
            decode_alloc_calls, decode_alloc_bytes, decode_steps
        );
        accel_counters = Some(counts);
    }

    // Drop non-accelerator run buffers before the post-detach heap baseline
    // comparison so remaining live/free bytes are the pre-attach baseline.
    drop(generated);
    drop(sampler);

    let mut run_ok = true;
    if let Some(attach) = accel_attach {
        let expected_freed_handles = attach.prepared_weights.saturating_add(2) as u64;
        let (outcome, freed_handles, released_bytes, retained_handles, detach_ok) =
            match session.detach_accelerator() {
                Ok(report) => {
                    let outcome = match report.outcome {
                        AcceleratorDetachOutcome::Released => "released",
                        AcceleratorDetachOutcome::QuarantinedPending => "quarantined-pending",
                    };
                    let ok = report.outcome == AcceleratorDetachOutcome::Released
                        && u64::from(report.freed_handles) == expected_freed_handles
                        && report.released_bytes == attach.total_charged_bytes
                        && report.retained_handles == 0
                        && report.retained_bytes == 0;
                    (
                        outcome,
                        u64::from(report.freed_handles),
                        report.released_bytes,
                        u64::from(report.retained_handles),
                        ok,
                    )
                }
                Err(_) => ("error", 0, 0, 0, false),
            };
        let after_live = ALLOC.live_bytes();
        let after_heap = crate::board::heap::stats();
        let backend_buffers_after = {
            let mut after_ledger = ledger_bytes;
            inference_core::memory::fill_session_memory(&session, &mut after_ledger);
            after_ledger[inference_core::memory::BACKEND_BUFFERS]
        };
        let heap_ok = after_live == baseline_live
            && after_heap.free_bytes == baseline_heap.free_bytes
            && after_heap.lost_bytes == 0
            && !session.accelerator_attached()
            && session.accelerator_memory() == 0
            && backend_buffers_after == 0;
        println!(
            "BMLLM: ACCEL_DETACH outcome={} freed_handles={} released_bytes={} expected_freed_handles={} expected_released_bytes={} retained_handles={} backend_buffers_after={} baseline_live={} live_after={} baseline_free={} free_after={} baseline_largest={} largest_after={} baseline_blocks={} blocks_after={} lost_bytes={} heap_baseline={}",
            outcome,
            freed_handles,
            released_bytes,
            expected_freed_handles,
            attach.total_charged_bytes,
            retained_handles,
            backend_buffers_after,
            baseline_live,
            after_live,
            baseline_heap.free_bytes,
            after_heap.free_bytes,
            baseline_heap.largest_free_block,
            after_heap.largest_free_block,
            baseline_heap.free_blocks,
            after_heap.free_blocks,
            after_heap.lost_bytes,
            if heap_ok { "ok" } else { "FAIL" }
        );
        if !detach_ok || !heap_ok {
            run_ok = false;
        }
    }

    drop(prompt_tokens);
    let prefill_tok_s = rate_text(prompt_len, prefill_ns);
    let decode_tok_s = rate_text(decode_steps, decode_ns);
    let ttft_ms = ttft_text(ttft_ns);
    println!(
        "BMLLM: MODEL name={} weights={} kv_cache={} scratch={} peak_alloc={} live_alloc={} workers={} backend={}",
        backing.name(),
        model.weight_bytes(),
        mem.kv_cache_bytes,
        mem.scratch_bytes,
        ALLOC.peak_bytes(),
        ALLOC.live_bytes(),
        pool.workers(),
        backend.name()
    );
    print!(
        "BMLLM: TIMINGS label=\"{}\" prefill_tok_s={} decode_tok_s={} ttft_ms={} prefill_ns={} decode_ns={} decode_steps={} generated={} tokens={}",
        timing_label,
        prefill_tok_s,
        decode_tok_s,
        ttft_ms,
        prefill_ns,
        decode_ns,
        decode_steps,
        generated_len,
        max_tokens
    );
    if let Some(count) = accel_fallbacks {
        print!(" accel_status=refused accel_fallbacks={}", count);
    } else if let Some(counts) = accel_counters {
        print!(
            " accel_backend=\"{}\" accel_kernel=\"{}\" accel_fallbacks={} accel_timeouts={} accel_poisons={}",
            accel_prov.map_or("", |p| p.backend),
            accel_prov.map_or("", |p| p.kernel_id),
            counts.fallback_total,
            counts.timeouts,
            counts.poison_events
        );
    }
    println!();
    println!("BMLLM: TIMING_NOTE {}", timing_label);
    inference_core::memory::fill_session_memory(&session, &mut ledger_bytes);
    emit_memory_ledger(&ledger_bytes);
    emit_infer_profile(platform, &prof, accel_prov);
    if run_ok {
        println!("BMLLM: INFER PASS");
    } else {
        println!("BMLLM: INFER FAIL");
    }
    run_ok
}

/// Builds the telemetry breakdown carrying the unified ledger, then prints
/// it with heap facts and fragmentation (`1 - largest_free_block / heap_free`,
/// one decimal percentage when the heap is initialised and non-empty).
fn emit_memory_ledger(bytes: &[u64; inference_core::memory::LEDGER_LEN]) {
    let heap = crate::board::heap::stats();
    let observed = heap.initialized;
    let mut breakdown = telemetry::MemoryBreakdown::default();
    breakdown.populate_ledger(
        bytes,
        observed.then_some(heap.free_bytes),
        observed.then_some(heap.largest_free_block),
        observed.then_some(heap.lost_bytes),
        None,
        0,
    );
    let Some(ledger) = breakdown.ledger else {
        return;
    };
    let mut line = String::from("memory_ledger:");
    for cat in telemetry::memory::MemCategory::ALL {
        let value = ledger.category(cat);
        if value != 0 {
            line.push_str(&format!(" {}={} B", cat.name(), value));
        }
    }
    line.push_str(&format!(
        " live={} B peak={} B",
        ledger.live(),
        ledger.peak_live
    ));
    if let Some(free) = ledger.heap_free {
        let largest = ledger.largest_free_block.unwrap_or(0);
        let lost = ledger.lost_bytes.unwrap_or(0);
        let fragmentation = if free > 0 {
            let ratio = 1.0 - (largest as f64 / free as f64);
            format!("{:.1}%", ratio.clamp(0.0, 1.0) * 100.0)
        } else {
            String::from("N/A")
        };
        line.push_str(&format!(
            " heap_free={} B largest_free_block={} B free_blocks={} lost_bytes={} B fragmentation={}",
            free, largest, heap.free_blocks, lost, fragmentation
        ));
    } else {
        line.push_str(
            " heap_free=N/A largest_free_block=N/A free_blocks=0 lost_bytes=N/A fragmentation=N/A",
        );
    }
    println!("{}", line);
}

/// Sustained-load run (`bmllm.mode=soak`, duration `bmllm.soak=<s>`, default
/// 60): repeats the fixed greedy workload and, about every 2 s, prints the
/// latest decode rate, the board's thermal/clock status and whether the
/// tokens still match the first iteration (correctness under heat).
pub fn soak(platform: &mut KernelPlatform, seconds: u64) -> bool {
    let fail = |what: &str| {
        println!("BMLLM: SOAK FAIL: {}", what);
        false
    };
    let loading = crate::thermal::loading();
    let Some(mut backing) = crate::model_store::select(platform) else {
        return fail("no model available");
    };
    let Ok(proofs) = backing.repack(platform) else {
        return fail("repack");
    };
    let model_bytes = backing.bytes();
    let Ok(gguf) = Gguf::parse(model_bytes, &Limits::default()) else {
        return fail("gguf parse");
    };
    let Ok(tokenizer) = Tokenizer::from_gguf(&gguf) else {
        return fail("tokenizer");
    };
    let Ok(mut model) = Model::load(&gguf) else {
        return fail("model load");
    };
    if let Some(proofs) = &proofs {
        if let Some(p) = &proofs.q4_0x4 {
            if model.adopt_q4_0x4(p).is_err() {
                return fail("repack adopt");
            }
        }
        if let Some(p) = &proofs.q8_0x4 {
            if model.adopt_q8_0x4(p).is_err() {
                return fail("repack adopt");
            }
        }
        if let Some(p) = &proofs.kx4 {
            if model.adopt_kx4(p).is_err() {
                return fail("repack adopt");
            }
        }
    }
    let config = model.config;
    drop(loading);
    let context_len = infer_context(platform, config.max_seq_len);
    let mut prompt: Vec<u32> = Vec::new();
    if tokenizer
        .encode(
            prompt_text(platform),
            tokenizer.add_bos,
            context_len,
            &mut prompt,
        )
        .is_err()
        || prompt.is_empty()
    {
        return fail("encode");
    }
    let (context_len, small_batch) = fit_workload(platform, context_len, prompt.len(), MAX_TOKENS);
    let session_opts = SessionOptions {
        kv_type: crate::kv_type(config.head_dim),
        context_len,
        max_bytes: 512 * 1024 * 1024,
    };
    let heap = crate::board::heap::stats();
    let planned = if small_batch {
        Session::plan(&model, &session_opts).map(|plan| (16, plan))
    } else {
        crate::session_plan(
            &model,
            &session_opts,
            model.weight_bytes(),
            platform.workers.workers(),
            heap.largest_free_block,
        )
    };
    let Ok((batch, plan)) = planned else {
        return fail("session plan");
    };
    if let Err(refusal) = inference_core::memory::admit_session_plan(
        &plan,
        Some(session_opts.max_bytes),
        Some(heap.largest_free_block),
    ) {
        println!(
            "BMLLM: SOAK FAIL: session admission refused: {}",
            refusal.message()
        );
        return false;
    }
    let Ok(mut session) = Session::new_with_prefill_batch(&model, session_opts, batch) else {
        return fail("session");
    };
    println!(
        "BMLLM: SOAK context={} prefill_batch={} kv_cache={}",
        context_len,
        batch,
        session.memory().kv_cache_bytes
    );
    let backend = Aarch64::new(platform.info.cpu_features);
    let pool: &dyn WorkerPool = &platform.workers;
    let mut reference: Vec<u32> = Vec::new();
    let mut tokens: Vec<u32> = Vec::new();
    if reference.try_reserve_exact(MAX_TOKENS).is_err()
        || tokens.try_reserve_exact(MAX_TOKENS).is_err()
    {
        return fail("token buffers");
    }
    println!(
        "BMLLM: SOAK start seconds={} workers={} tokens/iter={}",
        seconds,
        pool.workers(),
        MAX_TOKENS
    );
    let Some(mut guard) = crate::thermal::begin(platform, "soak", usize::MAX, 0) else {
        return fail("thermal admission refused");
    };
    crate::thermal::phase(crate::thermal::Phase::Sustained);
    let start = platform.clock.now_ns();
    let end = start.saturating_add(seconds.saturating_mul(1_000_000_000));
    let mut next_report = start;
    let (mut iters, mut mismatches) = (0u64, 0u64);
    let (mut best, mut worst) = (0f64, f64::MAX);
    // Greedy sampling is stateless: one sampler (and its scratch) for the
    // whole soak keeps allocator state flat across iterations (P18-L-06).
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, config.vocab_size);
    loop {
        session.reset();
        tokens.clear();
        if session
            .prefill(&prompt, &backend, pool, &mut guard)
            .is_err()
        {
            crate::thermal::finish(&mut guard, "soak");
            return fail("prefill");
        }
        let mut next = sampler.sample(session.logits());
        let d0 = platform.clock.now_ns();
        for k in 0..MAX_TOKENS {
            if !guard.check_now() || !guard.note_token() {
                crate::thermal::finish(&mut guard, "soak");
                return fail("thermal stop");
            }
            tokens.push(next);
            if k + 1 < MAX_TOKENS {
                if session.decode(next, &backend, pool, &mut guard).is_err() {
                    crate::thermal::finish(&mut guard, "soak");
                    return fail("decode");
                }
                next = sampler.sample(session.logits());
            }
        }
        let decode_ns = platform.clock.now_ns().saturating_sub(d0).max(1);
        let rate = (MAX_TOKENS - 1) as f64 / (decode_ns as f64 / 1e9);
        best = best.max(rate);
        worst = worst.min(rate);
        if iters == 0 {
            reference.extend_from_slice(&tokens);
            print_tokens("BMLLM: SOAK_TOKENS ", &reference);
        } else if tokens != reference {
            mismatches += 1;
        }
        iters += 1;
        let now = platform.clock.now_ns();
        if now >= next_report || now >= end {
            next_report = now.saturating_add(2_000_000_000);
            // The thermal guard's own last reading (it samples the sensor
            // itself; the cpufreq suffix below only has a temperature when a
            // bmllm.cpufreq target armed the cpufreq tick, else temp=-1C).
            let guard_temp = guard.last_temperature_mc().map_or(-1, |mc| mc / 1000);
            print!(
                "BMLLM: SOAK t={:.1}s iter={} decode_tok_s={:.1} mismatches={} guard_temp={}C",
                now.saturating_sub(start) as f64 / 1e9,
                iters,
                rate,
                mismatches,
                guard_temp
            );
            #[cfg(feature = "alioth")]
            crate::board::cpufreq::print_status_suffix();
            println!();
        }
        if now >= end {
            break;
        }
    }
    crate::thermal::finish(&mut guard, "soak");
    println!(
        "BMLLM: SOAK done iters={} decode_tok_s best={:.1} worst={:.1} mismatches={}",
        iters, best, worst, mismatches
    );
    if mismatches == 0 {
        println!("BMLLM: SOAK PASS");
        true
    } else {
        println!(
            "BMLLM: SOAK FAIL: {} iterations diverged from the first",
            mismatches
        );
        false
    }
}
