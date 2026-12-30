//! Model/session handles, generation, stats and model metadata for the JNI
//! bridge. All heavy work here is synchronous; the Kotlin side calls it from
//! background coroutines.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::context::{self, HostOptions, PanelSession, Place, SessionContext};
use crate::saved::{self, Meta};
use backend_aarch64::Aarch64;
use backend_api::{AcceleratorBackend, Alignment, DeviceClass, FallbackPolicy, FallbackReason};
use backend_scalar::Scalar;
use compute::Backend;
use context_memory::config::{Persistence, RetrievalPolicy, StorageBackend};
use context_memory::panel_json::write_choice;
use context_memory::session::{
    encode_config, Container, Generation, SessionVault, Source, EXTRAS, HEAD,
};
use context_memory::ContextError;
use inference_core::chat::{
    detect_qwen35, qwen35_close_reasoning_tokens, qwen35_end_turn_suffix,
    qwen35_history_turn_tokens, qwen35_is_stop_token, qwen35_turn_tokens, user_turn_tokens,
    ChatTemplate, ThinkPart, ThinkSplit, ThinkingHistory,
};
use inference_core::conversation::{CancelOutcome, Conversation, Recovery};
use inference_core::managed_session::{Extras, SessionKey};
use inference_core::memory::BackendMemory;
use inference_core::{
    AcceleratorAttachFallback, AcceleratorAttachReport, AcceleratorConfig, InferenceError, Model,
    NoHook, PlacementMode, PlacementPolicy, Sampler, SamplerConfig, Session, SessionOptions,
};
use model_format::{Gguf, Limits, LlamaConfig, MetaValue};
use platform_api::{Clock, WorkerPool};
use platform_hosted::{
    detect_cpu_features, FsFileStore, HostClock, ThreadPool, HOSTED_PREFILL_BATCH,
};
use telemetry::{InferenceMetrics, MemoryBreakdown, StorageMetrics, ThermalMetrics, MAX_CORES};
use tokenizer::{Tokenizer, Utf8Stream};

/// Prefill granularity between cancellation checks for accelerator sessions
/// (which require the engine's default 16-token chunk). `Conversation::prefill_step`
/// has no hook, so chunks keep cancellation latency bounded; a cancellation
/// between chunks rolls back the whole uncommitted turn to the last boundary.
/// CPU-only sessions step by their own chunk, `HOSTED_PREFILL_BATCH`, so each
/// step fills one engine chunk (16-token steps left the 64-token chunk unused).
const PREFILL_CHUNK: usize = 16;

/// Additive OUNPU-agnostic hook: an integration cdylib registers this factory
/// at load time without `platform/android` naming or depending on OUNPU.
///
/// The returned backend must be `Send` (P231-Lb-2): sessions, and the backend
/// inside them, move between JNI threads, so the compiler enforces that no
/// thread-affine backend can be registered.
pub type AcceleratorFactory =
    Box<dyn Fn() -> Result<Box<dyn AcceleratorBackend + Send>, String> + Send + Sync>;

static ACCELERATOR_FACTORY: OnceLock<AcceleratorFactory> = OnceLock::new();

#[cfg(test)]
struct TestAcceleratorOverride {
    config: AcceleratorConfig,
    factory: Box<dyn Fn() -> Result<Box<dyn AcceleratorBackend + Send>, String>>,
}

#[cfg(test)]
std::thread_local! {
    static TEST_ACCELERATOR: std::cell::RefCell<Option<TestAcceleratorOverride>> =
        const { std::cell::RefCell::new(None) };
}

type TestAcceleratorCreation = (
    Result<Box<dyn AcceleratorBackend + Send>, String>,
    AcceleratorConfig,
);

#[cfg(test)]
fn set_test_accelerator(
    factory: impl Fn() -> Result<Box<dyn AcceleratorBackend + Send>, String> + 'static,
    config: AcceleratorConfig,
) {
    TEST_ACCELERATOR.with(|slot| {
        *slot.borrow_mut() = Some(TestAcceleratorOverride {
            config,
            factory: Box::new(factory),
        });
    });
}

#[cfg(test)]
fn take_test_accelerator_override() -> Option<TestAcceleratorCreation> {
    TEST_ACCELERATOR.with(|slot| {
        slot.borrow_mut()
            .take()
            .map(|entry| ((entry.factory)(), entry.config))
    })
}

#[cfg(not(test))]
fn take_test_accelerator_override() -> Option<TestAcceleratorCreation> {
    None
}

/// Registers the process-wide accelerator factory used only when a session is
/// explicitly created with the `"ounpu"` backend value. Default `"scalar"` /
/// `"aarch64"` sessions never call it.
///
/// Contract: the backend the factory returns is used, and dropped, from
/// whichever Java thread holds the session lock at the time, so it must not
/// depend on being called from the thread that created it (no thread-local
/// driver context). See the `unsafe impl Send for SessionState` note.
pub fn register_accelerator_factory(factory: AcceleratorFactory) -> Result<(), String> {
    ACCELERATOR_FACTORY
        .set(factory)
        .map_err(|_| "accelerator factory is already registered".to_string())
}

/// Implementation of the session-independent backend capabilities query.
///
/// `accelerator_factory_registered` mirrors whether `ACCELERATOR_FACTORY` is
/// populated. Registering a factory only means the library can construct the
/// `"ounpu"` backend; it does not report a device class or claim a GPU/NPU,
/// because no adapter has been attached or queried. The device class stays
/// `null` until a session attaches an adapter and reports its own
/// `AcceleratorBackend::device_class()`.
fn backend_capabilities_json_for(accelerator_factory_registered: bool) -> String {
    let mut backends = vec!["aarch64", "scalar"];
    if accelerator_factory_registered {
        backends.push("ounpu");
    }
    let names = backends
        .iter()
        .map(|name| format!("\"{name}\""))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{\"backends\":[{names}],\"accelerator_device_class\":null}}")
}

/// Session-independent capabilities JSON for the loaded native library. Lists
/// the backend names `BackendKind::parse` accepts in this build (the same
/// names session creation accepts) and never consults a model or session.
pub fn backend_capabilities_json() -> String {
    backend_capabilities_json_for(ACCELERATOR_FACTORY.get().is_some())
}

/// Production Android has no configured memory budget or measured contiguous
/// extent (session admission bounds are `None`), so this bridge admits and
/// tracks bytes for the accelerator lifecycle without a hard cap; the live
/// total is visible through `Session::accelerator_memory()` and the memory
/// breakdown.
#[derive(Debug)]
struct EngineBackendMemory {
    ledger: telemetry::memory::MemoryLedger,
    charged: u64,
}

impl EngineBackendMemory {
    fn new(budget: Option<u64>, largest_free_block: Option<u64>) -> Self {
        let mut ledger = telemetry::memory::MemoryLedger::new();
        ledger.budget = budget;
        ledger.largest_free_block = largest_free_block;
        Self { ledger, charged: 0 }
    }
}

impl Default for EngineBackendMemory {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl BackendMemory for EngineBackendMemory {
    fn admit_and_charge(&mut self, bytes: u64) -> bool {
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

/// The default placement policy for a backend device. CPU sessions and normal
/// accelerator attachments default to `CpuOnly`; an explicit `"ounpu"` backend
/// opt-in preserves legacy explicit-attach routing without adding a UI setting.
fn default_placement_for_backend(kind: BackendKind) -> PlacementPolicy {
    match kind {
        BackendKind::Ounpu => PlacementPolicy::with_modes(
            PlacementMode::ExplicitAttached,
            PlacementMode::ExplicitAttached,
        ),
        BackendKind::Scalar | BackendKind::Aarch64 => PlacementPolicy::default(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Scalar,
    Aarch64,
    /// Explicit accelerator opt-in: the baremetal CPU backend runs non-routed
    /// ops and a factory-supplied OUNPU adapter runs Q8_0 projections.
    Ounpu,
}

impl BackendKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "scalar" => Ok(Self::Scalar),
            "aarch64" => Ok(Self::Aarch64),
            "ounpu" => Ok(Self::Ounpu),
            other => Err(format!(
                "unknown backend: {other} (use scalar|aarch64|ounpu)"
            )),
        }
    }
}

#[derive(Debug)]
pub enum BackendImpl {
    Scalar(Scalar),
    Aarch64(Aarch64),
    Ounpu(Aarch64),
}

impl BackendImpl {
    pub fn new(kind: BackendKind) -> Self {
        match kind {
            BackendKind::Scalar => Self::Scalar(Scalar),
            BackendKind::Aarch64 => Self::Aarch64(Aarch64::new(detect_cpu_features())),
            BackendKind::Ounpu => Self::Ounpu(Aarch64::new(detect_cpu_features())),
        }
    }

    pub fn as_backend(&self) -> &dyn Backend {
        match self {
            Self::Scalar(b) => b,
            Self::Aarch64(b) | Self::Ounpu(b) => b,
        }
    }
}

/// A GGUF model read fully into memory, with zero-copy views into that buffer.
///
/// Field order matters: `model` (which borrows `bytes`) is declared before
/// `bytes` so it is dropped first. `bytes` is a `Box<[u8]>`, so moving the
/// handle never moves the heap buffer that `Model` points at.
#[derive(Debug)]
pub struct ModelHandle {
    pub model: Model<'static>,
    pub tokenizer: Tokenizer,
    bytes: Box<[u8]>,
    pub name: String,
    pub path: String,
    pub quantization: String,
    pub config: LlamaConfig,
    pub model_load_ns: u64,
    /// What a saved session is checked against.
    pub(crate) digests: Digests,
    #[cfg_attr(not(has_agent_f_runner), allow(dead_code))]
    pub model_sha256: Option<String>,
    pub license_name: Option<String>,
    pub license_link: Option<String>,
    pub chat_template: ChatTemplate,
    /// Qwen3.5 chat framing (ChatML + think block, no BOS); same prompt
    /// builder as the bare-metal kernel and TUI (non-thinking turns).
    pub qwen35: bool,
    /// Load-time repack duration (combined Q4_0 and Q8_0), `None` when no
    /// repack ran.
    pub repack_ns: Option<u64>,
    /// Load-time Q4_0 -> Q4_0x4 repack duration, `None` when not repacked.
    pub q4_repack_ns: Option<u64>,
    /// Load-time Q8_0 -> Q8_0x4 repack duration, `None` when not repacked
    /// (or when the backend requires plain Q8_0).
    pub q8_repack_ns: Option<u64>,
    /// Model weight and tokenizer ledger categories, captured while the model
    /// is still runnable mutably (before any Session borrows it). Session
    /// categories are added per live session in `session_memory_breakdown`.
    pub ledger_bytes: [u64; inference_core::memory::LEDGER_LEN],
}

impl ModelHandle {
    pub(crate) fn file_bytes(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Template name reported to the app ("qwen35" for Qwen3.5).
    fn template_name(&self) -> &'static str {
        if self.qwen35 {
            "qwen35"
        } else {
            self.chat_template.name()
        }
    }
}

fn meta_string(gguf: &Gguf<'_>, key: &str) -> Option<String> {
    match gguf.get(key) {
        Some(MetaValue::Str(s)) => Some(s.to_string()),
        _ => None,
    }
}

/// SHA-256 of the model file and of its tokenizer metadata.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Digests {
    pub model: [u8; 32],
    pub tokenizer: [u8; 32],
}

/// Every `tokenizer.*` entry of the file: the key, the type and the bytes.
fn tokenizer_digest(gguf: &Gguf<'_>) -> [u8; 32] {
    let mut hash = benchmark::sha256::Sha256::new();
    for (key, value) in gguf.metadata() {
        if !key.starts_with("tokenizer.") {
            continue;
        }
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(key.as_bytes());
        match value {
            MetaValue::Str(s) => part(s.as_bytes()),
            MetaValue::Array(a) => {
                part(&a.elem_type.to_le_bytes());
                part(a.raw);
            }
            // The scalars print all their bits.
            other => part(format!("{other:?}").as_bytes()),
        }
    }
    hash.finalize()
}

fn detect_quantization(gguf: &Gguf<'_>) -> String {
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

/// Backends that hand Q8_0 matrices to an accelerator requiring the plain
/// GGUF layout; their model must stay un-repacked for Q8_0.
fn backend_requires_plain_q8(kind: BackendKind) -> bool {
    matches!(kind, BackendKind::Ounpu)
}

/// Opens a model for the default CPU backend (DotProd hosts repack Q4_0 and
/// Q8_0 in place).
pub fn open_model(path: &str) -> Result<ModelHandle, String> {
    open_model_with_kind(path, BackendKind::Aarch64)
}

/// Opens a model for an explicit backend. The accelerator backend (`ounpu`)
/// requires plain Q8_0 weights, so its models skip the Q8_0 -> Q8_0x4
/// repack; Q4_0 handling is unchanged.
pub fn open_model_for_backend(path: &str, backend: &str) -> Result<ModelHandle, String> {
    let kind = BackendKind::parse(backend)?;
    open_model_with_kind(path, kind)
}

fn open_model_with_kind(path: &str, kind: BackendKind) -> Result<ModelHandle, String> {
    // `BMLLM_GEMM4X4=0`: the 8-token Q4_0 / Q8_0 prompt kernels.
    if std::env::var_os("BMLLM_GEMM4X4").is_some_and(|v| v == "0") {
        backend_aarch64::set_x4_interleaved(false);
    }
    let t0 = Instant::now();
    let mut bytes: Box<[u8]> = std::fs::read(path)
        .map_err(|e| format!("cannot read model {path}: {e}"))?
        .into_boxed_slice();
    if bytes.is_empty() {
        return Err(format!("model file is empty: {path}"));
    }
    // The file hash must be taken before the repack below rewrites weights.
    // One pass over the whole file at each load: the provenance record needs
    // it, and saved sessions are checked against it.
    let file_digest = benchmark::sha256::sha256(&bytes);
    #[cfg(has_agent_f_runner)]
    let model_sha256 = Some(benchmark::sha256::hex(&file_digest));
    #[cfg(not(has_agent_f_runner))]
    let model_sha256: Option<String> = None;
    // Phase 20 B2 / G4b: interleave Q4_0 and Q8_0 weights in place on DotProd
    // CPUs (bit-identical results; see inference_core::repack). A scalar
    // backend session over a repacked model stays correct but uses the slower
    // per-block gather path. An accelerator that consumes plain Q8_0 matrices
    // keeps Q8_0 plain.
    let repack = if detect_cpu_features().dotprod {
        let total_t = Instant::now();
        let limits = Limits::default();
        let t4 = Instant::now();
        let proof4 = inference_core::repack_q4_0x4(&mut [&mut bytes[..]], &limits, &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let q4_ns = t4.elapsed().as_nanos() as u64;
        let (proof8, q8_ns) = if backend_requires_plain_q8(kind) {
            (None, None)
        } else {
            let t8 = Instant::now();
            let proof = inference_core::repack_q8_0x4(&mut [&mut bytes[..]], &limits, &mut || true)
                .map_err(|e| format!("repack error: {e:?}"))?;
            (Some(proof), Some(t8.elapsed().as_nanos() as u64))
        };
        // Q4_K and Q6_K likewise, unless `BMLLM_KREPACK=0`. An accelerator
        // session reads the file's layout.
        let krepack = std::env::var_os("BMLLM_KREPACK").is_none_or(|v| v != "0");
        let proof_k = if krepack && !backend_requires_plain_q8(kind) {
            let proof = inference_core::repack_kx4(&mut [&mut bytes[..]], &limits, &mut || true)
                .map_err(|e| format!("repack error: {e:?}"))?;
            Some(proof)
        } else {
            None
        };
        let total_ns = total_t.elapsed().as_nanos() as u64;
        Some((proof4, q4_ns, proof8, q8_ns, proof_k, total_ns))
    } else {
        None
    };
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    // SAFETY: `bytes` is a heap allocation owned for the lifetime of the
    // returned `ModelHandle` (its last field, dropped last). The buffer is
    // never resized or mutated from here on (the repack above finished
    // before this borrow), and moving the `Box` does not move the heap
    // allocation, so the reference remains valid until the handle is dropped.
    let static_bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(ptr, len) };
    let gguf = Gguf::parse(static_bytes, &Limits::default())
        .map_err(|e| format!("gguf parse error: {e:?}"))?;
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
    let digests = Digests {
        model: file_digest,
        tokenizer: tokenizer_digest(&gguf),
    };
    let mut model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
    let (repack_ns, q4_repack_ns, q8_repack_ns) = match &repack {
        Some((proof4, q4_ns, proof8, q8_ns, proof_k, total_ns)) => {
            model
                .adopt_q4_0x4(proof4)
                .map_err(|e| format!("repack adopt error: {e:?}"))?;
            if let Some(proof) = proof8 {
                model
                    .adopt_q8_0x4(proof)
                    .map_err(|e| format!("repack adopt error: {e:?}"))?;
            }
            if let Some(proof) = proof_k {
                model
                    .adopt_kx4(proof)
                    .map_err(|e| format!("repack adopt error: {e:?}"))?;
            }
            let q4_repacked = proof4.tensors() > 0;
            let q8_repacked = proof8.as_ref().is_some_and(|proof| proof.tensors() > 0);
            (
                Some(*total_ns),
                if q4_repacked { Some(*q4_ns) } else { None },
                if q8_repacked { *q8_ns } else { None },
            )
        }
        None => (None, None, None),
    };
    let mut ledger_bytes = [0u64; inference_core::memory::LEDGER_LEN];
    inference_core::memory::fill_model_weights(&mut model, &mut ledger_bytes);
    inference_core::memory::fill_tokenizer_bytes(&tokenizer, &mut ledger_bytes);
    let quantization = detect_quantization(&gguf);
    let license_name = meta_string(&gguf, "general.license.name")
        .or_else(|| meta_string(&gguf, "general.license"));
    let license_link = meta_string(&gguf, "general.license.link");
    let chat_template_str = meta_string(&gguf, "tokenizer.chat_template");
    let arch_qwen35 = matches!(
        model_format::ModelArch::detect(&gguf),
        Ok(model_format::ModelArch::Qwen35)
    );
    let qwen35 = detect_qwen35(arch_qwen35, chat_template_str.as_deref());
    // Qwen3.5's end-of-turn token is ChatML's `<|im_end|>`.
    let chat_template = if qwen35 {
        ChatTemplate::ChatMl
    } else {
        ChatTemplate::detect(chat_template_str.as_deref())
    };
    let config = model.config;
    drop(gguf);
    let name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();
    let model_load_ns = t0.elapsed().as_nanos() as u64;
    Ok(ModelHandle {
        model,
        tokenizer,
        bytes,
        name,
        path: path.to_string(),
        quantization,
        config,
        model_load_ns,
        digests,
        model_sha256,
        license_name,
        license_link,
        chat_template,
        qwen35,
        repack_ns,
        q4_repack_ns,
        q8_repack_ns,
        ledger_bytes,
    })
}

pub fn tokenize(model: &ModelHandle, text: &str, add_bos: bool) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    let max_tokens = text.len().saturating_mul(16).saturating_add(64);
    model
        .tokenizer
        .encode(text, add_bos, max_tokens, &mut ids)
        .map_err(|e| format!("tokenize error: {e:?}"))?;
    Ok(ids)
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_u32_json(v: Option<u32>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn opt_u64_json(v: Option<u64>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn opt_i32_json(v: Option<i32>) -> String {
    match v {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn opt_f32_json(v: Option<f32>) -> String {
    match v {
        Some(v) if v.is_finite() => format!("{v:.4}"),
        _ => "null".to_string(),
    }
}

fn opt_string_json(v: Option<&str>) -> String {
    match v {
        Some(v) => format!("\"{}\"", json_escape(v)),
        None => "null".to_string(),
    }
}

pub fn model_info_json(m: &ModelHandle) -> String {
    let cfg = m.config;
    format!(
        concat!(
            "{{\"name\":\"{}\",\"path\":\"{}\",\"quantization\":\"{}\",",
            "\"vocab_size\":{},\"bos\":{},\"eos\":{},\"unk\":{},\"add_bos\":{},",
            "\"weight_bytes\":{},\"file_bytes\":{},\"load_ns\":{},",
            "\"sha256\":{},\"license_name\":{},\"license_link\":{},\"chat_template\":\"{}\",\"qwen35\":{},\"repacked\":{},\"repack_ns\":{},\"q4_repacked\":{},\"q8_repacked\":{},\"q4_repack_ns\":{},\"q8_repack_ns\":{},",
            "\"config\":{{\"dim\":{},\"hidden_dim\":{},\"n_layers\":{},\"n_heads\":{},",
            "\"n_kv_heads\":{},\"head_dim\":{},\"max_seq_len\":{},\"rope_theta\":{},\"rms_eps\":{},\"tied_embeddings\":{}}}}}"
        ),
        json_escape(&m.name),
        json_escape(&m.path),
        json_escape(&m.quantization),
        cfg.vocab_size,
        opt_u32_json(m.tokenizer.bos),
        opt_u32_json(m.tokenizer.eos),
        opt_u32_json(m.tokenizer.unk),
        m.tokenizer.add_bos,
        m.model.weight_bytes(),
        m.bytes.len(),
        m.model_load_ns,
        opt_string_json(m.model_sha256.as_deref()),
        opt_string_json(m.license_name.as_deref()),
        opt_string_json(m.license_link.as_deref()),
        m.template_name(),
        m.qwen35,
        m.repack_ns.is_some(),
        m.repack_ns.unwrap_or(0),
        m.q4_repack_ns.is_some(),
        m.q8_repack_ns.is_some(),
        opt_u64_json(m.q4_repack_ns),
        opt_u64_json(m.q8_repack_ns),
        cfg.dim,
        cfg.hidden_dim,
        cfg.n_layers,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.rms_eps,
        cfg.tied_embeddings,
    )
}

#[derive(Debug)]
pub struct SessionState {
    /// Owns the KV cache session, committed turn boundary and pending turn
    /// state (crates/inference-core `Conversation`). Declared before the
    /// boxed backend/pool so it is dropped before the references it holds.
    pub conversation: Conversation<'static, 'static, 'static, 'static>,
    /// Boxed so the `'static` references held by `conversation` point at
    /// stable heap allocations; dropped after `conversation`. Never read:
    /// it exists only to own the backend (like `_pool`).
    #[allow(dead_code)]
    pub backend: Box<BackendImpl>,
    /// Requested backend name passed at session creation.
    pub requested_backend: String,
    /// `"ounpu"` when at least one phase is placed on the OUNPU accelerator,
    /// otherwise the CPU backend's name.
    pub effective_backend: String,
    /// Device class reported by the attached adapter's `device_class()`;
    /// `None` when no accelerator is attached.
    pub accelerator_device_class: Option<DeviceClass>,
    /// Ownership anchor for the pool referenced by `conversation`.
    pub _pool: Box<ThreadPool>,
    pub context_len: usize,
    pub workers: usize,
    /// Prompt tokens per `prefill_step` (one engine prefill chunk): 16 with
    /// an accelerator attached, `HOSTED_PREFILL_BATCH` on the CPU.
    pub prefill_chunk: usize,
    pub clock: HostClock,
    pub prefill_tokens: usize,
    pub prefill_ns: u64,
    pub decode_tokens: usize,
    pub decode_ns: u64,
    pub ttft_ns: u64,
    pub generated_tokens: usize,
    pub itl_p50_ms: Option<f32>,
    pub itl_p95_ms: Option<f32>,
    pub cancelled: bool,
    pub cancel_outcome: Option<CancelOutcome>,
    pub cancel_assistant_tokens: usize,
    pub context_exhausted: bool,
    /// The last turn forced a full conversation reset (Qwen3.5 recurrent
    /// state cannot drop a discarded turn and no checkpoint was admitted):
    /// earlier turns are gone from the model's context and the app must clear
    /// or mark its transcript. True only when `recovery == Some(Reset)`.
    pub history_reset: bool,
    /// Recovery outcome of the last turn (`Some(Recovered)` when the committed
    /// history was kept, `Some(Reset)` when the conversation was reset,
    /// `None` when no recovery event happened).
    pub recovery: Option<Recovery>,
    /// Qwen3.5 thinking mode for the next turn (`set_thinking`); always false
    /// for models without a reasoning mode.
    pub thinking: bool,
    /// Placement policy chosen for this session (default `PlacementPolicy::default()`
    /// = `CpuOnly`; explicit `"ounpu"` opt-in maps to explicit attached).
    pub placement_policy: PlacementPolicy,
    /// Attach report carrying the actual chosen prefill/decode modes and any
    /// fallback reason; default report means no accelerator was attached.
    pub attach_report: AcceleratorAttachReport,
    /// Context memory choice, the history a switch replays, and records.
    pub context: SessionContext,
}

// SAFETY: (P231-JNI-2) `SessionState` is `!Send` only because it owns
// single-thread types: the session's `Rc`-based quarantine depot, paged-weight
// pin counters (`Rc<Cell<_>>`) and the boxed `dyn AcceleratorBackend` /
// `dyn BackendMemory` of an attached accelerator. Moving the whole state to
// another thread is sound because:
// 1. every clone of those `Rc`s stays inside this one `SessionState`: the
//    session creates its own depot (`QuarantineDepot::new(1)` in
//    inference-core) and this crate never passes a shared depot to
//    `attach_accelerator_with_quarantine_depot` (guarded by the test
//    `session_state_never_shares_a_quarantine_depot` in lib.rs);
// 2. the state is reached only through `SessionHandle::state`, a `Mutex`, so
//    at most one thread touches it at a time and the lock orders the
//    accesses; it is dropped by the last `Arc<SessionHandle>` owner, after
//    every other user has released it;
// 3. accelerator backends returned by a registered `AcceleratorFactory` must
//    not be thread-affine (documented on `register_accelerator_factory`); the
//    built-in CPU backends hold no accelerator at all.
// Before Phase 23.1 the JNI layer shared `SessionHandle` across Java threads
// through raw pointers, so the compiler never checked this; now the
// assumption is written down and limited to this one type.
unsafe impl Send for SessionState {}

/// Snapshot of the shared telemetry definitions (crates/telemetry) for a live
/// session. Updated on the inference thread as each token is emitted, so
/// `nativeMetrics` can read it without blocking on the long-held session
/// mutex while a generation is running.
#[derive(Debug, Clone)]
pub struct LiveMetrics {
    pub inference: InferenceMetrics,
    pub memory: MemoryBreakdown,
    pub position: u32,
    pub backend: String,
    pub requested_backend: String,
    pub device_class: Option<DeviceClass>,
    pub accelerator_ops: u64,
    pub cpu_ops: u64,
    pub fallback_ops: u64,
    pub last_fallback_reason: Option<FallbackReason>,
    pub workers: u32,
    pub cancel_outcome: Option<CancelOutcome>,
    pub cancel_assistant_tokens: usize,
    pub recovery: Option<Recovery>,
    pub attach_report: AcceleratorAttachReport,
}

/// Session handle. Fields are dropped in declaration order: `state` (holding
/// the borrowed `Session`) first, then `model` (the `Arc` keeping the
/// `ModelHandle` alive for that borrow).
#[derive(Debug)]
///
/// Fields are crate-private (P231-Lb-1): `SessionState` holds `Rc` state that
/// is sound to send only while no clone can leave it, which the `unsafe impl
/// Send for SessionState` relies on. Code outside this crate cannot reach it.
pub struct SessionHandle {
    pub(crate) state: Mutex<SessionState>,
    pub(crate) cancel: AtomicBool,
    pub(crate) model: Arc<ModelHandle>,
    pub(crate) live: Mutex<LiveMetrics>,
}

const EMPTY_INFERENCE: InferenceMetrics = InferenceMetrics {
    prefill_tok_s: None,
    decode_tok_s: None,
    e2e_tok_s: None,
    ttft_ms: None,
    itl_p50_ms: None,
    itl_p95_ms: None,
    render_ms_per_token: None,
    idle_ms: None,
    generated_tokens: 0,
    context_used: 0,
    context_limit: 0,
    active_workers: 0,
};

fn session_memory_breakdown(model: &ModelHandle, session: &Session<'_, '_>) -> MemoryBreakdown {
    let mem = session.memory();
    let mut categories = model.ledger_bytes;
    inference_core::memory::fill_session_memory(session, &mut categories);
    let mut breakdown = MemoryBreakdown {
        weights_bytes: Some(model.model.weight_bytes()),
        kv_cache_bytes: Some(mem.kv_cache_bytes),
        scratch_bytes: Some(mem.scratch_bytes),
        engine_peak_bytes: Some(crate::ALLOCATOR.peak_bytes()),
        engine_current_bytes: Some(crate::ALLOCATOR.live_bytes()),
        framebuffer_bytes: None,
        kernel_runtime_bytes: None,
        firmware_reserved_bytes: None,
        heap_free_bytes: None,
        heap_total_bytes: None,
        storage: StorageMetrics::default(),
        ledger: None,
    };
    breakdown.populate_ledger(&categories, None, None, None, None, 0);
    breakdown
}

fn build_inference_metrics(
    state: &SessionState,
    generated_tokens: usize,
    ttft_ns: u64,
    itl_p50_ms: Option<f32>,
    itl_p95_ms: Option<f32>,
) -> InferenceMetrics {
    let prefill_tok_s = if state.prefill_tokens > 0 && state.prefill_ns > 0 {
        Some(state.prefill_tokens as f32 * 1.0e9 / state.prefill_ns as f32)
    } else {
        None
    };
    let decode_tok_s = if state.decode_tokens > 0 && state.decode_ns > 0 {
        Some(state.decode_tokens as f32 * 1.0e9 / state.decode_ns as f32)
    } else {
        None
    };
    let ttft_ms = if ttft_ns > 0 {
        Some(ttft_ns as f32 / 1.0e6)
    } else {
        None
    };
    InferenceMetrics {
        prefill_tok_s,
        decode_tok_s,
        e2e_tok_s: None,
        ttft_ms,
        itl_p50_ms,
        itl_p95_ms,
        render_ms_per_token: None,
        idle_ms: None,
        generated_tokens: generated_tokens as u32,
        context_used: state.conversation.position() as u32,
        context_limit: state.context_len as u32,
        // No per-worker activity sampling is wired in the Android session
        // yet; report the configured session worker count and label it as
        // configured workers in the UI (H14-14).
        active_workers: state.workers as u32,
    }
}

fn cancel_outcome_json(outcome: Option<CancelOutcome>) -> &'static str {
    match outcome {
        Some(CancelOutcome::CommittedPartial { .. }) => "\"committed_partial\"",
        Some(CancelOutcome::RolledBack) => "\"rolled_back\"",
        None => "null",
    }
}

fn recovery_json(outcome: Option<Recovery>) -> &'static str {
    match outcome {
        Some(Recovery::Recovered) => "\"recovered\"",
        Some(Recovery::Reset) => "\"reset\"",
        None => "null",
    }
}

fn attach_fallback_json(fallback: Option<AcceleratorAttachFallback>) -> String {
    match fallback {
        None => "null".to_string(),
        Some(AcceleratorAttachFallback::PagedRegionsUnsupported(reason)) => {
            format!("\"paged-regions-unsupported: {}\"", json_escape(reason))
        }
    }
}

fn device_class_json(class: Option<DeviceClass>) -> String {
    match class {
        None => "null".to_string(),
        Some(class) => format!("\"{}\"", class.name()),
    }
}

fn last_fallback_reason_json(
    execution: Option<FallbackReason>,
    attach: Option<AcceleratorAttachFallback>,
) -> String {
    match execution {
        Some(reason) => format!("\"{}\"", json_escape(reason.name())),
        None => attach_fallback_json(attach),
    }
}

/// Shared provenance object added to `nativeStats`, `nativeMetrics` and
/// benchmark records. `requested_backend`/`effective_backend` are `None` only
/// when there is no active session. Counts come from inference-core's
/// `BackendExecutionReport`: backend 1 is the accelerator, backend 0 the CPU,
/// whether planned there or not. `fallback_ops` counts only recorded fallbacks; `device_class` is the attached
/// adapter's `device_class()`, never inferred from a backend name.
pub(crate) fn execution_provenance_json(
    requested_backend: Option<&str>,
    effective_backend: Option<&str>,
    device_class: Option<DeviceClass>,
    (accelerator_ops, cpu_ops, fallback_ops): (u64, u64, u64),
    last_fallback_reason: Option<FallbackReason>,
    attach_fallback: Option<AcceleratorAttachFallback>,
) -> String {
    format!(
        concat!(
            "{{\"requested_backend\":{},\"effective_backend\":{},",
            "\"accelerator_device_class\":{},\"accelerator_ops\":{},",
            "\"cpu_ops\":{},\"fallback_ops\":{},\"last_fallback_reason\":{}}}"
        ),
        opt_string_json(requested_backend),
        opt_string_json(effective_backend),
        device_class_json(device_class),
        accelerator_ops,
        cpu_ops,
        fallback_ops,
        last_fallback_reason_json(last_fallback_reason, attach_fallback),
    )
}

/// Appends [`execution_provenance_json`] as a top-level field of an existing
/// JSON object (the frozen benchmark record serializer owns the rest of the
/// record's field order).
pub(crate) fn append_execution_provenance(record_json: &str, provenance: &str) -> String {
    let body = record_json.strip_suffix('}').unwrap_or(record_json);
    format!("{body},\"execution_provenance\":{provenance}}}")
}

fn session_execution_provenance(
    session: &Session<'_, '_>,
) -> (u64, u64, u64, Option<FallbackReason>) {
    let report = session.backend_execution_report();
    let accelerator_ops = report.node_ops_per_backend.get(1).copied().unwrap_or(0);
    let cpu_ops = report.node_ops_per_backend.first().copied().unwrap_or(0);
    (
        accelerator_ops,
        cpu_ops,
        session.fallback_counts().total(),
        session.last_fallback_reason(),
    )
}

fn percentile_nearest_rank(sorted: &[f32], pct: f32) -> Option<f32> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((pct / 100.0) * sorted.len() as f32).ceil() as usize;
    sorted.get(rank.clamp(1, sorted.len()) - 1).copied()
}

fn itl_percentiles(samples: &[f32]) -> (Option<f32>, Option<f32>) {
    if samples.is_empty() {
        return (None, None);
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    (
        percentile_nearest_rank(&sorted, 50.0),
        percentile_nearest_rank(&sorted, 95.0),
    )
}

fn policy_for_cpu(cpu: u32) -> Option<String> {
    let link = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq");
    if let Ok(target) = std::fs::read_link(&link) {
        if let Some(name) = target.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("policy") {
                return Some(name.to_string());
            }
        }
    }
    if let Ok(target) = std::fs::canonicalize(&link) {
        if let Some(name) = target.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("policy") {
                return Some(name.to_string());
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("policy") {
                continue;
            }
            if let Ok(related) = std::fs::read_to_string(entry.path().join("related_cpus")) {
                if related
                    .split_whitespace()
                    .any(|t| t.parse::<u32>().ok() == Some(cpu))
                {
                    return Some(name);
                }
            }
        }
    }
    None
}

/// Read-only per-core frequency discovery from sysfs (`scaling_cur_freq`).
/// Unreadable/missing values are emitted as `null` (N/A), never invented, and
/// no governor or sysfs write is performed.
fn cpus_json() -> String {
    let mut ids: Vec<u32> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(id) = name.strip_prefix("cpu").and_then(|s| s.parse::<u32>().ok()) {
                if entry.path().is_dir() {
                    ids.push(id);
                }
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    ids.truncate(MAX_CORES);
    let mut parts = Vec::with_capacity(ids.len());
    for id in ids {
        let base = format!("/sys/devices/system/cpu/cpu{id}");
        let cur_khz = std::fs::read_to_string(format!("{base}/cpufreq/scaling_cur_freq"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&v| v > 0);
        let online = std::fs::read_to_string(format!("{base}/online"))
            .ok()
            .map(|s| s.trim() == "1")
            .unwrap_or(true);
        let policy = policy_for_cpu(id);
        parts.push(format!(
            "{{\"id\":{id},\"online\":{online},\"cur_khz\":{},\"policy\":{}}}",
            opt_u64_json(cur_khz),
            opt_string_json(policy.as_deref()),
        ));
    }
    format!("[{}]", parts.join(","))
}

/// Serialize shared `InferenceMetrics` / `MemoryBreakdown` definitions plus
/// read-only CPU topology/frequency as JSON for the Android System screen.
/// `None` means no active session: inference and model/session memory fields
/// are null (N/A), while the CountingAlloc engine heap counters and CPU info
/// are still reported.
pub fn session_metrics_json(handle: Option<&SessionHandle>) -> String {
    let (
        inference,
        mut memory,
        position,
        backend,
        requested_backend,
        device_class,
        accelerator_ops,
        cpu_ops,
        fallback_ops,
        last_fallback_reason,
        workers,
        cancel_outcome,
        cancel_assistant_tokens,
        recovery,
        attach_report,
        session_active,
    ) = match handle {
        Some(h) => match h.live.lock() {
            Ok(live) => (
                live.inference,
                live.memory,
                live.position,
                live.backend.clone(),
                live.requested_backend.clone(),
                live.device_class,
                live.accelerator_ops,
                live.cpu_ops,
                live.fallback_ops,
                live.last_fallback_reason,
                live.workers,
                live.cancel_outcome,
                live.cancel_assistant_tokens,
                live.recovery,
                live.attach_report,
                true,
            ),
            Err(_) => (
                EMPTY_INFERENCE,
                MemoryBreakdown::default(),
                0,
                String::new(),
                String::new(),
                None,
                0,
                0,
                0,
                None,
                0,
                None,
                0,
                None,
                AcceleratorAttachReport::default(),
                true,
            ),
        },
        None => (
            EMPTY_INFERENCE,
            MemoryBreakdown::default(),
            0,
            String::new(),
            String::new(),
            None,
            0,
            0,
            0,
            None,
            0,
            None,
            0,
            None,
            AcceleratorAttachReport::default(),
            false,
        ),
    };
    memory.engine_current_bytes = Some(crate::ALLOCATOR.live_bytes());
    memory.engine_peak_bytes = Some(crate::ALLOCATOR.peak_bytes());
    let thermal = ThermalMetrics::default();
    let storage = memory.storage;
    let provenance = execution_provenance_json(
        session_active.then_some(requested_backend.as_str()),
        session_active.then_some(backend.as_str()),
        device_class,
        (accelerator_ops, cpu_ops, fallback_ops),
        last_fallback_reason,
        attach_report.fallback_reason,
    );
    format!(
        concat!(
            "{{\"session_active\":{},\"backend\":\"{}\",\"workers\":{},\"configured_workers\":{},",
            "\"position\":{},",
            "\"context_len\":{},",
            "\"cancel_outcome\":{},\"cancel_assistant_tokens\":{},\"recovery\":{},",
            "\"inference\":{{\"prefill_tok_s\":{},\"decode_tok_s\":{},\"e2e_tok_s\":{},",
            "\"ttft_ms\":{},\"itl_p50_ms\":{},\"itl_p95_ms\":{},",
            "\"render_ms_per_token\":{},\"idle_ms\":{},",
            "\"generated_tokens\":{},\"context_used\":{},\"context_limit\":{},",
            "\"active_workers\":{}}},",
            "\"memory\":{{\"weights_bytes\":{},\"kv_cache_bytes\":{},\"scratch_bytes\":{},",
            "\"engine_peak_bytes\":{},\"engine_current_bytes\":{},",
            "\"framebuffer_bytes\":{},\"kernel_runtime_bytes\":{},",
            "\"firmware_reserved_bytes\":{},\"heap_free_bytes\":{},",
            "\"heap_total_bytes\":{},",
            "\"storage\":{{\"expert_cache_resident_bytes\":{},",
            "\"expert_cache_hit_rate\":{},\"storage_bytes_read_per_token\":{},",
            "\"ple_cache_resident_bytes\":{},\"storage_read_mib_s\":{}}}}},",
            "\"prefill_mode\":\"{}\",\"decode_mode\":\"{}\",\"attach_fallback\":{},",
            "\"thermal\":{{\"temp_millicelsius\":{},\"cooling_down\":{}}},",
            "\"cpus\":{},\"execution_provenance\":{}}}"
        ),
        session_active,
        json_escape(&backend),
        workers,
        workers,
        position,
        inference.context_limit,
        cancel_outcome_json(cancel_outcome),
        cancel_assistant_tokens,
        recovery_json(recovery),
        opt_f32_json(inference.prefill_tok_s),
        opt_f32_json(inference.decode_tok_s),
        opt_f32_json(inference.e2e_tok_s),
        opt_f32_json(inference.ttft_ms),
        opt_f32_json(inference.itl_p50_ms),
        opt_f32_json(inference.itl_p95_ms),
        opt_f32_json(inference.render_ms_per_token),
        opt_f32_json(inference.idle_ms),
        inference.generated_tokens,
        inference.context_used,
        inference.context_limit,
        inference.active_workers,
        opt_u64_json(memory.weights_bytes),
        opt_u64_json(memory.kv_cache_bytes),
        opt_u64_json(memory.scratch_bytes),
        opt_u64_json(memory.engine_peak_bytes),
        opt_u64_json(memory.engine_current_bytes),
        opt_u64_json(memory.framebuffer_bytes),
        opt_u64_json(memory.kernel_runtime_bytes),
        opt_u64_json(memory.firmware_reserved_bytes),
        opt_u64_json(memory.heap_free_bytes),
        opt_u64_json(memory.heap_total_bytes),
        opt_u64_json(storage.expert_cache_resident_bytes),
        opt_f32_json(storage.expert_cache_hit_rate),
        opt_u64_json(storage.storage_bytes_read_per_token),
        opt_u64_json(storage.ple_cache_resident_bytes),
        opt_f32_json(storage.storage_read_mib_s),
        attach_report.prefill_mode.name(),
        attach_report.decode_mode.name(),
        attach_fallback_json(attach_report.fallback_reason),
        opt_i32_json(thermal.temp_millicelsius),
        thermal.cooling_down,
        cpus_json(),
        provenance,
    )
}

pub fn create_session(
    model: Arc<ModelHandle>,
    context_len: usize,
    workers: usize,
    backend_name: &str,
) -> Result<Box<SessionHandle>, String> {
    // Android has no configured session memory budget (SessionOptions::max_bytes
    // stays u64::MAX) and no measured contiguous heap extent, so production
    // admission carries no observations and Session::new stays the fallible
    // allocator. Explicit bounds can be injected by tests via
    // `create_session_with_limits`.
    create_session_with_limits(model, context_len, workers, backend_name, None, None)
}

/// Creates a session with an explicit [`PlacementPolicy`] (no UI setting
/// selects this; programmatic callers pass it). Use `PlacementPolicy::default()`
/// for the `CpuOnly` default. The chosen modes are reported in session stats.
pub fn create_session_with_placement_policy(
    model: Arc<ModelHandle>,
    context_len: usize,
    workers: usize,
    backend_name: &str,
    placement: PlacementPolicy,
) -> Result<Box<SessionHandle>, String> {
    create_session_with_limits_and_policy(
        model,
        context_len,
        workers,
        backend_name,
        None,
        None,
        Some(placement),
    )
}

/// True when any resident model matrix uses the repacked Q8_0x4 layout.
fn model_uses_q8_0x4(model: &Model<'_>) -> bool {
    let mut found = false;
    let _ = model.for_each_matrix(&mut |w| {
        if w.ty() == compute::GgmlType::Q8_0x4 {
            found = true;
        }
        Ok(())
    });
    found
}

fn create_session_with_limits(
    model: Arc<ModelHandle>,
    context_len: usize,
    workers: usize,
    backend_name: &str,
    admission_budget: Option<u64>,
    largest_free_block: Option<u64>,
) -> Result<Box<SessionHandle>, String> {
    create_session_with_limits_and_policy(
        model,
        context_len,
        workers,
        backend_name,
        admission_budget,
        largest_free_block,
        None,
    )
}

fn create_session_with_limits_and_policy(
    model: Arc<ModelHandle>,
    context_len: usize,
    workers: usize,
    backend_name: &str,
    admission_budget: Option<u64>,
    largest_free_block: Option<u64>,
    placement: Option<PlacementPolicy>,
) -> Result<Box<SessionHandle>, String> {
    let kind = BackendKind::parse(backend_name)?;
    let requested_backend = backend_name.to_string();
    let placement = placement.unwrap_or_else(|| default_placement_for_backend(kind));
    if context_len == 0 {
        return Err("context length must be >= 1".to_string());
    }
    // The accelerator consumes plain Q8_0 weights; a model repacked for CPU
    // must not be attached to it or silently reinterpreted as plain Q8_0.
    if kind == BackendKind::Ounpu && model_uses_q8_0x4(&model.model) {
        return Err(
            "backend \"ounpu\" requires plain Q8_0 weights; this model was loaded with Q8_0x4 repack (open it for the ounpu backend)"
                .to_string(),
        );
    }
    let workers = workers.max(1);
    // SAFETY: `model` is an `Arc<ModelHandle>`; the `ModelHandle` lives in the
    // Arc's heap allocation and is never moved or mutated while any `Arc`
    // clone exists. The returned `SessionHandle` stores a clone of this `Arc`
    // and declares `state` before `model`, so the `Session` borrowing this
    // `Model` is always dropped before the last `Arc` reference.
    let model_ref: &'static Model<'static> = unsafe { &*(&model.model as *const Model<'static>) };
    let session_opts = SessionOptions {
        kv_type: inference_core::KvType::F32,
        context_len,
        max_bytes: u64::MAX,
    };
    // Contract-8 gate: plan every contiguous session buffer and admit the
    // sequence against any configured budget/largest-free-block observation
    // before Session::new allocates state.
    let (session, attach_report, accelerator_device_class) = if kind == BackendKind::Ounpu {
        let (accelerator, config) = match take_test_accelerator_override() {
            Some((accelerator, config)) => (accelerator?, config),
            None => {
                let factory = ACCELERATOR_FACTORY.get().ok_or_else(|| {
                    "backend \"ounpu\" requested but no accelerator factory is registered in this build"
                        .to_string()
                })?;
                let accelerator = factory()?;
                let config = AcceleratorConfig {
                    allow_f32_matmul: false,
                    allow_q8_0_f32_matmul: true,
                    allow_numeric_change: true,
                    allow_tq1_q8_k: false,
                    fallback: FallbackPolicy::DISABLED,
                    max_wait_ticks: 60_000,
                    device_buffer_alignment: Alignment::F32,
                    in_flight_capacity: 1,
                };
                (accelerator, config)
            }
        };
        let device_class = accelerator.device_class();
        let plan = Session::plan_with_accelerator(model_ref, &session_opts, &*accelerator, &config)
            .map_err(|e| {
                format!("accelerator session plan error: {e:?} (context_len={context_len})")
            })?;
        if let Err(refusal) = inference_core::memory::admit_session_plan(
            plan.base(),
            admission_budget,
            largest_free_block,
        ) {
            return Err(format!(
                "session admission refused: {} (context_len={context_len})",
                refusal.message()
            ));
        }
        let base_total = plan.base().total_bytes();
        let accel_bytes = plan.backend_buffers_bytes();
        if let Some(limit) = admission_budget {
            if accel_bytes > limit.saturating_sub(base_total) {
                return Err(format!(
                    "session accelerator admission refused: needs {accel_bytes} bytes, budget headroom {} bytes (context_len={context_len})",
                    limit.saturating_sub(base_total),
                ));
            }
        }
        if let Some(limit) = largest_free_block {
            if accel_bytes > limit.saturating_sub(base_total) {
                return Err(format!(
                    "session accelerator admission refused: needs {accel_bytes} bytes, largest free block remainder {} bytes (context_len={context_len})",
                    limit.saturating_sub(base_total),
                ));
            }
        }
        let mut session = Session::new(model_ref, session_opts)
            .map_err(|e| format!("session init error: {e:?} (context_len={context_len})"))?;
        // Reservation hook: the ledger-backed bridge admits and charges every
        // accelerator allocation before inference-core prepares/allocates it,
        // and the per-class breakdown is updated in the same reservation step.
        let memory = EngineBackendMemory::new(
            admission_budget.map(|limit| limit.saturating_sub(base_total)),
            largest_free_block.map(|limit| limit.saturating_sub(base_total)),
        );
        let report = session
            .attach_accelerator_with_policy(accelerator, config, Box::new(memory), placement)
            .map_err(|e| format!("accelerator attach error: {e:?}"))?;
        debug_assert_eq!(
            session.accelerator_breakdown().total(),
            report.total_charged_bytes
        );
        (session, report, Some(device_class))
    } else {
        // CPU-only: the same prefill chunk as `bmllm run`. An attached
        // accelerator (branch above) requires the engine default.
        let plan = Session::plan_with_prefill_batch(model_ref, &session_opts, HOSTED_PREFILL_BATCH)
            .map_err(|e| format!("session plan error: {e:?} (context_len={context_len})"))?;
        if let Err(refusal) =
            inference_core::memory::admit_session_plan(&plan, admission_budget, largest_free_block)
        {
            return Err(format!(
                "session admission refused: {} (context_len={context_len})",
                refusal.message()
            ));
        }
        let session =
            Session::new_with_prefill_batch(model_ref, session_opts, HOSTED_PREFILL_BATCH)
                .map_err(|e| format!("session init error: {e:?} (context_len={context_len})"))?;
        (session, AcceleratorAttachReport::default(), None)
    };
    let state = assemble(
        &model,
        session,
        Assembly {
            kind,
            workers,
            context_len,
            requested_backend,
            placement,
            attach_report,
            accelerator_device_class,
            context: SessionContext::plain(context_len),
        },
        &[],
        None,
    )?;
    Ok(handle_of(model, state))
}

/// What a session is wrapped with.
struct Assembly {
    kind: BackendKind,
    workers: usize,
    context_len: usize,
    requested_backend: String,
    placement: PlacementPolicy,
    attach_report: AcceleratorAttachReport,
    accelerator_device_class: Option<DeviceClass>,
    context: SessionContext,
}

/// Runs `history` through a new session and wraps it in its conversation.
/// `cancel` stops the replay between two chunks.
fn assemble(
    model: &ModelHandle,
    mut session: Session<'static, 'static>,
    with: Assembly,
    history: &[u32],
    cancel: Option<&AtomicBool>,
) -> Result<SessionState, String> {
    let Assembly {
        kind,
        workers,
        context_len,
        requested_backend,
        placement,
        attach_report,
        accelerator_device_class,
        context,
    } = with;
    let pool = Box::new(ThreadPool::new(workers));
    let backend = Box::new(BackendImpl::new(kind));
    // A session whose phases were all placed on the CPU must not be labelled
    // as an accelerator session.
    let accelerated = attach_report.prefill_mode != PlacementMode::CpuOnly
        || attach_report.decode_mode != PlacementMode::CpuOnly;
    let effective_backend = if kind == BackendKind::Ounpu && accelerated {
        "ounpu".to_string()
    } else {
        backend.as_backend().name().to_string()
    };
    // SAFETY: `backend` is a Box allocation owned by the SessionState below
    // and never moved or reallocated while it exists; SessionState declares
    // `conversation` before `backend`/`_pool`, so the Conversation holding
    // these references is dropped before either Box.
    let backend_inner: &'static BackendImpl = unsafe { &*(&*backend as *const BackendImpl) };
    let backend_ref: &'static dyn Backend = backend_inner.as_backend();
    // SAFETY: `pool` is a Box allocation owned by the SessionState below and
    // never moved or reallocated while it exists; dropped after `conversation`.
    let pool_ref: &'static dyn WorkerPool = unsafe { &*(&*pool as *const ThreadPool) };
    let chunks = history.chunks(HOSTED_PREFILL_BATCH);
    let last = chunks.len().saturating_sub(1);
    for (i, chunk) in chunks.enumerate() {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err("the switch was cancelled".to_string());
        }
        if let Err(e) = session.prefill_part(chunk, i == last, backend_ref, pool_ref, &mut NoHook) {
            let why = session
                .take_context_error()
                .map_or_else(|| format!("{e:?}"), |c| c.to_string());
            return Err(format!("history replay failed: {why}"));
        }
    }
    let mut conversation = Conversation::with_template(
        session,
        backend_ref,
        pool_ref,
        SamplerConfig::GREEDY,
        model.chat_template,
        &model.tokenizer,
    );
    if model.qwen35 {
        conversation.set_end_turn_suffix(&qwen35_end_turn_suffix(&model.tokenizer));
    }
    Ok(SessionState {
        conversation,
        backend,
        requested_backend,
        effective_backend,
        accelerator_device_class,
        _pool: pool,
        context_len,
        workers,
        prefill_chunk: if accelerator_device_class.is_some() {
            PREFILL_CHUNK
        } else {
            HOSTED_PREFILL_BATCH
        },
        clock: HostClock::new(),
        prefill_tokens: 0,
        prefill_ns: 0,
        decode_tokens: 0,
        decode_ns: 0,
        ttft_ns: 0,
        generated_tokens: 0,
        itl_p50_ms: None,
        itl_p95_ms: None,
        cancelled: false,
        cancel_outcome: None,
        cancel_assistant_tokens: 0,
        context_exhausted: false,
        history_reset: false,
        recovery: None,
        thinking: false,
        placement_policy: placement,
        attach_report,
        context,
    })
}

fn handle_of(model: Arc<ModelHandle>, state: SessionState) -> Box<SessionHandle> {
    let live = live_of(&model, &state);
    Box::new(SessionHandle {
        state: Mutex::new(state),
        cancel: AtomicBool::new(false),
        model,
        live: Mutex::new(live),
    })
}

fn live_of(model: &ModelHandle, state: &SessionState) -> LiveMetrics {
    let mut inference = EMPTY_INFERENCE;
    inference.context_limit = state.context_len as u32;
    inference.active_workers = state.workers as u32;
    LiveMetrics {
        inference,
        memory: session_memory_breakdown(model, state.conversation.session()),
        position: u32::try_from(state.conversation.position()).unwrap_or(u32::MAX),
        backend: state.effective_backend.clone(),
        requested_backend: state.requested_backend.clone(),
        device_class: state.accelerator_device_class,
        accelerator_ops: 0,
        cpu_ops: 0,
        fallback_ops: 0,
        last_fallback_reason: None,
        workers: state.workers as u32,
        cancel_outcome: None,
        cancel_assistant_tokens: 0,
        recovery: None,
        attach_report: state.attach_report,
    }
}

/// Opens the empty conversation anew when its memory belongs to a saved one.
/// On a failure the old memory stays; saving it again replaces the save.
fn renew(handle: &SessionHandle, state: &mut SessionState) {
    if state.context.lineage.is_empty() {
        return;
    }
    let Some(choice) = state.context.choice.clone() else {
        state.context.lineage.clear();
        return;
    };
    let host = state.context.host.clone();
    let Ok((session, context)) = context::open(
        model_static(&handle.model),
        &handle.model,
        state.context_len,
        &state.requested_backend,
        &choice,
        &host,
        None,
    ) else {
        return;
    };
    let Ok(mut next) = successor(handle, state, session, context, &[]) else {
        return;
    };
    next.thinking = state.thinking;
    next.conversation
        .set_thinking_history(state.conversation.thinking_history());
    *state = next;
}

/// A session state that takes the place of `old`, on the same backend and
/// workers, with `history` replayed into `session`.
fn successor(
    handle: &SessionHandle,
    old: &SessionState,
    session: Session<'static, 'static>,
    context: SessionContext,
    history: &[u32],
) -> Result<SessionState, String> {
    let limit = session.context_len();
    assemble(
        &handle.model,
        session,
        Assembly {
            kind: BackendKind::parse(&old.requested_backend)?,
            workers: old.workers,
            context_len: limit,
            requested_backend: old.requested_backend.clone(),
            placement: old.placement_policy,
            attach_report: old.attach_report,
            accelerator_device_class: None,
            context,
        },
        history,
        Some(&handle.cancel),
    )
}

/// The model borrowed for as long as the handle that keeps it alive.
fn model_static(model: &Arc<ModelHandle>) -> &'static Model<'static> {
    // SAFETY: the `ModelHandle` lives in the Arc's heap allocation and is
    // never moved or mutated while a clone exists. Every `SessionHandle`
    // holding a session on this borrow holds a clone and drops its state
    // before it.
    unsafe { &*(&model.model as *const Model<'static>) }
}

fn lock(handle: &SessionHandle) -> Result<std::sync::MutexGuard<'_, SessionState>, String> {
    handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())
}

/// A session as the stored `choice` asks. An empty choice is
/// [`create_session`], unchanged.
pub fn create_context_session(
    model: Arc<ModelHandle>,
    context_len: usize,
    workers: usize,
    backend_name: &str,
    choice: &str,
    host: &HostOptions,
) -> Result<Box<SessionHandle>, String> {
    if choice.trim().is_empty() {
        return create_session(model, context_len, workers, backend_name);
    }
    if context_len == 0 {
        return Err("context length must be >= 1".to_string());
    }
    let kind = BackendKind::parse(backend_name)?;
    let workers = workers.max(1);
    let (session, context) = context::open(
        model_static(&model),
        &model,
        context_len,
        backend_name,
        choice,
        host,
        None,
    )?;
    let state = assemble(
        &model,
        session,
        Assembly {
            kind,
            workers,
            context_len: usize::try_from(context.active.params.requested_tokens)
                .map_err(|_| "context length".to_string())?,
            requested_backend: backend_name.to_string(),
            placement: default_placement_for_backend(kind),
            attach_report: AcceleratorAttachReport::default(),
            accelerator_device_class: None,
            context,
        },
        &[],
        None,
    )?;
    Ok(handle_of(model, state))
}

/// Switches the session to `choice` and replays its history into the new
/// memory. On any failure the session stays as it was. Both exist while the
/// replay runs.
pub fn apply_context(
    handle: &SessionHandle,
    context_len: usize,
    choice: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let mut guard = lock(handle)?;
    let old = &*guard;
    if old.conversation.in_turn() {
        return Err("stop the current reply before switching".to_string());
    }
    if old.accelerator_device_class.is_some() {
        return Err("an accelerator session cannot be switched".to_string());
    }
    if !old.context.replayable {
        return Err(
            "the history of this conversation cannot be replayed; start a new chat to switch"
                .to_string(),
        );
    }
    handle.cancel.store(false, Ordering::SeqCst);
    let model = Arc::clone(&handle.model);
    // Under the template policy the model was last given the rendered history,
    // so that is what the new session gets.
    let policy = old.conversation.thinking_history();
    let template = old.conversation.template_history();
    let history = if policy == ThinkingHistory::TemplateCompatible
        && old.conversation.template_history_complete()
        && !template.is_empty()
    {
        template
    } else {
        &old.context.transcript[..]
    };
    let (session, context) = if choice.trim().is_empty() {
        let opts = SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        };
        let session =
            Session::new_with_prefill_batch(model_static(&model), opts, HOSTED_PREFILL_BATCH)
                .map_err(|e| format!("session init error: {e:?} (context_len={context_len})"))?;
        (session, SessionContext::plain(context_len))
    } else {
        context::open(
            model_static(&model),
            &model,
            context_len,
            &old.requested_backend,
            choice,
            host,
            None,
        )?
    };
    let limit = session.context_len();
    if history.len() >= limit {
        return Err(format!(
            "the history has {} tokens and the new choice holds {limit}; start a new chat to switch",
            history.len()
        ));
    }
    let replayed = history.len();
    let mut next = successor(handle, old, session, context, history)?;
    next.context.lineage = old.context.lineage.clone();
    next.context.host = host.clone();
    next.thinking = old.thinking;
    next.conversation.set_thinking_history(policy);
    if !template.is_empty() {
        next.conversation
            .record_template_turn(template)
            .map_err(|e| format!("cannot keep the history: {e:?}"))?;
    }
    if !old.conversation.template_history_complete() {
        next.conversation.mark_template_history_incomplete();
    }
    next.context.transcript = history.to_vec();
    // The statements belong to the conversation, not to the memory under it.
    if let (Some(new), Some(was)) = (next.context.recall.as_mut(), old.context.recall.as_ref()) {
        new.adopt(was).map_err(|e| format!("factual memory: {e}"))?;
    }
    let records = next.context.recall.as_ref().map_or(0, |r| r.memory().len());
    let live = live_of(&model, &next);
    *guard = next;
    drop(guard);
    if let Ok(mut shown) = handle.live.lock() {
        *shown = live;
    }
    Ok(format!(
        "{{\"replayed\":{replayed},\"context_len\":{limit},\"records\":{records}}}"
    ))
}

/// Clears the conversation, its records, its page files and its saved
/// sessions.
pub fn forget_context(handle: &SessionHandle) -> Result<(), String> {
    let (lineage, files_dir) = {
        let state = lock(handle)?;
        (
            state.context.lineage.clone(),
            state.context.host.files_dir.clone(),
        )
    };
    reset(handle)?;
    for id in lineage {
        saved::delete(&files_dir, id)?;
    }
    let state = lock(handle)?;
    // The reset emptied the page store; a failure would be a file left behind.
    if state
        .conversation
        .session()
        .context_metrics()
        .is_some_and(|m| m.storage_bytes != 0)
    {
        return Err("some stored pages could not be deleted".to_string());
    }
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Saves the conversation between turns. `chat` is what the app shows, kept
/// beside it. Returns `{"id":..,"bytes":..}`.
pub fn save_context(
    handle: &SessionHandle,
    chat: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let mut guard = lock(handle)?;
    save_locked(handle, &mut guard, chat, host)
}

/// [`save_context`] when the choice asks for automatic checkpoints and enough
/// tokens came since the last one; an empty string when it does not.
pub fn checkpoint_context(
    handle: &SessionHandle,
    chat: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let mut guard = lock(handle)?;
    let context = &guard.context;
    let interval = u64::from(context.active.params.checkpoint_interval.max(1));
    let grown = (guard.conversation.position() as u64).saturating_sub(context.last_saved);
    if context.active.persistence != Persistence::Automatic
        || !host.consent
        || guard.conversation.in_turn()
        || grown < interval
    {
        return Ok(String::new());
    }
    save_locked(handle, &mut guard, chat, host)
}

fn save_locked(
    handle: &SessionHandle,
    state: &mut SessionState,
    chat: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let model = &handle.model;
    if state.conversation.in_turn() {
        return Err("Busy: stop the current reply before saving".to_string());
    }
    if state.accelerator_device_class.is_some() {
        return Err("Unsupported: an accelerator session cannot be saved".to_string());
    }
    if state.conversation.session().context_metrics().is_none() {
        return Err(format!("FullCache: {}", context::FULL_CACHE));
    }
    let mut vault = saved::vault(&host.files_dir, host.consent)?;
    let context = &state.context;
    let choice = write_choice(&context.active);
    let again = context::parse(&choice, state.context_len)?;
    if encode_config(&again) != encode_config(&context.active) {
        return Err("Unsupported: this configuration cannot be written down".to_string());
    }
    let in_files = context.active.retrieval != RetrievalPolicy::Disabled
        && matches!(
            context.active.storage,
            StorageBackend::File | StorageBackend::Tiered
        );
    if in_files && context.hold.is_none() {
        return Err(
            "ReopenNeeded: this session was opened before saving was allowed; apply the context choice again"
                .to_string(),
        );
    }
    let id = context.id;
    let mut lineage = context.lineage.clone();
    if !lineage.contains(&id) {
        lineage.push(id);
    }
    let policy = state.conversation.thinking_history();
    let meta = Meta {
        choice,
        context_len: state.context_len as u64,
        thinking: state.thinking,
        template_policy: policy == ThinkingHistory::TemplateCompatible,
        template_incomplete: !state.conversation.template_history_complete(),
        replayable: context.replayable,
        template_history: state.conversation.template_history().to_vec(),
        lineage: lineage.clone(),
        chat: chat.to_string(),
    }
    .encode();
    let records = match context.recall.as_ref() {
        Some(r) => r.export().map_err(|e| format!("factual memory: {e}"))?,
        None => Vec::new(),
    };
    let tokens = state.conversation.position() as u64;
    let key = session_key(model, id);
    let extras = Extras {
        sampler: &meta,
        orbital: &records,
        history: Some(&context.transcript),
    };
    let session = state
        .conversation
        .idle_session_mut()
        .ok_or("Busy: stop the current reply before saving")?;
    let report = {
        let _files = saved::lock();
        session
            .save_session(
                &mut vault,
                &key,
                &context.active,
                extras,
                context.hold.as_ref(),
            )
            .map_err(named)?
    };
    saved::write_info(&host.files_dir, id, &model.name, now_ms(), tokens)?;
    state.context.lineage = lineage;
    state.context.last_saved = tokens;
    state.context.host = host.clone();
    Ok(format!(
        "{{\"id\":\"{id:016x}\",\"bytes\":{},\"tokens\":{tokens}}}",
        report.bytes
    ))
}

fn session_key(model: &ModelHandle, id: u64) -> SessionKey {
    SessionKey {
        session: id,
        model: model.digests.model,
        tokenizer: model.digests.tokenizer,
    }
}

/// A context error with the name the app can tell it by.
fn named(e: ContextError) -> String {
    let name = match e {
        ContextError::Mismatch("another model") => "OtherModel",
        ContextError::Mismatch("another tokenizer") => "OtherTokenizer",
        ContextError::Mismatch(_) => "Mismatch",
        ContextError::Corrupt(_) => "Damaged",
        ContextError::Storage(_) => "Storage",
        ContextError::Unsupported(_) => "Unsupported",
        ContextError::Budget { .. } | ContextError::AllocFailed => "Memory",
        ContextError::Invalid(_) => "Invalid",
    };
    format!("{name}: {e}")
}

/// What is checked before a session is built for a saved generation.
fn read_saved(src: &mut dyn Source, model: &ModelHandle) -> Result<Meta, String> {
    let container = Container::open(src).map_err(named)?;
    let mut head = container.section(src, HEAD).map_err(named)?;
    head.u64().map_err(named)?;
    if head.bytes(32).map_err(named)? != model.digests.model {
        return Err("OtherModel: this session was saved with another model file".to_string());
    }
    if head.bytes(32).map_err(named)? != model.digests.tokenizer {
        return Err("OtherTokenizer: this session was saved with another tokenizer".to_string());
    }
    let mut extras = container.section(src, EXTRAS).map_err(named)?;
    let n = extras.u64().map_err(named)?;
    Meta::decode(&extras.bytes(n).map_err(named)?)
}

/// Puts the saved session `id` in the place of this one. The newest
/// generation that can be read is taken. On any failure this session stays as
/// it was. Returns the messages and settings the app has to show.
pub fn restore_context(
    handle: &SessionHandle,
    id: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let id = saved::parse_id(id).ok_or("NotFound: no such saved session")?;
    let mut guard = lock(handle)?;
    if guard.conversation.in_turn() {
        return Err("Busy: stop the current reply before restoring".to_string());
    }
    if guard.accelerator_device_class.is_some() {
        return Err("Unsupported: an accelerator session cannot be restored".to_string());
    }
    handle.cancel.store(false, Ordering::SeqCst);
    let mut vault = saved::vault(&host.files_dir, host.consent)?;
    let generations = vault.generations(id).map_err(named)?;
    if generations.is_empty() {
        let dir = std::path::Path::new(&host.files_dir)
            .join(saved::page_path(id))
            .with_file_name("a.commit");
        return Err(if dir.exists() || dir.with_file_name("b.commit").exists() {
            "Damaged: the saved session's files are incomplete or changed".to_string()
        } else {
            "NotFound: no such saved session".to_string()
        });
    }
    let mut first = None;
    for generation in generations {
        match restore_generation(handle, &guard, &mut vault, id, &generation, host) {
            Ok((next, answer)) => {
                let live = live_of(&handle.model, &next);
                *guard = next;
                drop(guard);
                if let Ok(mut shown) = handle.live.lock() {
                    *shown = live;
                }
                return Ok(answer);
            }
            Err(e) => first = first.or(Some(e)),
        }
    }
    Err(first.unwrap_or_else(|| "NotFound: no such saved session".to_string()))
}

fn restore_generation(
    handle: &SessionHandle,
    old: &SessionState,
    vault: &mut SessionVault<FsFileStore>,
    id: u64,
    generation: &Generation,
    host: &HostOptions,
) -> Result<(SessionState, String), String> {
    let model = &handle.model;
    let meta = {
        let mut src = vault.source(id, generation).map_err(named)?;
        read_saved(&mut src, model)?
    };
    let context_len =
        usize::try_from(meta.context_len).map_err(|_| "Damaged: context length".to_string())?;
    let (mut session, mut context) = context::open(
        model_static(model),
        model,
        context_len,
        &old.requested_backend,
        &meta.choice,
        host,
        Some(Place { id }),
    )
    .map_err(|e| format!("Refused: {e}"))?;
    let restored = {
        let mut src = vault.source(id, generation).map_err(named)?;
        session
            .restore_from(&session_key(model, id), &context.active, &mut src)
            .map_err(named)?
    };
    if let Some(hold) = context.hold.as_ref() {
        hold.set(vault.held_pages(id).map_err(named)?);
    }
    context.transcript = restored.history.unwrap_or_default();
    context.replayable = meta.replayable;
    context.lineage = meta.lineage;
    if let Some(recall) = context.recall.as_mut() {
        if !restored.orbital.is_empty() {
            recall
                .import(&restored.orbital)
                .map_err(|e| format!("Damaged: factual memory: {e}"))?;
        }
    }
    let records = context.recall.as_ref().map_or(0, |r| r.memory().len());
    let tokens = session.position();
    context.last_saved = tokens as u64;
    let choice = meta.choice.clone();
    // The session is already filled: nothing is replayed.
    let mut next = successor(handle, old, session, context, &[])?;
    next.thinking = meta.thinking;
    next.conversation
        .set_thinking_history(if meta.template_policy {
            ThinkingHistory::TemplateCompatible
        } else {
            ThinkingHistory::RetainGenerated
        });
    if !meta.template_history.is_empty() {
        next.conversation
            .record_template_turn(&meta.template_history)
            .map_err(|e| format!("Memory: {e:?}"))?;
    }
    if meta.template_incomplete {
        next.conversation.mark_template_history_incomplete();
    }
    let answer = format!(
        "{{\"chat\":\"{}\",\"choice\":\"{}\",\"thinking\":{},\"template_history\":{},\"tokens\":{tokens},\"context_len\":{},\"records\":{records}}}",
        json_escape(&meta.chat),
        json_escape(&choice),
        next.thinking,
        meta.template_policy,
        next.context_len,
    );
    Ok((next, answer))
}

/// What is stored, as a JSON array; needs no consent.
pub fn list_saved(files_dir: &str) -> String {
    saved::list(files_dir)
}

/// Removes one saved session, or all of them for an empty `id`.
pub fn delete_saved(files_dir: &str, id: &str) -> Result<(), String> {
    if id.is_empty() {
        return saved::delete_all(files_dir);
    }
    let id = saved::parse_id(id).ok_or("NotFound: no such saved session")?;
    saved::delete(files_dir, id)
}

/// The Context Manager panel. `session` may be absent.
pub fn context_panel(
    model: &Arc<ModelHandle>,
    session: Option<&SessionHandle>,
    context_len: usize,
    backend_name: &str,
    choice: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let Some(handle) = session else {
        return context::panel_json(model, None, context_len, backend_name, choice, host);
    };
    let state = lock(handle)?;
    let s = state.conversation.session();
    let metrics = s.context_metrics();
    let memory = s.memory();
    let view = PanelSession {
        context: &state.context,
        metrics,
        resident_bytes: metrics.map_or(memory.kv_cache_bytes, |m| m.resident_bytes()),
        logical_tokens: state.conversation.position() as u64,
        decode_tok_s: (state.decode_ns > 0)
            .then(|| (state.decode_tokens as f64 * 1e9 / state.decode_ns as f64) as f32),
    };
    context::panel_json(
        &handle.model,
        Some(view),
        state.context_len,
        &state.requested_backend,
        choice,
        host,
    )
}

pub fn stats_json(state: &SessionState, model: &ModelHandle) -> String {
    let mem = state.conversation.session().memory();
    let pos = state.conversation.position();
    let prefill_s = state.prefill_ns.max(1) as f64 / 1e9;
    let decode_s = state.decode_ns.max(1) as f64 / 1e9;
    let prefill_tps = if state.prefill_tokens > 0 {
        state.prefill_tokens as f64 / prefill_s
    } else {
        0.0
    };
    let decode_tps = if state.decode_tokens > 0 {
        state.decode_tokens as f64 / decode_s
    } else {
        0.0
    };
    let session_total = mem.kv_cache_bytes.saturating_add(mem.scratch_bytes);
    let (accelerator_ops, cpu_ops, fallback_ops, last_fallback_reason) =
        session_execution_provenance(state.conversation.session());
    let provenance = execution_provenance_json(
        Some(&state.requested_backend),
        Some(&state.effective_backend),
        state.accelerator_device_class,
        (accelerator_ops, cpu_ops, fallback_ops),
        last_fallback_reason,
        state.attach_report.fallback_reason,
    );
    format!(
        concat!(
            "{{\"position\":{},\"context_len\":{},\"boundary\":{},\"template\":\"{}\",",
            "\"prefill_tokens\":{},\"prefill_ns\":{},",
            "\"decode_tokens\":{},\"decode_ns\":{},\"ttft_ns\":{},",
            "\"prefill_tok_s\":{:.3},\"decode_tok_s\":{:.3},",
            "\"itl_p50_ms\":{},\"itl_p95_ms\":{},\"generated\":{},",
            "\"cancelled\":{},\"cancel_outcome\":{},\"cancel_assistant_tokens\":{},",
            "\"context_exhausted\":{},\"history_reset\":{},\"recovery\":{},",
            "\"backend\":\"{}\",\"workers\":{},",
            "\"kv_cache_bytes\":{},\"scratch_bytes\":{},\"session_memory_bytes\":{},",
            "\"weight_bytes\":{},\"replay_tokens\":{},\"template_history\":{},",
            "\"policy_prefill_mode\":\"{}\",\"policy_decode_mode\":\"{}\",",
            "\"prefill_mode\":\"{}\",\"decode_mode\":\"{}\",\"attach_fallback\":{},",
            "\"execution_provenance\":{}}}"
        ),
        pos,
        state.context_len,
        state.conversation.boundary(),
        model.template_name(),
        state.prefill_tokens,
        state.prefill_ns,
        state.decode_tokens,
        state.decode_ns,
        state.ttft_ns,
        prefill_tps,
        decode_tps,
        opt_f32_json(state.itl_p50_ms),
        opt_f32_json(state.itl_p95_ms),
        state.generated_tokens,
        state.cancelled,
        cancel_outcome_json(state.cancel_outcome),
        state.cancel_assistant_tokens,
        state.context_exhausted,
        state.history_reset,
        recovery_json(state.recovery),
        json_escape(&state.effective_backend),
        state.workers,
        mem.kv_cache_bytes,
        mem.scratch_bytes,
        session_total,
        model.model.weight_bytes(),
        state.conversation.last_replay_tokens(),
        state.conversation.thinking_history() == ThinkingHistory::TemplateCompatible,
        state.placement_policy.prefill.name(),
        state.placement_policy.decode.name(),
        state.attach_report.prefill_mode.name(),
        state.attach_report.decode_mode.name(),
        attach_fallback_json(state.attach_report.fallback_reason),
        provenance,
    )
}

pub fn stats(handle: &SessionHandle) -> Result<String, String> {
    let state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    Ok(stats_json(&state, &handle.model))
}

pub fn reset(handle: &SessionHandle) -> Result<(), String> {
    let mut state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    state.conversation.reset();
    state.context.clear_history();
    // The saved session keeps the old memory's id and pages, so the next
    // conversation gets its own.
    renew(handle, &mut state);
    state.prefill_tokens = 0;
    state.prefill_ns = 0;
    state.decode_tokens = 0;
    state.decode_ns = 0;
    state.ttft_ns = 0;
    state.generated_tokens = 0;
    state.itl_p50_ms = None;
    state.itl_p95_ms = None;
    state.cancelled = false;
    state.cancel_outcome = None;
    state.cancel_assistant_tokens = 0;
    state.context_exhausted = false;
    state.history_reset = false;
    state.recovery = None;
    handle.cancel.store(false, Ordering::SeqCst);
    if let Ok(mut live) = handle.live.lock() {
        let mut inference = EMPTY_INFERENCE;
        inference.context_limit = state.context_len as u32;
        inference.active_workers = state.workers as u32;
        live.inference = inference;
        live.position = 0;
        live.cancel_outcome = None;
        live.cancel_assistant_tokens = 0;
        live.recovery = None;
        live.memory = session_memory_breakdown(&handle.model, state.conversation.session());
    }
    Ok(())
}

pub fn cancel(handle: &SessionHandle) {
    handle.cancel.store(true, Ordering::SeqCst);
}

/// Enables or disables Qwen3.5 thinking mode from the next turn on; ignored
/// for models without a reasoning mode (mirrors the TUI).
pub fn set_thinking(handle: &SessionHandle, enabled: bool) -> Result<(), String> {
    let mut state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    state.thinking = handle.model.qwen35 && enabled;
    Ok(())
}

/// Selects the Qwen3.5 history policy (Phase 20 D3) from the next turn on;
/// ignored for other models. `true` = TemplateCompatible.
pub fn set_template_history(handle: &SessionHandle, enabled: bool) -> Result<(), String> {
    let mut state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    if handle.model.qwen35 {
        state.conversation.set_thinking_history(if enabled {
            ThinkingHistory::TemplateCompatible
        } else {
            ThinkingHistory::RetainGenerated
        });
    }
    Ok(())
}

/// True when the TemplateCompatible history policy is active.
pub fn get_template_history(handle: &SessionHandle) -> Result<bool, String> {
    let state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    Ok(state.conversation.thinking_history() == ThinkingHistory::TemplateCompatible)
}

/// Records the committed Qwen3.5 turn rendered as the chat template would
/// (answer only), under both policies so a later switch has the whole chat.
fn record_template_turn(state: &mut SessionState, model: &ModelHandle, prompt: &str, answer: &str) {
    if !model.qwen35 {
        return;
    }
    let rendered = qwen35_history_turn_tokens(&model.tokenizer, prompt, answer);
    // Out of memory only drops the template copy; the KV state is intact and
    // the next TemplateCompatible turn replays what was recorded.
    let _ = state.conversation.record_template_turn(&rendered);
}

/// Current thinking flag for the next turn.
pub fn get_thinking(handle: &SessionHandle) -> Result<bool, String> {
    let state = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    Ok(state.thinking)
}

fn publish_live(
    handle: &SessionHandle,
    state: &SessionState,
    generated: usize,
    ttft_ns: u64,
    p50: Option<f32>,
    p95: Option<f32>,
) {
    let inference = build_inference_metrics(state, generated, ttft_ns, p50, p95);
    let (accelerator_ops, cpu_ops, fallback_ops, last_fallback_reason) =
        session_execution_provenance(state.conversation.session());
    if let Ok(mut live) = handle.live.lock() {
        live.position = inference.context_used;
        live.inference = inference;
        live.cancel_outcome = state.cancel_outcome;
        live.cancel_assistant_tokens = state.cancel_assistant_tokens;
        live.recovery = state.recovery;
        live.accelerator_ops = accelerator_ops;
        live.cpu_ops = cpu_ops;
        live.fallback_ops = fallback_ops;
        live.last_fallback_reason = last_fallback_reason;
    }
}

/// Builds one turn's prompt ids using the same formatting rules as the TUI
/// (Qwen3.5 ChatML + optional open think block, generic templates otherwise).
pub(crate) fn build_turn_tokens(
    tokenizer: &Tokenizer,
    qwen35: bool,
    template: ChatTemplate,
    add_bos: bool,
    prompt: &str,
    first_turn: bool,
    thinking: bool,
) -> Vec<u32> {
    if qwen35 {
        qwen35_turn_tokens(tokenizer, prompt, thinking)
    } else {
        user_turn_tokens(template, tokenizer, prompt, first_turn && add_bos)
    }
}

/// Streamed Qwen3.5 turn state: splits tokens into reasoning vs answer with
/// the shared [`ThinkSplit`] and reassembles UTF-8 text incrementally.
pub(crate) struct TurnStream<'a> {
    tokenizer: &'a Tokenizer,
    think_split: ThinkSplit,
    utf8: Utf8Stream,
    piece_buf: Vec<u8>,
    text: String,
    /// Visible answer text of the turn (Phase 20 D3 template history).
    answer: String,
}

impl<'a> TurnStream<'a> {
    pub(crate) fn new(tokenizer: &'a Tokenizer, thinking: bool) -> Self {
        Self {
            tokenizer,
            think_split: ThinkSplit::new(tokenizer, thinking),
            utf8: Utf8Stream::default(),
            piece_buf: Vec::new(),
            text: String::new(),
            answer: String::new(),
        }
    }

    pub(crate) fn push(&mut self, token: u32) -> (ThinkPart, &str) {
        let part = self.think_split.push(token);
        if part == ThinkPart::EndOfReasoning {
            self.text.clear();
            return (part, "");
        }
        self.piece_buf.clear();
        self.tokenizer.piece_bytes(token, &mut self.piece_buf);
        self.text.clear();
        let piece_buf = &self.piece_buf;
        let text = &mut self.text;
        let utf8 = &mut self.utf8;
        utf8.push(piece_buf, &mut |s| text.push_str(s));
        if part == ThinkPart::Answer {
            self.answer.push_str(&self.text);
        }
        (part, &self.text)
    }

    /// Answer text streamed so far (reasoning excluded).
    pub(crate) fn answer(&self) -> &str {
        &self.answer
    }

    /// Tokens that close a reasoning block cut short, or `None` when the
    /// answer has already started (mirrors the TUI's `prepare_commit`).
    pub(crate) fn close_tokens(&self) -> Option<Vec<u32>> {
        if self.think_split.in_reasoning() {
            Some(qwen35_close_reasoning_tokens(self.tokenizer))
        } else {
            None
        }
    }
}

fn close_reasoning_if_needed(state: &mut SessionState, stream: &TurnStream<'_>) {
    if let Some(close) = stream.close_tokens() {
        state.conversation.set_turn_close(&close);
    }
}

/// One greedy turn of at most `max_tokens`, for tests of the crate.
#[doc(hidden)]
pub fn generate_greedy(
    handle: &SessionHandle,
    prompt: &str,
    max_tokens: usize,
    tokens: &mut Vec<u32>,
) -> Result<(), String> {
    let params = GenerateParams {
        prompt: prompt.to_string(),
        max_tokens,
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 1,
        stop_at_eos: true,
    };
    generate(handle, params, &mut |token, _, _, _| {
        tokens.push(token);
        Ok(())
    })
    .map(|_| ())
}

/// Per-token stream callback: token id, decoded text, reasoning/answer part,
/// timing progress.
pub type TokenCallback<'a> =
    dyn FnMut(u32, &str, ThinkPart, &TokenProgress) -> Result<(), String> + 'a;

pub struct GenerateParams {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_at_eos: bool,
}

#[derive(Clone, Copy)]
pub struct TokenProgress {
    pub ttft_ns: u64,
    pub prefill_tokens: usize,
    pub prefill_ns: u64,
    pub decode_tokens: usize,
    pub decode_ns: u64,
    pub position: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TurnEnd {
    Done,
    Cancelled,
    ContextExhausted,
}

fn publish_final(
    handle: &SessionHandle,
    state: &mut SessionState,
    generated: usize,
    ttft_ns: u64,
    p50: Option<f32>,
    p95: Option<f32>,
    end: TurnEnd,
) {
    state.itl_p50_ms = p50;
    state.itl_p95_ms = p95;
    state.cancelled = end == TurnEnd::Cancelled;
    state.context_exhausted = end == TurnEnd::ContextExhausted;
    publish_live(handle, state, generated, ttft_ns, p50, p95);
}

/// Stops the current turn and records the shared `Conversation::cancel`
/// outcome so JNI/UI can present rollback vs committed-partial honestly.
fn finish_cancel(state: &mut SessionState) -> CancelOutcome {
    let outcome = state.conversation.cancel();
    state.cancel_outcome = Some(outcome);
    state.cancel_assistant_tokens = match outcome {
        CancelOutcome::CommittedPartial { assistant_tokens } => assistant_tokens,
        CancelOutcome::RolledBack => 0,
    };
    outcome
}

/// Runs one conversation turn through the shared `inference_core::Conversation`
/// (template-aware user turn formatting, KV reuse across turns, rollback to the
/// last committed boundary on prefill cancellation/exhaustion, and commit of the
/// visible partial assistant turn on decode cancellation, reported through
/// `cancel_outcome`/`cancel_assistant_tokens`).
pub fn generate(
    handle: &SessionHandle,
    params: GenerateParams,
    on_token: &mut TokenCallback<'_>,
) -> Result<String, String> {
    if params.prompt.is_empty() {
        return Err("empty prompt".to_string());
    }
    if !params.temperature.is_finite() || params.temperature < 0.0 {
        return Err(format!("invalid temperature: {}", params.temperature));
    }
    if params.top_p.is_nan() || params.top_p <= 0.0 {
        return Err(format!("invalid top_p: {}", params.top_p));
    }
    let mut guard = handle
        .state
        .lock()
        .map_err(|_| "session mutex poisoned".to_string())?;
    let state = &mut *guard;
    state.history_reset = false;
    state.recovery = None;
    let result = generate_locked(handle, state, params, on_token);
    // Consume the one-shot recovery outcome (and keep the legacy
    // history_dropped flag clear). `history_reset` is true only for Reset.
    let _ = state.conversation.take_history_dropped();
    state.recovery = state.conversation.take_recovery();
    state.history_reset = state.recovery == Some(Recovery::Reset);
    if state.history_reset {
        state.context.clear_history();
    }
    // A switch replays the transcript, so it has to be what the session holds.
    if !state.conversation.in_turn()
        && state.context.transcript.len() != state.conversation.position()
    {
        state.context.replayable = false;
    }
    if let Ok(mut live) = handle.live.lock() {
        live.recovery = state.recovery;
    }
    // Every successful path reports the final stats; recompute them so they
    // include `history_reset` and `recovery`.
    let answer = match result {
        Ok(_) => Ok(stats_json(state, &handle.model)),
        Err(e) => Err(e),
    };
    // The emptied conversation must not write over what was saved.
    if state.history_reset {
        renew(handle, state);
    }
    answer
}

fn generate_locked(
    handle: &SessionHandle,
    state: &mut SessionState,
    params: GenerateParams,
    on_token: &mut TokenCallback<'_>,
) -> Result<String, String> {
    handle.cancel.store(false, Ordering::SeqCst);
    if let Ok(mut live) = handle.live.lock() {
        live.cancel_outcome = None;
        live.cancel_assistant_tokens = 0;
    }
    let start_ns = state.clock.now_ns();

    let vocab = state.conversation.session().vocab_size();
    *state.conversation.sampler_mut() = Sampler::new(
        SamplerConfig {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            seed: params.seed,
        },
        vocab,
    );

    state.prefill_tokens = 0;
    state.prefill_ns = 0;
    state.decode_tokens = 0;
    state.decode_ns = 0;
    state.ttft_ns = 0;
    state.generated_tokens = 0;
    state.itl_p50_ms = None;
    state.itl_p95_ms = None;
    state.cancelled = false;
    state.cancel_outcome = None;
    state.cancel_assistant_tokens = 0;
    state.context_exhausted = false;

    let first_turn = state.conversation.boundary() == 0;
    // Recalled records become part of the user's own turn, never system text.
    let text = state
        .context
        .turn_text(&params.prompt, &handle.model.tokenizer, state.context_len);
    let turn_thinking = handle.model.qwen35 && state.thinking;
    let ids = build_turn_tokens(
        &handle.model.tokenizer,
        handle.model.qwen35,
        handle.model.chat_template,
        handle.model.tokenizer.add_bos,
        &text,
        first_turn,
        turn_thinking,
    );
    if ids.is_empty() {
        return Err("prompt produced no tokens".to_string());
    }
    let template = if state.conversation.thinking_history() == ThinkingHistory::TemplateCompatible {
        state.conversation.template_history().to_vec()
    } else {
        Vec::new()
    };
    if let Err(e) = state.conversation.begin_user_turn(&ids) {
        return Err(format!("begin turn error: {e:?}"));
    }
    // The session was emptied and the rendered history goes in first.
    if state.conversation.last_replay_tokens() > 0 {
        state.context.transcript = template;
        state.context.replayable = true;
    }
    let mut sampled: Vec<u32> = Vec::new();

    // Prefill in bounded chunks, checking cancellation between chunks.
    let mut prefilled_total = 0usize;
    let mut prefill_error: Option<InferenceError> = None;
    while state.conversation.has_pending_prefill() {
        if handle.cancel.load(Ordering::SeqCst) {
            break;
        }
        match state.conversation.prefill_step(state.prefill_chunk) {
            Ok(0) => break,
            Ok(n) => prefilled_total += n,
            Err(e) => {
                prefill_error = Some(e);
                break;
            }
        }
    }
    let prefill_ns = state.clock.now_ns().saturating_sub(start_ns);
    state.prefill_ns = prefill_ns;
    state.prefill_tokens = prefilled_total;

    if let Some(e) = prefill_error {
        match e {
            InferenceError::ContextExhausted => {
                // Conversation::prefill_step already rolled back the turn.
                state.prefill_tokens = prefilled_total;
                publish_final(handle, state, 0, 0, None, None, TurnEnd::ContextExhausted);
                return Ok(stats_json(state, &handle.model));
            }
            InferenceError::Cancelled => {
                finish_cancel(state);
                publish_final(handle, state, 0, 0, None, None, TurnEnd::Cancelled);
                return Ok(stats_json(state, &handle.model));
            }
            other => {
                state.conversation.discard_turn();
                publish_live(handle, state, 0, 0, None, None);
                return Err(format!("prefill error: {other:?}"));
            }
        }
    }
    if handle.cancel.load(Ordering::SeqCst) {
        finish_cancel(state);
        state.prefill_tokens = prefilled_total;
        publish_final(handle, state, 0, 0, None, None, TurnEnd::Cancelled);
        return Ok(stats_json(state, &handle.model));
    }
    state.prefill_tokens = ids.len();

    let mut generated = 0usize;
    let mut cancelled = false;
    let mut context_exhausted = false;
    let mut decode_tokens = 0usize;
    let mut decode_ns = 0u64;
    let mut ttft_ns = 0u64;
    let mut last_token_ns: Option<u64> = None;
    let mut itl_samples: Vec<f32> = Vec::new();
    let mut itl_p50_ms: Option<f32> = None;
    let mut itl_p95_ms: Option<f32> = None;
    let mut turn_stream = TurnStream::new(&handle.model.tokenizer, turn_thinking);

    if params.max_tokens == 0 {
        close_reasoning_if_needed(state, &turn_stream);
        let tail = state.conversation.commit_tail();
        match state.conversation.finish_turn() {
            Ok(()) => {
                state
                    .context
                    .commit(&ids, &sampled, &tail, &params.prompt, "");
                record_template_turn(state, &handle.model, &params.prompt, "")
            }
            Err(InferenceError::ContextExhausted) => context_exhausted = true,
            Err(e) => {
                state.conversation.discard_turn();
                state.decode_tokens = decode_tokens;
                state.decode_ns = decode_ns;
                state.ttft_ns = ttft_ns;
                state.generated_tokens = generated;
                publish_live(handle, state, generated, ttft_ns, None, None);
                return Err(format!("finish turn error: {e:?}"));
            }
        }
    } else {
        let mut step = 0usize;
        while step < params.max_tokens {
            if handle.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let d0 = state.clock.now_ns();
            let res = state.conversation.decode_step();
            let dn = state.clock.now_ns().saturating_sub(d0);
            let token = match res {
                Ok(t) => t,
                Err(InferenceError::ContextExhausted) => {
                    // Conversation::decode_step already rolled back the turn.
                    context_exhausted = true;
                    break;
                }
                Err(InferenceError::Cancelled) => {
                    close_reasoning_if_needed(state, &turn_stream);
                    let tail = state.conversation.commit_tail();
                    if matches!(finish_cancel(state), CancelOutcome::CommittedPartial { .. }) {
                        let answer = turn_stream.answer();
                        state
                            .context
                            .commit(&ids, &sampled, &tail, &params.prompt, answer);
                        record_template_turn(
                            state,
                            &handle.model,
                            &params.prompt,
                            turn_stream.answer(),
                        );
                    }
                    cancelled = true;
                    break;
                }
                Err(e) => {
                    state.conversation.discard_turn();
                    state.decode_tokens = decode_tokens;
                    state.decode_ns = decode_ns;
                    state.ttft_ns = ttft_ns;
                    state.generated_tokens = generated;
                    publish_live(handle, state, generated, ttft_ns, itl_p50_ms, itl_p95_ms);
                    return Err(format!("decode error: {e:?}"));
                }
            };
            sampled.push(token);
            if ttft_ns == 0 {
                ttft_ns = state.clock.now_ns().saturating_sub(start_ns);
                state.ttft_ns = ttft_ns;
            }
            if step > 0 {
                decode_ns = decode_ns.saturating_add(dn);
                decode_tokens += 1;
                state.decode_tokens = decode_tokens;
                state.decode_ns = decode_ns;
            }
            if params.stop_at_eos
                && (Some(token) == handle.model.tokenizer.eos
                    || (handle.model.qwen35
                        && qwen35_is_stop_token(&handle.model.tokenizer, token)))
            {
                // Leave the sampled EOS in Conversation.last_sampled so
                // finish_turn commits it and the template's end-of-turn token.
                break;
            }
            // Emit the token before honouring a cancellation that arrived
            // while decode_step was running: Conversation::cancel commits the
            // last sampled token into KV, so UI text and committed assistant
            // tokens must include it (H14-1 parity).
            generated += 1;
            let token_ns = state.clock.now_ns();
            if let Some(prev) = last_token_ns {
                itl_samples.push(token_ns.saturating_sub(prev) as f32 / 1.0e6);
                let (p50, p95) = itl_percentiles(&itl_samples);
                itl_p50_ms = p50;
                itl_p95_ms = p95;
            }
            last_token_ns = Some(token_ns);
            let (part, piece_text) = turn_stream.push(token);
            state.generated_tokens = generated;
            state.itl_p50_ms = itl_p50_ms;
            state.itl_p95_ms = itl_p95_ms;
            let progress = TokenProgress {
                ttft_ns,
                prefill_tokens: state.prefill_tokens,
                prefill_ns,
                decode_tokens,
                decode_ns,
                position: state.conversation.position(),
            };
            publish_live(handle, state, generated, ttft_ns, itl_p50_ms, itl_p95_ms);
            if let Err(e) = on_token(token, piece_text, part, &progress) {
                state.conversation.discard_turn();
                state.ttft_ns = ttft_ns;
                publish_live(handle, state, generated, ttft_ns, itl_p50_ms, itl_p95_ms);
                return Err(e);
            }
            step += 1;
            if handle.cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
        }
    }

    state.decode_tokens = decode_tokens;
    state.decode_ns = decode_ns;
    state.ttft_ns = ttft_ns;
    state.generated_tokens = generated;
    if cancelled && state.cancel_outcome.is_none() {
        close_reasoning_if_needed(state, &turn_stream);
        let tail = state.conversation.commit_tail();
        if matches!(finish_cancel(state), CancelOutcome::CommittedPartial { .. }) {
            let answer = turn_stream.answer();
            state
                .context
                .commit(&ids, &sampled, &tail, &params.prompt, answer);
            record_template_turn(state, &handle.model, &params.prompt, turn_stream.answer());
        }
    }
    if cancelled {
        publish_final(
            handle,
            state,
            generated,
            ttft_ns,
            itl_p50_ms,
            itl_p95_ms,
            TurnEnd::Cancelled,
        );
        return Ok(stats_json(state, &handle.model));
    }
    if context_exhausted {
        // Conversation already rolled back to the last committed boundary.
        publish_final(
            handle,
            state,
            generated,
            ttft_ns,
            itl_p50_ms,
            itl_p95_ms,
            TurnEnd::ContextExhausted,
        );
        return Ok(stats_json(state, &handle.model));
    }

    if params.max_tokens > 0 {
        close_reasoning_if_needed(state, &turn_stream);
        let tail = state.conversation.commit_tail();
        match state.conversation.finish_turn() {
            Ok(()) => {
                let answer = turn_stream.answer();
                state
                    .context
                    .commit(&ids, &sampled, &tail, &params.prompt, answer);
                record_template_turn(state, &handle.model, &params.prompt, turn_stream.answer())
            }
            Err(InferenceError::ContextExhausted) => context_exhausted = true,
            Err(e) => {
                state.conversation.discard_turn();
                publish_live(handle, state, generated, ttft_ns, itl_p50_ms, itl_p95_ms);
                return Err(format!("finish turn error: {e:?}"));
            }
        }
    }
    publish_final(
        handle,
        state,
        generated,
        ttft_ns,
        itl_p50_ms,
        itl_p95_ms,
        if context_exhausted {
            TurnEnd::ContextExhausted
        } else {
            TurnEnd::Done
        },
    );
    Ok(stats_json(state, &handle.model))
}

#[cfg(test)]
mod thinking_tests {
    use super::*;

    /// Real Qwen3.5 tokenizer, or `None` when the model is not checked out
    /// (models/ is not in git).
    fn qwen_tokenizer() -> Option<Tokenizer> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/qwen3.5-0.8b-q4_0.gguf"
        );
        let bytes = std::fs::read(path).ok()?;
        let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse qwen gguf");
        Some(Tokenizer::from_gguf(&gguf).expect("qwen tokenizer"))
    }

    fn text_ids(tok: &Tokenizer, s: &str) -> Vec<u32> {
        let mut out = Vec::new();
        tok.encode(s, false, 4096, &mut out).expect("encode");
        out
    }

    #[test]
    fn turn_tokens_follow_thinking_flag() {
        let Some(tok) = qwen_tokenizer() else {
            eprintln!("skip: qwen3.5 model missing");
            return;
        };
        let on = build_turn_tokens(&tok, true, ChatTemplate::ChatMl, false, "hi", true, true);
        let off = build_turn_tokens(&tok, true, ChatTemplate::ChatMl, false, "hi", true, false);
        assert_eq!(on, qwen35_turn_tokens(&tok, "hi", true));
        assert_eq!(off, qwen35_turn_tokens(&tok, "hi", false));
        assert!(off.ends_with(&text_ids(&tok, "<think>\n\n</think>\n\n")));
        assert!(on.ends_with(&text_ids(&tok, "<think>\n")));
    }

    #[test]
    fn stream_splits_reasoning_and_answer() {
        let Some(tok) = qwen_tokenizer() else {
            eprintln!("skip: qwen3.5 model missing");
            return;
        };
        let end = tok.token_id("</think>").expect("</think> token");
        let reasoning = text_ids(&tok, "Let me think");
        let answer = text_ids(&tok, "Hello");

        let mut s = TurnStream::new(&tok, true);
        assert!(
            s.close_tokens().is_some(),
            "open reasoning must be closable"
        );
        let mut thought = String::new();
        for &t in &reasoning {
            let (part, text) = s.push(t);
            assert_eq!(part, ThinkPart::Reasoning);
            thought.push_str(text);
        }
        assert_eq!(thought, "Let me think");
        assert_eq!(s.push(end), (ThinkPart::EndOfReasoning, ""));
        assert!(s.close_tokens().is_none(), "answer phase needs no close");
        let mut said = String::new();
        for &t in &answer {
            let (part, text) = s.push(t);
            assert_eq!(part, ThinkPart::Answer);
            said.push_str(text);
        }
        assert_eq!(said, "Hello");

        let mut plain = TurnStream::new(&tok, false);
        assert!(plain.close_tokens().is_none());
        assert_eq!(plain.push(answer[0]).0, ThinkPart::Answer);
    }
}

#[cfg(test)]
mod repack_tests {
    use super::*;

    #[test]
    fn open_model_repacks_q4_0_on_dotprod_hosts() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/smollm2-135m-q4_0.gguf"
        );
        if !Path::new(path).exists() {
            eprintln!("skip: smollm2 q4_0 model missing");
            return;
        }
        let m = open_model(path).expect("open q4_0 model");
        assert_eq!(m.q4_repack_ns.is_some(), detect_cpu_features().dotprod);
        assert_eq!(m.repack_ns.is_some(), detect_cpu_features().dotprod);
        assert!(m.q8_repack_ns.is_none());
        let json = model_info_json(&m);
        assert!(json.contains(&format!("\"repacked\":{}", m.repack_ns.is_some())));
    }

    #[test]
    fn open_model_repacks_q8_0_on_dotprod_hosts() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/smollm2-135m-q8_0.gguf"
        );
        if !Path::new(path).exists() {
            eprintln!("skip: smollm2 q8_0 model missing");
            return;
        }
        let dotprod = detect_cpu_features().dotprod;
        let m = open_model(path).expect("open q8_0 model");
        assert_eq!(m.repack_ns.is_some(), dotprod);
        assert_eq!(m.q8_repack_ns.is_some(), dotprod);
        assert_eq!(model_uses_q8_0x4(&m.model), dotprod);
        let json = model_info_json(&m);
        assert!(json.contains(&format!("\"repacked\":{dotprod}")));
        assert!(json.contains(&format!("\"q8_repacked\":{dotprod}")));
    }

    #[test]
    fn open_model_for_ounpu_keeps_q8_plain() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/smollm2-135m-q8_0.gguf"
        );
        if !Path::new(path).exists() {
            eprintln!("skip: smollm2 q8_0 model missing");
            return;
        }
        let m = open_model_for_backend(path, "ounpu").expect("open q8_0 for ounpu");
        assert!(m.q4_repack_ns.is_none());
        assert!(m.q8_repack_ns.is_none());
        assert!(!model_uses_q8_0x4(&m.model));
        let json = model_info_json(&m);
        assert!(json.contains("\"q8_repacked\":false"));
    }

    #[test]
    fn ounpu_refuses_q8_0x4_repacked_model() {
        if !detect_cpu_features().dotprod {
            eprintln!("skip: host has no DotProd");
            return;
        }
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/smollm2-135m-q8_0.gguf"
        );
        if !Path::new(path).exists() {
            eprintln!("skip: smollm2 q8_0 model missing");
            return;
        }
        let m = Arc::new(open_model(path).expect("open q8_0 model"));
        assert!(model_uses_q8_0x4(&m.model));
        match create_session(m, 64, 1, "ounpu") {
            Ok(_) => panic!("ounpu must refuse a Q8_0x4-repacked model"),
            Err(err) => assert!(err.contains("plain Q8_0"), "unexpected error: {err}"),
        }
    }
}

#[cfg(test)]
mod template_history_tests {
    use super::*;

    fn params(prompt: &str) -> GenerateParams {
        GenerateParams {
            prompt: prompt.to_string(),
            max_tokens: 6,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 1,
            stop_at_eos: true,
        }
    }

    fn stat(json: &str, key: &str) -> String {
        let at = json.find(&format!("\"{key}\":")).expect(key) + key.len() + 3;
        json[at..].split([',', '}']).next().unwrap().to_string()
    }

    /// Phase 20 D3: the second TemplateCompatible turn replays the
    /// answer-only rendering of the first; RetainGenerated never replays.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "real-model test: run with --release")]
    fn template_history_replays_answer_only_turns() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/qwen3.5-0.8b-q4_0.gguf"
        );
        if !std::path::Path::new(path).exists() {
            eprintln!("skip: qwen3.5 model missing");
            return;
        }
        let model = Arc::new(open_model(path).expect("open qwen3.5"));
        for template in [false, true] {
            let session = create_session(model.clone(), 256, 1, "aarch64").unwrap();
            set_template_history(&session, template).unwrap();
            assert_eq!(get_template_history(&session).unwrap(), template);
            let mut answer = String::new();
            generate(&session, params("Hi"), &mut |_, text, part, _| {
                if part == ThinkPart::Answer {
                    answer.push_str(text);
                }
                Ok(())
            })
            .unwrap();
            let rendered = qwen35_history_turn_tokens(&model.tokenizer, "Hi", &answer);
            let json =
                generate(&session, params("Name a colour."), &mut |_, _, _, _| Ok(())).unwrap();
            let expected = if template { rendered.len() } else { 0 };
            assert_eq!(stat(&json, "replay_tokens"), expected.to_string(), "{json}");
            assert_eq!(stat(&json, "template_history"), template.to_string());
        }
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    use std::sync::atomic::Ordering;

    fn qwen_model() -> Option<Arc<ModelHandle>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/qwen3.5-0.8b-q4_0.gguf"
        );
        if !std::path::Path::new(path).exists() {
            eprintln!("skip: qwen3.5 model missing");
            return None;
        }
        Some(Arc::new(open_model(path).expect("open qwen3.5")))
    }

    fn params(prompt: &str, max_tokens: usize) -> GenerateParams {
        GenerateParams {
            prompt: prompt.to_string(),
            max_tokens,
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 1,
            stop_at_eos: true,
        }
    }

    fn stat(json: &str, key: &str) -> String {
        let at = json.find(&format!("\"{key}\":")).expect(key) + key.len() + 3;
        json[at..].split([',', '}']).next().unwrap().to_string()
    }

    /// Android stats/live JSON recovery field: null on a normal turn,
    /// "recovered" for a checkpoint rollback/cancel, "reset" only when the
    /// conversation really had to drop history (and `history_reset` mirrors
    /// only that Reset case).
    #[test]
    #[cfg_attr(debug_assertions, ignore = "real-model test: run with --release")]
    fn recovery_field_reports_recovered_and_reset() {
        let Some(model) = qwen_model() else {
            return;
        };
        // Default checkpoint admitted for Qwen3.5.
        let session = create_session(model.clone(), 256, 2, "aarch64").unwrap();
        assert!(session.state.lock().unwrap().conversation.has_checkpoint());
        let json = generate(&session, params("Hi", 2), &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "recovery"), "null");
        assert_eq!(stat(&json, "history_reset"), "false");
        assert_eq!(stat(&json, "cancel_outcome"), "null");
        let committed_len = session.state.lock().unwrap().conversation.position();
        assert!(committed_len > 0);

        // Cancel during decode (deterministically via the token callback):
        // partial visible turn committed, recovery reported as recovered.
        let session_ref: &SessionHandle = &session;
        let json = generate(&session, params("The little boy", 64), &mut |_, _, _, _| {
            session_ref.cancel.store(true, Ordering::SeqCst);
            Ok(())
        })
        .unwrap();
        assert_eq!(stat(&json, "cancelled"), "true");
        assert_eq!(stat(&json, "cancel_outcome"), "\"committed_partial\"");
        assert_eq!(stat(&json, "recovery"), "\"recovered\"");
        assert_eq!(stat(&json, "history_reset"), "false");
        let live = session_metrics_json(Some(&session));
        assert!(live.contains("\"recovery\":\"recovered\""), "{live}");
        let after_partial = session.state.lock().unwrap().conversation.position();
        assert!(after_partial > committed_len);

        // Prefill context exhaustion rolls back to the committed boundary with
        // the checkpoint: history kept, recovery "recovered", no reset.
        let huge = "hi ".repeat(500);
        let json = generate(&session, params(&huge, 2), &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "context_exhausted"), "true");
        assert_eq!(stat(&json, "recovery"), "\"recovered\"");
        assert_eq!(stat(&json, "history_reset"), "false");
        assert_eq!(stat(&json, "position"), after_partial.to_string(), "{json}");
        let live = session_metrics_json(Some(&session));
        assert!(live.contains("\"recovery\":\"recovered\""), "{live}");

        // Refuse the checkpoint: a prefill that does not fit before any
        // token is applied still leaves the committed boundary intact, so no
        // history is dropped (recovered, not reset).
        let refused_session = create_session(model.clone(), 256, 1, "aarch64").unwrap();
        let admission = refused_session
            .state
            .lock()
            .unwrap()
            .conversation
            .enable_checkpoint(Some(0), None);
        assert!(matches!(
            admission,
            inference_core::checkpoint::CheckpointAdmission::Refused { .. }
        ));
        assert!(!refused_session
            .state
            .lock()
            .unwrap()
            .conversation
            .has_checkpoint());
        let json = generate(&refused_session, params("Hi", 1), &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "recovery"), "null");
        assert_eq!(stat(&json, "history_reset"), "false");
        let first_pos = refused_session
            .state
            .lock()
            .unwrap()
            .conversation
            .position();
        let json = generate(&refused_session, params(&huge, 2), &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "context_exhausted"), "true");
        assert_eq!(stat(&json, "recovery"), "\"recovered\"");
        assert_eq!(stat(&json, "history_reset"), "false");
        assert_eq!(stat(&json, "position"), first_pos.to_string());

        // Refused checkpoint + a turn that did advance the state (prefill
        // fills the context exactly, then decode cannot feed the token) must
        // fall back to the old reset behaviour and report Reset/history_reset.
        let prompt = "talk";
        let p = build_turn_tokens(
            &model.tokenizer,
            true,
            model.chat_template,
            false,
            prompt,
            false,
            false,
        )
        .len();
        let reset_session = create_session(model, first_pos + p, 1, "aarch64").unwrap();
        reset_session
            .state
            .lock()
            .unwrap()
            .conversation
            .enable_checkpoint(Some(0), None);
        let json = generate(&reset_session, params("Hi", 1), &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "position"), first_pos.to_string());
        let mut no_stop = params(prompt, 4);
        no_stop.stop_at_eos = false;
        let json = generate(&reset_session, no_stop, &mut |_, _, _, _| Ok(())).unwrap();
        assert_eq!(stat(&json, "context_exhausted"), "true");
        assert_eq!(stat(&json, "recovery"), "\"reset\"");
        assert_eq!(stat(&json, "history_reset"), "true");
        assert_eq!(stat(&json, "position"), "0");
        let live = session_metrics_json(Some(&reset_session));
        assert!(live.contains("\"recovery\":\"reset\""), "{live}");
        reset(&reset_session).unwrap();
        let json = stats(&reset_session).unwrap();
        assert_eq!(stat(&json, "recovery"), "null");
        assert_eq!(stat(&json, "history_reset"), "false");
        let live = session_metrics_json(Some(&reset_session));
        assert!(live.contains("\"recovery\":null"), "{live}");
    }
}

#[cfg(test)]
mod placement_attach_tests {
    use super::*;

    #[test]
    fn default_placement_policy_is_cpu_only_and_explicit_opt_in_is_attached() {
        let default = PlacementPolicy::default();
        assert_eq!(default.prefill, PlacementMode::CpuOnly);
        assert_eq!(default.decode, PlacementMode::CpuOnly);
        assert_eq!(default_placement_for_backend(BackendKind::Scalar), default);
        assert_eq!(default_placement_for_backend(BackendKind::Aarch64), default);
        let explicit = default_placement_for_backend(BackendKind::Ounpu);
        assert_eq!(explicit.prefill, PlacementMode::ExplicitAttached);
        assert_eq!(explicit.decode, PlacementMode::ExplicitAttached);
        assert_eq!(explicit.prefill.name(), "explicit-attached");
    }

    #[test]
    fn engine_memory_reservation_hook_charges_and_releases_backend_buffers_ledger() {
        let mut memory = EngineBackendMemory::new(Some(10), None);
        assert!(memory.admit_and_charge(6));
        assert_eq!(memory.charged, 6);
        assert_eq!(
            memory
                .ledger
                .category(telemetry::memory::MemCategory::BackendBuffers),
            6
        );
        // 6 charged of a 10-byte budget: a 5-byte reservation is refused with
        // no accounting change, and a different class breakdown total still
        // matches the ledger.
        assert!(!memory.admit_and_charge(5));
        assert_eq!(memory.charged, 6);
        assert_eq!(
            memory
                .ledger
                .category(telemetry::memory::MemCategory::BackendBuffers),
            6
        );
        memory.release(2);
        assert_eq!(memory.charged, 4);
        assert_eq!(
            memory
                .ledger
                .category(telemetry::memory::MemCategory::BackendBuffers),
            4
        );
        memory.release(99);
        assert_eq!(memory.charged, 0);
        assert_eq!(
            memory
                .ledger
                .category(telemetry::memory::MemCategory::BackendBuffers),
            0
        );

        let mut unlimited = EngineBackendMemory::default();
        assert!(unlimited.ledger.admit(u64::MAX));
    }

    #[test]
    fn attach_fallback_json_is_visible_or_null() {
        assert_eq!(attach_fallback_json(None), "null");
        assert_eq!(
            attach_fallback_json(Some(AcceleratorAttachFallback::PagedRegionsUnsupported(
                "paged unsupported"
            ))),
            "\"paged-regions-unsupported: paged unsupported\""
        );
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    fn model_or_skip() -> Option<Arc<ModelHandle>> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/qwen3.5-0.8b-q4_0.gguf"
        );
        if !std::path::Path::new(path).exists() {
            eprintln!("skip: qwen3.5 model missing");
            return None;
        }
        Some(Arc::new(open_model(path).expect("open qwen3.5")))
    }

    #[test]
    fn session_admission_refusal_reports_plan_total_and_largest_free_block() {
        let Some(model) = model_or_skip() else {
            return;
        };
        let err = match create_session_with_limits(model.clone(), 64, 1, "scalar", None, Some(0)) {
            Ok(_) => panic!("expected admission refusal"),
            Err(e) => e,
        };
        assert!(err.contains("session admission refused"), "{err}");
        assert!(err.contains("plan total "), "{err}");
        assert!(err.contains("largest free block is 0 bytes"), "{err}");
        let refusal =
            match create_session_with_limits(model.clone(), 64, 1, "scalar", Some(0), None) {
                Ok(_) => panic!("expected budget refusal"),
                Err(e) => e,
            };
        assert!(refusal.contains("budget headroom"), "{refusal}");
    }

    #[test]
    fn live_memory_breakdown_carries_populated_ledger() {
        let Some(model) = model_or_skip() else {
            return;
        };
        let session = create_session(model.clone(), 64, 1, "aarch64").unwrap();
        let live = session.live.lock().unwrap();
        let ledger = live.memory.ledger.expect("ledger populated");
        assert_eq!(
            ledger.category(telemetry::memory::MemCategory::Weights),
            model.ledger_bytes[inference_core::memory::WEIGHTS]
        );
        assert_eq!(
            ledger.category(telemetry::memory::MemCategory::Tokenizer),
            model.ledger_bytes[inference_core::memory::TOKENIZER]
        );
        let mut expected = model.ledger_bytes;
        let state = session.state.lock().unwrap();
        inference_core::memory::fill_session_memory(state.conversation.session(), &mut expected);
        for (i, category) in telemetry::memory::MemCategory::ALL.into_iter().enumerate() {
            assert_eq!(
                ledger.category(category),
                expected[i],
                "{}",
                category.name()
            );
        }
    }

    #[test]
    fn placement_policy_default_reports_cpu_only_modes_in_session_stats() {
        let Some(model) = model_or_skip() else {
            return;
        };
        let session = create_session_with_placement_policy(
            model.clone(),
            64,
            1,
            "aarch64",
            PlacementPolicy::default(),
        )
        .unwrap();
        let state = session.state.lock().unwrap();
        assert_eq!(state.placement_policy, PlacementPolicy::default());
        assert_eq!(state.attach_report.prefill_mode, PlacementMode::CpuOnly);
        assert_eq!(state.attach_report.decode_mode, PlacementMode::CpuOnly);
        let json = stats_json(&state, &session.model);
        assert!(
            json.contains("\"policy_prefill_mode\":\"cpu-only\""),
            "{json}"
        );
        assert!(
            json.contains("\"policy_decode_mode\":\"cpu-only\""),
            "{json}"
        );
        assert!(json.contains("\"prefill_mode\":\"cpu-only\""), "{json}");
        assert!(json.contains("\"decode_mode\":\"cpu-only\""), "{json}");
        assert!(json.contains("\"attach_fallback\":null"), "{json}");
        drop(state);
        let live = session_metrics_json(Some(&session));
        assert!(live.contains("\"prefill_mode\":\"cpu-only\""), "{live}");
        assert!(live.contains("\"decode_mode\":\"cpu-only\""), "{live}");
    }
}

#[cfg(test)]
mod provenance_tests {
    use super::*;
    use mock_accel::{MockAccel, MockConfig, MockFailure, MockI8Capabilities};

    fn json_value<'a>(json: &'a str, key: &str) -> &'a str {
        let needle = format!("\"{key}\":");
        let start = json
            .find(&needle)
            .unwrap_or_else(|| panic!("missing key {key} in {json}"))
            + needle.len();
        let bytes = json.as_bytes();
        match bytes[start] {
            b'{' | b'[' => {
                let mut depth = 0usize;
                let mut in_string = false;
                let mut escaped = false;
                for (i, &byte) in bytes[start..].iter().enumerate() {
                    if in_string {
                        if escaped {
                            escaped = false;
                        } else if byte == b'\\' {
                            escaped = true;
                        } else if byte == b'"' {
                            in_string = false;
                        }
                        continue;
                    }
                    match byte {
                        b'"' => in_string = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return &json[start..start + i + 1];
                            }
                        }
                        _ => {}
                    }
                }
                panic!("unterminated JSON value for {key}");
            }
            _ => {
                let end = bytes[start..]
                    .iter()
                    .position(|&b| b == b',' || b == b'}')
                    .expect("terminated JSON value");
                &json[start..start + end]
            }
        }
    }

    fn model_path(name: &str) -> String {
        format!("{}/../../models/{name}", env!("CARGO_MANIFEST_DIR"))
    }

    fn q8_accelerator_config(fallback: FallbackPolicy) -> AcceleratorConfig {
        AcceleratorConfig {
            allow_f32_matmul: false,
            allow_q8_0_f32_matmul: true,
            allow_numeric_change: true,
            allow_tq1_q8_k: false,
            fallback,
            max_wait_ticks: 60_000,
            device_buffer_alignment: Alignment::F32,
            in_flight_capacity: 1,
        }
    }

    #[test]
    fn standard_session_json_keeps_existing_values_and_adds_null_provenance() {
        let path = model_path("stories260K-f32.gguf");
        if !Path::new(&path).exists() {
            eprintln!("skip: stories260K-f32 model missing");
            return;
        }
        let model = Arc::new(open_model(&path).expect("open model"));
        let session = create_session(model, 64, 1, "aarch64").unwrap();
        let expected_backend = BackendImpl::new(BackendKind::Aarch64)
            .as_backend()
            .name()
            .to_string();
        let stats = stats(&session).unwrap();
        let metrics = session_metrics_json(Some(&session));
        let expected_provenance = format!(
            "{{\"requested_backend\":\"aarch64\",\"effective_backend\":\"{expected_backend}\",\"accelerator_device_class\":null,\"accelerator_ops\":0,\"cpu_ops\":0,\"fallback_ops\":0,\"last_fallback_reason\":null}}"
        );
        for json in [&stats, &metrics] {
            assert_eq!(
                json_value(json, "backend"),
                format!("\"{expected_backend}\"")
            );
            assert_eq!(json_value(json, "attach_fallback"), "null");
            assert_eq!(
                json_value(json, "execution_provenance"),
                expected_provenance
            );
        }
        // A null handle in nativeMetrics still carries the same object shape.
        let inactive = session_metrics_json(None);
        assert_eq!(json_value(&inactive, "backend"), "\"\"");
        assert_eq!(
            json_value(&inactive, "execution_provenance"),
            "{\"requested_backend\":null,\"effective_backend\":null,\"accelerator_device_class\":null,\"accelerator_ops\":0,\"cpu_ops\":0,\"fallback_ops\":0,\"last_fallback_reason\":null}"
        );
    }

    #[test]
    fn ounpu_cpu_session_reports_ounpu_cpu_and_matching_op_counts() {
        let path = model_path("stories260K-q8_0.gguf");
        if !Path::new(&path).exists() {
            eprintln!("skip: stories260K-q8_0 model missing");
            return;
        }
        let model = Arc::new(open_model_for_backend(&path, "ounpu").expect("open q8 model"));
        let mock_config = MockConfig {
            capabilities: MockI8Capabilities {
                q8_0_f32_activation: true,
                ..MockI8Capabilities::default()
            },
            device_class: DeviceClass::Cpu,
            ..MockConfig::default()
        };
        set_test_accelerator(
            move || {
                Ok(Box::new(MockAccel::new(mock_config.clone()))
                    as Box<dyn AcceleratorBackend + Send>)
            },
            q8_accelerator_config(FallbackPolicy::DISABLED),
        );
        let session = create_session(model, 64, 1, "ounpu").unwrap();
        generate(
            &session,
            GenerateParams {
                prompt: "hi".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                seed: 1,
                stop_at_eos: true,
            },
            &mut |_, _, _, _| Ok(()),
        )
        .expect("generate on ounpu cpu mock");
        let (accelerator_ops, cpu_ops, fallback_ops, last_fallback) = {
            let state = session.state.lock().unwrap();
            let (accelerator_ops, cpu_ops, fallback_ops, last_fallback) =
                session_execution_provenance(state.conversation.session());
            assert_eq!(state.effective_backend, "ounpu");
            assert_eq!(state.accelerator_device_class, Some(DeviceClass::Cpu));
            (accelerator_ops, cpu_ops, fallback_ops, last_fallback)
        };
        assert!(accelerator_ops > 0, "expected accelerator-placed ops");
        assert_eq!(fallback_ops, 0);
        assert!(cpu_ops > 0, "planned CPU nodes are not fallbacks");
        assert!(last_fallback.is_none());
        let stats = stats(&session).unwrap();
        let metrics = session_metrics_json(Some(&session));
        let expected = format!(
            "{{\"requested_backend\":\"ounpu\",\"effective_backend\":\"ounpu\",\"accelerator_device_class\":\"cpu\",\"accelerator_ops\":{accelerator_ops},\"cpu_ops\":{cpu_ops},\"fallback_ops\":{fallback_ops},\"last_fallback_reason\":null}}"
        );
        for json in [&stats, &metrics] {
            assert_eq!(json_value(json, "backend"), "\"ounpu\"");
            assert_eq!(json_value(json, "execution_provenance"), expected);
        }
    }

    #[test]
    fn accelerator_fallback_reports_typed_reason_and_nonzero_cpu_count() {
        let path = model_path("stories260K-f32.gguf");
        if !Path::new(&path).exists() {
            eprintln!("skip: stories260K-f32 model missing");
            return;
        }
        let model = Arc::new(open_model(&path).expect("open model"));
        let mock_config = MockConfig {
            fail_at_call: Some(1),
            failure: MockFailure::Device,
            device_class: DeviceClass::Cpu,
            ..MockConfig::default()
        };
        set_test_accelerator(
            move || {
                Ok(Box::new(MockAccel::new(mock_config.clone()))
                    as Box<dyn AcceleratorBackend + Send>)
            },
            AcceleratorConfig {
                allow_f32_matmul: true,
                allow_q8_0_f32_matmul: false,
                allow_numeric_change: true,
                allow_tq1_q8_k: false,
                fallback: FallbackPolicy::PER_OP_EXACT,
                max_wait_ticks: 60_000,
                device_buffer_alignment: Alignment::F32,
                in_flight_capacity: 1,
            },
        );
        let session = create_session(model, 64, 1, "ounpu").unwrap();
        generate(
            &session,
            GenerateParams {
                prompt: "hi".to_string(),
                max_tokens: 1,
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                seed: 1,
                stop_at_eos: true,
            },
            &mut |_, _, _, _| Ok(()),
        )
        .expect("generate with accelerator fallback");
        let (accelerator_ops, cpu_ops, fallback_ops, last_fallback) = {
            let state = session.state.lock().unwrap();
            session_execution_provenance(state.conversation.session())
        };
        assert_eq!(last_fallback, Some(FallbackReason::SubmissionRejected));
        assert!(cpu_ops > 0, "fallback must run on CPU");
        assert!(fallback_ops > 0);
        let stats = stats(&session).unwrap();
        let metrics = session_metrics_json(Some(&session));
        let expected = format!(
            "{{\"requested_backend\":\"ounpu\",\"effective_backend\":\"ounpu\",\"accelerator_device_class\":\"cpu\",\"accelerator_ops\":{accelerator_ops},\"cpu_ops\":{cpu_ops},\"fallback_ops\":{fallback_ops},\"last_fallback_reason\":\"submission_rejected\"}}"
        );
        for json in [&stats, &metrics] {
            assert_eq!(json_value(json, "backend"), "\"ounpu\"");
            assert_eq!(json_value(json, "execution_provenance"), expected);
        }
    }

    #[test]
    fn benchmark_record_appends_the_same_provenance_object() {
        let provenance = execution_provenance_json(
            Some("aarch64"),
            Some("aarch64-neon-dotprod"),
            None,
            (0, 0, 0),
            None,
            None,
        );
        let record = append_execution_provenance("{\"schema_version\":2}", &provenance);
        assert!(record.starts_with("{\"schema_version\":2,"), "{record}");
        assert_eq!(json_value(&record, "execution_provenance"), provenance);
        assert_eq!(
            provenance,
            "{\"requested_backend\":\"aarch64\",\"effective_backend\":\"aarch64-neon-dotprod\",\"accelerator_device_class\":null,\"accelerator_ops\":0,\"cpu_ops\":0,\"fallback_ops\":0,\"last_fallback_reason\":null}"
        );
    }
}

#[cfg(test)]
mod backend_capabilities_tests {
    use super::*;

    #[test]
    fn standard_library_lists_only_aarch64_and_scalar() {
        let json = backend_capabilities_json_for(false);
        assert_eq!(
            json,
            "{\"backends\":[\"aarch64\",\"scalar\"],\"accelerator_device_class\":null}"
        );
        assert!(!json.contains("ounpu"), "{json}");
        let lower = json.to_ascii_lowercase();
        assert!(!lower.contains("gpu"), "{json}");
        assert!(!lower.contains("npu"), "{json}");
        // The names listed are exactly the CPU names session creation parses.
        for name in ["aarch64", "scalar"] {
            assert!(BackendKind::parse(name).is_ok(), "{name}");
        }
        assert!(BackendKind::parse("ounpu").is_ok());
    }

    #[test]
    fn registered_factory_adds_ounpu_without_claiming_a_device_class() {
        let json = backend_capabilities_json_for(true);
        assert_eq!(
            json,
            "{\"backends\":[\"aarch64\",\"scalar\",\"ounpu\"],\"accelerator_device_class\":null}"
        );
        assert!(json.contains("\"ounpu\""), "{json}");
        assert!(json.contains("\"accelerator_device_class\":null"), "{json}");
        let lower = json.to_ascii_lowercase();
        assert!(!lower.contains("\"gpu\""), "{json}");
        assert!(!lower.contains("\"npu\""), "{json}");
    }

    #[test]
    fn export_reports_the_standard_list_until_a_factory_is_registered() {
        let json = backend_capabilities_json();
        assert_eq!(
            json,
            "{\"backends\":[\"aarch64\",\"scalar\"],\"accelerator_device_class\":null}"
        );
    }
}
