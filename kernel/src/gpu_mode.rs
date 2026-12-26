//! Models with each large matrix split between the CPU and the Adreno 650,
//! without Android: greedy generation (`bmllm.mode=gpuinfer`), the console
//! chat (`gpuchat`) and, with `bmllm.gpu=infer`, the TUI's `bmllm.model=`.
//!
//! The file is read once: the GPU's rows go converted into the GPU's memory,
//! the CPU's into the heap. So a model that nearly fills the RAM still fits.
//! A load that fails gives all of it back and can be tried again. A GPU fault
//! makes steps fail, and no token is made from them: after a heat stop the same
//! model goes on once it has cooled ([`recover`]); a hung GPU ends in a reset.
//! `docs/phase27/FAULTS.md`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use core::time::Duration;

use backend_aarch64::Aarch64;
use compute::WeightMatrix;
use gpu_offload::{
    Config, Fault, Gate, GpuBackend, Kept, Lent, Life, Loading, Profile, Source, Ternary,
    TraceLevel, DEFAULT_CHUNK,
};
use inference_core::{
    memory, InferenceError, Model, Sampler, SamplerConfig, Session, SessionOptions, SessionPlan,
};
use model_format::{Gguf, Limits};
use model_store::reader::{FileRead, ReadAt};
use model_store::{IntegrityPolicy, ModelError};
use platform_alioth::gpu::start;
use platform_api::{Clock, CpuFeatures, WorkerPool};
use split_load::load::Spec;
use storage_api::FileStore;
use telemetry::Profiler;
use tokenizer::Tokenizer;

use crate::board::KernelPlatform;
use crate::infer::{print_tokens, prompt_text, rate_text};

/// Room for the GGUF header, which holds the tokenizer.
const HEADER_ROOM: usize = 32 << 20;
/// The loader's working memory: this many bytes, and half as many words.
const SCRATCH: usize = 16 << 20;
/// With `bmllm.load=serial`: this many bytes, and as many words.
const SERIAL_SCRATCH: usize = 1 << 20;
const CONTEXT: usize = 512;
/// Tokens between two reports of the speed.
const LAP: usize = 32;
/// The share of each split matrix for the GPU, `bmllm.gpu_share=`.
const SHARE: u8 = 80;

fn now() -> Duration {
    Duration::from_nanos(crate::board::timer::now_ns())
}

fn say(message: core::fmt::Arguments<'_>) {
    println!("BMLLM: {}", message);
}

fn on_disk<R>(f: impl FnOnce(&mut dyn FileStore) -> Result<R, String>) -> Result<R, String> {
    platform_alioth::ufs_dsu::with_store(|store| f(store)).map_err(String::from)?
}

/// A loaded model and the backend that has its matrices, until [`unload`].
/// The fields are dropped in this order: what borrows `_kept` goes first.
pub struct GpuModel {
    pub model: Model<'static>,
    pub backend: GpuBackend<'static, Lent<start::Device>>,
    pub gguf: Gguf<'static>,
    pub sha256: String,
    /// Prompt tokens a chunk the GPU's buffers were planned for.
    pub chunk: usize,
    _kept: Kept,
}

impl core::fmt::Debug for GpuModel {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GpuModel({})", self.sha256)
    }
}

/// The model from `Box::into_raw`; [`unload`] alone makes a box of it again.
struct Owned(*mut GpuModel);
// SAFETY: a `&'static GpuModel` may be sent between cores (this asks it of the
// type), and the pointer is used for nothing else until `unload` takes it.
unsafe impl Send for Owned where &'static GpuModel: Send {}

static LOADED: spin_mutex::Mutex<Option<Owned>> = spin_mutex::Mutex::new(None);
/// How many [`InUse`] there are.
static USERS: AtomicUsize = AtomicUsize::new(0);

/// Held by whatever keeps a reference to the loaded model, and dropped after
/// that reference: the model stays while there is one.
#[derive(Debug)]
pub struct InUse(());

impl InUse {
    #[allow(clippy::new_without_default)]
    pub fn new() -> InUse {
        USERS.fetch_add(1, Ordering::AcqRel);
        InUse(())
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        USERS.fetch_sub(1, Ordering::AcqRel);
    }
}
/// Never held while anything else runs: loading ends in [`rest`].
static GATE: spin_mutex::Mutex<Option<Gate<start::Device>>> = spin_mutex::Mutex::new(None);
static CPU: spin_mutex::Mutex<Option<&'static Aarch64>> = spin_mutex::Mutex::new(None);
/// Seconds a hung GPU is left before the reset, for the message to be read.
const HUNG_RESET_S: u64 = 15;

fn gate<R>(f: impl FnOnce(&mut Gate<start::Device>) -> R) -> R {
    f(GATE
        .lock()
        .get_or_insert_with(|| Gate::new(start::available())))
}

/// What [`load`] was given to load, if it has.
pub fn loaded() -> Option<&'static GpuModel> {
    // SAFETY: `LOADED` has a live model until `unload` takes it out, which its
    // caller asks for only with no such reference left.
    LOADED.lock().as_ref().map(|m| unsafe { &*m.0 })
}

/// Free the loaded model and empty the GPU's memory, for another model. False:
/// there is none, or it is in use, or the GPU hung.
///
/// # Safety
///
/// No reference from [`loaded`] or [`load`] is left but those that an
/// [`InUse`] stands for.
pub unsafe fn unload() -> bool {
    if USERS.load(Ordering::Acquire) != 0 || hung() {
        return false;
    }
    // After a heat stop the GPU is idle; only one that is lost keeps memory.
    if let Err(e) = recover() {
        println!("BMLLM: gpu unload: {}", e);
    }
    let Some(owned) = LOADED.lock().take() else {
        return false;
    };
    // SAFETY: from `Box::into_raw` in `load_into`, taken out once, and by this
    // function's contract nothing refers to it.
    drop(unsafe { Box::from_raw(owned.0) });
    gate(|g| g.unloaded());
    rest();
    println!(
        "BMLLM: GPU model unloaded heap_free={}",
        crate::board::heap::stats().free_bytes
    );
    true
}

fn fault() -> Option<Fault> {
    loaded()?.backend.fault_now()
}

/// What the GPU is doing in this boot.
pub fn state() -> Life {
    if loaded().is_none() {
        return gate(|g| g.life());
    }
    match fault() {
        Some(f) if f.hung || f.gone => Life::Failed,
        _ => Life::Loaded,
    }
}

/// Why the last load failed, or why steps fail now.
pub fn reason() -> Option<String> {
    match loaded() {
        Some(_) => fault().map(|f| f.why),
        None => gate(|g| g.reason().map(String::from)),
    }
}

/// Use the GPU again after a heat stop or another fault that left it idle. The
/// next prompt tries it by itself.
pub fn recover() -> Result<(), String> {
    loaded().map_or(Ok(()), |m| m.backend.recover())
}

/// Whether the GPU hung: the phone is about to reset.
pub fn hung() -> bool {
    fault().is_some_and(|f| f.hung)
}

/// The model that answers now is the one on the GPU.
static IN_USE: AtomicBool = AtomicBool::new(false);

/// The TUI changed its model: to the GPU's, or to another.
pub fn set_in_use(gpu: bool) {
    IN_USE.store(gpu, Ordering::Relaxed);
}

/// Why the GPU's model cannot answer, if it is the one in use. An old fault is
/// no reason while a CPU model answers.
pub fn fault_in_use() -> Option<String> {
    fault()
        .filter(|_| IN_USE.load(Ordering::Relaxed))
        .map(|f| f.why)
}

/// Whether this boot set the GPU up for a model, in any state.
pub fn asked() -> bool {
    state() != Life::NotAsked
}

/// Slow the GPU down until it is used again.
pub fn rest() {
    if hung() {
        return;
    }
    let done = match loaded() {
        Some(gpu) => Some(gpu.backend.with_device(|d| d.device().rest())),
        None => gate(|g| g.idle(|d| d.rest())),
    };
    if let Some(Err(e)) = done {
        println!("BMLLM: gpu rest: {}", e);
    }
}

fn faulted(fault: &Fault) {
    println!("BMLLM: GPU FAIL: {}", fault.why);
    if fault.hung {
        reset_hung();
    }
}

/// Nothing but a reset stops a hung GPU: say so and set it off.
pub fn reset_hung() {
    println!(
        "BMLLM: the GPU hung; the phone resets in {} s",
        HUNG_RESET_S
    );
    platform_alioth::failsafe::reset_after_hang(HUNG_RESET_S);
}

/// The file, and how long its reads took.
struct Timed<'a> {
    file: FileRead<'a>,
    spent: Duration,
}

impl ReadAt for Timed<'_> {
    fn size(&mut self) -> Result<u64, ModelError> {
        self.file.size()
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, ModelError> {
        let start = now();
        let n = self.file.read_at(offset, buf);
        self.spent += now().saturating_sub(start);
        n
    }
}

/// Run and print the outcome.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let platform = &*platform;
    let done = load(platform.bootargs(), platform.info.cpu_features)
        .and_then(|gpu| generate(platform, gpu));
    match &done {
        Ok(()) => println!("BMLLM: INFER PASS"),
        Err(why) => println!("BMLLM: INFER FAIL: {}", why),
    }
    done.is_ok()
}

/// The console chat.
pub fn chat(platform: &mut KernelPlatform) -> bool {
    let platform = &*platform;
    let mut prof = Profiler::new(crate::infer::profiling_enabled(platform));
    let start = now();
    match load(platform.bootargs(), platform.info.cpu_features) {
        Ok(gpu) => {
            let took = now().saturating_sub(start).as_nanos() as u64;
            prof.record_model_load(0, took);
            crate::chat_mode::converse(platform, prof, &gpu.gguf, &gpu.model, &gpu.backend, true)
        }
        Err(why) => {
            println!("BMLLM: CHAT FAIL: {}", why);
            false
        }
    }
}

/// Whether the interface gives this boot's model to the GPU: yes where that is
/// expected to be faster, or always with `bmllm.gpu_auto=off` or
/// `bmllm.gpu_all=1`. The modes `gpuinfer` and `gpuchat` never ask: a benchmark
/// runs where it was told to. Says once why the CPU was taken.
pub fn split_is_faster(args: Option<&str>, main: &str, width: Option<u64>) -> bool {
    static SAID: AtomicBool = AtomicBool::new(false);
    let mut args = args.unwrap_or("").split_whitespace();
    if args.any(|a| a == "bmllm.gpu_auto=off" || a == "bmllm.gpu_all=1") {
        return true;
    }
    match gpu_offload::place(main, width) {
        gpu_offload::Place::Split => true,
        gpu_offload::Place::Cpu(why) => {
            if !SAID.swap(true, Ordering::Relaxed) {
                println!("BMLLM: GPU_PLACE cpu type={} why=\"{}\"", main, why);
            }
            false
        }
    }
}

/// Start the GPU, if it is not yet, and load the model of `bmllm.model=` into
/// it and the heap. A failed load can be called again.
pub fn load(args: Option<&str>, features: CpuFeatures) -> Result<&'static GpuModel, String> {
    gpu_offload::set_host(now, say);
    let argument = |name: &str| {
        let mut tokens = args?.split_whitespace();
        tokens.find_map(|t| t.strip_prefix(name))
    };
    let path = argument("bmllm.model=").ok_or("no bmllm.model=")?;
    let share = match argument("bmllm.gpu_share=") {
        None => SHARE,
        Some(v) => v
            .parse()
            .ok()
            .filter(|p| (1..100).contains(p))
            .ok_or("bmllm.gpu_share= must be 1 to 99")?,
    };
    // The output head's share, apart from the others; 0: the CPU computes it.
    let head_share = match argument("bmllm.gpu_head_share=") {
        None => 0,
        Some(v) => v
            .parse()
            .ok()
            .filter(|p| (0..=100).contains(p))
            .ok_or("bmllm.gpu_head_share= must be 0 to 100")?,
    };
    // Only a reset stops a GPU that failed, so a fatal error must cause one.
    if argument("bmllm.failsafe=") != Some("reset") {
        return Err("the GPU needs bmllm.failsafe=reset".into());
    }
    // Q4_0 and Q8_0 too: the CPU is faster for those, so only a check.
    let all_types = argument("bmllm.gpu_all=") == Some("1");
    let cpu: &'static Aarch64 = CPU
        .lock()
        .get_or_insert_with(|| Box::leak(Box::new(Aarch64::new(features))));
    // The one-core loader, to time the two against each other.
    let serial = argument("bmllm.load=") == Some("serial");
    // Dropped after the last use of the gate: it ends in `rest`.
    let _loading = crate::thermal::loading();
    let device =
        gate(|g| g.begin(|| start::device().map_err(|e| (String::from(e), start::available()))))?;
    // Plan the arena before the weights are read, and refuse what will not
    // fit.
    // A prompt chunk above the default is always planned: the plan says
    // whether it fits.
    // 64 reads a prompt 6 % faster than 16 on the phone with the same tokens
    // (docs/phase32/PROMPT-CHUNK.md); the plan takes less where it must.
    let chunk = match argument("bmllm.gpu_chunk=") {
        None => 64,
        Some(v) => v
            .parse()
            .ok()
            .filter(|c| [16, 32, 64].contains(c))
            .ok_or("bmllm.gpu_chunk= must be 16, 32 or 64")?,
    };
    let plan =
        (chunk != DEFAULT_CHUNK || argument("bmllm.gpu_plan=") == Some("1")).then_some(chunk);
    let done = load_into(
        cpu,
        device,
        path,
        (share, head_share),
        all_types,
        serial,
        plan,
    );
    gate(|g| g.finish(done.as_ref().map(drop).map_err(String::as_str)));
    if let Ok(model) = &done {
        let heat_beside = argument("bmllm.gpu_heat=") == Some("beside");
        model.backend.set_heat_beside(heat_beside);
        // Level 5 from 62 C and level 3 from 63.5 C, in place of 3 from 62 C.
        let steps = argument("bmllm.gpu_pace=") == Some("steps");
        model
            .backend
            .with_device(|d| d.device().pace_in_steps(steps));
        // Where the GPU's idle time goes, printed after the run.
        let trace = argument("bmllm.gpu_trace=") == Some("summary");
        model.backend.set_trace(if trace {
            TraceLevel::Summary
        } else {
            TraceLevel::Off
        });
        println!(
            "BMLLM: GPU_OPTIONS heat={} pace={}",
            if heat_beside { "beside" } else { "after" },
            if steps { "steps" } else { "half" }
        );
    }
    if done.is_err() {
        rest();
    }
    done
}

fn load_into(
    cpu: &'static Aarch64,
    mut device: Lent<start::Device>,
    path: &str,
    (share, head_share): (u8, u8),
    all_types: bool,
    serial: bool,
    plan: Option<usize>,
) -> Result<&'static GpuModel, String> {
    let heap_free = || crate::board::heap::stats().free_bytes;
    // Slow while the model loads, and if that fails; the first submission
    // brings the speed back.
    device.device().rest()?;
    let t0 = now();
    println!(
        "BMLLM: GPU_SPLIT share={} head_share={} heap_free={}",
        share,
        head_share,
        heap_free()
    );
    let spec = Spec {
        all_types,
        ternary: Ternary::T2,
        prefill_percent: share,
        decode_percent: share,
        head_percent: head_share,
        max_words: gpu_runner::gpu::MAX_WORDS,
    };
    let config = Config {
        all_types,
        ternary: spec.ternary,
        prefill_percent: share,
        decode_percent: share,
        head_percent: head_share,
        timestamps: true,
        spin: Duration::from_millis(10),
        heat_every: Duration::from_millis(100),
        ..Config::default()
    };
    let mut alloc = |bytes: usize| {
        let mut v = Vec::new();
        v.try_reserve_exact(bytes)
            .map_err(|_| format!("no memory for {bytes} bytes"))?;
        v.resize(bytes, 0u8);
        Ok(v)
    };
    let workers = crate::board::worker::WorkerPool::new();
    let (scratch, words) = match serial {
        true => (SERIAL_SCRATCH, SERIAL_SCRATCH),
        false => (SCRATCH, SCRATCH / 2),
    };
    let mut reading = Duration::ZERO;
    let parts = on_disk(|store| {
        let sidecar = store
            .read_all(&format!("{path}.sha256"))
            .map_err(|e| format!("sidecar: {e}"))?;
        let mut file = Timed {
            file: FileRead { store, path },
            spent: Duration::ZERO,
        };
        let parts = gpu_offload::load_split_planned(
            cpu,
            device,
            Source {
                file: &mut file,
                sidecar: Some(&sidecar),
                policy: IntegrityPolicy::RequireSidecar,
            },
            Loading {
                config,
                spec,
                limits: Limits::default(),
                header_room: HEADER_ROOM,
                scratch,
                words,
                pool: (!serial).then_some(&workers as &dyn WorkerPool),
                alloc: &mut alloc,
                stop: Box::new(faulted),
            },
            &mut |gguf, adopt| {
                let model = Model::load(gguf).map_err(|e| format!("model load {e:?}"))?;
                let mut matrices: Vec<WeightMatrix<'_>> = Vec::new();
                model
                    .for_each_offload_matrix(&mut |m| {
                        matrices.push(*m);
                        Ok(())
                    })
                    .map_err(|e| format!("matrices {e:?}"))?;
                model.for_each_shared_input(&mut |mats| {
                    matrices.extend(mats.iter().map(|m| **m));
                });
                adopt(&matrices.iter().collect::<Vec<_>>())
            },
            plan,
        );
        reading = file.spent;
        parts
    })?;
    let (verified, load_time) = (parts.verified, parts.load_time);
    let chunk = parts.plan.map_or(DEFAULT_CHUNK, |p| p.chunk);
    if let Some(plan) = parts.plan {
        println!("BMLLM: GPU_PLAN {}", plan);
    }
    // Everything that can fail has succeeded.
    // SAFETY: the bytes are in `kept`, which is never resized and is dropped
    // last: the locals here in reverse order, the fields of `GpuModel` in
    // theirs.
    let mut pin = |b: &[u8]| unsafe { core::slice::from_raw_parts(b.as_ptr(), b.len()) };
    let (kept, gguf, backend, sha256) = parts.keep(&mut pin)?;
    let model = Model::load(&gguf).map_err(|e| format!("model load {e:?}"))?;
    let stats = backend.stats();
    println!(
        "BMLLM: MODEL_LOAD path={} ms={} load_ms={} read_ms={} loader={} sha256={} verified={} gpu_matrices={} gpu_bytes={} heap_free={}",
        path,
        now().saturating_sub(t0).as_millis(),
        load_time.as_millis(),
        reading.as_millis(),
        if serial { "serial" } else { "pipeline" },
        sha256,
        verified,
        stats.matrices,
        stats.weight_bytes,
        heap_free()
    );
    let model = Box::into_raw(Box::new(GpuModel {
        model,
        backend,
        gguf,
        sha256,
        chunk,
        _kept: kept,
    }));
    *LOADED.lock() = Some(Owned(model));
    loaded().ok_or_else(|| "no model".into())
}

/// The prompt chunk and session plan of a session on the loaded model: the
/// chunk its arena was planned for, if the heap admits that session too, else
/// 16. Prints `GPU_CHUNK`. For every user of the model: its caller still does
/// its own admission of the plan.
pub fn session_plan(
    model: &Model<'_>,
    options: &SessionOptions,
) -> Result<(usize, SessionPlan), InferenceError> {
    let planned = loaded().map_or(DEFAULT_CHUNK, |m| m.chunk);
    if planned > DEFAULT_CHUNK {
        let largest = crate::board::heap::stats().largest_free_block;
        if let Ok(plan) = Session::plan_with_prefill_batch(model, options, planned) {
            if memory::admit_session_plan(&plan, Some(options.max_bytes), Some(largest)).is_ok() {
                println!("BMLLM: GPU_CHUNK chunk={planned} planned={planned}");
                return Ok((planned, plan));
            }
        }
    }
    println!("BMLLM: GPU_CHUNK chunk={DEFAULT_CHUNK} planned={planned}");
    Session::plan(model, options).map(|plan| (DEFAULT_CHUNK, plan))
}

/// Print the sums of `bmllm.gpu_trace=summary` since the model was loaded;
/// nothing without it. Not for the token loop.
pub fn print_trace() {
    let Some(m) = loaded() else {
        return;
    };
    let [read, write] = m.backend.trace();
    if read.submissions + write.submissions > 0 {
        println!("BMLLM: GPU_TRACE phase=prefill {read}");
        println!("BMLLM: GPU_TRACE phase=decode {write}");
    }
}

fn generate(platform: &KernelPlatform, loaded: &'static GpuModel) -> Result<(), String> {
    let clock: &dyn Clock = &platform.clock;
    let (model, gpu) = (&loaded.model, &loaded.backend);
    let max_tokens = platform
        .bootargs()
        .into_iter()
        .flat_map(str::split_whitespace)
        .find_map(|t| t.strip_prefix("bmllm.tokens="))
        .and_then(|v| v.parse().ok())
        .unwrap_or(64)
        .clamp(1, CONTEXT / 2 + CONTEXT / 4);
    let tokenizer = Tokenizer::from_gguf(&loaded.gguf).map_err(|e| format!("tokenizer {e:?}"))?;
    let options = SessionOptions {
        kv_type: crate::kv_type(model.config.head_dim),
        context_len: model.config.max_seq_len.clamp(32, CONTEXT),
        max_bytes: 512 << 20,
    };
    let (chunk, _) = session_plan(model, &options).map_err(|e| format!("session plan {e:?}"))?;
    let mut session = Session::new_with_prefill_batch(model, options, chunk)
        .map_err(|e| format!("session {e:?}"))?;
    let mut prompt = Vec::new();
    tokenizer
        .encode(
            prompt_text(platform),
            tokenizer.add_bos,
            options.context_len,
            &mut prompt,
        )
        .map_err(|e| format!("encode {e:?}"))?;
    print_tokens("BMLLM: PROMPT_TOKENS ", &prompt);

    // `bmllm.profile=1`: `bmprof` lines of where the time went.
    let profile_now = || crate::board::timer::now_ns();
    let gpu_stats = || gpu.stats();
    let profile = platform
        .bootargs()
        .is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.profile=1"))
        .then(|| {
            Profile::new(
                gpu,
                &profile_now,
                Some(&gpu_stats),
                loaded.gguf.tensors().iter().map(|t| (t.name, t.data)),
            )
        });
    let pool: &dyn WorkerPool = &platform.workers;
    let rounds = profile.as_ref().map(|p| p.pool(pool));
    let pool: &dyn WorkerPool = rounds.as_ref().map_or(pool, |r| r);
    let backend: &dyn compute::Backend = profile.as_ref().map_or(gpu, |p| p);
    let mut guard =
        crate::thermal::begin(platform, "infer", max_tokens, 0).ok_or("thermal refusal")?;
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
    let start = clock.now_ns();
    let filled = session.prefill(&prompt, backend, pool, &mut guard);
    let prefill_ns = clock.now_ns().saturating_sub(start);
    let prefill = gpu.stats();
    let mut generated = Vec::new();
    let mut outcome = filled.map_err(|e| format!("prefill {e:?}"));
    crate::thermal::phase(crate::thermal::Phase::Decode);
    let start = clock.now_ns();
    let mut lap = start;
    while outcome.is_ok() {
        if !guard.check_now() || !guard.note_token() {
            outcome = Err("thermal stop".into());
            break;
        }
        let token = sampler.sample(session.logits());
        generated.push(token);
        if generated.len() >= max_tokens {
            break;
        }
        // The trend as the phone warms.
        if generated.len().is_multiple_of(LAP) {
            let now = clock.now_ns();
            println!(
                "BMLLM: LAP tokens={} tok_s={} gpu_mc={:?}",
                generated.len(),
                rate_text(LAP, now.saturating_sub(lap)),
                platform_alioth::gpu::temperature()
            );
            lap = now;
        }
        outcome = session
            .decode(token, backend, pool, &mut guard)
            .map_err(|e| format!("decode {e:?}"));
    }
    let decode_ns = clock.now_ns().saturating_sub(start);
    crate::thermal::finish(&mut guard, "infer");

    print_tokens("BMLLM: TOKENS ", &generated);
    let mut text = Vec::new();
    for &t in &generated {
        tokenizer.piece_bytes(t, &mut text);
    }
    println!("BMLLM: TEXT {}", String::from_utf8_lossy(&text));
    let steps = generated.len().saturating_sub(1);
    println!(
        "BMLLM: TIMINGS prefill_tok_s={} decode_tok_s={} prefill_ns={} decode_ns={} decode_steps={}",
        rate_text(prompt.len(), prefill_ns),
        rate_text(steps, decode_ns),
        prefill_ns,
        decode_ns,
        steps
    );
    println!("BMLLM: GPU_STATS prefill {:?}", prefill);
    println!("BMLLM: GPU_STATS all {:?}", gpu.stats());
    print_trace();
    let [calls, ns, max_ns, rereads] = platform_alioth::gpu::temperature_cost();
    println!("BMLLM: GPU_SENSOR calls={calls} ns={ns} max_ns={max_ns} rereads={rereads}");
    if let Some(profile) = &profile {
        println!(
            "BMLLM: bmprof run system=metal backend={} workers={}",
            compute::Backend::name(gpu),
            pool.workers()
        );
        let phases = [
            (compute::Phase::Prefill, prompt.len(), prefill_ns),
            (compute::Phase::Decode, steps, decode_ns),
        ];
        profile.report(&phases, &mut |line| println!("BMLLM: {}", line));
    }
    println!(
        "BMLLM: GPU_END off={} gpu_mc={:?} heap_free={:?}",
        gpu.is_off(),
        platform_alioth::gpu::temperature(),
        platform.memory_breakdown().heap_free_bytes
    );
    println!(
        "BMLLM: GPU_LEVELS {}",
        gpu.with_device(|d| d.device().levels())
    );
    if let Some(f) = gpu.fault_now() {
        return Err(format!("the GPU failed: {}", f.why));
    }
    outcome
}
