//! The context-memory flags of `bmllm run` and `bmllm bench`, and
//! `bmllm context-lab`: the same tokens through several context modes, one
//! after the other. See `docs/CONTEXT-BENCHMARKS.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

use backend_aarch64::Aarch64;
use context_lab::json::Json;
use context_lab::report::{self, Limits as BestLimits, Record};
use context_lab::score::passes;
use context_lab::workload::{self, Frame, Instance, Kind, Spec};
use context_lab::Rng;
use context_memory::caps::{check_all, HostFacts};
use context_memory::config::{
    ContextConfig, ContextPreset, ModelGeometry, Persistence, StorageBackend, MIB,
};
use context_memory::estimate::{estimate, fit, BudgetProfile, MemoryEstimate};
use context_memory::page::{FilePageStore, PageIdentity, PageStore};
use context_memory::panel::{Setting, SettingValue};
use context_memory::policy::{choose, AutoFacts, AutoState};
use context_memory::switch::HistoryFacts;
use inference_core::chat::{self, ChatTemplate};
use inference_core::checkpoint::SpeculativeSnapshot;
use inference_core::managed::ContextHost;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{Clock, WorkerPool};
use platform_hosted::disk_io::disk_bytes;
use platform_hosted::{detect_cpu_features, FsFileStore, HostClock, ThreadPool};
use tokenizer::Tokenizer;

use crate::bench::ALLOC;
use crate::session_cli::Stored;

pub const FLAGS_USAGE: &str = "\
context memory (none of these: the session as before):
          [--context-mode full|sliding|quantized|paged|horizon|hybrid|auto]
          [--context-profile constrained|balanced|extended] [--experimental-context]
          [--context-dir DIR] (cold pages in files below DIR)
          [--context-length N] [--window N] [--sinks N] [--kv-key P] [--kv-value P]
          [--page-size N] [--context-budget-mib N] [--cold-budget-mib N]
          [--context-storage ram|file] [--retrieval R] [--top-k-pages N]
          [--refresh-interval N] [--prefetch N]
          [--factual off|orbital] [--orbital-kib N] [--persistence P]
          [--checkpoint-interval N] [--write-budget-mib N]";

/// What was typed. Nothing is applied until a session is opened.
#[derive(Clone, Debug, Default)]
pub struct Flags {
    pub mode: Option<ContextPreset>,
    pub profile: Option<BudgetProfile>,
    pub settings: Vec<(Setting, String)>,
    pub experimental: bool,
    pub dir: Option<PathBuf>,
    /// Lab only: page files are kept out of the file cache of macOS.
    pub uncached: bool,
}

impl Flags {
    /// Reads `flag` if it is one of these; `take` yields its value.
    pub fn flag(
        &mut self,
        flag: &str,
        take: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        match flag {
            "--context-mode" => {
                let v = take()?;
                let mode = ContextPreset::parse(&v).filter(|m| *m != ContextPreset::Custom);
                self.mode = Some(mode.ok_or_else(|| format!("unknown context mode: {v}"))?);
            }
            "--context-profile" => {
                let v = take()?;
                let profile = BudgetProfile::ALL.into_iter().find(|p| p.name() == v);
                self.profile =
                    Some(profile.ok_or_else(|| format!("unknown context profile: {v}"))?);
            }
            "--experimental-context" => self.experimental = true,
            "--context-dir" => self.dir = Some(PathBuf::from(take()?)),
            other => {
                let Some(setting) = other.strip_prefix("--").and_then(Setting::parse) else {
                    return Ok(false);
                };
                self.settings.push((setting, take()?));
            }
        }
        Ok(true)
    }

    pub fn active(&self) -> bool {
        self.mode.is_some()
            || self.profile.is_some()
            || !self.settings.is_empty()
            || self.experimental
            || self.dir.is_some()
    }

    /// The preset's axes, then the profile's budget, then every setting typed.
    pub fn config(&self, preset: ContextPreset, requested: u64) -> Result<ContextConfig, String> {
        let mut c = ContextConfig::preset(preset);
        c.params.requested_tokens = requested;
        if let Some(p) = self.profile {
            c.params.resident_budget = p.bytes();
        }
        if self.dir.is_some() && c.retrieval != context_memory::config::RetrievalPolicy::Disabled {
            c.set_storage(StorageBackend::File);
        }
        for (setting, value) in &self.settings {
            if !setting.set(&mut c, value) {
                return Err(format!("invalid value for --{}: {value}", setting.id()));
            }
        }
        Ok(c)
    }
}

fn output_of(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).output().ok()?;
    o.status
        .success()
        .then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

/// Free and reclaimable memory as the system reports it now.
fn free_ram() -> Option<u64> {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
        let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        return kib.checked_mul(1024);
    }
    let text = output_of("vm_stat", &[])?;
    let page: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages: u64 = text
        .lines()
        .filter(|l| {
            ["Pages free:", "Pages inactive:", "Pages speculative:"]
                .iter()
                .any(|p| l.starts_with(p))
        })
        .filter_map(|l| {
            l.rsplit(' ')
                .next()?
                .trim_end_matches('.')
                .parse::<u64>()
                .ok()
        })
        .sum();
    pages.checked_mul(page)
}

fn host_facts(flags: &Flags) -> Result<HostFacts, String> {
    let cpu = detect_cpu_features();
    Ok(HostFacts {
        free_ram: free_ram().ok_or("cannot tell how much memory is free")?,
        free_storage: None,
        storage_verified: false,
        file_store: flags.dir.is_some(),
        neon: cpu.neon,
        fp16: cpu.fp16,
        dotprod: cpu.dotprod,
        experimental: flags.experimental,
        persistence_consent: false,
    })
}

/// The directory of this process's page files, removed when dropped. Pages
/// cannot be read by another session, so nothing is lost with them.
#[derive(Debug)]
pub struct PageDir(PathBuf);

impl Drop for PageDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What opening chose.
#[derive(Debug)]
pub struct Opened {
    pub config: ContextConfig,
    pub estimate: Option<MemoryEstimate>,
    pub reason: Option<&'static str>,
    pub file: bool,
    _dir: Option<PageDir>,
}

#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub preset: ContextPreset,
    pub requested: u64,
    /// The session's own KV type.
    pub kv: KvType,
    pub max_bytes: u64,
    pub batch: usize,
    pub weights_bytes: u64,
    pub model_digest: u64,
}

fn kv_codec(kv: KvType) -> compute::kv::KvCodec {
    use compute::kv::KvCodec;
    match kv {
        KvType::F32 => KvCodec::F32,
        KvType::F16 => KvCodec::F16,
        KvType::Q8_0 => KvCodec::Q8 { group: 32 },
    }
}

/// `uncached`: every page read comes from the disk, to measure that. Chats keep
/// the system's file cache, which is faster and gives way when memory is short.
fn page_files(dir: &Path, uncached: bool) -> FsFileStore {
    let files = FsFileStore::new(dir);
    if uncached {
        files.uncached()
    } else {
        files
    }
}

type DiskBytes = Result<(u64, u64), &'static str>;

fn moved(
    after: DiskBytes,
    before: DiskBytes,
    side: fn((u64, u64)) -> u64,
) -> Result<u64, &'static str> {
    Ok(side(after?).saturating_sub(side(before?)))
}

/// `Auto` becomes what the policy picks for an empty history.
fn resolve(
    flags: &Flags,
    want: &Want,
    geometry: &ModelGeometry,
    host: HostFacts,
) -> Result<(ContextConfig, Option<&'static str>), String> {
    let config = flags.config(want.preset, want.requested)?;
    if want.preset != ContextPreset::Auto {
        return Ok((config, None));
    }
    let choice = choose(
        &AutoState {
            current: config,
            switched_at: 0,
        },
        &AutoFacts {
            host,
            history: HistoryFacts::default(),
            hot: false,
            session_native: kv_codec(want.kv),
        },
        geometry,
    );
    Ok((choice.config, Some(choice.reason)))
}

/// Opens a session on the flags, or says which choice cannot run and why.
pub fn open<'m, 'a>(
    model: &'m Model<'a>,
    flags: &Flags,
    want: &Want,
) -> Result<(Session<'m, 'a>, Opened), String> {
    open_with(model, flags, want, None)
}

/// The same, for a session that is saved or resumed: its pages carry the same
/// identity in every process, and page files live where it says.
pub fn open_with<'m, 'a>(
    model: &'m Model<'a>,
    flags: &Flags,
    want: &Want,
    mut stored: Option<&mut Stored>,
) -> Result<(Session<'m, 'a>, Opened), String> {
    let geometry = model.context_geometry(want.weights_bytes);
    let host = host_facts(flags)?;
    let (config, reason) = resolve(flags, want, &geometry, host)?;
    let refusals = check_all(&config, &geometry, &host);
    if !refusals.is_empty() {
        let lines: Vec<String> = refusals
            .iter()
            .map(|r| {
                format!(
                    "refused: axis={} reason: {}; remedy: {}",
                    r.axis, r.reason, r.remedy
                )
            })
            .collect();
        return Err(lines.join("\n"));
    }
    if config.persistence != Persistence::Disabled {
        return Err("this command does not save sessions; use --persistence off".to_string());
    }
    let native = kv_codec(want.kv);
    let estimate = estimate(&config, &geometry, native).ok();
    let mut dir = None;
    let store: Option<Box<dyn PageStore>> = match (config.storage, &flags.dir) {
        (StorageBackend::Ram, _) => None,
        (StorageBackend::File, Some(_)) if stored.is_some() => match stored.as_deref_mut() {
            Some(s) => Some(s.page_store(&config)?),
            None => None,
        },
        (StorageBackend::File, Some(root)) => {
            let own = root.join(format!("pages-{}", std::process::id()));
            std::fs::create_dir_all(&own)
                .map_err(|e| format!("cannot create {}: {e}", own.display()))?;
            let store = FilePageStore::new(
                page_files(&own, flags.uncached),
                "pages",
                config.params.cold_budget,
            )
            .map_err(|e| format!("page store: {e}"))?
            .with_write_budget(
                config.params.write_budget_per_mtok,
                config.params.page_tokens,
            );
            dir = Some(PageDir(own));
            Some(Box::new(store))
        }
        _ => return Err("only ram and file storage are available here".to_string()),
    };
    let file = store.is_some();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let c = &model.config;
    let (session_id, model_id) = stored.as_deref().map_or(
        (now ^ u64::from(std::process::id()), want.model_digest),
        Stored::page_identity,
    );
    let identity = PageIdentity {
        session: session_id,
        model: model_id,
        sequence: 0,
        rope: c.rope_theta.to_bits() ^ c.head_dim as u32,
    };
    let opts = SessionOptions {
        context_len: 0,
        max_bytes: want.max_bytes,
        kv_type: want.kv,
    };
    let host = ContextHost {
        facts: host,
        identity,
        store,
        weights_bytes: want.weights_bytes,
    };
    let (session, _) = Session::open_context(model, opts, want.batch, &config, host)
        .map_err(|e| format!("cannot open: {e}"))?;
    Ok((
        session,
        Opened {
            config,
            estimate,
            reason,
            file,
            _dir: dir,
        },
    ))
}

fn value(s: SettingValue) -> String {
    match s {
        SettingValue::Number(n) => n.to_string(),
        SettingValue::Choice(c) => c.to_string(),
    }
}

fn settings(c: &ContextConfig) -> Vec<(String, String)> {
    let mut out = vec![
        ("mode".to_string(), c.preset.name().to_string()),
        ("attention".to_string(), c.attention.name().to_string()),
    ];
    for &s in Setting::ALL {
        if s.relevant(c) {
            out.push((s.id().to_string(), value(s.get(c))));
        }
    }
    out
}

/// The estimate and the fit, before anything runs.
pub fn print_plan(model: &Model<'_>, opened: &Opened, kv: KvType) {
    let c = &opened.config;
    if let Some(reason) = opened.reason {
        eprintln!("context: auto chose {}: {reason}", c.preset.name());
    }
    let line: Vec<String> = settings(c)
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    eprintln!("context: {}", line.join(" "));
    if let Some(e) = &opened.estimate {
        eprintln!(
            "context estimate: resident={} B (window={} ram_pages={} index={} \
             prefetch={} scratch={} orbital={} overhead={}) storage={} B",
            e.resident,
            e.window,
            e.pages + e.extent_buffer,
            e.index,
            e.prefetch,
            e.scratch,
            e.orbital,
            e.runtime_overhead,
            e.storage
        );
    }
    let geometry = model.context_geometry(0);
    match fit(c, &geometry, kv_codec(kv)) {
        Ok(f) => eprintln!(
            "context fit: history={} of {} tokens, page_frames={} index_entries={} ram_cold={} B",
            f.history_tokens,
            c.params.requested_tokens,
            f.page_frames,
            f.index_entries,
            f.ram_cold_bytes
        ),
        Err(e) => eprintln!("context fit: {e}"),
    }
}

/// What the session holds now. Native context, logical history and attention
/// slots are three numbers and are printed as three.
pub fn print_metrics(model: &Model<'_>, session: &Session<'_, '_>, file: bool) {
    let native = model.config.max_seq_len;
    let Some(m) = session.context_metrics() else {
        eprintln!(
            "context: native_context={native} logical_history={} attention_slots={} \
             kv_bytes={}",
            session.position(),
            session.position(),
            session.memory().kv_cache_bytes
        );
        return;
    };
    eprintln!(
        "context: native_context={} logical_history={} attention_slots={}",
        m.native_context, m.logical_tokens, m.attention_slots
    );
    eprintln!(
        "context: exact={} retrieved={} dropped={} pages={} hits={} misses={} \
         page_errors={}",
        m.exact_tokens,
        m.retrieved_tokens,
        m.dropped_tokens,
        m.pages_held,
        m.page_hits,
        m.page_misses,
        m.page_errors
    );
    eprintln!(
        "context RAM: resident={} B (window={} ram_pages={} index={} prefetch={} \
         scratch={} orbital={})",
        m.resident_bytes(),
        m.window_bytes,
        m.page_bytes,
        m.index_bytes,
        m.prefetch_bytes,
        m.scratch_bytes,
        m.orbital_bytes
    );
    if file {
        eprintln!(
            "context storage (files): held={} B read={} B written={} B",
            m.storage_bytes, m.storage_read, m.storage_written
        );
    }
}

/// `error`, with what the context memory says about it.
pub fn explain(session: &mut Session<'_, '_>, error: inference_core::InferenceError) -> String {
    match session.take_context_error() {
        Some(e) => format!("{error:?}: {e}"),
        None => format!("{error:?}"),
    }
}

// ---------------------------------------------------------------- the lab

/// The arguments for a report, without the directories of absolute paths: they
/// name the user.
fn public_command(args: &[String]) -> String {
    let short = |a: &String| match Path::new(a).file_name() {
        Some(name) if Path::new(a).is_absolute() => name.to_string_lossy().into_owned(),
        _ => a.clone(),
    };
    args.iter().map(short).collect::<Vec<_>>().join(" ")
}

/// Peak resident size of this process so far.
#[cfg(unix)]
#[allow(unsafe_code)]
fn peak_rss() -> Result<u64, &'static str> {
    extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: `struct rusage` is two `timeval` of 16 bytes and fourteen longs
    // on the 64-bit Unix targets built here, 144 bytes as the array is; 0 is
    // RUSAGE_SELF.
    let r = unsafe { getrusage(0, &mut usage) };
    let max = u64::try_from(usage[4]).map_err(|_| "getrusage failed")?;
    if r != 0 {
        return Err("getrusage failed");
    }
    // Bytes on macOS, KiB elsewhere.
    Ok(if cfg!(target_os = "macos") {
        max
    } else {
        max.saturating_mul(1024)
    })
}

#[cfg(not(unix))]
fn peak_rss() -> Result<u64, &'static str> {
    Err("no getrusage on this system")
}

const USAGE: &str = "\
usage:
  bmllm context-lab --model M [--modes full,sliding,...] [--workload W,...|all]
          [--preset P] [--lengths 2k,8k] [--seeds N] [--seed-base N]
          [--form cloze|chat] [--questions N] [--teacher N] [--max-gen N]
          [--workers N] [--kv f32|f16|q8_0] [--batch N] [--json F] [--csv F]
          [--max-resident-mib N] [--min-recall F] [--min-decode-tok-s F]
          [--prompts F --answers PREFIX] (prompts from a file, one JSON
          object a line with `index`, `input`, `answer_prefix` and `max_gen`;
          the answers go to PREFIX-MODE.jsonl and are not scored here)
          [--stability] (memory and finiteness over random tokens; no recall)
          [--uncached] (pages in files are read from the disk each time; macOS)
          and the context flags of `bmllm run`
The workloads are this project's own, not RULER or LongBench; for RULER's\nown data see tools/context/ruler.py.";

#[derive(Debug)]
struct LabOpts {
    model: Option<String>,
    modes: Vec<ContextPreset>,
    kinds: Vec<Kind>,
    lengths: Vec<usize>,
    seeds: u64,
    seed_base: u64,
    chat: bool,
    questions: usize,
    teacher: usize,
    max_gen: usize,
    workers: usize,
    kv: KvType,
    batch: usize,
    json: Option<String>,
    csv: Option<String>,
    best: BestLimits,
    stability: bool,
    prompts: Option<String>,
    answers: Option<String>,
    preset: Option<&'static workload::Preset>,
    flags: Flags,
    command: String,
}

fn number<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse()
        .map_err(|_| format!("invalid value for {flag}: {v}"))
}

fn length(v: &str) -> Result<usize, String> {
    let v = v.to_ascii_lowercase();
    let (digits, unit) = match v.as_bytes().last() {
        Some(b'k') => (&v[..v.len() - 1], 1 << 10),
        Some(b'm') => (&v[..v.len() - 1], 1 << 20),
        _ => (v.as_str(), 1),
    };
    number::<usize>("--lengths", digits)?
        .checked_mul(unit)
        .ok_or_else(|| format!("length too large: {v}"))
}

fn parse(args: &[String]) -> Result<Option<LabOpts>, String> {
    let mut o = LabOpts {
        model: None,
        modes: vec![ContextPreset::FullKv],
        kinds: Vec::new(),
        lengths: Vec::new(),
        seeds: 1,
        seed_base: 0,
        chat: false,
        questions: 4,
        teacher: 32,
        max_gen: 12,
        workers: 4,
        kv: KvType::F16,
        batch: platform_hosted::HOSTED_PREFILL_BATCH,
        json: None,
        csv: None,
        best: BestLimits::default(),
        stability: false,
        prompts: None,
        answers: None,
        preset: None,
        flags: Flags::default(),
        command: public_command(args),
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take = || -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {a}"))
        };
        match a {
            "-h" | "--help" => return Ok(None),
            "--model" | "-m" => o.model = Some(take()?),
            "--modes" => {
                o.modes = take()?
                    .split(',')
                    .map(|m| {
                        ContextPreset::parse(m)
                            .filter(|m| *m != ContextPreset::Custom)
                            .ok_or_else(|| format!("unknown mode: {m}"))
                    })
                    .collect::<Result<_, _>>()?;
            }
            "--prompts" => o.prompts = Some(take()?),
            "--answers" => o.answers = Some(take()?),
            "--workload" => {
                for w in take()?.split(',') {
                    if w == "all" {
                        o.kinds.extend_from_slice(Kind::ALL);
                    } else {
                        o.kinds
                            .push(Kind::parse(w).ok_or_else(|| format!("unknown workload: {w}"))?);
                    }
                }
            }
            "--preset" => {
                let v = take()?;
                o.preset =
                    Some(workload::preset(&v).ok_or_else(|| format!("unknown preset: {v}"))?);
            }
            "--lengths" => {
                o.lengths = take()?.split(',').map(length).collect::<Result<_, _>>()?;
            }
            "--seeds" => o.seeds = number(a, &take()?)?,
            "--seed-base" => o.seed_base = number(a, &take()?)?,
            "--form" => {
                o.chat = match take()?.as_str() {
                    "cloze" => false,
                    "chat" => true,
                    other => return Err(format!("unknown form: {other}")),
                }
            }
            "--questions" => o.questions = number(a, &take()?)?,
            "--teacher" => o.teacher = number(a, &take()?)?,
            "--max-gen" => o.max_gen = number(a, &take()?)?,
            "--workers" | "-t" => o.workers = number(a, &take()?)?,
            "--kv" => o.kv = crate::parse_kv_type(&take()?)?,
            "--batch" => o.batch = number(a, &take()?)?,
            "--json" => o.json = Some(take()?),
            "--csv" => o.csv = Some(take()?),
            "--max-resident-mib" => {
                o.best.max_resident_bytes = Some(number::<u64>(a, &take()?)?.saturating_mul(MIB));
            }
            "--min-recall" => o.best.min_recall = Some(number(a, &take()?)?),
            "--min-decode-tok-s" => o.best.min_decode_tok_s = Some(number(a, &take()?)?),
            "--stability" => o.stability = true,
            "--uncached" if cfg!(target_os = "macos") => o.flags.uncached = true,
            "--uncached" => return Err("--uncached works on macOS only".into()),
            other => {
                if !o.flags.flag(other, &mut take)? {
                    return Err(format!("unknown context-lab option: {other}\n{USAGE}"));
                }
            }
        }
        i += 1;
    }
    if o.flags.mode.is_some() {
        return Err("context-lab takes --modes, not --context-mode".to_string());
    }
    if let Some(p) = o.preset {
        if let Some(why) = p.not_run {
            return Err(format!("preset {} cannot run: {why}", p.name));
        }
        if o.kinds.is_empty() {
            o.kinds = p.kinds.to_vec();
        }
        if o.lengths.is_empty() {
            o.lengths = p.lengths.to_vec();
        }
    }
    if o.kinds.is_empty() {
        o.kinds.push(Kind::Needle);
    }
    if o.lengths.is_empty() {
        o.lengths.push(2048);
    }
    // The full cache goes first: the others are compared with it.
    o.modes.sort_by_key(|m| *m != ContextPreset::FullKv);
    // One budget for every mode, large enough for the full cache at 8k here.
    if o.flags.profile.is_none() && o.flags.settings.iter().all(|s| s.0 != Setting::Resident) {
        o.flags.profile = Some(BudgetProfile::Extended);
    }
    Ok(Some(o))
}

/// The ids around the document and after each question in the chat form.
fn chat_frame(model: &Model<'_>, tok: &Tokenizer, gguf: &Gguf<'_>) -> Result<Frame, String> {
    let text = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s),
        _ => None,
    };
    let (empty, one) = if chat::detect_qwen35(model.config_is_qwen35(), text) {
        (
            chat::qwen35_user_turn_tokens(tok, ""),
            chat::qwen35_user_turn_tokens(tok, "x"),
        )
    } else {
        let tpl = ChatTemplate::detect(text);
        if tpl == ChatTemplate::Raw {
            return Err("this model has no chat template; use --form cloze".to_string());
        }
        (
            chat::user_turn_tokens(tpl, tok, "", true),
            chat::user_turn_tokens(tpl, tok, "x", true),
        )
    };
    let shared = empty.iter().zip(&one).take_while(|(a, b)| a == b).count();
    Ok(Frame {
        head: empty[..shared].to_vec(),
        foot: empty[shared..].to_vec(),
    })
}

struct Lab<'l, 'm, 'a> {
    o: &'l LabOpts,
    model: &'m Model<'a>,
    tok: &'l Tokenizer,
    backend: &'l Aarch64,
    pool: &'l ThreadPool,
    clock: HostClock,
    weights_bytes: u64,
    digest: u64,
}

/// The logits of the teacher-forced tokens of the full cache.
type Reference = Vec<Vec<f32>>;

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn per_second(count: usize, ns: u64) -> Result<f64, &'static str> {
    if count == 0 || ns == 0 {
        Err("nothing to time")
    } else {
        Ok(count as f64 * 1e9 / ns as f64)
    }
}

/// Negative log likelihood of `token` under `logits`.
fn nll(logits: &[f32], token: u32) -> Option<f64> {
    let at = f64::from(*logits.get(token as usize)?);
    let top = logits.iter().fold(f32::MIN, |a, &b| a.max(b));
    let sum: f64 = logits
        .iter()
        .map(|&x| (f64::from(x) - f64::from(top)).exp())
        .sum();
    Some(sum.ln() + f64::from(top) - at)
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] {
            best = i;
        }
    }
    best as u32
}

impl<'m, 'a> Lab<'_, 'm, 'a> {
    fn timed(
        &self,
        session: &mut Session<'m, 'a>,
        tokens: &[u32],
        last: bool,
    ) -> Result<u64, String> {
        let t0 = self.clock.now_ns();
        session
            .prefill_part(tokens, last, self.backend, self.pool, &mut NoHook)
            .map_err(|e| format!("prefill: {}", explain(session, e)))?;
        Ok(self.clock.now_ns().saturating_sub(t0))
    }

    fn step(&self, session: &mut Session<'m, 'a>, token: u32) -> Result<u64, String> {
        let t0 = self.clock.now_ns();
        session
            .decode(token, self.backend, self.pool, &mut NoHook)
            .map_err(|e| format!("decode: {}", explain(session, e)))?;
        Ok(self.clock.now_ns().saturating_sub(t0))
    }

    /// Greedy, until the model ends the turn or the line.
    fn answer(
        &self,
        session: &mut Session<'m, 'a>,
        latencies: &mut Vec<u64>,
    ) -> Result<String, String> {
        let mut bytes = Vec::new();
        for i in 0..self.o.max_gen {
            let next = argmax(session.logits());
            if Some(next) == self.tok.eos {
                break;
            }
            self.tok.piece_bytes(next, &mut bytes);
            let text = String::from_utf8_lossy(&bytes);
            if text.trim_start().contains('\n') {
                break;
            }
            if i + 1 < self.o.max_gen {
                latencies.push(self.step(session, next)?);
            }
        }
        let text = String::from_utf8_lossy(&bytes);
        Ok(text.trim().to_string())
    }

    /// Answers every prompt of a file in every mode, each in a session of its
    /// own. Answers that are there already are kept, so a stopped run goes on.
    fn answer_file(&self, prompts: &str, to: &str, frame: &Frame) -> Result<(), String> {
        let text =
            std::fs::read_to_string(prompts).map_err(|e| format!("cannot read {prompts}: {e}"))?;
        for (n, line) in text.lines().enumerate() {
            let p = openai_api::json::parse(line.as_bytes())
                .map_err(|e| format!("{prompts}, line {}: {e:?}", n + 1))?;
            let part = |name| p.get(name).and_then(|v| v.text()).unwrap_or("");
            let number = |name| match p.get(name) {
                Some(openai_api::json::Value::Int(v)) => u64::try_from(*v).ok(),
                _ => None,
            };
            let index = number("index").ok_or("a prompt without an index")?;
            let max_gen = number("max_gen").map_or(self.o.max_gen, |v| v.min(4096) as usize);
            let mut ids = frame.head.clone();
            let add = |text: &str, ids: &mut Vec<u32>| {
                let most = ids.len().saturating_add(text.len() * 4 + 16);
                self.tok
                    .encode(text, false, most, ids)
                    .map_err(|e| format!("prompt {index}: {e:?}"))
            };
            add(part("input"), &mut ids)?;
            ids.extend_from_slice(&frame.foot);
            add(part("answer_prefix"), &mut ids)?;
            for &mode in &self.o.modes {
                let path = format!("{to}-{}.jsonl", mode.name());
                let have = std::fs::read_to_string(&path).unwrap_or_default();
                if have.starts_with(&format!("{{\"index\":{index},"))
                    || have.contains(&format!("\n{{\"index\":{index},"))
                {
                    continue;
                }
                let (mut session, _) = open(
                    self.model,
                    &self.o.flags,
                    &self.want(mode, ids.len() + max_gen),
                )?;
                let ns = self.timed(&mut session, &ids, true)?;
                let (mut bytes, mut took, mut steps) = (Vec::new(), 0u64, 0usize);
                for i in 0..max_gen {
                    let next = argmax(session.logits());
                    if Some(next) == self.tok.eos {
                        break;
                    }
                    self.tok.piece_bytes(next, &mut bytes);
                    if i + 1 < max_gen {
                        took += self.step(&mut session, next)?;
                        steps += 1;
                    }
                }
                let rate = |v: Result<f64, _>| v.map_or(Json::Null, Json::Float);
                let memory = session.memory();
                let row = Json::obj([
                    ("index", Json::Int(index)),
                    ("pred", Json::str(&String::from_utf8_lossy(&bytes))),
                    ("prompt_tokens", Json::Int(ids.len() as u64)),
                    ("prefill_tok_s", rate(per_second(ids.len(), ns))),
                    ("decode_tok_s", rate(per_second(steps, took))),
                    ("kv_bytes", Json::Int(memory.kv_cache_bytes)),
                ]);
                let mut out = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .map_err(|e| format!("cannot write {path}: {e}"))?;
                std::io::Write::write_all(&mut out, format!("{}\n", row.text()).as_bytes())
                    .map_err(|e| format!("cannot write {path}: {e}"))?;
            }
        }
        Ok(())
    }

    fn want(&self, preset: ContextPreset, requested: usize) -> Want {
        Want {
            preset,
            requested: requested as u64,
            kv: self.o.kv,
            max_bytes: u64::MAX,
            batch: self.o.batch,
            weights_bytes: self.weights_bytes,
            model_digest: self.digest,
        }
    }

    /// Runs one instance in one mode and fills `r`.
    fn measure(
        &self,
        mode: ContextPreset,
        length: usize,
        instance: &Instance,
        reference: &mut Option<Reference>,
        r: &mut Record,
    ) -> Result<(), String> {
        ALLOC.reset_peak();
        let baseline = ALLOC.live_bytes();
        let disk_before = disk_bytes();
        let (mut session, opened) = open(self.model, &self.o.flags, &self.want(mode, length))?;
        let session = &mut session;
        r.config = settings(&opened.config);
        r.config.push((
            "resident-budget-bytes".to_string(),
            opened.config.params.resident_budget.to_string(),
        ));
        if let Some(reason) = opened.reason {
            r.config
                .push(("auto-reason".to_string(), reason.to_string()));
        }
        let doc = &instance.doc;
        let mut latencies = Vec::new();
        let doc_ns = self.timed(session, doc, false)?;
        r.prefill_tok_s = per_second(doc.len(), doc_ns);
        // A recurrent state cannot go back, so a copy of it brings the end of
        // the document back for the next question.
        let mut state =
            SpeculativeSnapshot::try_alloc(SpeculativeSnapshot::plan(self.model), None, None).0;
        if state.as_mut().is_some_and(|s| !s.capture(session)) {
            state = None;
        }
        for (i, q) in instance.questions.iter().enumerate() {
            let back = |session: &mut Session<'m, 'a>| match &state {
                Some(s) => s.restore(session),
                None => session.truncate(doc.len()),
            };
            if i > 0 && !back(session) {
                session.reset();
                self.timed(session, doc, false)?;
            }
            let tail_ns = self.timed(session, &q.tail, true)?;
            if i == 0 {
                r.ttft_ms = Ok(ms(doc_ns.saturating_add(tail_ns)));
            }
            let got = self.answer(session, &mut latencies)?;
            let ok = passes(q, &got);
            r.recall.add(q.depth, ok);
            let want = if q.expected.is_empty() {
                format!("none of {}", q.forbidden.join("|"))
            } else {
                q.expected.join("|")
            };
            r.answers.push((want, got, ok));
        }
        self.metrics(session, &opened, r);

        // The end of the document again, one token at a time, against the
        // token that really follows.
        let k = self.o.teacher.min(doc.len().saturating_sub(1));
        if k > 0 {
            session.reset();
            let split = doc.len() - k;
            self.timed(session, &doc[..split], true)?;
            let mut total = 0.0;
            let mut rows = Vec::with_capacity(k);
            for &t in &doc[split..] {
                rows.push(session.logits().to_vec());
                total += nll(session.logits(), t).ok_or("no logits")?;
                latencies.push(self.step(session, t)?);
            }
            r.nll = Ok(total / k as f64);
            if mode == ContextPreset::FullKv {
                r.max_logit_diff = Err("this is the reference");
                r.mean_logit_diff = Err("this is the reference");
                *reference = Some(rows);
            } else if let Some(want) = reference {
                let (mut top, mut sum, mut n) = (0f32, 0f64, 0u64);
                for (a, b) in rows.iter().zip(want.iter()) {
                    for (x, y) in a.iter().zip(b) {
                        let d = (x - y).abs();
                        top = top.max(d);
                        sum += f64::from(d);
                        n += 1;
                    }
                }
                if n > 0 {
                    r.max_logit_diff = Ok(f64::from(top));
                    r.mean_logit_diff = Ok(sum / n as f64);
                }
            } else {
                r.max_logit_diff = Err("no full-cache run of the same input");
                r.mean_logit_diff = Err("no full-cache run of the same input");
            }
        } else {
            r.nll = Err("teacher forcing was turned off");
        }
        self.latencies(&mut latencies, r);
        r.peak_heap_bytes = Ok(ALLOC.peak_bytes().saturating_sub(baseline));
        r.process_peak_rss_bytes = peak_rss();
        let io = disk_bytes();
        r.disk_read_bytes = moved(io, disk_before, |b| b.0);
        r.disk_written_bytes = moved(io, disk_before, |b| b.1);
        Ok(())
    }

    fn latencies(&self, latencies: &mut [u64], r: &mut Record) {
        r.latency_samples = latencies.len() as u64;
        let total: u64 = latencies.iter().sum();
        r.decode_tok_s = per_second(latencies.len(), total);
        latencies.sort_unstable();
        let p = |p| {
            report::percentile(latencies, p)
                .map(ms)
                .ok_or("no token was decoded")
        };
        (r.p50_ms, r.p95_ms, r.p99_ms) = (p(50), p(95), p(99));
    }

    fn metrics(&self, session: &Session<'m, 'a>, opened: &Opened, r: &mut Record) {
        let memory = session.memory();
        r.session_scratch_bytes = memory.scratch_bytes;
        r.temperature_c = Err("no temperature reading on this host");
        r.energy_j = Err("no energy reading on this host");
        let Some(m) = session.context_metrics() else {
            let n = session.position() as u64;
            (r.logical_tokens, r.attention_slots) = (n, n);
            r.resident = vec![("window", memory.kv_cache_bytes)];
            r.storage_bytes = Ok(0);
            r.traffic_bytes_per_token = Ok(0.0);
            r.page_hit_rate = Err("this mode has no pages");
            return;
        };
        r.logical_tokens = m.logical_tokens;
        r.attention_slots = m.attention_slots.into();
        r.dropped_tokens = m.dropped_tokens;
        r.resident = vec![
            ("window", m.window_bytes),
            ("ram_pages", m.page_bytes),
            ("index", m.index_bytes),
            ("prefetch", m.prefetch_bytes),
            ("scratch", m.scratch_bytes),
            ("orbital", m.orbital_bytes),
            // Recurrent state, kept whole beside the managed tiers.
            (
                "recurrent",
                memory.kv_cache_bytes.saturating_sub(m.resident_bytes()),
            ),
        ];
        r.storage_bytes = Ok(if opened.file { m.storage_bytes } else { 0 });
        r.traffic_bytes_per_token = match m.logical_tokens {
            0 => Err("no tokens"),
            n => Ok((m.storage_read + m.storage_written) as f64 / n as f64),
        };
        r.page_hit_rate = match m.page_hits + m.page_misses {
            0 => Err("no page was asked for"),
            n => Ok(m.page_hits as f64 / n as f64),
        };
        if m.page_errors > 0 {
            r.config
                .push(("page-errors".to_string(), m.page_errors.to_string()));
        }
    }

    /// Random ids, to see that memory stays the same and numbers stay finite.
    /// It says nothing about what the model understands.
    fn stability(
        &self,
        mode: ContextPreset,
        length: usize,
        seed: u64,
        r: &mut Record,
    ) -> Result<(), String> {
        ALLOC.reset_peak();
        let baseline = ALLOC.live_bytes();
        let disk_before = disk_bytes();
        let (mut session, opened) = open(self.model, &self.o.flags, &self.want(mode, length + 64))?;
        let session = &mut session;
        r.config = settings(&opened.config);
        let vocab = self.model.config.vocab_size.min(30_000);
        let mut rng = Rng::new(seed);
        let mut chunk = vec![0u32; self.o.batch];
        let (mut done, mut ns, mut mark) = (0usize, 0u64, length / 4);
        while done < length {
            let n = chunk.len().min(length - done);
            for t in &mut chunk[..n] {
                *t = rng.below(vocab) as u32;
            }
            ns += self.timed(session, &chunk[..n], done + n == length)?;
            done += n;
            if done >= mark {
                let held = session.memory().kv_cache_bytes;
                r.config
                    .push((format!("resident-at-{done}"), held.to_string()));
                mark += length / 4;
            }
        }
        r.prefill_tok_s = per_second(length, ns);
        let mut latencies = Vec::new();
        for _ in 0..32 {
            let next = argmax(session.logits());
            latencies.push(self.step(session, next)?);
        }
        let finite = session.logits().iter().all(|x| x.is_finite());
        r.config
            .push(("logits-finite".to_string(), finite.to_string()));
        self.metrics(session, &opened, r);
        self.latencies(&mut latencies, r);
        r.peak_heap_bytes = Ok(ALLOC.peak_bytes().saturating_sub(baseline));
        r.process_peak_rss_bytes = peak_rss();
        let io = disk_bytes();
        r.disk_read_bytes = moved(io, disk_before, |b| b.0);
        r.disk_written_bytes = moved(io, disk_before, |b| b.1);
        Ok(())
    }
}

trait Arch {
    fn config_is_qwen35(&self) -> bool;
}

impl Arch for Model<'_> {
    fn config_is_qwen35(&self) -> bool {
        self.context_geometry(0).arch == context_memory::config::ArchKind::Qwen35
    }
}

fn load_average() -> Json {
    output_of("uptime", &[])
        .and_then(|u| u.rsplit_once("average").map(|(_, a)| a.to_string()))
        .map_or(Json::Null, |a| {
            Json::str(a.trim_start_matches(['s', ':', ' ']))
        })
}

fn text_or_unknown(v: Option<String>) -> Json {
    Json::str(v.as_deref().unwrap_or("unknown"))
}

/// Everything read from a model file; the borrows of a run live inside `f`.
pub fn with_model<R>(
    path: &str,
    f: impl FnOnce(&Model<'_>, &Tokenizer, &Gguf<'_>) -> Result<R, String>,
) -> Result<R, String> {
    let mut bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    // The same weight layouts as `bmllm run`, so speeds are its speeds.
    let interleave = detect_cpu_features().dotprod;
    let limits = Limits::default();
    let repack = |e| format!("repack: {e:?}");
    let proofs = if interleave {
        let mut shards = [&mut bytes[..]];
        let p4 =
            inference_core::repack_q4_0x4(&mut shards, &limits, &mut || true).map_err(repack)?;
        let p8 =
            inference_core::repack_q8_0x4(&mut shards, &limits, &mut || true).map_err(repack)?;
        Some((p4, p8))
    } else {
        None
    };
    let k = if interleave && platform_hosted::krepack_enabled() {
        Some(
            inference_core::repack_kx4(&mut [&mut bytes[..]], &limits, &mut || true)
                .map_err(repack)?,
        )
    } else {
        None
    };
    let gguf = Gguf::parse(&bytes, &limits).map_err(|e| format!("gguf: {e:?}"))?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer: {e:?}"))?;
    let mut model = Model::load(&gguf).map_err(|e| format!("model: {e:?}"))?;
    if let Some((p4, p8)) = &proofs {
        model
            .adopt_q4_0x4(p4)
            .and_then(|()| model.adopt_q8_0x4(p8))
            .map_err(|e| format!("repack adopt: {e:?}"))?;
    }
    if let Some(p) = &k {
        model
            .adopt_kx4(p)
            .map_err(|e| format!("repack adopt: {e:?}"))?;
    }
    f(&model, &tok, &gguf)
}

fn write(path: &str, text: &str) -> Result<(), String> {
    std::fs::write(path, text).map_err(|e| format!("cannot write {path}: {e}"))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let Some(o) = parse(args)? else {
        println!("{USAGE}\n{FLAGS_USAGE}");
        return Ok(());
    };
    let path = o.model.as_deref().ok_or("missing --model M")?;
    let digest = crate::bench::sha256_file(Path::new(path))?;
    let short = digest
        .get(..16)
        .and_then(|h| u64::from_str_radix(h, 16).ok())
        .unwrap_or(0);
    let file_bytes = std::fs::metadata(path)
        .map_err(|e| format!("cannot read {path}: {e}"))?
        .len();
    let load_before = load_average();
    with_model(path, |model, tok, gguf| {
        let backend = Aarch64::new(detect_cpu_features());
        let pool = ThreadPool::new(o.workers.max(1));
        let lab = Lab {
            o: &o,
            model,
            tok,
            backend: &backend,
            pool: &pool,
            clock: HostClock::new(),
            weights_bytes: file_bytes,
            digest: short,
        };
        let frame = if o.chat {
            chat_frame(model, tok, gguf)?
        } else {
            Frame {
                head: tok.bos.filter(|_| tok.add_bos).into_iter().collect(),
                foot: Vec::new(),
            }
        };
        let form = match (o.stability, o.chat) {
            (true, _) => "memory-stability",
            (false, true) => "chat",
            (false, false) => "cloze",
        };
        if let Some(prompts) = &o.prompts {
            let to = o.answers.as_deref().ok_or("--prompts needs --answers")?;
            return lab.answer_file(prompts, to, &frame);
        }
        let geometry = model.context_geometry(file_bytes);
        let header = |load_after: Json| {
            vec![
                (
                    "command",
                    Json::str(&format!("bmllm context-lab {}", o.command)),
                ),
                (
                    "git_revision",
                    text_or_unknown(output_of("git", &["rev-parse", "HEAD"])),
                ),
                (
                    "git_dirty",
                    output_of("git", &["status", "--porcelain", "--untracked-files=no"])
                        .map_or(Json::Null, |s| Json::Bool(!s.is_empty())),
                ),
                ("build_commit", Json::str(crate::GIT_COMMIT_SHORT)),
                (
                    "device",
                    text_or_unknown(output_of("sysctl", &["-n", "machdep.cpu.brand_string"])),
                ),
                ("os", Json::str(std::env::consts::OS)),
                ("backend", Json::str(compute::Backend::name(&backend))),
                ("workers", Json::Int(o.workers as u64)),
                ("batch", Json::Int(o.batch as u64)),
                ("session_kv", Json::str(o.kv.name())),
                ("sampling", Json::str("greedy")),
                ("model", Json::str(path.rsplit('/').next().unwrap_or(path))),
                ("model_sha256", Json::str(&digest)),
                ("model_arch", Json::str(geometry.arch.name())),
                ("native_context", Json::Int(geometry.native_context.into())),
                ("teacher_tokens", Json::Int(o.teacher as u64)),
                ("questions_per_document", Json::Int(o.questions as u64)),
                ("max_answer_tokens", Json::Int(o.max_gen as u64)),
                ("load_average_before", load_before.clone()),
                ("load_average_after", load_after),
            ]
        };
        let mut records: Vec<Record> = Vec::new();
        let kinds: Vec<Option<Kind>> = if o.stability {
            vec![None]
        } else {
            o.kinds.iter().copied().map(Some).collect()
        };
        for &len in &o.lengths {
            for &kind in &kinds {
                for seed in o.seed_base..o.seed_base.saturating_add(o.seeds) {
                    let instance = match kind {
                        None => None,
                        Some(kind) => {
                            let spec = Spec {
                                kind,
                                length: len,
                                seed,
                                questions: o.questions,
                            };
                            let mut encode = |text: &str, out: &mut Vec<u32>| {
                                let most = out.len().saturating_add(text.len() * 4 + 16);
                                tok.encode(text, false, most, out).is_ok()
                            };
                            Some(
                                workload::build(&spec, &frame, &mut encode)
                                    .map_err(|e| format!("{} at {len}: {e}", kind.name()))?,
                            )
                        }
                    };
                    let mut reference = None;
                    for &mode in &o.modes {
                        let mut r = Record::empty("the mode did not run");
                        r.mode = mode.name().to_string();
                        r.workload = kind.map_or("memory-stability", Kind::name).to_string();
                        r.form = form.to_string();
                        (r.length, r.seed) = (len as u64, seed);
                        r.native_context = geometry.native_context;
                        let result = match &instance {
                            Some(i) => lab.measure(mode, len, i, &mut reference, &mut r),
                            None => lab.stability(mode, len, seed, &mut r),
                        };
                        if let Err(why) = result {
                            r.refused = Some(why);
                        }
                        eprintln!("{}", progress(&r));
                        records.push(r);
                        // Kept after every run, so a stopped lab leaves data.
                        if let Some(p) = &o.json {
                            write(
                                p,
                                &report::document(header(load_average()), &records, &o.best),
                            )?;
                        }
                        if let Some(p) = &o.csv {
                            write(p, &report::csv(&records))?;
                        }
                    }
                }
            }
        }
        if o.json.is_none() {
            print!(
                "{}",
                report::document(header(load_average()), &records, &o.best)
            );
        }
        Ok(())
    })
}

fn progress(r: &Record) -> String {
    let head = format!("{} {} len={} seed={}", r.mode, r.workload, r.length, r.seed);
    if let Some(why) = &r.refused {
        return format!("{head}: did not run: {why}");
    }
    let n = |m: Result<f64, &str>| m.map_or("-".to_string(), |v| format!("{v:.1}"));
    let t = r.recall.total();
    format!(
        "{head}: recall {}/{} prefill {} tok/s decode {} tok/s resident {} B",
        t.right,
        t.asked,
        n(r.prefill_tok_s),
        n(r.decode_tok_s),
        r.resident_total()
    )
}

/// `bmllm bench` with context flags: the benchmark prompt through one mode.
#[allow(clippy::too_many_arguments)]
pub fn bench(
    model: &Model<'_>,
    flags: &Flags,
    prompt: &[u32],
    gen: usize,
    reps: usize,
    workers: usize,
    batch: usize,
    kv: KvType,
    weights_bytes: u64,
    json: Option<&str>,
) -> Result<(), String> {
    let requested = prompt.len().saturating_add(gen).saturating_add(1);
    let want = Want {
        preset: flags.mode.unwrap_or(ContextPreset::FullKv),
        requested: requested as u64,
        kv,
        max_bytes: u64::MAX,
        batch,
        weights_bytes,
        model_digest: weights_bytes,
    };
    let (mut session, opened) = open(model, flags, &want)?;
    print_plan(model, &opened, kv);
    let backend = Aarch64::new(detect_cpu_features());
    let pool = ThreadPool::new(workers.max(1));
    let pool: &dyn WorkerPool = &pool;
    let clock = HostClock::new();
    let (mut prefill, mut decode) = (Vec::new(), Vec::new());
    for _ in 0..reps {
        session.reset();
        let t0 = clock.now_ns();
        session
            .prefill(prompt, &backend, pool, &mut NoHook)
            .map_err(|e| explain(&mut session, e))?;
        prefill.push(clock.now_ns().saturating_sub(t0));
        for _ in 0..gen {
            let next = argmax(session.logits());
            let t0 = clock.now_ns();
            session
                .decode(next, &backend, pool, &mut NoHook)
                .map_err(|e| explain(&mut session, e))?;
            decode.push(clock.now_ns().saturating_sub(t0));
        }
    }
    prefill.sort_unstable();
    decode.sort_unstable();
    let mid = |v: &[u64]| report::percentile(v, 50).unwrap_or(0);
    let prefill_tok_s = per_second(prompt.len(), mid(&prefill)).unwrap_or(0.0);
    let decode_tok_s = per_second(1, mid(&decode)).unwrap_or(0.0);
    eprintln!(
        "bench: median prefill {prefill_tok_s:.2} tok/s ({} tokens), \
         median decode {decode_tok_s:.2} tok/s, {reps} runs",
        prompt.len()
    );
    print_metrics(model, &session, opened.file);
    if let Some(out) = json {
        let j = Json::obj([
            ("mode", Json::str(opened.config.preset.name())),
            ("prompt_tokens", Json::Int(prompt.len() as u64)),
            ("output_tokens", Json::Int(gen as u64)),
            ("runs", Json::Int(reps as u64)),
            ("prefill_tok_s", Json::Float(prefill_tok_s)),
            ("decode_tok_s", Json::Float(decode_tok_s)),
        ]);
        write(out, &format!("{}\n", j.text()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::public_command;

    #[test]
    fn a_report_names_no_directory() {
        let args = [
            "--model",
            "/models/m.gguf",
            "--lengths",
            "2k",
            "--json",
            "docs/a.json",
        ];
        assert_eq!(
            public_command(&args.map(String::from)),
            "--model m.gguf --lengths 2k --json docs/a.json"
        );
    }
}
