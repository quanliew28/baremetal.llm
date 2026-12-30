//! The session's context memory (Phases 73-74): the Context Manager panel,
//! opening and switching a session from a stored choice, forgetting, and the
//! token history that a switch replays.
//!
//! Without a stored choice a session is opened exactly as before. A switch
//! builds the new session beside the old one and replays into it; the old one
//! is replaced only when that worked.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use compute::kv::KvCodec;
use context_memory::caps::{validate, HostFacts, Refusal};
use context_memory::config::{
    ContextConfig, ContextPreset, FactualMemory, ModelGeometry, StorageBackend,
};
use context_memory::metrics::ContextMetrics;
use context_memory::orbital::OrbitalConfig;
use context_memory::page::{FilePageStore, PageIdentity, PageStore};
use context_memory::panel_json::{read_choice, Panel};
use context_memory::policy::{choose, AutoFacts, AutoState};
use context_memory::recall::{Recall, RecallBudget};
use context_memory::session::{KeptPageStore, PageHold};
use context_memory::switch::{plan, HistoryFacts};
use inference_core::managed::ContextHost;
use inference_core::{KvType, Model, Session, SessionOptions};
use platform_hosted::{FsFileStore, HOSTED_PREFILL_BATCH};
use tokenizer::Tokenizer;

use crate::engine::{json_escape, ModelHandle};
use crate::saved::{self, VaultPages};

/// Why the session cannot be saved; empty: it can.
pub(crate) const FULL_CACHE: &str =
    "A session on the full cache cannot be saved. Choose a context mode in the Context tab.";
const PAGES_DIR: &str = "context-pages";
/// Tokens a recall may add, or an eighth of a short context.
const RECALL_TOKENS: usize = 256;

/// What the app knows that the native side cannot see.
#[derive(Debug, Clone, Default)]
pub struct HostOptions {
    /// The application's private files directory; empty: no file store.
    pub files_dir: String,
    pub experimental: bool,
    pub consent: bool,
    pub free_storage: Option<u64>,
}

impl HostOptions {
    pub(crate) fn facts(&self) -> HostFacts {
        HostFacts {
            free_ram: available_ram(),
            free_storage: self.free_storage,
            storage_verified: false,
            file_store: !self.files_dir.is_empty(),
            neon: cfg!(target_arch = "aarch64"),
            fp16: false,
            dotprod: false,
            experimental: self.experimental,
            persistence_consent: self.consent,
        }
    }
}

/// `MemAvailable`, or no limit where the system does not say.
fn available_ram() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
            line.split_whitespace()
                .nth(1)?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
        .unwrap_or(u64::MAX)
}

/// A directory of page files of one session, removed with it.
#[derive(Debug)]
pub struct PageDir(PathBuf);

fn live_dirs() -> &'static Mutex<HashSet<PathBuf>> {
    static LIVE: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(HashSet::new()))
}

impl Drop for PageDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
        if let Ok(mut live) = live_dirs().lock() {
            live.remove(&self.0);
        }
    }
}

/// Removes page files left by a process that was killed. Directories of
/// sessions that are open stay.
fn sweep(files_dir: &str) {
    if files_dir.is_empty() {
        return;
    }
    let root = Path::new(files_dir).join(PAGES_DIR);
    let Ok(entries) = std::fs::read_dir(&root) else {
        return;
    };
    let Ok(live) = live_dirs().lock() else {
        return;
    };
    for entry in entries.flatten() {
        if !live.contains(&entry.path()) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// The context side of one session.
#[derive(Debug)]
pub struct SessionContext {
    /// The stored choice the session was opened from; `None`: as before.
    pub choice: Option<String>,
    pub active: ContextConfig,
    /// Every committed token, in the order the model took it.
    pub transcript: Vec<u32>,
    /// False once the transcript and the session disagree.
    pub replayable: bool,
    pub recall: Option<Recall>,
    pub auto_reason: Option<&'static str>,
    /// Held for its `Drop`, which removes the files.
    #[allow(dead_code)]
    pub pages: Option<PageDir>,
    /// The id of this conversation's memory, and of its saved session.
    pub id: u64,
    /// Set when the page files lie where a saved session can keep them.
    pub hold: Option<PageHold>,
    /// Held for its `Drop`, which removes pages that were never saved.
    #[allow(dead_code)]
    pub claim: Option<VaultPages>,
    /// Saved sessions of this conversation.
    pub lineage: Vec<u64>,
    /// History length at the last save.
    pub last_saved: u64,
    /// What the session was opened with, to open its successor.
    pub host: HostOptions,
}

impl SessionContext {
    /// A session opened the old way.
    pub(crate) fn plain(context_len: usize) -> Self {
        let mut active = ContextConfig::default();
        active.params.requested_tokens = context_len as u64;
        Self {
            choice: None,
            active,
            transcript: Vec::new(),
            replayable: true,
            recall: None,
            auto_reason: None,
            pages: None,
            id: 0,
            hold: None,
            claim: None,
            lineage: Vec::new(),
            last_saved: 0,
            host: HostOptions::default(),
        }
    }

    pub(crate) fn clear_history(&mut self) {
        self.transcript.clear();
        self.replayable = true;
        if let Some(r) = self.recall.as_mut() {
            r.clear();
        }
    }

    /// The prompt as the model gets it: recalled records, then what was typed.
    pub(crate) fn turn_text(
        &self,
        prompt: &str,
        tokenizer: &Tokenizer,
        context_len: usize,
    ) -> String {
        let budget = RecallBudget {
            tokens: RECALL_TOKENS.min(context_len / 8),
            ..RecallBudget::default()
        };
        let mut ids = Vec::new();
        let mut count = |text: &str| {
            ids.clear();
            match tokenizer.encode(text, false, budget.tokens.saturating_add(1), &mut ids) {
                Ok(()) => ids.len(),
                Err(_) => usize::MAX,
            }
        };
        self.recall
            .as_ref()
            .and_then(|r| r.turn(prompt, budget, &mut count))
            .unwrap_or_else(|| prompt.to_string())
    }

    /// Records a committed turn: its prompt tokens, what was decoded after
    /// them (the last sampled token is in `tail`), and the statements.
    pub(crate) fn commit(
        &mut self,
        ids: &[u32],
        sampled: &[u32],
        tail: &[u32],
        prompt: &str,
        answer: &str,
    ) {
        let fed = &sampled[..sampled.len().saturating_sub(1)];
        let position = self.transcript.len() as u64;
        let more = ids.len() + fed.len() + tail.len();
        if self.transcript.try_reserve(more).is_ok() {
            self.transcript.extend_from_slice(ids);
            self.transcript.extend_from_slice(fed);
            self.transcript.extend_from_slice(tail);
        } else {
            self.replayable = false;
        }
        if let Some(r) = self.recall.as_mut() {
            let day = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| (d.as_secs() / 86_400) as u32);
            r.observe_user(prompt, position, day);
            r.observe_model(answer, position, day);
        }
    }
}

fn geometry(model: &ModelHandle) -> ModelGeometry {
    model.model.context_geometry(model.file_bytes())
}

/// The choice over today's configuration of `context_len` tokens.
pub(crate) fn parse(choice: &str, context_len: usize) -> Result<ContextConfig, String> {
    read_choice(&SessionContext::plain(context_len).active, choice)
}

/// `Auto` turned into what it picks here, with the reason.
fn resolve(
    config: ContextConfig,
    geometry: &ModelGeometry,
    host: &HostFacts,
    history: HistoryFacts,
) -> (ContextConfig, Option<&'static str>) {
    if config.preset != ContextPreset::Auto {
        return (config, None);
    }
    let facts = AutoFacts {
        host: *host,
        history,
        hot: false,
        session_native: KvCodec::F32,
    };
    let state = AutoState {
        current: config,
        switched_at: 0,
    };
    let picked = choose(&state, &facts, geometry);
    (picked.config, Some(picked.reason))
}

/// What this app cannot do whatever the model and the phone allow.
fn platform_refusals(_config: &ContextConfig, backend: &str) -> Vec<Refusal> {
    let mut out = Vec::new();
    if backend == "ounpu" {
        out.push(Refusal {
            axis: "backend",
            reason: "context memory choices run on the CPU backends",
            remedy: "choose the aarch64 or scalar backend",
        });
    }
    out
}

fn history_facts(context: &SessionContext) -> HistoryFacts {
    HistoryFacts {
        tokens: context.transcript.len() as u64,
        replayable: context.replayable,
        ..HistoryFacts::default()
    }
}

/// The saved session a new one is to be filled from.
pub(crate) struct Place {
    pub id: u64,
}

/// A session as the choice asks, and its context side without any history.
/// With a `place` its pages are all protected until the caller has restored.
pub(crate) fn open(
    model: &'static Model<'static>,
    handle: &ModelHandle,
    context_len: usize,
    backend: &str,
    choice: &str,
    host: &HostOptions,
    place: Option<Place>,
) -> Result<(Session<'static, 'static>, SessionContext), String> {
    sweep(&host.files_dir);
    saved::sweep(&host.files_dir);
    let geometry = geometry(handle);
    let facts = host.facts();
    let asked = parse(choice, context_len)?;
    let (config, auto_reason) = resolve(asked, &geometry, &facts, HistoryFacts::default());
    validate(&config, &geometry, &facts)
        .err()
        .into_iter()
        .chain(platform_refusals(&config, backend))
        .next()
        .map_or(Ok(()), |r| {
            Err(format!("{}: {}; {}", r.axis, r.reason, r.remedy))
        })?;

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    let restoring = place.is_some();
    let id = place.map_or_else(|| now.wrapping_add(serial), |p| p.id);
    let mut model_id = [0; 8];
    model_id.copy_from_slice(&handle.digests.model[..8]);
    let identity = PageIdentity {
        session: id,
        model: u64::from_le_bytes(model_id),
        sequence: 0,
        rope: 0,
    };

    let paged = config.retrieval != context_memory::config::RetrievalPolicy::Disabled;
    let mut pages = None;
    let (mut hold, mut claim) = (None, None);
    let in_files = paged
        && matches!(
            config.storage,
            StorageBackend::File | StorageBackend::Tiered
        );
    let store: Option<Box<dyn PageStore>> = if in_files && host.consent {
        // Where a saved session can keep them. Room for the pages in use and
        // those of two saved generations.
        claim = Some(VaultPages::claim(&host.files_dir, id));
        std::fs::create_dir_all(&host.files_dir).map_err(|e| format!("Storage: {e}"))?;
        let store = FilePageStore::new(
            FsFileStore::new(&host.files_dir),
            &saved::page_path(id),
            config.params.cold_budget.saturating_mul(3),
        )
        .map_err(|e| format!("cannot open page store: {e}"))?
        .with_write_budget(
            config.params.write_budget_per_mtok,
            config.params.page_tokens,
        );
        let held = PageHold::default();
        if restoring {
            held.set([(0, u64::MAX), (0, 0)]);
        }
        hold = Some(held.clone());
        Some(Box::new(KeptPageStore::new(Box::new(store), held)))
    } else if in_files {
        let root = Path::new(&host.files_dir).join(PAGES_DIR);
        std::fs::create_dir_all(&root).map_err(|e| format!("cannot make page folder: {e}"))?;
        let name = format!("s{:016x}", identity.session);
        let dir = root.join(&name);
        live_dirs()
            .lock()
            .map_err(|_| "page folder list poisoned".to_string())?
            .insert(dir.clone());
        pages = Some(PageDir(dir));
        let store = FilePageStore::new(FsFileStore::new(root), &name, config.params.cold_budget)
            .map_err(|e| format!("cannot open page store: {e}"))?
            .with_write_budget(
                config.params.write_budget_per_mtok,
                config.params.page_tokens,
            );
        Some(Box::new(store))
    } else {
        None
    };

    let opts = SessionOptions {
        kv_type: KvType::F32,
        context_len,
        max_bytes: u64::MAX,
    };
    let context_host = ContextHost {
        facts,
        identity,
        store,
        weights_bytes: handle.file_bytes(),
    };
    let (session, _) =
        Session::open_context(model, opts, HOSTED_PREFILL_BATCH, &config, context_host)
            .map_err(|e| format!("context session: {e}"))?;
    let recall = if config.factual == FactualMemory::Orbital {
        let orbital = OrbitalConfig {
            ram_bytes: config.params.orbital_budget,
            // Never stored; a switched session takes the records over.
            session: 0,
            ..OrbitalConfig::default()
        };
        Some(Recall::new(orbital).map_err(|e| format!("factual memory: {e}"))?)
    } else {
        None
    };
    let context = SessionContext {
        choice: Some(choice.to_string()),
        active: config,
        transcript: Vec::new(),
        replayable: true,
        recall,
        auto_reason,
        pages,
        id,
        hold,
        claim,
        lineage: Vec::new(),
        last_saved: 0,
        host: host.clone(),
    };
    Ok((session, context))
}

/// What the panel is asked about.
pub(crate) struct PanelSession<'a> {
    pub context: &'a SessionContext,
    pub metrics: Option<ContextMetrics>,
    pub resident_bytes: u64,
    pub logical_tokens: u64,
    pub decode_tok_s: Option<f32>,
}

/// The panel for `choice` (empty: what runs now).
pub(crate) fn panel_json(
    model: &ModelHandle,
    session: Option<PanelSession<'_>>,
    context_len: usize,
    backend: &str,
    choice: &str,
    host: &HostOptions,
) -> Result<String, String> {
    let geometry = geometry(model);
    let facts = host.facts();
    let none = SessionContext::plain(context_len);
    let context = session.as_ref().map_or(&none, |s| s.context);
    let active = context.active;
    let shown = if choice.is_empty() {
        active
    } else {
        parse(choice, context_len)?
    };
    let history = history_facts(context);
    let (target, picked) = resolve(shown, &geometry, &facts, history);
    let refusals = platform_refusals(&target, backend);
    let transition = plan(&active, &target, &geometry, history, &facts);
    let switch = (target != active).then_some((transition.note, transition.lossy));
    let mut metrics = session.as_ref().and_then(|s| s.metrics);
    let orbital = context.recall.as_ref().map_or(0, |r| r.memory().bytes());
    if let Some(m) = metrics.as_mut() {
        m.orbital_bytes = orbital;
    }
    let resident = session
        .as_ref()
        .map_or(0, |s| s.resident_bytes.saturating_add(orbital));
    let unsaveable = if session.as_ref().is_some_and(|s| s.metrics.is_some()) {
        ""
    } else {
        FULL_CACHE
    };
    let panel = Panel {
        model: &model.name,
        shown: &shown,
        active: &active,
        geometry: &geometry,
        host: &facts,
        native: KvCodec::F32,
        logical_tokens: session.as_ref().map_or(0, |s| s.logical_tokens),
        metrics,
        resident_bytes: resident,
        decode_tok_s: session.as_ref().and_then(|s| s.decode_tok_s),
        platform_refusals: &refusals,
        sessions_unavailable: unsaveable,
        auto_reason: picked.or(context.auto_reason),
        switch,
    };
    let mut json = panel.json();
    // What only this app knows.
    let records = context.recall.as_ref().map_or(0, |r| r.memory().len());
    json.pop();
    json.push_str(&format!(
        ",\"records\":{records},\"replayable\":{},\"history_tokens\":{},\"configured\":{},\"sessions_note\":\"{}\"}}",
        context.replayable,
        context.transcript.len(),
        context.choice.is_some(),
        json_escape(unsaveable),
    ));
    Ok(json)
}
