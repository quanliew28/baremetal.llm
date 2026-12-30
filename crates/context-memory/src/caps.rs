//! Which choices can run on this model and this machine, and why not. A
//! refusal names the axis and what to change; nothing is ever substituted.
//!
//! See `docs/phase61/CONTRACTS.md`.

use compute::kv::KvCodec;

use crate::config::{
    ArchKind, AttentionPolicy, ContextConfig, ContextPreset, KvPrecision, ModelGeometry,
    Persistence, RetrievalPolicy, StorageBackend, PAGE_SIZES,
};
use crate::estimate::{minimum, CHUNK};
use crate::ContextError;

/// What the platform reports. The CPU flags refuse nothing today: every codec
/// has a scalar kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostFacts {
    pub free_ram: u64,
    pub free_storage: Option<u64>,
    pub storage_verified: bool,
    pub file_store: bool,
    pub neon: bool,
    pub fp16: bool,
    pub dotprod: bool,
    pub experimental: bool,
    pub persistence_consent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub axis: &'static str,
    pub reason: &'static str,
    pub remedy: &'static str,
}

/// More than the number of rules, so none is lost.
pub const MAX_REFUSALS: usize = 32;

/// Every refusal of one configuration, in the order checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusals {
    items: [Option<Refusal>; MAX_REFUSALS],
    len: usize,
}

impl Refusals {
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn iter(&self) -> impl Iterator<Item = &Refusal> {
        self.items.iter().flatten()
    }
    pub fn first(&self) -> Option<Refusal> {
        self.items[0]
    }
    fn push(&mut self, axis: &'static str, reason: &'static str, remedy: &'static str) {
        if let Some(slot) = self.items.get_mut(self.len) {
            *slot = Some(Refusal {
                axis,
                reason,
                remedy,
            });
            self.len += 1;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Positions {
    /// The model's own rotary positions.
    Rope,
}

/// The least that must be resident, as a rule; `estimate::minimum` computes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeastBytes {
    /// All requested tokens at the chosen precision.
    AllTokens,
    /// Sinks and window.
    Window,
    /// Sinks, window, frames, one extent buffer and the index.
    WindowAndPages,
    /// Decided by the preset that is chosen.
    Varies,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    pub preset: ContextPreset,
    pub archs: &'static [ArchKind],
    pub positions: &'static [Positions],
    pub codecs: &'static [KvPrecision],
    pub storage: &'static [StorageBackend],
    /// CPU features without which it cannot run; empty for all of them today.
    pub required_cpu: &'static [&'static str],
    pub least: LeastBytes,
    pub session_format: &'static str,
    pub experimental: bool,
    pub incompatible: &'static [&'static str],
    pub explanation: &'static str,
    pub trade_off: &'static str,
}

const ARCHS: &[ArchKind] = ArchKind::ALL;
const CODECS: &[KvPrecision] = KvPrecision::ALL;
const RAM: &[StorageBackend] = &[StorageBackend::Ram];
const ANY: &[StorageBackend] = StorageBackend::ALL;
const ROPE: &[Positions] = &[Positions::Rope];
const NO_PAGED_WEIGHTS: &str = "paged weights";
const NO_LONG_DENSE: &str = "history longer than the trained context";
const NO_TRUNCATE: &str = "truncation with a sliding-window or recurrent model";

macro_rules! entry {
    ($preset:ident, $pos:ident, $storage:ident, $least:ident, $format:literal, $exp:literal,
     $bad:expr, $why:literal, $cost:literal) => {
        Capability {
            preset: ContextPreset::$preset,
            archs: ARCHS,
            positions: $pos,
            codecs: CODECS,
            storage: $storage,
            required_cpu: &[],
            least: LeastBytes::$least,
            session_format: $format,
            experimental: $exp,
            incompatible: $bad,
            explanation: $why,
            trade_off: $cost,
        }
    };
}

/// One entry per preset, in the order of `ContextPreset::ALL`.
pub const REGISTRY: [Capability; 8] = [
    entry!(
        Auto,
        ROPE,
        ANY,
        Varies,
        "chosen-preset",
        false,
        &[NO_PAGED_WEIGHTS],
        "Picks a stable mode that fits the memory that is free.",
        "The mode can change during a session."
    ),
    entry!(
        FullKv,
        ROPE,
        RAM,
        AllTokens,
        "kv-full",
        false,
        &[NO_LONG_DENSE],
        "Keeps every token exactly, as before.",
        "Uses the most memory and stops at the trained context."
    ),
    entry!(
        SlidingWindow,
        ROPE,
        RAM,
        Window,
        "kv-window",
        false,
        &[NO_PAGED_WEIGHTS],
        "Keeps the first and the most recent tokens.",
        "Older text is forgotten."
    ),
    entry!(
        QuantizedKv,
        ROPE,
        RAM,
        AllTokens,
        "kv-full",
        false,
        &[NO_PAGED_WEIGHTS, NO_LONG_DENSE],
        "Stores keys and values in fewer bits.",
        "Saves memory and loses some precision."
    ),
    entry!(
        PagedKv,
        ROPE,
        ANY,
        WindowAndPages,
        "kv-pages",
        false,
        &[NO_PAGED_WEIGHTS, NO_LONG_DENSE, NO_TRUNCATE],
        "Moves older tokens into pages and attends to all of them.",
        "Each step reads every page."
    ),
    entry!(
        HorizonKv,
        ROPE,
        ANY,
        WindowAndPages,
        "kv-pages",
        false,
        &[NO_PAGED_WEIGHTS, NO_TRUNCATE],
        "Keeps older tokens in pages and reads the ones that match.",
        "A page that is not picked is not attended."
    ),
    entry!(
        Hybrid,
        ROPE,
        ANY,
        WindowAndPages,
        "kv-pages",
        true,
        &[NO_PAGED_WEIGHTS, NO_TRUNCATE],
        "Combines pages that match with facts kept as text.",
        "Only the Android app uses the facts; elsewhere this is Horizon."
    ),
    entry!(
        Custom,
        ROPE,
        ANY,
        Varies,
        "by-axes",
        false,
        &[],
        "Each choice is set by hand.",
        "Some combinations are refused."
    ),
];

pub fn capability(preset: ContextPreset) -> &'static Capability {
    let i = ContextPreset::ALL.iter().position(|p| *p == preset);
    &REGISTRY[i.unwrap_or(0)]
}

/// Whether the last tokens can be taken back. A model's own sliding window and
/// recurrent state cannot be rewound once the exact cache is left.
pub fn truncation_possible(c: &ContextConfig, g: &ModelGeometry) -> bool {
    c.is_native() || (g.sliding_window.is_none() && g.recurrent_bytes == 0)
}

/// The first refusal, if any.
pub fn validate(c: &ContextConfig, g: &ModelGeometry, host: &HostFacts) -> Result<(), Refusal> {
    check_all(c, g, host).first().map_or(Ok(()), Err)
}

pub fn check_all(c: &ContextConfig, g: &ModelGeometry, host: &HostFacts) -> Refusals {
    let mut r = Refusals {
        items: [None; MAX_REFUSALS],
        len: 0,
    };
    let p = &c.params;
    let managed = !c.is_native();
    let paged = c.retrieval != RetrievalPolicy::Disabled;
    let capability = capability(c.preset);

    if g.attn_layers == 0 || g.heads == 0 || g.kv_heads == 0 || g.head_dim == 0 {
        r.push(
            "model",
            "the model reports an empty attention shape",
            "load another model",
        );
    }
    if !capability.archs.contains(&g.arch) {
        r.push(
            "preset",
            "this preset does not support the model",
            "choose another preset",
        );
    }
    if (capability.experimental || c.key == KvPrecision::Q4 || c.value == KvPrecision::Q4)
        && !host.experimental
    {
        r.push(
            "experimental",
            "the choice is experimental",
            "allow experimental modes or choose a stable one",
        );
    }
    if p.requested_tokens == 0 {
        r.push(
            "params.requested_tokens",
            "no history is requested",
            "request at least one token",
        );
    }
    if !PAGE_SIZES.contains(&p.page_tokens) {
        r.push(
            "params.page_tokens",
            "the page size is not supported",
            "use 16, 32, 64, 128 or 256",
        );
    }
    if managed && u64::from(p.window) < CHUNK + u64::from(p.page_tokens) {
        r.push(
            "params.window",
            "the window is smaller than a chunk plus a page",
            "use a window of at least 128 tokens plus one page",
        );
    }
    if c.retrieval == RetrievalPolicy::Keys && c.storage != StorageBackend::Ram {
        r.push(
            "retrieval",
            "choosing by the pages' own keys needs the pages in memory",
            "keep pages in RAM or choose block relevance",
        );
    }
    if managed && g.sliding_window.is_some_and(|w| p.window < w) {
        r.push(
            "params.window",
            "some layers of this model need a longer window",
            "use a window at least as long as the model's own",
        );
    }
    if g.paged_weights
        && (managed || c.key != KvPrecision::Native || c.value != KvPrecision::Native)
    {
        r.push(
            "preset",
            "paged weights work only with the full cache",
            "choose full or load the weights into memory",
        );
    }
    if c.attention == AttentionPolicy::Dense && p.requested_tokens > u64::from(g.native_context) {
        r.push(
            "attention",
            "dense attention cannot pass the trained context",
            "request fewer tokens or use sparse or sliding attention",
        );
    }
    let needs_retrieval = c.attention == AttentionPolicy::SparseRetrieval;
    if needs_retrieval && !paged {
        r.push(
            "retrieval",
            "this attention reads pages but retrieval is off",
            "choose a retrieval policy",
        );
    }
    if paged && c.attention == AttentionPolicy::Sliding {
        r.push(
            "retrieval",
            "this attention has no pages to retrieve from",
            "turn retrieval off or change the attention",
        );
    }
    if needs_retrieval && p.top_k_pages == 0 {
        r.push(
            "params.top_k_pages",
            "no page would be attended",
            "set at least one page",
        );
    }
    if (c.key != KvPrecision::Native || c.value != KvPrecision::Native)
        && !g.head_dim.is_multiple_of(2)
    {
        r.push(
            "precision",
            "the codecs need an even head size",
            "use native precision",
        );
    }
    if c.storage != StorageBackend::Ram && !paged {
        r.push(
            "storage",
            "without pages there is nothing to store",
            "use RAM or a paged mode",
        );
    }
    match c.storage {
        StorageBackend::Ram => {}
        StorageBackend::Native if !host.storage_verified => {
            r.push(
                "storage",
                "the native volume is not verified",
                "verify it or use RAM",
            );
        }
        StorageBackend::File | StorageBackend::Tiered if !host.file_store => {
            r.push("storage", "there is no file store", "use RAM");
        }
        _ => {}
    }
    if c.persistence != Persistence::Disabled {
        if !host.persistence_consent {
            r.push(
                "persistence",
                "saving the session was not agreed to",
                "give consent or turn persistence off",
            );
        }
        if !host.file_store {
            r.push(
                "persistence",
                "there is no file store to save to",
                "turn persistence off",
            );
        }
    }
    memory_checks(c, g, host, &mut r);
    r
}

fn memory_checks(c: &ContextConfig, g: &ModelGeometry, host: &HostFacts, r: &mut Refusals) {
    // The session's native type is not known here. F16 is the smaller one, so
    // only what cannot fit either way is refused; `estimate` decides exactly.
    match minimum(c, g, KvCodec::F16) {
        Err(ContextError::Invalid("size overflow")) => r.push(
            "params",
            "the sizes are too large to compute",
            "request less",
        ),
        // The other errors come from values already refused above.
        Err(_) => {}
        Ok(e) => {
            if e.resident > c.params.resident_budget {
                r.push(
                    "params.resident_budget",
                    "the least state is over the memory budget",
                    "raise the budget or request less",
                );
            }
            if e.resident > host.free_ram {
                r.push(
                    "memory",
                    "there is not enough free memory",
                    "free memory or request less",
                );
            }
            if let Some(free) = host.free_storage {
                if c.storage != StorageBackend::Ram && e.storage > free {
                    r.push(
                        "storage",
                        "there is not enough free storage",
                        "lower the cold budget or free space",
                    );
                }
            }
        }
    }
}
