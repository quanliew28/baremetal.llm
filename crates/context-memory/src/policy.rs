//! Named profiles a user can save, and the rule `Auto` follows.
//!
//! See `docs/phase61/CONTRACTS.md`.

use compute::kv::KvCodec;

use crate::caps::{validate, HostFacts, Refusal};
use crate::config::{
    AttentionPolicy, ContextConfig, ContextParams, ContextPreset, FactualMemory, KvPrecision,
    ModelGeometry, Persistence, RetrievalPolicy, StorageBackend,
};
use crate::estimate::{minimum, BudgetProfile};
use crate::switch::{plan, HistoryFacts, TransitionClass};
use crate::ContextError;

pub const PROFILE_VERSION: u16 = 2;
pub const NAME_BYTES: usize = 32;
const MAGIC: [u8; 4] = *b"CMPF";
/// Magic, version, name, model digest, eight axes, parameters, CRC.
pub const PROFILE_BYTES: usize = 4 + 2 + NAME_BYTES + 32 + 8 + PARAM_BYTES + 4;
// Four u64 counts of 8 bytes plus eight u32 of 4; checked by the round-trip test.
const PARAM_BYTES: usize = 5 * 8 + 8 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamedProfile {
    MaximumFidelity,
    Balanced,
    LowMemory,
    LongDocument,
    LongConversation,
    PersistentAgent,
    Research,
    Custom,
}

impl NamedProfile {
    pub const ALL: [Self; 8] = [
        Self::MaximumFidelity,
        Self::Balanced,
        Self::LowMemory,
        Self::LongDocument,
        Self::LongConversation,
        Self::PersistentAgent,
        Self::Research,
        Self::Custom,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::MaximumFidelity => "Maximum Fidelity",
            Self::Balanced => "Balanced",
            Self::LowMemory => "Low Memory",
            Self::LongDocument => "Long Document",
            Self::LongConversation => "Long Conversation",
            Self::PersistentAgent => "Persistent Agent",
            Self::Research => "Research",
            Self::Custom => "Custom",
        }
    }

    /// The starting choices. `apply` still has to accept them for a model.
    pub fn config(self) -> ContextConfig {
        use ContextPreset as P;
        let mut c = ContextConfig::preset(match self {
            Self::MaximumFidelity => P::FullKv,
            Self::Balanced => P::QuantizedKv,
            Self::LowMemory
            | Self::LongDocument
            | Self::LongConversation
            | Self::PersistentAgent => P::HorizonKv,
            Self::Research => P::Hybrid,
            Self::Custom => P::Custom,
        });
        let p = &mut c.params;
        p.resident_budget = BudgetProfile::Balanced.bytes();
        match self {
            Self::MaximumFidelity => p.resident_budget = BudgetProfile::Extended.bytes(),
            Self::Custom => {}
            // Keeps every token, so the length has to fit the memory.
            Self::Balanced => {
                p.requested_tokens = 8192;
                p.resident_budget = BudgetProfile::Extended.bytes();
            }
            Self::LowMemory => {
                p.resident_budget = BudgetProfile::Constrained.bytes();
                p.window = 512;
                p.top_k_pages = 4;
            }
            Self::LongDocument => {
                p.requested_tokens = 131_072;
                p.top_k_pages = 16;
            }
            Self::LongConversation => {
                p.requested_tokens = 131_072;
                c.factual = FactualMemory::Orbital;
            }
            Self::PersistentAgent => {
                c.factual = FactualMemory::Orbital;
                c.persistence = Persistence::Automatic;
                c.set_storage(StorageBackend::File);
            }
            Self::Research => p.resident_budget = BudgetProfile::Extended.bytes(),
        }
        c
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub version: u16,
    /// UTF-8, filled with zeros.
    pub name: [u8; NAME_BYTES],
    pub model_digest: [u8; 32],
    pub config: ContextConfig,
}

/// A profile accepted for a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Applied {
    pub config: ContextConfig,
    /// The profile was saved with another model.
    pub other_model: bool,
}

impl Profile {
    pub fn new(
        name: &str,
        model_digest: [u8; 32],
        config: ContextConfig,
    ) -> Result<Self, ContextError> {
        let bytes = name.as_bytes();
        if bytes.is_empty() || bytes.len() > NAME_BYTES || bytes.contains(&0) {
            return Err(ContextError::Invalid("profile name"));
        }
        let mut field = [0; NAME_BYTES];
        field[..bytes.len()].copy_from_slice(bytes);
        Ok(Self {
            version: PROFILE_VERSION,
            name: field,
            model_digest,
            config,
        })
    }

    pub fn name(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        core::str::from_utf8(&self.name[..end]).unwrap_or("")
    }

    /// Checks the saved choices against the model and machine at hand.
    pub fn apply(
        &self,
        model_digest: &[u8; 32],
        geometry: &ModelGeometry,
        host: &HostFacts,
    ) -> Result<Applied, Refusal> {
        validate(&self.config, geometry, host)?;
        Ok(Applied {
            config: self.config,
            other_model: self.model_digest != *model_digest,
        })
    }

    pub fn encode(&self) -> [u8; PROFILE_BYTES] {
        let c = &self.config;
        let p = &c.params;
        let mut out = [0u8; PROFILE_BYTES];
        let mut at = 0;
        let mut put = |b: &[u8]| {
            out[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        };
        put(&MAGIC);
        put(&self.version.to_le_bytes());
        put(&self.name);
        put(&self.model_digest);
        // Declaration order, which is also the order of `ALL`.
        put(&[
            c.preset as u8,
            c.key as u8,
            c.value as u8,
            c.attention as u8,
            c.storage as u8,
            c.factual as u8,
            c.persistence as u8,
            c.retrieval as u8,
        ]);
        for v in [
            p.requested_tokens,
            p.resident_budget,
            p.cold_budget,
            p.orbital_budget,
            p.write_budget_per_mtok,
        ] {
            put(&v.to_le_bytes());
        }
        for v in [
            p.window,
            p.sinks,
            p.page_tokens,
            p.top_k_pages,
            p.refresh_interval,
            p.prefetch_depth,
            p.checkpoint_interval,
            0, // reserved
        ] {
            put(&v.to_le_bytes());
        }
        let crc = crc32(&out[..PROFILE_BYTES - 4]);
        out[PROFILE_BYTES - 4..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ContextError> {
        const BAD: ContextError = ContextError::Corrupt("profile");
        if bytes.len() < 6 || bytes[..4] != MAGIC {
            return Err(BAD);
        }
        // Read the version first: another one may have another length.
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != PROFILE_VERSION {
            return Err(ContextError::Unsupported("profile version"));
        }
        if bytes.len() != PROFILE_BYTES {
            return Err(BAD);
        }
        let (body, crc) = bytes.split_at(PROFILE_BYTES - 4);
        if crc != crc32(body).to_le_bytes() {
            return Err(BAD);
        }
        let mut r = Reader(&body[6..]);
        let name: [u8; NAME_BYTES] = r.take()?;
        let end = name.iter().position(|&b| b == 0).unwrap_or(NAME_BYTES);
        if end == 0
            || name[end..].iter().any(|&b| b != 0)
            || core::str::from_utf8(&name[..end]).is_err()
        {
            return Err(BAD);
        }
        let model_digest = r.take()?;
        let preset = r.axis(ContextPreset::ALL)?;
        let key = r.axis(KvPrecision::ALL)?;
        let value = r.axis(KvPrecision::ALL)?;
        let attention = r.axis(AttentionPolicy::ALL)?;
        let storage = r.axis(StorageBackend::ALL)?;
        let factual = r.axis(FactualMemory::ALL)?;
        let persistence = r.axis(Persistence::ALL)?;
        let retrieval = r.axis(RetrievalPolicy::ALL)?;
        // Fields are read in the order written above.
        let params = ContextParams {
            requested_tokens: r.u64()?,
            resident_budget: r.u64()?,
            cold_budget: r.u64()?,
            orbital_budget: r.u64()?,
            write_budget_per_mtok: r.u64()?,
            window: r.u32()?,
            sinks: r.u32()?,
            page_tokens: r.u32()?,
            top_k_pages: r.u32()?,
            refresh_interval: r.u32()?,
            prefetch_depth: r.u32()?,
            checkpoint_interval: r.u32()?,
        };
        if r.u32()? != 0 {
            return Err(BAD);
        }
        Ok(Self {
            version,
            name,
            model_digest,
            config: ContextConfig {
                preset,
                key,
                value,
                attention,
                storage,
                factual,
                persistence,
                retrieval,
                params,
            },
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], ContextError> {
        let (head, rest) = self
            .0
            .split_first_chunk::<N>()
            .ok_or(ContextError::Corrupt("profile"))?;
        self.0 = rest;
        Ok(*head)
    }
    fn u32(&mut self) -> Result<u32, ContextError> {
        self.take().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Result<u64, ContextError> {
        self.take().map(u64::from_le_bytes)
    }
    fn axis<T: Copy>(&mut self, all: &[T]) -> Result<T, ContextError> {
        let [i] = self.take()?;
        all.get(usize::from(i))
            .copied()
            .ok_or(ContextError::Corrupt("profile"))
    }
}

/// IEEE CRC-32, bit by bit: a profile is a few dozen bytes.
fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(!0u32, |mut c, &b| {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
        c
    })
}

/// Stay while the mode's least state is under this share of the memory at hand.
const LEAVE_PERCENT: u64 = 90;
/// Return to a more exact mode only when it is under this share.
const RETURN_PERCENT: u64 = 70;
/// Tokens between two switches, unless the current mode stops working.
pub const MIN_TOKENS_BETWEEN: u64 = 1024;

/// The stable modes, most faithful first.
const LADDER: [ContextPreset; 4] = [
    ContextPreset::FullKv,
    ContextPreset::QuantizedKv,
    ContextPreset::HorizonKv,
    ContextPreset::SlidingWindow,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoState {
    /// What runs now. Preset `Auto` means nothing has been chosen yet.
    pub current: ContextConfig,
    pub switched_at: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoFacts {
    /// `host.free_ram` counts what the context may use, what it holds included.
    pub host: HostFacts,
    pub history: HistoryFacts,
    /// The thermal stop flag.
    pub hot: bool,
    pub session_native: KvCodec,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub config: ContextConfig,
    pub reason: &'static str,
    pub changed: bool,
}

/// The preset's axes with the user's numbers, records and persistence.
fn candidate(preset: ContextPreset, current: &ContextConfig) -> ContextConfig {
    let mut c = ContextConfig::preset(preset);
    c.params = current.params;
    c.factual = current.factual;
    c.persistence = current.persistence;
    if c.retrieval != RetrievalPolicy::Disabled {
        c.set_storage(current.storage);
    }
    c
}

/// Pure: the same inputs give the same choice.
pub fn choose(state: &AutoState, facts: &AutoFacts, geometry: &ModelGeometry) -> Choice {
    let now = &state.current;
    // Experiments are off for Auto whatever the host allows.
    let host = HostFacts {
        experimental: false,
        ..facts.host
    };
    let available = now.params.resident_budget.min(host.free_ram);
    let under = |c: &ContextConfig, percent: u64| {
        validate(c, geometry, &host).is_ok()
            && minimum(c, geometry, facts.session_native).is_ok_and(|e| {
                u128::from(e.resident) * 100 <= u128::from(available) * u128::from(percent)
            })
    };
    let level = LADDER.iter().position(|p| *p == now.preset);
    let keep = |reason| Choice {
        config: *now,
        reason,
        changed: false,
    };
    let take = |config, reason| Choice {
        config,
        reason,
        changed: true,
    };
    let carried = |to: &ContextConfig| plan(now, to, geometry, facts.history, &host);
    // History is never given up without the reason saying so.
    let told = |lossy: bool, plain, losing| if lossy { losing } else { plain };

    let Some(level) = level else {
        // First choice: the most faithful mode that fits and can be reached.
        for preset in LADDER {
            let c = candidate(preset, now);
            let t = carried(&c);
            if under(&c, LEAVE_PERCENT) && t.class != TransitionClass::Unsupported {
                let reason = told(
                    t.lossy,
                    "most faithful mode that fits",
                    "most faithful mode that fits; some history or precision is lost",
                );
                return take(c, reason);
            }
        }
        return keep("no stable mode fits");
    };

    let works = under(now, LEAVE_PERCENT);
    let since = facts.history.tokens.checked_sub(state.switched_at);
    if works && since.is_some_and(|t| t < MIN_TOKENS_BETWEEN) {
        return keep("switched recently");
    }
    if !works {
        for &preset in &LADDER[level + 1..] {
            let c = candidate(preset, now);
            let t = carried(&c);
            if under(&c, LEAVE_PERCENT) && t.class != TransitionClass::Unsupported {
                let reason = told(
                    t.lossy,
                    "memory is short for the current mode",
                    "memory is short: the new mode loses some of the history or its precision",
                );
                return take(c, reason);
            }
        }
    } else if facts.hot {
        return keep("hot: no change to a costlier mode");
    }
    if !facts.hot {
        // A step back up must lose nothing and leave room to spare. When the
        // current mode fails and nothing cheaper fits, this is also the way out.
        for &preset in &LADDER[..level] {
            let c = candidate(preset, now);
            let t = carried(&c);
            if under(&c, RETURN_PERCENT) && !t.lossy && t.class != TransitionClass::Unsupported {
                return take(c, "memory allows a more faithful mode");
            }
        }
    }
    keep(if works {
        "the current mode still fits"
    } else {
        "no stable mode fits"
    })
}
