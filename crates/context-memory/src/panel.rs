//! What a Context Manager screen shows and changes, the same on every front
//! end. Texts are plain; layout is the front end's business.

use compute::kv::KvCodec;

use crate::caps::{capability, validate, Capability, HostFacts, Refusal};
use crate::config::{
    AttentionPolicy, ContextConfig, ContextPreset, FactualMemory, KvPrecision, ModelGeometry,
    Persistence, RetrievalPolicy, StorageBackend, MIB, PAGE_SIZES,
};
use crate::estimate::{estimate, MemoryEstimate};
use crate::ContextError;

/// One selectable technology.
#[derive(Clone, Copy, Debug)]
pub struct Card {
    pub capability: &'static Capability,
    /// Why it cannot be switched on here, if so.
    pub refusal: Option<Refusal>,
    /// `Err` when even the least it needs is over the budget.
    pub memory: Result<MemoryEstimate, u64>,
    pub active: bool,
}

/// The numbers a user set stay when the technology changes; `Custom` also
/// keeps every other choice.
pub fn with_preset(current: &ContextConfig, preset: ContextPreset) -> ContextConfig {
    if preset == ContextPreset::Custom {
        return ContextConfig { preset, ..*current };
    }
    let mut c = ContextConfig::preset(preset);
    c.params = current.params;
    c.persistence = current.persistence;
    c
}

pub fn card(
    preset: ContextPreset,
    current: &ContextConfig,
    geometry: &ModelGeometry,
    host: &HostFacts,
    native: KvCodec,
) -> Card {
    let c = with_preset(current, preset);
    Card {
        capability: capability(preset),
        refusal: validate(&c, geometry, host).err(),
        memory: estimate(&c, geometry, native).map_err(|e| match e {
            ContextError::Budget { needed, .. } => needed,
            _ => u64::MAX,
        }),
        active: current.preset == preset,
    }
}

macro_rules! settings {
    ($($v:ident = $id:literal, $label:literal);+ $(;)?) => {
        /// Everything that can be changed by hand.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Setting { $($v),+ }
        impl Setting {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];
            /// Stable name for profiles, requests and command lines.
            pub const fn id(self) -> &'static str { match self { $(Self::$v => $id),+ } }
            pub const fn label(self) -> &'static str { match self { $(Self::$v => $label),+ } }
            pub fn parse(id: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|s| s.id() == id)
            }
        }
    };
}
settings! {
    Requested = "context-length", "Requested history (tokens)";
    Window = "window", "Exact recent tokens";
    Sinks = "sinks", "First tokens kept exactly";
    Key = "kv-key", "Key precision";
    Value = "kv-value", "Value precision";
    Page = "page-size", "Page size (tokens)";
    Resident = "context-budget-mib", "Memory budget (MiB)";
    Cold = "cold-budget-mib", "Cold storage budget (MiB)";
    Storage = "context-storage", "Where cold pages are kept";
    Retrieval = "retrieval", "How pages are chosen";
    TopK = "top-k-pages", "Pages read per layer";
    Refresh = "refresh-interval", "Tokens between choices";
    Prefetch = "prefetch", "Pages read ahead";
    Factual = "factual", "Factual memory";
    Orbital = "orbital-kib", "Factual memory budget (KiB)";
    Persistence = "persistence", "Saving the session";
    Checkpoint = "checkpoint-interval", "Tokens between automatic saves";
    WriteBudget = "write-budget-mib", "Storage writes per million tokens (MiB, 0 = no limit)";
}

/// A value to show: a number, or a choice by its stable name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingValue {
    Number(u64),
    Choice(&'static str),
}

impl Setting {
    /// Whether it has any effect in this configuration.
    pub fn relevant(self, c: &ContextConfig) -> bool {
        let paged = c.retrieval != RetrievalPolicy::Disabled;
        let managed = !c.is_native();
        let choosing = paged && c.retrieval != RetrievalPolicy::All;
        match self {
            Self::Requested | Self::Resident | Self::Persistence | Self::Factual => true,
            Self::Key | Self::Value => c.attention == AttentionPolicy::Dense || paged,
            Self::Window | Self::Sinks => {
                managed && (c.attention != AttentionPolicy::Dense || paged)
            }
            Self::Page | Self::Storage | Self::Prefetch => paged,
            Self::Retrieval => paged,
            Self::Cold | Self::WriteBudget => paged && c.storage != StorageBackend::Ram,
            Self::TopK | Self::Refresh => choosing,
            Self::Orbital => c.factual != FactualMemory::Disabled,
            Self::Checkpoint => c.persistence == Persistence::Automatic,
        }
    }

    pub fn get(self, c: &ContextConfig) -> SettingValue {
        use SettingValue::{Choice, Number};
        let p = &c.params;
        match self {
            Self::Requested => Number(p.requested_tokens),
            Self::Window => Number(p.window.into()),
            Self::Sinks => Number(p.sinks.into()),
            Self::Key => Choice(c.key.name()),
            Self::Value => Choice(c.value.name()),
            Self::Page => Number(p.page_tokens.into()),
            Self::Resident => Number(p.resident_budget / MIB),
            Self::Cold => Number(p.cold_budget / MIB),
            Self::Storage => Choice(c.storage.name()),
            Self::Retrieval => Choice(c.retrieval.name()),
            Self::TopK => Number(p.top_k_pages.into()),
            Self::Refresh => Number(p.refresh_interval.into()),
            Self::Prefetch => Number(p.prefetch_depth.into()),
            Self::Factual => Choice(c.factual.name()),
            Self::Orbital => Number(p.orbital_budget / 1024),
            Self::Persistence => Choice(c.persistence.name()),
            Self::Checkpoint => Number(p.checkpoint_interval.into()),
            Self::WriteBudget => Number(p.write_budget_per_mtok / MIB),
        }
    }

    /// Reads a value as typed. `false` leaves the configuration alone.
    /// Whether the result can run is for [`validate`] to say.
    pub fn set(self, c: &mut ContextConfig, text: &str) -> bool {
        let number = text.parse::<u64>().ok();
        let small = number.and_then(|n| u32::try_from(n).ok());
        let p = &mut c.params;
        macro_rules! put {
            ($slot:expr, $value:expr) => {
                match $value {
                    Some(v) => {
                        $slot = v;
                        true
                    }
                    None => false,
                }
            };
        }
        match self {
            Self::Requested => put!(p.requested_tokens, number),
            Self::Window => put!(p.window, small),
            Self::Sinks => put!(p.sinks, small),
            Self::Key => put!(c.key, KvPrecision::parse(text)),
            Self::Value => put!(c.value, KvPrecision::parse(text)),
            Self::Page => put!(p.page_tokens, small.filter(|n| PAGE_SIZES.contains(n))),
            Self::Resident => put!(p.resident_budget, number.and_then(|n| n.checked_mul(MIB))),
            Self::Cold => put!(p.cold_budget, number.and_then(|n| n.checked_mul(MIB))),
            Self::Storage => match StorageBackend::parse(text) {
                Some(v) => {
                    c.set_storage(v);
                    true
                }
                None => false,
            },
            Self::Retrieval => put!(c.retrieval, RetrievalPolicy::parse(text)),
            Self::TopK => put!(p.top_k_pages, small),
            Self::Refresh => put!(p.refresh_interval, small.filter(|n| *n > 0)),
            Self::Prefetch => put!(p.prefetch_depth, small),
            Self::Factual => put!(c.factual, FactualMemory::parse(text)),
            Self::Orbital => put!(p.orbital_budget, number.and_then(|n| n.checked_mul(1024))),
            Self::Persistence => put!(c.persistence, Persistence::parse(text)),
            Self::Checkpoint => put!(p.checkpoint_interval, small.filter(|n| *n > 0)),
            Self::WriteBudget => {
                put!(
                    p.write_budget_per_mtok,
                    number.and_then(|n| n.checked_mul(MIB))
                )
            }
        }
    }

    /// The next value up or down, for screens without a keyboard.
    pub fn step(self, c: &mut ContextConfig, up: bool) {
        let around = |n: u64, least: u64, most: u64| {
            let to = if up { n.saturating_mul(2) } else { n / 2 };
            to.clamp(least, most)
        };
        fn turn<T: Copy + PartialEq>(all: &[T], now: T, up: bool) -> T {
            let i = all.iter().position(|v| *v == now).unwrap_or(0);
            all[(i + if up { 1 } else { all.len() - 1 }) % all.len()]
        }
        let p = &mut c.params;
        let u = |n: u32, least: u64, most: u64| around(n.into(), least, most) as u32;
        let on = |n: u32, most: u64| match (n, up) {
            (0, true) => 1,
            (1, false) => 0,
            _ => around(n.into(), 0, most) as u32,
        };
        match self {
            Self::Requested => p.requested_tokens = around(p.requested_tokens, 512, 1 << 30),
            Self::Window => p.window = u(p.window, 256, 1 << 20),
            Self::Sinks => p.sinks = on(p.sinks, 4096),
            Self::Key => c.key = turn(KvPrecision::ALL, c.key, up),
            Self::Value => c.value = turn(KvPrecision::ALL, c.value, up),
            Self::Page => p.page_tokens = u(p.page_tokens, 16, 256),
            Self::Resident => p.resident_budget = around(p.resident_budget, 16 * MIB, 1 << 36),
            Self::Cold => p.cold_budget = around(p.cold_budget, 16 * MIB, 1 << 40),
            Self::Storage => c.set_storage(turn(StorageBackend::ALL, c.storage, up)),
            Self::Retrieval => c.retrieval = turn(&RetrievalPolicy::ALL[1..], c.retrieval, up),
            Self::TopK => p.top_k_pages = u(p.top_k_pages, 1, 64),
            Self::Refresh => p.refresh_interval = u(p.refresh_interval, 1, 32),
            Self::Prefetch => p.prefetch_depth = on(p.prefetch_depth, 256),
            Self::Factual => c.factual = turn(FactualMemory::ALL, c.factual, up),
            Self::Orbital => p.orbital_budget = around(p.orbital_budget, 64 << 10, 64 * MIB),
            Self::Persistence => c.persistence = turn(Persistence::ALL, c.persistence, up),
            Self::Checkpoint => p.checkpoint_interval = u(p.checkpoint_interval, 256, 1 << 20),
            Self::WriteBudget => {
                p.write_budget_per_mtok = match (p.write_budget_per_mtok, up) {
                    (0, true) => 64 * MIB,
                    (n, false) if n <= 64 * MIB => 0,
                    (n, _) => around(n, 0, 1 << 40),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_shown_can_be_read_back_and_steps_stay_valid() {
        for &preset in ContextPreset::ALL {
            for &s in Setting::ALL {
                let mut c = ContextConfig::preset(preset);
                assert_eq!(Setting::parse(s.id()), Some(s));
                for up in [true, true, false, false, false, true] {
                    s.step(&mut c, up);
                    let shown = match s.get(&c) {
                        SettingValue::Number(n) => std::format!("{n}"),
                        SettingValue::Choice(n) => n.into(),
                    };
                    let mut back = c;
                    assert!(s.set(&mut back, &shown), "{s:?} {shown}");
                    assert_eq!(back, c);
                }
                let before = c;
                assert!(!s.set(&mut c, "no such value"));
                assert_eq!(c, before);
            }
        }
    }
}
