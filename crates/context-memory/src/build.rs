//! From a configuration to a running context.

use alloc::boxed::Box;

use compute::kv::KvCodec;

use crate::config::{AttentionPolicy, ContextConfig, ModelGeometry, RetrievalPolicy};
use crate::estimate::{fit, Fit};
use crate::manager::{Hot, ManagedContext, ManagerSpec};
use crate::page::{PageIdentity, PageStore, RamPageStore};
use crate::tiers::{PageConfig, Tiers};
use crate::ContextError;

fn small(n: u64) -> Result<usize, ContextError> {
    usize::try_from(n).map_err(|_| ContextError::Invalid("size overflow"))
}

/// The exact part of a configuration.
pub fn hot(c: &ContextConfig) -> Result<Hot, ContextError> {
    let p = &c.params;
    let paged = c.retrieval != RetrievalPolicy::Disabled;
    if c.attention == AttentionPolicy::Dense && !paged {
        return Ok(Hot {
            sinks: 0,
            window: small(p.requested_tokens)?,
            step: 1,
            dense: true,
        });
    }
    Ok(Hot {
        sinks: p.sinks as usize,
        window: p.window as usize,
        step: if paged { p.page_tokens as usize } else { 1 },
        dense: false,
    })
}

/// Allocates what `config` asks for, no more than [`fit`] says. `store` holds
/// cold pages; without one they stay in memory, within the resident budget.
/// The caller has run [`crate::caps::validate`].
pub fn build(
    config: &ContextConfig,
    geometry: &ModelGeometry,
    mut spec: ManagerSpec,
    identity: PageIdentity,
    store: Option<Box<dyn PageStore>>,
) -> Result<(ManagedContext, Fit), ContextError> {
    let native: KvCodec = spec.window_key;
    let fit = fit(config, geometry, native)?;
    let p = &config.params;
    let hot = hot(config)?;
    if hot.dense {
        spec.window_key = config.key.codec().unwrap_or(native);
        spec.window_value = config.value.codec().unwrap_or(native);
        return Ok((ManagedContext::new(spec, hot)?, fit));
    }
    let pages = if config.retrieval == RetrievalPolicy::Disabled {
        None
    } else {
        let cfg = PageConfig {
            page_tokens: p.page_tokens as usize,
            key: config.key.codec().unwrap_or(native),
            value: config.value.codec().unwrap_or(native),
            frames: small(fit.page_frames)?,
            index_entries: small(fit.index_entries.max(1))?,
            policy: config.retrieval,
            top_k: p.top_k_pages as usize,
            refresh: p.refresh_interval.max(1) as usize,
            prefetch: p.prefetch_depth as usize,
            identity,
        };
        let store = store.unwrap_or_else(|| Box::new(RamPageStore::new(fit.ram_cold_bytes)));
        Some((cfg, store))
    };
    let tiers = match pages {
        Some((cfg, store)) => Some(Tiers::new(&spec, cfg, store, hot.step)?),
        None => None,
    };
    Ok((ManagedContext::with_tiers(spec, hot, tiers)?, fit))
}
