//! What a configuration costs in memory and storage, before anything is
//! allocated. Every size is checked: an overflow is an error, never a small
//! number that looks like it fits.
//!
//! See `docs/phase61/CONTRACTS.md`.

use compute::kv::KvCodec;

use crate::config::{
    AttentionPolicy, ContextConfig, KvPrecision, ModelGeometry, RetrievalPolicy, StorageBackend,
    MIB,
};
use crate::index::PageIndex;
use crate::page::PAGE_HEADER_BYTES;
use crate::ContextError;

/// Largest chunk of one forward pass.
pub const CHUNK: u64 = 128;

/// The index merges neighbours when full, so this many entries are enough to
/// run; more make it sharper.
const MIN_INDEX_ENTRIES: u64 = 64;

/// More entries than this cost more to compare on every selection than their
/// sharper bounds are worth; the index merges its oldest pages instead.
const MAX_INDEX_ENTRIES: u64 = 1024;

/// Bookkeeping of a resident page.
const FRAME_BYTES: u64 = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetProfile {
    Constrained,
    Balanced,
    Extended,
}

impl BudgetProfile {
    pub const ALL: [Self; 3] = [Self::Constrained, Self::Balanced, Self::Extended];

    pub const fn bytes(self) -> u64 {
        match self {
            Self::Constrained => 64 * MIB,
            Self::Balanced => 128 * MIB,
            Self::Extended => 256 * MIB,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Constrained => "constrained",
            Self::Balanced => "balanced",
            Self::Extended => "extended",
        }
    }
}

/// Bytes by use. `resident` is the sum of everything from `window` to
/// `runtime_overhead`; it leaves out `weights` and the session's inference
/// scratch. Cold pages of the RAM backend are part of `pages`. `storage` is
/// only bytes on a storage backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    pub weights: u64,
    pub window: u64,
    pub pages: u64,
    pub extent_buffer: u64,
    pub index: u64,
    pub prefetch: u64,
    pub scratch: u64,
    pub orbital: u64,
    pub runtime_overhead: u64,
    pub storage: u64,
    pub resident: u64,
}

impl MemoryEstimate {
    /// Free memory left once the resident state is allocated. Weights are
    /// taken as already loaded.
    pub fn remaining(&self, free_ram: u64) -> Result<u64, ContextError> {
        free_ram
            .checked_sub(self.resident)
            .ok_or(ContextError::Budget {
                needed: self.resident,
                allowed: free_ram,
            })
    }

    fn total(mut self) -> Result<Self, ContextError> {
        self.resident = sum(&[
            self.window,
            self.pages,
            self.extent_buffer,
            self.index,
            self.prefetch,
            self.scratch,
            self.orbital,
            self.runtime_overhead,
        ])?;
        Ok(self)
    }
}

/// What `fit` chose. Nothing here is applied behind the caller's back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fit {
    pub config: ContextConfig,
    pub page_frames: u64,
    /// Index entries per slot.
    pub index_entries: u64,
    /// Quota of the RAM page store; 0 for other backends.
    pub ram_cold_bytes: u64,
    /// Tokens of the requested history that can be held.
    pub history_tokens: u64,
    pub estimate: MemoryEstimate,
}

/// Tokens the window grows by.
const WINDOW_BLOCK: u64 = crate::manager::BLOCK as u64;

const OVERFLOW: ContextError = ContextError::Invalid("size overflow");

fn mul(parts: &[u64]) -> Result<u64, ContextError> {
    parts
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b))
        .ok_or(OVERFLOW)
}

fn sum(parts: &[u64]) -> Result<u64, ContextError> {
    parts
        .iter()
        .try_fold(0u64, |a, &b| a.checked_add(b))
        .ok_or(OVERFLOW)
}

/// Whether pages are chosen by their keys, which needs the index.
fn has_index(r: RetrievalPolicy) -> bool {
    !matches!(
        r,
        RetrievalPolicy::Disabled
            | RetrievalPolicy::All
            | RetrievalPolicy::Recency
            | RetrievalPolicy::Keys
    )
}

fn row_bytes(p: KvPrecision, native: KvCodec, head_dim: u64) -> Result<u64, ContextError> {
    let codec = p.codec().unwrap_or(native);
    if !codec.is_valid() {
        return Err(ContextError::Invalid("kv codec"));
    }
    // Bounded so that `row_bytes` itself cannot overflow.
    let dims = u32::try_from(head_dim).map_err(|_| OVERFLOW)?;
    Ok(codec.row_bytes(dims as usize) as u64)
}

fn page_layout_page_bytes(
    kv_heads: u64,
    page_tokens: u64,
    key_row: u64,
    value_row: u64,
) -> Result<u64, ContextError> {
    let payload = mul(&[kv_heads, page_tokens, sum(&[key_row, value_row])?])?;
    sum(&[PAGE_HEADER_BYTES as u64, payload])
}

fn size(n: u64) -> Result<usize, ContextError> {
    usize::try_from(n).map_err(|_| OVERFLOW)
}

fn page_index_plan_bytes(
    slots: u64,
    kv_heads: u64,
    head_dim: u64,
    entries: u64,
) -> Result<u64, ContextError> {
    PageIndex::plan_bytes(
        size(slots)?,
        size(kv_heads)?,
        size(head_dim)?,
        size(entries)?,
    )
}

/// The parts that must exist, plus what the cold history would take.
struct Plan {
    least: MemoryEstimate,
    /// Zero when nothing is paged.
    page_bytes: u64,
    extent_bytes: u64,
    cold_extents: u64,
    frames: u64,
    frames_most: u64,
    /// Pages of all slots that the requested history can have.
    pages_most: u64,
    entries: u64,
}

fn plan(c: &ContextConfig, g: &ModelGeometry, native: KvCodec) -> Result<Plan, ContextError> {
    let p = &c.params;
    let slots = u64::from(g.attn_layers);
    let kv = u64::from(g.kv_heads);
    let dim = u64::from(g.head_dim);
    let mut e = MemoryEstimate {
        weights: g.weights_bytes,
        orbital: if c.factual == crate::config::FactualMemory::Disabled {
            0
        } else {
            p.orbital_budget
        },
        ..MemoryEstimate::default()
    };
    let mut out = Plan {
        least: e,
        page_bytes: 0,
        extent_bytes: 0,
        cold_extents: 0,
        frames: 0,
        frames_most: 0,
        pages_most: 0,
        entries: 0,
    };
    if c.is_native() {
        // One contiguous cache for the whole requested history.
        let rows = sum(&[
            row_bytes(c.key, native, dim)?,
            row_bytes(c.value, native, dim)?,
        ])?;
        e.window = mul(&[slots, p.requested_tokens, kv, rows])?;
        out.least = e.total()?;
        return Ok(out);
    }
    let exact = sum(&[u64::from(p.sinks), u64::from(p.window)])?;
    let native_row = row_bytes(KvPrecision::Native, native, dim)?;
    // The ring also holds a chunk, and a page's worth on its way out.
    let step = if c.retrieval != RetrievalPolicy::Disabled {
        u64::from(p.page_tokens)
    } else {
        1
    };
    let ring = if c.attention == AttentionPolicy::Dense && c.retrieval == RetrievalPolicy::Disabled
    {
        p.requested_tokens
    } else {
        sum(&[exact, step, CHUNK])?
    };
    // A dense window is itself in the chosen precision.
    let (key_row, value_row) = if ring == p.requested_tokens {
        (
            row_bytes(c.key, native, dim)?,
            row_bytes(c.value, native, dim)?,
        )
    } else {
        (native_row, native_row)
    };
    // Rows are allocated in blocks as tokens come, and no more than the
    // requested length comes.
    let blocks = p.requested_tokens.div_ceil(WINDOW_BLOCK);
    let held = ring.min(sum(&[mul(&[blocks, WINDOW_BLOCK])?, u64::from(p.sinks)])?);
    e.window = mul(&[slots, held, kv, sum(&[key_row, value_row])?])?;
    // Outputs of one chunk with their softmax state, the tokens on their way
    // out and the queries that choose pages.
    e.scratch = sum(&[
        mul(&[CHUNK, u64::from(g.heads), sum(&[dim, 2])?, 4])?,
        mul(&[step, kv, dim, 8])?,
        mul(&[4, u64::from(g.heads), dim, 4])?,
    ])?;
    if c.retrieval != RetrievalPolicy::Disabled {
        let page_tokens = u64::from(p.page_tokens);
        if page_tokens == 0 {
            return Err(ContextError::Invalid("page size"));
        }
        out.page_bytes = page_layout_page_bytes(
            kv,
            page_tokens,
            row_bytes(c.key, native, dim)?,
            row_bytes(c.value, native, dim)?,
        )?;
        out.extent_bytes = mul(&[slots, out.page_bytes])?;
        let held = sum(&[u64::from(p.sinks), u64::from(p.window)])?;
        out.cold_extents = p
            .requested_tokens
            .checked_sub(held)
            .map_or(0, |cold| cold.div_ceil(page_tokens));
        // One slot is attended at a time; holding every slot's choice saves reads.
        out.frames = u64::from(p.top_k_pages).max(1);
        out.frames_most = mul(&[out.frames, slots.max(1)])?;
        // A frame is allocated for a page; short histories have few or none.
        out.pages_most = mul(&[out.cold_extents, slots])?;
        // Pages in memory are read where they are.
        if c.storage == StorageBackend::Ram {
            out.frames = out.frames_most;
        } else {
            e.pages = mul(&[out.frames.min(out.pages_most), out.page_bytes])?;
        }
        e.extent_buffer = sum(&[out.extent_bytes, out.page_bytes])?;
        e.prefetch = mul(&[u64::from(p.prefetch_depth), sum(&[out.page_bytes, 64])?])?;
        if has_index(c.retrieval) {
            // One entry even where the window holds all: the length is a
            // request, and the index has no empty form.
            out.entries = out.cold_extents.clamp(1, MIN_INDEX_ENTRIES);
            e.index = page_index_plan_bytes(slots, kv, dim, out.entries)?;
        }
        // The list of extents held and the frame table.
        e.runtime_overhead = sum(&[
            mul(&[out.cold_extents, 48])?,
            mul(&[out.frames_most, FRAME_BYTES])?,
            mul(&[slots, 1100])?,
        ])?;
        if c.storage != StorageBackend::Ram {
            e.storage = mul(&[out.cold_extents, out.extent_bytes])?.min(p.cold_budget);
        }
    }
    out.least = e.total()?;
    Ok(out)
}

/// Bytes of RAM cold pages: the requested history, within the cold budget and
/// what the resident budget has left. Whole extents only.
fn ram_cold(c: &ContextConfig, plan: &Plan, used: u64) -> Result<u64, ContextError> {
    if c.storage != StorageBackend::Ram || plan.extent_bytes == 0 {
        return Ok(0);
    }
    let room = c
        .params
        .resident_budget
        .checked_sub(used)
        .map_or(0, |r| r.min(c.params.cold_budget));
    let extents = (room / plan.extent_bytes).min(plan.cold_extents);
    mul(&[extents, plan.extent_bytes])
}

/// The state without which the configuration cannot run, whatever the budget.
/// RAM cold pages are not in it.
pub fn minimum(
    config: &ContextConfig,
    geometry: &ModelGeometry,
    session_native: KvCodec,
) -> Result<MemoryEstimate, ContextError> {
    Ok(plan(config, geometry, session_native)?.least)
}

fn within(needed: u64, allowed: u64) -> Result<(), ContextError> {
    if needed > allowed {
        return Err(ContextError::Budget { needed, allowed });
    }
    Ok(())
}

/// The minimum state plus the RAM cold pages that fit, or `Budget` when the
/// minimum alone is over `resident_budget`. `Auto` as a preset is costed by
/// its axes like any other.
pub fn estimate(
    config: &ContextConfig,
    geometry: &ModelGeometry,
    session_native: KvCodec,
) -> Result<MemoryEstimate, ContextError> {
    let plan = plan(config, geometry, session_native)?;
    let mut e = plan.least;
    within(e.resident, config.params.resident_budget)?;
    e.pages = sum(&[e.pages, ram_cold(config, &plan, e.resident)?])?;
    e.total()
}

/// Grows page frames, then index entries, then the RAM cold quota into the
/// budget, and says what it chose. The configuration comes back unchanged.
pub fn fit(
    config: &ContextConfig,
    geometry: &ModelGeometry,
    session_native: KvCodec,
) -> Result<Fit, ContextError> {
    let plan = plan(config, geometry, session_native)?;
    let budget = config.params.resident_budget;
    let mut e = plan.least;
    within(e.resident, budget)?;
    let (mut frames, mut entries) = (plan.frames, plan.entries);
    if let Some(fitting) = (budget - e.resident).checked_div(plan.page_bytes) {
        let ram = config.storage == StorageBackend::Ram;
        let most = plan.frames_most.min(plan.pages_most.max(frames));
        let more = if ram { 0 } else { fitting.min(most - frames) };
        frames += more;
        e.pages = sum(&[e.pages, mul(&[more, plan.page_bytes])?])?;
        e = e.total()?;
        if entries != 0 {
            let slots = u64::from(geometry.attn_layers);
            let kv = u64::from(geometry.kv_heads);
            let dim = u64::from(geometry.head_dim);
            let one = page_index_plan_bytes(slots, kv, dim, entries + 1)?
                .saturating_sub(page_index_plan_bytes(slots, kv, dim, entries)?)
                .max(1);
            // An entry for a page that has no room is of no use.
            let each = if ram {
                sum(&[one, plan.extent_bytes])?
            } else {
                one
            };
            let room = budget - e.resident;
            let held = if ram {
                // The entries there are already cover the first pages.
                let covered = mul(&[entries, plan.extent_bytes])?.min(room);
                covered / plan.extent_bytes + (room - covered) / each
            } else {
                entries + room / each
            };
            let most = plan.cold_extents.min(MAX_INDEX_ENTRIES);
            entries = held.min(most).max(entries);
            e.index = page_index_plan_bytes(slots, kv, dim, entries)?;
            e = e.total()?;
        }
    }
    let cold = ram_cold(config, &plan, e.resident)?;
    e.pages = sum(&[e.pages, cold])?;
    e = e.total()?;
    let p = &config.params;
    let stored = if config.storage == StorageBackend::Ram {
        cold
    } else {
        e.storage
    };
    let exact = sum(&[u64::from(p.sinks), u64::from(p.window)])?;
    let history_tokens = match stored.checked_div(plan.extent_bytes) {
        Some(kept) => {
            sum(&[exact, mul(&[kept, u64::from(p.page_tokens)])?])?.min(p.requested_tokens)
        }
        None if config.is_native() => p.requested_tokens,
        // Without pages only the exact tokens remain.
        None => p.requested_tokens.min(exact),
    };
    Ok(Fit {
        config: *config,
        page_frames: frames,
        index_entries: entries,
        ram_cold_bytes: cold,
        history_tokens,
        estimate: e,
    })
}
