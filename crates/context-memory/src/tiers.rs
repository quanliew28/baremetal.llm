//! What lies behind the exact window: quantized pages with a bounded index.
//!
//! Every token has one place. It leaves the window into a page; a page that has
//! to go is counted as dropped. So pages cover the older tokens and the ring the
//! newest, and no token is read twice in one step. Pages that were not selected
//! are simply not read.

use alloc::boxed::Box;
use alloc::vec::Vec;

use compute::kv::{decode_row, encode_row, KvCodec};
use compute::Backend;
use storage_api::StorageError;

use crate::attend::Segment;
use crate::config::RetrievalPolicy;
use crate::index::PageIndex;
use crate::manager::ManagerSpec;
use crate::metrics::ContextMetrics;
use crate::page::{
    open_page, seal_page, FramePool, PageIdentity, PageLayout, PageStore, RamPageStore,
    StorageKind, PAGE_HEADER_BYTES,
};
use crate::prefetch::Prefetcher;
use crate::session::{Container, Crc, Source, Writer, PAGES, TIERS};
use crate::{try_vec, ContextError};

/// Most pages one layer attends to in a step, unless it reads all.
pub const MAX_SELECTED: usize = 64;
/// Tokens of a chunk whose queries choose the pages.
pub const PICKED: usize = 4;
/// Pages known to be missing, for exact attention over the rest.
const MAX_HOLES: usize = 64;
/// Extents dropped to make room for one before giving up on it.
const MAX_EVICTIONS: usize = 2;

/// How the cold part is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageConfig {
    pub page_tokens: usize,
    pub key: KvCodec,
    pub value: KvCodec,
    /// Pages resident at once, over all layers.
    pub frames: usize,
    pub index_entries: usize,
    pub policy: RetrievalPolicy,
    pub top_k: usize,
    pub refresh: usize,
    /// Buffers of the read-ahead ring; 0 reads when a page is needed.
    pub prefetch: usize,
    pub identity: PageIdentity,
}

impl PageConfig {
    pub fn layout(&self, spec: &ManagerSpec) -> Result<PageLayout, ContextError> {
        let small = |n: usize| u16::try_from(n).map_err(|_| ContextError::Invalid("page layout"));
        let layout = PageLayout {
            slots: small(paged_slots(spec))?,
            kv_heads: small(spec.kv_heads)?,
            head_dim: small(spec.head_dim)?,
            page_tokens: small(self.page_tokens)?,
            key: self.key,
            value: self.value,
        };
        if layout.is_valid() {
            Ok(layout)
        } else {
            Err(ContextError::Invalid("page layout"))
        }
    }

    fn indexed(&self) -> bool {
        !matches!(
            self.policy,
            RetrievalPolicy::Disabled
                | RetrievalPolicy::All
                | RetrievalPolicy::Recency
                | RetrievalPolicy::Keys
        )
    }
}

/// Layers that look further back than their own window.
pub fn paged_slots(spec: &ManagerSpec) -> usize {
    spec.slots.iter().filter(|s| s.window.is_none()).count()
}

/// One layer's choice of pages, and the one that will follow it once read.
#[derive(Clone, Copy, Debug)]
struct Choice {
    now: [u64; MAX_SELECTED],
    count: usize,
    next: [u64; MAX_SELECTED],
    next_count: usize,
    /// The next choice is taken at this position at the latest.
    deadline: Option<usize>,
    due: usize,
}

#[derive(Debug)]
struct Pages {
    cfg: PageConfig,
    layout: PageLayout,
    store: Box<dyn PageStore>,
    index: Option<PageIndex>,
    pool: FramePool,
    ahead: Option<Prefetcher>,
    /// The extent being sealed.
    extent: Vec<u8>,
    /// `Keys`: one per page held.
    shares: Vec<PageShare>,
    /// `Keys`: scores of one page's rows.
    row_scores: Vec<f32>,
    /// One page read back to be saved or indexed.
    back: Vec<u8>,
    choices: Vec<Choice>,
    /// Pages held: `first..next`.
    first: u64,
    next: u64,
    holes: Vec<u64>,
    hits: u64,
    misses: u64,
    selections: u64,
    errors: u64,
}

/// What `Keys` knows of a page.
#[derive(Clone, Copy, Debug, Default)]
struct PageShare {
    /// This query's best row, and the sum of `exp(row - best)`.
    top: f32,
    sum: f32,
    /// Shares of attention over all queries so far.
    total: f32,
}

/// Chooses the pages that would get the most attention, summed over the
/// queries' shares, from the keys the pages hold. Writes them ascending and
/// returns how many. Pages that cannot be looked at have no share.
#[allow(clippy::too_many_arguments)]
fn by_keys(
    layout: &PageLayout,
    store: &dyn PageStore,
    slot: usize,
    pages: core::ops::Range<u64>,
    (queries, heads, scale): (&[f32], usize, f32),
    (shares, scores): (&mut Vec<PageShare>, &mut Vec<f32>),
    backend: &dyn Backend,
    out: &mut [u64],
) -> usize {
    let d = usize::from(layout.head_dim);
    let n = (pages.end - pages.start) as usize;
    shares.clear();
    // Bounded by the pages the store may hold; grows with them, not per token.
    if shares.try_reserve(n).is_err() {
        return 0;
    }
    shares.resize(n, PageShare::default());
    let per = heads / usize::from(layout.kv_heads);
    for (h, q) in queries.chunks_exact(d).enumerate() {
        let keys = layout.key_range(h % heads / per);
        let at = slot * layout.page_bytes() + PAGE_HEADER_BYTES + keys.start;
        let mut best = f32::NEG_INFINITY;
        for (page, s) in pages.clone().zip(shares.iter_mut()) {
            s.top = f32::NEG_INFINITY;
            let Some(rows) = store.view(page, at, keys.len()) else {
                continue;
            };
            backend.kv_scores(layout.key, q, rows, scale, scores);
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if top.is_finite() {
                s.sum = scores.iter().map(|&x| compute::math::expf(x - top)).sum();
                s.top = top;
                best = best.max(top);
            }
        }
        if best == f32::NEG_INFINITY {
            continue;
        }
        let of = |s: &PageShare| s.sum * compute::math::expf(s.top - best);
        let all: f32 = shares.iter().map(of).sum();
        for s in shares.iter_mut() {
            s.total += of(s) / all;
        }
    }
    let mut taken = 0;
    while taken < out.len().min(n) {
        // The newer page first where equal.
        let mut top = 0;
        for i in 1..n {
            if shares[i].total >= shares[top].total {
                top = i;
            }
        }
        if shares[top].total <= 0.0 {
            break;
        }
        shares[top].total = -1.0;
        out[taken] = pages.start + top as u64;
        taken += 1;
    }
    out[..taken].sort_unstable();
    taken
}

/// See the module text.
#[derive(Debug)]
pub struct Tiers {
    pages: Pages,
    /// Layer to page slot; `None` for layers with a window of their own.
    map: Vec<Option<u16>>,
    kv_heads: usize,
    head_dim: usize,
    /// `tokens * kv_heads * head_dim`, keys and values, token by token.
    keys: Vec<f32>,
    values: Vec<f32>,
    /// Tokens that leave the window at a time.
    step: usize,
    dropped: u64,
    /// Set for the end of a prompt; see [`Self::read_all`].
    all: bool,
}

/// Rows leaving the window: layer, KV head and token to its key and value.
pub(crate) type RowSource<'a, 'r> = &'a dyn Fn(usize, usize, usize) -> (&'r [u8], &'r [u8]);

/// Bytes of the tiers by use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierBytes {
    pub frames: u64,
    pub index: u64,
    pub prefetch: u64,
    pub scratch: u64,
}

impl Tiers {
    pub fn plan_bytes(
        spec: &ManagerSpec,
        pages: &PageConfig,
        step: usize,
    ) -> Result<TierBytes, ContextError> {
        let mut out = TierBytes::default();
        let slots = paged_slots(spec);
        let many = |a: usize, b: usize| {
            a.checked_mul(b)
                .map(|n| n as u64)
                .ok_or(ContextError::Invalid("size overflow"))
        };
        let layout = pages.layout(spec)?;
        // 32 bytes of bookkeeping a frame at most.
        out.frames = many(pages.frames, layout.page_bytes() + 40)?;
        out.scratch += (layout.extent_bytes() + layout.page_bytes()) as u64
            + many(slots, size_of::<Choice>())?;
        out.prefetch = many(pages.prefetch, layout.page_bytes() + 64)?;
        if pages.indexed() {
            out.index =
                PageIndex::plan_bytes(slots, spec.kv_heads, spec.head_dim, pages.index_entries)?;
        }
        out.scratch += many(step, spec.kv_heads * spec.head_dim * 8)?;
        Ok(out)
    }

    /// `step` is how many tokens leave the window at a time: the page size.
    pub fn new(
        spec: &ManagerSpec,
        cfg: PageConfig,
        store: Box<dyn PageStore>,
        step: usize,
    ) -> Result<Self, ContextError> {
        let slots = paged_slots(spec);
        if slots == 0 {
            return Err(ContextError::Unsupported(
                "no layer of this model reads further back than its window",
            ));
        }
        let mut map = Vec::new();
        let mut n = 0;
        for s in &spec.slots {
            map.push(s.window.is_none().then_some(n));
            n += u16::from(s.window.is_none());
        }
        let layout = cfg.layout(spec)?;
        if cfg.page_tokens != step
            || cfg.top_k > MAX_SELECTED
            || cfg.refresh == 0
            || cfg.frames < cfg.top_k.max(1)
        {
            return Err(ContextError::Invalid("page settings"));
        }
        let mut holes = Vec::new();
        holes
            .try_reserve_exact(MAX_HOLES)
            .map_err(|_| ContextError::AllocFailed)?;
        let mut choices = Vec::new();
        for slot in 0..slots {
            choices.push(Choice::new(slot, &cfg));
        }
        let pages = Pages {
            index: if cfg.indexed() {
                Some(PageIndex::new(
                    slots,
                    spec.kv_heads,
                    spec.head_dim,
                    cfg.index_entries,
                )?)
            } else {
                None
            },
            pool: FramePool::new(cfg.frames, layout.page_bytes())?,
            ahead: match cfg.prefetch {
                0 => None,
                n => Some(Prefetcher::new(n, layout.page_bytes())?),
            },
            extent: try_vec(layout.extent_bytes())?,
            shares: Vec::new(),
            row_scores: try_vec(usize::from(layout.page_tokens))?,
            back: try_vec(layout.page_bytes())?,
            choices,
            cfg,
            layout,
            store,
            first: 0,
            next: 0,
            holes,
            hits: 0,
            misses: 0,
            selections: 0,
            errors: 0,
        };
        let row = spec.kv_heads * spec.head_dim;
        Ok(Self {
            pages,
            map,
            kv_heads: spec.kv_heads,
            head_dim: spec.head_dim,
            keys: try_vec(step * row)?,
            values: try_vec(step * row)?,
            step,
            dropped: 0,
            all: false,
        })
    }

    /// Takes the `step` tokens from `first` out of the window into a page.
    /// `rows` gives their stored rows.
    pub(crate) fn push(
        &mut self,
        spec: &ManagerSpec,
        first: usize,
        rows: RowSource<'_, '_>,
    ) -> Result<(), ContextError> {
        for layer in 0..self.map.len() {
            if let Some(slot) = self.map[layer] {
                self.gather(spec, layer, first, rows, slot)?;
                self.seal(slot, first)?;
            }
        }
        self.put()
    }

    /// Encodes rows into a slot's page, and leaves in `keys` and `values` what
    /// that page decodes to.
    fn gather(
        &mut self,
        spec: &ManagerSpec,
        layer: usize,
        first: usize,
        rows: RowSource<'_, '_>,
        slot: u16,
    ) -> Result<(), ContextError> {
        let (d, heads, step) = (self.head_dim, self.kv_heads, self.step);
        for h in 0..heads {
            for t in 0..step {
                let (k, v) = rows(layer, h, first + t);
                let at = (t * heads + h) * d;
                let (key, value) = (&mut self.keys[at..at + d], &mut self.values[at..at + d]);
                decode_row(spec.window_key, k, key);
                decode_row(spec.window_value, v, value);
                let p = &mut self.pages;
                let base = usize::from(slot) * p.layout.page_bytes() + PAGE_HEADER_BYTES;
                for (range, from, own, stored, data) in [
                    (p.layout.key_range(h), k, spec.window_key, p.layout.key, key),
                    (
                        p.layout.value_range(h),
                        v,
                        spec.window_value,
                        p.layout.value,
                        value,
                    ),
                ] {
                    let row = stored.row_bytes(d);
                    let to = &mut p.extent[base + range.start + t * row..][..row];
                    if own == stored {
                        to.copy_from_slice(from);
                    } else {
                        encode_row(stored, data, to);
                        decode_row(stored, to, data);
                    }
                }
            }
        }
        Ok(())
    }

    fn seal(&mut self, slot: u16, first: usize) -> Result<(), ContextError> {
        let (p, step) = (&mut self.pages, self.step);
        let size = p.layout.page_bytes();
        let page = p.next;
        seal_page(
            &p.layout,
            &p.cfg.identity,
            slot,
            page,
            first as u64,
            step as u16,
            &mut p.extent[usize::from(slot) * size..][..size],
        );
        if let Some(index) = &mut p.index {
            // The index wants one KV head after the other.
            let (d, heads) = (self.head_dim, self.kv_heads);
            for h in 0..heads {
                for t in 0..step {
                    let from = (t * heads + h) * d;
                    self.values[(h * step + t) * d..][..d]
                        .copy_from_slice(&self.keys[from..from + d]);
                }
            }
            index.insert(usize::from(slot), page, step, &self.values)?;
        }
        Ok(())
    }

    fn put(&mut self) -> Result<(), ContextError> {
        let step = self.step;
        let mut tries = 0;
        loop {
            let p = &mut self.pages;
            let page = p.next;
            match p.store.put_extent(page, &p.extent) {
                Ok(()) => {
                    p.next += 1;
                    return Ok(());
                }
                Err(ContextError::Storage(StorageError::QuotaExceeded))
                    if tries < MAX_EVICTIONS && p.first < p.next =>
                {
                    tries += 1;
                    self.evict()?;
                }
                Err(_) => {
                    // The session goes on without this page. Its place in the
                    // index stays; reading it is a miss.
                    p.errors += 1;
                    p.next += 1;
                    if p.holes.len() < MAX_HOLES {
                        p.holes.push(page);
                    }
                    self.dropped += step as u64;
                    return Ok(());
                }
            }
        }
    }

    /// Gives up the oldest page.
    fn evict(&mut self) -> Result<(), ContextError> {
        let p = &mut self.pages;
        let page = p.first;
        if !p.holes.contains(&page) {
            self.dropped += self.step as u64;
        }
        // A page that cannot be deleted still counts against the quota; the
        // caller stops after a few tries.
        if p.store.remove(page).is_err() {
            p.errors += 1;
        }
        for slot in 0..p.layout.slots {
            p.pool.remove(slot, page)?;
        }
        if let Some(a) = &mut p.ahead {
            a.forget(page);
        }
        p.holes.retain(|h| *h != page);
        p.first += 1;
        if let Some(index) = &mut p.index {
            index.remove_before(p.first);
        }
        Ok(())
    }

    /// Reads every page until told otherwise, where that is cheap enough: only
    /// with `Keys`, whose pages are in memory.
    pub(crate) fn read_all(&mut self, on: bool) {
        self.all = on && self.pages.cfg.policy == RetrievalPolicy::Keys;
    }

    /// Tokens that leave the window at a time.
    pub fn step(&self) -> usize {
        self.step
    }

    /// What worker threads may read while a round runs: a store only if it is
    /// in memory, as others need not be shareable between threads.
    pub(crate) fn view(&self) -> View<'_> {
        View {
            pool: &self.pages.pool,
            layout: &self.pages.layout,
            ram: self.pages.store.in_memory(),
            step: self.step,
        }
    }

    /// Whether [`Self::choose`] wants queries for this layer now.
    pub(crate) fn wants_choice(&self, layer: usize, pos: usize) -> bool {
        let p = &self.pages;
        match self.map[layer] {
            Some(slot) => {
                p.cfg.policy != RetrievalPolicy::All
                    && p.first < p.next
                    && pos >= p.choices[usize::from(slot)].due
            }
            None => false,
        }
    }

    /// Chooses the pages of a layer. With read-ahead the old choice stays
    /// until the new pages are read or half an interval has passed.
    pub(crate) fn choose(
        &mut self,
        layer: usize,
        pos: usize,
        queries: &[f32],
        heads: usize,
        scale: f32,
        backend: &dyn Backend,
    ) {
        let Some(slot) = self.map[layer] else {
            return;
        };
        let p = &mut self.pages;
        let c = &mut p.choices[usize::from(slot)];
        let k = p.cfg.top_k;
        let first = c.due == usize::from(slot) % p.cfg.refresh;
        c.due = if first {
            // From here on the layers take turns.
            pos + 1 + usize::from(slot) % p.cfg.refresh
        } else {
            pos + p.cfg.refresh
        };
        let n = match &mut p.index {
            Some(index) => index.select(
                usize::from(slot),
                queries,
                heads,
                p.cfg.policy,
                p.next,
                &mut c.next[..k],
            ),
            None if p.cfg.policy == RetrievalPolicy::Keys => by_keys(
                &p.layout,
                &*p.store,
                usize::from(slot),
                p.first..p.next,
                (queries, heads, scale),
                (&mut p.shares, &mut p.row_scores),
                backend,
                &mut c.next[..k],
            ),
            None => {
                let n = (p.next - p.first).min(k as u64);
                for (o, page) in c.next.iter_mut().zip(p.next - n..p.next) {
                    *o = page;
                }
                n as usize
            }
        };
        p.selections += 1;
        c.next_count = n;
        c.deadline = Some(pos);
        // Nothing to read ahead where pages are read in place.
        let ahead = p.ahead.as_mut().filter(|_| p.store.in_memory().is_none());
        if let Some(a) = ahead {
            if c.count > 0 {
                c.deadline = Some(pos + p.cfg.refresh / 2);
            }
            for &page in &c.next[..n] {
                if p.pool.lookup(slot, page).is_none() {
                    // A full ring is not an error: the page is read when needed.
                    let _ = a.request(slot, page);
                }
            }
        }
    }

    /// Reads ahead a little, and moves to the next choice when it is time.
    fn advance(&mut self, slot: u16, pos: usize) {
        let p = &mut self.pages;
        if let Some(a) = &mut p.ahead {
            a.poll(&mut *p.store, 1);
        }
        let c = &mut p.choices[usize::from(slot)];
        let Some(deadline) = c.deadline else { return };
        let waiting = p.ahead.as_ref().is_some_and(|a| a.pending() > 0);
        if pos >= deadline || !waiting {
            c.now = c.next;
            c.count = c.next_count;
            c.deadline = None;
        }
    }

    /// Pages this layer reads in this step, in ascending order.
    pub(crate) fn wanted(&mut self, layer: usize, pos: usize) -> Wanted {
        let Some(slot) = self.map[layer] else {
            return Wanted::None;
        };
        self.advance(slot, pos);
        let p = &self.pages;
        if self.all || p.cfg.policy == RetrievalPolicy::All {
            return Wanted::Run(p.first, p.next);
        }
        let c = &p.choices[usize::from(slot)];
        Wanted::List(c.now, c.count)
    }

    /// Makes one page resident and pins it. `Ok(None)` is a page that is not
    /// there: evicted since it was chosen, or unreadable where that may be
    /// tolerated.
    pub(crate) fn load(&mut self, layer: usize, page: u64) -> Result<Option<usize>, ContextError> {
        let Some(slot) = self.map[layer] else {
            return Ok(None);
        };
        let p = &mut self.pages;
        if page < p.first || p.holes.contains(&page) {
            return Ok(None);
        }
        let size = p.layout.page_bytes();
        let (store, ahead, layout, id) = (&mut p.store, &mut p.ahead, &p.layout, &p.cfg.identity);
        let mut hit = true;
        let at = usize::from(slot) * size;
        let got = if let Some(ram) = store.in_memory() {
            p.pool.get_or_check(slot, page, || {
                hit = false;
                let bytes = ram
                    .view(page, at, size)
                    .ok_or(ContextError::Corrupt("a page is missing"))?;
                open_page(layout, id, slot, page, bytes).map(|_| ())
            })
        } else {
            p.pool.get_or_load(slot, page, |buf| {
                hit = false;
                let ready = ahead.as_mut().and_then(|a| a.take(slot, page));
                match ready {
                    Some(Ok(bytes)) => buf.copy_from_slice(bytes),
                    _ => store.read(page, at, buf)?,
                }
                open_page(layout, id, slot, page, buf).map(|_| ())
            })
        };
        if hit {
            p.hits += 1;
        } else {
            p.misses += 1;
        }
        match got {
            Ok(frame) => {
                p.pool.pin(frame)?;
                Ok(Some(frame))
            }
            Err(e) if p.cfg.policy == RetrievalPolicy::All => Err(e),
            Err(ContextError::Invalid(why)) => Err(ContextError::Invalid(why)),
            Err(_) => {
                p.errors += 1;
                Ok(None)
            }
        }
    }

    pub(crate) fn unpin(&mut self, frame: usize) -> Result<(), ContextError> {
        self.pages.pool.unpin(frame)
    }

    /// Bytes the frames may still allocate.
    pub(crate) fn frame_bytes_to_come(&self) -> u64 {
        match self.pages.store.in_memory() {
            None => self.pages.pool.bytes_to_come(),
            Some(_) => 0,
        }
    }

    /// Pages that fit in one round of attention.
    pub(crate) fn round(&self) -> usize {
        self.pages.pool.frames().min(MAX_SELECTED)
    }

    /// Every page is chosen anew: the history changed.
    pub(crate) fn rechoose(&mut self) {
        let p = &mut self.pages;
        for (slot, c) in p.choices.iter_mut().enumerate() {
            *c = Choice::new(slot, &p.cfg);
        }
    }

    pub fn clear(&mut self) -> Result<(), ContextError> {
        self.rechoose();
        self.dropped = 0;
        let p = &mut self.pages;
        p.pool.clear();
        if let Some(a) = &mut p.ahead {
            a.cancel_all();
        }
        if let Some(i) = &mut p.index {
            i.remove_before(u64::MAX);
        }
        (p.first, p.next) = (0, 0);
        p.holes.clear();
        p.store.clear()
    }

    pub(crate) fn add_metrics(&self, m: &mut ContextMetrics) {
        m.dropped_tokens += self.dropped;
        m.scratch_bytes += ((self.keys.len() + self.values.len()) * 4) as u64;
        let p = &self.pages;
        let s = p.store.stats();
        m.page_bytes = p.pool.bytes();
        if p.store.kind() == StorageKind::Ram {
            m.page_bytes += s.bytes_held;
        } else {
            m.storage_bytes = s.bytes_held;
            m.storage_read = s.bytes_read;
            m.storage_written = s.bytes_written;
        }
        m.scratch_bytes += (p.extent.len()
            + p.back.len()
            + p.choices.len() * size_of::<Choice>()
            + p.holes.capacity() * 8) as u64;
        m.index_bytes = p.index.as_ref().map_or(0, PageIndex::bytes);
        if let Some(a) = &p.ahead {
            m.prefetch_bytes = a.bytes();
            m.prefetch_hits = a.hits();
        }
        m.pages_held = p.next - p.first;
        m.page_hits = p.hits;
        m.page_misses = p.misses;
        m.page_errors = p.errors;
        m.selections = p.selections;
    }
}

/// Most pages a saved table may name.
const MAX_SAVED_PAGES: u64 = 1 << 32;
const BAD: ContextError = ContextError::Corrupt("saved tiers");

/// The page table and counters of saved tiers.
struct SavedTiers {
    first: u64,
    next: u64,
    holes: Vec<u64>,
    counters: [u64; 4],
    choices: Vec<Choice>,
    dropped: u64,
}

fn count(r: &mut crate::session::Reader<'_>, most: usize) -> Result<usize, ContextError> {
    let n = r.u32()? as usize;
    if n > most {
        return Err(BAD);
    }
    Ok(n)
}

fn position(v: u64) -> Result<usize, ContextError> {
    usize::try_from(v).map_err(|_| BAD)
}

fn optional(w: &mut Writer<'_, '_>, v: Option<usize>) -> Result<(), ContextError> {
    w.u8(u8::from(v.is_some()))?;
    w.u64(v.unwrap_or(0) as u64)
}

fn read_optional(r: &mut crate::session::Reader<'_>) -> Result<Option<usize>, ContextError> {
    let some = r.u8()?;
    let v = position(r.u64()?)?;
    match some {
        0 => Ok(None),
        1 => Ok(Some(v)),
        _ => Err(BAD),
    }
}

/// Saving and restoring, see [`crate::session`].
impl Tiers {
    pub(crate) fn page_kind(&self) -> StorageKind {
        self.pages.store.kind()
    }

    pub(crate) fn page_range(&self) -> (u64, u64) {
        (self.pages.first, self.pages.next)
    }

    /// What a saved page table must agree on.
    fn page_shape(p: &Pages) -> [u64; 10] {
        let id = &p.cfg.identity;
        [
            u64::from(p.layout.slots),
            u64::from(p.layout.page_tokens),
            p.layout.page_bytes() as u64,
            p.cfg.top_k as u64,
            p.cfg.refresh as u64,
            id.session,
            id.model,
            u64::from(id.sequence),
            u64::from(id.rope),
            u64::from(p.store.kind() == StorageKind::Ram),
        ]
    }

    /// Takes the newest choice of pages and empties what was read ahead, so
    /// that a restored session continues exactly as this one does.
    fn settle(&mut self) {
        let p = &mut self.pages;
        let Some(ahead) = &mut p.ahead else { return };
        ahead.cancel_all();
        p.pool.clear();
        for c in &mut p.choices {
            if c.deadline.take().is_some() {
                c.now = c.next;
                c.count = c.next_count;
            }
        }
    }

    pub(crate) fn export_state(&mut self, w: &mut Writer<'_, '_>) -> Result<(), ContextError> {
        self.settle();
        let p = &self.pages;
        let mut len = 8 + 10 * 8 + 2 * 8 + 4 + 8 * p.holes.len() + 4 * 8;
        for c in &p.choices {
            len += 4 + 8 * c.count + 4 + 8 * c.next_count + 9 + 8;
        }
        w.begin(TIERS, len as u64)?;
        w.u64(self.dropped)?;
        for n in Self::page_shape(p) {
            w.u64(n)?;
        }
        w.u64(p.first)?;
        w.u64(p.next)?;
        w.u32(p.holes.len() as u32)?;
        for &h in &p.holes {
            w.u64(h)?;
        }
        for n in [p.hits, p.misses, p.selections, p.errors] {
            w.u64(n)?;
        }
        for c in &p.choices {
            for (list, n) in [(&c.now, c.count), (&c.next, c.next_count)] {
                w.u32(n as u32)?;
                for &page in &list[..n] {
                    w.u64(page)?;
                }
            }
            optional(w, c.deadline)?;
            w.u64(c.due as u64)?;
        }
        w.end()?;
        self.export_pages(w)
    }

    /// Pages in memory go into the container. Pages in files stay there; the
    /// container has a checksum of their headers, which hold their own.
    fn export_pages(&mut self, w: &mut Writer<'_, '_>) -> Result<(), ContextError> {
        let p = &mut self.pages;
        let ram = p.store.kind() == StorageKind::Ram;
        let size = p.layout.page_bytes();
        let slots = usize::from(p.layout.slots);
        let held = (p.next - p.first) - p.holes.len() as u64;
        let each = if ram { p.layout.extent_bytes() } else { 4 };
        w.begin(PAGES, held.saturating_mul(each as u64))?;
        for page in p.first..p.next {
            if p.holes.contains(&page) {
                continue;
            }
            let mut headers = Crc::default();
            for slot in 0..slots {
                let n = if ram { size } else { PAGE_HEADER_BYTES };
                p.store.read(page, slot * size, &mut p.back[..n])?;
                if ram {
                    w.put(&p.back[..n])?;
                } else {
                    headers.update(&p.back[..n]);
                }
            }
            if !ram {
                w.u32(headers.get())?;
            }
        }
        w.end()
    }

    fn read_table(&self, c: &Container, src: &mut dyn Source) -> Result<SavedTiers, ContextError> {
        let mut r = c.section(src, TIERS)?;
        let mut out = SavedTiers {
            first: 0,
            next: 0,
            holes: Vec::new(),
            counters: [0; 4],
            choices: Vec::new(),
            dropped: r.u64()?,
        };
        let p = &self.pages;
        for n in Self::page_shape(p) {
            if r.u64()? != n {
                return Err(ContextError::Mismatch("pages of another layout or session"));
            }
        }
        out.first = r.u64()?;
        out.next = r.u64()?;
        if out.first > out.next || out.next - out.first > MAX_SAVED_PAGES {
            return Err(BAD);
        }
        let holes = count(&mut r, MAX_HOLES)?;
        out.holes
            .try_reserve_exact(MAX_HOLES)
            .map_err(|_| ContextError::AllocFailed)?;
        for _ in 0..holes {
            let h = r.u64()?;
            if !(out.first..out.next).contains(&h) || out.holes.last() >= Some(&h) {
                return Err(BAD);
            }
            out.holes.push(h);
        }
        for n in &mut out.counters {
            *n = r.u64()?;
        }
        out.choices
            .try_reserve_exact(p.choices.len())
            .map_err(|_| ContextError::AllocFailed)?;
        for slot in 0..p.choices.len() {
            let mut choice = Choice::new(slot, &p.cfg);
            for (list, n) in [
                (&mut choice.now, &mut choice.count),
                (&mut choice.next, &mut choice.next_count),
            ] {
                *n = count(&mut r, MAX_SELECTED)?;
                for page in &mut list[..*n] {
                    *page = r.u64()?;
                    if *page >= out.next {
                        return Err(BAD);
                    }
                }
            }
            choice.deadline = read_optional(&mut r)?;
            choice.due = position(r.u64()?)?;
            out.choices.push(choice);
        }
        r.end()?;
        Ok(out)
    }

    /// Checks the page table and every page. Nothing changes.
    pub(crate) fn check_state(
        &mut self,
        c: &Container,
        src: &mut dyn Source,
    ) -> Result<(), ContextError> {
        let t = self.read_table(c, src)?;
        let p = &mut self.pages;
        let ram = p.store.kind() == StorageKind::Ram;
        let size = p.layout.page_bytes();
        let held = (t.next - t.first) - t.holes.len() as u64;
        let each = if ram { p.layout.extent_bytes() } else { 4 };
        let mut r = c.section(src, PAGES)?;
        if Some(r.left()) != held.checked_mul(each as u64) {
            return Err(BAD);
        }
        for page in t.first..t.next {
            if t.holes.contains(&page) {
                continue;
            }
            let mut headers = Crc::default();
            for slot in 0..p.layout.slots {
                if ram {
                    r.take(&mut p.back)?;
                } else {
                    p.store.read(page, usize::from(slot) * size, &mut p.back)?;
                    headers.update(&p.back[..PAGE_HEADER_BYTES]);
                }
                open_page(&p.layout, &p.cfg.identity, slot, page, &p.back)?;
            }
            if !ram && r.u32()? != headers.get() {
                return Err(ContextError::Mismatch("a page was written again since"));
            }
        }
        r.end()
    }

    /// Replaces the state with a saved one and rebuilds the index from the
    /// pages. After an error the tiers must be cleared.
    pub(crate) fn import_state(
        &mut self,
        c: &Container,
        src: &mut dyn Source,
    ) -> Result<(), ContextError> {
        let t = self.read_table(c, src)?;
        let p = &mut self.pages;
        p.pool.clear();
        if let Some(a) = &mut p.ahead {
            a.cancel_all();
        }
        if let Some(i) = &mut p.index {
            i.remove_before(u64::MAX);
        }
        if p.store.kind() == StorageKind::Ram {
            p.store.clear()?;
            let mut r = c.section(src, PAGES)?;
            for page in t.first..t.next {
                if !t.holes.contains(&page) {
                    r.take(&mut p.extent)?;
                    p.store.put_extent(page, &p.extent)?;
                }
            }
        } else {
            // Pages older than the saved ones that are still there.
            for page in (0..t.first).rev() {
                if p.store.remove(page).is_err() {
                    break;
                }
            }
        }
        (p.first, p.next) = (t.first, t.next);
        p.holes.clear();
        p.holes.extend_from_slice(&t.holes);
        [p.hits, p.misses, p.selections, p.errors] = t.counters;
        p.choices.copy_from_slice(&t.choices);
        self.rebuild_index()?;
        self.dropped = t.dropped;
        Ok(())
    }

    /// In the order the pages were sealed, from what they decode to.
    fn rebuild_index(&mut self) -> Result<(), ContextError> {
        let (d, heads, step) = (self.head_dim, self.kv_heads, self.step);
        let p = &mut self.pages;
        let Some(index) = &mut p.index else {
            return Ok(());
        };
        let size = p.layout.page_bytes();
        for page in p.first..p.next {
            if p.holes.contains(&page) {
                continue;
            }
            for slot in 0..p.layout.slots {
                p.store.read(page, usize::from(slot) * size, &mut p.back)?;
                let (_, bytes) = open_page(&p.layout, &p.cfg.identity, slot, page, &p.back)?;
                let row = p.layout.key.row_bytes(d);
                for h in 0..heads {
                    let keys = &bytes[p.layout.key_range(h)];
                    for t in 0..step {
                        decode_row(
                            p.layout.key,
                            &keys[t * row..(t + 1) * row],
                            &mut self.values[(h * step + t) * d..][..d],
                        );
                    }
                }
                index.insert(usize::from(slot), page, step, &self.values)?;
            }
        }
        Ok(())
    }
}

/// See [`Tiers::view`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct View<'a> {
    pool: &'a FramePool,
    layout: &'a PageLayout,
    /// Pages are read here where all of them are in memory.
    ram: Option<&'a RamPageStore>,
    pub(crate) step: usize,
}

impl<'a> View<'a> {
    /// Rows of a pinned page.
    pub(crate) fn page(&self, frame: usize, kv_head: usize) -> Option<Segment<'a>> {
        let (pool, layout) = (self.pool, self.layout);
        let page = match self.ram {
            None => pool.data(frame),
            Some(ram) => {
                let (slot, page) = pool.key(frame)?;
                let size = layout.page_bytes();
                ram.view(page, usize::from(slot) * size, size)?
            }
        };
        let bytes = page.get(PAGE_HEADER_BYTES..)?;
        Some(Segment {
            key_codec: layout.key,
            value_codec: layout.value,
            keys: bytes.get(layout.key_range(kv_head))?,
            values: bytes.get(layout.value_range(kv_head))?,
            rows: usize::from(layout.page_tokens),
        })
    }
}

/// See [`Tiers::wanted`].
// Lives on the stack for one attention step; a box would be an allocation a
// token.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Wanted {
    None,
    Run(u64, u64),
    List([u64; MAX_SELECTED], usize),
}

impl Wanted {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Run(a, b) => usize::try_from(b - a).unwrap_or(usize::MAX),
            Self::List(_, n) => *n,
        }
    }

    pub(crate) fn get(&self, i: usize) -> u64 {
        match self {
            Self::None => 0,
            Self::Run(a, _) => a + i as u64,
            Self::List(list, _) => list[i],
        }
    }
}

impl Choice {
    fn new(slot: usize, cfg: &PageConfig) -> Self {
        Self {
            now: [0; MAX_SELECTED],
            count: 0,
            next: [0; MAX_SELECTED],
            next_count: 0,
            deadline: None,
            due: slot % cfg.refresh,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::RamPageStore;

    /// Against shares computed row by row, with a page missing.
    #[test]
    fn keys_choose_the_pages_that_get_the_most_attention() {
        let layout = PageLayout {
            slots: 2,
            kv_heads: 2,
            head_dim: 8,
            page_tokens: 16,
            key: KvCodec::F32,
            value: KvCodec::F32,
        };
        let mut store = RamPageStore::new(1 << 20);
        let value = |p: u64, kv: usize, t: usize, i: usize| {
            ((p as usize * 37 + kv * 11 + t * 5 + i * 3) % 17) as f32 / 4.0 - 2.0
        };
        let slot = 1;
        for page in (3..10).filter(|&p| p != 5) {
            let mut extent = alloc::vec![0u8; layout.extent_bytes()];
            for kv in 0..2 {
                let at =
                    slot * layout.page_bytes() + PAGE_HEADER_BYTES + layout.key_range(kv).start;
                for t in 0..16 {
                    for i in 0..8 {
                        let o = at + (t * 8 + i) * 4;
                        extent[o..o + 4].copy_from_slice(&value(page, kv, t, i).to_le_bytes());
                    }
                }
            }
            store.put_extent(page, &extent).unwrap();
        }
        let (heads, scale) = (4, 0.35);
        let queries: Vec<f32> = (0..2 * heads * 8)
            .map(|i| (i * 7 % 11) as f32 / 5.0 - 1.0)
            .collect();
        let mut share = [0f64; 10];
        for (h, q) in queries.chunks(8).enumerate() {
            let mass = |p: u64| -> f64 {
                (0..16)
                    .map(|t| {
                        let dot: f32 = (0..8).map(|i| q[i] * value(p, h % 4 / 2, t, i)).sum();
                        f64::from(dot * scale).exp()
                    })
                    .sum()
            };
            let all: f64 = (3..10).filter(|&p| p != 5).map(mass).sum();
            for p in (3..10).filter(|&p| p != 5) {
                share[p as usize] += mass(p) / all;
            }
        }
        let mut want: Vec<u64> = (3..10).collect();
        want.sort_by(|&a, &b| share[b as usize].total_cmp(&share[a as usize]));
        want.truncate(3);
        want.sort_unstable();
        let mut out = [0; 3];
        let n = by_keys(
            &layout,
            &store,
            slot,
            3..10,
            (&queries, heads, scale),
            (&mut Vec::new(), &mut alloc::vec![0.0; 16]),
            &backend_scalar::Scalar,
            &mut out,
        );
        assert_eq!(&out[..n], &want[..]);
    }
}
