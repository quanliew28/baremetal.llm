//! The working set of one session: the exact window as a ring, the attention
//! sinks, and the tiers behind them, read under one softmax.
//!
//! A forward pass is `begin`, then per attention layer `store` and `attend`.
//! Rows of a chunk are stored before the chunk is attended; each query reads
//! rows up to its own position only.

use alloc::vec::Vec;

use compute::kv::{encode_row, KvCodec};
use compute::Backend;
use platform_api::WorkerPool;

use crate::attend::{Segment, SoftmaxAcc, TILE};
use crate::metrics::ContextMetrics;
use crate::page::StorageKind;
use crate::rope::RopeSpec;
use crate::session::{Container, Crc, Source, Writer, WINDOW};
use crate::tiers::{Tiers, Wanted, MAX_SELECTED, PICKED};
use crate::{try_vec, ContextError};

/// Longest forward pass.
pub const MAX_CHUNK: usize = 128;
/// Widest head; queries are turned on a pool task's stack.
pub const MAX_HEAD_DIM: usize = 512;
/// From here on angles come from [`RopeSpec`]; below, the session's own table
/// is used, so that a short context differs from the full cache by rounding only.
pub const EXACT_ROPE_FROM: usize = 32_768;

/// One attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpec {
    /// The model's own sliding window on this layer: it never reads further.
    pub window: Option<u32>,
    /// Index into [`ManagerSpec::ropes`].
    pub rope: usize,
}

/// Everything the manager must know of the model.
#[derive(Clone, Debug)]
pub struct ManagerSpec {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub slots: Vec<SlotSpec>,
    pub ropes: Vec<RopeSpec>,
    pub native_context: u32,
    pub window_key: KvCodec,
    pub window_value: KvCodec,
}

impl ManagerSpec {
    fn validate(&self) -> Result<(), ContextError> {
        let ok = self.heads > 0
            && self.kv_heads > 0
            && self.heads.is_multiple_of(self.kv_heads)
            && (1..=MAX_HEAD_DIM).contains(&self.head_dim)
            && !self.slots.is_empty()
            && self.window_key.is_valid()
            && self.window_value.is_valid()
            && self.slots.iter().all(|s| s.rope < self.ropes.len())
            && self.ropes.iter().all(|r| r.dims() <= self.head_dim);
        if ok {
            Ok(())
        } else {
            Err(ContextError::Invalid("attention geometry"))
        }
    }
}

/// See [`ManagedContext::rope_table`].
pub fn exact_table(rope: &RopeSpec, pos: usize, table: &mut [f32]) -> bool {
    if pos < EXACT_ROPE_FROM {
        return false;
    }
    let (cos, sin) = table.split_at_mut(rope.freqs.len());
    rope.turn(pos as f64, cos, sin);
    true
}

/// How long the exact part is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hot {
    /// First tokens kept for good.
    pub sinks: usize,
    /// Tokens before the current one that are always exact.
    pub window: usize,
    /// The window's start moves in steps of this many tokens, counted from
    /// the end of the sinks. 1 slides token by token.
    pub step: usize,
    /// Nothing ever leaves: `window` is the whole context.
    pub dense: bool,
}

impl Hot {
    fn ring(&self) -> Result<usize, ContextError> {
        if self.window == 0 || self.step == 0 {
            return Err(ContextError::Invalid("window"));
        }
        if self.dense {
            return Ok(self.window);
        }
        self.window
            .checked_add(self.step)
            .and_then(|n| n.checked_add(MAX_CHUNK))
            .ok_or(ContextError::Invalid("window"))
    }

    /// First exact token after the sinks for a chunk that starts at `base`.
    fn start(&self, base: usize) -> usize {
        if self.dense {
            return self.sinks;
        }
        let past = base.saturating_sub(self.window).saturating_sub(self.sinks);
        self.sinks + past / self.step * self.step
    }
}

/// Tokens of one allocation of [`Rows`]; a multiple of the kernels' tile.
pub(crate) const BLOCK: usize = 128;

/// Room for rows of `cap` tokens, allocated in blocks when tokens come: a
/// short session does not hold a whole window, and growing copies nothing.
/// A block has, for each slot and KV head, its keys and then its values.
#[derive(Debug)]
struct Rows {
    cap: usize,
    key_row: usize,
    value_row: usize,
    kv_heads: usize,
    slots: usize,
    blocks: Vec<Vec<u8>>,
}

impl Rows {
    fn bytes(spec: &ManagerSpec, cap: usize) -> Option<usize> {
        let row =
            spec.window_key.row_bytes(spec.head_dim) + spec.window_value.row_bytes(spec.head_dim);
        row.checked_mul(cap)?
            .checked_mul(spec.kv_heads)?
            .checked_mul(spec.slots.len())
    }

    /// Holds nothing yet; [`Self::reserve`] makes room.
    fn new(spec: &ManagerSpec, cap: usize) -> Result<Self, ContextError> {
        Self::bytes(spec, cap).ok_or(ContextError::Invalid("window"))?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(cap.div_ceil(BLOCK))
            .map_err(|_| ContextError::AllocFailed)?;
        Ok(Self {
            cap,
            key_row: spec.window_key.row_bytes(spec.head_dim),
            value_row: spec.window_value.row_bytes(spec.head_dim),
            kv_heads: spec.kv_heads,
            slots: spec.slots.len(),
            blocks,
        })
    }

    /// Tokens of block `b`; the last one may be shorter.
    fn block_len(&self, b: usize) -> usize {
        BLOCK.min(self.cap - b * BLOCK)
    }

    /// Makes room for the first `rows` rows, `cap` at most. What is there
    /// stays where it is, also after an error.
    fn reserve(&mut self, rows: usize) -> Result<(), ContextError> {
        while self.blocks.len() < rows.min(self.cap).div_ceil(BLOCK) {
            let tokens = self.block_len(self.blocks.len());
            let row = (self.key_row + self.value_row) * self.kv_heads * self.slots;
            // No overflow: `new` checked the size of all blocks.
            self.blocks.push(try_vec(tokens * row)?);
        }
        Ok(())
    }

    /// Bytes [`Self::reserve`] would hold for `rows` rows.
    fn bytes_for(&self, rows: usize) -> usize {
        let tokens = (rows.min(self.cap).div_ceil(BLOCK) * BLOCK).min(self.cap);
        tokens * (self.key_row + self.value_row) * self.kv_heads * self.slots
    }

    fn held_bytes(&self) -> usize {
        self.blocks.iter().map(Vec::len).sum()
    }

    /// Block of a row, and where its key and value are there.
    fn at(&self, slot: usize, kv_head: usize, row: usize) -> (usize, usize, usize) {
        let (b, r) = (row / BLOCK, row % BLOCK);
        let tokens = self.block_len(b);
        let base = (slot * self.kv_heads + kv_head) * (self.key_row + self.value_row) * tokens;
        (
            b,
            base + r * self.key_row,
            base + tokens * self.key_row + r * self.value_row,
        )
    }

    /// The rows `from..from + n` as runs `(row, rows)` inside one block each.
    fn pieces(from: usize, n: usize) -> impl Iterator<Item = (usize, usize)> {
        let end = from + n;
        let mut at = from;
        core::iter::from_fn(move || {
            let n = (BLOCK - at % BLOCK).min(end - at);
            let piece = (n > 0).then_some((at, n));
            at += n;
            piece
        })
    }

    /// The keys of a run inside one block.
    fn keys(&self, slot: usize, kvh: usize, from: usize, n: usize) -> &[u8] {
        let (b, k, _) = self.at(slot, kvh, from);
        &self.blocks[b][k..k + n * self.key_row]
    }

    /// The values of a run inside one block.
    fn values(&self, slot: usize, kvh: usize, from: usize, n: usize) -> &[u8] {
        let (b, _, v) = self.at(slot, kvh, from);
        &self.blocks[b][v..v + n * self.value_row]
    }

    fn keys_mut(&mut self, slot: usize, kvh: usize, from: usize, n: usize) -> &mut [u8] {
        let (b, k, _) = self.at(slot, kvh, from);
        &mut self.blocks[b][k..k + n * self.key_row]
    }

    fn values_mut(&mut self, slot: usize, kvh: usize, from: usize, n: usize) -> &mut [u8] {
        let (b, _, v) = self.at(slot, kvh, from);
        &mut self.blocks[b][v..v + n * self.value_row]
    }

    /// Rows `from..from + n`, one segment for each block.
    fn segments<'a>(
        &'a self,
        spec: &'a ManagerSpec,
        slot: usize,
        kvh: usize,
        from: usize,
        n: usize,
    ) -> impl Iterator<Item = Segment<'a>> {
        Self::pieces(from, n).map(move |(at, n)| Segment {
            key_codec: spec.window_key,
            value_codec: spec.window_value,
            keys: self.keys(slot, kvh, at, n),
            values: self.values(slot, kvh, at, n),
            rows: n,
        })
    }
}

/// See the module text.
#[derive(Debug)]
pub struct ManagedContext {
    spec: ManagerSpec,
    hot: Hot,
    ring: Rows,
    sink: Rows,
    /// Tokens stored for good.
    len: usize,
    /// The chunk being computed.
    base: usize,
    count: usize,
    /// First token after the sinks that is read from the ring.
    hot_start: usize,
    /// One past the highest token ever written: what the ring still holds
    /// ends here, `ring.cap` tokens long.
    written: usize,
    /// Per query head: `head_dim` sums, then the softmax state.
    work: Vec<f32>,
    dropped: u64,
    failure: Option<ContextError>,
    slots_read: u32,
    retrieved: u32,
    tiers: Option<Tiers>,
    /// Queries that choose pages.
    picked: Vec<f32>,
}

impl ManagedContext {
    /// Bytes of the exact part and of the scratch.
    pub fn plan_bytes(spec: &ManagerSpec, hot: Hot) -> Result<(u64, u64), ContextError> {
        spec.validate()?;
        let too_big = || ContextError::Invalid("window");
        let ring = Rows::bytes(spec, hot.ring()?).ok_or_else(too_big)?;
        let sinks = Rows::bytes(spec, hot.sinks).ok_or_else(too_big)?;
        let work = MAX_CHUNK * spec.heads * (spec.head_dim + 2) * 4;
        Ok((
            ring.checked_add(sinks).ok_or_else(too_big)? as u64,
            work as u64,
        ))
    }

    pub fn new(spec: ManagerSpec, hot: Hot) -> Result<Self, ContextError> {
        Self::with_tiers(spec, hot, None)
    }

    /// `tiers` must have been made for `hot.step`.
    pub fn with_tiers(
        spec: ManagerSpec,
        hot: Hot,
        tiers: Option<Tiers>,
    ) -> Result<Self, ContextError> {
        spec.validate()?;
        if tiers.as_ref().is_some_and(|t| t.step() != hot.step) || (hot.dense && tiers.is_some()) {
            return Err(ContextError::Invalid("tiers do not fit the window"));
        }
        for s in &spec.slots {
            if s.window
                .is_some_and(|w| !hot.dense && (w as usize) > hot.window)
            {
                return Err(ContextError::Unsupported(
                    "the window is shorter than the one some layers of this model need",
                ));
            }
        }
        Ok(Self {
            ring: Rows::new(&spec, hot.ring()?)?,
            sink: Rows::new(&spec, hot.sinks)?,
            work: try_vec(MAX_CHUNK * spec.heads * (spec.head_dim + 2))?,
            hot,
            len: 0,
            base: 0,
            count: 0,
            hot_start: hot.sinks,
            written: 0,
            dropped: 0,
            failure: None,
            slots_read: 0,
            retrieved: 0,
            picked: try_vec(match &tiers {
                Some(_) => PICKED * spec.heads * spec.head_dim,
                None => 0,
            })?,
            tiers,
            spec,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// What went wrong in the last chunk.
    pub fn take_failure(&mut self) -> Option<ContextError> {
        self.failure.take()
    }

    /// Opens the chunk of `tokens` at `base`. Repeating it after a cancelled
    /// pass is fine.
    pub fn begin(&mut self, base: usize, tokens: &[u32]) -> Result<(), ContextError> {
        let count = tokens.len();
        if count == 0 || count > MAX_CHUNK || base != self.len {
            return Err(ContextError::Invalid("chunk"));
        }
        if self.hot.dense && base + count > self.hot.sinks + self.hot.window {
            return Err(ContextError::Invalid("the context is full"));
        }
        // First, so that a failure leaves the context as it was.
        self.sink.reserve(base + count)?;
        self.ring
            .reserve((base + count).saturating_sub(self.hot.sinks))?;
        self.failure = None;
        let start = self.hot.start(base).max(self.hot_start);
        if let Some(mut tiers) = self.tiers.take() {
            let moved = self.move_out(&mut tiers, start);
            self.tiers = Some(tiers);
            moved?;
        } else {
            self.dropped += (start - self.hot_start) as u64;
            self.hot_start = start;
        }
        self.base = base;
        self.count = count;
        self.written = self.written.max(base + count);
        self.slots_read = 0;
        self.retrieved = 0;
        Ok(())
    }

    fn view(&self) -> Exact<'_> {
        Exact {
            spec: &self.spec,
            hot: self.hot,
            ring: &self.ring,
            sink: &self.sink,
            start: self.hot_start,
        }
    }

    /// Hands the tokens up to `start` to the tiers, a step at a time. What was
    /// handed over stays so if a later step fails.
    fn move_out(&mut self, tiers: &mut Tiers, start: usize) -> Result<(), ContextError> {
        while self.hot_start < start {
            let first = self.hot_start;
            let ring = |t: usize| (t - self.hot.sinks) % self.ring.cap;
            let rows = |layer: usize, kvh: usize, token: usize| {
                let at = ring(token);
                (
                    self.ring.keys(layer, kvh, at, 1),
                    self.ring.values(layer, kvh, at, 1),
                )
            };
            tiers.push(&self.spec, first, &rows)?;
            self.hot_start += self.hot.step;
        }
        Ok(())
    }

    /// Whether the next chunks are the end of a prompt. The tokens there ask
    /// for what the reply needs, and a choice of a few pages shared by a whole
    /// chunk misses it among similar facts, so they read every page in memory.
    pub fn set_prompt_end(&mut self, on: bool) {
        if let Some(t) = &mut self.tiers {
            t.read_all(on);
        }
    }

    /// The chunk is complete.
    pub fn commit(&mut self) {
        self.len = self.base + self.count;
        self.count = 0;
    }

    /// Fills `table` (cosines, then sines) where the session's own table is
    /// no longer exact enough; `false` leaves it to the session.
    pub fn rope_table(&self, slot: usize, pos: usize, table: &mut [f32]) -> bool {
        exact_table(self.rope(slot), pos, table)
    }

    /// The rotation of a layer.
    pub fn rope(&self, slot: usize) -> &RopeSpec {
        &self.spec.ropes[self.spec.slots[slot].rope]
    }

    fn check(&self, slot: usize, base: usize, count: usize) -> Result<(), ContextError> {
        if slot >= self.spec.slots.len() || base != self.base || count != self.count {
            return Err(ContextError::Invalid("a chunk that was not opened"));
        }
        Ok(())
    }

    /// Takes in the chunk's rows, `kv_heads * head_dim` values a token.
    pub fn store(
        &mut self,
        slot: usize,
        base: usize,
        count: usize,
        keys: &[f32],
        values: &[f32],
    ) -> Result<(), ContextError> {
        self.check(slot, base, count)?;
        let (d, heads) = (self.spec.head_dim, self.spec.kv_heads);
        let row = d * heads;
        if keys.len() < count * row || values.len() < count * row {
            return Err(ContextError::Invalid("rows"));
        }
        let mut bad = 0;
        for t in 0..count {
            let pos = base + t;
            let (rows, at) = if pos < self.hot.sinks {
                (&mut self.sink, pos)
            } else {
                let at = (pos - self.hot.sinks) % self.ring.cap;
                (&mut self.ring, at)
            };
            for h in 0..heads {
                let from = t * row + h * d..t * row + (h + 1) * d;
                bad += encode_row(
                    self.spec.window_key,
                    &keys[from.clone()],
                    rows.keys_mut(slot, h, at, 1),
                );
                bad += encode_row(
                    self.spec.window_value,
                    &values[from],
                    rows.values_mut(slot, h, at, 1),
                );
            }
        }
        if bad > 0 {
            return Err(ContextError::Invalid(
                "the model produced values that are not numbers",
            ));
        }
        Ok(())
    }

    /// Replaces each query head in `rows` (`count * heads * head_dim`, turned
    /// at its position) by its attention output.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        slot: usize,
        base: usize,
        count: usize,
        scale: f32,
        rows: &mut [f32],
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<(), ContextError> {
        self.check(slot, base, count)?;
        let (d, heads) = (self.spec.head_dim, self.spec.heads);
        let queries = count * heads;
        if rows.len() < queries * d {
            return Err(ContextError::Invalid("queries"));
        }
        let mut work = core::mem::take(&mut self.work);
        // Queries of one head go together: `lanes` sums, then their states.
        // `MAX_CHUNK` is a multiple of four, so the padding has room.
        let lanes = if count >= 4 { 4 } else { 1 };
        let used = &mut work[..count.div_ceil(lanes) * lanes * heads * (d + 2)];
        let (max, sum) = SoftmaxAcc::new().into_parts();
        for chunk in used.chunks_exact_mut(lanes * (d + 2)) {
            let (out, states) = chunk.split_at_mut(lanes * d);
            out.fill(0.0);
            for state in states.chunks_exact_mut(2) {
                state.copy_from_slice(&[max, sum]);
            }
        }
        let q = &rows[..queries * d];
        let mut tiers = self.tiers.take();
        let r = self.rounds(
            slot,
            base,
            count,
            lanes,
            scale,
            q,
            used,
            tiers.as_mut(),
            backend,
            pool,
        );
        self.tiers = tiers;
        for (i, row) in rows[..queries * d].chunks_exact_mut(d).enumerate() {
            let (t, h) = (i / heads, i % heads);
            let chunk = &used[(t / lanes * heads + h) * lanes * (d + 2)..][..lanes * (d + 2)];
            let (out, states) = chunk.split_at(lanes * d);
            let lane = t % lanes;
            row.copy_from_slice(&out[lane * d..(lane + 1) * d]);
            SoftmaxAcc::from_parts(states[2 * lane], states[2 * lane + 1]).finish(row);
        }
        self.work = work;
        let retrieved = r?;
        self.retrieved = self.retrieved.max(retrieved);
        let read = self.view().rows(base + count);
        self.slots_read = self.slots_read.max(read as u32 + retrieved);
        Ok(())
    }

    /// Adds every tier to every query. Pages beyond the resident frames are
    /// read a round after the other; the softmax state goes along. Returns
    /// the rows read behind the window.
    #[allow(clippy::too_many_arguments)]
    fn rounds(
        &mut self,
        slot: usize,
        base: usize,
        count: usize,
        lanes: usize,
        scale: f32,
        q: &[f32],
        used: &mut [f32],
        mut tiers: Option<&mut Tiers>,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<u32, ContextError> {
        let (d, heads) = (self.spec.head_dim, self.spec.heads);
        let mut wanted = Wanted::None;
        if let Some(t) = tiers.as_deref_mut() {
            if t.wants_choice(slot, base) {
                let row = heads * d;
                let n = count.min(PICKED);
                for i in 0..n {
                    // Evenly over the chunk, the last token included.
                    let from = ((i + 1) * count / n - 1) * row;
                    self.picked[i * row..(i + 1) * row].copy_from_slice(&q[from..from + row]);
                }
                t.choose(slot, base, &self.picked[..n * row], heads, scale, backend);
            }
            wanted = t.wanted(slot, base);
        }
        let this = self.view();
        let window = this.rows(base + count) as u64;
        let limit = pool.inline_work_threshold();
        let (mut done, mut first, mut rows) = (0, true, 0u64);
        while first || done < wanted.len() {
            let mut frames = [0usize; MAX_SELECTED];
            let mut n = 0;
            if let Some(t) = tiers.as_deref_mut() {
                let most = t.round();
                while n < most && done < wanted.len() {
                    // On an error the frames of this round are let go below.
                    match t.load(slot, wanted.get(done)) {
                        Ok(Some(frame)) => {
                            frames[n] = frame;
                            n += 1;
                        }
                        Ok(None) => {}
                        Err(e) => {
                            for &f in &frames[..n] {
                                t.unpin(f)?;
                            }
                            return Err(e);
                        }
                    }
                    done += 1;
                }
            }
            let shared = tiers.as_deref().map(Tiers::view);
            let group = heads / this.spec.kv_heads;
            let row = heads * d;
            let task = |i: usize, chunk: &mut [f32]| {
                let (from, h) = (i / heads * lanes, i % heads);
                let kvh = h / group;
                let (outs, parts) = chunk.split_at_mut(lanes * d);
                let query = |t: usize| &q[t * row + h * d..][..d];
                let mut states: [SoftmaxAcc; 4] = core::array::from_fn(|l| {
                    parts
                        .get(2 * l..2 * l + 2)
                        .map_or(SoftmaxAcc::new(), |p| SoftmaxAcc::from_parts(p[0], p[1]))
                });
                let four = lanes == 4 && from + 4 <= count;
                if four {
                    let q = [0, 1, 2, 3].map(|l| query(from + l));
                    let mut scores = [0f32; 4 * TILE];
                    if first {
                        this.exact4(slot, base + from, kvh, q, scale, backend, &mut states, outs);
                    }
                    for &frame in &frames[..n] {
                        if let Some(seg) = shared.and_then(|t| t.page(frame, kvh)) {
                            let s = &mut scores;
                            SoftmaxAcc::add4(&mut states, backend, q, scale, &seg, s, outs);
                        }
                    }
                }
                for l in 0..lanes.min(count - from) {
                    let (t, acc) = (from + l, &mut states[l]);
                    let (q, out) = (query(t), &mut outs[l * d..(l + 1) * d]);
                    let mut scores = [0f32; TILE];
                    if !four {
                        if first {
                            this.exact(slot, base + t, kvh, q, scale, backend, acc, out);
                        }
                        for &frame in &frames[..n] {
                            if let Some(seg) = shared.and_then(|t| t.page(frame, kvh)) {
                                acc.add(backend, q, scale, &seg, &mut scores, out);
                            }
                        }
                    }
                }
                for (p, s) in parts.chunks_exact_mut(2).zip(states) {
                    (p[0], p[1]) = s.into_parts();
                }
            };
            let paged = shared.map_or(0, |t| (n * t.step) as u64);
            let mut read = paged;
            if first {
                read += window;
                rows += read - window;
            } else {
                rows += read;
            }
            // The same rule as the full cache: small work stays on this thread.
            if pool.workers() > 1 && read * (used.len() * 2) as u64 >= limit {
                pool.run_chunked(used, lanes * (d + 2), &task);
            } else {
                for (i, chunk) in used.chunks_exact_mut(lanes * (d + 2)).enumerate() {
                    task(i, chunk);
                }
            }
            if let Some(t) = tiers.as_deref_mut() {
                for &f in &frames[..n] {
                    t.unpin(f)?;
                }
            }
            first = false;
        }
        Ok(rows as u32)
    }

    /// Goes back to `len` tokens; `false`, and no change, where rows would be
    /// needed that the ring no longer holds.
    pub fn truncate(&mut self, len: usize) -> bool {
        if len > self.len {
            return false;
        }
        if let Some(t) = &mut self.tiers {
            // What left the window does not come back into it.
            if len < self.hot_start && self.hot_start > self.hot.sinks {
                return false;
            }
            t.rechoose();
            self.len = len;
            return true;
        }
        let start = self.hot.start(len);
        let held = self.written.saturating_sub(self.ring.cap);
        if start < held.max(self.hot.sinks) && start < self.hot_start {
            return false;
        }
        let back = self.hot_start.saturating_sub(start);
        self.hot_start -= back;
        self.dropped -= back as u64;
        self.len = len;
        true
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.count = 0;
        self.base = 0;
        self.hot_start = self.hot.sinks;
        self.written = 0;
        self.dropped = 0;
        self.failure = None;
        self.sink.blocks.clear();
        self.ring.blocks.clear();
        // Pages that cannot be deleted are not read again: the choice of
        // pages starts from nothing. The failure is kept for the caller.
        if let Some(Err(e)) = self.tiers.as_mut().map(Tiers::clear) {
            self.failure = Some(e);
        }
    }

    /// Keeps `e` for [`Self::take_failure`].
    pub fn fail(&mut self, e: ContextError) {
        self.failure = Some(e);
    }

    /// Bytes that a history of `tokens` will still allocate for the window and
    /// for copies of pages. The pages themselves have a budget of their own.
    pub fn bytes_to_come(&self, tokens: usize) -> u64 {
        let window = self.sink.bytes_for(tokens)
            + self.ring.bytes_for(tokens.saturating_sub(self.hot.sinks));
        let held = self.sink.held_bytes() + self.ring.held_bytes();
        let frames = self.tiers.as_ref().map_or(0, Tiers::frame_bytes_to_come);
        window.saturating_sub(held) as u64 + frames
    }

    pub fn metrics(&self) -> ContextMetrics {
        let mut m = ContextMetrics {
            logical_tokens: self.len as u64,
            native_context: self.spec.native_context,
            attention_slots: self.slots_read,
            exact_tokens: (self.len.min(self.hot.sinks) + self.len.saturating_sub(self.hot_start))
                as u32,
            dropped_tokens: self.dropped,
            window_bytes: (self.ring.held_bytes() + self.sink.held_bytes()) as u64,
            retrieved_tokens: self.retrieved,
            scratch_bytes: ((self.work.len() + self.picked.len()) * 4) as u64,
            ..ContextMetrics::default()
        };
        if let Some(t) = &self.tiers {
            t.add_metrics(&mut m);
        }
        m
    }
}

/// Positions of a saved context stay below this.
const MAX_SAVED_LEN: u64 = 1 << 40;

/// Shape, whether there are tiers, and counters.
const WINDOW_HEADER: u64 = 11 * 8 + 1 + 4 * 8;

/// Counters of a saved window.
struct SavedWindow {
    len: usize,
    written: usize,
    hot_start: usize,
    dropped: u64,
}

/// Saving and restoring, see [`crate::session`].
impl ManagedContext {
    /// Changes when keys would be turned differently.
    pub fn rope_digest(&self) -> u32 {
        let mut crc = Crc::default();
        for r in &self.spec.ropes {
            crc.update(&[r.layout as u8]);
            crc.update(&(r.freqs.len() as u64).to_le_bytes());
            for f in &r.freqs {
                crc.update(&f.to_bits().to_le_bytes());
            }
        }
        for s in &self.spec.slots {
            crc.update(&(s.rope as u64).to_le_bytes());
            crc.update(&s.window.map_or(0, |w| u64::from(w) + 1).to_le_bytes());
        }
        crc.get()
    }

    /// The number types of the exact window's keys and values.
    pub fn window_codecs(&self) -> (KvCodec, KvCodec) {
        (self.spec.window_key, self.spec.window_value)
    }

    /// Where pages are kept, if there are pages.
    pub fn page_kind(&self) -> Option<StorageKind> {
        self.tiers.as_ref().map(Tiers::page_kind)
    }

    /// Pages of the store that the state refers to, `from..to`.
    pub fn page_range(&self) -> (u64, u64) {
        self.tiers.as_ref().map_or((0, 0), Tiers::page_range)
    }

    fn shape(&self) -> [u64; 11] {
        [
            self.spec.heads,
            self.spec.kv_heads,
            self.spec.head_dim,
            self.spec.slots.len(),
            self.ring.cap,
            self.hot.sinks,
            self.hot.window,
            self.hot.step,
            usize::from(self.hot.dense),
            self.ring.key_row,
            self.ring.value_row,
        ]
        .map(|n| n as u64)
    }

    /// Ring tokens worth saving: all that are still held, so that going back
    /// works as before.
    fn held_from(&self, len: usize, written: usize) -> usize {
        written
            .saturating_sub(self.ring.cap)
            .max(self.hot.sinks)
            .min(len)
    }

    /// Bytes of the window section.
    fn window_bytes(&self, len: usize, written: usize) -> u64 {
        let ring = len - self.held_from(len, written);
        let tokens = ring + len.min(self.hot.sinks);
        let row =
            (self.ring.key_row + self.ring.value_row) * self.spec.kv_heads * self.spec.slots.len();
        WINDOW_HEADER + (tokens * row) as u64
    }

    /// The `n` ring rows from token `from` as at most two straight runs
    /// `(row, rows)`.
    fn runs(&self, from: usize, n: usize) -> [(usize, usize); 2] {
        if n == 0 {
            return [(0, 0); 2];
        }
        let first = (from - self.hot.sinks) % self.ring.cap;
        let straight = n.min(self.ring.cap - first);
        [(first, straight), (0, n - straight)]
    }

    /// Writes the state as sections. With read-ahead the newest choice of
    /// pages takes effect here, in this context as in the restored one.
    pub fn export_state(&mut self, w: &mut Writer<'_, '_>) -> Result<(), ContextError> {
        if self.count != 0 {
            return Err(ContextError::Invalid("a chunk is open"));
        }
        w.begin(WINDOW, self.window_bytes(self.len, self.written))?;
        for n in self.shape() {
            w.u64(n)?;
        }
        w.u8(u8::from(self.tiers.is_some()))?;
        for n in [self.len, self.written, self.hot_start] {
            w.u64(n as u64)?;
        }
        w.u64(self.dropped)?;
        let from = self.held_from(self.len, self.written);
        let runs = self.runs(from, self.len - from);
        let sinks = [(0, self.len.min(self.hot.sinks)), (0, 0)];
        for slot in 0..self.spec.slots.len() {
            for h in 0..self.spec.kv_heads {
                for (rows, runs) in [(&self.sink, sinks), (&self.ring, runs)] {
                    for (at, n) in runs {
                        if n > 0 {
                            for (at, n) in Rows::pieces(at, n) {
                                w.put(rows.keys(slot, h, at, n))?;
                            }
                            for (at, n) in Rows::pieces(at, n) {
                                w.put(rows.values(slot, h, at, n))?;
                            }
                        }
                    }
                }
            }
        }
        w.end()?;
        match &mut self.tiers {
            Some(t) => t.export_state(w),
            None => Ok(()),
        }
    }

    fn window_state(
        &mut self,
        c: &Container,
        src: &mut dyn Source,
        apply: bool,
    ) -> Result<SavedWindow, ContextError> {
        const BAD: ContextError = ContextError::Corrupt("saved window");
        let shape = self.shape();
        let mut r = c.section(src, WINDOW)?;
        for n in shape {
            if r.u64()? != n {
                return Err(ContextError::Mismatch("context of another shape"));
            }
        }
        if r.u8()? != u8::from(self.tiers.is_some()) {
            return Err(ContextError::Mismatch("context with other tiers"));
        }
        let mut numbers = [0usize; 3];
        for n in &mut numbers {
            let v = r.u64()?;
            if v > MAX_SAVED_LEN {
                return Err(BAD);
            }
            *n = usize::try_from(v).map_err(|_| BAD)?;
        }
        let [len, written, hot_start] = numbers;
        let dropped = r.u64()?;
        let sinks = self.hot.sinks;
        if written < len
            || written - len > self.ring.cap
            || hot_start < sinks
            || hot_start > len.max(sinks)
            || (len > sinks && hot_start < self.held_from(len, written))
            || (self.hot.dense && len > self.hot.window)
        {
            return Err(BAD);
        }
        // The rows this context would write.
        if r.left() != self.window_bytes(len, written) - WINDOW_HEADER {
            return Err(BAD);
        }
        if !apply {
            return Ok(SavedWindow {
                len,
                written,
                hot_start,
                dropped,
            });
        }
        let from = self.held_from(len, written);
        let runs = self.runs(from, len - from);
        let sink_runs = [(0, len.min(sinks)), (0, 0)];
        // `written` may be past `len`: those rows are read again after going
        // back, so they need their room too.
        self.sink.reserve(written)?;
        self.ring.reserve(written.saturating_sub(sinks))?;
        for slot in 0..self.spec.slots.len() {
            for h in 0..self.spec.kv_heads {
                for (rows, runs) in [(&mut self.sink, sink_runs), (&mut self.ring, runs)] {
                    for (at, n) in runs {
                        if n > 0 {
                            for (at, n) in Rows::pieces(at, n) {
                                r.take(rows.keys_mut(slot, h, at, n))?;
                            }
                            for (at, n) in Rows::pieces(at, n) {
                                r.take(rows.values_mut(slot, h, at, n))?;
                            }
                        }
                    }
                }
            }
        }
        r.end()?;
        Ok(SavedWindow {
            len,
            written,
            hot_start,
            dropped,
        })
    }

    /// Checks that the saved state fits this context. Nothing changes.
    pub fn check_state(&mut self, c: &Container, src: &mut dyn Source) -> Result<(), ContextError> {
        self.window_state(c, src, false)?;
        match &mut self.tiers {
            Some(t) => t.check_state(c, src),
            None => Ok(()),
        }
    }

    /// Replaces the state with a saved one. After an error the context holds
    /// parts of both and must be cleared.
    pub fn import_state(
        &mut self,
        c: &Container,
        src: &mut dyn Source,
    ) -> Result<(), ContextError> {
        self.check_state(c, src)?;
        let s = self.window_state(c, src, true)?;
        if let Some(t) = &mut self.tiers {
            t.import_state(c, src)?;
        }
        self.len = s.len;
        self.written = s.written;
        self.hot_start = s.hot_start;
        self.dropped = s.dropped;
        self.base = s.len;
        self.count = 0;
        self.failure = None;
        self.slots_read = 0;
        self.retrieved = 0;
        Ok(())
    }
}

/// The exact part, as worker threads see it.
#[derive(Clone, Copy)]
struct Exact<'a> {
    spec: &'a ManagerSpec,
    hot: Hot,
    ring: &'a Rows,
    sink: &'a Rows,
    start: usize,
}

impl Exact<'_> {
    /// Exact rows a query just before `end` can read.
    fn rows(&self, end: usize) -> usize {
        end.min(self.hot.sinks) + end.saturating_sub(self.start)
    }

    /// Where the query stands for the sinks: at its own distance, but never
    /// further away than the model was trained for.
    fn sink_position(&self, pos: usize) -> usize {
        if self.hot.dense {
            return pos;
        }
        pos.min((self.spec.native_context as usize).saturating_sub(1))
    }

    /// Oldest token the layer may read for a query at `pos`, by the window of
    /// the session and by its own.
    fn oldest(&self, slot: usize, pos: usize) -> (usize, usize) {
        let mut lo = self.start;
        if !self.hot.dense && self.hot.step == 1 {
            lo = lo.max((pos + 1).saturating_sub(self.hot.window));
        }
        let own = self.spec.slots[slot].window;
        let own = own.map_or(0, |w| (pos + 1).saturating_sub(w as usize));
        (lo.max(own), own)
    }

    /// Tokens `lo..end` of the ring, in at most two pieces.
    fn ring_segments(
        &self,
        slot: usize,
        kvh: usize,
        lo: usize,
        end: usize,
    ) -> impl Iterator<Item = Segment<'_>> {
        let n = end.saturating_sub(lo);
        let first = lo.saturating_sub(self.hot.sinks) % self.ring.cap;
        let straight = n.min(self.ring.cap - first);
        [(first, straight), (0, n - straight)]
            .into_iter()
            .filter(|&(_, n)| n > 0)
            .flat_map(move |(from, n)| self.ring.segments(self.spec, slot, kvh, from, n))
    }

    #[allow(clippy::too_many_arguments)]
    fn sinks(
        &self,
        slot: usize,
        pos: usize,
        kvh: usize,
        q: &[f32],
        scale: f32,
        backend: &dyn Backend,
        acc: &mut SoftmaxAcc,
        out: &mut [f32],
    ) {
        let (_, own) = self.oldest(slot, pos);
        let sinks = (pos + 1).min(self.hot.sinks);
        if own >= sinks {
            return;
        }
        let mut scores = [0f32; TILE];
        let at = self.sink_position(pos);
        let mut turned = [0f32; MAX_HEAD_DIM];
        let mut q = q;
        if at != pos {
            let turned = &mut turned[..q.len()];
            turned.copy_from_slice(q);
            self.turn(slot, at as f64 - pos as f64, turned);
            q = turned;
        }
        for seg in self.sink.segments(self.spec, slot, kvh, own, sinks - own) {
            acc.add(backend, q, scale, &seg, &mut scores, out);
        }
    }

    /// Adds the sinks and the window for one query head.
    #[allow(clippy::too_many_arguments)]
    fn exact(
        &self,
        slot: usize,
        pos: usize,
        kvh: usize,
        q: &[f32],
        scale: f32,
        backend: &dyn Backend,
        acc: &mut SoftmaxAcc,
        out: &mut [f32],
    ) {
        self.sinks(slot, pos, kvh, q, scale, backend, acc, out);
        if pos < self.hot.sinks {
            return;
        }
        let mut scores = [0f32; TILE];
        for seg in self.ring_segments(slot, kvh, self.oldest(slot, pos).0, pos + 1) {
            acc.add(backend, q, scale, &seg, &mut scores, out);
        }
    }

    /// [`Self::exact`] for queries at `pos..pos + 4`: together over the rows
    /// all of them may read, then each over the few that only it may.
    #[allow(clippy::too_many_arguments)]
    fn exact4(
        &self,
        slot: usize,
        pos: usize,
        kvh: usize,
        q: [&[f32]; 4],
        scale: f32,
        backend: &dyn Backend,
        acc: &mut [SoftmaxAcc; 4],
        out: &mut [f32],
    ) {
        let d = q[0].len();
        let (lo, end) = (self.oldest(slot, pos + 3).0, pos + 1);
        let shared = pos >= self.hot.sinks && lo < end;
        if shared {
            let mut scores = [0f32; 4 * TILE];
            for seg in self.ring_segments(slot, kvh, lo, end) {
                SoftmaxAcc::add4(acc, backend, q, scale, &seg, &mut scores, out);
            }
        }
        for (l, (acc, out)) in acc.iter_mut().zip(out.chunks_exact_mut(d)).enumerate() {
            let (pos, q) = (pos + l, q[l]);
            if !shared {
                self.exact(slot, pos, kvh, q, scale, backend, acc, out);
                continue;
            }
            self.sinks(slot, pos, kvh, q, scale, backend, acc, out);
            let mut scores = [0f32; TILE];
            for (lo, end) in [(self.oldest(slot, pos).0, lo), (end, pos + 1)] {
                for seg in self.ring_segments(slot, kvh, lo, end) {
                    acc.add(backend, q, scale, &seg, &mut scores, out);
                }
            }
        }
    }

    fn turn(&self, slot: usize, by: f64, v: &mut [f32]) {
        let rope = &self.spec.ropes[self.spec.slots[slot].rope];
        let half = rope.freqs.len();
        let (mut cos, mut sin) = ([0f32; MAX_HEAD_DIM / 2], [0f32; MAX_HEAD_DIM / 2]);
        rope.turn(by, &mut cos[..half], &mut sin[..half]);
        rope.apply(v, &cos[..half], &sin[..half]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rope::PairLayout;

    /// Memory follows the tokens, up to the whole window and back to nothing.
    #[test]
    fn the_window_is_allocated_as_tokens_come() {
        let spec = ManagerSpec {
            heads: 1,
            kv_heads: 1,
            head_dim: 8,
            slots: alloc::vec![SlotSpec {
                window: None,
                rope: 0
            }],
            ropes: alloc::vec![RopeSpec::geometric(PairLayout::Interleaved, 8, 0.1, &[]).unwrap()],
            native_context: 4096,
            window_key: KvCodec::F32,
            window_value: KvCodec::F32,
        };
        let hot = Hot {
            sinks: 8,
            window: 300,
            step: 1,
            dense: false,
        };
        let whole = ManagedContext::plan_bytes(&spec, hot).unwrap().0;
        let mut m = ManagedContext::new(spec, hot).unwrap();
        assert_eq!(m.metrics().window_bytes, 0);
        assert_eq!(m.bytes_to_come(1024), whole);
        assert_eq!(m.bytes_to_come(100), (8 + BLOCK as u64) * 64);
        let rows = [0.5f32; 32 * 8];
        let mut seen = Vec::new();
        for base in (0..1024).step_by(32) {
            m.begin(base, &[1; 32]).unwrap();
            m.store(0, base, 32, &rows, &rows).unwrap();
            m.commit();
            seen.push(m.metrics().window_bytes);
        }
        assert_eq!(seen[0], (8 + BLOCK as u64) * 64);
        assert!(seen.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(seen.last(), Some(&whole));
        assert_eq!(m.bytes_to_come(1024), 0);
        m.clear();
        assert_eq!(m.metrics().window_bytes, 0);
        m.begin(0, &[1; 32]).unwrap();
        m.store(0, 0, 32, &rows, &rows).unwrap();
        m.commit();
        assert_eq!(m.metrics().window_bytes, seen[0]);
    }

    /// Chunks that end inside the sinks, at their end and past them, against
    /// one chunk; debug builds also catch an underflow of the row count.
    #[test]
    fn the_first_chunk_may_end_anywhere() {
        let run = |cuts: &[usize], own: Option<u32>, window: usize, step: usize| {
            let spec = ManagerSpec {
                heads: 2,
                kv_heads: 1,
                head_dim: 8,
                slots: alloc::vec![SlotSpec {
                    window: own,
                    rope: 0
                }],
                ropes: alloc::vec![
                    RopeSpec::geometric(PairLayout::Interleaved, 8, 0.1, &[]).unwrap()
                ],
                native_context: 64,
                window_key: KvCodec::F32,
                window_value: KvCodec::F32,
            };
            let hot = Hot {
                sinks: 8,
                window,
                step,
                dense: false,
            };
            let mut m = ManagedContext::new(spec, hot).unwrap();
            let (mut base, mut out) = (0, Vec::new());
            for &n in cuts {
                let value = |t: usize, i: usize| ((t * 31 + i * 7) % 13) as f32 / 13.0 - 0.4;
                let rows = |w: usize| -> Vec<f32> {
                    (0..n * w).map(|i| value(base + i / w, i % w)).collect()
                };
                let mut q = rows(16);
                m.begin(base, &alloc::vec![0; n]).unwrap();
                m.store(0, base, n, &rows(8), &rows(8)).unwrap();
                m.attend(
                    0,
                    base,
                    n,
                    0.35,
                    &mut q,
                    &backend_scalar::Scalar,
                    &platform_api::InlinePool,
                )
                .unwrap();
                m.commit();
                base += n;
                out.extend(q);
            }
            out
        };
        let same = |a: &[f32], b: &[f32], what: &str| {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                assert!((a - b).abs() < 1e-5, "{what}");
            }
        };
        let whole = run(&[12], None, 16, 1);
        for cuts in [&[3, 5, 4][..], &[8, 4], &[1; 12]] {
            same(&whole, &run(cuts, None, 16, 1), "short");
        }
        // Past the window, one by one against four at a time: token by token
        // where the window slides so, and with a window of the layer's own.
        for own in [None, Some(6), Some(11)] {
            let one = run(&[1; 60], own, 16, 1);
            same(&one, &run(&[13, 9, 38], own, 16, 1), "sliding");
        }
        // The window's start follows the chunk, so chunks start on a step.
        let one = run(&[1; 48], Some(9), 16, 4);
        same(&one, &run(&[4; 12], Some(9), 16, 4), "steps");
    }
}
