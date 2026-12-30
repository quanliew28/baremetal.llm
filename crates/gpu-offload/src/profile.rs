//! Where a token's time goes, by layer and operation. [`Profile`] is a
//! [`Backend`] put around the one in use only when a profile is asked for, so
//! it costs nothing otherwise. It prints `bmprof` lines, the same on Android
//! and on bare metal; `tools/phase27/profile-summary.py` reads them.
//! `docs/phase27/PROFILING.md`.
//!
//! Layers and names come from the tensor each matrix lies in. An operation
//! with no matrix is counted in the layer of the last matrix before it.
//!
//! Times are wall times of the calling thread. Work on the pool is timed a
//! round at a time ([`Profile::pool`]), so a worker's small piece costs only a
//! few relaxed loads.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Arguments;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use compute::{Activation, Backend, Phase, WeightMatrix};
use platform_api::{WorkerPool, WorkerStat};

use crate::Stats;

/// Operations without a matrix, each with a slot per layer.
const OTHER: [&str; 9] = [
    "quantize",
    "rmsnorm",
    "softmax",
    "dot",
    "axpy",
    "silu_mul",
    "attention",
    "conv_silu",
    "delta_net_step",
];

/// The GPU's counters, in the order of [`gpu_counts`].
const GPU: [&str; 12] = [
    "busy_ns",
    "wait_ns",
    "idle_ns",
    "command_ns",
    "submit_ns",
    "write_ns",
    "read_ns",
    "repack_ns",
    "sibling_ns",
    "heat_ns",
    "submissions",
    "dispatches",
];

fn gpu_counts(s: &Stats) -> [u64; GPU.len()] {
    let t = &s.times;
    let ns = |d: core::time::Duration| d.as_nanos() as u64;
    [
        ns(t.busy),
        ns(t.wait),
        ns(t.idle),
        ns(t.command),
        ns(s.gpu_time),
        ns(t.write),
        ns(t.read),
        ns(t.repack),
        ns(t.sibling),
        ns(t.heat),
        s.submissions,
        s.dispatches,
    ]
}

/// No slot yet in the round.
const NONE: usize = usize::MAX;
/// The most operations of one round that are told apart: the engine computes
/// up to four matrices of one input together.
const SHARE: usize = 4;

#[derive(Default)]
struct Count {
    /// Pool rounds, and calls outside them.
    calls: AtomicU64,
    /// Their time on the calling thread.
    wall: AtomicU64,
    /// Weight bytes of the rows computed by the CPU.
    bytes: AtomicU64,
    /// A shared call: submitting, what follows until the wait, and waiting
    /// and reading.
    start: AtomicU64,
    beside: AtomicU64,
    finish: AtomicU64,
    /// A call the GPU did whole.
    whole: AtomicU64,
    gpu: [AtomicU64; GPU.len()],
}

struct Slot {
    layer: Option<usize>,
    name: String,
    ty: AtomicU32,
    rows: AtomicU64,
    cols: AtomicU64,
    row_bytes: AtomicU64,
    phase: [Count; 2],
}

fn slot(layer: Option<usize>, name: &str) -> Slot {
    Slot {
        layer,
        name: String::from(name),
        ty: AtomicU32::new(u32::MAX),
        rows: AtomicU64::new(0),
        cols: AtomicU64::new(0),
        row_bytes: AtomicU64::new(0),
        phase: Default::default(),
    }
}

/// `blk.3.attn_q.weight` is layer 3, `attn_q`.
fn parse(name: &str) -> (Option<usize>, &str) {
    let name = name.strip_suffix(".weight").unwrap_or(name);
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(n, rest)| Some((Some(n.parse().ok()?), rest)))
        .unwrap_or((None, name))
}

/// See the module documentation.
pub struct Profile<'a> {
    inner: &'a dyn Backend,
    /// Nanoseconds from any fixed point, never going back.
    now: &'a (dyn Fn() -> u64 + Sync),
    /// The GPU's counters now, if there is one.
    gpu: Option<&'a (dyn Fn() -> Stats + Sync)>,
    /// By the address a tensor starts at: where it ends, and its slot.
    tensors: BTreeMap<usize, (usize, usize)>,
    /// The tensors' slots, then [`OTHER`] of each layer and of none.
    slots: Vec<Slot>,
    others: usize,
    layers: usize,
    /// The layer of the last matrix called; `layers` for none.
    layer: AtomicUsize,
    phase: AtomicUsize,
    /// Time in rounds and in calls outside them; nothing of it overlaps.
    covered: [AtomicU64; 2],
    /// A pool round is running.
    in_round: AtomicBool,
    /// The slots called in it, and the first and past-last row of all calls.
    round_slots: [AtomicUsize; SHARE],
    round_rows: [AtomicUsize; 2],
    /// When the running shared call was submitted.
    started: AtomicU64,
}

impl core::fmt::Debug for Profile<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Profile over {}", self.inner.name())
    }
}

impl<'a> Profile<'a> {
    /// `tensors`: the name and bytes of every tensor the model's matrices lie
    /// in. Matrices are told apart by where their bytes are.
    pub fn new<'t>(
        inner: &'a dyn Backend,
        now: &'a (dyn Fn() -> u64 + Sync),
        gpu: Option<&'a (dyn Fn() -> Stats + Sync)>,
        tensors: impl IntoIterator<Item = (&'t str, &'t [u8])>,
    ) -> Self {
        let mut map = BTreeMap::new();
        let mut slots = Vec::new();
        let mut layers = 0;
        for (name, data) in tensors {
            let (layer, short) = parse(name);
            layers = layers.max(layer.map_or(0, |l| l + 1));
            let start = data.as_ptr() as usize;
            map.insert(start, (start + data.len(), slots.len()));
            slots.push(slot(layer, short));
        }
        let others = slots.len();
        for layer in 0..=layers {
            for op in OTHER {
                slots.push(slot((layer < layers).then_some(layer), op));
            }
        }
        Profile {
            inner,
            now,
            gpu,
            tensors: map,
            slots,
            others,
            layers,
            layer: AtomicUsize::new(layers),
            phase: AtomicUsize::new(0),
            covered: Default::default(),
            in_round: AtomicBool::new(false),
            round_slots: [const { AtomicUsize::new(NONE) }; SHARE],
            round_rows: [AtomicUsize::new(NONE), AtomicUsize::new(0)],
            started: AtomicU64::new(0),
        }
    }

    fn matrix(&self, w: &WeightMatrix<'_>) -> Option<usize> {
        let at = w.held_data().as_ptr() as usize;
        let (_, &(end, i)) = self.tensors.range(..=at).next_back()?;
        let slot = (at < end).then(|| &self.slots[i])?;
        let layer = slot.layer.unwrap_or(self.layers);
        if self.layer.load(Ordering::Relaxed) != layer {
            self.layer.store(layer, Ordering::Relaxed);
        }
        if slot.ty.load(Ordering::Relaxed) == u32::MAX {
            slot.ty.store(w.ty().id(), Ordering::Relaxed);
            slot.rows.store(w.rows() as u64, Ordering::Relaxed);
            slot.cols.store(w.cols() as u64, Ordering::Relaxed);
            slot.row_bytes
                .store(w.row_bytes() as u64, Ordering::Relaxed);
        }
        Some(i)
    }

    fn count(&self, slot: usize) -> &Count {
        &self.slots[slot].phase[self.phase.load(Ordering::Relaxed)]
    }

    /// Run `f` on the calling thread and add its time to what is covered.
    fn timed<R>(&self, f: impl FnOnce() -> R) -> (R, u64) {
        let start = (self.now)();
        let r = f();
        let time = (self.now)().saturating_sub(start);
        self.covered[self.phase.load(Ordering::Relaxed)].fetch_add(time, Ordering::Relaxed);
        (r, time)
    }

    /// A CPU operation of `slot`: part of the running round, or a call of its
    /// own.
    fn run<R>(&self, slot: usize, rows: Option<Range<usize>>, f: impl FnOnce() -> R) -> R {
        // Read before writing: workers share these lines.
        let note = |at: &AtomicUsize, v: usize, beyond: fn(usize, usize) -> bool| {
            if beyond(v, at.load(Ordering::Relaxed)) {
                at.store(v, Ordering::Relaxed);
            }
        };
        if self.in_round.load(Ordering::Relaxed) {
            for at in &self.round_slots {
                let seen = at.load(Ordering::Relaxed);
                if seen == slot
                    || (seen == NONE
                        && at
                            .compare_exchange(NONE, slot, Ordering::Relaxed, Ordering::Relaxed)
                            .map_or_else(|now| now == slot, |_| true))
                {
                    break;
                }
            }
            if let Some(rows) = rows {
                // A lost update only narrows the range by a piece.
                note(&self.round_rows[0], rows.start, |v, at| v < at);
                note(&self.round_rows[1], rows.end, |v, at| v > at);
            }
            return f();
        }
        let (r, time) = self.timed(f);
        let row_bytes = self.slots[slot].row_bytes.load(Ordering::Relaxed);
        let count = self.count(slot);
        count.calls.fetch_add(1, Ordering::Relaxed);
        count.wall.fetch_add(time, Ordering::Relaxed);
        if let Some(rows) = rows {
            count
                .bytes
                .fetch_add(rows.len() as u64 * row_bytes, Ordering::Relaxed);
        }
        r
    }

    /// Time a round of the pool, for what it computes. A round of several
    /// matrices is divided between them by their sizes.
    fn round<R>(&self, f: impl FnOnce() -> R) -> R {
        for slot in &self.round_slots {
            slot.store(NONE, Ordering::Relaxed);
        }
        self.round_rows[0].store(NONE, Ordering::Relaxed);
        self.round_rows[1].store(0, Ordering::Relaxed);
        self.in_round.store(true, Ordering::Relaxed);
        let (r, time) = self.timed(f);
        self.in_round.store(false, Ordering::Relaxed);
        let slots = self
            .round_slots
            .each_ref()
            .map(|s| s.load(Ordering::Relaxed));
        let slots = &slots[..slots.iter().take_while(|&&s| s != NONE).count()];
        let size = |slot: usize| {
            let s = &self.slots[slot];
            let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
            (get(&s.rows) * get(&s.row_bytes), get(&s.row_bytes))
        };
        let whole: u64 = slots.iter().map(|&s| size(s).0).sum();
        for &slot in slots {
            let (bytes, row_bytes) = size(slot);
            let [first, end] = [0, 1].map(|i| self.round_rows[i].load(Ordering::Relaxed));
            // Alone, the rows asked for: perhaps the CPU's share.
            let bytes = match slots {
                [_] => end.saturating_sub(first) as u64 * row_bytes,
                _ => bytes,
            };
            let part = match slots {
                [_] => time,
                _ if whole > 0 => {
                    (u128::from(time) * u128::from(size(slot).0) / u128::from(whole)) as u64
                }
                _ => time / slots.len() as u64,
            };
            let count = self.count(slot);
            count.calls.fetch_add(1, Ordering::Relaxed);
            count.wall.fetch_add(part, Ordering::Relaxed);
            count.bytes.fetch_add(bytes, Ordering::Relaxed);
        }
        r
    }

    /// `pool`, its rounds timed. Use it for every call that goes through this
    /// backend.
    pub fn pool<'p>(&'p self, pool: &'p dyn WorkerPool) -> Rounds<'p, 'a> {
        Rounds {
            profile: self,
            pool,
        }
    }

    fn other<R>(&self, op: usize, f: impl FnOnce() -> R) -> R {
        let layer = self.layer.load(Ordering::Relaxed);
        self.run(self.others + layer * OTHER.len() + op, None, f)
    }

    /// Run `f` and add what it changed in the GPU's counters to `count`.
    fn with_gpu<R>(&self, count: &Count, f: impl FnOnce() -> R) -> R {
        let Some(gpu) = self.gpu else {
            return f();
        };
        let before = gpu_counts(&gpu());
        let r = f();
        for ((to, after), before) in count.gpu.iter().zip(gpu_counts(&gpu())).zip(before) {
            to.fetch_add(after.saturating_sub(before), Ordering::Relaxed);
        }
        r
    }

    /// A call on a matrix: the GPU's if it takes it whole, else the CPU's.
    fn call(&self, w: &WeightMatrix<'_>, rows: Range<usize>, f: impl FnOnce()) {
        let Some(slot) = self.matrix(w) else {
            return f();
        };
        // Workers never call a matrix the GPU takes whole.
        if !self.in_round.load(Ordering::Relaxed) && self.inner.takes_whole(w) {
            let count = self.count(slot);
            let (_, time) = self.timed(|| self.with_gpu(count, f));
            count.calls.fetch_add(1, Ordering::Relaxed);
            count.whole.fetch_add(time, Ordering::Relaxed);
        } else {
            self.run(slot, Some(rows), f);
        }
    }

    /// One line a phase, one a slot and phase that was called. `phases`: each
    /// one's tokens and wall time, as the caller measured them.
    pub fn report(&self, phases: &[(Phase, usize, u64)], say: &mut dyn FnMut(Arguments<'_>)) {
        for &(phase, tokens, wall) in phases {
            let p = phase as usize;
            let name = phase_name(p);
            let covered = self.covered[p].load(Ordering::Relaxed);
            say(format_args!(
                "bmprof phase phase={name} tokens={tokens} wall_ns={wall} covered_ns={covered}"
            ));
        }
        for slot in &self.slots {
            for (p, c) in slot.phase.iter().enumerate() {
                let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
                if get(&c.calls) == 0 {
                    continue;
                }
                let ty = compute::GgmlType::from_id(slot.ty.load(Ordering::Relaxed))
                    .map_or("-", |t| t.name());
                let layer = slot.layer.map_or(-1, |l| l as i64);
                let line = Line(c);
                say(format_args!(
                    "bmprof op phase={} layer={layer} name={} type={ty} rows={} cols={} \
                     calls={} wall_ns={} bytes={} start_ns={} beside_ns={} \
                     finish_ns={} whole_ns={}{line}",
                    phase_name(p),
                    slot.name,
                    get(&slot.rows),
                    get(&slot.cols),
                    get(&c.calls),
                    get(&c.wall),
                    get(&c.bytes),
                    get(&c.start),
                    get(&c.beside),
                    get(&c.finish),
                    get(&c.whole),
                ));
            }
        }
    }
}

fn phase_name(p: usize) -> &'static str {
    if p == Phase::Decode as usize {
        "decode"
    } else {
        "prefill"
    }
}

/// The GPU's counters of a slot, if it has any.
struct Line<'a>(&'a Count);

impl core::fmt::Display for Line<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (name, value) in GPU.iter().zip(&self.0.gpu) {
            let value = value.load(Ordering::Relaxed);
            if value > 0 {
                write!(f, " {name}={value}")?;
            }
        }
        Ok(())
    }
}

impl Backend for Profile<'_> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn lost(&self) -> bool {
        self.inner.lost()
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.wants_wide_rows(w)
    }

    fn begin_phase(&self, phase: Phase) {
        self.phase.store(phase as usize, Ordering::Relaxed);
        self.inner.begin_phase(phase);
    }

    fn takes_whole(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.takes_whole(w)
    }

    fn shares(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.shares(w)
    }

    fn start_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
    ) -> usize {
        let Some(slot) = self.matrix(w) else {
            return self.inner.start_matmul(w, x, xq, xq_k, tokens);
        };
        let count = self.count(slot);
        let (rows, time) =
            self.timed(|| self.with_gpu(count, || self.inner.start_matmul(w, x, xq, xq_k, tokens)));
        if rows > 0 {
            count.start.fetch_add(time, Ordering::Relaxed);
            self.started.store((self.now)(), Ordering::Relaxed);
        }
        rows
    }

    fn finish_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> bool {
        let Some(slot) = self.matrix(w) else {
            return self.inner.finish_matmul(w, x, xq, xq_k, tokens, out);
        };
        let count = self.count(slot);
        let beside = (self.now)().saturating_sub(self.started.load(Ordering::Relaxed));
        count.beside.fetch_add(beside, Ordering::Relaxed);
        let (done, time) = self.timed(|| {
            self.with_gpu(count, || {
                self.inner.finish_matmul(w, x, xq, xq_k, tokens, out)
            })
        });
        count.finish.fetch_add(time, Ordering::Relaxed);
        done
    }

    fn matvec(&self, w: &WeightMatrix<'_>, x: &Activation<'_>, rows: Range<usize>, o: &mut [f32]) {
        self.call(w, rows.clone(), || self.inner.matvec(w, x, rows, o));
    }

    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.call(w, rows.clone(), || {
            self.inner.matmul(w, x, xq, xq_k, tokens, rows, out)
        });
    }

    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.other(0, || self.inner.quantize_row_q8_0(x, out));
    }

    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.other(0, || self.inner.quantize_row_q8_k(x, out));
    }

    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.other(1, || self.inner.rmsnorm(out, x, weight, eps));
    }

    fn softmax(&self, x: &mut [f32]) {
        self.other(2, || self.inner.softmax(x));
    }

    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.other(3, || self.inner.dot(a, b))
    }

    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.other(4, || self.inner.axpy(a, x, y));
    }

    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.other(5, || self.inner.silu_mul(gate, up));
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u16],
        v: &[u16],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.other(6, || {
            self.inner.attention_head_f16_batch(
                n,
                q,
                q_stride,
                k,
                v,
                kv_lens,
                head_dim,
                scale,
                scores,
                scores_stride,
                out,
                out_stride,
            );
        });
    }

    fn attention_head_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.other(6, || {
            self.inner
                .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out);
        });
    }

    fn attention_head_q8(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.other(6, || {
            self.inner
                .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out);
        });
    }

    fn attention_head(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.other(6, || {
            self.inner
                .attention_head(q, k, v, kv_len, head_dim, scale, scores, out);
        });
    }

    fn attention_head_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        v: &[f32],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.other(6, || {
            self.inner.attention_head_batch(
                n,
                q,
                q_stride,
                k,
                v,
                kv_lens,
                head_dim,
                scale,
                scores,
                scores_stride,
                out,
                out_stride,
            );
        });
    }

    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.other(7, || self.inner.conv_silu(data, state, weights, channels));
    }

    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.other(8, || self.inner.kv_scores4(codec, q, rows, scale, out));
    }
    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.other(8, || self.inner.kv_accumulate4(codec, p, rows, out));
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.other(8, || self.inner.kv_weights(logits, floor))
    }
    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.other(8, || self.inner.kv_scores(codec, q, rows, scale, out));
    }
    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.other(8, || self.inner.kv_accumulate(codec, p, rows, out));
    }

    fn delta_net_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        gate: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        self.other(8, || {
            self.inner
                .delta_net_step(state, q, k, v, beta, gate, delta, out);
        });
    }
}

/// [`Profile::pool`].
pub struct Rounds<'p, 'a> {
    profile: &'p Profile<'a>,
    pool: &'p dyn WorkerPool,
}

impl core::fmt::Debug for Rounds<'_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Rounds of {} workers", self.pool.workers())
    }
}

impl WorkerPool for Rounds<'_, '_> {
    fn workers(&self) -> usize {
        self.pool.workers()
    }

    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        self.profile.round(|| self.pool.run(n_tasks, f));
    }

    fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
        self.pool.worker_stats(out)
    }

    fn reset_worker_stats(&self) {
        self.pool.reset_worker_stats();
    }

    fn inline_work_threshold(&self) -> u64 {
        self.pool.inline_work_threshold()
    }

    fn run_chunked(
        &self,
        data: &mut [f32],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        self.profile
            .round(|| self.pool.run_chunked(data, chunk_len, f));
    }

    fn run_chunked_bytes(
        &self,
        data: &mut [u8],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) {
        self.profile
            .round(|| self.pool.run_chunked_bytes(data, chunk_len, f));
    }
}
