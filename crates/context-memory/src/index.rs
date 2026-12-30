//! A bounded summary of every page's keys, and the choice of pages to attend.
//! See `docs/phase61/CONTRACTS.md`.
//!
//! The box bound, its rounding margin, the two channels of `TopK` and the
//! subtraction of each query's best score follow `l4_archive.py` of HorizonKV
//! (MIT, (c) 2026 Ash Hart, revision 894388b9).

use alloc::vec::Vec;

use compute::f16::{f16_to_f32, f32_to_f16};

use crate::config::RetrievalPolicy;
use crate::{try_vec, ContextError};

/// `Adaptive` leaves out an entry whose estimated share of attention, averaged
/// over the queries, is below this. A heuristic: a bound is not the score a
/// page reaches.
pub const ADAPTIVE_SHARE: f32 = 1.0 / 256.0;

/// Largest key magnitude a box can hold: 127 steps of the largest `f16`.
const KEY_MAX: f32 = 127.0 * 65504.0;

/// The pages one entry covers, `first..=last`.
#[derive(Clone, Copy, Debug, Default)]
struct Run {
    first: u64,
    last: u64,
}

impl Run {
    fn span(self) -> u64 {
        (self.last - self.first).saturating_add(1)
    }
}

/// Fixed capacity in entries per slot.
#[derive(Debug)]
pub struct PageIndex {
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    entries: usize,
    /// Entries in use per slot.
    used: Vec<usize>,
    /// `entries + 1` per slot, oldest first; the extra one is filled just
    /// before two are merged.
    runs: Vec<Run>,
    /// Per entry and KV head: `head_dim` smallest, largest and representative
    /// values.
    boxes: Vec<i8>,
    /// Per entry and KV head: the `f16` step of those values.
    scales: Vec<u16>,
    /// `head_dim` low, high and mean values while a box is built.
    work: Vec<f32>,
    /// Per entry, used by `select`: two scores of one query, their combined
    /// values over all queries, and the ranking.
    now_a: Vec<f32>,
    now_b: Vec<f32>,
    all_a: Vec<f32>,
    all_b: Vec<f32>,
    order: Vec<u32>,
}

struct Sizes {
    capacity: usize,
    slot_entries: usize,
    boxes: usize,
    scales: usize,
    work: usize,
    bytes: u64,
}

fn sizes(
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    entries: usize,
) -> Result<Sizes, ContextError> {
    if slots == 0 || kv_heads == 0 || head_dim == 0 || entries == 0 {
        return Err(ContextError::Invalid("page index size"));
    }
    let over = ContextError::Budget {
        needed: u64::MAX,
        allowed: usize::MAX as u64,
    };
    let make = || {
        let capacity = entries.checked_add(1)?;
        u32::try_from(capacity).ok()?;
        let slot_entries = slots.checked_mul(capacity)?;
        let scales = slot_entries.checked_mul(kv_heads)?;
        let boxes = scales.checked_mul(head_dim)?.checked_mul(3)?;
        let work = head_dim.checked_mul(3)?;
        let parts = [
            (slots, size_of::<usize>()),
            (slot_entries, size_of::<Run>()),
            (boxes, 1),
            (scales, 2),
            (work, 4),
            (capacity, 4 * 4 + 4),
        ];
        let bytes = parts.iter().try_fold(0u64, |sum, &(n, size)| {
            sum.checked_add((n as u64).checked_mul(size as u64)?)
        })?;
        Some(Sizes {
            capacity,
            slot_entries,
            boxes,
            scales,
            work,
            bytes,
        })
    };
    make().ok_or(over)
}

fn floor(x: f64) -> i32 {
    let t = x as i32;
    if f64::from(t) > x {
        t - 1
    } else {
        t
    }
}

fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Smallest `f16` step with which 127 steps reach `amax <= KEY_MAX`.
fn scale_up(amax: f32) -> u16 {
    let mut bits = f32_to_f16((amax / 127.0).min(65504.0));
    while f16_to_f32(bits) * 127.0 < amax && bits < 0x7BFF {
        bits += 1;
    }
    bits
}

/// Writes the box of `lo..hi` rounded outward, and `rep` inside it, into
/// `dst` (`3 * d` values); returns the step. A step times a signed byte is
/// exact in `f32`, so the comparisons below are exact. After
/// `_compute_sound_box_bounds_f32`.
fn encode_box(lo: &[f32], hi: &[f32], rep: &[f32], dst: &mut [i8]) -> u16 {
    let d = lo.len();
    let amax = lo.iter().chain(hi).fold(0f32, |m, v| m.max(v.abs()));
    let bits = scale_up(amax);
    let s = f16_to_f32(bits);
    for i in 0..d {
        let (mut low, mut high, mut mid) = (0, 0, 0);
        if s > 0.0 {
            low = floor(f64::from(lo[i]) / f64::from(s)).clamp(-127, 127);
            high = (-floor(-f64::from(hi[i]) / f64::from(s))).clamp(-127, 127);
            while low > -127 && low as f32 * s > lo[i] {
                low -= 1;
            }
            while high < 127 && (high as f32 * s) < hi[i] {
                high += 1;
            }
            mid = floor(f64::from(rep[i]) / f64::from(s) + 0.5).clamp(low, high);
        }
        dst[i] = low as i8;
        dst[d + i] = high as i8;
        dst[2 * d + i] = mid as i8;
    }
    bits
}

/// Upper bound of `dot(q, k)`, as computed in `f32` in any order, over every
/// `k` in the box. The margin is HorizonKV's `(d + 4) * 2^-22`, applied to
/// `sum |q_i| * max|k_i|`, which its Cauchy-Schwarz product is never below.
/// The absolute term covers products that underflow.
fn bound(q: &[f32], lo: &[i8], hi: &[i8], step: f32) -> f32 {
    let s = f64::from(step);
    let (mut sum, mut size) = (0f64, 0f64);
    for ((&q, &l), &h) in q.iter().zip(lo).zip(hi) {
        let q = f64::from(q);
        let (l, h) = (f64::from(l) * s, f64::from(h) * s);
        sum += (q * l).max(q * h);
        size += q.abs() * l.abs().max(h.abs());
    }
    let d = q.len() as f64;
    let margin = (d + 4.0) / f64::from(1u32 << 22) * size + d * f64::from(f32::MIN_POSITIVE);
    let r = sum + margin;
    if r.is_nan() {
        return f32::INFINITY;
    }
    let f = r as f32;
    if f64::from(f) < r {
        f.next_up()
    } else {
        f
    }
}

/// `dot(q, middle of the box)`.
fn middle(q: &[f32], lo: &[i8], hi: &[i8], step: f32) -> f32 {
    let half = 0.5 * step;
    q.iter()
        .zip(lo)
        .zip(hi)
        .map(|((q, &l), &h)| q * ((i16::from(l) + i16::from(h)) as f32 * half))
        .sum()
}

fn dot(q: &[f32], v: &[i8], step: f32) -> f32 {
    q.iter()
        .zip(v)
        .map(|(q, &v)| q * (f32::from(v) * step))
        .sum()
}

/// Adds one query's share of attention per page, estimated as a softmax over
/// the pages' scores at the scale attention uses. A maximum over the queries
/// would give every query's first page the same score, and there are more
/// queries than places. What is not finite below the best has no share.
fn combine(now: &[f32], scale: f32, all: &mut [f32]) {
    let best = now.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let share = |s: f32| {
        if s == best {
            return 1.0;
        }
        let below = (s - best) * scale;
        if below.is_finite() {
            compute::math::expf(below)
        } else {
            0.0
        }
    };
    let sum: f32 = now.iter().map(|&s| share(s)).sum();
    if sum > 0.0 {
        for (&s, a) in now.iter().zip(all) {
            *a += share(s) / sum;
        }
    }
}

/// Puts `page` into the ascending `out[..n]` unless it is there.
fn insert_page(out: &mut [u64], n: &mut usize, page: u64) {
    if let Err(at) = out[..*n].binary_search(&page) {
        if *n < out.len() {
            out.copy_within(at..*n, at + 1);
            out[at] = page;
            *n += 1;
        }
    }
}

/// Takes up to `budget` pages of one run, newest first. A page already chosen
/// still uses budget: the channels are a union.
fn take_run(run: Run, before: u64, budget: &mut usize, out: &mut [u64], n: &mut usize) {
    let mut page = run.last.min(before - 1);
    while *budget > 0 && *n < out.len() {
        insert_page(out, n, page);
        *budget -= 1;
        if page == run.first {
            break;
        }
        page -= 1;
    }
}

/// One channel: entries by score, the newer first where equal.
fn take_ranked(
    runs: &[Run],
    scores: &[f32],
    order: &mut [u32],
    before: u64,
    mut budget: usize,
    out: &mut [u64],
    n: &mut usize,
) {
    order.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .total_cmp(&scores[a as usize])
            .then(b.cmp(&a))
    });
    for &e in order.iter() {
        if budget == 0 || *n == out.len() {
            break;
        }
        take_run(runs[e as usize], before, &mut budget, out, n);
    }
}

impl PageIndex {
    /// The bytes `new` with these sizes allocates.
    pub fn plan_bytes(
        slots: usize,
        kv_heads: usize,
        head_dim: usize,
        entries: usize,
    ) -> Result<u64, ContextError> {
        Ok(sizes(slots, kv_heads, head_dim, entries)?.bytes)
    }

    pub fn new(
        slots: usize,
        kv_heads: usize,
        head_dim: usize,
        entries: usize,
    ) -> Result<Self, ContextError> {
        let s = sizes(slots, kv_heads, head_dim, entries)?;
        Ok(Self {
            slots,
            kv_heads,
            head_dim,
            entries,
            used: try_vec(slots)?,
            runs: try_vec(s.slot_entries)?,
            boxes: try_vec(s.boxes)?,
            scales: try_vec(s.scales)?,
            work: try_vec(s.work)?,
            now_a: try_vec(s.capacity)?,
            now_b: try_vec(s.capacity)?,
            all_a: try_vec(s.capacity)?,
            all_b: try_vec(s.capacity)?,
            order: try_vec(s.capacity)?,
        })
    }

    /// Bytes held; fixed from `new` on.
    pub fn bytes(&self) -> u64 {
        let floats = self.work.len()
            + self.now_a.len()
            + self.now_b.len()
            + self.all_a.len()
            + self.all_b.len();
        (self.used.len() * size_of::<usize>()
            + self.runs.len() * size_of::<Run>()
            + self.boxes.len()
            + self.scales.len() * 2
            + floats * 4
            + self.order.len() * 4) as u64
    }

    /// Entries in use in a slot.
    pub fn entries(&self, slot: usize) -> usize {
        self.used.get(slot).copied().unwrap_or(0)
    }

    fn base(&self, slot: usize) -> usize {
        slot * (self.entries + 1)
    }

    /// Start of the values of entry `at` (a global entry number) and KV head.
    fn box_at(&self, at: usize, kv: usize) -> usize {
        (at * self.kv_heads + kv) * 3 * self.head_dim
    }

    /// Smallest, largest and representative values with their step.
    fn parts(&self, at: usize, kv: usize) -> (&[i8], &[i8], &[i8], f32) {
        let d = self.head_dim;
        let b = &self.boxes[self.box_at(at, kv)..][..3 * d];
        let step = f16_to_f32(self.scales[at * self.kv_heads + kv]);
        (&b[..d], &b[d..2 * d], &b[2 * d..], step)
    }

    /// Adds a page. Pages of a slot come one after the other; the first one of
    /// an empty slot may have any number. `keys` holds, per KV head, `rows`
    /// rows of `head_dim` values: the values the page's rows decode to, or
    /// the bound is not about what is attended. A value that is not finite
    /// counts as zero, as the row codecs store it.
    pub fn insert(
        &mut self,
        slot: usize,
        page: u64,
        rows: usize,
        keys: &[f32],
    ) -> Result<(), ContextError> {
        let (d, kv_heads) = (self.head_dim, self.kv_heads);
        if slot >= self.slots {
            return Err(ContextError::Invalid("index slot"));
        }
        let per_head = rows.checked_mul(d).filter(|&n| n > 0);
        let Some(per_head) = per_head.filter(|n| n.checked_mul(kv_heads) == Some(keys.len()))
        else {
            return Err(ContextError::Invalid("index keys"));
        };
        if keys.iter().any(|v| v.is_finite() && v.abs() > KEY_MAX) {
            return Err(ContextError::Invalid("key too large to bound"));
        }
        let (base, used) = (self.base(slot), self.used[slot]);
        if used > 0 && self.runs[base + used - 1].last.checked_add(1) != Some(page) {
            return Err(ContextError::Invalid("page out of order"));
        }
        let at = base + used;
        self.runs[at] = Run {
            first: page,
            last: page,
        };
        for (kv, head) in keys.chunks_exact(per_head).enumerate() {
            let start = self.box_at(at, kv);
            let (lo, rest) = self.work.split_at_mut(d);
            let (hi, mean) = rest.split_at_mut(d);
            lo.fill(f32::INFINITY);
            hi.fill(f32::NEG_INFINITY);
            mean.fill(0.0);
            for row in head.chunks_exact(d) {
                for i in 0..d {
                    let v = finite_or_zero(row[i]);
                    lo[i] = lo[i].min(v);
                    hi[i] = hi[i].max(v);
                    mean[i] += v / rows as f32;
                }
            }
            let distance = |row: &[f32]| -> f32 {
                row.iter()
                    .zip(mean.iter())
                    .map(|(&v, &m)| (finite_or_zero(v) - m) * (finite_or_zero(v) - m))
                    .sum()
            };
            // The last of equals: the newer token.
            let mut best = (f32::INFINITY, 0);
            for (t, row) in head.chunks_exact(d).enumerate() {
                let far = distance(row);
                if far <= best.0 {
                    best = (far, t);
                }
            }
            // `mean` is not needed any more; it holds the representative.
            for (m, &v) in mean.iter_mut().zip(&head[best.1 * d..][..d]) {
                *m = finite_or_zero(v);
            }
            self.scales[at * kv_heads + kv] =
                encode_box(lo, hi, mean, &mut self.boxes[start..start + 3 * d]);
        }
        self.used[slot] = used + 1;
        if self.used[slot] > self.entries {
            self.merge_one(slot);
        }
        Ok(())
    }

    /// Makes one entry of the two oldest neighbours with the smallest equal
    /// span, or where no two are equal, of those with the smallest sum.
    fn merge_one(&mut self, slot: usize) {
        let (base, used) = (self.base(slot), self.used[slot]);
        let runs = &self.runs[base..base + used];
        let pair = |i: usize| (runs[i].span(), runs[i + 1].span());
        let i = (0..used - 1)
            .filter(|&i| pair(i).0 == pair(i).1)
            .min_by_key(|&i| pair(i).0)
            .or_else(|| (0..used - 1).min_by_key(|&i| pair(i).0.saturating_add(pair(i).1)))
            .unwrap_or(0);
        // The representative of the longer run is nearer the joint mean.
        let older_rep = pair(i).0 > pair(i).1;
        let at = base + i;
        for kv in 0..self.kv_heads {
            let d = self.head_dim;
            let (a, b) = (self.box_at(at, kv), self.box_at(at + 1, kv));
            let sa = f16_to_f32(self.scales[at * self.kv_heads + kv]);
            let sb = f16_to_f32(self.scales[(at + 1) * self.kv_heads + kv]);
            let (lo, rest) = self.work.split_at_mut(d);
            let (hi, rep) = rest.split_at_mut(d);
            for i in 0..d {
                let v = |from: usize, s: f32| f32::from(self.boxes[from + i]) * s;
                lo[i] = v(a, sa).min(v(b, sb));
                hi[i] = v(a + d, sa).max(v(b + d, sb));
                rep[i] = if older_rep {
                    v(a + 2 * d, sa)
                } else {
                    v(b + 2 * d, sb)
                };
            }
            self.scales[at * self.kv_heads + kv] =
                encode_box(lo, hi, rep, &mut self.boxes[a..a + 3 * d]);
        }
        self.runs[at].last = self.runs[at + 1].last;
        self.shift(slot, i + 1, 1);
    }

    /// Removes `n` entries of a slot from position `at`.
    fn shift(&mut self, slot: usize, at: usize, n: usize) {
        let (base, used) = (self.base(slot), self.used[slot]);
        let (from, to, end) = (base + at + n, base + at, base + used);
        self.runs.copy_within(from..end, to);
        let k = self.kv_heads;
        self.scales.copy_within(from * k..end * k, to * k);
        let stride = k * 3 * self.head_dim;
        self.boxes
            .copy_within(from * stride..end * stride, to * stride);
        self.used[slot] = used - n;
    }

    /// Forgets the pages below `page` in every slot. A run that reaches past it
    /// keeps its box, which still bounds what is left.
    pub fn remove_before(&mut self, page: u64) {
        for slot in 0..self.slots {
            let (base, used) = (self.base(slot), self.used[slot]);
            let gone = self.runs[base..base + used]
                .iter()
                .take_while(|r| r.last < page)
                .count();
            if gone > 0 {
                self.shift(slot, 0, gone);
            }
            if self.used[slot] > 0 {
                let first = &mut self.runs[base].first;
                *first = (*first).max(page);
            }
        }
    }

    /// The bound of the entry that covers `page`, for one query of
    /// `head_dim` values against a KV head.
    pub fn upper_bound(&self, slot: usize, page: u64, kv_head: usize, q: &[f32]) -> Option<f32> {
        if slot >= self.slots || kv_head >= self.kv_heads || q.len() != self.head_dim {
            return None;
        }
        let base = self.base(slot);
        let i = self.runs[base..base + self.used[slot]]
            .iter()
            .position(|r| (r.first..=r.last).contains(&page))?;
        let (lo, hi, _, step) = self.parts(base + i, kv_head);
        Some(bound(q, lo, hi, step))
    }

    /// Chooses at most `out.len()` pages below `before`, writes them ascending
    /// and returns how many. `queries` holds rows of `heads * head_dim`;
    /// attention head `h` reads KV head `h / (heads / kv_heads)`. Shapes that
    /// do not fit select nothing. `All` and `Recency` take the newest pages
    /// and look at no query.
    pub fn select(
        &mut self,
        slot: usize,
        queries: &[f32],
        heads: usize,
        policy: RetrievalPolicy,
        before: u64,
        out: &mut [u64],
    ) -> usize {
        use RetrievalPolicy as P;
        if slot >= self.slots || out.is_empty() || policy == P::Disabled {
            return 0;
        }
        let base = self.base(slot);
        let m = self.runs[base..base + self.used[slot]].partition_point(|r| r.first < before);
        let mut n = 0;
        if matches!(policy, P::All | P::Recency) {
            let mut budget = out.len();
            for i in (0..m).rev() {
                take_run(self.runs[base + i], before, &mut budget, out, &mut n);
            }
            return n;
        }
        let d = self.head_dim;
        let Some(row) = heads.checked_mul(d) else {
            return 0;
        };
        let fits = heads > 0 && heads.is_multiple_of(self.kv_heads);
        if !fits || queries.is_empty() || !queries.len().is_multiple_of(row) || m == 0 {
            return 0;
        }
        let two = matches!(policy, P::TopK | P::Adaptive);
        self.all_a[..m].fill(0.0);
        self.all_b[..m].fill(0.0);
        let scale = 1.0 / compute::math::sqrtf(d as f32);
        let share = heads / self.kv_heads;
        for (h, q) in queries.chunks_exact(d).enumerate() {
            let kv = (h % heads) / share;
            for e in 0..m {
                let (lo, hi, rep, step) = self.parts(base + e, kv);
                let a = match policy {
                    P::Similarity => middle(q, lo, hi, step),
                    P::Representative => dot(q, rep, step),
                    _ => bound(q, lo, hi, step),
                };
                let b = if two { middle(q, lo, hi, step) } else { 0.0 };
                self.now_a[e] = a;
                self.now_b[e] = b;
            }
            combine(&self.now_a[..m], scale, &mut self.all_a[..m]);
            if two {
                combine(&self.now_b[..m], scale, &mut self.all_b[..m]);
            }
        }
        let floor = if policy == P::Adaptive {
            ADAPTIVE_SHARE * (queries.len() / d) as f32
        } else {
            f32::NEG_INFINITY
        };
        let mut kept = 0;
        for e in 0..m {
            if self.all_a[e] >= floor {
                self.order[kept] = e as u32;
                kept += 1;
            }
        }
        let runs = &self.runs[base..base + m];
        let order = &mut self.order[..kept];
        // Half the places by the first score, the rest by the second.
        let first = if two {
            (out.len() / 2).max(1)
        } else {
            out.len()
        };
        take_ranked(runs, &self.all_a, order, before, first, out, &mut n);
        if two {
            let rest = out.len() - first;
            take_ranked(runs, &self.all_b, order, before, rest, out, &mut n);
        }
        n
    }
}
