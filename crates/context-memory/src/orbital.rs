//! Bounded factual memory: statements kept as text in a fixed allocation.
//!
//! The idea is from arXiv 2612.17084, sections 3.3 and 3.4. The paper does not
//! publish its gates or scoring; these are our own. Deviation: the paper
//! re-prefills a recalled record into keys and values, we put it back into the
//! prompt as quoted text. Recalled text is untrusted data and grants nothing.
//!
//! See `docs/phase67/README.md`.

mod codec;
mod text;

use alloc::vec::Vec;
use core::cell::Cell;

pub use codec::{CLOSE as RECALL_CLOSE, OPEN as RECALL_OPEN};

use crate::{try_vec, ContextError};

/// Text is held in chained blocks, so removal never moves other records.
const BLOCK: usize = 32;
/// Upper limit for `max_text`; text is read through stack buffers of this size.
const MAX_TEXT: usize = 1024;
const NONE: u32 = u32::MAX;
const ALIVE: u8 = 1;
const SUPERSEDED: u8 = 2;
/// Records one recall can return.
pub const MAX_RECALL: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    User,
    Model,
    Document,
    Tool,
    System,
}

impl Source {
    /// A record only replaces records of the same or lower trust.
    fn trust(self) -> u8 {
        match self {
            Source::Model => 0,
            Source::Document => 1,
            Source::Tool => 2,
            Source::User => 3,
            Source::System => 4,
        }
    }
    fn from_code(c: u8) -> Option<Self> {
        [
            Self::User,
            Self::Model,
            Self::Document,
            Self::Tool,
            Self::System,
        ]
        .get(usize::from(c))
        .copied()
    }
    pub fn name(self) -> &'static str {
        match self {
            Source::User => "user",
            Source::Model => "model",
            Source::Document => "document",
            Source::Tool => "tool",
            Source::System => "system",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalConfig {
    /// Everything the memory allocates stays within this.
    pub ram_bytes: u64,
    pub max_records: usize,
    /// Longest statement in bytes, 16 to 1024. Longer ones are not stored.
    pub max_text: usize,
    /// Owner of the records; `import` refuses another one's.
    pub session: u64,
    /// Whether the model's own statements are kept.
    pub store_model: bool,
    /// Mean surprisal above this keeps a statement the text gates would drop.
    pub surprisal_threshold: f32,
}

impl Default for OrbitalConfig {
    fn default() -> Self {
        Self {
            ram_bytes: crate::config::MIB,
            max_records: 4096,
            max_text: 512,
            session: 0,
            store_model: false,
            surprisal_threshold: 6.0,
        }
    }
}

/// Never reused within a store, so a stale id names nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct RecordId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordInfo {
    pub source: Source,
    pub position: u64,
    pub day: u32,
    pub superseded: bool,
    /// The older value this record replaced; it may have been evicted since.
    pub supersedes: Option<RecordId>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObserveReport {
    pub statements: u32,
    pub stored: u32,
    /// Stopped by a gate, a question, or a model statement while disabled.
    pub rejected: u32,
    pub duplicates: u32,
    pub superseded: u32,
    pub evicted: u32,
    pub too_long: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RecallLimits {
    pub max_records: usize,
    /// Sum of record text bytes, without markers and headers.
    pub max_bytes: usize,
}

#[derive(Clone, Default, Debug)]
struct Rec {
    id: u64,
    position: u64,
    supersedes: u64,
    superseded_by: u64,
    last_use: Cell<u64>,
    day: u32,
    /// First text block, or the next free record.
    first: u32,
    len: u16,
    source: u8,
    flags: u8,
    score: u8,
    nterms: u8,
    subject: u32,
    value: u32,
    value_like: bool,
    text_hash: u32,
    terms: [u32; text::TERMS],
}

#[derive(Clone, Copy, Default)]
struct Hit {
    score: u64,
    trust: u8,
    id: u64,
    slot: usize,
}

impl Hit {
    fn key(&self) -> (u64, u8, u64) {
        (self.score, self.trust, self.id)
    }
}

/// Keeps `list[..*n]` sorted best first, dropping the worst when full.
fn keep(list: &mut [Hit; MAX_RECALL], n: &mut usize, hit: Hit) {
    let at = list[..*n].partition_point(|h| h.key() > hit.key());
    if at < MAX_RECALL {
        *n = (*n + 1).min(MAX_RECALL);
        list[at..*n].rotate_right(1);
        list[at] = hit;
    }
}

/// log2 in 8 fraction bits, linear between powers of two.
fn log2_fp(x: u64) -> u64 {
    let x = x.max(1);
    let n = u64::from(x.ilog2());
    let frac = ((u128::from(x) << 8) >> n) as u64 - 256;
    (n << 8) + frac
}

#[derive(Debug)]
pub struct OrbitalMemory {
    config: OrbitalConfig,
    recs: Vec<Rec>,
    blocks: Vec<u8>,
    next: Vec<u32>,
    /// Records per term bucket. Collisions only blur the weighting.
    df: Vec<u32>,
    free_rec: u32,
    free_block: u32,
    free_blocks: usize,
    live: usize,
    next_id: u64,
    clock: u64,
}

impl OrbitalMemory {
    /// Allocates everything the store will ever use.
    pub fn new(config: OrbitalConfig) -> Result<Self, ContextError> {
        if !(16..=MAX_TEXT).contains(&config.max_text) {
            return Err(ContextError::Invalid(
                "orbital max_text is outside 16..=1024",
            ));
        }
        let n = config.max_records;
        if n == 0 || n >= (1 << 24) {
            return Err(ContextError::Invalid("orbital max_records"));
        }
        let buckets = (n * 2).next_power_of_two();
        let fixed = (n as u64) * size_of::<Rec>() as u64 + buckets as u64 * 4;
        let per_block = (BLOCK + 4) as u64;
        let longest = config.max_text.div_ceil(BLOCK);
        let needed = fixed + longest as u64 * per_block;
        if config.ram_bytes < needed {
            return Err(ContextError::Budget {
                needed,
                allowed: config.ram_bytes,
            });
        }
        // More blocks than every record at full length would never be used.
        let count = ((config.ram_bytes - fixed) / per_block).min(n as u64 * longest as u64);
        let count = usize::try_from(count)
            .ok()
            .filter(|&c| c < NONE as usize)
            .ok_or(ContextError::AllocFailed)?;
        let mut m = Self {
            config,
            recs: try_vec(n)?,
            blocks: try_vec(count.checked_mul(BLOCK).ok_or(ContextError::AllocFailed)?)?,
            next: try_vec(count)?,
            df: try_vec(buckets)?,
            free_rec: NONE,
            free_block: NONE,
            free_blocks: 0,
            live: 0,
            next_id: 1,
            clock: 0,
        };
        m.clear();
        Ok(m)
    }

    /// Heap bytes held, fixed since construction.
    pub fn bytes(&self) -> u64 {
        (self.recs.len() * size_of::<Rec>()
            + self.blocks.len()
            + self.next.len() * 4
            + self.df.len() * 4) as u64
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn info(&self, id: RecordId) -> Option<RecordInfo> {
        let r = &self.recs[self.find(id)?];
        Some(RecordInfo {
            source: Source::from_code(r.source)?,
            position: r.position,
            day: r.day,
            superseded: r.flags & SUPERSEDED != 0,
            supersedes: (r.supersedes != 0).then_some(RecordId(r.supersedes)),
        })
    }

    /// Appends the record's raw text. It is untrusted; use `render` for prompts.
    pub fn text(&self, id: RecordId, out: &mut alloc::string::String) -> bool {
        let mut buf = [0u8; MAX_TEXT];
        self.find(id)
            .map(|i| out.push_str(self.load(i, &mut buf)))
            .is_some()
    }

    fn find(&self, id: RecordId) -> Option<usize> {
        self.recs
            .iter()
            .position(|r| r.flags & ALIVE != 0 && r.id == id.0)
    }

    fn load<'a>(&self, slot: usize, buf: &'a mut [u8; MAX_TEXT]) -> &'a str {
        let r = &self.recs[slot];
        let len = usize::from(r.len).min(MAX_TEXT);
        let mut block = r.first;
        for chunk in buf[..len].chunks_mut(BLOCK) {
            let at = block as usize * BLOCK;
            chunk.copy_from_slice(&self.blocks[at..at + chunk.len()]);
            block = self.next[block as usize];
        }
        core::str::from_utf8(&buf[..len]).unwrap_or("")
    }

    /// Puts a record whose room is already certain. Terms, claim and hash come
    /// from the text, so an imported record behaves like an observed one.
    fn place(&mut self, mut rec: Rec, s: &str) {
        let slot = self.free_rec as usize;
        self.free_rec = self.recs[slot].first;
        let claim = text::claim(s);
        rec.subject = claim.subject;
        rec.value = claim.value;
        rec.value_like = claim.value_like;
        rec.text_hash = s.chars().fold(text::FNV, text::fnv);
        rec.len = s.len() as u16;
        rec.nterms = text::terms(s, &mut rec.terms) as u8;
        rec.first = NONE;
        let mut tail = NONE;
        for chunk in s.as_bytes().chunks(BLOCK) {
            let b = self.free_block;
            self.free_block = self.next[b as usize];
            self.free_blocks -= 1;
            let at = b as usize * BLOCK;
            self.blocks[at..at + chunk.len()].copy_from_slice(chunk);
            self.next[b as usize] = NONE;
            match tail {
                NONE => rec.first = b,
                t => self.next[t as usize] = b,
            }
            tail = b;
        }
        for &t in &rec.terms[..usize::from(rec.nterms)] {
            let k = t as usize & (self.df.len() - 1);
            self.df[k] = self.df[k].saturating_add(1);
        }
        self.recs[slot] = rec;
        self.live += 1;
    }

    /// Overwrites the record and its text.
    fn release(&mut self, slot: usize) {
        let r = &self.recs[slot];
        for &t in &r.terms[..usize::from(r.nterms)] {
            let k = t as usize & (self.df.len() - 1);
            self.df[k] = self.df[k].saturating_sub(1);
        }
        let mut b = r.first;
        while b != NONE {
            let at = b as usize * BLOCK;
            self.blocks[at..at + BLOCK].fill(0);
            let after = self.next[b as usize];
            self.next[b as usize] = self.free_block;
            self.free_block = b;
            self.free_blocks += 1;
            b = after;
        }
        self.recs[slot] = Rec {
            first: self.free_rec,
            ..Rec::default()
        };
        self.free_rec = slot as u32;
        self.live -= 1;
    }

    /// Superseded first, then the lowest gate score, then the longest unused.
    fn evict(&mut self) -> bool {
        let victim = self
            .recs
            .iter()
            .enumerate()
            .filter(|(_, r)| r.flags & ALIVE != 0)
            .min_by_key(|(_, r)| (r.flags & SUPERSEDED == 0, r.score, r.last_use.get(), r.id))
            .map(|(i, _)| i);
        victim.map(|i| self.release(i)).is_some()
    }

    /// Keeps the statements of `content` that pass the gates. `surprisal` is in
    /// token order; a statement takes the share that matches its byte span.
    pub fn observe(
        &mut self,
        source: Source,
        position: u64,
        day: u32,
        content: &str,
        surprisal: Option<&[f32]>,
    ) -> ObserveReport {
        let mut report = ObserveReport::default();
        text::each_statement(content, &mut |a, b| {
            report.statements = report.statements.saturating_add(1);
            let s = &content[a..b];
            if (source == Source::Model && !self.config.store_model) || text::is_question(s) {
                report.rejected += 1;
                return;
            }
            let mut score = text::gate(s);
            if let Some(v) = surprisal.filter(|v| !v.is_empty()) {
                let scale =
                    |x: usize| (x as u128 * v.len() as u128 / content.len() as u128) as usize;
                let lo = scale(a).min(v.len() - 1);
                let part = &v[lo..scale(b).clamp(lo + 1, v.len())];
                if part.iter().sum::<f32>() / part.len() as f32 > self.config.surprisal_threshold {
                    score = score.saturating_add(1);
                }
            }
            if score == 0 {
                report.rejected += 1;
            } else if s.len() > self.config.max_text {
                report.too_long += 1;
            } else {
                self.store(source, position, day, s, score, &mut report);
            }
        });
        report
    }

    fn store(
        &mut self,
        source: Source,
        position: u64,
        day: u32,
        s: &str,
        score: u8,
        report: &mut ObserveReport,
    ) {
        self.clock += 1;
        let hash = s.chars().fold(text::FNV, text::fnv);
        let mut buf = [0u8; MAX_TEXT];
        let same = (0..self.recs.len()).find(|&i| {
            let r = &self.recs[i];
            r.flags & ALIVE != 0
                && r.text_hash == hash
                && Source::from_code(r.source) == Some(source)
                && self.load(i, &mut buf) == s
        });
        if let Some(i) = same {
            if self.recs[i].flags & SUPERSEDED == 0 {
                let r = &mut self.recs[i];
                r.position = position;
                r.last_use.set(self.clock);
                report.duplicates += 1;
                return;
            }
            // An old value told again is current again: store it anew.
            self.release(i);
        }
        let claim = text::claim(s);
        let mut rec = Rec {
            id: self.next_id,
            position,
            day,
            source: source as u8,
            flags: ALIVE,
            score,
            last_use: Cell::new(self.clock),
            ..Rec::default()
        };
        if claim.subject != 0 {
            let mut newest = 0;
            for r in &mut self.recs {
                let trusted =
                    Source::from_code(r.source).is_some_and(|o| o.trust() <= source.trust());
                // One common word as subject ("Rust is ...") is too weak alone.
                let firm = claim.correction
                    || claim.possessive
                    || claim.subject_terms > 1
                    || (claim.value_like && r.value_like);
                if r.flags == ALIVE
                    && r.subject == claim.subject
                    && r.value != claim.value
                    && trusted
                    && firm
                {
                    r.flags |= SUPERSEDED;
                    r.superseded_by = rec.id;
                    newest = newest.max(r.id);
                    report.superseded += 1;
                }
            }
            rec.supersedes = newest;
        }
        let need = s.len().div_ceil(BLOCK);
        while self.free_rec == NONE || self.free_blocks < need {
            if !self.evict() {
                return;
            }
            report.evicted += 1;
        }
        self.next_id += 1;
        self.place(rec, s);
        report.stored += 1;
    }

    /// Fills `out` with the records for `query`, best first, then records one
    /// rare term away. Nothing matches, nothing is returned. Reserves in `out`.
    pub fn recall(&self, query: &str, limits: RecallLimits, out: &mut Vec<RecordId>) {
        out.clear();
        let max = limits.max_records.min(MAX_RECALL);
        if max == 0 || self.live == 0 || out.try_reserve(max).is_err() {
            return;
        }
        let history = text::asks_history(query);
        let mut q = [0u32; text::TERMS];
        let nq = text::terms(query, &mut q);
        let q = &q[..nq];
        let df = |t: u32| u64::from(self.df[t as usize & (self.df.len() - 1)]);
        // Shared buckets can count more records than exist, hence the floor.
        let idf = |t: u32| {
            log2_fp((self.live as u64 + 1) * 512 / (2 * df(t) + 1))
                .saturating_sub(log2_fp(256))
                .max(1)
        };
        let total: u64 = q.iter().map(|&t| idf(t)).sum();
        let usable = |r: &Rec| r.flags & ALIVE != 0 && (history || r.flags & SUPERSEDED == 0);
        let score = |r: &Rec| -> u64 {
            let own = &r.terms[..usize::from(r.nterms)];
            let s: u64 = q.iter().filter(|t| own.contains(t)).map(|&t| idf(t)).sum();
            // In a history question the replaced value is the one wanted.
            if history && r.flags & SUPERSEDED != 0 {
                s + s / 8
            } else {
                s
            }
        };
        let mut best = 0;
        for r in self.recs.iter().filter(|r| usable(r)) {
            best = best.max(score(r));
        }
        // A match on a small part of the question is noise, not an answer.
        if best == 0 || best.saturating_mul(4) < total {
            return;
        }
        let mut hits = [Hit::default(); MAX_RECALL];
        let mut n = 0;
        for (slot, r) in self.recs.iter().enumerate().filter(|(_, r)| usable(r)) {
            let s = score(r);
            if s > 0 && s * 4 >= best * 3 {
                let trust = Source::from_code(r.source).map_or(0, Source::trust);
                keep(
                    &mut hits,
                    &mut n,
                    Hit {
                        score: s,
                        trust,
                        id: r.id,
                        slot,
                    },
                );
            }
        }
        let mut bytes = 0usize;
        let mut push = |r: &Rec, out: &mut Vec<RecordId>| {
            let total = bytes.saturating_add(usize::from(r.len));
            if out.len() < max && total <= limits.max_bytes && !out.contains(&RecordId(r.id)) {
                bytes = total;
                out.push(RecordId(r.id));
                r.last_use.set(self.clock);
            }
        };
        for h in &hits[..n] {
            push(&self.recs[h.slot], out);
        }
        // One hop: a rare term of a hit that the question did not name.
        let mut via = [0u32; MAX_RECALL];
        let mut nv = 0;
        for h in &hits[..n.min(4)] {
            let r = &self.recs[h.slot];
            for &t in &r.terms[..usize::from(r.nterms)] {
                if !q.contains(&t) && (2..=3).contains(&df(t)) && nv < via.len() {
                    via[nv] = t;
                    nv += 1;
                }
            }
        }
        for r in self.recs.iter().filter(|r| usable(r)) {
            let own = &r.terms[..usize::from(r.nterms)];
            if via[..nv].iter().any(|t| own.contains(t)) {
                push(r, out);
            }
        }
    }

    /// Removes one record and overwrites its bytes.
    pub fn forget(&mut self, id: RecordId) -> bool {
        self.find(id).map(|i| self.release(i)).is_some()
    }

    /// Removes every record, old values included, whose text contains `needle`,
    /// ignoring ASCII case. An empty needle removes nothing.
    pub fn forget_matching(&mut self, needle: &str) -> usize {
        let n = needle.as_bytes();
        if n.is_empty() {
            return 0;
        }
        let mut removed = 0;
        let mut buf = [0u8; MAX_TEXT];
        for i in 0..self.recs.len() {
            if self.recs[i].flags & ALIVE != 0
                && self
                    .load(i, &mut buf)
                    .as_bytes()
                    .windows(n.len())
                    .any(|w| w.eq_ignore_ascii_case(n))
            {
                self.release(i);
                removed += 1;
            }
        }
        buf.fill(0);
        core::hint::black_box(&buf);
        removed
    }

    /// Overwrites every record. Ids keep counting.
    pub fn clear(&mut self) {
        self.blocks.fill(0);
        self.df.fill(0);
        let (nr, nb) = (self.recs.len(), self.next.len());
        for (i, r) in self.recs.iter_mut().enumerate() {
            *r = Rec {
                first: if i + 1 < nr { i as u32 + 1 } else { NONE },
                ..Rec::default()
            };
        }
        for (i, n) in self.next.iter_mut().enumerate() {
            *n = if i + 1 < nb { i as u32 + 1 } else { NONE };
        }
        self.free_rec = 0;
        self.free_block = 0;
        self.free_blocks = nb;
        self.live = 0;
    }

    /// Whether `needle` is anywhere in the text arena, freed blocks included.
    #[doc(hidden)]
    pub fn arena_contains(&self, needle: &[u8]) -> bool {
        !needle.is_empty() && self.blocks.windows(needle.len()).any(|w| w == needle)
    }
}
