//! What a run has done, kept so that it can be listed and, if it was
//! interrupted between steps, go on.
//!
//! The bytes are `AGH`, a version, the length of the body, the body and the
//! CRC-32 of all before it. The CRC finds damage, not forgery: nothing in the
//! bytes grants a capability or raises a limit.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const MAX_RECORDS: usize = 32;
pub const MAX_NUMBERS: usize = 256;
pub const MAX_TASK: usize = 8 * 1024;
pub const MAX_PENDING: usize = 16 * 1024;
pub(crate) const MAX_ONLY: usize = 64;
/// Longest short text in a record.
pub(crate) const SHORT: usize = 160;
const MAX_BYTES: usize = 128 * 1024;
const MAGIC: &[u8; 4] = b"AGH\x01";

/// One call, or one reply that made none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub step: u16,
    /// The start of what the model was told.
    pub asked: String,
    /// Tool and arguments; empty for a reply without a call.
    pub call: String,
    /// Result, answer or error, short.
    pub result: String,
    pub ok: bool,
    /// Run time, pauses not counted.
    pub started_ns: u64,
    pub took_ns: u64,
    /// Tokens of the reply that this came from.
    pub tokens: u32,
}

/// A run as it stood at the last step boundary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct History {
    pub task: String,
    /// The tools the run was limited to.
    pub only: Option<Vec<String>>,
    pub records: Vec<Record>,
    pub steps: u16,
    pub tokens: u32,
    pub used_ns: u64,
    /// Used by steps that were cut off and are done again.
    pub(crate) lost_steps: u16,
    pub(crate) lost_tokens: u32,
    pub(crate) repairs: u8,
    pub(crate) last_call: String,
    pub(crate) same_calls: u8,
    pub(crate) tool_used: bool,
    pub(crate) numbers: Vec<String>,
    /// An answer was handed back for its numbers.
    pub(crate) rechecked: bool,
    /// What the model is to be told next.
    pub(crate) pending: String,
    /// A tool that changes what the user runs may have begun and its step did
    /// not end.
    pub activating: Option<String>,
    pub ended: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadHistory {
    /// Not a history of this version, or cut short.
    Form,
    Damaged,
}

pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

struct Writer(Vec<u8>);

impl Writer {
    fn num(&mut self, n: u64) {
        self.0.extend_from_slice(&n.to_le_bytes());
    }
    fn text(&mut self, t: &str) {
        self.num(t.len() as u64);
        self.0.extend_from_slice(t.as_bytes());
    }
    fn list(&mut self, items: &[String]) {
        self.num(items.len() as u64);
        items.iter().for_each(|t| self.text(t));
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BadHistory> {
        if n > self.0.len() {
            return Err(BadHistory::Form);
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn num(&mut self) -> Result<u64, BadHistory> {
        let bytes = self.take(8)?.try_into().map_err(|_| BadHistory::Form)?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn small<T: TryFrom<u64>>(&mut self) -> Result<T, BadHistory> {
        T::try_from(self.num()?).map_err(|_| BadHistory::Form)
    }
    fn bounded(&mut self, max: usize) -> Result<usize, BadHistory> {
        let n: usize = self.small()?;
        match n <= max {
            true => Ok(n),
            false => Err(BadHistory::Form),
        }
    }
    fn text(&mut self, max: usize) -> Result<String, BadHistory> {
        let n = self.bounded(max)?;
        core::str::from_utf8(self.take(n)?)
            .map(ToString::to_string)
            .map_err(|_| BadHistory::Form)
    }
    fn list(&mut self, items: usize, each: usize) -> Result<Vec<String>, BadHistory> {
        let n = self.bounded(items)?;
        (0..n).map(|_| self.text(each)).collect()
    }
}

impl History {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer(Vec::new());
        w.text(&self.task);
        w.num(u64::from(self.only.is_some()));
        w.list(self.only.as_deref().unwrap_or(&[]));
        w.num(self.records.len() as u64);
        for r in &self.records {
            w.num(u64::from(r.step));
            w.text(&r.asked);
            w.text(&r.call);
            w.text(&r.result);
            w.num(u64::from(r.ok));
            w.num(r.started_ns);
            w.num(r.took_ns);
            w.num(u64::from(r.tokens));
        }
        w.num(u64::from(self.steps));
        w.num(u64::from(self.tokens));
        w.num(self.used_ns);
        w.num(u64::from(self.lost_steps));
        w.num(u64::from(self.lost_tokens));
        w.num(u64::from(self.repairs));
        w.text(&self.last_call);
        w.num(u64::from(self.same_calls));
        w.num(u64::from(self.tool_used));
        w.list(&self.numbers);
        w.num(u64::from(self.rechecked));
        w.text(&self.pending);
        w.num(u64::from(self.activating.is_some()));
        w.text(self.activating.as_deref().unwrap_or(""));
        w.num(u64::from(self.ended));

        let body = w.0;
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BadHistory> {
        if bytes.len() > MAX_BYTES || !bytes.starts_with(MAGIC) {
            return Err(BadHistory::Form);
        }
        let (all, crc) = bytes
            .len()
            .checked_sub(4)
            .map(|at| bytes.split_at(at))
            .ok_or(BadHistory::Form)?;
        if crc32(all).to_le_bytes() != crc {
            return Err(BadHistory::Damaged);
        }
        let mut r = Reader(all);
        r.take(MAGIC.len())?;
        let len = u32::from_le_bytes(r.take(4)?.try_into().map_err(|_| BadHistory::Form)?);
        if len as usize != r.0.len() {
            return Err(BadHistory::Form);
        }
        let mut h = History {
            task: r.text(MAX_TASK)?,
            ..History::default()
        };
        let limited = r.num()? != 0;
        let only = r.list(MAX_ONLY, SHORT)?;
        h.only = limited.then_some(only);
        for _ in 0..r.bounded(MAX_RECORDS)? {
            h.records.push(Record {
                step: r.small()?,
                asked: r.text(SHORT)?,
                call: r.text(SHORT)?,
                result: r.text(SHORT)?,
                ok: r.num()? != 0,
                started_ns: r.num()?,
                took_ns: r.num()?,
                tokens: r.small()?,
            });
        }
        h.steps = r.small()?;
        h.tokens = r.small()?;
        h.used_ns = r.num()?;
        h.lost_steps = r.small()?;
        h.lost_tokens = r.small()?;
        h.repairs = r.small()?;
        h.last_call = r.text(MAX_PENDING)?;
        h.same_calls = r.small()?;
        h.tool_used = r.num()? != 0;
        h.numbers = r.list(MAX_NUMBERS, SHORT)?;
        h.rechecked = r.num()? != 0;
        h.pending = r.text(MAX_PENDING)?;
        let activating = r.num()? != 0;
        let name = r.text(SHORT)?;
        h.activating = activating.then_some(name);
        h.ended = r.num()? != 0;
        match r.0.is_empty() {
            true => Ok(h),
            false => Err(BadHistory::Form),
        }
    }
}
