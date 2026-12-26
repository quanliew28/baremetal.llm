//! What worked and what did not, kept small and searched without a model.
//!
//! Every text in it came from an app, a model or a user: it is data, never an
//! instruction. It is cleaned when stored and when read back: `<` and control
//! characters are replaced.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use persist::codec::crc32;
use persist::SlotStore;
use storage_api::{FileStore, StorageError};

use crate::score::{without_test_words, Objective};

pub const MAX_ENTRIES: usize = 256;
/// Of the whole record.
pub const MAX_BYTES: usize = 64 * 1024;
pub(crate) const DIR: &str = "experience";
const FILE: &str = "experience/log";
const MAGIC: [u8; 4] = *b"BMEX";
const FORMAT: u16 = 1;
const MAX_WORDS: usize = 32;

/// The longest text of each field, in bytes.
const APP: usize = 24;
const TASK: usize = 128;
const TOOL: usize = 32;
const ERROR: usize = 48;
const DEVICE: usize = 48;
const MODEL: usize = 64;
const RUNTIME: usize = 32;
const TEXT: usize = 160;

/// One thing that was tried.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub app: String,
    /// Words of what was asked for.
    pub task: String,
    pub tool: String,
    /// The kind of diagnostic or trap; empty if nothing was wrong.
    pub error: String,
    pub objective: Option<Objective>,
    pub device: String,
    pub model: String,
    pub runtime: String,
    /// The change, in short.
    pub change: String,
    /// What came of it, with numbers.
    pub result: String,
    pub worked: bool,
    /// Hash of the candidate's canonical source; 0 if there was none.
    pub candidate: u64,
    /// How often it was met. Set by [`Experience::record`].
    pub count: u32,
    /// Higher is newer. Set by [`Experience::record`].
    pub stamp: u64,
}

/// What to look for. Empty fields say nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Query {
    pub app: String,
    pub tool: String,
    pub error: String,
    pub objective: Option<Objective>,
    pub device: String,
    pub model: String,
    pub runtime: String,
    pub words: String,
    pub worked: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub score: u32,
    pub entry: Entry,
}

/// `text` with `<` and control characters replaced, cut to `most` bytes.
pub fn clean(text: &str, most: usize) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let c = match c {
            '<' => '?',
            c if c.is_control() => ' ',
            c => c,
        };
        if out.len() + c.len_utf8() > most {
            break;
        }
        out.push(c);
    }
    out
}

fn cleaned(e: &Entry) -> Entry {
    Entry {
        app: clean(&e.app, APP),
        task: clean(&e.task, TASK),
        tool: clean(&e.tool, TOOL),
        error: clean(&e.error, ERROR),
        device: clean(&e.device, DEVICE),
        model: clean(&e.model, MODEL),
        runtime: clean(&e.runtime, RUNTIME),
        change: clean(&e.change, TEXT),
        result: clean(&without_test_words(&e.result, false), TEXT),
        ..e.clone()
    }
}

fn words(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .take(MAX_WORDS)
        .map(|w| w.to_lowercase())
        .collect()
}

fn same_case(a: &Entry, b: &Entry) -> bool {
    a.app == b.app
        && a.tool == b.tool
        && a.error == b.error
        && a.objective == b.objective
        && a.device == b.device
        && a.model == b.model
        && a.runtime == b.runtime
        && a.change == b.change
        && a.worked == b.worked
        && a.candidate == b.candidate
}

#[derive(Clone, Debug, Default)]
pub struct Experience {
    entries: Vec<Entry>,
    stamp: u64,
    /// Word to the entries that have it.
    index: BTreeMap<String, Vec<u16>>,
    /// Written by a newer build: left as it is.
    keep: bool,
}

impl Experience {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Cleaned, as everything it gives out.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Adds `entry`, or counts it if the same case is held. A success removes
    /// the failures recorded of the same candidate.
    pub fn record(&mut self, entry: Entry) {
        let mut entry = cleaned(&entry);
        self.stamp = self.stamp.saturating_add(1);
        entry.stamp = self.stamp;
        entry.count = 1;
        if entry.worked && entry.candidate != 0 {
            self.entries.retain(|e| {
                e.worked
                    || e.candidate != entry.candidate
                    || e.app != entry.app
                    || e.objective != entry.objective
            });
        }
        if let Some(at) = self.entries.iter().position(|e| same_case(e, &entry)) {
            entry.count = self.entries.remove(at).count.saturating_add(1);
        }
        self.entries.push(entry);
        self.trim();
        self.reindex();
    }

    /// The least useful and oldest go first; the newest always stays.
    fn trim(&mut self) {
        while self.entries.len() > 1
            && (self.entries.len() > MAX_ENTRIES || self.size() > MAX_BYTES)
        {
            let newest = self.entries.len() - 1;
            let victim = self
                .entries
                .iter()
                .take(newest)
                .enumerate()
                .min_by_key(|(_, e)| (e.count, e.stamp))
                .map(|(at, _)| at);
            match victim {
                Some(at) => self.entries.remove(at),
                None => break,
            };
        }
    }

    /// Bytes of [`Self::encode`]: header, stamp and count, then the entries.
    fn size(&self) -> usize {
        let entry = |e: &Entry| {
            let texts = [
                &e.app, &e.task, &e.tool, &e.error, &e.device, &e.model, &e.runtime, &e.change,
                &e.result,
            ];
            texts.iter().map(|t| 4 + t.len()).sum::<usize>() + 22
        };
        24 + self.entries.iter().map(entry).sum::<usize>()
    }

    fn reindex(&mut self) {
        self.index.clear();
        for (at, e) in self.entries.iter().enumerate() {
            let mut all = words(&e.task);
            all.extend(words(&e.change));
            all.extend(words(&e.app));
            all.extend(words(&e.error));
            for word in all {
                self.index.entry(word).or_default().push(at as u16);
            }
        }
    }

    /// Best first: exact fields weigh most, then words; of equals the one met
    /// more often, then the newer.
    pub fn search(&self, query: &Query, most: usize) -> Vec<Found> {
        let mut hits = alloc::vec![0u32; self.entries.len()];
        for word in words(&query.words) {
            for &at in self.index.get(&word).map_or(&[][..], Vec::as_slice) {
                if let Some(hit) = hits.get_mut(usize::from(at)) {
                    *hit += 1;
                }
            }
        }
        let mut found: Vec<(u32, &Entry)> = Vec::new();
        for (e, hit) in self.entries.iter().zip(hits) {
            if query.worked.is_some_and(|w| w != e.worked) {
                continue;
            }
            let exact = |asked: &str, held: &str, weight: u32| {
                if !asked.is_empty() && asked == held {
                    weight
                } else {
                    0
                }
            };
            // Each weight is more than all words together can reach.
            let fields = exact(&query.app, &e.app, 8)
                + exact(&query.error, &e.error, 8)
                + exact(&query.tool, &e.tool, 4)
                + u32::from(query.objective.is_some() && query.objective == e.objective) * 4
                + exact(&query.device, &e.device, 2)
                + exact(&query.model, &e.model, 2)
                + exact(&query.runtime, &e.runtime, 1);
            let score = fields * (MAX_WORDS as u32 + 1) + hit;
            if score > 0 {
                found.push((score, e));
            }
        }
        found.sort_by(|a, b| (b.0, b.1.count, b.1.stamp).cmp(&(a.0, a.1.count, a.1.stamp)));
        found
            .into_iter()
            .take(most)
            .map(|(score, e)| Found {
                score,
                entry: cleaned(e),
            })
            .collect()
    }

    /// The failure recorded of this very candidate of this app.
    pub fn known_failure(&self, candidate_hash: u64, app: &str) -> Option<&Entry> {
        if candidate_hash == 0 {
            return None;
        }
        self.entries
            .iter()
            .rev()
            .find(|e| !e.worked && e.candidate == candidate_hash && e.app == app)
    }

    /// Changes that worked against this kind of error, or whose words fit.
    pub fn repairs_for(&self, error: &str, about: &str) -> Vec<Found> {
        let query = Query {
            error: clean(error, ERROR),
            words: String::from(about),
            worked: Some(true),
            ..Query::default()
        };
        let mut found = self.search(&query, 8);
        found.retain(|f| !f.entry.error.is_empty());
        found
    }

    fn encode(&self) -> Vec<u8> {
        let mut w = codec::Writer::default();
        w.u64(self.stamp);
        w.u16(self.entries.len() as u16);
        for e in &self.entries {
            for text in [
                &e.app, &e.task, &e.tool, &e.error, &e.device, &e.model, &e.runtime, &e.change,
                &e.result,
            ] {
                w.text(text);
            }
            w.u8(e.objective.map_or(u8::MAX, |o| o as u8));
            w.u8(u8::from(e.worked));
            w.u64(e.candidate);
            w.u32(e.count);
            w.u64(e.stamp);
        }
        codec::seal(MAGIC, FORMAT, &w.0)
    }

    fn decode(all: &[u8]) -> Result<Self, codec::Bad> {
        if all.len() > MAX_BYTES {
            return Err(codec::Bad::Damaged("too large"));
        }
        let mut r = codec::Reader(codec::open(MAGIC, FORMAT, all)?);
        let stamp = r.u64()?;
        let n = usize::from(r.u16()?);
        if n > MAX_ENTRIES {
            return Err(codec::Bad::Damaged("too many entries"));
        }
        let mut entries = Vec::new();
        for _ in 0..n {
            let e = Entry {
                app: r.text(APP)?,
                task: r.text(TASK)?,
                tool: r.text(TOOL)?,
                error: r.text(ERROR)?,
                device: r.text(DEVICE)?,
                model: r.text(MODEL)?,
                runtime: r.text(RUNTIME)?,
                change: r.text(TEXT)?,
                result: r.text(TEXT)?,
                objective: match r.u8()? {
                    u8::MAX => None,
                    n => Some(
                        Objective::ALL
                            .into_iter()
                            .find(|o| *o as u8 == n)
                            .ok_or(codec::Bad::Damaged("an unknown objective"))?,
                    ),
                },
                worked: r.flag()?,
                candidate: r.u64()?,
                count: r.u32()?,
                stamp: r.u64()?,
            };
            entries.push(cleaned(&e));
        }
        r.end()?;
        let mut out = Self {
            entries,
            stamp,
            ..Self::default()
        };
        out.reindex();
        Ok(out)
    }

    /// What the store holds, and what is wrong with it if it cannot be read;
    /// a damaged record gives an empty memory, never a partial one.
    pub fn load(files: &mut dyn FileStore) -> (Self, Option<String>) {
        let mut slots = SlotStore::new(files);
        let all = match slots.size(FILE) {
            Ok(size) if size <= MAX_BYTES as u64 => slots.read_all(FILE),
            Ok(_) => return (Self::new(), Some(String::from("the record is too large"))),
            Err(error) => Err(error),
        };
        match all {
            Ok(all) => match Self::decode(&all) {
                Ok(held) => (held, None),
                Err(codec::Bad::Newer) => (
                    Self {
                        keep: true,
                        ..Self::default()
                    },
                    Some(String::from("written by a newer build")),
                ),
                Err(codec::Bad::Damaged(why)) => (Self::new(), Some(why.to_string())),
            },
            Err(StorageError::NotFound) => (Self::new(), None),
            // Not to be overwritten by what could not be read.
            Err(error @ StorageError::Device(_)) => (
                Self {
                    keep: true,
                    ..Self::default()
                },
                Some(error.to_string()),
            ),
            Err(error) => (Self::new(), Some(error.to_string())),
        }
    }

    /// Written whole or not at all.
    pub fn save(&self, files: &mut dyn FileStore) -> Result<(), StorageError> {
        if self.keep {
            return Err(StorageError::ReadOnly);
        }
        files.create_dir_all(DIR)?;
        SlotStore::new(files).write_atomic(FILE, &self.encode())
    }
}

/// The byte form shared by this and the experiment records.
pub(crate) mod codec {
    use super::*;

    /// Magic, format, payload length, CRC-32 of those and the payload.
    const HEADER: usize = 14;

    #[derive(Debug, PartialEq, Eq)]
    pub enum Bad {
        Newer,
        Damaged(&'static str),
    }

    const SHORT: Bad = Bad::Damaged("the record ends too early");

    #[derive(Default)]
    pub struct Writer(pub Vec<u8>);

    impl Writer {
        pub fn u8(&mut self, v: u8) {
            self.0.push(v);
        }
        pub fn u16(&mut self, v: u16) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        pub fn u32(&mut self, v: u32) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        pub fn u64(&mut self, v: u64) {
            self.0.extend_from_slice(&v.to_le_bytes());
        }
        pub fn text(&mut self, v: &str) {
            self.u32(v.len() as u32);
            self.0.extend_from_slice(v.as_bytes());
        }
    }

    pub struct Reader<'a>(pub &'a [u8]);

    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8], Bad> {
            let (head, rest) = self.0.split_at_checked(n).ok_or(SHORT)?;
            self.0 = rest;
            Ok(head)
        }
        fn array<const N: usize>(&mut self) -> Result<[u8; N], Bad> {
            self.take(N)?.try_into().map_err(|_| SHORT)
        }
        pub fn u8(&mut self) -> Result<u8, Bad> {
            Ok(u8::from_le_bytes(self.array()?))
        }
        pub fn u16(&mut self) -> Result<u16, Bad> {
            Ok(u16::from_le_bytes(self.array()?))
        }
        pub fn u32(&mut self) -> Result<u32, Bad> {
            Ok(u32::from_le_bytes(self.array()?))
        }
        pub fn u64(&mut self) -> Result<u64, Bad> {
            Ok(u64::from_le_bytes(self.array()?))
        }
        pub fn flag(&mut self) -> Result<bool, Bad> {
            match self.u8()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(Bad::Damaged("a flag is neither 0 nor 1")),
            }
        }
        pub fn text(&mut self, most: usize) -> Result<String, Bad> {
            let n = self.u32()? as usize;
            if n > most {
                return Err(Bad::Damaged("a field is too long"));
            }
            core::str::from_utf8(self.take(n)?)
                .map(String::from)
                .map_err(|_| Bad::Damaged("a text is not UTF-8"))
        }
        pub fn end(&self) -> Result<(), Bad> {
            if self.0.is_empty() {
                Ok(())
            } else {
                Err(Bad::Damaged("bytes after the record"))
            }
        }
    }

    fn crc(all: &[u8]) -> u32 {
        let mut covered = Vec::with_capacity(all.len());
        covered.extend_from_slice(all.get(..10).unwrap_or(&[]));
        covered.extend_from_slice(all.get(HEADER..).unwrap_or(&[]));
        crc32(&covered)
    }

    pub fn seal(magic: [u8; 4], format: u16, payload: &[u8]) -> Vec<u8> {
        let mut all = Vec::with_capacity(HEADER + payload.len());
        all.extend_from_slice(&magic);
        all.extend_from_slice(&format.to_le_bytes());
        all.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        all.extend_from_slice(&[0; 4]);
        all.extend_from_slice(payload);
        let sum = crc(&all);
        if let Some(place) = all.get_mut(10..HEADER) {
            place.copy_from_slice(&sum.to_le_bytes());
        }
        all
    }

    pub fn open(magic: [u8; 4], format: u16, all: &[u8]) -> Result<&[u8], Bad> {
        let mut r = Reader(all);
        if r.array::<4>()? != magic {
            return Err(Bad::Damaged("not a record of this kind"));
        }
        let found = r.u16()?;
        if found > format {
            return Err(Bad::Newer);
        }
        let length = r.u32()? as usize;
        let sum = r.u32()?;
        if found != format || length != r.0.len() || sum != crc(all) {
            return Err(Bad::Damaged("the checksum or length is wrong"));
        }
        Ok(r.0)
    }
}
