//! Apps in a [`storage_api::FileStore`].
//!
//! `apps/<id>/m` is the manifest, `v<n>` a version, `d<n>` the states of
//! version n, and `x` marks a removal under way. `trusted/<id>` holds the
//! app's trusted tests and `health/<id>` what happened to its versions, both
//! apart from anything an app or a new version writes. A version is written whole before the manifest names it, so a
//! cut at any write leaves the app as it was or as it was to become. Every
//! file goes through [`SlotStore`]; the manifest is written twice, so that
//! both of its copies name the same thing.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::program::{Use, MAX_PROGRAM_BYTES, MAX_STATES, USES};
use applang::value::MAX_NESTING;
use applang::Value;
use persist::codec::crc32;
use persist::SlotStore;
use storage_api::{DirEntry, FileStore, StorageError};

use crate::model::{
    AppId, Facts, Health, Manifest, Origin, Tested, Version, MAX_APPS, MAX_VERSIONS,
};
use crate::trial::{Step, TrustedTest, MAX_STEPS, MAX_TRUSTED};

pub(crate) const ROOT: &str = "apps";
const MAGIC: [u8; 4] = *b"BMAP";
const FORMAT: u16 = 1;
/// A version record that also holds [`Facts`].
const FORMAT_FACTS: u16 = 2;
pub(crate) const TRUSTED_ROOT: &str = "trusted";
pub(crate) const HEALTH_ROOT: &str = "health";
/// Magic, kind, format, payload length, CRC-32 of those and the payload.
const HEADER: usize = 15;
const KIND_MANIFEST: u8 = 1;
const KIND_VERSION: u8 = 2;
const KIND_STATES: u8 = 3;
const KIND_TRUSTED: u8 = 4;
const KIND_HEALTH: u8 = 5;
/// The trusted tests of one app, encoded.
pub const MAX_TRUSTED_BYTES: usize = 64 * 1024;
const MAX_TEST_NAME: usize = 256;

const MAX_APP_NAME: usize = 256;
pub const MAX_NOTE: usize = 256;
const MAX_STATE_NAME: usize = 256;
/// Nothing a record holds is larger than this, whatever the quotas say.
const MAX_RECORD: usize = 512 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quotas {
    /// At most [`MAX_APPS`].
    pub max_apps: usize,
    /// Versions kept of one app, 2 to [`MAX_VERSIONS`].
    pub max_versions: usize,
    /// Source and bytecode of one version together.
    pub version_bytes: usize,
    /// The encoded states of one app.
    pub state_bytes: usize,
    /// All files of all apps, as they lie on the medium.
    pub total_bytes: u64,
}

impl Default for Quotas {
    fn default() -> Self {
        Self {
            max_apps: MAX_APPS,
            max_versions: MAX_VERSIONS,
            version_bytes: 256 * 1024,
            state_bytes: 256 * 1024,
            total_bytes: 16 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    Storage(StorageError),
    NotFound,
    /// The record is there and is not whole.
    Damaged(&'static str),
    /// Written by a newer build; left as it is.
    Newer(u16),
    /// Which quota.
    Full(&'static str),
}

impl From<StorageError> for StoreError {
    fn from(error: StorageError) -> Self {
        match error {
            StorageError::NotFound => Self::NotFound,
            StorageError::Corrupt(why) => Self::Damaged(why),
            StorageError::QuotaExceeded => Self::Full("the medium is full"),
            other => Self::Storage(other),
        }
    }
}

impl core::fmt::Display for StoreError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Storage(e) => write!(f, "storage: {e}"),
            Self::NotFound => f.write_str("not found"),
            Self::Damaged(why) => write!(f, "damaged: {why}"),
            Self::Newer(v) => write!(f, "written by a newer build (format {v})"),
            Self::Full(what) => write!(f, "full: {what}"),
        }
    }
}

/// An app whose files are there and cannot be used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Damaged {
    pub id: AppId,
    pub why: String,
}

/// What [`AppStore::recover`] found and did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Recovery {
    pub apps: Vec<Manifest>,
    pub damaged: Vec<Damaged>,
    /// One sentence for each repair.
    pub actions: Vec<String>,
}

// ---- encoding ----

struct Writer(Vec<u8>);

impl Writer {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn option(&mut self, v: Option<u32>) {
        self.u8(u8::from(v.is_some()));
        self.u32(v.unwrap_or(0));
    }
    fn option64(&mut self, v: Option<u64>) {
        self.u8(u8::from(v.is_some()));
        self.u64(v.unwrap_or(0));
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
}

struct Reader<'a>(&'a [u8]);

type Read<T> = Result<T, StoreError>;

const SHORT: StoreError = StoreError::Damaged("the record ends too early");

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Read<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n).ok_or(SHORT)?;
        self.0 = rest;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Read<[u8; N]> {
        self.take(N)?.try_into().map_err(|_| SHORT)
    }
    fn u8(&mut self) -> Read<u8> {
        Ok(u8::from_le_bytes(self.array()?))
    }
    fn u16(&mut self) -> Read<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Read<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Read<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn flag(&mut self) -> Read<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(StoreError::Damaged("a flag is neither 0 nor 1")),
        }
    }
    fn option(&mut self) -> Read<Option<u32>> {
        let some = self.flag()?;
        let v = self.u32()?;
        Ok(some.then_some(v))
    }
    fn option64(&mut self) -> Read<Option<u64>> {
        let some = self.flag()?;
        let v = self.u64()?;
        Ok(some.then_some(v))
    }
    fn bytes(&mut self, most: usize) -> Read<&'a [u8]> {
        let n = self.u32()? as usize;
        if n > most {
            return Err(StoreError::Damaged("a field is too long"));
        }
        self.take(n)
    }
    fn text(&mut self, most: usize) -> Read<&'a str> {
        core::str::from_utf8(self.bytes(most)?)
            .map_err(|_| StoreError::Damaged("a text is not UTF-8"))
    }
    fn end(&self) -> Read<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(StoreError::Damaged("bytes after the record"))
        }
    }
}

fn seal(kind: u8, payload: &[u8]) -> Vec<u8> {
    seal_as(kind, FORMAT, payload)
}

fn seal_as(kind: u8, format: u16, payload: &[u8]) -> Vec<u8> {
    let mut all = Vec::with_capacity(HEADER + payload.len());
    all.extend_from_slice(&MAGIC);
    all.push(kind);
    all.extend_from_slice(&format.to_le_bytes());
    all.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    all.extend_from_slice(&[0; 4]);
    all.extend_from_slice(payload);
    let crc = record_crc(&all);
    if let Some(place) = all.get_mut(11..HEADER) {
        place.copy_from_slice(&crc.to_le_bytes());
    }
    all
}

fn record_crc(all: &[u8]) -> u32 {
    let mut covered = Vec::with_capacity(all.len());
    covered.extend_from_slice(all.get(..11).unwrap_or(&[]));
    covered.extend_from_slice(all.get(HEADER..).unwrap_or(&[]));
    crc32(&covered)
}

fn open(kind: u8, all: &[u8]) -> Read<&[u8]> {
    Ok(open_up_to(kind, FORMAT, all)?.1)
}

/// The format and payload of a record of a format up to `newest`.
fn open_up_to(kind: u8, newest: u16, all: &[u8]) -> Read<(u16, &[u8])> {
    let mut r = Reader(all);
    if r.array::<4>()? != MAGIC || r.u8()? != kind {
        return Err(StoreError::Damaged("not a record of this kind"));
    }
    let format = r.u16()?;
    if format > newest {
        return Err(StoreError::Newer(format));
    }
    let length = r.u32()? as usize;
    let crc = r.u32()?;
    if format < FORMAT || length != r.0.len() || crc != record_crc(all) {
        return Err(StoreError::Damaged("the checksum or length is wrong"));
    }
    Ok((format, r.0))
}

fn use_of(number: u8) -> Read<Use> {
    USES.iter()
        .find(|u| u.1 as u8 == number)
        .map(|u| u.1)
        .ok_or(StoreError::Damaged("an unknown use"))
}

fn encode_manifest(m: &Manifest) -> Vec<u8> {
    let mut w = Writer::new();
    w.bytes(m.id.as_str().as_bytes());
    w.bytes(cut(&m.name, MAX_APP_NAME).as_bytes());
    w.u16(m.api);
    w.u8(m.granted.len().min(USES.len()) as u8);
    for &u in m.granted.iter().take(USES.len()) {
        w.u8(u as u8);
    }
    w.u32(m.active);
    w.option(m.good);
    w.u8(u8::from(m.probation));
    w.u8(m.failures);
    w.u8(u8::from(m.quarantined));
    w.u8(m.versions.len().min(MAX_VERSIONS) as u8);
    for &v in m.versions.iter().take(MAX_VERSIONS) {
        w.u32(v);
    }
    w.u32(m.next);
    seal(KIND_MANIFEST, &w.0)
}

fn decode_manifest(all: &[u8]) -> Read<Manifest> {
    let mut r = Reader(open(KIND_MANIFEST, all)?);
    let id =
        AppId::new(r.text(crate::model::MAX_ID)?).ok_or(StoreError::Damaged("a bad app id"))?;
    let name = r.text(MAX_APP_NAME)?.to_string();
    let api = r.u16()?;
    let n = usize::from(r.u8()?);
    if n > USES.len() {
        return Err(StoreError::Damaged("too many uses"));
    }
    let mut granted = Vec::with_capacity(n);
    for _ in 0..n {
        granted.push(use_of(r.u8()?)?);
    }
    let active = r.u32()?;
    let good = r.option()?;
    let probation = r.flag()?;
    let failures = r.u8()?;
    let quarantined = r.flag()?;
    let n = usize::from(r.u8()?);
    if n > MAX_VERSIONS {
        return Err(StoreError::Damaged("too many versions"));
    }
    let mut versions = Vec::with_capacity(n);
    for _ in 0..n {
        versions.push(r.u32()?);
    }
    let next = r.u32()?;
    r.end()?;
    Ok(Manifest {
        id,
        name,
        api,
        granted,
        active,
        good,
        probation,
        failures,
        quarantined,
        versions,
        next,
    })
}

fn write_uses(w: &mut Writer, uses: &[Use]) {
    w.u8(uses.len().min(USES.len()) as u8);
    for &u in uses.iter().take(USES.len()) {
        w.u8(u as u8);
    }
}

fn read_uses(r: &mut Reader<'_>) -> Read<Vec<Use>> {
    let n = usize::from(r.u8()?);
    if n > USES.len() {
        return Err(StoreError::Damaged("too many uses"));
    }
    let mut uses = Vec::with_capacity(n);
    for _ in 0..n {
        uses.push(use_of(r.u8()?)?);
    }
    Ok(uses)
}

fn encode_version(v: &Version, facts: Option<&Facts>) -> Vec<u8> {
    let mut w = Writer::new();
    w.u32(v.number);
    w.option(v.parent);
    w.u8(v.origin as u8);
    w.bytes(v.source.as_bytes());
    w.bytes(&v.bytecode);
    let t = v.tested;
    for n in [
        t.own_passed,
        t.own_failed,
        t.trusted_passed,
        t.trusted_failed,
    ] {
        w.u16(n);
    }
    w.bytes(cut(&v.note, MAX_NOTE).as_bytes());
    let Some(f) = facts else {
        return seal(KIND_VERSION, &w.0);
    };
    w.option64(f.created);
    write_uses(&mut w, &f.permissions);
    w.u64(f.fuel);
    w.u64(f.memory);
    w.u32(f.calls);
    w.u64(f.spent);
    w.u64(f.peak_memory);
    w.u32(f.widgets);
    seal_as(KIND_VERSION, FORMAT_FACTS, &w.0)
}

fn decode_version(all: &[u8]) -> Read<(Version, Option<Facts>)> {
    let (format, payload) = open_up_to(KIND_VERSION, FORMAT_FACTS, all)?;
    let mut r = Reader(payload);
    let number = r.u32()?;
    let parent = r.option()?;
    let origin = match r.u8()? {
        0 => Origin::Template,
        1 => Origin::Model,
        2 => Origin::User,
        3 => Origin::Evolution,
        4 => Origin::Fixture,
        _ => return Err(StoreError::Damaged("an unknown origin")),
    };
    let source = r.text(MAX_PROGRAM_BYTES)?.to_string();
    let bytecode = r.bytes(MAX_PROGRAM_BYTES)?.to_vec();
    let tested = Tested {
        own_passed: r.u16()?,
        own_failed: r.u16()?,
        trusted_passed: r.u16()?,
        trusted_failed: r.u16()?,
    };
    let note = r.text(MAX_NOTE)?.to_string();
    let facts = if format == FORMAT_FACTS {
        Some(Facts {
            created: r.option64()?,
            permissions: read_uses(&mut r)?,
            fuel: r.u64()?,
            memory: r.u64()?,
            calls: r.u32()?,
            spent: r.u64()?,
            peak_memory: r.u64()?,
            widgets: r.u32()?,
        })
    } else {
        None
    };
    r.end()?;
    let version = Version {
        number,
        parent,
        origin,
        source,
        bytecode,
        tested,
        note,
    };
    Ok((version, facts))
}

/// `text` cut to at most `most` bytes, at a character.
pub(crate) fn cut(text: &str, most: usize) -> &str {
    let mut end = text.len().min(most);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

/// Writes one value; `None` if it is nested too deep, holds a number that is
/// not finite, or `w` passes `most` bytes. Holds one place per level, so the
/// memory used does not grow with the length of the lists.
fn write_value(w: &mut Writer, value: &Value, most: usize) -> Option<()> {
    enum Rest<'a> {
        List(core::slice::Iter<'a, Value>),
        Map(core::slice::Iter<'a, (alloc::rc::Rc<str>, Value)>),
    }
    let mut open: Vec<Rest<'_>> = Vec::new();
    let mut next = Some(value);
    loop {
        if let Some(value) = next.take() {
            match value {
                Value::None => w.u8(0),
                Value::Bool(b) => w.u8(1 + u8::from(*b)),
                Value::Int(n) => {
                    w.u8(3);
                    w.u64(*n as u64);
                }
                Value::Float(n) => {
                    if !n.is_finite() {
                        return None;
                    }
                    w.u8(4);
                    w.u64(n.to_bits());
                }
                Value::Text(t) => {
                    w.u8(5);
                    if t.len() > most {
                        return None;
                    }
                    w.bytes(t.as_bytes());
                }
                Value::List(list) => {
                    w.u8(6);
                    w.u32(list.len() as u32);
                    if open.len() >= MAX_NESTING || list.len() > most {
                        return None;
                    }
                    open.push(Rest::List(list.iter()));
                }
                Value::Map(map) => {
                    w.u8(7);
                    w.u32(map.len() as u32);
                    if open.len() >= MAX_NESTING || map.len() > most {
                        return None;
                    }
                    open.push(Rest::Map(map.iter()));
                }
            }
        }
        if w.0.len() > most {
            return None;
        }
        let Some(rest) = open.last_mut() else {
            return Some(());
        };
        match rest {
            Rest::List(items) => next = items.next(),
            Rest::Map(entries) => {
                if let Some((key, item)) = entries.next() {
                    if key.len() > most {
                        return None;
                    }
                    w.bytes(key.as_bytes());
                    next = Some(item);
                }
            }
        }
        if next.is_none() {
            open.pop();
        }
    }
}

/// The states as one record; `None` if it would be larger than `most` bytes
/// or nested too deep. Shared values are written each time they are met, so
/// the walk stops as soon as it passes the limit.
pub fn encode_states(version: u32, states: &[(String, Value)], most: usize) -> Option<Vec<u8>> {
    if states.len() > MAX_STATES {
        return None;
    }
    let most = most.min(MAX_RECORD - HEADER);
    let mut w = Writer::new();
    w.u32(version);
    w.u16(states.len() as u16);
    for (name, value) in states {
        w.bytes(name.as_bytes());
        write_value(&mut w, value, most)?;
    }
    (w.0.len() <= most).then(|| seal(KIND_STATES, &w.0))
}

/// A value and, inside it, at most [`MAX_NESTING`] more: the depth of the
/// recursion is bounded by that.
fn decode_value(r: &mut Reader<'_>, depth: usize) -> Read<Value> {
    Ok(match r.u8()? {
        0 => Value::None,
        1 => Value::Bool(false),
        2 => Value::Bool(true),
        3 => Value::Int(r.u64()? as i64),
        4 => {
            let n = f64::from_bits(r.u64()?);
            if !n.is_finite() {
                return Err(StoreError::Damaged("a number is not finite"));
            }
            Value::Float(n)
        }
        5 => Value::text(r.text(MAX_RECORD)?),
        tag @ (6 | 7) => {
            let n = r.u32()? as usize;
            // Each item takes at least one byte.
            if depth >= MAX_NESTING || n > r.0.len() {
                return Err(StoreError::Damaged("a list or map is too large or deep"));
            }
            if tag == 6 {
                let mut list = Vec::new();
                for _ in 0..n {
                    list.push(decode_value(r, depth + 1)?);
                }
                Value::list(list)
            } else {
                let mut map = Vec::new();
                for _ in 0..n {
                    let key = r.text(MAX_RECORD)?.into();
                    map.push((key, decode_value(r, depth + 1)?));
                }
                Value::Map(alloc::rc::Rc::new(map))
            }
        }
        _ => return Err(StoreError::Damaged("an unknown kind of value")),
    })
}

fn decode_states(all: &[u8]) -> Read<(u32, Vec<(String, Value)>)> {
    let mut r = Reader(open(KIND_STATES, all)?);
    let version = r.u32()?;
    let n = usize::from(r.u16()?);
    if n > MAX_STATES {
        return Err(StoreError::Damaged("too many states"));
    }
    let mut states = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.text(MAX_STATE_NAME)?.to_string();
        states.push((name, decode_value(&mut r, 0)?));
    }
    r.end()?;
    Ok((version, states))
}

fn encode_trusted(tests: &[TrustedTest]) -> Option<Vec<u8>> {
    const MOST: usize = MAX_TRUSTED_BYTES;
    fn text(w: &mut Writer, t: &str) -> Option<()> {
        (t.len() <= MOST).then(|| w.bytes(t.as_bytes()))
    }
    if tests.len() > MAX_TRUSTED {
        return None;
    }
    let mut w = Writer::new();
    w.u16(tests.len() as u16);
    for test in tests {
        if test.name.len() > MAX_TEST_NAME || test.steps.len() > MAX_STEPS {
            return None;
        }
        text(&mut w, &test.name)?;
        w.u16(test.steps.len() as u16);
        for step in &test.steps {
            match step {
                Step::Tap(t) => {
                    w.u8(0);
                    text(&mut w, t)?;
                }
                Step::Enter(name, value) => {
                    w.u8(1);
                    text(&mut w, name)?;
                    write_value(&mut w, value, MOST)?;
                }
                Step::Tick(n) => {
                    w.u8(2);
                    w.u32(*n);
                }
                Step::Clock(t) => {
                    if !t.is_finite() {
                        return None;
                    }
                    w.u8(3);
                    w.u64(t.to_bits());
                }
                Step::Answer(t) => {
                    w.u8(4);
                    text(&mut w, t)?;
                }
                Step::Fetched(t) => {
                    w.u8(5);
                    text(&mut w, t)?;
                }
                Step::StateIs(name, value) => {
                    w.u8(6);
                    text(&mut w, name)?;
                    write_value(&mut w, value, MOST)?;
                }
                Step::TextVisible(t) => {
                    w.u8(7);
                    text(&mut w, t)?;
                }
                Step::ButtonThere(t) => {
                    w.u8(8);
                    text(&mut w, t)?;
                }
                Step::NoTrap => w.u8(9),
            }
            if w.0.len() > MOST {
                return None;
            }
        }
    }
    (w.0.len() <= MOST).then(|| seal(KIND_TRUSTED, &w.0))
}

fn decode_trusted(all: &[u8]) -> Read<Vec<TrustedTest>> {
    if all.len() > MAX_TRUSTED_BYTES + HEADER {
        return Err(StoreError::Damaged("the trusted tests are too large"));
    }
    let mut r = Reader(open(KIND_TRUSTED, all)?);
    let n = usize::from(r.u16()?);
    if n > MAX_TRUSTED {
        return Err(StoreError::Damaged("too many trusted tests"));
    }
    let mut tests = Vec::with_capacity(n);
    for _ in 0..n {
        let name = r.text(MAX_TEST_NAME)?.to_string();
        let steps_len = usize::from(r.u16()?);
        if steps_len > MAX_STEPS {
            return Err(StoreError::Damaged("too many steps"));
        }
        let mut steps = Vec::new();
        for _ in 0..steps_len {
            let tag = r.u8()?;
            let text = |r: &mut Reader<'_>| Ok::<_, StoreError>(r.text(MAX_RECORD)?.to_string());
            steps.push(match tag {
                0 => Step::Tap(text(&mut r)?),
                1 => Step::Enter(text(&mut r)?, decode_value(&mut r, 0)?),
                2 => Step::Tick(r.u32()?),
                3 => {
                    let t = f64::from_bits(r.u64()?);
                    if !t.is_finite() {
                        return Err(StoreError::Damaged("a number is not finite"));
                    }
                    Step::Clock(t)
                }
                4 => Step::Answer(text(&mut r)?),
                5 => Step::Fetched(text(&mut r)?),
                6 => Step::StateIs(text(&mut r)?, decode_value(&mut r, 0)?),
                7 => Step::TextVisible(text(&mut r)?),
                8 => Step::ButtonThere(text(&mut r)?),
                9 => Step::NoTrap,
                _ => return Err(StoreError::Damaged("an unknown step")),
            });
        }
        tests.push(TrustedTest { name, steps });
    }
    r.end()?;
    Ok(tests)
}

fn encode_health(all: &[Health]) -> Vec<u8> {
    let mut w = Writer::new();
    let all = all.get(..all.len().min(MAX_VERSIONS)).unwrap_or(&[]);
    w.u8(all.len() as u8);
    for h in all {
        w.u32(h.number);
        w.u32(h.activations);
        w.option64(h.activated);
        w.option(h.replaced);
        w.u8(u8::from(h.proven));
        w.u32(h.failures);
        w.u8(u8::from(h.taken_back));
        w.option64(h.experiment);
    }
    seal(KIND_HEALTH, &w.0)
}

fn decode_health(all: &[u8]) -> Read<Vec<Health>> {
    let mut r = Reader(open(KIND_HEALTH, all)?);
    let n = usize::from(r.u8()?);
    if n > MAX_VERSIONS {
        return Err(StoreError::Damaged("too many versions"));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(Health {
            number: r.u32()?,
            activations: r.u32()?,
            activated: r.option64()?,
            replaced: r.option()?,
            proven: r.flag()?,
            failures: r.u32()?,
            taken_back: r.flag()?,
            experiment: r.option64()?,
        });
    }
    r.end()?;
    Ok(out)
}

fn number_after(name: &str, letter: char) -> Option<u32> {
    let digits = name.strip_prefix(letter)?;
    let number: u32 = digits.parse().ok()?;
    (number.to_string() == digits).then_some(number)
}

/// A file's name without the suffix of [`SlotStore`].
fn base(name: &str) -> &str {
    name.strip_suffix(".g0")
        .or_else(|| name.strip_suffix(".g1"))
        .unwrap_or(name)
}

fn dir_of(id: &AppId) -> String {
    format!("{ROOT}/{}", id.as_str())
}

/// The apps kept in a store. Cheap to make; holds nothing.
pub struct AppStore<'a> {
    files: &'a mut dyn FileStore,
    quotas: Quotas,
}

impl core::fmt::Debug for AppStore<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("AppStore")
    }
}

impl<'a> AppStore<'a> {
    pub fn new(files: &'a mut dyn FileStore) -> Self {
        Self::with_quotas(files, Quotas::default())
    }

    /// Quotas above the format's own limits are brought down to them.
    pub fn with_quotas(files: &'a mut dyn FileStore, mut quotas: Quotas) -> Self {
        quotas.max_apps = quotas.max_apps.min(MAX_APPS);
        quotas.max_versions = quotas.max_versions.clamp(2, MAX_VERSIONS);
        quotas.version_bytes = quotas.version_bytes.min(MAX_RECORD - 1024);
        quotas.state_bytes = quotas.state_bytes.min(MAX_RECORD - HEADER);
        Self { files, quotas }
    }

    pub fn quotas(&self) -> Quotas {
        self.quotas
    }

    fn slots(&mut self) -> SlotStore<'_> {
        SlotStore::new(&mut *self.files)
    }

    fn read(&mut self, path: &str) -> Read<Vec<u8>> {
        let mut slots = self.slots();
        if slots.size(path)? > MAX_RECORD as u64 {
            return Err(StoreError::Damaged("the file is too large"));
        }
        Ok(slots.read_all(path)?)
    }

    fn write(&mut self, id: &AppId, name: &str, record: &[u8]) -> Read<()> {
        let dir = dir_of(id);
        self.files.create_dir_all(&dir)?;
        self.slots()
            .write_atomic(&format!("{dir}/{name}"), record)?;
        Ok(())
    }

    fn delete(&mut self, id: &AppId, name: &str) -> Read<()> {
        match self.slots().remove(&format!("{}/{name}", dir_of(id))) {
            Ok(()) | Err(StorageError::NotFound) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    fn listing(&mut self, dir: &str) -> Read<Vec<DirEntry>> {
        match self.files.list(dir) {
            Ok(entries) => Ok(entries),
            Err(StorageError::NotFound) => Ok(Vec::new()),
            Err(error) => Err(error.into()),
        }
    }

    /// The ids that have a directory, in order.
    fn ids(&mut self) -> Read<Vec<AppId>> {
        let mut ids: Vec<AppId> = self
            .listing(ROOT)?
            .iter()
            .filter(|e| e.is_dir)
            .filter_map(|e| AppId::new(&e.name))
            .collect();
        ids.sort();
        Ok(ids)
    }

    /// Bytes on the medium used by all apps and what is kept beside them.
    pub fn usage(&mut self) -> Result<u64, StoreError> {
        let mut dirs: Vec<String> = self.ids()?.iter().map(dir_of).collect();
        dirs.push(TRUSTED_ROOT.to_string());
        dirs.push(HEALTH_ROOT.to_string());
        let mut total = 0u64;
        for dir in dirs {
            for entry in self.listing(&dir)? {
                total = total.saturating_add(entry.size);
            }
        }
        Ok(total)
    }

    /// Whether `more` bytes would still fit the total quota.
    pub fn room_for(&mut self, more: usize) -> Result<(), StoreError> {
        if self.usage()?.saturating_add(more as u64) > self.quotas.total_bytes {
            return Err(StoreError::Full("the space for apps"));
        }
        Ok(())
    }

    pub fn read_manifest(&mut self, id: &AppId) -> Result<Manifest, StoreError> {
        let manifest = decode_manifest(&self.read(&format!("{}/m", dir_of(id)))?)?;
        if manifest.id != *id {
            return Err(StoreError::Damaged("the manifest is of another app"));
        }
        Ok(manifest)
    }

    /// Writes both copies; after a cut either the old or the new one is read.
    pub fn write_manifest(&mut self, manifest: &Manifest) -> Result<(), StoreError> {
        let record = encode_manifest(manifest);
        self.write(&manifest.id, "m", &record)?;
        self.write(&manifest.id, "m", &record)
    }

    /// Refused if source and bytecode are over the quota of a version, or the
    /// total quota would be passed.
    pub fn write_version(&mut self, id: &AppId, version: &Version) -> Result<(), StoreError> {
        self.write_version_with(id, version, None)
    }

    /// As [`Self::write_version`], with what it was made with.
    pub fn write_version_with(
        &mut self,
        id: &AppId,
        version: &Version,
        facts: Option<&Facts>,
    ) -> Result<(), StoreError> {
        let size = version.source.len().saturating_add(version.bytecode.len());
        if size > self.quotas.version_bytes {
            return Err(StoreError::Full("the size of one version"));
        }
        let record = encode_version(version, facts);
        self.room_for(record.len())?;
        self.write(id, &format!("v{}", version.number), &record)
    }

    pub fn read_version(&mut self, id: &AppId, number: u32) -> Result<Version, StoreError> {
        Ok(self.read_version_with(id, number)?.0)
    }

    /// A version and, if it was written with them, what it was made with.
    pub fn read_version_with(
        &mut self,
        id: &AppId,
        number: u32,
    ) -> Result<(Version, Option<Facts>), StoreError> {
        let (version, facts) = decode_version(&self.read(&format!("{}/v{number}", dir_of(id)))?)?;
        if version.number != number {
            return Err(StoreError::Damaged("the file holds another version"));
        }
        Ok((version, facts))
    }

    /// How many bytes the record of this version would take.
    pub(crate) fn version_len(version: &Version, facts: Option<&Facts>) -> usize {
        encode_version(version, facts).len()
    }

    /// If `need` more bytes do not fit but would without the versions
    /// `droppable`, drops those now and returns the manifest without them.
    /// The caller must not name the running version or the one to go back to.
    pub fn make_room(
        &mut self,
        manifest: &Manifest,
        droppable: &[u32],
        need: u64,
    ) -> Result<Option<Manifest>, StoreError> {
        let usage = self.usage()?;
        if droppable.is_empty() || usage.saturating_add(need) <= self.quotas.total_bytes {
            return Ok(None);
        }
        let freed: u64 = self
            .listing(&dir_of(&manifest.id))?
            .iter()
            .filter(|e| {
                let name = base(&e.name);
                number_after(name, 'v')
                    .or_else(|| number_after(name, 'd'))
                    .is_some_and(|n| droppable.contains(&n))
            })
            .map(|e| e.size)
            .sum();
        if usage.saturating_sub(freed).saturating_add(need) > self.quotas.total_bytes {
            return Ok(None);
        }
        let mut smaller = manifest.clone();
        smaller.versions.retain(|v| !droppable.contains(v));
        self.write_manifest(&smaller)?;
        self.tidy(&smaller)?;
        Ok(Some(smaller))
    }

    /// The trusted tests of an app; `Ok(None)` if none were ever saved.
    pub fn read_trusted(&mut self, id: &AppId) -> Result<Option<Vec<TrustedTest>>, StoreError> {
        match self.read(&format!("{TRUSTED_ROOT}/{}", id.as_str())) {
            Ok(all) => decode_trusted(&all).map(Some),
            // A file is there and no copy of it is whole.
            Err(StoreError::NotFound) if self.trusted_ids()?.contains(id) => {
                Err(StoreError::Damaged("no copy of the trusted tests is whole"))
            }
            Err(StoreError::NotFound) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Replaces the trusted tests of an app, in two copies. At most
    /// [`MAX_TRUSTED`] tests and [`MAX_TRUSTED_BYTES`].
    pub fn write_trusted(&mut self, id: &AppId, tests: &[TrustedTest]) -> Result<(), StoreError> {
        let record =
            encode_trusted(tests).ok_or(StoreError::Full("the size of the trusted tests"))?;
        self.room_for(record.len())?;
        self.files.create_dir_all(TRUSTED_ROOT)?;
        let path = format!("{TRUSTED_ROOT}/{}", id.as_str());
        self.slots().write_atomic(&path, &record)?;
        self.slots().write_atomic(&path, &record)?;
        Ok(())
    }

    /// The apps that have trusted tests saved, whole or not.
    pub fn trusted_ids(&mut self) -> Result<Vec<AppId>, StoreError> {
        let mut ids: Vec<AppId> = self
            .listing(TRUSTED_ROOT)?
            .iter()
            .filter(|e| !e.is_dir)
            .filter_map(|e| AppId::new(base(&e.name)))
            .collect();
        ids.sort();
        ids.dedup();
        Ok(ids)
    }

    /// What happened to the versions of an app; empty if nothing was kept.
    pub fn read_health(&mut self, id: &AppId) -> Result<Vec<Health>, StoreError> {
        match self.read(&format!("{HEALTH_ROOT}/{}", id.as_str())) {
            Ok(all) => decode_health(&all),
            Err(StoreError::NotFound) => Ok(Vec::new()),
            Err(error) => Err(error),
        }
    }

    /// Keeps at most [`MAX_VERSIONS`] entries.
    pub fn write_health(&mut self, id: &AppId, all: &[Health]) -> Result<(), StoreError> {
        self.files.create_dir_all(HEALTH_ROOT)?;
        let path = format!("{HEALTH_ROOT}/{}", id.as_str());
        self.slots().write_atomic(&path, &encode_health(all))?;
        Ok(())
    }

    fn delete_beside(&mut self, root: &str, id: &AppId) -> Read<()> {
        match self.slots().remove(&format!("{root}/{}", id.as_str())) {
            Ok(()) | Err(StorageError::NotFound) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    pub fn remove_version(&mut self, id: &AppId, number: u32) -> Result<(), StoreError> {
        self.delete(id, &format!("v{number}"))
    }

    /// The states of version `version`, by name.
    pub fn save_states(
        &mut self,
        id: &AppId,
        version: u32,
        states: &[(String, Value)],
    ) -> Result<(), StoreError> {
        let record = encode_states(version, states, self.quotas.state_bytes)
            .ok_or(StoreError::Full("the size of the states"))?;
        let name = format!("d{version}");
        // The copy it replaces makes room.
        let copies: Vec<u64> = self
            .listing(&dir_of(id))?
            .iter()
            .filter(|e| base(&e.name) == name)
            .map(|e| e.size)
            .collect();
        let freed = match copies.as_slice() {
            [a, b] => *a.min(b),
            _ => 0,
        };
        self.room_for(record.len().saturating_sub(freed as usize))?;
        self.write(id, &name, &record)
    }

    /// `Ok(None)` if none were saved.
    pub fn load_states(
        &mut self,
        id: &AppId,
        version: u32,
    ) -> Result<Option<Vec<(String, Value)>>, StoreError> {
        let all = match self.read(&format!("{}/d{version}", dir_of(id))) {
            Ok(all) => all,
            Err(StoreError::NotFound) => return Ok(None),
            Err(error) => return Err(error),
        };
        let (of, states) = decode_states(&all)?;
        if of != version {
            return Err(StoreError::Damaged("states of another version"));
        }
        Ok(Some(states))
    }

    pub fn remove_states(&mut self, id: &AppId, version: u32) -> Result<(), StoreError> {
        self.delete(id, &format!("d{version}"))
    }

    /// Removes the versions and states the manifest no longer keeps.
    pub fn tidy(&mut self, manifest: &Manifest) -> Result<(), StoreError> {
        let mut gone: Vec<String> = Vec::new();
        for entry in self.listing(&dir_of(&manifest.id))? {
            let name = base(&entry.name);
            let unnamed = number_after(name, 'v').is_some_and(|n| !manifest.versions.contains(&n))
                || number_after(name, 'd')
                    .is_some_and(|n| n != manifest.active && manifest.good != Some(n));
            if unnamed && !gone.iter().any(|g| g == name) {
                gone.push(name.to_string());
            }
        }
        for name in gone {
            self.delete(&manifest.id, &name)?;
        }
        Ok(())
    }

    /// Removes the app, its trusted tests and its record. A mark is written
    /// first, so that [`Self::recover`] finishes a removal that was cut short.
    pub fn remove_app(&mut self, id: &AppId) -> Result<(), StoreError> {
        match self.write(id, "x", &[]) {
            // A full medium must still be able to lose an app.
            Ok(()) | Err(StoreError::Full(_)) => {}
            Err(error) => return Err(error),
        }
        self.delete(id, "m")?;
        self.delete_beside(TRUSTED_ROOT, id)?;
        self.delete_beside(HEALTH_ROOT, id)?;
        self.remove_files(id)?;
        self.delete(id, "x")
    }

    /// Takes away the mark of a removal that failed, if the app is still whole
    /// enough to have a manifest.
    pub(crate) fn keep_app(&mut self, id: &AppId) -> Result<(), StoreError> {
        self.read_manifest(id)?;
        self.delete(id, "x")
    }

    /// Removes an app that never came to be. Its trusted tests stay.
    pub(crate) fn discard(&mut self, id: &AppId) -> Result<(), StoreError> {
        self.delete(id, "m")?;
        self.remove_files(id)
    }

    fn remove_files(&mut self, id: &AppId) -> Read<()> {
        let dir = dir_of(id);
        let mut names: Vec<String> = self
            .listing(&dir)?
            .iter()
            .filter(|e| !e.is_dir)
            .map(|e| base(&e.name).to_string())
            .filter(|name| name != "x")
            .collect();
        names.sort();
        names.dedup();
        for name in names {
            self.delete(id, &name)?;
        }
        Ok(())
    }

    /// Writes a repair; a medium that refuses it is only noted, and the app
    /// is used as found.
    fn repaired(result: Read<()>, id: &AppId, out: &mut Recovery) {
        if let Err(error) = result {
            out.actions
                .push(format!("{}: could not be repaired: {error}", id.as_str()));
        }
    }

    /// Puts the store in order after a cut or damage. An app whose manifest
    /// or versions are damaged is listed, never removed; an install or a
    /// removal that was cut short is finished. A failure of the medium stops
    /// it before anything is judged by it.
    pub fn recover(&mut self) -> Result<Recovery, StoreError> {
        let mut out = Recovery::default();
        for id in self.ids()? {
            self.recover_app(id, &mut out)?;
        }
        Ok(out)
    }

    fn recover_app(&mut self, id: AppId, out: &mut Recovery) -> Read<()> {
        let files = self.listing(&dir_of(&id))?;
        if files.is_empty() {
            return Ok(());
        }
        if files.iter().any(|e| base(&e.name) == "x") {
            match self.read(&format!("{}/x", dir_of(&id))) {
                Ok(_) => {
                    let removed = self.remove_app(&id);
                    if removed.is_ok() {
                        out.actions
                            .push(format!("{}: finished removing it", id.as_str()));
                    }
                    Self::repaired(removed, &id, out);
                    return Ok(());
                }
                // The mark itself was cut short: nothing was removed yet.
                Err(StoreError::NotFound | StoreError::Damaged(_)) => {
                    Self::repaired(self.delete(&id, "x"), &id, out);
                    if files.iter().all(|e| base(&e.name) == "x") {
                        return Ok(());
                    }
                }
                Err(error) => return Err(error),
            }
        }
        let mut manifest = match self.read_manifest(&id) {
            Ok(manifest) => manifest,
            Err(StoreError::NotFound) => {
                let removed = self.remove_files(&id);
                if removed.is_ok() {
                    out.actions.push(format!(
                        "{}: removed what an unfinished install or removal left",
                        id.as_str()
                    ));
                }
                Self::repaired(removed, &id, out);
                return Ok(());
            }
            Err(error @ (StoreError::Damaged(_) | StoreError::Newer(_))) => {
                out.damaged.push(Damaged {
                    why: format!("the manifest is {error}"),
                    id,
                });
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let before = manifest.clone();
        let mut whole = Vec::new();
        let mut newer = false;
        for &number in &manifest.versions {
            match self.read_version(&id, number) {
                Ok(_) => whole.push(number),
                Err(StoreError::NotFound) => out.actions.push(format!(
                    "{}: version {number} is missing or damaged",
                    id.as_str()
                )),
                Err(StoreError::Damaged(why)) => out.actions.push(format!(
                    "{}: version {number} is damaged: {why}",
                    id.as_str()
                )),
                Err(StoreError::Newer(_)) => newer = true,
                Err(error) => return Err(error),
            }
        }
        if newer || whole.is_empty() {
            let why = if newer {
                "written by a newer build"
            } else {
                "no version of it is whole"
            };
            out.damaged.push(Damaged {
                why: why.to_string(),
                id,
            });
            return Ok(());
        }
        manifest.versions = whole;
        if !manifest.versions.contains(&manifest.active) {
            let good = manifest.good.filter(|g| manifest.versions.contains(g));
            // Not one that was taken back or failed unproven, if another is
            // whole.
            let record = self.read_health(&id).unwrap_or_default();
            let sound = |v: &u32| {
                !record
                    .iter()
                    .any(|h| h.number == *v && (h.taken_back || (!h.proven && h.failures > 0)))
            };
            let newest = manifest.versions.iter().copied();
            let to = good
                .or_else(|| newest.clone().filter(sound).max())
                .or_else(|| newest.max());
            if let Some(to) = to {
                out.actions.push(format!(
                    "{}: went back from version {} to version {to}",
                    id.as_str(),
                    manifest.active
                ));
                manifest.active = to;
                manifest.probation = false;
                manifest.failures = 0;
            }
        }
        manifest.good = manifest.good.filter(|g| manifest.versions.contains(g));
        // A number is never given twice, whatever an older manifest says.
        let highest = files
            .iter()
            .filter_map(|e| number_after(base(&e.name), 'v'))
            .max();
        if let Some(highest) = highest {
            manifest.next = manifest.next.max(highest.saturating_add(1));
        }
        if manifest != before {
            Self::repaired(self.write_manifest(&manifest), &id, out);
        }
        let count = self.listing(&dir_of(&id))?.len();
        Self::repaired(self.tidy(&manifest), &id, out);
        let left = self.listing(&dir_of(&id))?.len();
        if left < count {
            out.actions.push(format!(
                "{}: removed {} files nothing names",
                id.as_str(),
                count - left
            ));
        }
        out.apps.push(manifest);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn states_read_back_as_written_and_hostile_bytes_are_refused() {
        let value = Value::Map(alloc::rc::Rc::new(vec![
            (
                "a".into(),
                Value::list(vec![Value::Int(-3), Value::Float(0.5)]),
            ),
            ("é".into(), Value::Bool(true)),
            ("n".into(), Value::None),
        ]));
        let states = vec![
            ("x".to_string(), value),
            ("t".to_string(), Value::text("hi")),
        ];
        let record = encode_states(7, &states, 4096).unwrap();
        assert_eq!(decode_states(&record).unwrap(), (7, states.clone()));
        assert!(encode_states(7, &states, 20).is_none());
        for at in 0..record.len() {
            let mut bad = record.clone();
            bad[at] ^= 0x40;
            assert!(decode_states(&bad).is_err(), "flip at {at}");
            assert!(decode_states(&record[..at]).is_err(), "cut at {at}");
        }
        // A count larger than the bytes, with a checksum that holds.
        let mut payload = Writer::new();
        payload.u32(1);
        payload.u16(1);
        payload.bytes(b"x");
        payload.u8(6);
        payload.u32(u32::MAX);
        assert!(decode_states(&seal(KIND_STATES, &payload.0)).is_err());
        // Deeper than a value may be.
        let mut payload = Writer::new();
        payload.u32(1);
        payload.u16(1);
        payload.bytes(b"x");
        for _ in 0..1000 {
            payload.u8(6);
            payload.u32(1);
        }
        payload.u8(0);
        assert!(decode_states(&seal(KIND_STATES, &payload.0)).is_err());
    }

    #[test]
    fn shared_values_cannot_blow_up_the_encoding() {
        let mut value = Value::list(vec![Value::Int(1); 100]);
        for _ in 0..8 {
            value = Value::list(vec![value; 100]);
        }
        assert!(encode_states(1, &[("x".to_string(), value)], 4096).is_none());
    }
}
