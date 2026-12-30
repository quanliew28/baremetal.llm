//! Saved sessions: the container, the vault that keeps two generations of it,
//! and the hold on pages a saved generation still needs. See
//! `docs/SESSION-PERSISTENCE.md`.
//!
//! Nothing here is encrypted.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};

/// Re-exported so that whoever saves needs no other crate for them.
pub use storage_api::{FileStore, StorageError};

use crate::config::ContextConfig;
use crate::page::{PageStore, StorageKind, StoreStats};
use crate::{try_vec, ContextError};

const MAGIC: [u8; 8] = *b"BMSESS\0\0";
pub const VERSION: u32 = 2;
const END: [u8; 4] = *b"END.";
/// Sections of one container; a damaged length must not make a long list.
const MAX_SECTIONS: usize = 16;
/// Buffer for checking a section.
const CHECK_BYTES: usize = 4096;

pub const HEAD: [u8; 4] = *b"HEAD";
pub const WINDOW: [u8; 4] = *b"WIND";
pub const TIERS: [u8; 4] = *b"TIER";
pub const PAGES: [u8; 4] = *b"PAGE";
pub const RECURRENT: [u8; 4] = *b"RECU";
pub const EXTRAS: [u8; 4] = *b"XTRA";

const SHORT: ContextError = ContextError::Corrupt("saved session is short");
const LONG: ContextError = ContextError::Corrupt("saved session has trailing data");

const CRC_TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

/// CRC-32 (IEEE), taken in pieces.
#[derive(Clone, Copy, Debug)]
pub struct Crc(u32);

impl Default for Crc {
    fn default() -> Self {
        Self(!0)
    }
}

impl Crc {
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 >> 8) ^ CRC_TABLE[usize::from((self.0 as u8) ^ b)];
        }
    }

    pub fn get(self) -> u32 {
        !self.0
    }

    pub fn of(bytes: &[u8]) -> u32 {
        let mut c = Self::default();
        c.update(bytes);
        c.get()
    }
}

/// Where a container goes, a bounded piece at a time.
pub type Sink<'a> = dyn FnMut(&[u8]) -> Result<(), ContextError> + 'a;

/// Writes sections of a length known in advance.
pub struct Writer<'a, 's> {
    out: &'a mut Sink<'s>,
    manifest: Crc,
    section: Crc,
    left: u64,
}

impl fmt::Debug for Writer<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Writer")
    }
}

impl<'a, 's> Writer<'a, 's> {
    pub fn new(out: &'a mut Sink<'s>) -> Result<Self, ContextError> {
        let mut manifest = Crc::default();
        for part in [&MAGIC[..], &VERSION.to_le_bytes()] {
            out(part)?;
            manifest.update(part);
        }
        Ok(Self {
            out,
            manifest,
            section: Crc::default(),
            left: 0,
        })
    }

    pub fn begin(&mut self, tag: [u8; 4], len: u64) -> Result<(), ContextError> {
        if self.left != 0 {
            return Err(ContextError::Invalid("section not finished"));
        }
        self.section = Crc::default();
        for part in [&tag[..], &len.to_le_bytes()] {
            (self.out)(part)?;
            self.section.update(part);
            self.manifest.update(part);
        }
        self.left = len;
        Ok(())
    }

    pub fn put(&mut self, bytes: &[u8]) -> Result<(), ContextError> {
        self.left = self
            .left
            .checked_sub(bytes.len() as u64)
            .ok_or(ContextError::Invalid("section is longer than declared"))?;
        self.section.update(bytes);
        (self.out)(bytes)
    }

    pub fn u8(&mut self, v: u8) -> Result<(), ContextError> {
        self.put(&[v])
    }

    pub fn u32(&mut self, v: u32) -> Result<(), ContextError> {
        self.put(&v.to_le_bytes())
    }

    pub fn u64(&mut self, v: u64) -> Result<(), ContextError> {
        self.put(&v.to_le_bytes())
    }

    pub fn end(&mut self) -> Result<(), ContextError> {
        if self.left != 0 {
            return Err(ContextError::Invalid("section is shorter than declared"));
        }
        let crc = self.section.get().to_le_bytes();
        self.manifest.update(&crc);
        (self.out)(&crc)
    }

    /// Ends the container with the CRC over its list of sections.
    pub fn finish(self) -> Result<(), ContextError> {
        if self.left != 0 {
            return Err(ContextError::Invalid("section not finished"));
        }
        (self.out)(&END)?;
        (self.out)(&self.manifest.get().to_le_bytes())
    }
}

/// Bytes of a container that can be read anywhere.
pub trait Source {
    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Fills all of `buf`, or fails.
    fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ContextError>;
}

impl Source for &[u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), ContextError> {
        let from = usize::try_from(offset).map_err(|_| SHORT)?;
        let src = from
            .checked_add(buf.len())
            .and_then(|end| self.get(from..end))
            .ok_or(SHORT)?;
        buf.copy_from_slice(src);
        Ok(())
    }
}

/// A container whose checksums all hold.
#[derive(Debug)]
pub struct Container {
    /// `(tag, offset of the payload, its length)`.
    sections: Vec<([u8; 4], u64, u64)>,
}

impl Container {
    pub fn open(src: &mut dyn Source) -> Result<Self, ContextError> {
        let total = src.len();
        let mut head = [0u8; 12];
        src.read(0, &mut head)?;
        if head[..8] != MAGIC {
            return Err(ContextError::Corrupt("not a saved session"));
        }
        if head[8..] != VERSION.to_le_bytes() {
            return Err(ContextError::Mismatch("saved by another format version"));
        }
        let mut manifest = Crc::default();
        manifest.update(&head);
        let mut sections = Vec::new();
        sections
            .try_reserve_exact(MAX_SECTIONS)
            .map_err(|_| ContextError::AllocFailed)?;
        let mut buf = try_vec::<u8>(CHECK_BYTES)?;
        let mut at = 12u64;
        loop {
            let mut tag = [0u8; 4];
            src.read(at, &mut tag)?;
            if tag == END {
                let mut crc = [0u8; 4];
                src.read(at + 4, &mut crc)?;
                if crc != manifest.get().to_le_bytes() {
                    return Err(ContextError::Corrupt("saved session manifest checksum"));
                }
                if at + 8 != total {
                    return Err(LONG);
                }
                return Ok(Self { sections });
            }
            let mut len = [0u8; 8];
            src.read(at + 4, &mut len)?;
            let n = u64::from_le_bytes(len);
            let payload = at + 12;
            if payload.checked_add(n).is_none_or(|end| end > total) {
                return Err(SHORT);
            }
            if sections.len() == MAX_SECTIONS
                || sections.iter().any(|s: &([u8; 4], u64, u64)| s.0 == tag)
            {
                return Err(ContextError::Corrupt("saved session sections"));
            }
            let mut crc = Crc::default();
            for part in [&tag[..], &len] {
                crc.update(part);
                manifest.update(part);
            }
            let mut done = 0;
            while done < n {
                let take = (n - done).min(CHECK_BYTES as u64) as usize;
                src.read(payload + done, &mut buf[..take])?;
                crc.update(&buf[..take]);
                done += take as u64;
            }
            let mut stored = [0u8; 4];
            src.read(payload + n, &mut stored)?;
            if stored != crc.get().to_le_bytes() {
                return Err(ContextError::Corrupt("saved session section checksum"));
            }
            manifest.update(&stored);
            sections.push((tag, payload, n));
            at = payload + n + 4;
        }
    }

    pub fn section<'a>(
        &self,
        src: &'a mut dyn Source,
        tag: [u8; 4],
    ) -> Result<Reader<'a>, ContextError> {
        let &(_, at, left) = self
            .sections
            .iter()
            .find(|s| s.0 == tag)
            .ok_or(ContextError::Corrupt("saved session lacks a section"))?;
        Ok(Reader { src, at, left })
    }
}

/// One section, read forward.
pub struct Reader<'a> {
    src: &'a mut dyn Source,
    at: u64,
    left: u64,
}

impl fmt::Debug for Reader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reader").field("left", &self.left).finish()
    }
}

impl Reader<'_> {
    pub fn left(&self) -> u64 {
        self.left
    }

    pub fn take(&mut self, buf: &mut [u8]) -> Result<(), ContextError> {
        let n = buf.len() as u64;
        if n > self.left {
            return Err(SHORT);
        }
        self.src.read(self.at, buf)?;
        self.at += n;
        self.left -= n;
        Ok(())
    }

    pub fn skip(&mut self, n: u64) -> Result<(), ContextError> {
        if n > self.left {
            return Err(SHORT);
        }
        self.at += n;
        self.left -= n;
        Ok(())
    }

    pub fn array<const N: usize>(&mut self) -> Result<[u8; N], ContextError> {
        let mut a = [0; N];
        self.take(&mut a)?;
        Ok(a)
    }

    pub fn u8(&mut self) -> Result<u8, ContextError> {
        Ok(self.array::<1>()?[0])
    }

    pub fn u32(&mut self) -> Result<u32, ContextError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Result<u64, ContextError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// `n` bytes in a buffer of their own, only if the section holds them.
    pub fn bytes(&mut self, n: u64) -> Result<Vec<u8>, ContextError> {
        if n > self.left {
            return Err(SHORT);
        }
        let mut v = try_vec(usize::try_from(n).map_err(|_| SHORT)?)?;
        self.take(&mut v)?;
        Ok(v)
    }

    pub fn end(self) -> Result<(), ContextError> {
        if self.left == 0 {
            Ok(())
        } else {
            Err(LONG)
        }
    }
}

/// Bytes of [`encode_config`].
pub const CONFIG_BYTES: usize = 8 + 11 * 8;

/// Every axis and parameter, so that any difference is noticed.
pub fn encode_config(c: &ContextConfig) -> [u8; CONFIG_BYTES] {
    fn index<T: PartialEq>(all: &[T], v: &T) -> u8 {
        all.iter().position(|x| x == v).unwrap_or(0xff) as u8
    }
    let mut out = [0u8; CONFIG_BYTES];
    out[..8].copy_from_slice(&[
        index(crate::config::ContextPreset::ALL, &c.preset),
        index(crate::config::KvPrecision::ALL, &c.key),
        index(crate::config::KvPrecision::ALL, &c.value),
        index(crate::config::AttentionPolicy::ALL, &c.attention),
        index(crate::config::StorageBackend::ALL, &c.storage),
        index(crate::config::FactualMemory::ALL, &c.factual),
        index(crate::config::Persistence::ALL, &c.persistence),
        index(crate::config::RetrievalPolicy::ALL, &c.retrieval),
    ]);
    let p = &c.params;
    let numbers = [
        p.requested_tokens,
        p.window.into(),
        p.sinks.into(),
        p.page_tokens.into(),
        p.resident_budget,
        p.cold_budget,
        p.top_k_pages.into(),
        p.refresh_interval.into(),
        p.prefetch_depth.into(),
        p.orbital_budget,
        p.checkpoint_interval.into(),
    ];
    // `write_budget_per_mtok` limits writing and changes nothing kept.
    for (to, n) in out[8..].chunks_exact_mut(8).zip(numbers) {
        to.copy_from_slice(&n.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------- page hold

#[derive(Debug, Default)]
struct Held {
    /// Two half-open page ranges, one per generation: `(from, to)`.
    ranges: [(AtomicU64, AtomicU64); 2],
}

/// Which pages saved generations need. The session's page store and whoever
/// saves share it.
#[derive(Clone, Debug, Default)]
pub struct PageHold(Arc<Held>);

impl PageHold {
    pub fn set(&self, ranges: [(u64, u64); 2]) {
        for ((from, to), r) in self.0.ranges.iter().zip(ranges) {
            from.store(r.0, Ordering::Relaxed);
            to.store(r.1, Ordering::Relaxed);
        }
    }

    pub fn holds(&self, page: u64) -> bool {
        self.0.ranges.iter().any(|(from, to)| {
            (from.load(Ordering::Relaxed)..to.load(Ordering::Relaxed)).contains(&page)
        })
    }

    fn any(&self) -> bool {
        self.0
            .ranges
            .iter()
            .any(|(from, to)| from.load(Ordering::Relaxed) < to.load(Ordering::Relaxed))
    }
}

/// A page store that keeps what a saved session needs: a held page is removed
/// only once it is released, and is never overwritten with other contents.
/// Kept pages still count against the store's quota.
#[derive(Debug)]
pub struct KeptPageStore {
    inner: Box<dyn PageStore>,
    hold: PageHold,
    /// Pages written through this value and still there.
    known: Vec<u64>,
    /// Removed by the session, still held.
    doomed: Vec<u64>,
    /// Writes refused since the last `clear`. The file under such a number
    /// belongs to the checkpoint and must not be read as the new page.
    refused: Vec<u64>,
}

impl KeptPageStore {
    pub fn new(inner: Box<dyn PageStore>, hold: PageHold) -> Self {
        Self {
            inner,
            hold,
            known: Vec::new(),
            doomed: Vec::new(),
            refused: Vec::new(),
        }
    }

    /// Removes what was released since. A page that cannot be removed stays
    /// for the next call.
    fn sweep(&mut self) {
        let mut i = 0;
        while i < self.doomed.len() {
            let page = self.doomed[i];
            let gone = !self.hold.holds(page)
                && matches!(
                    self.inner.remove(page),
                    Ok(()) | Err(ContextError::Storage(StorageError::NotFound))
                );
            if gone {
                self.doomed.swap_remove(i);
                self.known.retain(|p| *p != page);
            } else {
                i += 1;
            }
        }
    }

    /// Whether the page is absent or already holds exactly `bytes`.
    fn same_or_absent(&mut self, page: u64, bytes: &[u8]) -> Result<bool, ContextError> {
        let mut piece = [0u8; 512];
        let mut at = 0;
        for want in bytes.chunks(piece.len()) {
            match self.inner.read(page, at, &mut piece[..want.len()]) {
                Ok(()) if piece[..want.len()] == *want => at += want.len(),
                Err(ContextError::Storage(StorageError::NotFound)) if at == 0 => return Ok(true),
                Ok(()) | Err(ContextError::Corrupt(_)) => return Ok(false),
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }
}

impl PageStore for KeptPageStore {
    fn kind(&self) -> StorageKind {
        self.inner.kind()
    }

    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError> {
        self.sweep();
        self.known
            .try_reserve(1)
            .map_err(|_| ContextError::AllocFailed)?;
        if self.hold.holds(page) && !self.same_or_absent(page, bytes)? {
            if !self.refused.contains(&page) {
                self.refused
                    .try_reserve(1)
                    .map_err(|_| ContextError::AllocFailed)?;
                self.refused.push(page);
            }
            return Err(ContextError::Unsupported(
                "the page is kept for a saved session",
            ));
        }
        self.inner.put_extent(page, bytes)?;
        self.doomed.retain(|p| *p != page);
        self.refused.retain(|p| *p != page);
        if !self.known.contains(&page) {
            self.known.push(page);
        }
        Ok(())
    }

    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError> {
        if self.refused.contains(&page) {
            return Err(StorageError::NotFound.into());
        }
        self.inner.read(page, offset, buf)
    }

    fn view(&self, page: u64, offset: usize, len: usize) -> Option<&[u8]> {
        if self.refused.contains(&page) {
            return None;
        }
        self.inner.view(page, offset, len)
    }

    fn remove(&mut self, page: u64) -> Result<(), ContextError> {
        self.sweep();
        if self.hold.holds(page) {
            if !self.doomed.contains(&page) {
                self.doomed
                    .try_reserve(1)
                    .map_err(|_| ContextError::AllocFailed)?;
                self.doomed.push(page);
            }
            return Ok(());
        }
        self.inner.remove(page)?;
        self.known.retain(|p| *p != page);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ContextError> {
        self.sweep();
        self.inner.flush()
    }

    /// With pages held, removes only the others written through this value.
    fn clear(&mut self) -> Result<(), ContextError> {
        self.refused.clear();
        if !self.hold.any() {
            self.inner.clear()?;
            self.known.clear();
            self.doomed.clear();
            return Ok(());
        }
        let mut first = Ok(());
        for i in (0..self.known.len()).rev() {
            let page = self.known[i];
            if self.hold.holds(page) {
                if !self.doomed.contains(&page) {
                    self.doomed
                        .try_reserve(1)
                        .map_err(|_| ContextError::AllocFailed)?;
                    self.doomed.push(page);
                }
                continue;
            }
            match self.inner.remove(page) {
                Ok(()) | Err(ContextError::Storage(StorageError::NotFound)) => {
                    self.known.swap_remove(i);
                    self.doomed.retain(|p| *p != page);
                }
                Err(e) => first = first.and(Err(e)),
            }
        }
        first
    }

    fn stats(&self) -> StoreStats {
        self.inner.stats()
    }
}

// -------------------------------------------------------------------- vault

/// The user agreed to have conversations written to storage, in clear text.
#[derive(Clone, Copy, Debug)]
pub struct Consent(());

impl Consent {
    /// `None` unless the user said yes.
    pub fn from_user_choice(agreed: bool) -> Option<Self> {
        agreed.then_some(Self(()))
    }
}

const COMMIT_MAGIC: [u8; 4] = *b"BMSC";
/// Magic, version, generation, length, part size, part count, page range.
const COMMIT_HEADER: usize = 4 + 4 + 8 + 8 + 4 + 4 + 8 + 8;
pub const DEFAULT_PART_BYTES: usize = 1 << 20;
const MAX_PARTS: usize = 1 << 16;
const SLOTS: [char; 2] = ['a', 'b'];

/// One saved generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Generation {
    pub number: u64,
    /// Pages of the page store it refers to, `from..to`.
    pub pages: (u64, u64),
    slot: usize,
    len: u64,
    part_bytes: usize,
    crcs: Vec<u32>,
}

impl Generation {
    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveReport {
    pub generation: u64,
    /// Length of the container.
    pub bytes: u64,
    pub parts: u32,
    /// Parts that differed from what the slot already held.
    pub written: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Saved {
    pub session: u64,
    pub generation: u64,
    /// Every file of the session.
    pub bytes: u64,
}

/// Saved sessions below one directory: `s<session>/{a,b}.commit`, the parts
/// `{a,b}-<n>.part`, and `s<session>/pages` for a session's page files.
pub struct SessionVault<S: FileStore> {
    fs: S,
    root: String,
    quota: u64,
    part_bytes: usize,
}

impl<S: FileStore> fmt::Debug for SessionVault<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionVault")
            .field("root", &self.root)
            .field("quota", &self.quota)
            .finish_non_exhaustive()
    }
}

fn path(args: fmt::Arguments<'_>) -> Result<String, ContextError> {
    let mut s = String::new();
    s.try_reserve(96).map_err(|_| ContextError::AllocFailed)?;
    // Writing into a String cannot fail.
    let _ = s.write_fmt(args);
    Ok(s)
}

fn hex16(s: &str) -> Option<u64> {
    let ok = s.len() == 16 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    ok.then(|| u64::from_str_radix(s, 16).ok()).flatten()
}

/// A name the vault writes inside a session's directory.
fn own_file(name: &str) -> bool {
    SLOTS.iter().any(|&slot| {
        name.strip_prefix(slot).is_some_and(|rest| {
            rest == ".commit"
                || rest
                    .strip_prefix('-')
                    .and_then(|r| r.strip_suffix(".part"))
                    .is_some_and(|n| n.len() == 5 && n.bytes().all(|b| b.is_ascii_digit()))
        })
    })
}

fn own_page(name: &str) -> bool {
    name.strip_prefix('p')
        .and_then(|n| n.strip_suffix(".kv"))
        .and_then(hex16)
        .is_some()
}

fn absent_ok(r: Result<(), StorageError>) -> Result<(), ContextError> {
    match r {
        Ok(()) | Err(StorageError::NotFound) => Ok(()),
        Err(e) => Err(e.into()),
    }
}

fn read_exact<S: FileStore>(
    fs: &mut S,
    path: &str,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), ContextError> {
    let mut done = 0;
    while done < buf.len() {
        let n = fs.read_at(path, offset + done as u64, &mut buf[done..])?;
        if n == 0 || n > buf.len() - done {
            return Err(SHORT);
        }
        done += n;
    }
    Ok(())
}

fn le64(b: &[u8]) -> u64 {
    let mut a = [0; 8];
    a.copy_from_slice(&b[..8]);
    u64::from_le_bytes(a)
}

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Whether the file at `path` holds exactly `bytes` bytes with this CRC.
fn holds<S: FileStore>(fs: &mut S, path: &str, bytes: u64, crc: u32) -> Result<bool, ContextError> {
    match fs.size(path) {
        Ok(n) if n == bytes => {}
        Ok(_) | Err(StorageError::NotFound) => return Ok(false),
        Err(e) => return Err(e.into()),
    }
    let mut c = Crc::default();
    let mut piece = [0u8; 4096];
    let mut at = 0;
    while at < bytes {
        let n = (bytes - at).min(piece.len() as u64) as usize;
        read_exact(fs, path, at, &mut piece[..n])?;
        c.update(&piece[..n]);
        at += n as u64;
    }
    Ok(c.get() == crc)
}

struct PartWriter<'a, S: FileStore> {
    fs: &'a mut S,
    dir: &'a str,
    slot: char,
    buf: Vec<u8>,
    part_bytes: usize,
    crcs: Vec<u32>,
    len: u64,
    written: u32,
    /// Bytes under the vault's root, this save included.
    used: u64,
    quota: u64,
}

impl<S: FileStore> PartWriter<'_, S> {
    fn push(&mut self, mut bytes: &[u8]) -> Result<(), ContextError> {
        while !bytes.is_empty() {
            let n = bytes.len().min(self.part_bytes - self.buf.len());
            // Within the capacity reserved at the start.
            self.buf.extend_from_slice(&bytes[..n]);
            bytes = &bytes[n..];
            if self.buf.len() == self.part_bytes {
                self.flush()?;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ContextError> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let n = self.crcs.len();
        if n >= MAX_PARTS {
            return Err(ContextError::Unsupported(
                "the session is too large to save",
            ));
        }
        let file = path(format_args!("{}/{}-{n:05}.part", self.dir, self.slot))?;
        let crc = Crc::of(&self.buf);
        let size = self.buf.len() as u64;
        if !holds(self.fs, &file, size, crc)? {
            let old = match self.fs.size(&file) {
                Ok(n) => n,
                Err(StorageError::NotFound) => 0,
                Err(e) => return Err(e.into()),
            };
            let used = self.used.saturating_sub(old).saturating_add(size);
            if used > self.quota {
                return Err(StorageError::QuotaExceeded.into());
            }
            self.fs.write_atomic(&file, &self.buf)?;
            self.used = used;
            self.written += 1;
        }
        self.crcs
            .try_reserve(1)
            .map_err(|_| ContextError::AllocFailed)?;
        self.crcs.push(crc);
        self.len += size;
        self.buf.clear();
        Ok(())
    }
}

/// The parts of one generation as one run of bytes; the part last read is
/// kept and was checked.
pub struct PartSource<'a, S: FileStore> {
    fs: &'a mut S,
    dir: String,
    generation: Generation,
    held: Option<usize>,
    buf: Vec<u8>,
}

impl<S: FileStore> fmt::Debug for PartSource<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PartSource")
    }
}

impl<S: FileStore> Source for PartSource<'_, S> {
    fn len(&self) -> u64 {
        self.generation.len
    }

    fn read(&mut self, mut offset: u64, mut buf: &mut [u8]) -> Result<(), ContextError> {
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > self.generation.len)
        {
            return Err(SHORT);
        }
        let part = self.generation.part_bytes as u64;
        while !buf.is_empty() {
            let i = (offset / part) as usize;
            if self.held != Some(i) {
                let size = (self.generation.len - i as u64 * part).min(part) as usize;
                let slot = SLOTS[self.generation.slot];
                let file = path(format_args!("{}/{slot}-{i:05}.part", self.dir))?;
                self.held = None;
                read_exact(self.fs, &file, 0, &mut self.buf[..size])?;
                if Some(&Crc::of(&self.buf[..size])) != self.generation.crcs.get(i) {
                    return Err(ContextError::Corrupt("saved session part checksum"));
                }
                self.held = Some(i);
            }
            let from = (offset % part) as usize;
            let n = buf.len().min(self.generation.part_bytes - from);
            let (head, tail) = core::mem::take(&mut buf).split_at_mut(n);
            head.copy_from_slice(&self.buf[from..from + n]);
            buf = tail;
            offset += n as u64;
        }
        Ok(())
    }
}

impl<S: FileStore> SessionVault<S> {
    /// Saving is off unless the caller holds the user's [`Consent`].
    pub fn open(mut fs: S, root: &str, quota: u64, _: Consent) -> Result<Self, ContextError> {
        if root.is_empty() || root.len() > 64 {
            return Err(ContextError::Invalid("vault directory"));
        }
        fs.create_dir_all(root)?;
        Ok(Self {
            fs,
            root: path(format_args!("{root}"))?,
            quota,
            part_bytes: DEFAULT_PART_BYTES,
        })
    }

    /// Smaller parts for a store with a smaller file limit.
    pub fn with_part_bytes(mut self, bytes: usize) -> Result<Self, ContextError> {
        if !(64..=DEFAULT_PART_BYTES).contains(&bytes) {
            return Err(ContextError::Invalid("part size"));
        }
        self.part_bytes = bytes;
        Ok(self)
    }

    pub fn file_store(&mut self) -> &mut S {
        &mut self.fs
    }

    fn dir(&self, session: u64) -> Result<String, ContextError> {
        path(format_args!("{}/s{session:016x}", self.root))
    }

    /// Where the session's page files belong, so that [`Self::delete`] takes
    /// them along.
    pub fn page_dir(&self, session: u64) -> Result<String, ContextError> {
        path(format_args!("{}/s{session:016x}/pages", self.root))
    }

    /// The commit record of one slot, if it is whole.
    fn commit(&mut self, dir: &str, slot: usize) -> Result<Option<Generation>, ContextError> {
        let file = path(format_args!("{dir}/{}.commit", SLOTS[slot]))?;
        let size = match self.fs.size(&file) {
            Ok(n) => n,
            Err(StorageError::NotFound) => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        if size < (COMMIT_HEADER + 4) as u64 || size > (COMMIT_HEADER + 4 * MAX_PARTS + 4) as u64 {
            return Ok(None);
        }
        let mut all = try_vec::<u8>(size as usize)?;
        read_exact(&mut self.fs, &file, 0, &mut all)?;
        let (body, crc) = all.split_at(all.len() - 4);
        if body[..4] != COMMIT_MAGIC || le32(&body[4..]) != VERSION || le32(crc) != Crc::of(body) {
            return Ok(None);
        }
        let number = le64(&body[8..]);
        let len = le64(&body[16..]);
        let part_bytes = le32(&body[24..]) as usize;
        let parts = le32(&body[28..]) as usize;
        let pages = (le64(&body[32..]), le64(&body[40..]));
        if !(64..=DEFAULT_PART_BYTES).contains(&part_bytes)
            || parts > MAX_PARTS
            || body.len() != COMMIT_HEADER + 4 * parts
            || len.div_ceil(part_bytes as u64) != parts as u64
            || pages.0 > pages.1
        {
            return Ok(None);
        }
        let mut crcs = try_vec::<u32>(parts)?;
        for (to, from) in crcs.iter_mut().zip(body[COMMIT_HEADER..].chunks_exact(4)) {
            *to = le32(from);
        }
        Ok(Some(Generation {
            number,
            pages,
            slot,
            len,
            part_bytes,
            crcs,
        }))
    }

    fn intact(&mut self, dir: &str, g: &Generation) -> Result<bool, ContextError> {
        for (i, &crc) in g.crcs.iter().enumerate() {
            let file = path(format_args!("{dir}/{}-{i:05}.part", SLOTS[g.slot]))?;
            let size = (g.len - (i * g.part_bytes) as u64).min(g.part_bytes as u64);
            if !holds(&mut self.fs, &file, size, crc)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The generations whose files are all whole, newest first.
    pub fn generations(&mut self, session: u64) -> Result<Vec<Generation>, ContextError> {
        let dir = self.dir(session)?;
        let mut out = Vec::new();
        out.try_reserve_exact(2)
            .map_err(|_| ContextError::AllocFailed)?;
        for slot in 0..2 {
            if let Some(g) = self.commit(&dir, slot)? {
                if self.intact(&dir, &g)? {
                    out.push(g);
                }
            }
        }
        out.sort_unstable_by_key(|g| core::cmp::Reverse(g.number));
        Ok(out)
    }

    /// Page ranges named by the commit records, for [`PageHold::set`].
    pub fn held_pages(&mut self, session: u64) -> Result<[(u64, u64); 2], ContextError> {
        let dir = self.dir(session)?;
        let mut out = [(0, 0); 2];
        for (slot, range) in out.iter_mut().enumerate() {
            if let Some(g) = self.commit(&dir, slot)? {
                *range = g.pages;
            }
        }
        Ok(out)
    }

    pub fn source(
        &mut self,
        session: u64,
        generation: &Generation,
    ) -> Result<PartSource<'_, S>, ContextError> {
        Ok(PartSource {
            dir: self.dir(session)?,
            buf: try_vec(generation.part_bytes)?,
            generation: generation.clone(),
            held: None,
            fs: &mut self.fs,
        })
    }

    /// Writes a new generation over the one that is not the newest whole one.
    /// `write` streams the container. The commit record goes last, so a save
    /// cut anywhere leaves the previous generation as it was.
    pub fn save(
        &mut self,
        session: u64,
        pages: (u64, u64),
        write: &mut dyn FnMut(&mut Sink<'_>) -> Result<(), ContextError>,
    ) -> Result<SaveReport, ContextError> {
        let dir = self.dir(session)?;
        self.fs.create_dir_all(&dir)?;
        let keep = self
            .generations(session)?
            .first()
            .map(|g| (g.slot, g.number));
        let mut newest = 0;
        for slot in 0..2 {
            if let Some(g) = self.commit(&dir, slot)? {
                newest = newest.max(g.number);
            }
        }
        let number = newest
            .checked_add(1)
            .ok_or(ContextError::Corrupt("generation overflow"))?;
        let slot = keep.map_or(0, |(slot, _)| 1 - slot);
        let commit = path(format_args!("{dir}/{}.commit", SLOTS[slot]))?;
        absent_ok(self.fs.remove(&commit))?;
        let used = self.used()?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(self.part_bytes)
            .map_err(|_| ContextError::AllocFailed)?;
        let mut w = PartWriter {
            fs: &mut self.fs,
            dir: &dir,
            slot: SLOTS[slot],
            buf,
            part_bytes: self.part_bytes,
            crcs: Vec::new(),
            len: 0,
            written: 0,
            used,
            quota: self.quota,
        };
        write(&mut |bytes| w.push(bytes))?;
        w.flush()?;
        let (crcs, len, written, used) = (w.crcs, w.len, w.written, w.used);

        // Parts left over from a longer save.
        for i in crcs.len()..MAX_PARTS {
            let file = path(format_args!("{dir}/{}-{i:05}.part", SLOTS[slot]))?;
            match self.fs.remove(&file) {
                Ok(()) => {}
                Err(StorageError::NotFound) => break,
                Err(e) => return Err(e.into()),
            }
        }

        let mut record = Vec::new();
        record
            .try_reserve_exact(COMMIT_HEADER + 4 * crcs.len() + 4)
            .map_err(|_| ContextError::AllocFailed)?;
        record.extend_from_slice(&COMMIT_MAGIC);
        record.extend_from_slice(&VERSION.to_le_bytes());
        record.extend_from_slice(&number.to_le_bytes());
        record.extend_from_slice(&len.to_le_bytes());
        record.extend_from_slice(&(self.part_bytes as u32).to_le_bytes());
        record.extend_from_slice(&(crcs.len() as u32).to_le_bytes());
        record.extend_from_slice(&pages.0.to_le_bytes());
        record.extend_from_slice(&pages.1.to_le_bytes());
        for c in &crcs {
            record.extend_from_slice(&c.to_le_bytes());
        }
        let crc = Crc::of(&record);
        record.extend_from_slice(&crc.to_le_bytes());
        if used.saturating_add(record.len() as u64) > self.quota {
            return Err(StorageError::QuotaExceeded.into());
        }
        self.fs.write_atomic(&commit, &record)?;
        Ok(SaveReport {
            generation: number,
            bytes: len,
            parts: crcs.len() as u32,
            written,
        })
    }

    /// Bytes of the files in `dir` that `ours` accepts.
    fn bytes_in(&mut self, dir: &str, ours: fn(&str) -> bool) -> Result<u64, ContextError> {
        match self.fs.list(dir) {
            Ok(list) => Ok(list
                .iter()
                .filter(|e| !e.is_dir && ours(&e.name))
                .fold(0u64, |n, e| n.saturating_add(e.size))),
            Err(StorageError::NotFound) => Ok(0),
            Err(e) => Err(e.into()),
        }
    }

    fn sessions(&mut self) -> Result<Vec<u64>, ContextError> {
        let list = self.fs.list(&self.root)?;
        let mut out = Vec::new();
        out.try_reserve(list.len())
            .map_err(|_| ContextError::AllocFailed)?;
        for e in &list {
            if let Some(id) = e.name.strip_prefix('s').and_then(hex16) {
                if e.is_dir {
                    out.push(id);
                }
            }
        }
        Ok(out)
    }

    /// Bytes the quota counts: commit records and parts of every session.
    pub fn used(&mut self) -> Result<u64, ContextError> {
        let mut total = 0u64;
        for id in self.sessions()? {
            let dir = self.dir(id)?;
            total = total.saturating_add(self.bytes_in(&dir, own_file)?);
        }
        Ok(total)
    }

    /// The sessions that can be restored.
    pub fn list(&mut self) -> Result<Vec<Saved>, ContextError> {
        let mut out = Vec::new();
        for session in self.sessions()? {
            let Some(generation) = self.generations(session)?.first().map(|g| g.number) else {
                continue;
            };
            let (dir, pages) = (self.dir(session)?, self.page_dir(session)?);
            let bytes = self
                .bytes_in(&dir, own_file)?
                .saturating_add(self.bytes_in(&pages, own_page)?);
            out.try_reserve(1).map_err(|_| ContextError::AllocFailed)?;
            out.push(Saved {
                session,
                generation,
                bytes,
            });
        }
        Ok(out)
    }

    /// Removes the session's commit records, parts and page files, and nothing
    /// else. The commit records go first: a cut leaves no half session behind
    /// that looks whole.
    pub fn delete(&mut self, session: u64) -> Result<(), ContextError> {
        let dir = self.dir(session)?;
        for slot in SLOTS {
            let file = path(format_args!("{dir}/{slot}.commit"))?;
            absent_ok(self.fs.remove(&file))?;
        }
        let pages = self.page_dir(session)?;
        for (dir, ours) in [(&dir, own_file as fn(&str) -> bool), (&pages, own_page)] {
            let list = match self.fs.list(dir) {
                Ok(l) => l,
                Err(StorageError::NotFound) => continue,
                Err(e) => return Err(e.into()),
            };
            for e in list.iter().filter(|e| !e.is_dir && ours(&e.name)) {
                let file = path(format_args!("{dir}/{}", e.name))?;
                absent_ok(self.fs.remove(&file))?;
            }
        }
        Ok(())
    }
}
