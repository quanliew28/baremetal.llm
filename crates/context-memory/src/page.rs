//! Pages of KV rows, the stores that hold them and the resident frames.
//! See `docs/phase61/CONTRACTS.md`.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::Range;

use compute::kv::KvCodec;
use storage_api::{FileStore, StorageError};

use crate::{try_vec, ContextError};

/// Header in front of every page payload.
pub const PAGE_HEADER_BYTES: usize = 72;
const MAGIC: [u8; 4] = *b"KVPG";
const VERSION: u16 = 1;
/// The CRC is the last field, so it covers everything before it.
const CRC_AT: usize = PAGE_HEADER_BYTES - 4;

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}
const CRC: [u32; 256] = crc_table();

/// CRC-32 (IEEE) over the header before the CRC field, then the payload.
fn page_crc(header: &[u8], payload: &[u8]) -> u32 {
    !header
        .iter()
        .chain(payload)
        .fold(!0u32, |c, &b| CRC[usize::from(c as u8 ^ b)] ^ (c >> 8))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageLayout {
    pub slots: u16,
    pub kv_heads: u16,
    pub head_dim: u16,
    pub page_tokens: u16,
    pub key: KvCodec,
    pub value: KvCodec,
}

impl PageLayout {
    /// Nothing is empty and both codecs are usable. Sizes of an invalid
    /// layout are zero, and pages of it are neither sealed nor opened.
    pub fn is_valid(&self) -> bool {
        self.slots != 0
            && self.kv_heads != 0
            && self.head_dim != 0
            && self.page_tokens != 0
            && self.key.is_valid()
            && self.value.is_valid()
    }

    /// Bytes of all key rows, and of all value rows, of one KV head.
    fn half_bytes(&self) -> (usize, usize) {
        if !self.is_valid() {
            return (0, 0);
        }
        let (d, t) = (usize::from(self.head_dim), usize::from(self.page_tokens));
        (
            self.key.row_bytes(d).saturating_mul(t),
            self.value.row_bytes(d).saturating_mul(t),
        )
    }

    pub fn payload_bytes(&self) -> usize {
        let (k, v) = self.half_bytes();
        k.saturating_add(v)
            .saturating_mul(usize::from(self.kv_heads))
    }

    pub fn page_bytes(&self) -> usize {
        PAGE_HEADER_BYTES.saturating_add(self.payload_bytes())
    }

    pub fn extent_bytes(&self) -> usize {
        self.page_bytes().saturating_mul(usize::from(self.slots))
    }

    /// Key rows of a KV head inside a payload. Empty for a head out of range.
    pub fn key_range(&self, kv_head: usize) -> Range<usize> {
        if kv_head >= usize::from(self.kv_heads) {
            return 0..0;
        }
        let (k, v) = self.half_bytes();
        let start = kv_head.saturating_mul(k.saturating_add(v));
        start..start.saturating_add(k)
    }

    /// Value rows of a KV head inside a payload. Empty for a head out of range.
    pub fn value_range(&self, kv_head: usize) -> Range<usize> {
        if kv_head >= usize::from(self.kv_heads) {
            return 0..0;
        }
        let start = self.key_range(kv_head).end;
        start..start.saturating_add(self.half_bytes().1)
    }
}

/// Digests of what a page belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageIdentity {
    pub session: u64,
    pub model: u64,
    pub sequence: u32,
    pub rope: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageInfo {
    pub slot: u16,
    pub page: u64,
    pub first_token: u64,
    /// Rows that hold tokens; less than `page_tokens` in a partial page.
    pub valid: u16,
}

fn codec_bytes(c: KvCodec) -> [u8; 2] {
    match c {
        KvCodec::F32 => [0, 0],
        KvCodec::F16 => [1, 0],
        KvCodec::Q8 { group } => [2, group],
        KvCodec::Q4 { group } => [3, group],
    }
}

/// Writes the header in front of the payload already at
/// `buf[PAGE_HEADER_BYTES..]`. A buffer that is not `page_bytes` long, an
/// invalid layout or `valid > page_tokens` is a caller's mistake: the header
/// is zeroed so that the buffer cannot be opened.
#[allow(clippy::too_many_arguments)]
pub fn seal_page(
    layout: &PageLayout,
    id: &PageIdentity,
    slot: u16,
    page: u64,
    first_token: u64,
    valid: u16,
    buf: &mut [u8],
) {
    if !layout.is_valid() || buf.len() != layout.page_bytes() || valid > layout.page_tokens {
        let n = buf.len().min(PAGE_HEADER_BYTES);
        buf[..n].fill(0);
        return;
    }
    let (header, payload) = buf.split_at_mut(PAGE_HEADER_BYTES);
    header.fill(0);
    let mut at = 0;
    let mut put = |b: &[u8]| {
        header[at..at + b.len()].copy_from_slice(b);
        at += b.len();
    };
    put(&MAGIC);
    put(&VERSION.to_le_bytes());
    put(&(PAGE_HEADER_BYTES as u16).to_le_bytes());
    put(&id.session.to_le_bytes());
    put(&id.model.to_le_bytes());
    put(&id.sequence.to_le_bytes());
    put(&id.rope.to_le_bytes());
    put(&page.to_le_bytes());
    put(&first_token.to_le_bytes());
    put(&slot.to_le_bytes());
    put(&valid.to_le_bytes());
    put(&codec_bytes(layout.key));
    put(&codec_bytes(layout.value));
    put(&layout.kv_heads.to_le_bytes());
    put(&layout.head_dim.to_le_bytes());
    put(&layout.page_tokens.to_le_bytes());
    put(&[0, 0]);
    put(&(payload.len() as u32).to_le_bytes());
    let crc = page_crc(&header[..CRC_AT], payload);
    header[CRC_AT..].copy_from_slice(&crc.to_le_bytes());
}

fn take<const N: usize>(b: &mut &[u8]) -> Result<[u8; N], ContextError> {
    let (head, rest) = b
        .split_first_chunk::<N>()
        .ok_or(ContextError::Corrupt("page header is short"))?;
    *b = rest;
    Ok(*head)
}

/// Checks one page and returns its payload. Damage is `Corrupt`; an intact
/// page of another session, model, layout or place is `Mismatch`.
pub fn open_page<'a>(
    layout: &PageLayout,
    id: &PageIdentity,
    slot: u16,
    page: u64,
    buf: &'a [u8],
) -> Result<(PageInfo, &'a [u8]), ContextError> {
    if !layout.is_valid() {
        return Err(ContextError::Invalid("page layout"));
    }
    if buf.len() != layout.page_bytes() {
        return Err(ContextError::Corrupt("page has the wrong size"));
    }
    let (header, payload) = buf.split_at(PAGE_HEADER_BYTES);
    let h = &mut &header[..];
    if take::<4>(h)? != MAGIC {
        return Err(ContextError::Corrupt("not a page"));
    }
    if u16::from_le_bytes(take(h)?) != VERSION {
        return Err(ContextError::Corrupt("unknown page version"));
    }
    if usize::from(u16::from_le_bytes(take(h)?)) != PAGE_HEADER_BYTES {
        return Err(ContextError::Corrupt("page header size"));
    }
    if header[CRC_AT..] != page_crc(&header[..CRC_AT], payload).to_le_bytes() {
        return Err(ContextError::Corrupt("page checksum"));
    }
    let session = u64::from_le_bytes(take(h)?);
    let model = u64::from_le_bytes(take(h)?);
    let sequence = u32::from_le_bytes(take(h)?);
    let rope = u32::from_le_bytes(take(h)?);
    let got_page = u64::from_le_bytes(take(h)?);
    let first_token = u64::from_le_bytes(take(h)?);
    let got_slot = u16::from_le_bytes(take(h)?);
    let valid = u16::from_le_bytes(take(h)?);
    let key: [u8; 2] = take(h)?;
    let value: [u8; 2] = take(h)?;
    let kv_heads = u16::from_le_bytes(take(h)?);
    let head_dim = u16::from_le_bytes(take(h)?);
    let page_tokens = u16::from_le_bytes(take(h)?);
    let _reserved: [u8; 2] = take(h)?;
    let size = u32::from_le_bytes(take(h)?);
    if session != id.session {
        return Err(ContextError::Mismatch("another session's page"));
    }
    if model != id.model {
        return Err(ContextError::Mismatch("another model's page"));
    }
    if sequence != id.sequence {
        return Err(ContextError::Mismatch("another sequence's page"));
    }
    if rope != id.rope {
        return Err(ContextError::Mismatch("page was turned by another RoPE"));
    }
    if got_slot != slot {
        return Err(ContextError::Mismatch("page of another slot"));
    }
    if got_page != page {
        return Err(ContextError::Mismatch("page is at the wrong place"));
    }
    if key != codec_bytes(layout.key)
        || value != codec_bytes(layout.value)
        || kv_heads != layout.kv_heads
        || head_dim != layout.head_dim
        || page_tokens != layout.page_tokens
        || size as usize != payload.len()
    {
        return Err(ContextError::Mismatch("page has another layout"));
    }
    if valid > page_tokens {
        return Err(ContextError::Corrupt("page claims too many rows"));
    }
    let info = PageInfo {
        slot,
        page,
        first_token,
        valid,
    };
    Ok((info, payload))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageKind {
    /// Memory. Never reported as storage.
    Ram,
    File,
    Native,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub bytes_held: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub reads: u64,
    pub writes: u64,
    /// Extents taken out with `remove`.
    pub dropped_extents: u64,
}

pub trait PageStore: fmt::Debug + Send {
    fn kind(&self) -> StorageKind;
    /// Stores or replaces the extent of a page. Allocates where needed.
    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError>;
    /// Fills all of `buf` from `offset` in the extent, or fails.
    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError>;
    /// `len` bytes from `offset` in the extent, where the store has them in
    /// memory.
    fn view(&self, _page: u64, _offset: usize, _len: usize) -> Option<&[u8]> {
        None
    }
    /// The store itself if it keeps every page in memory: then pages are read
    /// in place, from any thread, and no frame holds a copy.
    fn in_memory(&self) -> Option<&RamPageStore> {
        None
    }
    fn remove(&mut self, page: u64) -> Result<(), ContextError>;
    fn flush(&mut self) -> Result<(), ContextError>;
    /// Forgets the session's pages, nothing else.
    fn clear(&mut self) -> Result<(), ContextError>;
    fn stats(&self) -> StoreStats;
}

const FULL: ContextError = ContextError::Storage(StorageError::QuotaExceeded);
const MISSING: ContextError = ContextError::Storage(StorageError::NotFound);
const SHORT: ContextError = ContextError::Corrupt("extent is shorter than expected");

/// Extents in memory, up to `quota` bytes of page data.
#[derive(Debug)]
pub struct RamPageStore {
    quota: u64,
    /// Sorted by page.
    extents: Vec<(u64, Vec<u8>)>,
    /// The last removed buffer, used again for the next extent.
    spare: Vec<u8>,
    stats: StoreStats,
}

impl RamPageStore {
    pub fn new(quota: u64) -> Self {
        Self {
            quota,
            extents: Vec::new(),
            spare: Vec::new(),
            stats: StoreStats::default(),
        }
    }

    fn find(&self, page: u64) -> Result<usize, usize> {
        self.extents.binary_search_by_key(&page, |e| e.0)
    }
}

/// Replaces the contents of `v`; on failure they are unchanged.
fn fill(v: &mut Vec<u8>, bytes: &[u8]) -> Result<(), ContextError> {
    v.try_reserve_exact(bytes.len().saturating_sub(v.len()))
        .map_err(|_| ContextError::AllocFailed)?;
    v.clear();
    v.extend_from_slice(bytes);
    Ok(())
}

impl PageStore for RamPageStore {
    fn kind(&self) -> StorageKind {
        StorageKind::Ram
    }

    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError> {
        let at = self.find(page);
        let old = at.map_or(0, |i| self.extents[i].1.len() as u64);
        let held = (self.stats.bytes_held - old)
            .checked_add(bytes.len() as u64)
            .filter(|&h| h <= self.quota)
            .ok_or(FULL)?;
        match at {
            Ok(i) => fill(&mut self.extents[i].1, bytes)?,
            Err(i) => {
                self.extents
                    .try_reserve(1)
                    .map_err(|_| ContextError::AllocFailed)?;
                let mut v = core::mem::take(&mut self.spare);
                fill(&mut v, bytes)?;
                self.extents.insert(i, (page, v));
            }
        }
        self.stats.bytes_held = held;
        self.stats.bytes_written += bytes.len() as u64;
        self.stats.writes += 1;
        Ok(())
    }

    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError> {
        let i = self.find(page).map_err(|_| MISSING)?;
        let src = offset
            .checked_add(buf.len())
            .and_then(|end| self.extents[i].1.get(offset..end))
            .ok_or(SHORT)?;
        buf.copy_from_slice(src);
        self.stats.bytes_read += buf.len() as u64;
        self.stats.reads += 1;
        Ok(())
    }

    fn in_memory(&self) -> Option<&RamPageStore> {
        Some(self)
    }

    fn view(&self, page: u64, offset: usize, len: usize) -> Option<&[u8]> {
        let i = self.find(page).ok()?;
        self.extents[i].1.get(offset..offset.checked_add(len)?)
    }

    fn remove(&mut self, page: u64) -> Result<(), ContextError> {
        let i = self.find(page).map_err(|_| MISSING)?;
        let (_, v) = self.extents.remove(i);
        self.stats.bytes_held -= v.len() as u64;
        self.stats.dropped_extents += 1;
        self.spare = v;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), ContextError> {
        Ok(())
    }

    fn clear(&mut self) -> Result<(), ContextError> {
        self.extents.clear();
        self.spare = Vec::new();
        self.stats.bytes_held = 0;
        Ok(())
    }

    fn stats(&self) -> StoreStats {
        self.stats
    }
}

/// `p<16 hex digits>.kv`, the only names this store reads, writes or removes.
fn parse_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix('p')?.strip_suffix(".kv")?;
    let ok = hex.len() == 16 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
    ok.then(|| u64::from_str_radix(hex, 16).ok()).flatten()
}

#[derive(Clone, Copy, Debug)]
struct WriteBudget {
    bytes_per_mtok: u64,
    tokens_per_extent: u64,
}

/// One file per extent below a directory of its own. `write_atomic` makes
/// each extent durable, so `flush` has nothing left to do.
pub struct FilePageStore<S: FileStore> {
    fs: S,
    dir: String,
    /// The last path used; its capacity is reserved once.
    path: String,
    quota: u64,
    budget: Option<WriteBudget>,
    /// One past the highest page written: the tokens the budget is held against.
    pages_seen: u64,
    /// `(page, bytes)` of the files, sorted by page.
    files: Vec<(u64, u64)>,
    stats: StoreStats,
}

impl<S: FileStore> fmt::Debug for FilePageStore<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilePageStore")
            .field("dir", &self.dir)
            .field("quota", &self.quota)
            .field("extents", &self.files.len())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

/// Room for `/p<16 hex>.kv`.
const NAME_BYTES: usize = 21;

impl<S: FileStore> FilePageStore<S> {
    /// Creates `dir` and counts the extents already in it against `quota`.
    pub fn new(mut fs: S, dir: &str, quota: u64) -> Result<Self, ContextError> {
        if dir.is_empty() {
            return Err(ContextError::Invalid("page directory"));
        }
        let mut owned = String::new();
        let mut path = String::new();
        owned
            .try_reserve_exact(dir.len())
            .and_then(|()| path.try_reserve_exact(dir.len().saturating_add(NAME_BYTES)))
            .map_err(|_| ContextError::AllocFailed)?;
        owned.push_str(dir);
        fs.create_dir_all(dir)?;
        let list = fs.list(dir)?;
        let mut files = Vec::new();
        files
            .try_reserve(list.len())
            .map_err(|_| ContextError::AllocFailed)?;
        let mut held = 0u64;
        for e in list.iter().filter(|e| !e.is_dir) {
            if let Some(page) = parse_name(&e.name) {
                files.push((page, e.size));
                held = held.saturating_add(e.size);
            }
        }
        files.sort_unstable();
        let pages_seen = files.last().map_or(0, |f| f.0.saturating_add(1));
        Ok(Self {
            fs,
            dir: owned,
            path,
            quota,
            budget: None,
            pages_seen,
            files,
            stats: StoreStats {
                bytes_held: held,
                ..StoreStats::default()
            },
        })
    }

    /// Limits writing to `bytes_per_mtok` bytes per million tokens, where an
    /// extent stands for `tokens_per_extent` tokens and the tokens so far are
    /// those up to the highest page written. Zero means no limit.
    #[must_use]
    pub fn with_write_budget(mut self, bytes_per_mtok: u64, tokens_per_extent: u32) -> Self {
        self.budget = (bytes_per_mtok != 0).then_some(WriteBudget {
            bytes_per_mtok,
            tokens_per_extent: u64::from(tokens_per_extent),
        });
        self
    }

    pub fn file_store(&mut self) -> &mut S {
        &mut self.fs
    }

    fn set_path(&mut self, page: u64) {
        use fmt::Write;
        self.path.clear();
        // Writing into a String with reserved capacity cannot fail.
        let _ = write!(self.path, "{}/p{page:016x}.kv", self.dir);
    }

    fn find(&self, page: u64) -> Result<usize, usize> {
        self.files.binary_search_by_key(&page, |f| f.0)
    }

    fn within_budget(&self, page: u64, bytes: u64) -> bool {
        let Some(b) = self.budget else { return true };
        let pages = self.pages_seen.max(page.saturating_add(1));
        let allowed = u128::from(b.bytes_per_mtok)
            .saturating_mul(u128::from(pages) * u128::from(b.tokens_per_extent))
            / 1_000_000;
        u128::from(self.stats.bytes_written) + u128::from(bytes) <= allowed
    }

    fn set_size(&mut self, page: u64, size: Option<u64>) {
        match (self.find(page), size) {
            (Ok(i), Some(n)) => {
                self.stats.bytes_held = (self.stats.bytes_held - self.files[i].1).saturating_add(n);
                self.files[i].1 = n;
            }
            (Ok(i), None) => {
                self.stats.bytes_held -= self.files.remove(i).1;
            }
            // Room was reserved by the caller.
            (Err(i), Some(n)) => {
                self.files.insert(i, (page, n));
                self.stats.bytes_held = self.stats.bytes_held.saturating_add(n);
            }
            (Err(_), None) => {}
        }
    }
}

impl<S: FileStore + Send> PageStore for FilePageStore<S> {
    fn kind(&self) -> StorageKind {
        StorageKind::File
    }

    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError> {
        let len = bytes.len() as u64;
        let old = self.find(page).map_or(0, |i| self.files[i].1);
        (self.stats.bytes_held - old)
            .checked_add(len)
            .filter(|&h| h <= self.quota)
            .ok_or(FULL)?;
        if !self.within_budget(page, len) {
            // Not `FULL`: dropping old pages would not help.
            return Err(ContextError::Unsupported("the write budget is used up"));
        }
        self.files
            .try_reserve(1)
            .map_err(|_| ContextError::AllocFailed)?;
        self.set_path(page);
        if let Err(e) = self.fs.write_atomic(&self.path, bytes) {
            // The write may have stopped on either side of the replacement.
            match self.fs.size(&self.path) {
                Ok(n) => self.set_size(page, Some(n)),
                Err(StorageError::NotFound) => self.set_size(page, None),
                Err(_) => {}
            }
            return Err(e.into());
        }
        self.set_size(page, Some(len));
        self.pages_seen = self.pages_seen.max(page.saturating_add(1));
        self.stats.bytes_written += len;
        self.stats.writes += 1;
        Ok(())
    }

    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError> {
        self.set_path(page);
        let mut done = 0;
        while done < buf.len() {
            let at = (offset as u64).checked_add(done as u64).ok_or(SHORT)?;
            let n = self.fs.read_at(&self.path, at, &mut buf[done..])?;
            if n == 0 || n > buf.len() - done {
                return Err(SHORT);
            }
            done += n;
        }
        self.stats.bytes_read += buf.len() as u64;
        self.stats.reads += 1;
        Ok(())
    }

    fn remove(&mut self, page: u64) -> Result<(), ContextError> {
        self.set_path(page);
        match self.fs.remove(&self.path) {
            Ok(()) => {
                self.set_size(page, None);
                self.stats.dropped_extents += 1;
                Ok(())
            }
            Err(StorageError::NotFound) => {
                self.set_size(page, None);
                Err(MISSING)
            }
            Err(e) => Err(e.into()),
        }
    }

    fn flush(&mut self) -> Result<(), ContextError> {
        Ok(())
    }

    /// Goes by the directory listing, so it also removes extents this value
    /// never wrote. Tries every file and reports the first failure.
    fn clear(&mut self) -> Result<(), ContextError> {
        let mut first = Ok(());
        for e in self.fs.list(&self.dir)? {
            let Some(page) = parse_name(&e.name).filter(|_| !e.is_dir) else {
                continue;
            };
            self.set_path(page);
            match self.fs.remove(&self.path) {
                Ok(()) | Err(StorageError::NotFound) => self.set_size(page, None),
                Err(err) => first = first.and(Err(err.into())),
            }
        }
        if first.is_ok() {
            self.files.clear();
            self.stats.bytes_held = 0;
        }
        first
    }

    fn stats(&self) -> StoreStats {
        self.stats
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    key: Option<(u16, u64)>,
    pins: u32,
    used: u64,
}

/// At most a fixed number of resident pages, the least recently used replaced
/// first. A frame is allocated when a page first needs it.
#[derive(Debug)]
pub struct FramePool {
    page_bytes: usize,
    frames: Vec<Frame>,
    /// Buffers of the first frames; the rest were not needed yet.
    data: Vec<Vec<u8>>,
    clock: u64,
}

const NO_FRAME: ContextError = ContextError::Invalid("no such frame");

impl FramePool {
    pub fn new(frames: usize, page_bytes: usize) -> Result<Self, ContextError> {
        if frames == 0 || page_bytes == 0 {
            return Err(ContextError::Invalid("frame pool size"));
        }
        frames.checked_mul(page_bytes).ok_or(ContextError::Budget {
            needed: u64::MAX,
            allowed: usize::MAX as u64,
        })?;
        let mut data = Vec::new();
        data.try_reserve_exact(frames)
            .map_err(|_| ContextError::AllocFailed)?;
        Ok(Self {
            page_bytes,
            frames: try_vec(frames)?,
            data,
            clock: 0,
        })
    }

    pub fn frames(&self) -> usize {
        self.frames.len()
    }

    pub fn bytes(&self) -> u64 {
        (self.data.len() * self.page_bytes + self.frames.len() * size_of::<Frame>()) as u64
    }

    /// Bytes of the frames that were not needed yet.
    pub fn bytes_to_come(&self) -> u64 {
        ((self.frames.len() - self.data.len()) * self.page_bytes) as u64
    }

    fn position(&self, slot: u16, page: u64) -> Option<usize> {
        self.frames.iter().position(|f| f.key == Some((slot, page)))
    }

    fn touch(&mut self, frame: usize) {
        self.clock += 1;
        self.frames[frame].used = self.clock;
    }

    /// The frame that holds a page, marked as just used.
    pub fn lookup(&mut self, slot: u16, page: u64) -> Option<usize> {
        let i = self.position(slot, page)?;
        self.touch(i);
        Some(i)
    }

    /// The frame of a page; `load` fills one if the page is not resident. A
    /// pinned frame is never taken. If `load` fails, its frame stays empty.
    pub fn get_or_load(
        &mut self,
        slot: u16,
        page: u64,
        load: impl FnOnce(&mut [u8]) -> Result<(), ContextError>,
    ) -> Result<usize, ContextError> {
        if let Some(i) = self.lookup(slot, page) {
            return Ok(i);
        }
        let victim = self.victim()?;
        // Unused frames compare equal, so they are taken from the first on.
        while self.data.len() <= victim {
            self.data.push(try_vec(self.page_bytes)?);
        }
        load(&mut self.data[victim])?;
        self.frames[victim].key = Some((slot, page));
        self.touch(victim);
        Ok(victim)
    }

    /// [`Self::get_or_load`] for a page that is read where it is stored:
    /// `check` looks at it once, and the frame only remembers which it is.
    pub fn get_or_check(
        &mut self,
        slot: u16,
        page: u64,
        check: impl FnOnce() -> Result<(), ContextError>,
    ) -> Result<usize, ContextError> {
        if let Some(i) = self.lookup(slot, page) {
            return Ok(i);
        }
        let victim = self.victim()?;
        check()?;
        self.frames[victim].key = Some((slot, page));
        self.touch(victim);
        Ok(victim)
    }

    /// The page a frame stands for.
    pub fn key(&self, frame: usize) -> Option<(u16, u64)> {
        self.frames.get(frame)?.key
    }

    /// An empty frame, or the least recently used one, emptied.
    fn victim(&mut self) -> Result<usize, ContextError> {
        let victim = self
            .frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.pins == 0)
            .min_by_key(|(_, f)| (f.key.is_some(), f.used))
            .map(|(i, _)| i)
            .ok_or(ContextError::Invalid("every frame is pinned"))?;
        self.frames[victim].key = None;
        Ok(victim)
    }

    /// The bytes of a frame; empty for an empty or unknown frame.
    pub fn data(&self, frame: usize) -> &[u8] {
        match self.frames.get(frame) {
            Some(f) if f.key.is_some() => self.data.get(frame).map_or(&[], Vec::as_slice),
            _ => &[],
        }
    }

    fn held(&mut self, frame: usize) -> Result<&mut Frame, ContextError> {
        self.frames
            .get_mut(frame)
            .filter(|f| f.key.is_some())
            .ok_or(NO_FRAME)
    }

    pub fn pin(&mut self, frame: usize) -> Result<(), ContextError> {
        let f = self.held(frame)?;
        f.pins = f
            .pins
            .checked_add(1)
            .ok_or(ContextError::Invalid("too many pins"))?;
        Ok(())
    }

    pub fn unpin(&mut self, frame: usize) -> Result<(), ContextError> {
        let f = self.held(frame)?;
        f.pins = f
            .pins
            .checked_sub(1)
            .ok_or(ContextError::Invalid("frame is not pinned"))?;
        Ok(())
    }

    /// Forgets a page that changed or was dropped. Refused while pinned.
    pub fn remove(&mut self, slot: u16, page: u64) -> Result<(), ContextError> {
        if let Some(i) = self.position(slot, page) {
            if self.frames[i].pins != 0 {
                return Err(ContextError::Invalid("frame is pinned"));
            }
            self.frames[i].key = None;
        }
        Ok(())
    }

    /// Empties every frame, pins included, and frees their memory.
    pub fn clear(&mut self) {
        self.data.clear();
        self.frames.fill(Frame::default());
    }
}
