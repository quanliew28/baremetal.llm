//! exFAT writing. A separate type from [`ExFat`], so that a read-only mount has
//! no code path to [`BlockDevice::write_blocks`].
//!
//! Order of every change (see `docs/phase31/EXFAT.md`):
//! VolumeDirty, flush; data, bitmap and FAT of new clusters, flush; the entry
//! set, flush; only then old clusters are freed; flush; VolumeDirty cleared.
//! An entry set made here never crosses a sector, so it appears, changes or
//! goes in one block write.

use super::dir::{self, set_checksum, FileEntry, ENTRY_BYTES};
use super::fat::{FAT_BAD_CLUSTER, FAT_EOC_MIN};
use super::layout::{u16_at, u32_at, u64_at};
use super::{counted_read, device_error, ExFat, FAT_CACHE_SECTORS, MAX_SECTOR};
use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use block_device::BlockDevice;
use storage_api::{DirEntry, FileStore, IoStats, StorageError as Error, StoreInfo};

const VOLUME_DIRTY: u16 = 0x0002;
const MEDIA_FAILURE: u16 = 0x0004;
const EOC: u32 = 0xFFFF_FFFF;
/// Longest name written: its entry set (2 + 14 entries) fits one 512-byte sector.
pub const MAX_WRITE_NAME_UNITS: usize = 210;
const MAX_DEPTH: usize = 32;
const MAX_BITMAP_BYTES: u64 = 8 << 20;
const MAX_DIR_BYTES: u64 = dir::MAX_DIR_ENTRIES as u64 * ENTRY_BYTES as u64;
/// Entry sets looked at by one check of the volume.
const MAX_CHECK_SETS: u32 = 1 << 20;
const CHUNK: usize = 64 * 1024;
const ATTR_READ_ONLY: u16 = 0x01;
const ATTR_DIRECTORY: u16 = 0x10;
const ATTR_ARCHIVE: u16 = 0x20;
/// 1980-01-01 00:00: there is no clock here.
const EPOCH: u32 = 0x0021_0000;
const FLAG_ALLOCATION: u8 = 0x01;
const FLAG_NO_FAT_CHAIN: u8 = 0x02;

type Raw = [u8; ENTRY_BYTES];
/// Cluster runs `(first, count)` in file order.
type Runs = Vec<(u32, u32)>;

/// What a check of the whole volume found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckReport {
    pub files: u32,
    pub directories: u32,
    /// Clusters marked used that nothing refers to.
    pub leaked_clusters: u32,
    /// Entry sets or stray entries a cut left behind (only on a dirty volume).
    pub leftovers: u32,
}

/// Where an entry set is: `(sector, byte offset)` of each of its entries.
#[derive(Clone, Debug)]
struct Found {
    at: Vec<(u64, usize)>,
    raw: Vec<Raw>,
    entry: FileEntry,
}

#[derive(Debug)]
struct Dir {
    /// `None` for the root. Otherwise this directory's set, in its parent.
    owner: Option<Found>,
    runs: Runs,
    chained: bool,
    buf: Vec<u8>,
}

struct Scan {
    sets: Vec<Found>,
    /// Slots of entries that belong to no complete set.
    stray: Vec<usize>,
}

/// A writable exFAT volume. See the module documentation.
#[derive(Debug)]
pub struct ExFatRw<D> {
    fs: ExFat<D>,
    bitmap: Vec<u8>,
    bitmap_lbas: Vec<u64>,
    bitmap_dirty: BTreeSet<usize>,
    /// Free clusters in `bitmap`.
    free: u32,
    next_free: u32,
    /// A change failed part way: the volume stays dirty and takes no more.
    broken: bool,
}

fn corrupt<T>(what: &'static str) -> Result<T, Error> {
    Err(Error::Corrupt(what))
}

fn zeroed(len: usize) -> Result<Vec<u8>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::QuotaExceeded)?;
    v.resize(len, 0);
    Ok(v)
}

fn push<T>(v: &mut Vec<T>, item: T) -> Result<(), Error> {
    v.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
    v.push(item);
    Ok(())
}

fn run_total(runs: &[(u32, u32)]) -> u32 {
    runs.iter().map(|r| r.1).sum()
}

fn add_cluster(runs: &mut Runs, cluster: u32) -> Result<(), Error> {
    match runs.last_mut() {
        Some(last) if last.0 + last.1 == cluster => {
            last.1 += 1;
            Ok(())
        }
        _ => push(runs, (cluster, 1)),
    }
}

fn clusters_of(runs: &[(u32, u32)]) -> impl Iterator<Item = u32> + '_ {
    runs.iter().flat_map(|&(first, count)| first..first + count)
}

fn cluster_at(runs: &[(u32, u32)], mut index: u64) -> Option<u32> {
    for &(first, count) in runs {
        if index < u64::from(count) {
            return Some(first + index as u32);
        }
        index -= u64::from(count);
    }
    None
}

/// The first `count` clusters of `runs`, and the rest.
fn split_runs(runs: &[(u32, u32)], mut count: u32) -> Result<(Runs, Runs), Error> {
    let mut head = Vec::new();
    let mut tail = Vec::new();
    for &(first, len) in runs {
        let take = len.min(count);
        if take != 0 {
            push(&mut head, (first, take))?;
        }
        if take != len {
            push(&mut tail, (first + take, len - take))?;
        }
        count -= take;
    }
    Ok((head, tail))
}

/// Whether exFAT, and the other systems that read it, can hold `name`.
pub fn valid_write_name(name: &str) -> bool {
    let units = name.encode_utf16().count();
    units != 0
        && units <= MAX_WRITE_NAME_UNITS
        && !name.ends_with('.')
        && !name.ends_with(' ')
        && !name.chars().any(|c| {
            c.is_control() || matches!(c, '"' | '*' | '/' | ':' | '<' | '>' | '?' | '\\' | '|')
        })
}

fn components(path: &str) -> Result<Vec<&str>, Error> {
    let mut out = Vec::new();
    for part in path.split('/') {
        if !valid_write_name(part) || out.len() == MAX_DEPTH {
            return Err(Error::BadPath);
        }
        push(&mut out, part)?;
    }
    Ok(out)
}

fn stream_fields(raw: &mut [Raw], first: u32, len: u64, valid: u64, chained: bool) {
    let stream = &mut raw[1];
    let first = if len == 0 { 0 } else { first };
    stream[1] = FLAG_ALLOCATION
        | if chained || len == 0 {
            0
        } else {
            FLAG_NO_FAT_CHAIN
        };
    stream[8..16].copy_from_slice(&valid.to_le_bytes());
    stream[20..24].copy_from_slice(&first.to_le_bytes());
    stream[24..32].copy_from_slice(&len.to_le_bytes());
    seal(raw);
}

fn seal(raw: &mut [Raw]) {
    let sum = set_checksum(raw);
    raw[0][2..4].copy_from_slice(&sum.to_le_bytes());
}

impl<D: BlockDevice> ExFatRw<D> {
    /// Mounts for writing. Refuses a read-only device, a volume marked dirty
    /// or failing, two FATs, and any inconsistency a check of the whole volume
    /// finds (clusters lost to nothing are the exception: they cost only space).
    pub fn mount(device: D) -> Result<Self, Error> {
        let mut rw = Self::open(device)?;
        if rw.fs.layout.volume_flags & VOLUME_DIRTY != 0 {
            return corrupt("exFAT volume is dirty");
        }
        rw.walk(false)?;
        Ok(rw)
    }

    /// An explicit repair of what an interrupted change can leave: a dirty
    /// mark, clusters that belong to nothing, stray entries and second copies
    /// of a set. Anything else (shared or unallocated clusters, bad chains) is
    /// refused and left as it is. Never call this for a volume not yet
    /// identified as one this program may write.
    pub fn recover(device: D) -> Result<(Self, CheckReport), Error> {
        let mut rw = Self::open(device)?;
        // Everything is looked at before anything is written.
        let dirty = rw.fs.layout.volume_flags & VOLUME_DIRTY != 0;
        let report = rw.walk(false)?;
        if dirty || report.leaked_clusters != 0 || report.leftovers != 0 {
            rw.set_dirty(true)?;
            rw.walk(true)?;
            rw.flush_bitmap()?;
            rw.flush()?;
            rw.set_dirty(false)?;
            rw.fs.invalidate_caches();
        }
        Ok((rw, report))
    }

    fn open(device: D) -> Result<Self, Error> {
        let info = device.info();
        if info.read_only {
            return Err(Error::ReadOnly);
        }
        let mut fs = ExFat::mount(device)?;
        if fs.layout.fat_count != 1 {
            return Err(Error::Unsupported);
        }
        if fs.layout.volume_flags & MEDIA_FAILURE != 0 {
            return corrupt("exFAT media failure flag");
        }
        // The dirty mark is written to sector 0, so that must be the good one.
        let bytes = fs.layout.bytes;
        super::layout::verify_boot_checksum(&mut fs.device, &mut fs.stats, 0, bytes)?;
        if !fs.upcase.is_loaded() {
            return corrupt("exFAT has no up-case table");
        }
        let Some(map) = fs.bitmap else {
            return corrupt("exFAT has no allocation bitmap");
        };
        if map.data_length > MAX_BITMAP_BYTES {
            return Err(Error::Unsupported);
        }
        let layout = fs.layout;
        let sectors = map.data_length.div_ceil(bytes as u64);
        let mut rw = Self {
            fs,
            bitmap: Vec::new(),
            bitmap_lbas: Vec::new(),
            bitmap_dirty: BTreeSet::new(),
            free: 0,
            next_free: 2,
            broken: false,
        };
        let spc = u64::from(layout.sectors_per_cluster);
        let runs = rw.system_runs(map.first_cluster, sectors.div_ceil(spc) as u32)?;
        rw.bitmap_lbas
            .try_reserve_exact(sectors as usize)
            .map_err(|_| Error::QuotaExceeded)?;
        rw.bitmap = zeroed(sectors as usize * bytes)?;
        for i in 0..sectors {
            let cluster = cluster_at(&runs, i / spc).ok_or(Error::Corrupt("exFAT bitmap"))?;
            let lba = layout.cluster_lba(cluster)? + i % spc;
            rw.bitmap_lbas.push(lba);
            let at = i as usize * bytes;
            rw.fs.read_sector(lba, &mut rw.bitmap[at..at + bytes])?;
        }
        rw.recount();
        Ok(rw)
    }

    /// Gives back the device.
    pub fn into_device(self) -> D {
        self.fs.device
    }

    fn recount(&mut self) {
        self.free = 0;
        for c in 2..=self.fs.layout.last_cluster() {
            self.free += u32::from(!self.used(c));
        }
    }

    fn used(&self, cluster: u32) -> bool {
        let i = (cluster - 2) as usize;
        self.bitmap[i / 8] & (1 << (i % 8)) != 0
    }

    fn mark(&mut self, cluster: u32, used: bool) {
        if self.used(cluster) == used {
            return;
        }
        let i = (cluster - 2) as usize;
        self.bitmap[i / 8] ^= 1 << (i % 8);
        self.bitmap_dirty.insert(i / 8 / self.fs.layout.bytes);
        if used {
            self.free -= 1;
        } else {
            self.free += 1;
        }
    }

    fn flush(&mut self) -> Result<(), Error> {
        self.fs.device.flush().map_err(device_error)
    }

    fn write_sectors(&mut self, lba: u64, data: &[u8]) -> Result<(), Error> {
        let layout = self.fs.layout;
        let count = (data.len() / layout.bytes) as u64;
        if lba
            .checked_add(count)
            .is_none_or(|end| end > layout.volume_length)
        {
            return corrupt("exFAT write outside volume");
        }
        self.fs.device.write_blocks(lba, data).map_err(device_error)
    }

    fn flush_bitmap(&mut self) -> Result<(), Error> {
        let bytes = self.fs.layout.bytes;
        let mut sector = [0u8; MAX_SECTOR];
        while let Some(&i) = self.bitmap_dirty.iter().next() {
            sector[..bytes].copy_from_slice(&self.bitmap[i * bytes..(i + 1) * bytes]);
            let lba = self.bitmap_lbas[i];
            self.write_sectors(lba, &sector[..bytes])?;
            self.bitmap_dirty.remove(&i);
        }
        Ok(())
    }

    fn set_dirty(&mut self, dirty: bool) -> Result<(), Error> {
        let bytes = self.fs.layout.bytes;
        let mut boot = [0u8; MAX_SECTOR];
        counted_read(
            &mut self.fs.device,
            &mut self.fs.stats,
            0,
            &mut boot[..bytes],
        )
        .map_err(device_error)?;
        let mut flags = u16_at(&boot, 106) & !VOLUME_DIRTY;
        if dirty {
            flags |= VOLUME_DIRTY;
        }
        boot[106..108].copy_from_slice(&flags.to_le_bytes());
        let count = self.fs.layout.cluster_count;
        boot[112] = (u64::from(count - self.free) * 100 / u64::from(count)) as u8;
        self.write_sectors(0, &boot[..bytes])?;
        self.fs.layout.volume_flags = flags;
        self.flush()
    }

    /// Runs one change between the dirty marks. All that can be refused is
    /// checked by the caller first, so a failure here leaves the volume dirty.
    fn change<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R, Error>) -> Result<R, Error> {
        self.ready()?;
        self.broken = true;
        self.fs.invalidate_caches();
        self.set_dirty(true)?;
        let out = f(self)?;
        self.flush_bitmap()?;
        self.flush()?;
        self.set_dirty(false)?;
        self.fs.invalidate_caches();
        self.broken = false;
        Ok(out)
    }

    fn ready(&self) -> Result<(), Error> {
        if self.broken {
            Err(Error::Device("exFAT volume needs recovery"))
        } else {
            Ok(())
        }
    }

    // ---- clusters -----------------------------------------------------

    fn set_fat_entries(&mut self, entries: &[(u32, u32)]) -> Result<(), Error> {
        let bytes = self.fs.layout.bytes;
        let per = (bytes / 4) as u32;
        let mut sector = [0u8; MAX_SECTOR];
        let mut i = 0;
        while i < entries.len() {
            let page = entries[i].0 / per;
            if page >= self.fs.layout.fat_length {
                return corrupt("exFAT FAT entry outside FAT");
            }
            let lba = self.fs.layout.fat_start + u64::from(page);
            self.fs.read_sector(lba, &mut sector)?;
            let mut changed = false;
            while i < entries.len() && entries[i].0 / per == page {
                let at = (entries[i].0 % per) as usize * 4;
                let value = entries[i].1.to_le_bytes();
                changed |= sector[at..at + 4] != value;
                sector[at..at + 4].copy_from_slice(&value);
                i += 1;
            }
            if changed {
                self.write_sectors(lba, &sector[..bytes])?;
            }
        }
        self.fs.fat_valid = [false; FAT_CACHE_SECTORS];
        Ok(())
    }

    /// Links `runs` in the FAT and ends the chain. The first `linked`
    /// clusters are a chain already: the new part is made complete before the
    /// old tail points into it.
    fn extend_chain(&mut self, runs: &[(u32, u32)], linked: u32) -> Result<(), Error> {
        if linked != 0 && linked < run_total(runs) {
            let (_, new) = split_runs(runs, linked)?;
            self.write_chain(&new)?;
            self.flush()?;
        }
        self.write_chain(runs)
    }

    fn write_chain(&mut self, runs: &[(u32, u32)]) -> Result<(), Error> {
        let mut entries = Vec::new();
        let mut clusters = clusters_of(runs).peekable();
        while let Some(c) = clusters.next() {
            push(&mut entries, (c, clusters.peek().copied().unwrap_or(EOC)))?;
            if entries.len() == 4096 {
                self.set_fat_entries(&entries)?;
                entries.clear();
            }
        }
        self.set_fat_entries(&entries)
    }

    /// Marks `runs` free; `chained` ones also leave the FAT.
    fn release(&mut self, runs: &[(u32, u32)], chained: bool) -> Result<(), Error> {
        if chained {
            let mut entries = Vec::new();
            for c in clusters_of(runs) {
                push(&mut entries, (c, 0))?;
                if entries.len() == 4096 {
                    self.set_fat_entries(&entries)?;
                    entries.clear();
                }
            }
            self.set_fat_entries(&entries)?;
        }
        for c in clusters_of(runs) {
            self.mark(c, false);
        }
        Ok(())
    }

    /// Takes `count` clusters in memory: after `runs` if those are free, else
    /// one free run, else whatever is free. The caller has seen there are
    /// enough. Returns only the new ones; `runs` gets them appended.
    fn allocate(&mut self, runs: &mut Runs, count: u32) -> Result<Runs, Error> {
        if count > self.free {
            return Err(Error::QuotaExceeded);
        }
        let last = self.fs.layout.last_cluster();
        let mut new = Vec::new();
        let mut left = count;
        if let Some(&(first, len)) = runs.last() {
            let mut c = first + len;
            while left != 0 && c <= last && !self.used(c) {
                self.mark(c, true);
                add_cluster(&mut new, c)?;
                c += 1;
                left -= 1;
            }
        }
        if left != 0 {
            // A single run that holds all that is left.
            let mut start = 0;
            let mut len = 0;
            for c in 2..=last {
                if self.used(c) {
                    len = 0;
                    continue;
                }
                if len == 0 {
                    start = c;
                }
                len += 1;
                if len == left {
                    for c in start..=c {
                        self.mark(c, true);
                        add_cluster(&mut new, c)?;
                    }
                    left = 0;
                    break;
                }
            }
        }
        let mut c = self.next_free.clamp(2, last);
        while left != 0 {
            if !self.used(c) {
                self.mark(c, true);
                add_cluster(&mut new, c)?;
                left -= 1;
            }
            c = if c == last { 2 } else { c + 1 };
        }
        self.next_free = c;
        for &(first, len) in &new {
            for c in first..first + len {
                add_cluster(runs, c)?;
            }
        }
        Ok(new)
    }

    /// The runs of a stream of `count` clusters.
    fn stream_runs(&mut self, first: u32, count: u32, chained: bool) -> Result<Runs, Error> {
        let mut runs = Vec::new();
        if count == 0 {
            return Ok(runs);
        }
        let layout = self.fs.layout;
        layout.check_cluster(first)?;
        if !chained {
            if u64::from(first) + u64::from(count) - 1 > u64::from(layout.last_cluster()) {
                return corrupt("exFAT contiguous run out of range");
            }
            push(&mut runs, (first, count))?;
            return Ok(runs);
        }
        let mut c = first;
        for i in 0..count {
            add_cluster(&mut runs, c)?;
            if i + 1 != count {
                c = self
                    .fs
                    .next_cluster(c)?
                    .ok_or(Error::Corrupt("exFAT FAT chain shorter than stream"))?;
            }
        }
        Ok(runs)
    }

    /// The bitmap and the up-case table: chained, or contiguous with no FAT.
    fn system_runs(&mut self, first: u32, count: u32) -> Result<Runs, Error> {
        let chained = self.fs.fat_entry(first)? != 0;
        self.stream_runs(first, count, chained)
    }

    fn root_runs(&mut self) -> Result<Runs, Error> {
        let mut c = self.fs.layout.root_cluster;
        self.fs.chain_len(c)?;
        let mut runs = Vec::new();
        loop {
            add_cluster(&mut runs, c)?;
            match self.fs.next_cluster(c)? {
                Some(next) => c = next,
                None => return Ok(runs),
            }
        }
    }

    // ---- file data ----------------------------------------------------

    /// Writes `data` (or, for `None`, `len` zeros) at byte `offset` of the
    /// stream in `runs`.
    fn write_data(
        &mut self,
        runs: &[(u32, u32)],
        mut offset: u64,
        data: Option<&[u8]>,
        len: u64,
    ) -> Result<(), Error> {
        let layout = self.fs.layout;
        let bytes = layout.bytes;
        let spc = u64::from(layout.sectors_per_cluster);
        let mut scratch = zeroed(CHUNK)?;
        let mut done = 0u64;
        while done < len {
            let sector = offset / bytes as u64;
            let within = (offset % bytes as u64) as usize;
            let cluster =
                cluster_at(runs, sector / spc).ok_or(Error::Corrupt("exFAT write past chain"))?;
            let lba = layout.cluster_lba(cluster)? + sector % spc;
            // Sectors that follow on the disk as they do in the file.
            let mut run = spc - sector % spc;
            let mut c = sector / spc;
            while run * (bytes as u64) < CHUNK as u64
                && cluster_at(runs, c + 1) == cluster_at(runs, c).map(|x| x + 1)
            {
                run += spc;
                c += 1;
            }
            let left = len - done;
            let n = if within != 0 || left < bytes as u64 {
                let n = left.min((bytes - within) as u64) as usize;
                self.fs.read_sector(lba, &mut scratch)?;
                match data {
                    Some(d) => {
                        scratch[within..within + n].copy_from_slice(&d[done as usize..][..n])
                    }
                    None => scratch[within..within + n].fill(0),
                }
                self.write_sectors(lba, &scratch[..bytes])?;
                n
            } else {
                let n = (left / bytes as u64).min(run).min((CHUNK / bytes) as u64) as usize * bytes;
                match data {
                    Some(d) => scratch[..n].copy_from_slice(&d[done as usize..][..n]),
                    None => scratch[..n].fill(0),
                }
                self.write_sectors(lba, &scratch[..n])?;
                n
            };
            done += n as u64;
            offset += n as u64;
        }
        Ok(())
    }

    // ---- directories and entry sets -----------------------------------

    fn load(&mut self, owner: Option<Found>) -> Result<Dir, Error> {
        let layout = self.fs.layout;
        let cluster = layout.cluster_bytes() as u64;
        let (runs, chained) = match &owner {
            None => (self.root_runs()?, true),
            Some(found) => {
                let e = &found.entry;
                if !e.data_length.is_multiple_of(cluster) || e.data_length > MAX_DIR_BYTES {
                    return corrupt("exFAT directory length");
                }
                let chained = !e.no_fat_chain;
                let count = (e.data_length / cluster) as u32;
                (self.stream_runs(e.first_cluster, count, chained)?, chained)
            }
        };
        let size = u64::from(run_total(&runs)) * cluster;
        if size > MAX_DIR_BYTES {
            return corrupt("exFAT directory entry limit");
        }
        let mut buf = zeroed(size as usize)?;
        let mut at = 0;
        for c in clusters_of(&runs) {
            let lba = layout.cluster_lba(c)?;
            for s in 0..u64::from(layout.sectors_per_cluster) {
                self.fs
                    .read_sector(lba + s, &mut buf[at..at + layout.bytes])?;
                at += layout.bytes;
            }
        }
        Ok(Dir {
            owner,
            runs,
            chained,
            buf,
        })
    }

    fn address(&self, dir: &Dir, slot: usize) -> Result<(u64, usize), Error> {
        let layout = self.fs.layout;
        let byte = slot * ENTRY_BYTES;
        let cluster = cluster_at(&dir.runs, (byte / layout.cluster_bytes()) as u64)
            .ok_or(Error::Corrupt("exFAT directory slot"))?;
        let lba =
            layout.cluster_lba(cluster)? + (byte % layout.cluster_bytes() / layout.bytes) as u64;
        Ok((lba, byte % layout.bytes))
    }

    /// Every complete set of `dir`, and the entries that are part of none.
    fn scan(&mut self, dir: &Dir) -> Result<Scan, Error> {
        let dirty = self.fs.layout.volume_flags & VOLUME_DIRTY != 0;
        let slots = dir.buf.len() / ENTRY_BYTES;
        let raw_at = |i: usize| -> Raw {
            let mut raw = [0; ENTRY_BYTES];
            raw.copy_from_slice(&dir.buf[i * ENTRY_BYTES..(i + 1) * ENTRY_BYTES]);
            raw
        };
        let mut scan = Scan {
            sets: Vec::new(),
            stray: Vec::new(),
        };
        let mut i = 0;
        while i < slots {
            let raw = raw_at(i);
            if raw[0] == 0 {
                break;
            }
            if raw[0] != 0x85 {
                if raw[0] & 0xC0 == 0xC0 {
                    if !dirty {
                        return corrupt("exFAT secondary without primary");
                    }
                    push(&mut scan.stray, i)?;
                }
                i += 1;
                continue;
            }
            let count = 1 + raw[1] as usize;
            let mut set = Vec::new();
            while set.len() < count && i + set.len() < slots {
                let next = raw_at(i + set.len());
                if !set.is_empty() && next[0] & 0xC0 != 0xC0 {
                    break;
                }
                push(&mut set, next)?;
            }
            let complete = set.len() == count;
            match complete.then(|| dir::finalize_set(&mut self.fs, &set)) {
                Some(Ok(entry)) => {
                    let mut at = Vec::new();
                    for slot in i..i + count {
                        let a = self.address(dir, slot)?;
                        push(&mut at, a)?;
                    }
                    i += count;
                    push(
                        &mut scan.sets,
                        Found {
                            at,
                            raw: set,
                            entry,
                        },
                    )?;
                }
                Some(Err(e)) => return Err(e),
                None => {
                    if !dirty {
                        return corrupt("exFAT truncated entry set");
                    }
                    push(&mut scan.stray, i)?;
                    i += 1;
                }
            }
        }
        Ok(scan)
    }

    fn find(&mut self, dir: &Dir, name: &str) -> Result<Option<Found>, Error> {
        let mut units = Vec::new();
        for u in name.encode_utf16() {
            push(&mut units, u)?;
        }
        let upcase = self.fs.upcase.clone_table()?;
        Ok(self
            .scan(dir)?
            .sets
            .into_iter()
            .find(|f| upcase.eq_ignore_case(&f.entry.utf16, &units)))
    }

    /// The directories from the root down to `parts`.
    fn open_dirs(&mut self, parts: &[&str]) -> Result<Vec<Dir>, Error> {
        let mut stack = Vec::new();
        let root = self.load(None)?;
        push(&mut stack, root)?;
        for part in parts {
            let dir = &stack[stack.len() - 1];
            let found = self
                .find(dir, part)?
                .filter(|f| f.entry.is_dir)
                .ok_or(Error::NotFound)?;
            let next = self.load(Some(found))?;
            push(&mut stack, next)?;
        }
        Ok(stack)
    }

    /// Writes entries to their places; those in one sector go in one write,
    /// and the sector of the first entry goes first.
    fn put(&mut self, at: &[(u64, usize)], raw: &[Raw]) -> Result<(), Error> {
        let bytes = self.fs.layout.bytes;
        let mut sector = [0u8; MAX_SECTOR];
        let mut i = 0;
        while i < at.len() {
            let lba = at[i].0;
            self.fs.read_sector(lba, &mut sector)?;
            while i < at.len() && at[i].0 == lba {
                sector[at[i].1..at[i].1 + ENTRY_BYTES].copy_from_slice(&raw[i]);
                i += 1;
            }
            self.write_sectors(lba, &sector[..bytes])?;
        }
        Ok(())
    }

    /// Marks a set not in use: its primary goes first.
    fn erase(&mut self, at: &[(u64, usize)], raw: &[Raw]) -> Result<(), Error> {
        let mut gone = Vec::new();
        for r in raw {
            let mut r = *r;
            r[0] &= 0x7F;
            push(&mut gone, r)?;
        }
        // The primary's sector is on the device before the others go.
        let lead = at.iter().take_while(|a| a.0 == at[0].0).count();
        self.put(&at[..lead], &gone[..lead])?;
        self.flush()?;
        if lead < at.len() {
            self.put(&at[lead..], &gone[lead..])?;
            self.flush()?;
        }
        Ok(())
    }

    /// Where `count` entries fit in one sector of the loaded directory.
    fn room(&self, dir: &Dir, count: usize) -> Option<usize> {
        let per = self.fs.layout.bytes / ENTRY_BYTES;
        let slots = dir.buf.len() / ENTRY_BYTES;
        let mut free = 0;
        let mut ended = false;
        for i in 0..slots {
            if i % per == 0 {
                free = 0;
            }
            let kind = dir.buf[i * ENTRY_BYTES];
            ended |= kind == 0;
            if ended || kind & 0x80 == 0 {
                free += 1;
                if free == count {
                    return Some(i + 1 - count);
                }
            } else {
                free = 0;
            }
        }
        None
    }

    /// Clusters that adding a set of `count` entries to `stack[depth]` may
    /// take: its own growth, and that of parents whose sets must move.
    fn growth(&self, stack: &[Dir], depth: usize, count: usize) -> Result<u32, Error> {
        let dir = &stack[depth];
        // A set of another system's long name, longer than a sector.
        if count > self.fs.layout.bytes / ENTRY_BYTES {
            return Err(Error::Unsupported);
        }
        if self.room(dir, count).is_some() {
            return Ok(0);
        }
        if (dir.buf.len() + self.fs.layout.cluster_bytes()) as u64 > MAX_DIR_BYTES {
            return Err(Error::QuotaExceeded);
        }
        match &dir.owner {
            Some(owner) if !single_sector(&owner.at) => {
                Ok(1 + self.growth(stack, depth - 1, owner.raw.len())?)
            }
            _ => Ok(1),
        }
    }

    /// Adds a cluster to `stack[depth]`.
    fn grow(&mut self, stack: &mut [Dir], depth: usize) -> Result<(), Error> {
        let layout = self.fs.layout;
        let mut runs = stack[depth].runs.clone();
        let new = self.allocate(&mut runs, 1)?;
        let chained = stack[depth].chained || runs.len() > 1;
        let zeros = zeroed(layout.bytes)?;
        let lba = layout.cluster_lba(new[0].0)?;
        for s in 0..u64::from(layout.sectors_per_cluster) {
            self.write_sectors(lba + s, &zeros)?;
        }
        self.flush_bitmap()?;
        if chained {
            let linked = if stack[depth].chained {
                run_total(&stack[depth].runs)
            } else {
                0
            };
            self.extend_chain(&runs, linked)?;
        }
        self.flush()?;
        let size = u64::from(run_total(&runs)) * layout.cluster_bytes() as u64;
        if let Some(owner) = stack[depth].owner.clone() {
            let mut raw = owner.raw.clone();
            stream_fields(&mut raw, runs[0].0, size, size, chained);
            let moved = self.replace_set(stack, depth - 1, &owner, raw)?;
            stack[depth].owner = Some(moved);
        }
        let dir = &mut stack[depth];
        dir.buf
            .try_reserve_exact(layout.cluster_bytes())
            .map_err(|_| Error::QuotaExceeded)?;
        dir.buf.resize(size as usize, 0);
        dir.runs = runs;
        dir.chained = chained;
        Ok(())
    }

    /// Writes `raw` as a new set of `stack[depth]`.
    fn add_set(&mut self, stack: &mut [Dir], depth: usize, raw: Vec<Raw>) -> Result<Found, Error> {
        let slot = loop {
            match self.room(&stack[depth], raw.len()) {
                Some(slot) => break slot,
                None => self.grow(stack, depth)?,
            }
        };
        // Zeros before the set would end the directory in front of it.
        let dir = &stack[depth];
        let gap: Vec<usize> = (0..slot)
            .filter(|i| dir.buf[i * ENTRY_BYTES] == 0)
            .collect();
        if !gap.is_empty() {
            let mut at = Vec::new();
            let mut fill = Vec::new();
            for &i in &gap {
                let a = self.address(&stack[depth], i)?;
                push(&mut at, a)?;
                let mut r = [0; ENTRY_BYTES];
                r[0] = 0x05;
                push(&mut fill, r)?;
                stack[depth].buf[i * ENTRY_BYTES] = 0x05;
            }
            self.put(&at, &fill)?;
            self.flush()?;
        }
        let mut at = Vec::new();
        for i in slot..slot + raw.len() {
            let a = self.address(&stack[depth], i)?;
            push(&mut at, a)?;
        }
        self.put(&at, &raw)?;
        self.flush()?;
        for (i, r) in raw.iter().enumerate() {
            stack[depth].buf[(slot + i) * ENTRY_BYTES..(slot + i + 1) * ENTRY_BYTES]
                .copy_from_slice(r);
        }
        let entry = dir::finalize_set(&mut self.fs, &raw)?;
        Ok(Found { at, raw, entry })
    }

    /// Changes a set of `stack[depth]`: in one write if it is in one sector,
    /// else the new one first and then the old one goes.
    fn replace_set(
        &mut self,
        stack: &mut [Dir],
        depth: usize,
        old: &Found,
        raw: Vec<Raw>,
    ) -> Result<Found, Error> {
        if !single_sector(&old.at) {
            let new = self.add_set(stack, depth, raw)?;
            self.erase(&old.at, &old.raw)?;
            self.forget(&mut stack[depth], old)?;
            return Ok(new);
        }
        self.put(&old.at, &raw)?;
        self.flush()?;
        self.patch(&mut stack[depth], &old.at, &raw)?;
        let entry = dir::finalize_set(&mut self.fs, &raw)?;
        Ok(Found {
            at: old.at.clone(),
            raw,
            entry,
        })
    }

    fn patch(&mut self, dir: &mut Dir, at: &[(u64, usize)], raw: &[Raw]) -> Result<(), Error> {
        for slot in 0..dir.buf.len() / ENTRY_BYTES {
            let a = self.address(dir, slot)?;
            if let Some(i) = at.iter().position(|&x| x == a) {
                dir.buf[slot * ENTRY_BYTES..(slot + 1) * ENTRY_BYTES].copy_from_slice(&raw[i]);
            }
        }
        Ok(())
    }

    /// Brings the loaded directory up to date after [`Self::erase`].
    fn forget(&mut self, dir: &mut Dir, old: &Found) -> Result<(), Error> {
        let mut gone = old.raw.clone();
        gone.iter_mut().for_each(|r| r[0] &= 0x7F);
        self.patch(dir, &old.at, &gone)
    }

    fn new_set(&mut self, name: &str, attributes: u16) -> Result<Vec<Raw>, Error> {
        let mut units = Vec::new();
        for u in name.encode_utf16() {
            push(&mut units, u)?;
        }
        let names = units.len().div_ceil(15);
        let mut raw = Vec::new();
        for _ in 0..2 + names {
            push(&mut raw, [0u8; ENTRY_BYTES])?;
        }
        raw[0][0] = 0x85;
        raw[0][1] = 1 + names as u8;
        raw[0][4..6].copy_from_slice(&attributes.to_le_bytes());
        for at in [8, 12, 16] {
            raw[0][at..at + 4].copy_from_slice(&EPOCH.to_le_bytes());
        }
        raw[1][0] = 0xC0;
        raw[1][1] = FLAG_ALLOCATION;
        raw[1][3] = units.len() as u8;
        let hash = self.fs.upcase.name_hash(&units);
        raw[1][4..6].copy_from_slice(&hash.to_le_bytes());
        for (i, chunk) in units.chunks(15).enumerate() {
            raw[2 + i][0] = 0xC1;
            for (j, u) in chunk.iter().enumerate() {
                raw[2 + i][2 + j * 2..4 + j * 2].copy_from_slice(&u.to_le_bytes());
            }
        }
        seal(&mut raw);
        Ok(raw)
    }

    fn runs_of(&mut self, entry: &FileEntry) -> Result<Runs, Error> {
        let cluster = self.fs.layout.cluster_bytes() as u64;
        let count = entry.data_length.div_ceil(cluster);
        if count > u64::from(self.fs.layout.cluster_count) {
            return corrupt("exFAT data length past cluster heap");
        }
        self.stream_runs(entry.first_cluster, count as u32, !entry.no_fat_chain)
    }

    fn clusters_for(&self, len: u64) -> Result<u32, Error> {
        u32::try_from(len.div_ceil(self.fs.layout.cluster_bytes() as u64))
            .map_err(|_| Error::QuotaExceeded)
    }

    /// The open parent of `path`, its name, and what is there now.
    fn target<'p>(&mut self, path: &'p str) -> Result<(Vec<Dir>, &'p str, Option<Found>), Error> {
        self.ready()?;
        let parts = components(path)?;
        let (name, parents) = parts.split_last().ok_or(Error::BadPath)?;
        let stack = self.open_dirs(parents)?;
        let found = self.find(&stack[stack.len() - 1], name)?;
        Ok((stack, name, found))
    }

    fn writable_file(found: Option<Found>) -> Result<Found, Error> {
        let found = found.ok_or(Error::NotFound)?;
        if found.entry.is_dir {
            return Err(Error::NotFound);
        }
        if u16_at(&found.raw[0], 4) & ATTR_READ_ONLY != 0 {
            return Err(Error::ReadOnly);
        }
        Ok(found)
    }

    // ---- operations ---------------------------------------------------

    /// Puts a file of `size` bytes at `path`, replacing one that is there.
    /// `fill` is given the file piece by piece; if it fails, nothing changed.
    /// The file appears, or changes, only when all of it is on the device.
    pub fn write_from(
        &mut self,
        path: &str,
        size: u64,
        mut fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (mut stack, name, found) = self.target(path)?;
        let depth = stack.len() - 1;
        let old = match found {
            Some(f) => Some(Self::writable_file(Some(f))?),
            None => None,
        };
        let (old_runs, set) = match &old {
            Some(f) => (self.runs_of(&f.entry)?, f.raw.clone()),
            None => (Vec::new(), self.new_set(name, ATTR_ARCHIVE)?),
        };
        let need = self.clusters_for(size)?;
        let extra = match &old {
            Some(f) if single_sector(&f.at) => 0,
            _ => self.growth(&stack, depth, set.len())?,
        };
        if u64::from(need) + u64::from(extra) > u64::from(self.free) {
            return Err(Error::QuotaExceeded);
        }
        let mut chunk = zeroed(CHUNK)?;
        let mut failed = None;
        self.change(|fs| {
            let mut runs = Vec::new();
            fs.allocate(&mut runs, need)?;
            let mut done = 0u64;
            while done < size {
                let n = (size - done).min(CHUNK as u64) as usize;
                if let Err(e) = fill(&mut chunk[..n]) {
                    failed = Some(e);
                    return fs.release(&runs, false);
                }
                fs.write_data(&runs, done, Some(&chunk[..n]), n as u64)?;
                done += n as u64;
            }
            let chained = runs.len() > 1;
            fs.flush_bitmap()?;
            if chained {
                fs.write_chain(&runs)?;
            }
            fs.flush()?;
            let mut raw = set;
            let first = runs.first().map_or(0, |r| r.0);
            stream_fields(&mut raw, first, size, size, chained);
            match &old {
                Some(f) => {
                    fs.replace_set(&mut stack, depth, f, raw)?;
                    fs.release(&old_runs, !f.entry.no_fat_chain)
                }
                None => fs.add_set(&mut stack, depth, raw).map(drop),
            }
        })?;
        failed.map_or(Ok(()), Err)
    }

    /// Creates an empty file; a name already taken is [`Error::BadPath`].
    pub fn create(&mut self, path: &str) -> Result<(), Error> {
        if self.target(path)?.2.is_some() {
            return Err(Error::BadPath);
        }
        self.write_from(path, 0, |_| Ok(()))
    }

    /// Writes into a file, growing it as needed; a gap reads as zeros. Bytes
    /// overwritten in place are not protected against a power cut.
    pub fn write_at(&mut self, path: &str, offset: u64, data: &[u8]) -> Result<(), Error> {
        let (mut stack, _, found) = self.target(path)?;
        let file = Self::writable_file(found)?;
        if data.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(Error::QuotaExceeded)?;
        self.resize(
            &mut stack,
            &file,
            end.max(file.entry.data_length),
            |fs, runs| {
                let valid = file.entry.valid_data_length;
                if offset > valid {
                    fs.write_data(runs, valid, None, offset - valid)?;
                }
                fs.write_data(runs, offset, Some(data), data.len() as u64)?;
                Ok(valid.max(end))
            },
        )
    }

    /// Makes a file `len` bytes long: cut, or grown with bytes that read as
    /// zeros (only the space is taken, nothing is written).
    pub fn truncate(&mut self, path: &str, len: u64) -> Result<(), Error> {
        let (mut stack, _, found) = self.target(path)?;
        let file = Self::writable_file(found)?;
        if len == file.entry.data_length {
            return Ok(());
        }
        let valid = file.entry.valid_data_length.min(len);
        self.resize(&mut stack, &file, len, |_, _| Ok(valid))
    }

    /// Gives `file` the length `len`; `data` writes into its clusters and
    /// answers how far they are now valid.
    fn resize(
        &mut self,
        stack: &mut [Dir],
        file: &Found,
        len: u64,
        data: impl FnOnce(&mut Self, &[(u32, u32)]) -> Result<u64, Error>,
    ) -> Result<(), Error> {
        let depth = stack.len() - 1;
        let old = self.runs_of(&file.entry)?;
        let have = run_total(&old);
        let need = self.clusters_for(len)?;
        let extra = if single_sector(&file.at) {
            0
        } else {
            self.growth(stack, depth, file.raw.len())?
        };
        let more = need.saturating_sub(have);
        if u64::from(more) + u64::from(extra) > u64::from(self.free) {
            return Err(Error::QuotaExceeded);
        }
        let was_chained = !file.entry.no_fat_chain && have != 0;
        self.change(|fs| {
            let (runs, cut) = if need >= have {
                let mut runs = old.clone();
                fs.allocate(&mut runs, more)?;
                (runs, Vec::new())
            } else {
                split_runs(&old, need)?
            };
            let chained = was_chained || runs.len() > 1;
            let valid = data(fs, &runs)?;
            fs.flush_bitmap()?;
            if chained && need > have {
                fs.extend_chain(&runs, if was_chained { have } else { 0 })?;
            }
            fs.flush()?;
            let mut raw = file.raw.clone();
            let first = runs.first().map_or(0, |r| r.0);
            stream_fields(&mut raw, first, len, valid, chained);
            fs.replace_set(stack, depth, file, raw)?;
            if !cut.is_empty() {
                if chained {
                    fs.write_chain(&runs)?;
                    fs.flush()?;
                }
                fs.release(&cut, was_chained)?;
            }
            Ok(())
        })
    }

    /// Creates one directory; its parent must be there.
    pub fn create_dir(&mut self, path: &str) -> Result<(), Error> {
        let (mut stack, name, found) = self.target(path)?;
        if found.is_some() {
            return Err(Error::BadPath);
        }
        let depth = stack.len() - 1;
        let mut set = self.new_set(name, ATTR_DIRECTORY)?;
        if 1 + u64::from(self.growth(&stack, depth, set.len())?) > u64::from(self.free) {
            return Err(Error::QuotaExceeded);
        }
        self.change(|fs| {
            let layout = fs.fs.layout;
            let mut runs = Vec::new();
            fs.allocate(&mut runs, 1)?;
            let zeros = zeroed(layout.bytes)?;
            let lba = layout.cluster_lba(runs[0].0)?;
            for s in 0..u64::from(layout.sectors_per_cluster) {
                fs.write_sectors(lba + s, &zeros)?;
            }
            fs.flush_bitmap()?;
            fs.flush()?;
            let size = layout.cluster_bytes() as u64;
            stream_fields(&mut set, runs[0].0, size, size, false);
            fs.add_set(&mut stack, depth, set).map(drop)
        })
    }

    fn delete(&mut self, path: &str, directory: bool) -> Result<(), Error> {
        let (mut stack, _, found) = self.target(path)?;
        let found = found.ok_or(Error::NotFound)?;
        if found.entry.is_dir != directory {
            return Err(Error::NotFound);
        }
        if u16_at(&found.raw[0], 4) & ATTR_READ_ONLY != 0 {
            return Err(Error::ReadOnly);
        }
        if directory {
            let inside = self.load(Some(found.clone()))?;
            if !self.scan(&inside)?.sets.is_empty() {
                return Err(Error::BadPath);
            }
        }
        let runs = self.runs_of(&found.entry)?;
        let depth = stack.len() - 1;
        self.change(|fs| {
            fs.erase(&found.at, &found.raw)?;
            fs.forget(&mut stack[depth], &found)?;
            fs.release(&runs, !found.entry.no_fat_chain)
        })
    }

    /// Removes an empty directory.
    pub fn remove_dir(&mut self, path: &str) -> Result<(), Error> {
        self.delete(path, true)
    }

    /// Renames or moves a file or directory to a name not yet taken. Atomic
    /// only if old and new entries share a sector: a power cut can otherwise
    /// leave both names, and [`Self::recover`] then keeps one.
    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), Error> {
        let (mut old_stack, old_name, found) = self.target(from)?;
        let found = found.ok_or(Error::NotFound)?;
        if u16_at(&found.raw[0], 4) & ATTR_READ_ONLY != 0 {
            return Err(Error::ReadOnly);
        }
        let from_parts = components(from)?;
        let to_parts = components(to)?;
        let upcase = self.fs.upcase.clone_table()?;
        let same = |a: &str, b: &str| {
            a.encode_utf16()
                .map(|u| upcase.map(u))
                .eq(b.encode_utf16().map(|u| upcase.map(u)))
        };
        if found.entry.is_dir
            && to_parts.len() > from_parts.len()
            && from_parts.iter().zip(&to_parts).all(|(a, b)| same(a, b))
        {
            return Err(Error::BadPath);
        }
        let (name, parents) = to_parts.split_last().ok_or(Error::BadPath)?;
        let same_dir = parents.len() + 1 == from_parts.len()
            && parents.iter().zip(&from_parts).all(|(a, b)| same(a, b));
        let mut new_stack = self.open_dirs(parents)?;
        let depth = new_stack.len() - 1;
        // Its own name in another case is free to take.
        if !(same_dir && same(name, old_name)) && self.find(&new_stack[depth], name)?.is_some() {
            return Err(Error::BadPath);
        }
        let mut raw = self.new_set(name, u16_at(&found.raw[0], 4))?;
        raw[0][4..ENTRY_BYTES].copy_from_slice(&found.raw[0][4..ENTRY_BYTES]);
        raw[1][1] = found.raw[1][1];
        raw[1][8..16].copy_from_slice(&found.raw[1][8..16]);
        raw[1][20..32].copy_from_slice(&found.raw[1][20..32]);
        seal(&mut raw);
        if u64::from(self.growth(&new_stack, depth, raw.len())?) > u64::from(self.free) {
            return Err(Error::QuotaExceeded);
        }
        let old_depth = old_stack.len() - 1;
        self.change(|fs| {
            // Same length and place: one write renames.
            if same_dir && raw.len() == found.raw.len() && single_sector(&found.at) {
                fs.put(&found.at, &raw)?;
                return fs.flush();
            }
            if same_dir {
                fs.add_set(&mut old_stack, old_depth, raw)?;
            } else {
                fs.add_set(&mut new_stack, depth, raw)?;
            }
            fs.erase(&found.at, &found.raw)
        })
    }

    /// Creates a directory and its missing parents, names of any script.
    pub fn create_path(&mut self, path: &str) -> Result<(), Error> {
        let parts = components(path)?;
        let mut so_far = alloc::string::String::new();
        for part in parts {
            if !so_far.is_empty() {
                so_far.push('/');
            }
            so_far.push_str(part);
            match self.target(&so_far)?.2 {
                Some(f) if f.entry.is_dir => {}
                Some(_) => return Err(Error::BadPath),
                None => self.create_dir(&so_far)?,
            }
        }
        Ok(())
    }

    /// Removes a file.
    pub fn remove_file(&mut self, path: &str) -> Result<(), Error> {
        self.delete(path, false)
    }

    /// Reads from a file of any name.
    pub fn read_path_at(
        &mut self,
        path: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, Error> {
        let found = self.target(path)?.2;
        let entry = found
            .map(|f| f.entry)
            .filter(|e| !e.is_dir)
            .ok_or(Error::NotFound)?;
        self.fs.read_entry_at(&entry, offset, buf)
    }

    // ---- the check of the whole volume --------------------------------

    /// Takes `runs` for the check; false if one of them was taken already.
    fn claim(seen: &mut [u8], runs: &[(u32, u32)]) -> bool {
        let mut fresh = true;
        for c in clusters_of(runs) {
            let i = (c - 2) as usize;
            fresh &= seen[i / 8] & (1 << (i % 8)) == 0;
            seen[i / 8] |= 1 << (i % 8);
        }
        fresh
    }

    /// Looks at every directory and chain. With `repair`, removes leftovers,
    /// ends chains at their length and frees clusters that belong to nothing.
    fn walk(&mut self, repair: bool) -> Result<CheckReport, Error> {
        let dirty = self.fs.layout.volume_flags & VOLUME_DIRTY != 0;
        let layout = self.fs.layout;
        let cluster = layout.cluster_bytes() as u64;
        let mut report = CheckReport::default();
        let mut seen = zeroed(self.bitmap.len())?;
        // The system files of the root.
        let root = self.load(None)?;
        if !Self::claim(&mut seen, &root.runs) {
            return corrupt("exFAT root chain");
        }
        for raw in root.buf.chunks_exact(ENTRY_BYTES) {
            if raw[0] == 0 {
                break;
            }
            if matches!(raw[0], 0x81 | 0x82) {
                let count = u64_at(raw, 24).div_ceil(cluster);
                if count > u64::from(layout.cluster_count) {
                    return corrupt("exFAT system file length");
                }
                let runs = self.system_runs(u32_at(raw, 20), count as u32)?;
                if !Self::claim(&mut seen, &runs) {
                    return corrupt("exFAT system files share clusters");
                }
            }
        }
        let mut starts = BTreeSet::new();
        let mut pending: Vec<Dir> = Vec::new();
        push(&mut pending, root)?;
        let mut sets = 0u32;
        let upcase = self.fs.upcase.clone_table()?;
        while let Some(mut dir) = pending.pop() {
            report.directories += 1;
            let scan = self.scan(&dir)?;
            for &slot in &scan.stray {
                report.leftovers += 1;
                if repair {
                    let at = [self.address(&dir, slot)?];
                    let mut raw = [0; ENTRY_BYTES];
                    raw.copy_from_slice(&dir.buf[slot * ENTRY_BYTES..(slot + 1) * ENTRY_BYTES]);
                    self.erase(&at, &[raw])?;
                    dir.buf[slot * ENTRY_BYTES] &= 0x7F;
                }
            }
            let mut names = BTreeSet::new();
            for found in scan.sets {
                sets += 1;
                if sets > MAX_CHECK_SETS {
                    return Err(Error::Unsupported);
                }
                let e = found.entry.clone();
                let folded: Vec<u16> = e.utf16.iter().map(|&u| upcase.map(u)).collect();
                // A cut during a rename or a move of a set leaves two sets of
                // the same name, or of the same clusters. The second goes.
                let twin_name = !names.insert(folded);
                let twin_data = e.first_cluster != 0 && !starts.insert((e.first_cluster, e.is_dir));
                if twin_name || twin_data {
                    if !dirty {
                        return corrupt("exFAT two entries for one file");
                    }
                    report.leftovers += 1;
                    if repair {
                        self.erase(&found.at, &found.raw)?;
                    }
                    continue;
                }
                if e.data_length == 0 && e.first_cluster != 0 {
                    return corrupt("exFAT empty stream with a cluster");
                }
                let runs = self.runs_of(&e)?;
                if !Self::claim(&mut seen, &runs) {
                    return corrupt("exFAT clusters shared between files");
                }
                if !e.no_fat_chain && !runs.is_empty() {
                    let &(first, count) = &runs[runs.len() - 1];
                    let tail = first + count - 1;
                    let next = self.fs.fat_entry(tail)?;
                    if next < FAT_EOC_MIN {
                        // A chain longer than the file: only after a cut.
                        if !dirty {
                            return corrupt("exFAT chain past the file");
                        }
                        if repair {
                            self.set_fat_entries(&[(tail, EOC)])?;
                            self.flush()?;
                        }
                    }
                }
                if e.is_dir {
                    let next = self.load(Some(found))?;
                    push(&mut pending, next)?;
                } else {
                    report.files += 1;
                }
            }
        }
        for c in 2..=layout.last_cluster() {
            let i = (c - 2) as usize;
            let reached = seen[i / 8] & (1 << (i % 8)) != 0;
            if reached && !self.used(c) {
                return corrupt("exFAT file in free clusters");
            }
            if !reached && self.used(c) && self.fs.fat_entry(c)? != FAT_BAD_CLUSTER {
                report.leaked_clusters += 1;
                if repair {
                    self.set_fat_entries(&[(c, 0)])?;
                    self.mark(c, false);
                }
            }
        }
        Ok(report)
    }

    /// Checks the volume now.
    pub fn check(&mut self) -> Result<CheckReport, Error> {
        self.walk(false)
    }
}

fn single_sector(at: &[(u64, usize)]) -> bool {
    at.first()
        .is_some_and(|first| at.iter().all(|a| a.0 == first.0))
}

impl<D: BlockDevice> FileStore for ExFatRw<D> {
    fn info(&mut self) -> StoreInfo {
        let cluster = self.fs.layout.cluster_bytes() as u64;
        StoreInfo {
            total_bytes: Some(u64::from(self.fs.layout.cluster_count).saturating_mul(cluster)),
            free_bytes: Some(u64::from(self.free).saturating_mul(cluster)),
            read_only: self.broken,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, Error> {
        self.fs.list(dir)
    }

    fn size(&mut self, path: &str) -> Result<u64, Error> {
        self.fs.size(path)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
        self.fs.read_at(path, offset, buf)
    }

    fn write_atomic(&mut self, path: &str, mut data: &[u8]) -> Result<(), Error> {
        storage_api::validate_path(path)?;
        self.write_from(path, data.len() as u64, |out| {
            let (chunk, rest) = data.split_at(out.len());
            out.copy_from_slice(chunk);
            data = rest;
            Ok(())
        })
    }

    fn remove(&mut self, path: &str) -> Result<(), Error> {
        storage_api::validate_path(path)?;
        self.remove_file(path)
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), Error> {
        storage_api::validate_path(dir)?;
        self.create_path(dir)
    }

    fn io_stats(&self) -> Option<IoStats> {
        Some(self.fs.stats)
    }

    fn refresh(&mut self) -> Result<(), Error> {
        self.fs.invalidate_caches();
        Ok(())
    }
}
