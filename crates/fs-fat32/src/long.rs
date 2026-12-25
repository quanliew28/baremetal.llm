//! The volume as a computer sees it: every long name, directories, renames
//! and files written in pieces.
//!
//! Beside [`storage_api::FileStore`], which keeps its own narrow names and
//! errors. Paths are `a/b`, `""` is the root.
//!
//! Every change is made between the dirty and the clean mark. A file that is
//! being written has clusters that no entry points to, so the volume stays
//! dirty while there is one, and recovery leaves its chain alone.

use super::dir::{short_alias_of, Entry, Slot, MOVED};
use super::fat::EOC;
use super::{device_error, Error, Fat32, MAX_REQUEST_BYTES};
use alloc::string::String;
use alloc::vec::Vec;
use block_device::BlockDevice;
use storage_api::DirEntry;

/// The longest name, in UTF-16 units.
pub const MAX_NAME_UNITS: usize = 255;
const MAX_FILE: u64 = u32::MAX as u64;

/// Why a request was not done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LongError {
    BadPath,
    NotFound,
    NoParent,
    Exists,
    NotEmpty,
    WrongKind,
    /// The volume, or a file's 4 GiB, is used up.
    Full,
    ReadOnly,
    /// No such open write.
    NoWrite,
    Volume(Error),
}

impl From<Error> for LongError {
    fn from(error: Error) -> Self {
        match error {
            Error::QuotaExceeded => Self::Full,
            Error::ReadOnly => Self::ReadOnly,
            other => Self::Volume(other),
        }
    }
}

/// A file being written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteHandle(u32);

#[derive(Debug)]
pub(crate) struct Writer {
    id: u32,
    path: String,
    replace: bool,
    pub(crate) first: u32,
    last: u32,
    size: u64,
    /// The cluster last read back and its place in the chain, so that reading
    /// on does not walk from the start; `(0, 0)` before the first.
    cursor: (u64, u32),
    /// The bytes of the last sector while it is not full.
    tail: Vec<u8>,
    /// A device write failed: only abort is left.
    broken: bool,
}

/// Whether FAT can hold `name` as a long name.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.ends_with(['.', ' '])
        && name.encode_utf16().count() <= MAX_NAME_UNITS
        && !name.chars().any(|c| {
            c.is_control()
                || matches!(c, '"' | '*' | '<' | '>' | '?' | '|' | ':' | '\\' | '/')
                || c == '\u{ffff}'
        })
}

/// Simple case folding: one character for one, by Unicode's tables. Not
/// covered: foldings into several characters (`ß` is not `SS`), the Turkish
/// dotted and dotless `i`, and normalisation (a composed `é` is not an `e`
/// with a combining accent).
pub fn fold(c: char) -> char {
    fn single(mut it: impl Iterator<Item = char>) -> Option<char> {
        it.next().filter(|_| it.next().is_none())
    }
    if matches!(c, 'ı' | 'İ') {
        return c;
    }
    let upper = single(c.to_uppercase()).unwrap_or(c);
    single(upper.to_lowercase()).unwrap_or(upper)
}

/// Whether FAT takes the two for one name.
pub fn same_name(a: &str, b: &str) -> bool {
    a.chars().map(fold).eq(b.chars().map(fold))
}

/// The name to show: the long one if it is one a path can carry, else the
/// short one.
fn shown(entry: &Entry) -> Option<String> {
    if valid_name(&entry.name) {
        return Some(entry.name.clone());
    }
    Some(entry.short()).filter(|name| valid_name(name))
}

fn split(path: &str) -> (&str, &str) {
    path.rsplit_once('/').unwrap_or(("", path))
}

fn dir_entry(entry: &Entry, name: String) -> DirEntry {
    DirEntry {
        name,
        is_dir: entry.is_dir(),
        size: if entry.is_dir() {
            0
        } else {
            u64::from(entry.size())
        },
    }
}

impl<D: BlockDevice> Fat32<D> {
    /// Bytes in a cluster: what the smallest file takes.
    pub fn cluster_size(&self) -> u64 {
        self.layout.cluster_bytes() as u64
    }

    fn entries_of(&mut self, dir: u32) -> Result<Vec<Entry>, LongError> {
        let mut iter = super::dir::Entries::new(self, dir)?;
        let mut all = Vec::new();
        while let Some(entry) = iter.next(self, false)? {
            all.try_reserve(1).map_err(|_| LongError::Full)?;
            all.push(entry);
        }
        Ok(all)
    }

    /// By long name, or else by short name, as computers look names up.
    fn find_in(&mut self, dir: u32, name: &str) -> Result<Option<Entry>, LongError> {
        let mut iter = super::dir::Entries::new(self, dir)?;
        let mut by_short = None;
        while let Some(entry) = iter.next(self, false)? {
            if shown(&entry).is_some_and(|n| same_name(&n, name)) {
                return Ok(Some(entry));
            }
            if by_short.is_none() && same_name(&entry.short(), name) {
                by_short = Some(entry);
            }
        }
        Ok(by_short)
    }

    /// The clusters of the directories along `path`, the root first.
    fn walk_path(&mut self, path: &str) -> Result<Vec<u32>, LongError> {
        let mut chain = Vec::new();
        chain.try_reserve(1).map_err(|_| LongError::Full)?;
        chain.push(self.layout.root);
        if path.is_empty() {
            return Ok(chain);
        }
        for name in path.split('/') {
            let dir = *chain.last().unwrap_or(&self.layout.root);
            let entry = self.find_in(dir, name)?.ok_or(LongError::NotFound)?;
            if !entry.is_dir() {
                return Err(LongError::WrongKind);
            }
            self.layout.check_cluster(entry.cluster())?;
            chain.try_reserve(1).map_err(|_| LongError::Full)?;
            chain.push(entry.cluster());
        }
        Ok(chain)
    }

    fn dir_at(&mut self, path: &str) -> Result<u32, LongError> {
        let chain = self.walk_path(path)?;
        Ok(chain.last().copied().unwrap_or(self.layout.root))
    }

    fn entry_at(&mut self, path: &str) -> Result<Entry, LongError> {
        let (parent, name) = split(path);
        let dir = self.dir_at(parent).map_err(|e| match e {
            LongError::WrongKind => LongError::NotFound,
            other => other,
        })?;
        self.find_in(dir, name)?.ok_or(LongError::NotFound)
    }

    /// The parent's cluster for a new entry, and its name.
    fn new_place<'a>(&mut self, path: &'a str) -> Result<(u32, &'a str), LongError> {
        let (parent, name) = split(path);
        if !valid_name(name) {
            return Err(LongError::BadPath);
        }
        let dir = self.dir_at(parent).map_err(|e| match e {
            LongError::NotFound => LongError::NoParent,
            other => other,
        })?;
        Ok((dir, name))
    }

    /// Runs a change between the marks.
    fn change(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<(), LongError>,
    ) -> Result<(), LongError> {
        self.invalidate_caches();
        self.begin()?;
        let result = match operation(self) {
            Ok(()) => self.finish().map_err(LongError::from),
            Err(LongError::Full) => {
                self.recover()?;
                Err(LongError::Full)
            }
            Err(error) => Err(error),
        };
        self.invalidate_caches();
        result
    }

    /// Everything in a directory, under the names a computer gave.
    pub fn long_list(&mut self, path: &str) -> Result<Vec<DirEntry>, LongError> {
        let dir = self.dir_at(path)?;
        let entries = self.entries_of(dir)?;
        let mut out = Vec::new();
        out.try_reserve_exact(entries.len())
            .map_err(|_| LongError::Full)?;
        out.extend(
            entries
                .iter()
                .filter_map(|e| shown(e).map(|name| dir_entry(e, name))),
        );
        Ok(out)
    }

    /// The entry at a non-empty path.
    pub fn long_stat(&mut self, path: &str) -> Result<DirEntry, LongError> {
        let entry = self.entry_at(path)?;
        let name = shown(&entry).ok_or(LongError::NotFound)?;
        Ok(dir_entry(&entry, name))
    }

    /// Bytes read; 0 at the end.
    pub fn long_read_at(
        &mut self,
        path: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, LongError> {
        let entry = self.entry_at(path)?;
        if entry.is_dir() {
            return Err(LongError::WrongKind);
        }
        let count = u64::from(entry.size())
            .saturating_sub(offset)
            .min(buf.len() as u64) as usize;
        if count != 0 {
            self.read_file_range(&entry, offset, count, buf)?;
        }
        Ok(count)
    }

    pub fn long_mkdir(&mut self, path: &str) -> Result<(), LongError> {
        let (parent, name) = self.new_place(path)?;
        if self.find_in(parent, name)?.is_some() {
            return Err(LongError::Exists);
        }
        self.change(|fs| {
            let cluster = fs.allocate()?;
            fs.init_directory_cluster(cluster, Some(parent))?;
            fs.flush()?;
            fs.publish_new(parent, name, cluster, 0, true)?;
            Ok(())
        })
    }

    /// Removes a file, or a directory with all that is in it. A directory with
    /// entries needs `recursive`. One write detaches the whole tree.
    pub fn long_remove(&mut self, path: &str, recursive: bool) -> Result<(), LongError> {
        if path.is_empty() {
            return Err(LongError::BadPath);
        }
        let entry = self.entry_at(path)?;
        if entry.read_only() {
            return Err(LongError::ReadOnly);
        }
        // Every chain is known and sound before anything changes.
        let mut chains = Vec::new();
        let mut directories = Vec::new();
        chains.try_reserve(1).map_err(|_| LongError::Full)?;
        chains.push(entry.cluster());
        if entry.is_dir() {
            directories.try_reserve(1).map_err(|_| LongError::Full)?;
            directories.push(entry.cluster());
        } else {
            self.check_file_chain(&entry)?;
        }
        while let Some(dir) = directories.pop() {
            for inner in self.entries_of(dir)? {
                if !recursive {
                    return Err(LongError::NotEmpty);
                }
                if inner.read_only() {
                    return Err(LongError::ReadOnly);
                }
                if chains.len() > self.layout.last_cluster as usize {
                    return Err(Error::Corrupt("FAT directory loop").into());
                }
                chains.try_reserve(1).map_err(|_| LongError::Full)?;
                chains.push(inner.cluster());
                if inner.is_dir() {
                    self.layout.check_cluster(inner.cluster())?;
                    directories.try_reserve(1).map_err(|_| LongError::Full)?;
                    directories.push(inner.cluster());
                }
            }
        }
        for &first in &chains {
            if first != 0 {
                self.chain_len(first)?;
            }
        }
        self.change(|fs| {
            fs.retire(&entry)?;
            for &first in &chains {
                fs.free_chain(first)?;
            }
            Ok(())
        })
    }

    /// Renames or moves. With `replace`, a file replaces a file and a
    /// directory an empty directory.
    ///
    /// When the old and the new entry are in different sectors, the new one
    /// is written first and marked: after a power cut what was moved has one
    /// name or both, and the next mount drops the old one. An empty file has
    /// no chain to tell its two entries by, and keeps both.
    pub fn long_rename(&mut self, from: &str, to: &str, replace: bool) -> Result<(), LongError> {
        if from.is_empty() || to.is_empty() {
            return Err(LongError::BadPath);
        }
        let source = self.entry_at(from)?;
        if source.read_only() {
            return Err(LongError::ReadOnly);
        }
        let (parent, name) = self.new_place(to)?;
        if source.is_dir() && self.walk_path(split(to).0)?.contains(&source.cluster()) {
            return Err(LongError::BadPath);
        }
        if from == to {
            return Ok(());
        }
        // The source itself under another spelling is not a target.
        let target = self
            .find_in(parent, name)?
            .filter(|t| t.slot != source.slot);
        if let Some(target) = &target {
            if !replace {
                return Err(LongError::Exists);
            }
            if target.is_dir() != source.is_dir() {
                return Err(LongError::WrongKind);
            }
            if target.read_only() {
                return Err(LongError::ReadOnly);
            }
            if target.is_dir() {
                if !self.entries_of(target.cluster())?.is_empty() {
                    return Err(LongError::NotEmpty);
                }
            } else {
                self.check_file_chain(target)?;
            }
        }
        self.change(|fs| {
            // The new entry but for the one write that makes it count.
            let (slot, raw) = match &target {
                Some(target) => (target.slot, target.with_contents_of(&source)),
                None => {
                    let (slot, alias) = fs.stage(parent, name)?;
                    (slot, source.renamed(alias))
                }
            };
            fs.swap_entries(source.slot, slot, &raw)?;
            fs.drop_long_entries(&source)?;
            if source.is_dir() {
                fs.set_parent(source.cluster(), parent)?;
            }
            if let Some(target) = &target {
                fs.free_chain(target.cluster())?;
            }
            fs.flush()?;
            Ok(())
        })
    }

    /// Deletes the entry at `old` and writes `raw` at `new`: in one write if
    /// they share a sector, else the new one first, marked until the old one
    /// is gone, so that the file always has a name.
    fn swap_entries(&mut self, old: Slot, new: Slot, raw: &[u8; 32]) -> Result<(), LongError> {
        if old.lba == new.lba {
            self.replace_in_sector(old, new, raw)?;
        } else {
            let mut marked = *raw;
            marked[12] |= MOVED;
            self.write_slot(new, &marked)?;
            self.flush()?;
            self.delete_slot(old)?;
            self.flush()?;
            self.write_slot(new, raw)?;
        }
        self.flush()?;
        Ok(())
    }

    fn writer(&self, handle: WriteHandle) -> Result<usize, LongError> {
        self.writers
            .iter()
            .position(|w| w.id == handle.0)
            .ok_or(LongError::NoWrite)
    }

    /// Whether a file may be written at `path`: the entry now there, if any.
    fn may_write(&mut self, path: &str, replace: bool) -> Result<(u32, Option<Entry>), LongError> {
        let (parent, name) = self.new_place(path)?;
        let old = self.find_in(parent, name)?;
        if let Some(entry) = &old {
            if entry.is_dir() {
                return Err(LongError::WrongKind);
            }
            if !replace {
                return Err(LongError::Exists);
            }
            if entry.read_only() {
                return Err(LongError::ReadOnly);
            }
            self.check_file_chain(entry)?;
        }
        Ok((parent, old))
    }

    /// Begins a file that appears at [`Fat32::write_finish`].
    pub fn write_begin(&mut self, path: &str, replace: bool) -> Result<WriteHandle, LongError> {
        self.may_write(path, replace)?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(path.len())
            .map_err(|_| LongError::Full)?;
        owned.push_str(path);
        let mut tail = Vec::new();
        tail.try_reserve_exact(self.layout.bytes)
            .map_err(|_| LongError::Full)?;
        self.writers.try_reserve(1).map_err(|_| LongError::Full)?;
        let id = loop {
            self.last_writer = self.last_writer.wrapping_add(1);
            if self.writer(WriteHandle(self.last_writer)).is_err() {
                break self.last_writer;
            }
        };
        // Marks the volume dirty; with the writer listed, it stays so.
        self.begin()?;
        self.writers.push(Writer {
            id,
            path: owned,
            replace,
            first: 0,
            last: 0,
            size: 0,
            cursor: (0, 0),
            tail,
            broken: false,
        });
        self.finish()?;
        Ok(WriteHandle(id))
    }

    /// Writes the next bytes to free clusters: all of them, or on
    /// [`LongError::Full`] none.
    pub fn write_append(&mut self, handle: WriteHandle, data: &[u8]) -> Result<(), LongError> {
        let at = self.writer(handle)?;
        if self.needs_recovery || self.writers[at].broken {
            return Err(Error::Device("FAT32 write failed before").into());
        }
        let size = self.writers[at].size;
        let end = size
            .checked_add(data.len() as u64)
            .filter(|&end| end <= MAX_FILE)
            .ok_or(LongError::Full)?;
        let cluster = self.cluster_size();
        let have = size.div_ceil(cluster);
        let added = self.extend(at, (end.div_ceil(cluster) - have) as usize);
        let added = match added {
            Ok(added) => added,
            Err(error) => {
                self.writers[at].broken = error != LongError::Full;
                return Err(error);
            }
        };
        let done = self.fill(at, data, have, &added);
        let writer = &mut self.writers[at];
        if let Some(&last) = added.last() {
            writer.last = last;
        }
        match done {
            Ok(()) => writer.size = end,
            Err(_) => writer.broken = true,
        }
        done
    }

    /// Adds `count` clusters to a writer's chain, or none. Its `last` is left
    /// at the old end.
    fn extend(&mut self, at: usize, count: usize) -> Result<Vec<u32>, LongError> {
        let mut added = Vec::new();
        added
            .try_reserve_exact(count)
            .map_err(|_| LongError::Full)?;
        let old_last = self.writers[at].last;
        let mut previous = old_last;
        for _ in 0..count {
            let next = match self.allocate() {
                Ok(next) => next,
                Err(error) => {
                    if old_last != 0 {
                        self.set_fat_entry(old_last, EOC)?;
                    } else {
                        self.writers[at].first = 0;
                    }
                    for &cluster in &added {
                        self.set_fat_entry(cluster, 0)?;
                    }
                    return Err(error.into());
                }
            };
            if previous == 0 {
                self.writers[at].first = next;
            } else {
                self.set_fat_entry(previous, next)?;
            }
            previous = next;
            added.push(next);
        }
        Ok(added)
    }

    /// Puts `data` behind a writer's bytes, into clusters it has: `have` of
    /// them before this call, the last still in `last`, then `added`.
    fn fill(
        &mut self,
        at: usize,
        mut data: &[u8],
        have: u64,
        added: &[u32],
    ) -> Result<(), LongError> {
        let bytes = self.layout.bytes;
        let cluster = self.cluster_size();
        let mut position = self.writers[at].size;
        while !data.is_empty() {
            let index = position / cluster;
            let number = if index < have {
                self.writers[at].last
            } else {
                added[(index - have) as usize]
            };
            let within = (position % cluster) as usize;
            let lba = u64::from(self.layout.cluster_lba(number)?) + (within / bytes) as u64;
            let in_sector = within % bytes;
            let taken = if in_sector != 0 || data.len() < bytes {
                let taken = data.len().min(bytes - in_sector);
                let tail = &mut self.writers[at].tail;
                tail.extend_from_slice(&data[..taken]);
                if tail.len() == bytes {
                    self.device.write_blocks(lba, tail).map_err(device_error)?;
                    tail.clear();
                }
                taken
            } else {
                let room = (cluster as usize - within)
                    .min(data.len() / bytes * bytes)
                    .min(MAX_REQUEST_BYTES);
                self.device
                    .write_blocks(lba, &data[..room])
                    .map_err(device_error)?;
                room
            };
            data = &data[taken..];
            position += taken as u64;
        }
        Ok(())
    }

    /// Bytes of a file still being written; 0 at its end and past it. Changes
    /// nothing on the volume.
    pub fn write_read_at(
        &mut self,
        handle: WriteHandle,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, LongError> {
        let at = self.writer(handle)?;
        if self.needs_recovery || self.writers[at].broken {
            return Err(Error::Device("FAT32 write failed before").into());
        }
        let size = self.writers[at].size;
        let count = size.saturating_sub(offset).min(buf.len() as u64) as usize;
        // What the last, unfilled sector holds is only in memory.
        let on_disk = size - self.writers[at].tail.len() as u64;
        let bytes = self.layout.bytes;
        let cluster = self.cluster_size();
        let mut done = 0;
        while done < count {
            let position = offset + done as u64;
            if position >= on_disk {
                let tail = &self.writers[at].tail[(position - on_disk) as usize..];
                buf[done..count].copy_from_slice(&tail[..count - done]);
                break;
            }
            let number = self.writer_cluster(at, position / cluster)?;
            let within = (position % cluster) as usize;
            let lba = u64::from(self.layout.cluster_lba(number)?) + (within / bytes) as u64;
            let in_sector = within % bytes;
            let room = (count - done).min((on_disk - position) as usize);
            let taken = if in_sector != 0 || room < bytes {
                let taken = room.min(bytes - in_sector);
                let mut sector = [0; super::MAX_SECTOR];
                self.device
                    .read_blocks(lba, &mut sector[..bytes])
                    .map_err(device_error)?;
                buf[done..done + taken].copy_from_slice(&sector[in_sector..in_sector + taken]);
                taken
            } else {
                let taken = (room / bytes * bytes)
                    .min(cluster as usize - within)
                    .min(MAX_REQUEST_BYTES);
                self.device
                    .read_blocks(lba, &mut buf[done..done + taken])
                    .map_err(device_error)?;
                taken
            };
            done += taken;
        }
        Ok(count)
    }

    /// The `index`th cluster of a writer's chain.
    fn writer_cluster(&mut self, at: usize, index: u64) -> Result<u32, LongError> {
        let (mut place, mut number) = self.writers[at].cursor;
        if number == 0 || place > index {
            (place, number) = (0, self.writers[at].first);
        }
        while place < index {
            number = self
                .next_cluster(number)?
                .ok_or(Error::Corrupt("FAT file chain too short"))?;
            place += 1;
        }
        self.writers[at].cursor = (place, number);
        Ok(number)
    }

    /// Makes the file visible. A replaced file is whole until the one write
    /// that does it. On an error the write stays open.
    pub fn write_finish(&mut self, handle: WriteHandle) -> Result<(), LongError> {
        let at = self.writer(handle)?;
        if self.writers[at].broken {
            return Err(Error::Device("FAT32 write failed before").into());
        }
        let mut path = String::new();
        path.try_reserve_exact(self.writers[at].path.len())
            .map_err(|_| LongError::Full)?;
        path.push_str(&self.writers[at].path);
        let (replace, first, last, size) = {
            let w = &self.writers[at];
            (w.replace, w.first, w.last, w.size)
        };
        let (parent, old) = self.may_write(&path, replace)?;
        if !self.writers[at].tail.is_empty() {
            let cluster = self.cluster_size();
            let within = ((size - 1) % cluster) as usize;
            let bytes = self.layout.bytes;
            let lba = u64::from(self.layout.cluster_lba(last)?) + (within / bytes) as u64;
            let mut sector = [0; super::MAX_SECTOR];
            let tail = &self.writers[at].tail;
            sector[..tail.len()].copy_from_slice(tail);
            self.device
                .write_blocks(lba, &sector[..bytes])
                .map_err(device_error)?;
        }
        self.invalidate_caches();
        self.begin()?;
        let published = self.flush().and_then(|()| match &old {
            Some(entry) => self.publish_replace(entry, first, size as u32),
            None => self.publish_new(parent, split(&path).1, first, size as u32, false),
        });
        match published {
            Ok(()) => {
                // Before the clean mark, so that the last writer sets it.
                self.writers.remove(at);
                if let Some(entry) = &old {
                    self.free_chain(entry.cluster())?;
                }
                self.finish()?;
                self.invalidate_caches();
                Ok(())
            }
            Err(Error::QuotaExceeded) => {
                // No room for the directory to grow; the chain is kept.
                self.recover()?;
                Err(LongError::Full)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Gives the clusters back. Not an error for a handle that is gone.
    pub fn write_abort(&mut self, handle: WriteHandle) -> Result<(), LongError> {
        let Ok(at) = self.writer(handle) else {
            return Ok(());
        };
        let writer = self.writers.remove(at);
        if self.needs_recovery {
            // The next mount finds the chain.
            return Ok(());
        }
        self.change(|fs| {
            fs.free_chain(writer.first)?;
            Ok(())
        })
    }
}

/// The 8.3 name a long name could be mistaken for, if it has that form.
pub(crate) fn alias_shaped(name: &str) -> Option<[u8; 11]> {
    short_alias_of(name).filter(|alias| alias[0] == b'B')
}
