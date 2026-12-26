use alloc::string::String;
use alloc::vec::Vec;
use block_device::BlockDevice;

use super::fat::{set_u16, set_u32, u16_at, u32_at, MASK};
use super::{Error, Fat32, Sector, MAX_SECTOR};

const ENTRY_BYTES: usize = 32;
const DELETED: u8 = 0xe5;
const ATTR_LONG: u8 = 0x0f;
const ATTR_LABEL: u8 = 0x08;
const ATTR_DIR: u8 = 0x10;
const ATTR_ARCHIVE: u8 = 0x20;
const ATTR_READ_ONLY: u8 = 0x01;
const LAST_LONG: u8 = 0x40;
const LONG_MAX: usize = 20;
const UNITS: [usize; 13] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];

pub(crate) type Raw = [u8; ENTRY_BYTES];
pub(crate) type Alias = [u8; 11];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Slot {
    pub(crate) lba: u32,
    pub(crate) offset: usize,
}

pub(crate) struct Entry {
    pub slot: Slot,
    pub name: String,
    raw: Raw,
    long_slots: [Slot; LONG_MAX],
    long_count: usize,
}

impl Entry {
    pub fn cluster(&self) -> u32 {
        (u32::from(u16_at(&self.raw, 20)) << 16 | u32::from(u16_at(&self.raw, 26))) & MASK
    }

    pub fn size(&self) -> u32 {
        u32_at(&self.raw, 28)
    }

    pub fn is_dir(&self) -> bool {
        self.raw[11] & ATTR_DIR != 0
    }

    pub fn read_only(&self) -> bool {
        self.raw[11] & ATTR_READ_ONLY != 0
    }

    /// Written by a move whose old entry may still be there.
    pub fn moved(&self) -> bool {
        self.raw[12] & MOVED != 0
    }

    /// The 8.3 name.
    pub fn short(&self) -> String {
        short_name(&self.raw)
    }

    /// This entry under another short name.
    pub fn renamed(&self, alias: Alias) -> Raw {
        let mut raw = self.raw;
        raw[..11].copy_from_slice(&alias);
        raw[12] = 0; // no lower-case flags
        raw
    }

    /// This entry's name with `source`'s file.
    pub fn with_contents_of(&self, source: &Entry) -> Raw {
        let mut raw = self.raw;
        set_contents(&mut raw, source.cluster(), source.size());
        raw
    }
}

/// A bit of a byte FAT reserves (the lower-case flags are 0x08 and 0x10).
pub(crate) const MOVED: u8 = 0x01;

/// The 8.3 form of `name`, if it is one.
pub(crate) fn short_alias_of(name: &str) -> Option<Alias> {
    let (base, extension) = name.split_once('.').unwrap_or((name, ""));
    if base.is_empty() || base.len() > 8 || extension.len() > 3 || !name.is_ascii() {
        return None;
    }
    let mut alias = [b' '; 11];
    for (to, from) in alias[..8].iter_mut().zip(base.bytes()) {
        *to = from.to_ascii_uppercase();
    }
    for (to, from) in alias[8..].iter_mut().zip(extension.bytes()) {
        *to = from.to_ascii_uppercase();
    }
    Some(alias)
}

/// A physical slot iterator. Its chain is validated before scanning, and its
/// cached sector is discarded if reservation extends the directory.
struct Slots {
    cluster: u32,
    index: usize,
    sector: Sector,
    cached: Option<u32>,
}

impl Slots {
    fn new<D: BlockDevice>(fs: &mut Fat32<D>, cluster: u32) -> Result<Self, Error> {
        fs.chain_len(cluster)?;
        Ok(Self {
            cluster,
            index: 0,
            sector: [0; MAX_SECTOR],
            cached: None,
        })
    }

    fn next<D: BlockDevice>(&mut self, fs: &mut Fat32<D>) -> Result<Option<(Slot, Raw)>, Error> {
        let bytes = fs.layout.bytes;
        if self.index == fs.layout.cluster_bytes() {
            let Some(next) = fs.next_cluster(self.cluster)? else {
                return Ok(None);
            };
            self.cluster = next;
            self.index = 0;
        }
        let lba = fs.layout.cluster_lba(self.cluster)? + (self.index / bytes) as u32;
        let offset = self.index % bytes;
        if self.cached != Some(lba) {
            fs.sector(lba, &mut self.sector)?;
            self.cached = Some(lba);
        }
        self.index += ENTRY_BYTES;
        let mut raw = [0; ENTRY_BYTES];
        raw.copy_from_slice(&self.sector[offset..offset + ENTRY_BYTES]);
        Ok(Some((Slot { lba, offset }, raw)))
    }
}

#[derive(Default)]
struct PendingName {
    slots: [Slot; LONG_MAX],
    count: usize,
    total: usize,
    checksum: u8,
    chunks: [[u16; 13]; LONG_MAX],
}

impl PendingName {
    fn discard<D: BlockDevice>(&mut self, fs: &mut Fat32<D>, clean: bool) -> Result<(), Error> {
        if clean {
            for &slot in &self.slots[..self.count] {
                fs.delete_slot(slot)?;
            }
        }
        self.count = 0;
        self.total = 0;
        Ok(())
    }

    fn push<D: BlockDevice>(
        &mut self,
        fs: &mut Fat32<D>,
        slot: Slot,
        raw: &Raw,
        clean: bool,
    ) -> Result<(), Error> {
        let ordinal = (raw[0] & !LAST_LONG) as usize;
        let is_last = raw[0] & LAST_LONG != 0;
        if is_last {
            self.discard(fs, clean)?;
        }
        if is_last && (1..=LONG_MAX).contains(&ordinal) {
            self.total = ordinal;
            self.checksum = raw[13];
        }
        if ordinal == 0
            || ordinal != self.total - self.count
            || self.checksum != raw[13]
            || raw[12] != 0
            || u16_at(raw, 26) != 0
        {
            self.discard(fs, clean)?;
            if clean {
                fs.delete_slot(slot)?;
            }
            return Ok(());
        }
        for (unit, offset) in self.chunks[ordinal - 1].iter_mut().zip(UNITS) {
            *unit = u16_at(raw, offset);
        }
        self.slots[self.count] = slot;
        self.count += 1;
        Ok(())
    }

    fn name(&self, alias: &Alias) -> Option<String> {
        if self.total == 0 || self.count != self.total || self.checksum != checksum(alias) {
            return None;
        }
        let units = self.chunks[..self.total]
            .iter()
            .flatten()
            .copied()
            .take_while(|&unit| unit != 0);
        let decoded: Result<String, _> = char::decode_utf16(units).collect();
        decoded
            .ok()
            .filter(|name| !name.is_empty() && !name.contains('\u{ffff}'))
    }
}

pub(crate) struct Entries {
    slots: Slots,
    pending: PendingName,
    done: bool,
}

impl Entries {
    pub fn new<D: BlockDevice>(fs: &mut Fat32<D>, cluster: u32) -> Result<Self, Error> {
        Ok(Self {
            slots: Slots::new(fs, cluster)?,
            pending: PendingName::default(),
            done: false,
        })
    }

    pub fn next<D: BlockDevice>(
        &mut self,
        fs: &mut Fat32<D>,
        clean: bool,
    ) -> Result<Option<Entry>, Error> {
        if self.done {
            return Ok(None);
        }
        while let Some((slot, raw)) = self.slots.next(fs)? {
            if raw[0] == 0 {
                break;
            }
            if raw[0] == DELETED {
                self.pending.discard(fs, clean)?;
                continue;
            }
            if raw[11] == ATTR_LONG {
                self.pending.push(fs, slot, &raw, clean)?;
                continue;
            }
            let alias = alias(&raw);
            if raw[11] & ATTR_LABEL != 0 || matches!(&alias, b".          " | b"..         ") {
                self.pending.discard(fs, clean)?;
                continue;
            }
            let name = self.pending.name(&alias);
            let long_count = if name.is_some() {
                self.pending.count
            } else {
                0
            };
            let long_slots = self.pending.slots;
            self.pending.discard(fs, clean && long_count == 0)?;
            return Ok(Some(Entry {
                slot,
                name: name.unwrap_or_else(|| short_name(&raw)),
                raw,
                long_slots,
                long_count,
            }));
        }
        self.pending.discard(fs, clean)?;
        self.done = true;
        Ok(None)
    }
}

fn alias(raw: &Raw) -> Alias {
    let mut name = [0; 11];
    name.copy_from_slice(&raw[..11]);
    name
}

fn short_name(raw: &Raw) -> String {
    let part = |bytes: &[u8], lower: bool| -> String {
        bytes
            .iter()
            .take_while(|&&byte| byte != b' ')
            .map(|&byte| {
                char::from(if lower {
                    byte.to_ascii_lowercase()
                } else {
                    byte
                })
            })
            .collect()
    };
    let mut raw = *raw;
    if raw[0] == 5 {
        raw[0] = DELETED;
    }
    let mut name = part(&raw[..8], raw[12] & 8 != 0);
    if raw[8] != b' ' {
        name.push('.');
        name.push_str(&part(&raw[8..11], raw[12] & 16 != 0));
    }
    name
}

fn checksum(alias: &Alias) -> u8 {
    alias
        .iter()
        .fold(0u8, |sum, byte| sum.rotate_right(1).wrapping_add(*byte))
}

fn long_entry(name: &[u16], number: usize, count: usize, checksum: u8) -> Raw {
    let mut raw = [0; ENTRY_BYTES];
    raw[0] = number as u8;
    if number == count {
        raw[0] |= LAST_LONG;
    }
    raw[11] = ATTR_LONG;
    raw[13] = checksum;
    let mut units = name
        .iter()
        .copied()
        .skip((number - 1) * UNITS.len())
        .chain(core::iter::once(0));
    for offset in UNITS {
        set_u16(&mut raw, offset, units.next().unwrap_or(u16::MAX));
    }
    raw
}

fn set_contents(raw: &mut Raw, cluster: u32, size: u32) {
    set_u16(raw, 20, (cluster >> 16) as u16);
    set_u16(raw, 26, cluster as u16);
    set_u32(raw, 28, size);
}

fn short_entry(alias: &Alias, attr: u8, cluster: u32, size: u32) -> Raw {
    let mut raw = [0; ENTRY_BYTES];
    raw[..11].copy_from_slice(alias);
    raw[11] = attr;
    // No wall clock on the guest. Use the earliest valid FAT date.
    for offset in [16, 18, 24] {
        set_u16(&mut raw, offset, 0x21);
    }
    set_contents(&mut raw, cluster, size);
    raw
}

impl<D: BlockDevice> Fat32<D> {
    fn edit_slot(&mut self, slot: Slot, edit: impl FnOnce(&mut [u8])) -> Result<(), Error> {
        let mut sector = [0; MAX_SECTOR];
        self.sector(slot.lba, &mut sector)?;
        edit(&mut sector[slot.offset..slot.offset + ENTRY_BYTES]);
        self.write_sector(slot.lba, &sector)
    }

    pub(crate) fn write_slot(&mut self, slot: Slot, raw: &Raw) -> Result<(), Error> {
        self.edit_slot(slot, |dest| dest.copy_from_slice(raw))
    }

    pub(crate) fn delete_slot(&mut self, slot: Slot) -> Result<(), Error> {
        self.edit_slot(slot, |raw| raw[0] = DELETED)
    }

    /// Deletes the entry at `old` and writes `raw` at `new`, in one write of
    /// their common sector.
    pub(crate) fn replace_in_sector(
        &mut self,
        old: Slot,
        new: Slot,
        raw: &Raw,
    ) -> Result<(), Error> {
        let mut sector = [0; MAX_SECTOR];
        self.sector(old.lba, &mut sector)?;
        sector[old.offset] = DELETED;
        sector[new.offset..new.offset + ENTRY_BYTES].copy_from_slice(raw);
        self.write_sector(old.lba, &sector)
    }

    pub(crate) fn drop_long_entries(&mut self, entry: &Entry) -> Result<(), Error> {
        for &slot in &entry.long_slots[..entry.long_count] {
            self.delete_slot(slot)?;
        }
        Ok(())
    }

    pub(crate) fn clear_moved(&mut self, slot: Slot) -> Result<(), Error> {
        self.edit_slot(slot, |raw| raw[12] &= !MOVED)
    }

    /// Points a directory's `..` at `parent`, if it does not already.
    pub(crate) fn set_parent(&mut self, directory: u32, parent: u32) -> Result<(), Error> {
        let slot = Slot {
            lba: self.layout.cluster_lba(directory)?,
            offset: ENTRY_BYTES,
        };
        let mut sector = [0; MAX_SECTOR];
        self.sector(slot.lba, &mut sector)?;
        let mut raw = [0; ENTRY_BYTES];
        raw.copy_from_slice(&sector[slot.offset..slot.offset + ENTRY_BYTES]);
        if &raw[..11] != b"..         " || raw[11] & ATTR_DIR == 0 {
            return Ok(());
        }
        let now = u32::from(u16_at(&raw, 20)) << 16 | u32::from(u16_at(&raw, 26));
        // The root is written 0; some formatters give its cluster.
        let root = parent == self.layout.root;
        let want = if root { 0 } else { parent };
        if now == want || (root && now == parent) {
            return Ok(());
        }
        set_contents(&mut raw, want, 0);
        self.write_slot(slot, &raw)
    }

    pub(crate) fn lookup(&mut self, directory: u32, name: &str) -> Result<Option<Entry>, Error> {
        let mut entries = Entries::new(self, directory)?;
        while let Some(entry) = entries.next(self, false)? {
            if entry.name.eq_ignore_ascii_case(name) {
                return Ok(Some(entry));
            }
        }
        Ok(None)
    }

    fn reserve(&mut self, dir: u32, count: usize) -> Result<[Slot; LONG_MAX + 1], Error> {
        let mut iter = Slots::new(self, dir)?;
        let mut slots = [Slot::default(); LONG_MAX + 1];
        let mut free = 0;
        let mut end_index = None;
        while free < count {
            let (slot, raw) = match iter.next(self)? {
                Some(entry) => entry,
                None => {
                    let cluster = self.allocate()?;
                    self.init_directory_cluster(cluster, None)?;
                    self.flush()?;
                    self.set_fat_entry(iter.cluster, cluster)?;
                    iter.next(self)?
                        .ok_or(Error::Corrupt("directory extension"))?
                }
            };
            if raw[0] == 0 && end_index.is_none() {
                end_index = Some(free);
            }
            if end_index.is_some() || raw[0] == DELETED {
                slots[free] = slot;
                free += 1;
            } else {
                free = 0;
            }
        }
        if let Some(end_index) = end_index {
            if let Some((next, raw)) = iter.next(self)? {
                if raw[0] != 0 {
                    self.write_slot(next, &[0; ENTRY_BYTES])?;
                }
            }
            // Entries behind the old end marker can hold arbitrary bytes on
            // a host-written volume. Hide those bytes before opening the end.
            for &slot in &slots[end_index + 1..count] {
                self.delete_slot(slot)?;
            }
            self.flush()?;
        }
        self.delete_slot(slots[count - 1])?;
        self.flush()?;
        Ok(slots)
    }

    fn choose_alias(&mut self, dir: u32, name: &str) -> Result<Alias, Error> {
        let mut used = Vec::new();
        // A long name of the form of an alias must not be taken for one.
        let mut names = Entries::new(self, dir)?;
        while let Some(entry) = names.next(self, false)? {
            if let Some(shaped) = crate::long::alias_shaped(&entry.name) {
                used.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                used.push(shaped);
            }
        }
        let mut slots = Slots::new(self, dir)?;
        while let Some((_, raw)) = slots.next(self)? {
            if raw[0] == 0 {
                break;
            }
            if raw[0] == b'B' && raw[11] != ATTR_LONG {
                used.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                used.push(alias(&raw));
            }
        }
        used.sort_unstable();
        let mut candidate = *b"B0000000   ";
        if let Some((_, extension)) = name.rsplit_once('.') {
            for (dest, byte) in candidate[8..].iter_mut().zip(extension.bytes()) {
                *dest = if byte.is_ascii_alphanumeric() {
                    byte.to_ascii_uppercase()
                } else {
                    b'_'
                };
            }
        }
        for index in 0u32..=0x0fff_ffff {
            for (digit, dest) in candidate[1..8].iter_mut().rev().enumerate() {
                *dest = b"0123456789ABCDEF"[((index >> (digit * 4)) & 15) as usize];
            }
            if used.binary_search(&candidate).is_err() {
                return Ok(candidate);
            }
        }
        Err(Error::QuotaExceeded)
    }

    /// Writes the long name of a new entry, which counts only once its short
    /// entry is at the returned place.
    pub(crate) fn stage(&mut self, dir: u32, name: &str) -> Result<(Slot, Alias), Error> {
        let alias = self.choose_alias(dir, name)?;
        let mut units = Vec::new();
        units
            .try_reserve_exact(name.len())
            .map_err(|_| Error::QuotaExceeded)?;
        units.extend(name.encode_utf16());
        let long_count = units.len().div_ceil(UNITS.len());
        if long_count > LONG_MAX {
            return Err(Error::BadPath);
        }
        let slots = self.reserve(dir, long_count + 1)?;
        // Write backwards so the former end marker hides subsequent slots
        // until their contents and the new end marker are in place.
        for index in (0..long_count).rev() {
            let raw = long_entry(&units, long_count - index, long_count, checksum(&alias));
            self.write_slot(slots[index], &raw)?;
        }
        self.flush()?;
        Ok((slots[long_count], alias))
    }

    pub(crate) fn publish_new(
        &mut self,
        dir: u32,
        name: &str,
        cluster: u32,
        size: u32,
        is_dir: bool,
    ) -> Result<(), Error> {
        let (slot, alias) = self.stage(dir, name)?;
        let attr = if is_dir { ATTR_DIR } else { ATTR_ARCHIVE };
        self.write_slot(slot, &short_entry(&alias, attr, cluster, size))?;
        self.flush()
    }

    pub(crate) fn publish_replace(
        &mut self,
        entry: &Entry,
        cluster: u32,
        size: u32,
    ) -> Result<(), Error> {
        let mut raw = entry.raw;
        set_contents(&mut raw, cluster, size);
        self.write_slot(entry.slot, &raw)?;
        self.flush()
    }

    pub(crate) fn retire(&mut self, entry: &Entry) -> Result<(), Error> {
        self.delete_slot(entry.slot)?;
        self.flush()?;
        for &slot in &entry.long_slots[..entry.long_count] {
            self.delete_slot(slot)?;
        }
        Ok(())
    }

    pub(crate) fn init_directory_cluster(
        &mut self,
        cluster: u32,
        parent: Option<u32>,
    ) -> Result<(), Error> {
        let mut sector = [0; MAX_SECTOR];
        let lba = self.layout.cluster_lba(cluster)?;
        if let Some(parent) = parent {
            let parent = if parent == self.layout.root {
                0
            } else {
                parent
            };
            sector[..ENTRY_BYTES].copy_from_slice(&short_entry(
                b".          ",
                ATTR_DIR,
                cluster,
                0,
            ));
            sector[ENTRY_BYTES..2 * ENTRY_BYTES].copy_from_slice(&short_entry(
                b"..         ",
                ATTR_DIR,
                parent,
                0,
            ));
        }
        self.write_sector(lba, &sector)?;
        sector.fill(0);
        for offset in 1..self.layout.sectors_per_cluster {
            self.write_sector(lba + offset, &sector)?;
        }
        Ok(())
    }
}
