//! exFAT directory entry sets, critical root entries and directory scanning.
//!
//! File entry sets are: primary File (0x85), Stream Extension (0xC0) and
//! 1..=17 File Name (0xC1) entries. Every set is validated for its 16-bit
//! SetChecksum, NameLength, NameHash (using the volume Up-case Table) and
//! stream bounds. Unknown primary entries are skipped; deleted entries have
//! bit 7 clear and entry type 0 ends the directory.

use super::bitmap::AllocationBitmap;
use super::fat::Chain;
use super::layout::{u16_at, u32_at, u64_at};
use super::upcase::{decode_name, table_checksum, UpCase};
use super::{ExFat, MAX_SECTOR};
use alloc::string::String;
use alloc::vec::Vec;
use block_device::BlockDevice;
use storage_api::StorageError as Error;

pub(crate) const ENTRY_BYTES: usize = 32;
pub(crate) const MAX_DIR_ENTRIES: u32 = 131_072;
const ENTRY_FILE: u8 = 0x85;
const ENTRY_BITMAP: u8 = 0x81;
const ENTRY_UPCASE: u8 = 0x82;
const ENTRY_LABEL: u8 = 0x83;
const ENTRY_STREAM: u8 = 0xC0;
const ENTRY_NAME: u8 = 0xC1;
const ATTR_DIRECTORY: u16 = 0x10;
const MAX_SECONDARY: usize = 18;
const MAX_NAME_LENGTH: usize = 255;
const NAME_UNITS_PER_ENTRY: usize = 15;
const MAX_UPCASE_BYTES: u64 = 65_536 * 2;

#[derive(Clone, Debug)]
pub(crate) struct FileEntry {
    pub name: String,
    pub utf16: Vec<u16>,
    pub is_dir: bool,
    pub first_cluster: u32,
    pub data_length: u64,
    pub valid_data_length: u64,
    pub no_fat_chain: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DirSpec {
    pub root: bool,
    pub first_cluster: u32,
    pub data_length: u64,
    pub no_fat_chain: bool,
}

impl DirSpec {
    pub fn root() -> Self {
        Self {
            root: true,
            first_cluster: 0,
            data_length: 0,
            no_fat_chain: false,
        }
    }

    pub fn from_entry(entry: &FileEntry) -> Self {
        Self {
            root: false,
            first_cluster: entry.first_cluster,
            data_length: entry.data_length,
            no_fat_chain: entry.no_fat_chain,
        }
    }
}

struct DirReader {
    chain: Chain,
    run_cluster: u32,
    run_left: u32,
    sector_in_cluster: u32,
    entry_in_sector: usize,
    sector: [u8; MAX_SECTOR],
    sector_loaded: bool,
    entries: u32,
    done: bool,
}

impl DirReader {
    fn new(chain: Chain) -> Self {
        Self {
            chain,
            run_cluster: 0,
            run_left: 0,
            sector_in_cluster: 0,
            entry_in_sector: 0,
            sector: [0; MAX_SECTOR],
            sector_loaded: false,
            entries: 0,
            done: false,
        }
    }

    fn next<D: BlockDevice>(
        &mut self,
        fs: &mut ExFat<D>,
    ) -> Result<Option<[u8; ENTRY_BYTES]>, Error> {
        if self.done {
            return Ok(None);
        }
        if self.run_left == 0 {
            match fs.next_run(&mut self.chain)? {
                Some((start, count)) => {
                    self.run_cluster = start;
                    self.run_left = count;
                    self.sector_in_cluster = 0;
                    self.sector_loaded = false;
                    self.entry_in_sector = 0;
                }
                None => {
                    self.done = true;
                    return Ok(None);
                }
            }
        }
        let layout = fs.layout;
        let bytes = layout.bytes;
        let entries_per_sector = bytes / ENTRY_BYTES;
        if self.entries >= MAX_DIR_ENTRIES {
            return Err(Error::Corrupt("exFAT directory entry limit"));
        }
        if !self.sector_loaded {
            let lba = layout.cluster_lba(self.run_cluster)? + u64::from(self.sector_in_cluster);
            self.sector_loaded = true;
            fs.read_sector(lba, &mut self.sector)?;
            self.entry_in_sector = 0;
        }
        let offset = self.entry_in_sector * ENTRY_BYTES;
        let mut raw = [0u8; ENTRY_BYTES];
        raw.copy_from_slice(&self.sector[offset..offset + ENTRY_BYTES]);
        self.entries += 1;
        self.entry_in_sector += 1;
        if self.entry_in_sector >= entries_per_sector {
            self.sector_loaded = false;
            self.entry_in_sector = 0;
            self.sector_in_cluster += 1;
            if self.sector_in_cluster >= layout.sectors_per_cluster {
                self.sector_in_cluster = 0;
                self.run_cluster = self
                    .run_cluster
                    .checked_add(1)
                    .ok_or(Error::Corrupt("exFAT directory cluster overflow"))?;
                self.run_left -= 1;
                if self.run_left == 0 && !matches!(self.chain, Chain::Fat { .. }) {
                    // Next call fetches the next run or finishes.
                }
            }
        }
        Ok(Some(raw))
    }
}

#[derive(Default)]
struct PendingSet {
    active: bool,
    expected: usize,
    seen: usize,
    entries: [[u8; ENTRY_BYTES]; 1 + MAX_SECONDARY],
}

pub(crate) struct EntryIter {
    reader: DirReader,
    pending: PendingSet,
    done: bool,
}

impl EntryIter {
    pub(crate) fn new<D: BlockDevice>(fs: &mut ExFat<D>, spec: DirSpec) -> Result<Self, Error> {
        let chain = if spec.root {
            fs.root_chain()
        } else {
            fs.directory_chain(spec.first_cluster, spec.data_length, spec.no_fat_chain)?
        };
        Ok(Self {
            reader: DirReader::new(chain),
            pending: PendingSet::default(),
            done: false,
        })
    }

    pub(crate) fn next<D: BlockDevice>(
        &mut self,
        fs: &mut ExFat<D>,
    ) -> Result<Option<FileEntry>, Error> {
        if self.done {
            return Ok(None);
        }
        loop {
            let Some(raw) = self.reader.next(fs)? else {
                if self.pending.active {
                    return Err(Error::Corrupt("exFAT truncated entry set"));
                }
                self.done = true;
                return Ok(None);
            };
            let kind = raw[0];
            if kind == 0 {
                if self.pending.active {
                    return Err(Error::Corrupt("exFAT truncated entry set"));
                }
                self.done = true;
                return Ok(None);
            }
            if kind & 0x80 == 0 {
                // Deleted / unused entry.
                if self.pending.active {
                    return Err(Error::Corrupt("exFAT truncated entry set"));
                }
                continue;
            }
            if kind == ENTRY_FILE {
                if self.pending.active {
                    return Err(Error::Corrupt("exFAT truncated entry set"));
                }
                let count = raw[1] as usize;
                if count == 0 || count > MAX_SECONDARY {
                    return Err(Error::Corrupt("exFAT secondary count"));
                }
                self.pending.active = true;
                self.pending.expected = count;
                self.pending.seen = 0;
                self.pending.entries[0] = raw;
                continue;
            }
            if kind & 0x40 != 0 {
                if !self.pending.active {
                    // A cut while a set was being removed leaves its tail;
                    // the volume then says it is dirty.
                    if fs.layout.volume_flags & 0x0002 != 0 {
                        continue;
                    }
                    return Err(Error::Corrupt("exFAT secondary without primary"));
                }
                if self.pending.seen >= self.pending.expected {
                    return Err(Error::Corrupt("exFAT too many secondaries"));
                }
                let index = 1 + self.pending.seen;
                self.pending.entries[index] = raw;
                self.pending.seen += 1;
                if self.pending.seen == self.pending.expected {
                    let total = 1 + self.pending.expected;
                    let entry = finalize_set(fs, &self.pending.entries[..total])?;
                    self.pending.active = false;
                    return Ok(Some(entry));
                }
                continue;
            }
            // Other in-use primary entry (critical entries and unknown types).
            if self.pending.active {
                return Err(Error::Corrupt("exFAT truncated entry set"));
            }
        }
    }
}

pub(crate) fn set_checksum(entries: &[[u8; ENTRY_BYTES]]) -> u16 {
    let mut sum = 0u16;
    for (index, entry) in entries.iter().enumerate() {
        for (offset, &byte) in entry.iter().enumerate() {
            if index == 0 && matches!(offset, 2 | 3) {
                continue;
            }
            sum = ((sum & 1) << 15)
                .wrapping_add(sum >> 1)
                .wrapping_add(u16::from(byte));
        }
    }
    sum
}

pub(crate) fn finalize_set<D: BlockDevice>(
    fs: &mut ExFat<D>,
    entries: &[[u8; ENTRY_BYTES]],
) -> Result<FileEntry, Error> {
    if entries.len() < 3 || entries.len() > 1 + MAX_SECONDARY {
        return Err(Error::Corrupt("exFAT file entry set size"));
    }
    let primary = &entries[0];
    if primary[0] != ENTRY_FILE {
        return Err(Error::Corrupt("exFAT file entry type"));
    }
    let stored_checksum = u16_at(primary, 2);
    if set_checksum(entries) != stored_checksum {
        return Err(Error::Corrupt("exFAT set checksum mismatch"));
    }
    let stream = &entries[1];
    if stream[0] != ENTRY_STREAM {
        return Err(Error::Corrupt("exFAT missing stream extension"));
    }
    if entries[2..].iter().any(|entry| entry[0] != ENTRY_NAME) {
        return Err(Error::Corrupt("exFAT missing file name entry"));
    }
    let flags = stream[1];
    if flags & !0x03 != 0 {
        return Err(Error::Corrupt("exFAT stream flags"));
    }
    let no_fat_chain = flags & 0x02 != 0;
    let name_length = stream[3] as usize;
    if name_length == 0 || name_length > MAX_NAME_LENGTH {
        return Err(Error::Corrupt("exFAT file name length"));
    }
    let name_entries = name_length.div_ceil(NAME_UNITS_PER_ENTRY);
    if entries.len() - 2 != name_entries {
        return Err(Error::Corrupt("exFAT file name entry count"));
    }
    let mut utf16 = Vec::new();
    utf16
        .try_reserve_exact(name_length)
        .map_err(|_| Error::QuotaExceeded)?;
    for entry in &entries[2..] {
        for unit_index in 0..NAME_UNITS_PER_ENTRY {
            if utf16.len() == name_length {
                break;
            }
            let at = 2 + unit_index * 2;
            utf16.push(u16_at(entry, at));
        }
    }
    if utf16.contains(&0) {
        return Err(Error::Corrupt("exFAT null in file name"));
    }
    let name = decode_name(&utf16).ok_or(Error::Corrupt("exFAT invalid UTF-16 name"))?;
    let stored_hash = u16_at(stream, 4);
    if fs.upcase.name_hash(&utf16) != stored_hash {
        return Err(Error::Corrupt("exFAT name hash mismatch"));
    }
    let valid_data_length = u64_at(stream, 8);
    let first_cluster = u32_at(stream, 20);
    let data_length = u64_at(stream, 24);
    if valid_data_length > data_length {
        return Err(Error::Corrupt("exFAT valid data length past data length"));
    }
    let attributes = u16_at(primary, 4);
    let is_dir = attributes & ATTR_DIRECTORY != 0;
    let layout = fs.layout;
    let cluster_bytes = layout.cluster_bytes() as u64;
    let needed = data_length.div_ceil(cluster_bytes);
    if needed > u64::from(layout.cluster_count) {
        return Err(Error::Corrupt("exFAT data length past cluster heap"));
    }
    if is_dir && data_length == 0 {
        return Err(Error::Corrupt("exFAT directory data length zero"));
    }
    if needed > 0 {
        layout.check_cluster(first_cluster)?;
        if no_fat_chain {
            let end = u64::from(first_cluster)
                .checked_add(needed - 1)
                .ok_or(Error::Corrupt("exFAT contiguous stream overflow"))?;
            if end > u64::from(layout.last_cluster()) {
                return Err(Error::Corrupt("exFAT contiguous stream out of range"));
            }
        }
    } else if first_cluster != 0 {
        layout.check_cluster(first_cluster)?;
    }
    Ok(FileEntry {
        name,
        utf16,
        is_dir,
        first_cluster,
        data_length,
        valid_data_length,
        no_fat_chain,
    })
}

pub(crate) struct RootEntries {
    pub bitmaps: [Option<AllocationBitmap>; 2],
    pub upcase: Option<[u8; ENTRY_BYTES]>,
}

/// First pass over the root directory to find critical entries (Allocation
/// Bitmap 0x81 and Up-case Table 0x82) before file sets can be hash-checked.
pub(crate) fn scan_root_critical<D: BlockDevice>(fs: &mut ExFat<D>) -> Result<RootEntries, Error> {
    let mut reader = DirReader::new(fs.root_chain());
    let mut bitmap_raw: [Option<[u8; ENTRY_BYTES]>; 2] = [None, None];
    let mut upcase = None;
    while let Some(raw) = reader.next(fs)? {
        match raw[0] {
            0 => break,
            ENTRY_BITMAP => {
                let flags = raw[1];
                if flags & !1 != 0 {
                    return Err(Error::Corrupt("exFAT bitmap flags"));
                }
                let id = (flags & 1) as usize;
                if id >= fs.layout.fat_count as usize {
                    return Err(Error::Corrupt("exFAT bitmap identifier"));
                }
                if bitmap_raw[id].is_some() {
                    return Err(Error::Corrupt("exFAT duplicate bitmap entry"));
                }
                bitmap_raw[id] = Some(raw);
            }
            ENTRY_UPCASE => {
                if upcase.is_some() {
                    return Err(Error::Corrupt("exFAT duplicate upcase entry"));
                }
                upcase = Some(raw);
            }
            ENTRY_LABEL => {}
            ENTRY_FILE => {
                let count = raw[1] as usize;
                if count == 0 || count > MAX_SECONDARY {
                    return Err(Error::Corrupt("exFAT secondary count"));
                }
                for _ in 0..count {
                    if reader.next(fs)?.is_none() {
                        return Err(Error::Corrupt("exFAT truncated entry set"));
                    }
                }
            }
            kind if kind & 0x80 == 0 => {}
            _ => {}
        }
    }
    let mut bitmaps = [None, None];
    for raw in bitmap_raw.into_iter().flatten() {
        let parsed = AllocationBitmap::parse(fs.layout, &raw)?;
        bitmaps[parsed.identifier as usize] = Some(parsed);
    }
    Ok(RootEntries { bitmaps, upcase })
}

/// Validate and load a root Up-case Table entry (0x82).
pub(crate) fn load_upcase<D: BlockDevice>(
    fs: &mut ExFat<D>,
    raw: &[u8; ENTRY_BYTES],
) -> Result<UpCase, Error> {
    if raw[0] != ENTRY_UPCASE {
        return Err(Error::Corrupt("exFAT upcase entry type"));
    }
    let expected_checksum = u32_at(raw, 4);
    let first_cluster = u32_at(raw, 20);
    let data_length = u64_at(raw, 24);
    if !(2..=MAX_UPCASE_BYTES).contains(&data_length) || !data_length.is_multiple_of(2) {
        return Err(Error::Corrupt("exFAT upcase table length"));
    }
    let length =
        usize::try_from(data_length).map_err(|_| Error::Corrupt("exFAT upcase table length"))?;
    let layout = fs.layout;
    layout.check_cluster(first_cluster)?;
    let cluster_bytes = layout.cluster_bytes() as u64;
    let clusters = data_length.div_ceil(cluster_bytes);
    let end = u64::from(first_cluster)
        .checked_add(clusters - 1)
        .ok_or(Error::Corrupt("exFAT upcase extent overflow"))?;
    if end > u64::from(layout.last_cluster()) {
        return Err(Error::Corrupt("exFAT upcase table out of range"));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| Error::QuotaExceeded)?;
    bytes.resize(length, 0);
    fs.read_contiguous_into(first_cluster, &mut bytes)?;
    if table_checksum(&bytes) != expected_checksum {
        return Err(Error::Corrupt("exFAT upcase table checksum mismatch"));
    }
    UpCase::from_compressed(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_checksum_skips_only_primary_checksum_bytes() {
        let mut entries = [[0u8; 32]; 3];
        entries[0][0] = ENTRY_FILE;
        entries[0][1] = 2;
        entries[0][2] = 0x34;
        entries[0][3] = 0x12;
        entries[1][0] = ENTRY_STREAM;
        entries[2][0] = ENTRY_NAME;
        // Changing the stored checksum bytes themselves must not change it.
        let baseline = set_checksum(&entries);
        entries[0][2] = 0;
        entries[0][3] = 0;
        assert_eq!(set_checksum(&entries), baseline);
        entries[1][1] = 1;
        assert_ne!(set_checksum(&entries), baseline);
    }
}
