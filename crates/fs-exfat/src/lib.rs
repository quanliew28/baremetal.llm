//! exFAT `FileStore` over logical blocks: read-only [`ExFat`] (Phase 18 B)
//! and, only where the mount asks for it, [`ExFatRw`] (Phase 31).
//!
//! FROZEN CONTRACT (orchestrator, Phase 18): the public items below are the
//! interface other workstreams build against. Implementation is Agent 1's;
//! signature changes go through the orchestrator.
//!
//! - `ExFat::mount(device)` validates the boot region (incl. boot checksum)
//!   and geometry; any malformed metadata is an `Err`, never a panic.
//! - `probe(sector0)` is a cheap signature check for filesystem detection.
//! - `impl FileStore`: `list`, `size`, `read_at` (64-bit offsets, files larger
//!   than 4 GiB); every write operation returns `StorageError::ReadOnly` and never
//!   calls `BlockDevice::write_blocks`.
#![no_std]

extern crate alloc;

mod bitmap;
#[cfg(any(test, feature = "image-builder"))]
pub mod builder;
mod dir;
mod fat;
mod layout;
mod upcase;
mod write;

pub use write::{valid_write_name, CheckReport, ExFatRw, MAX_WRITE_NAME_UNITS};

use alloc::vec::Vec;
use bitmap::AllocationBitmap;
use block_device::{BlockDevice, BlockError};
use dir::{DirSpec, EntryIter, FileEntry};
use layout::Layout;
use storage_api::{DirEntry, FileStore, IoStats, StorageError, StoreInfo};
use upcase::UpCase;

pub(crate) const MAX_SECTOR: usize = 4096;
pub(crate) const MAX_REQUEST_BYTES: usize = 256 * 1024;
const FAT_CACHE_SECTORS: usize = 8;

/// Maps block device failures to the storage error vocabulary.
pub(crate) fn device_error(error: BlockError) -> StorageError {
    match error {
        BlockError::ReadOnly => StorageError::ReadOnly,
        BlockError::Timeout => StorageError::Device("block device timed out"),
        BlockError::NotReady => StorageError::Device("block device not ready"),
        BlockError::Io => StorageError::Device("block I/O failed"),
        BlockError::BadBuffer => StorageError::Device("block device rejected buffer"),
        BlockError::OutOfRange => StorageError::Device("block device rejected range"),
        BlockError::Unsupported => StorageError::Device("block operation unsupported"),
    }
}

/// True when `sector0` carries the exFAT boot signature (`"EXFAT   "` at
/// offset 3 and `0x55AA` at 510). Does not validate geometry.
pub fn probe(sector0: &[u8]) -> bool {
    sector0.len() >= 512 && &sector0[3..11] == b"EXFAT   " && sector0[510..512] == [0x55, 0xAA]
}

/// A mounted, read-only exFAT volume. Owns its device for the mount's life.
#[derive(Debug)]
pub struct ExFat<D> {
    device: D,
    layout: Layout,
    fat_data: Vec<u8>,
    fat_pages: [u64; FAT_CACHE_SECTORS],
    fat_valid: [bool; FAT_CACHE_SECTORS],
    fat_used: [u64; FAT_CACHE_SECTORS],
    fat_clock: u64,
    /// Incremented whenever cached volume metadata is dropped (refresh or
    /// remount in place). Chain validations and read cursors include it in
    /// their key so an equal-size replacement cannot reuse stale state.
    cache_epoch: u64,
    upcase: UpCase,
    bitmap: Option<AllocationBitmap>,
    free_scan: Option<Option<u64>>,
    validated: Option<(FileKey, u64, u32)>,
    read_cursor: Option<ReadCursor>,
    stats: IoStats,
}

/// Count one block-device read in `stats` and forward it to `device`.
pub(crate) fn counted_read<D: BlockDevice>(
    device: &mut D,
    stats: &mut IoStats,
    lba: u64,
    buf: &mut [u8],
) -> Result<(), BlockError> {
    stats.requests = stats.requests.saturating_add(1);
    stats.bytes = stats.bytes.saturating_add(buf.len() as u64);
    stats.max_request_bytes = stats.max_request_bytes.max(buf.len() as u64);
    device.read_blocks(lba, buf)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileKey {
    first_cluster: u32,
    data_length: u64,
    valid_data_length: u64,
    no_fat_chain: bool,
}

impl FileKey {
    fn from_entry(entry: &FileEntry) -> Self {
        Self {
            first_cluster: entry.first_cluster,
            data_length: entry.data_length,
            valid_data_length: entry.valid_data_length,
            no_fat_chain: entry.no_fat_chain,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ReadCursor {
    epoch: u64,
    key: FileKey,
    cluster: u32,
    index: u64,
}

#[derive(Clone, Copy, Debug)]
struct Run {
    first_cluster: u32,
    last_cluster: u32,
    start_index: u64,
    clusters: u64,
}

impl<D: BlockDevice> ExFat<D> {
    /// Mount a raw exFAT volume read-only.
    pub fn mount(mut device: D) -> Result<Self, StorageError> {
        let info = device.info();
        let mut stats = IoStats::default();
        let layout = layout::parse_boot_region(&mut device, &mut stats, info)?;
        let mut fat_data = Vec::new();
        fat_data
            .try_reserve_exact(FAT_CACHE_SECTORS * MAX_SECTOR)
            .map_err(|_| StorageError::QuotaExceeded)?;
        fat_data.resize(FAT_CACHE_SECTORS * MAX_SECTOR, 0);
        let mut fs = Self {
            device,
            layout,
            fat_data,
            fat_pages: [0; FAT_CACHE_SECTORS],
            fat_valid: [false; FAT_CACHE_SECTORS],
            fat_used: [0; FAT_CACHE_SECTORS],
            fat_clock: 0,
            cache_epoch: 0,
            upcase: UpCase::ascii_default(),
            bitmap: None,
            free_scan: None,
            validated: None,
            read_cursor: None,
            stats,
        };
        let root = dir::scan_root_critical(&mut fs)?;
        if let Some(raw) = root.upcase {
            fs.upcase = dir::load_upcase(&mut fs, &raw)?;
        }
        fs.bitmap = root.bitmaps[fs.layout.active_fat as usize];
        Ok(fs)
    }

    /// Give back the device.
    pub fn into_device(self) -> D {
        self.device
    }

    fn invalidate_caches(&mut self) {
        self.fat_valid = [false; FAT_CACHE_SECTORS];
        self.read_cursor = None;
        self.validated = None;
        self.free_scan = None;
        self.cache_epoch = self.cache_epoch.wrapping_add(1);
    }

    /// Drop every cache (FAT sectors, chain validation, read cursor, free
    /// space scan) and re-read boot geometry, root critical entries, the
    /// up-case table and the allocation bitmap from the backing device.
    /// Called on catalogue refresh so a same-size replacement is observed.
    pub fn refresh(&mut self) -> Result<(), StorageError> {
        let info = self.device.info();
        let layout = layout::parse_boot_region(&mut self.device, &mut self.stats, info)?;
        self.invalidate_caches();
        self.layout = layout;
        let root = dir::scan_root_critical(self)?;
        self.upcase = UpCase::ascii_default();
        if let Some(raw) = root.upcase {
            self.upcase = dir::load_upcase(self, &raw)?;
        }
        self.bitmap = root
            .bitmaps
            .get(self.layout.active_fat as usize)
            .copied()
            .flatten();
        Ok(())
    }

    fn resolve_dir(&mut self, dir: &str) -> Result<DirSpec, StorageError> {
        if dir.is_empty() {
            return Ok(DirSpec::root());
        }
        validate_store_path(dir)?;
        let mut spec = DirSpec::root();
        for component in dir.split('/') {
            let entry = self
                .lookup_entry(spec, component)?
                .ok_or(StorageError::NotFound)?;
            if !entry.is_dir {
                return Err(StorageError::NotFound);
            }
            spec = DirSpec::from_entry(&entry);
        }
        Ok(spec)
    }

    fn resolve_file(&mut self, path: &str) -> Result<FileEntry, StorageError> {
        validate_store_path(path)?;
        let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
        let dir = self.resolve_dir(parent)?;
        self.lookup_entry(dir, name)?
            .filter(|entry| !entry.is_dir)
            .ok_or(StorageError::NotFound)
    }

    fn lookup_entry(
        &mut self,
        dir: DirSpec,
        name: &str,
    ) -> Result<Option<FileEntry>, StorageError> {
        let mut units = Vec::new();
        units
            .try_reserve_exact(name.len())
            .map_err(|_| StorageError::QuotaExceeded)?;
        units.extend(name.encode_utf16());
        let mut iter = EntryIter::new(self, dir)?;
        while let Some(entry) = iter.next(self)? {
            if entry.name == name || self.upcase.eq_ignore_case(&entry.utf16, &units) {
                return Ok(Some(entry));
            }
        }
        Ok(None)
    }

    /// Validate the stream chain for a file entry, cached by file identity so
    /// repeated streaming reads do not re-walk the FAT.
    fn validate_file(&mut self, entry: &FileEntry) -> Result<u32, StorageError> {
        let key = FileKey::from_entry(entry);
        if let Some((cached, epoch, clusters)) = self.validated {
            if cached == key && epoch == self.cache_epoch {
                return Ok(clusters);
            }
        }
        let clusters = self.validate_stream_chain(
            entry.first_cluster,
            entry.data_length,
            entry.no_fat_chain,
            false,
        )?;
        self.validated = Some((key, self.cache_epoch, clusters));
        Ok(clusters)
    }

    fn size_entry(&mut self, entry: &FileEntry) -> Result<u64, StorageError> {
        self.validate_file(entry)?;
        Ok(entry.data_length)
    }

    /// Crate-local test-only accessor for on-disk names that are not
    /// representable through the frozen ASCII `FileStore` path contract
    /// (for example `模型.gguf`). Never part of the public API.
    #[cfg(test)]
    fn resolve_file_relaxed(&mut self, path: &str) -> Result<FileEntry, StorageError> {
        validate_relaxed_path(path)?;
        let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
        let dir = self.resolve_dir_relaxed(parent)?;
        self.lookup_entry(dir, name)?
            .filter(|entry| !entry.is_dir)
            .ok_or(StorageError::NotFound)
    }

    #[cfg(test)]
    fn resolve_dir_relaxed(&mut self, dir: &str) -> Result<DirSpec, StorageError> {
        if dir.is_empty() {
            return Ok(DirSpec::root());
        }
        validate_relaxed_path(dir)?;
        let mut spec = DirSpec::root();
        for component in dir.split('/') {
            let entry = self
                .lookup_entry(spec, component)?
                .ok_or(StorageError::NotFound)?;
            if !entry.is_dir {
                return Err(StorageError::NotFound);
            }
            spec = DirSpec::from_entry(&entry);
        }
        Ok(spec)
    }

    #[cfg(test)]
    fn size_relaxed(&mut self, path: &str) -> Result<u64, StorageError> {
        let entry = self.resolve_file_relaxed(path)?;
        self.size_entry(&entry)
    }

    #[cfg(test)]
    fn read_all_relaxed(&mut self, path: &str) -> Result<Vec<u8>, StorageError> {
        let size = self.size_relaxed(path)?;
        let len = usize::try_from(size).map_err(|_| StorageError::QuotaExceeded)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|_| StorageError::QuotaExceeded)?;
        out.resize(len, 0);
        let entry = self.resolve_file_relaxed(path)?;
        let mut done = 0;
        while done < len {
            let n = self.read_entry_at(&entry, done as u64, &mut out[done..])?;
            if n == 0 {
                return Err(StorageError::Corrupt("file shorter than its size"));
            }
            done += n;
        }
        Ok(out)
    }

    fn check_device_lba(&self, lba: u64, blocks: u64) -> Result<(), StorageError> {
        if blocks == 0
            || lba
                .checked_add(blocks)
                .is_none_or(|end| end > self.layout.volume_length)
        {
            return Err(StorageError::Corrupt("exFAT read outside volume"));
        }
        Ok(())
    }

    /// Read a linear device byte range, using one bounce block for unaligned
    /// head/tail sectors and direct multi-block reads capped at
    /// [`MAX_REQUEST_BYTES`] for the whole-block middle.
    fn read_device_range(
        &mut self,
        mut offset: u64,
        mut dst: &mut [u8],
    ) -> Result<(), StorageError> {
        if dst.is_empty() {
            return Ok(());
        }
        let block_bytes = self.layout.bytes;
        let block_u64 = block_bytes as u64;
        let mut bounce = [0u8; MAX_SECTOR];
        let misalign = (offset % block_u64) as usize;
        if misalign != 0 {
            let take = dst.len().min(block_bytes - misalign);
            let lba = offset / block_u64;
            self.check_device_lba(lba, 1)?;
            counted_read(
                &mut self.device,
                &mut self.stats,
                lba,
                &mut bounce[..block_bytes],
            )
            .map_err(device_error)?;
            dst[..take].copy_from_slice(&bounce[misalign..misalign + take]);
            offset += take as u64;
            dst = &mut dst[take..];
            if dst.is_empty() {
                return Ok(());
            }
        }
        let mut lba = offset / block_u64;
        let full_blocks = dst.len() / block_bytes;
        let full_bytes = full_blocks * block_bytes;
        if full_blocks != 0 {
            let max_blocks = (MAX_REQUEST_BYTES / block_bytes).max(1);
            let mut done = 0usize;
            while done < full_bytes {
                let blocks = ((full_bytes - done) / block_bytes).min(max_blocks);
                let n = blocks * block_bytes;
                self.check_device_lba(lba, blocks as u64)?;
                counted_read(
                    &mut self.device,
                    &mut self.stats,
                    lba,
                    &mut dst[done..done + n],
                )
                .map_err(device_error)?;
                lba += blocks as u64;
                done += n;
            }
            dst = &mut dst[full_bytes..];
        }
        if !dst.is_empty() {
            self.check_device_lba(lba, 1)?;
            counted_read(
                &mut self.device,
                &mut self.stats,
                lba,
                &mut bounce[..block_bytes],
            )
            .map_err(device_error)?;
            dst.copy_from_slice(&bounce[..dst.len()]);
        }
        Ok(())
    }

    fn read_run(
        &mut self,
        run: Run,
        request_offset: u64,
        request_count: usize,
        buf: &mut [u8],
    ) -> Result<(), StorageError> {
        let cluster_bytes = self.layout.cluster_bytes() as u64;
        let block_bytes = self.layout.bytes as u64;
        let run_start = run
            .start_index
            .checked_mul(cluster_bytes)
            .ok_or(StorageError::Corrupt("exFAT run offset overflow"))?;
        let run_end = run
            .start_index
            .checked_add(run.clusters)
            .and_then(|index| index.checked_mul(cluster_bytes))
            .ok_or(StorageError::Corrupt("exFAT run offset overflow"))?;
        let request_end = request_offset
            .checked_add(request_count as u64)
            .ok_or(StorageError::Corrupt("exFAT request offset overflow"))?;
        let from = request_offset.max(run_start);
        let to = request_end.min(run_end);
        if from >= to {
            return Ok(());
        }
        let dest = (from - request_offset) as usize;
        let len = (to - from) as usize;
        let lba = self.layout.cluster_lba(run.first_cluster)?;
        let device_offset = lba
            .checked_mul(block_bytes)
            .and_then(|base| base.checked_add(from - run_start))
            .ok_or(StorageError::Corrupt("exFAT run address overflow"))?;
        self.read_device_range(device_offset, &mut buf[dest..dest + len])
    }

    fn read_entry_at(
        &mut self,
        entry: &FileEntry,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, StorageError> {
        let key = FileKey::from_entry(entry);
        let count = entry
            .data_length
            .saturating_sub(offset)
            .min(buf.len() as u64) as usize;
        let key_validated = matches!(self.validated, Some((cached, epoch, _)) if cached == key && epoch == self.cache_epoch);
        if count == 0 {
            if !key_validated {
                self.validate_file(entry)?;
            }
            return Ok(0);
        }
        if offset >= entry.valid_data_length {
            if !key_validated {
                self.validate_file(entry)?;
            }
            buf[..count].fill(0);
            return Ok(count);
        }
        let valid_len = (entry.valid_data_length - offset).min(count as u64) as usize;
        if valid_len < count {
            buf[valid_len..count].fill(0);
        }
        let layout = self.layout;
        let cluster_bytes = layout.cluster_bytes() as u64;
        let target_index = offset / cluster_bytes;
        let last_byte = offset
            .checked_add(valid_len as u64 - 1)
            .ok_or(StorageError::Corrupt("exFAT request offset overflow"))?;
        let end_index = last_byte / cluster_bytes;
        let first = entry.first_cluster;
        let no_fat_chain = entry.no_fat_chain;
        let needed = entry.data_length.div_ceil(cluster_bytes);
        if needed > u64::from(layout.cluster_count) {
            return Err(StorageError::Corrupt(
                "exFAT stream larger than cluster heap",
            ));
        }
        let needed_clusters = needed as u32;

        if no_fat_chain {
            if !key_validated {
                self.validate_file(entry)?;
            }
            let start_span = u32::try_from(target_index)
                .map_err(|_| StorageError::Corrupt("exFAT contiguous run overflow"))?;
            let end_span = u32::try_from(end_index)
                .map_err(|_| StorageError::Corrupt("exFAT contiguous run overflow"))?;
            let run_first = first
                .checked_add(start_span)
                .ok_or(StorageError::Corrupt("exFAT contiguous run overflow"))?;
            let last_cluster = first
                .checked_add(end_span)
                .ok_or(StorageError::Corrupt("exFAT contiguous run overflow"))?;
            layout.check_cluster(run_first)?;
            if last_cluster > layout.last_cluster() {
                return Err(StorageError::Corrupt("exFAT contiguous run out of range"));
            }
            let run_clusters = end_index - target_index + 1;
            let run = Run {
                first_cluster: run_first,
                last_cluster,
                start_index: target_index,
                clusters: run_clusters,
            };
            self.read_run(run, offset, valid_len, buf)?;
            self.read_cursor = Some(ReadCursor {
                epoch: self.cache_epoch,
                key,
                cluster: last_cluster,
                index: end_index,
            });
            return Ok(count);
        }

        let (mut current_cluster, mut current_index, full_validate) = if key_validated {
            match self.read_cursor {
                Some(cursor) if cursor.epoch == self.cache_epoch && cursor.key == key => {
                    if cursor.index > target_index {
                        (first, 0, false)
                    } else {
                        (cursor.cluster, cursor.index, false)
                    }
                }
                _ => (first, 0, false),
            }
        } else {
            (first, 0, true)
        };
        layout.check_cluster(current_cluster)?;

        let mut run: Option<Run> = None;
        let mut saved_cluster = current_cluster;
        let mut saved_index = current_index;
        let mut checkpoint = first;
        let mut interval = 1u64;
        let mut distance = 0u64;
        let mut chain_len = 1u64;

        loop {
            if current_index >= target_index && current_index <= end_index {
                layout.check_cluster(current_cluster)?;
                let extend = run.is_some_and(|run| {
                    run.start_index + run.clusters == current_index
                        && run.last_cluster.checked_add(1) == Some(current_cluster)
                });
                if extend {
                    if let Some(run) = run.as_mut() {
                        run.clusters += 1;
                        run.last_cluster = current_cluster;
                    }
                } else {
                    if let Some(run) = run.take() {
                        self.read_run(run, offset, valid_len, buf)?;
                    }
                    run = Some(Run {
                        first_cluster: current_cluster,
                        last_cluster: current_cluster,
                        start_index: current_index,
                        clusters: 1,
                    });
                }
                if current_index == end_index {
                    if let Some(run) = run.take() {
                        self.read_run(run, offset, valid_len, buf)?;
                    }
                    saved_cluster = current_cluster;
                    saved_index = current_index;
                }
            }

            if !full_validate && current_index == end_index {
                break;
            }

            let next = self.next_cluster(current_cluster)?;
            if full_validate {
                match next {
                    Some(next) => {
                        chain_len = chain_len
                            .checked_add(1)
                            .ok_or(StorageError::Corrupt("exFAT FAT chain loop"))?;
                        if chain_len > u64::from(layout.cluster_count) {
                            return Err(StorageError::Corrupt("exFAT FAT chain loop"));
                        }
                        distance += 1;
                        if next == checkpoint {
                            return Err(StorageError::Corrupt("exFAT FAT chain loop"));
                        }
                        if distance == interval {
                            checkpoint = next;
                            interval = interval.saturating_mul(2);
                            distance = 0;
                        }
                        current_cluster = next;
                        current_index += 1;
                    }
                    None => {
                        if chain_len < needed {
                            return Err(StorageError::Corrupt(
                                "exFAT FAT chain shorter than stream",
                            ));
                        }
                        break;
                    }
                }
            } else {
                let next =
                    next.ok_or(StorageError::Corrupt("exFAT FAT chain shorter than stream"))?;
                current_cluster = next;
                current_index += 1;
            }
        }
        if full_validate {
            self.validated = Some((key, self.cache_epoch, needed_clusters));
        }
        self.read_cursor = Some(ReadCursor {
            epoch: self.cache_epoch,
            key,
            cluster: saved_cluster,
            index: saved_index,
        });
        Ok(count)
    }
}

/// Store path validation follows the frozen `storage-api` contract exactly:
/// non-empty `/`-separated ASCII components of `[A-Za-z0-9._-]`, no `.`/`..`,
/// at most 255 bytes total. On-disk names may still be listed as UTF-8.
fn validate_store_path(path: &str) -> Result<(), StorageError> {
    storage_api::validate_path(path)
}

/// Test-only relaxed validator used to reach on-disk Unicode names that the
/// frozen `FileStore` contract rejects as arguments.
#[cfg(test)]
fn validate_relaxed_path(path: &str) -> Result<(), StorageError> {
    if path.is_empty() || path.len() > 4096 {
        return Err(StorageError::BadPath);
    }
    for component in path.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return Err(StorageError::BadPath);
        }
        let units = component.encode_utf16().count();
        if units == 0 || units > 255 {
            return Err(StorageError::BadPath);
        }
    }
    Ok(())
}

impl<D: BlockDevice> FileStore for ExFat<D> {
    fn info(&mut self) -> StoreInfo {
        let cluster_bytes = self.layout.cluster_bytes() as u64;
        if self.free_scan.is_none() {
            let scanned = match self.bitmap {
                Some(bitmap) => self.count_free_clusters(bitmap).ok(),
                None => None,
            };
            self.free_scan = Some(scanned);
        }
        StoreInfo {
            total_bytes: Some(u64::from(self.layout.cluster_count).saturating_mul(cluster_bytes)),
            free_bytes: self
                .free_scan
                .flatten()
                .map(|clusters| clusters.saturating_mul(cluster_bytes)),
            read_only: true,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        let spec = if dir.is_empty() {
            DirSpec::root()
        } else {
            validate_store_path(dir)?;
            self.resolve_dir(dir)?
        };
        let mut iter = EntryIter::new(self, spec)?;
        let mut list = Vec::new();
        while let Some(entry) = iter.next(self)? {
            list.try_reserve(1)
                .map_err(|_| StorageError::QuotaExceeded)?;
            let size = if entry.is_dir { 0 } else { entry.data_length };
            list.push(DirEntry {
                name: entry.name,
                size,
                is_dir: entry.is_dir,
            });
        }
        Ok(list)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        let entry = self.resolve_file(path)?;
        self.size_entry(&entry)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.stats.read_calls = self.stats.read_calls.saturating_add(1);
        let entry = self.resolve_file(path)?;
        self.read_entry_at(&entry, offset, buf)
    }

    fn write_atomic(&mut self, _path: &str, _data: &[u8]) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
    fn remove(&mut self, _path: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }
    fn create_dir_all(&mut self, _dir: &str) -> Result<(), StorageError> {
        Err(StorageError::ReadOnly)
    }

    fn io_stats(&self) -> Option<IoStats> {
        Some(self.stats)
    }

    fn refresh(&mut self) -> Result<(), StorageError> {
        ExFat::refresh(self)
    }
}

#[cfg(test)]
mod integration_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use block_device::MemBlockDevice;

    #[test]
    fn probe_checks_signature_only() {
        let mut sector = [0u8; 512];
        sector[3..11].copy_from_slice(b"EXFAT   ");
        sector[510..512].copy_from_slice(&[0x55, 0xaa]);
        assert!(probe(&sector));
        sector[510] = 0;
        assert!(!probe(&sector));
        assert!(!probe(&sector[..256]));
    }

    #[test]
    fn path_validation_matches_frozen_storage_api_ascii_contract() {
        for good in ["models/qwen.gguf", "a", "a-b_c.0", "models/nested/deep.txt"] {
            assert!(validate_store_path(good).is_ok(), "{good}");
            assert!(storage_api::validate_path(good).is_ok(), "{good}");
        }
        let long_component = "a".repeat(256);
        let long_path = format!("models/{}/x", "a".repeat(250));
        for bad in [
            "",
            "/a",
            "a/",
            "a//b",
            "../x",
            "a/./b",
            "a b",
            "a:b",
            "a\\b",
            "models/模型.gguf",
            "models/Ünïcode.txt",
            "ü".repeat(300).as_str(),
            long_component.as_str(),
            long_path.as_str(),
        ] {
            assert_eq!(
                validate_store_path(bad),
                Err(StorageError::BadPath),
                "{bad}"
            );
            assert_eq!(
                validate_store_path(bad),
                storage_api::validate_path(bad),
                "{bad}"
            );
        }
    }

    #[test]
    fn mount_rejects_blank_and_tiny_devices() {
        let mut small = [0u8; 512 * 4];
        assert!(matches!(
            ExFat::mount(MemBlockDevice::new(&mut small, 512)),
            Err(StorageError::Corrupt(_))
        ));
        let mut bytes = [0u8; 512];
        assert!(matches!(
            ExFat::mount(MemBlockDevice::new(&mut bytes, 512)),
            Err(StorageError::Corrupt(_))
        ));
    }
}
