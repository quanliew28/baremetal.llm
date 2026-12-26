//! FAT32 FileStore over logical blocks. See `docs/phase17/filesystem.md` for
//! publication barriers and the recovery model.
#![no_std]

extern crate alloc;

mod dir;
mod fat;
mod long;

pub use long::{fold, same_name, valid_name, LongError, WriteHandle, MAX_NAME_UNITS};

use alloc::collections::BTreeSet;
use alloc::vec::Vec;
use block_device::{BlockDevice, BlockError};
use dir::{Entries, Entry};
use fat::{set_u32, u32_at, Layout, BAD_CLUSTER, CLEAN, MASK};
use storage_api::{validate_path, DirEntry, FileStore, IoStats, StorageError as Error, StoreInfo};

const MAX_SECTOR: usize = 4096;
pub(crate) const MAX_REQUEST_BYTES: usize = 256 * 1024;
const FAT_CACHE_SECTORS: usize = 8;
type Sector = [u8; MAX_SECTOR];

/// A mounted FAT32 volume. Owns its backing device for the life of the mount.
#[derive(Debug)]
pub struct Fat32<D> {
    device: D,
    layout: Layout,
    fat_data: Vec<u8>,
    fat_pages: [u32; FAT_CACHE_SECTORS],
    fat_valid: [bool; FAT_CACHE_SECTORS],
    fat_used: [u64; FAT_CACHE_SECTORS],
    fat_clock: u64,
    /// Incremented whenever cached volume metadata is dropped (writes,
    /// refresh, remount in place). Read cursors and any other derived cache
    /// entries include this epoch, so an equal-size replacement can never
    /// reuse a position cached for the previous file contents.
    cache_epoch: u64,
    next_free: u32,
    needs_recovery: bool,
    /// Files being written in pieces; see `long`.
    writers: Vec<long::Writer>,
    last_writer: u32,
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

#[derive(Clone, Copy, Debug)]
struct ReadCursor {
    epoch: u64,
    first: u32,
    size: u32,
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

fn device_error(error: BlockError) -> Error {
    match error {
        BlockError::ReadOnly => Error::ReadOnly,
        BlockError::Timeout => Error::Device("block device timed out"),
        BlockError::NotReady => Error::Device("block device not ready"),
        BlockError::Io => Error::Device("block I/O failed"),
        BlockError::BadBuffer => Error::Device("block device rejected buffer"),
        BlockError::OutOfRange => Error::Device("block device rejected range"),
        BlockError::Unsupported => Error::Device("block operation unsupported"),
    }
}

impl<D: BlockDevice> Fat32<D> {
    /// Mount a raw FAT32 volume. The BPB sector size must match the device's
    /// logical block size. Writable dirty volumes are recovered before use.
    pub fn mount(mut device: D) -> Result<Self, Error> {
        let info = device.info();
        if !matches!(info.block_size, 512 | 1024 | 2048 | 4096) {
            return Err(Error::Unsupported);
        }
        let mut boot = [0; MAX_SECTOR];
        let mut stats = IoStats::default();
        counted_read(
            &mut device,
            &mut stats,
            0,
            &mut boot[..info.block_size as usize],
        )
        .map_err(device_error)?;
        let layout = Layout::parse(&boot, info)?;
        let mut fat_data = Vec::new();
        fat_data
            .try_reserve_exact(FAT_CACHE_SECTORS * MAX_SECTOR)
            .map_err(|_| Error::QuotaExceeded)?;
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
            next_free: 2,
            needs_recovery: false,
            writers: Vec::new(),
            last_writer: 0,
            read_cursor: None,
            stats,
        };
        let flags = fs.fat_entry(1)?;
        if fs.fat_entry(0)? != (0x0fff_ff00 | u32::from(boot[21]))
            || flags & 0x03ff_ffff != 0x03ff_ffff
        {
            return Err(Error::Corrupt("FAT32 reserved entries"));
        }
        fs.chain_len(layout.root)?;
        if flags & CLEAN == 0 && !info.read_only {
            fs.needs_recovery = true;
            fs.recover()?;
        }
        Ok(fs)
    }

    /// Return the device. A failed update may require recovery on the next mount.
    pub fn into_device(self) -> D {
        self.device
    }

    /// Drop cached volume metadata and re-read the BPB and FAT root entries
    /// from the backing device. Call after the volume may have been changed
    /// outside this mount (catalogue refresh, host tool rewriting the image).
    pub fn refresh(&mut self) -> Result<(), Error> {
        let info = self.device.info();
        if !matches!(info.block_size, 512 | 1024 | 2048 | 4096) {
            return Err(Error::Unsupported);
        }
        let mut boot = [0; MAX_SECTOR];
        counted_read(
            &mut self.device,
            &mut self.stats,
            0,
            &mut boot[..info.block_size as usize],
        )
        .map_err(device_error)?;
        let layout = Layout::parse(&boot, info)?;
        self.invalidate_caches();
        self.layout = layout;
        self.next_free = 2;
        let flags = self.fat_entry(1)?;
        if self.fat_entry(0)? != (0x0fff_ff00 | u32::from(boot[21]))
            || flags & 0x03ff_ffff != 0x03ff_ffff
        {
            return Err(Error::Corrupt("FAT32 reserved entries"));
        }
        self.chain_len(self.layout.root)?;
        Ok(())
    }

    fn directory(&mut self, path: &str) -> Result<u32, Error> {
        let mut dir = self.layout.root;
        if !path.is_empty() {
            for name in path.split('/') {
                let entry = self
                    .lookup(dir, name)?
                    .filter(Entry::is_dir)
                    .ok_or(Error::NotFound)?;
                dir = entry.cluster();
                self.layout.check_cluster(dir)?;
            }
        }
        Ok(dir)
    }

    fn parent<'a>(&mut self, path: &'a str) -> Result<(u32, &'a str), Error> {
        validate_path(path)?;
        let (parent, name) = path.rsplit_once('/').unwrap_or(("", path));
        Ok((self.directory(parent)?, name))
    }

    fn file(&mut self, path: &str) -> Result<Entry, Error> {
        let (dir, name) = self.parent(path)?;
        self.lookup(dir, name)?
            .filter(|entry| !entry.is_dir())
            .ok_or(Error::NotFound)
    }

    fn check_file_chain(&mut self, entry: &Entry) -> Result<(), Error> {
        let first = entry.cluster();
        let count = if first == 0 {
            0
        } else {
            self.chain_len(first)?
        };
        if u64::from(count) * (self.layout.cluster_bytes() as u64) < u64::from(entry.size()) {
            return Err(Error::Corrupt("FAT file chain too short"));
        }
        Ok(())
    }

    fn mark_chain(&mut self, first: u32, reachable: &mut [u8]) -> Result<u32, Error> {
        let mut cluster = first;
        let mut count = 0;
        loop {
            self.layout.check_cluster(cluster)?;
            let bits = &mut reachable[cluster as usize / 8];
            let mask = 1 << (cluster % 8);
            if *bits & mask != 0 {
                return Err(Error::Corrupt("FAT cluster loop or cross-link"));
            }
            *bits |= mask;
            count += 1;
            match self.next_cluster(cluster)? {
                Some(next) => cluster = next,
                None => return Ok(count),
            }
        }
    }

    /// Every entry of every directory, each directory once.
    fn all_entries(&mut self) -> Result<Vec<Entry>, Error> {
        let mut all = Vec::new();
        let mut seen = BTreeSet::new();
        let mut dirs = alloc::vec![self.layout.root];
        while let Some(dir) = dirs.pop() {
            if !seen.insert(dir) {
                continue;
            }
            let mut entries = Entries::new(self, dir)?;
            while let Some(entry) = entries.next(self, true)? {
                if entry.is_dir() {
                    dirs.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                    dirs.push(entry.cluster());
                }
                all.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                all.push(entry);
            }
        }
        Ok(all)
    }

    /// Ends a move that was cut off: where a marked entry and an unmarked one
    /// have one chain, the unmarked one is the old name and goes. Marks are
    /// cleared last, so that a cut in here can be taken up again.
    fn settle_moves(&mut self) -> Result<(), Error> {
        let all = self.all_entries()?;
        for new in all.iter().filter(|e| e.moved() && e.cluster() != 0) {
            for old in &all {
                if !old.moved()
                    && old.cluster() == new.cluster()
                    && old.size() == new.size()
                    && old.is_dir() == new.is_dir()
                {
                    self.retire(old)?;
                }
            }
        }
        self.flush()?;
        for new in all.iter().filter(|e| e.moved()) {
            self.clear_moved(new.slot)?;
        }
        Ok(())
    }

    fn recover(&mut self) -> Result<(), Error> {
        self.settle_moves()?;
        let mut reachable = Vec::new();
        let bytes = (self.layout.last_cluster as usize + 1).div_ceil(8);
        reachable
            .try_reserve_exact(bytes)
            .map_err(|_| Error::QuotaExceeded)?;
        reachable.resize(bytes, 0);
        let mut dirs = alloc::vec![self.layout.root];
        self.mark_chain(self.layout.root, &mut reachable)?;
        // Chains of files still being written are not lost.
        for at in 0..self.writers.len() {
            let first = self.writers[at].first;
            if first != 0 {
                self.mark_chain(first, &mut reachable)?;
            }
        }
        while let Some(dir) = dirs.pop() {
            let mut entries = Entries::new(self, dir)?;
            while let Some(entry) = entries.next(self, true)? {
                let first = entry.cluster();
                let count = if first == 0 && !entry.is_dir() {
                    0
                } else {
                    self.mark_chain(first, &mut reachable)?
                };
                if entry.is_dir() {
                    // A move that was cut off may have left `..` behind.
                    self.set_parent(first, dir)?;
                    dirs.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                    dirs.push(first);
                } else if u64::from(count) * (self.layout.cluster_bytes() as u64)
                    < u64::from(entry.size())
                {
                    return Err(Error::Corrupt("FAT file chain too short"));
                }
            }
        }
        self.invalidate_fsinfo()?;
        self.flush()?;
        let entries_per_page = (self.layout.bytes / 4) as u32;
        for page in 0..=self.layout.last_cluster / entries_per_page {
            let mut sector = self.copy_fat_page(page)?;
            let first = page * entries_per_page;
            let last = self.layout.last_cluster.min(first + entries_per_page - 1);
            let mut changed = false;
            for cluster in first.max(2)..=last {
                let offset = ((cluster - first) * 4) as usize;
                let value = u32_at(&sector, offset);
                if reachable[cluster as usize / 8] & (1 << (cluster % 8)) == 0
                    && !matches!(value & MASK, 0 | BAD_CLUSTER)
                {
                    set_u32(&mut sector, offset, value & !MASK);
                    changed = true;
                }
            }
            if changed {
                self.write_fat_page(page, &sector)?;
            } else {
                self.repair_mirrors(page, &sector)?;
            }
        }
        self.finish()
    }

    fn update(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.invalidate_caches();
        self.read_cursor = None;
        self.begin()?;
        let result = match operation(self) {
            Ok(()) => self.finish(),
            Err(Error::QuotaExceeded) => {
                self.recover()?;
                Err(Error::QuotaExceeded)
            }
            Err(error) => Err(error),
        };
        self.invalidate_caches();
        self.read_cursor = None;
        result
    }

    /// Atomically install `size` bytes from a streaming source. `fill` must
    /// fill each supplied buffer or return an error. An interrupted update
    /// leaves the previous file reachable and the partial chain recoverable.
    pub fn write_from(
        &mut self,
        path: &str,
        size: u64,
        mut fill: impl FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let size = u32::try_from(size).map_err(|_| Error::QuotaExceeded)?;
        let (dir, name) = self.parent(path)?;
        let old = self.lookup(dir, name)?;
        if let Some(entry) = &old {
            if entry.is_dir() {
                return Err(Error::BadPath);
            }
            if entry.read_only() {
                return Err(Error::ReadOnly);
            }
            self.check_file_chain(entry)?;
        }
        self.update(|fs| {
            let first = fs.write_chain(size, &mut fill)?;
            fs.flush()?;
            if let Some(entry) = &old {
                fs.publish_replace(entry, first, size)?;
                fs.free_chain(entry.cluster())
            } else {
                fs.publish_new(dir, name, first, size, false)
            }
        })
    }

    fn write_chain(
        &mut self,
        mut size: u32,
        fill: &mut impl FnMut(&mut [u8]) -> Result<(), Error>,
    ) -> Result<u32, Error> {
        let mut buffer = [0; MAX_SECTOR];
        let mut first = 0;
        let mut previous = 0;
        let bytes = self.layout.bytes;
        while size != 0 {
            let cluster = self.allocate()?;
            if previous != 0 {
                self.set_fat_entry(previous, cluster)?;
            } else {
                first = cluster;
            }
            previous = cluster;
            let mut lba = self.layout.cluster_lba(cluster)?;
            let mut remaining = self.layout.cluster_bytes().min(size as usize);
            size -= remaining as u32;
            while remaining != 0 {
                let count = buffer.len().min(remaining);
                let padded = count.next_multiple_of(bytes);
                fill(&mut buffer[..count])?;
                buffer[count..padded].fill(0);
                self.device
                    .write_blocks(u64::from(lba), &buffer[..padded])
                    .map_err(device_error)?;
                lba += (padded / bytes) as u32;
                remaining -= count;
            }
        }
        Ok(first)
    }

    fn check_device_lba(&self, lba: u64, blocks: u64) -> Result<(), Error> {
        if blocks == 0
            || lba
                .checked_add(blocks)
                .is_none_or(|end| end > u64::from(self.layout.total_sectors))
        {
            return Err(Error::Corrupt("FAT read outside volume"));
        }
        Ok(())
    }

    /// Read a linear device byte range, using one bounce block for unaligned
    /// head/tail sectors and direct multi-block reads capped at
    /// [`MAX_REQUEST_BYTES`] for the whole-block middle.
    fn read_device_range(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), Error> {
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
    ) -> Result<(), Error> {
        let cluster_bytes = self.layout.cluster_bytes() as u64;
        let block_bytes = self.layout.bytes as u64;
        let run_start = run
            .start_index
            .checked_mul(cluster_bytes)
            .ok_or(Error::Corrupt("FAT run offset overflow"))?;
        let run_end = run
            .start_index
            .checked_add(run.clusters)
            .and_then(|index| index.checked_mul(cluster_bytes))
            .ok_or(Error::Corrupt("FAT run offset overflow"))?;
        let request_end = request_offset
            .checked_add(request_count as u64)
            .ok_or(Error::Corrupt("FAT request offset overflow"))?;
        let from = request_offset.max(run_start);
        let to = request_end.min(run_end);
        if from >= to {
            return Ok(());
        }
        let dest = (from - request_offset) as usize;
        let len = (to - from) as usize;
        let lba = u64::from(self.layout.cluster_lba(run.first_cluster)?);
        let device_offset = lba
            .checked_mul(block_bytes)
            .and_then(|base| base.checked_add(from - run_start))
            .ok_or(Error::Corrupt("FAT run address overflow"))?;
        self.read_device_range(device_offset, &mut buf[dest..dest + len])
    }

    fn read_file_range(
        &mut self,
        entry: &Entry,
        offset: u64,
        count: usize,
        buf: &mut [u8],
    ) -> Result<(), Error> {
        let first = entry.cluster();
        let size = entry.size();
        let cluster_bytes = self.layout.cluster_bytes() as u64;
        let target_index = offset / cluster_bytes;
        let last_byte = offset
            .checked_add(count as u64 - 1)
            .ok_or(Error::Corrupt("FAT request offset overflow"))?;
        let end_index = last_byte / cluster_bytes;
        let (mut current_cluster, mut current_index, full_validate) = match self.read_cursor {
            Some(cursor)
                if cursor.epoch == self.cache_epoch
                    && cursor.first == first
                    && cursor.size == size =>
            {
                let (cluster, index) = if cursor.index > target_index {
                    (first, 0)
                } else {
                    (cursor.cluster, cursor.index)
                };
                (cluster, index, false)
            }
            _ => (first, 0, true),
        };
        if full_validate {
            if first == 0 {
                return Err(Error::Corrupt("FAT file chain too short"));
            }
            self.layout.check_cluster(first)?;
        } else {
            self.layout.check_cluster(current_cluster)?;
        }

        let mut run: Option<Run> = None;
        let mut saved_cluster = current_cluster;
        let mut saved_index = current_index;
        let mut checkpoint = first;
        let mut interval = 1u64;
        let mut distance = 0u64;
        let mut chain_len = 1u64;

        loop {
            if current_index >= target_index && current_index <= end_index {
                self.layout.check_cluster(current_cluster)?;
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
                        self.read_run(run, offset, count, buf)?;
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
                        self.read_run(run, offset, count, buf)?;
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
                            .ok_or(Error::Corrupt("FAT cluster loop"))?;
                        distance += 1;
                        if next == checkpoint || chain_len >= u64::from(self.layout.last_cluster) {
                            return Err(Error::Corrupt("FAT cluster loop"));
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
                        let needed = u64::from(size).div_ceil(cluster_bytes);
                        if chain_len < needed {
                            return Err(Error::Corrupt("FAT file chain too short"));
                        }
                        break;
                    }
                }
            } else {
                let next = next.ok_or(Error::Corrupt("FAT file chain too short"))?;
                current_cluster = next;
                current_index += 1;
                debug_assert!(current_index <= end_index);
            }
        }
        self.read_cursor = Some(ReadCursor {
            epoch: self.cache_epoch,
            first,
            size,
            cluster: saved_cluster,
            index: saved_index,
        });
        Ok(())
    }
}

impl<D: BlockDevice> FileStore for Fat32<D> {
    fn info(&mut self) -> StoreInfo {
        let cluster_bytes = self.layout.cluster_bytes() as u64;
        StoreInfo {
            total_bytes: Some(u64::from(self.layout.last_cluster - 1) * cluster_bytes),
            free_bytes: self.free_clusters().ok().map(|free| free * cluster_bytes),
            read_only: self.device.info().read_only,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, Error> {
        if !dir.is_empty() {
            validate_path(dir)?;
        }
        let dir = self.directory(dir)?;
        let mut iter = Entries::new(self, dir)?;
        let mut list = Vec::new();
        while let Some(entry) = iter.next(self, false)? {
            if validate_path(&entry.name).is_ok() {
                list.try_reserve(1).map_err(|_| Error::QuotaExceeded)?;
                let is_dir = entry.is_dir();
                let size = if is_dir { 0 } else { u64::from(entry.size()) };
                list.push(DirEntry {
                    name: entry.name,
                    is_dir,
                    size,
                });
            }
        }
        Ok(list)
    }

    fn size(&mut self, path: &str) -> Result<u64, Error> {
        let entry = self.file(path)?;
        self.check_file_chain(&entry)?;
        Ok(u64::from(entry.size()))
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, Error> {
        self.stats.read_calls = self.stats.read_calls.saturating_add(1);
        let entry = self.file(path)?;
        let size = entry.size();
        let count = u64::from(size).saturating_sub(offset).min(buf.len() as u64) as usize;
        if count == 0 {
            return Ok(0);
        }
        self.read_file_range(&entry, offset, count, buf)?;
        Ok(count)
    }

    fn write_atomic(&mut self, path: &str, mut data: &[u8]) -> Result<(), Error> {
        self.write_from(path, data.len() as u64, |out| {
            let (chunk, rest) = data.split_at(out.len());
            out.copy_from_slice(chunk);
            data = rest;
            Ok(())
        })
    }

    fn remove(&mut self, path: &str) -> Result<(), Error> {
        let entry = self.file(path)?;
        if entry.read_only() {
            return Err(Error::ReadOnly);
        }
        self.check_file_chain(&entry)?;
        self.update(|fs| {
            fs.retire(&entry)?;
            fs.free_chain(entry.cluster())
        })
    }

    fn create_dir_all(&mut self, path: &str) -> Result<(), Error> {
        validate_path(path)?;
        let mut dir = self.layout.root;
        for name in path.split('/') {
            if let Some(entry) = self.lookup(dir, name)? {
                if !entry.is_dir() {
                    return Err(Error::BadPath);
                }
                dir = entry.cluster();
                self.layout.check_cluster(dir)?;
                self.chain_len(dir)?;
            } else {
                let parent = dir;
                self.update(|fs| {
                    dir = fs.allocate()?;
                    fs.init_directory_cluster(dir, Some(parent))?;
                    fs.flush()?;
                    fs.publish_new(parent, name, dir, 0, true)
                })?;
            }
        }
        Ok(())
    }

    fn io_stats(&self) -> Option<IoStats> {
        Some(self.stats)
    }

    fn refresh(&mut self) -> Result<(), Error> {
        Fat32::refresh(self)
    }
}

#[cfg(test)]
mod tests;
