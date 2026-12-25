use super::{counted_read, device_error, Error, Fat32, Sector, FAT_CACHE_SECTORS, MAX_SECTOR};
use block_device::{BlockDevice, BlockInfo};

pub(crate) const MASK: u32 = 0x0fff_ffff;
pub(crate) const EOC: u32 = MASK;
pub(crate) const BAD_CLUSTER: u32 = 0x0fff_fff7;
pub(crate) const CLEAN: u32 = 1 << 27;
pub(crate) const MIN_CLUSTERS: u32 = 65_525;
pub(crate) const MAX_CLUSTER: u32 = 0x0fff_ffef;
const EOC_MIN: u32 = 0x0fff_fff8;

pub(crate) fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

pub(crate) fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

pub(crate) fn set_u16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

pub(crate) fn set_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub bytes: usize,
    pub sectors_per_cluster: u32,
    pub reserved: u32,
    pub fat_count: u32,
    pub fat_sectors: u32,
    pub active_fat: u32,
    pub mirrored: bool,
    pub data_start: u32,
    pub total_sectors: u32,
    pub last_cluster: u32,
    pub root: u32,
    pub fsinfo: [Option<u32>; 2],
}

impl Layout {
    pub fn parse(boot: &Sector, device: BlockInfo) -> Result<Self, Error> {
        if boot[510..512] != [0x55, 0xaa] || !matches!(boot[0], 0xe9 | 0xeb) {
            return Err(Error::Corrupt("FAT boot signature"));
        }
        let bytes = u16_at(boot, 11) as usize;
        if bytes != device.block_size as usize
            || u16_at(boot, 17) != 0
            || u16_at(boot, 19) != 0
            || u16_at(boot, 22) != 0
        {
            return Err(Error::Corrupt("FAT32 BPB geometry"));
        }
        if u16_at(boot, 42) != 0 {
            return Err(Error::Unsupported);
        }
        let sectors_per_cluster = u32::from(boot[13]);
        let reserved = u32::from(u16_at(boot, 14));
        let fat_count = u32::from(boot[16]);
        let fat_sectors = u32_at(boot, 36);
        let total = u32_at(boot, 32);
        let flags = u16_at(boot, 40);
        let mirrored = flags & 0x80 == 0;
        let active_fat = if mirrored { 0 } else { u32::from(flags & 15) };
        if !sectors_per_cluster.is_power_of_two()
            || sectors_per_cluster * bytes as u32 > 32 * 1024
            || reserved == 0
            || active_fat >= fat_count
            || fat_sectors == 0
            || u64::from(total) > device.block_count
        {
            return Err(Error::Corrupt("FAT32 BPB limits"));
        }
        let data_start = fat_count
            .checked_mul(fat_sectors)
            .and_then(|sectors| reserved.checked_add(sectors))
            .filter(|&start| start < total)
            .ok_or(Error::Corrupt("FAT32 data region"))?;
        let clusters = (total - data_start) / sectors_per_cluster;
        let root = u32_at(boot, 44);
        if !(MIN_CLUSTERS..MAX_CLUSTER).contains(&clusters)
            || u64::from(clusters + 2) * 4 > u64::from(fat_sectors) * bytes as u64
            || !(2..=clusters + 1).contains(&root)
        {
            return Err(Error::Corrupt("FAT32 cluster limits"));
        }
        let fsinfo = u32::from(u16_at(boot, 48));
        let backup = u32::from(u16_at(boot, 50));
        let primary_info = (1..reserved).contains(&fsinfo).then_some(fsinfo);
        let backup_info = primary_info
            .filter(|_| backup != 0 && backup < reserved)
            .map(|sector| sector + backup)
            .filter(|&sector| sector < reserved);
        Ok(Self {
            bytes,
            sectors_per_cluster,
            reserved,
            fat_count,
            fat_sectors,
            active_fat,
            mirrored,
            data_start,
            total_sectors: total,
            last_cluster: clusters + 1,
            root,
            fsinfo: [primary_info, backup_info],
        })
    }

    pub fn cluster_bytes(self) -> usize {
        self.bytes * self.sectors_per_cluster as usize
    }

    pub fn cluster_lba(self, cluster: u32) -> Result<u32, Error> {
        self.check_cluster(cluster)?;
        Ok(self.data_start + (cluster - 2) * self.sectors_per_cluster)
    }

    pub fn check_cluster(self, cluster: u32) -> Result<(), Error> {
        if (2..=self.last_cluster).contains(&cluster) {
            Ok(())
        } else {
            Err(Error::Corrupt("FAT cluster out of range"))
        }
    }

    fn fat_lba(self, copy: u32, page: u32) -> u32 {
        self.reserved + copy * self.fat_sectors + page
    }

    fn fat_location(self, cluster: u32) -> (u32, usize) {
        let offset = cluster * 4;
        (offset / self.bytes as u32, offset as usize % self.bytes)
    }
}

impl<D: BlockDevice> Fat32<D> {
    pub(crate) fn sector(&mut self, lba: u32, sector: &mut Sector) -> Result<(), Error> {
        let bytes = self.layout.bytes;
        counted_read(
            &mut self.device,
            &mut self.stats,
            u64::from(lba),
            &mut sector[..bytes],
        )
        .map_err(device_error)
    }

    pub(crate) fn write_sector(&mut self, lba: u32, sector: &Sector) -> Result<(), Error> {
        self.invalidate_caches();
        self.read_cursor = None;
        self.device
            .write_blocks(u64::from(lba), &sector[..self.layout.bytes])
            .map_err(device_error)
    }

    pub(crate) fn flush(&mut self) -> Result<(), Error> {
        self.device.flush().map_err(device_error)
    }

    pub(crate) fn invalidate_caches(&mut self) {
        self.fat_valid = [false; FAT_CACHE_SECTORS];
        self.read_cursor = None;
        self.cache_epoch = self.cache_epoch.wrapping_add(1);
    }

    /// Load a FAT sector into the bounded LRU cache, counting hits and misses.
    fn fat_cache_slot(&mut self, page: u32) -> Result<usize, Error> {
        for slot in 0..FAT_CACHE_SECTORS {
            if self.fat_valid[slot] && self.fat_pages[slot] == page {
                self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                self.fat_clock = self.fat_clock.wrapping_add(1);
                self.fat_used[slot] = self.fat_clock;
                return Ok(slot);
            }
        }
        self.stats.cache_misses = self.stats.cache_misses.saturating_add(1);
        let mut slot = 0usize;
        let mut oldest = u64::MAX;
        let mut found_invalid = None;
        for (index, &valid) in self.fat_valid.iter().enumerate() {
            if !valid {
                found_invalid = Some(index);
                break;
            }
            if self.fat_used[index] < oldest {
                oldest = self.fat_used[index];
                slot = index;
            }
        }
        if let Some(index) = found_invalid {
            slot = index;
        }
        let lba = self.layout.fat_lba(self.layout.active_fat, page);
        let bytes = self.layout.bytes;
        let start = slot * MAX_SECTOR;
        counted_read(
            &mut self.device,
            &mut self.stats,
            u64::from(lba),
            &mut self.fat_data[start..start + bytes],
        )
        .map_err(device_error)?;
        self.fat_valid[slot] = true;
        self.fat_pages[slot] = page;
        self.fat_clock = self.fat_clock.wrapping_add(1);
        self.fat_used[slot] = self.fat_clock;
        Ok(slot)
    }

    pub(crate) fn copy_fat_page(&mut self, page: u32) -> Result<Sector, Error> {
        let slot = self.fat_cache_slot(page)?;
        let start = slot * MAX_SECTOR;
        let bytes = self.layout.bytes;
        let mut sector = [0u8; MAX_SECTOR];
        sector[..bytes].copy_from_slice(&self.fat_data[start..start + bytes]);
        Ok(sector)
    }

    pub(crate) fn fat_entry(&mut self, cluster: u32) -> Result<u32, Error> {
        let (page, at) = self.layout.fat_location(cluster);
        let slot = self.fat_cache_slot(page)?;
        let start = slot * MAX_SECTOR;
        let bytes = self.layout.bytes;
        Ok(u32_at(&self.fat_data[start..start + bytes], at) & MASK)
    }

    pub(crate) fn next_cluster(&mut self, cluster: u32) -> Result<Option<u32>, Error> {
        self.layout.check_cluster(cluster)?;
        let next = self.fat_entry(cluster)?;
        if next >= EOC_MIN {
            return Ok(None);
        }
        self.layout.check_cluster(next)?;
        Ok(Some(next))
    }

    /// Validate the whole chain with Brent's cycle detection and constant memory.
    pub(crate) fn chain_len(&mut self, first: u32) -> Result<u32, Error> {
        let mut checkpoint = first;
        let mut interval = 1;
        let mut distance = 0;
        let mut current = first;
        let mut len = 1;
        while let Some(next) = self.next_cluster(current)? {
            len += 1;
            distance += 1;
            if next == checkpoint || len >= self.layout.last_cluster {
                return Err(Error::Corrupt("FAT cluster loop"));
            }
            if distance == interval {
                checkpoint = next;
                interval *= 2;
                distance = 0;
            }
            current = next;
        }
        Ok(len)
    }

    pub(crate) fn set_fat_entry(&mut self, cluster: u32, value: u32) -> Result<(), Error> {
        let (page, at) = self.layout.fat_location(cluster);
        let mut sector = self.copy_fat_page(page)?;
        let reserved_bits = u32_at(&sector, at) & !MASK;
        set_u32(&mut sector, at, reserved_bits | value);
        self.write_fat_page(page, &sector)
    }

    pub(crate) fn write_fat_page(&mut self, page: u32, sector: &Sector) -> Result<(), Error> {
        self.invalidate_caches();
        self.write_mirrors(page, sector)?;
        self.write_sector(self.layout.fat_lba(self.layout.active_fat, page), sector)?;
        Ok(())
    }

    fn write_mirrors(&mut self, page: u32, sector: &Sector) -> Result<(), Error> {
        if self.layout.mirrored {
            for copy in 1..self.layout.fat_count {
                self.write_sector(self.layout.fat_lba(copy, page), sector)?;
            }
        }
        Ok(())
    }

    pub(crate) fn repair_mirrors(&mut self, page: u32, sector: &Sector) -> Result<(), Error> {
        if self.layout.mirrored {
            let mut mirror = [0; super::MAX_SECTOR];
            for copy in 1..self.layout.fat_count {
                let lba = self.layout.fat_lba(copy, page);
                self.sector(lba, &mut mirror)?;
                if mirror[..self.layout.bytes] != sector[..self.layout.bytes] {
                    self.write_sector(lba, sector)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn begin(&mut self) -> Result<(), Error> {
        if self.device.info().read_only {
            return Err(Error::ReadOnly);
        }
        if self.needs_recovery {
            return Err(Error::Device("remount FAT32 after failed update"));
        }
        self.read_cursor = None;
        self.invalidate_caches();
        self.needs_recovery = true;
        let mut sector = self.copy_fat_page(0)?;
        let flags = u32_at(&sector, 4);
        set_u32(&mut sector, 4, flags & !CLEAN);
        self.write_sector(self.layout.fat_lba(self.layout.active_fat, 0), &sector)?;
        self.flush()?;
        self.write_mirrors(0, &sector)?;
        self.invalidate_fsinfo()?;
        self.flush()
    }

    pub(crate) fn finish(&mut self) -> Result<(), Error> {
        self.flush()?;
        if !self.writers.is_empty() {
            // Their clusters have no entry yet: the dirty mark stays.
            self.needs_recovery = false;
            return Ok(());
        }
        let mut sector = self.copy_fat_page(0)?;
        let flags = u32_at(&sector, 4);
        set_u32(&mut sector, 4, flags | CLEAN);
        self.invalidate_caches();
        self.read_cursor = None;
        self.write_mirrors(0, &sector)?;
        self.flush()?;
        self.write_sector(self.layout.fat_lba(self.layout.active_fat, 0), &sector)?;
        self.flush()?;
        self.needs_recovery = false;
        Ok(())
    }

    pub(crate) fn invalidate_fsinfo(&mut self) -> Result<(), Error> {
        let mut sector = [0; super::MAX_SECTOR];
        for lba in self.layout.fsinfo.into_iter().flatten() {
            self.sector(lba, &mut sector)?;
            if u32_at(&sector, 0) == 0x4161_5252
                && u32_at(&sector, 484) == 0x6141_7272
                && u32_at(&sector, 508) == 0xaa55_0000
                && (u32_at(&sector, 488) != u32::MAX || u32_at(&sector, 492) != u32::MAX)
            {
                set_u32(&mut sector, 488, u32::MAX);
                set_u32(&mut sector, 492, u32::MAX);
                self.write_sector(lba, &sector)?;
            }
        }
        Ok(())
    }

    pub(crate) fn allocate(&mut self) -> Result<u32, Error> {
        let start = self.next_free;
        loop {
            let cluster = self.next_free;
            self.next_free = if cluster == self.layout.last_cluster {
                2
            } else {
                cluster + 1
            };
            if self.fat_entry(cluster)? == 0 {
                self.set_fat_entry(cluster, EOC)?;
                return Ok(cluster);
            }
            if self.next_free == start {
                return Err(Error::QuotaExceeded);
            }
        }
    }

    pub(crate) fn free_chain(&mut self, mut cluster: u32) -> Result<(), Error> {
        if cluster == 0 {
            return Ok(());
        }
        self.chain_len(cluster)?;
        loop {
            let next = self.next_cluster(cluster)?;
            self.set_fat_entry(cluster, 0)?;
            match next {
                Some(next) => cluster = next,
                None => return Ok(()),
            }
        }
    }

    pub(crate) fn free_clusters(&mut self) -> Result<u64, Error> {
        let mut count = 0;
        for cluster in 2..=self.layout.last_cluster {
            count += u64::from(self.fat_entry(cluster)? == 0);
        }
        Ok(count)
    }
}
