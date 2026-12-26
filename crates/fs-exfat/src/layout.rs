//! exFAT boot region and geometry validation.
//!
//! Implements the main/backup boot region rules from the Microsoft exFAT
//! specification (1.x): signature, geometry bounds, checked arithmetic and the
//! 32-bit rotate/add boot checksum over sectors 0..10 (skipping VolumeFlags
//! and PercentInUse) against the checksum sector.

use super::{device_error, MAX_SECTOR};
use block_device::{BlockDevice, BlockInfo};
use storage_api::{IoStats, StorageError as Error};

pub(crate) const BACKUP_BOOT_SECTOR: u64 = 12;
pub(crate) const MIN_DATA_SECTOR: u32 = 24;
pub(crate) const MAX_CLUSTER_SHIFT: u32 = 25;
pub(crate) const MAX_CLUSTER_COUNT: u32 = 0xFFFF_FFF5;

pub(crate) fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

pub(crate) fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

pub(crate) fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// Validated volume geometry. All offsets are in sectors of `bytes` bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub bytes: usize,
    pub sectors_per_cluster: u32,
    pub fat_length: u32,
    pub fat_count: u8,
    pub active_fat: u8,
    /// VolumeFlags: active FAT, dirty, media failure.
    pub volume_flags: u16,
    pub cluster_count: u32,
    pub root_cluster: u32,
    pub volume_length: u64,
    pub fat_start: u64,
    pub heap_start: u64,
}

impl Layout {
    pub fn cluster_bytes(self) -> usize {
        self.sectors_per_cluster as usize * self.bytes
    }

    pub fn last_cluster(self) -> u32 {
        self.cluster_count + 1
    }

    pub fn check_cluster(self, cluster: u32) -> Result<(), Error> {
        if cluster >= 2 && cluster <= self.last_cluster() {
            Ok(())
        } else {
            Err(Error::Corrupt("exFAT cluster out of range"))
        }
    }

    /// First sector of `cluster`. Caller must have validated the cluster.
    pub fn cluster_lba(self, cluster: u32) -> Result<u64, Error> {
        self.check_cluster(cluster)?;
        let offset = u64::from(cluster - 2)
            .checked_mul(u64::from(self.sectors_per_cluster))
            .ok_or(Error::Corrupt("exFAT cluster heap overflow"))?;
        self.heap_start
            .checked_add(offset)
            .ok_or(Error::Corrupt("exFAT cluster heap overflow"))
    }
}

/// Parse and range-check a boot sector against the device geometry.
/// Does not verify the boot checksum.
pub(crate) fn parse_boot_sector(boot: &[u8], info: BlockInfo) -> Result<Layout, Error> {
    if boot.len() < 512 {
        return Err(Error::Corrupt("exFAT boot sector too short"));
    }
    if boot[0..3] != [0xeb, 0x76, 0x90]
        || &boot[3..11] != b"EXFAT   "
        || boot[510..512] != [0x55, 0xaa]
    {
        return Err(Error::Corrupt("exFAT boot signature"));
    }
    if boot[11..64].iter().any(|&b| b != 0) {
        return Err(Error::Corrupt("exFAT boot reserved bytes"));
    }
    let revision = u16_at(boot, 104);
    if revision >> 8 != 1 {
        return Err(Error::Corrupt("exFAT filesystem revision"));
    }
    let bytes_shift = boot[108];
    if !(9..=12).contains(&bytes_shift) {
        return Err(Error::Corrupt("exFAT bytes per sector shift"));
    }
    let bytes = 1usize << bytes_shift;
    if bytes != info.block_size as usize {
        return Err(Error::Corrupt("exFAT sector size mismatch"));
    }
    let spc_shift = u32::from(boot[109]);
    let cluster_shift = u32::from(bytes_shift) + spc_shift;
    if cluster_shift > MAX_CLUSTER_SHIFT {
        return Err(Error::Corrupt("exFAT cluster size exceeds 32 MiB"));
    }
    let sectors_per_cluster = 1u32 << spc_shift;

    let fat_offset = u32_at(boot, 80);
    let fat_length = u32_at(boot, 84);
    let fat_count = boot[110];
    let heap_offset = u32_at(boot, 88);
    let cluster_count = u32_at(boot, 92);
    let root_cluster = u32_at(boot, 96);
    let flags = u16_at(boot, 106);
    let percent_in_use = boot[112];
    if percent_in_use > 100 && percent_in_use != 0xff {
        return Err(Error::Corrupt("exFAT percent in use"));
    }
    if !matches!(fat_count, 1 | 2) {
        return Err(Error::Corrupt("exFAT number of FATs"));
    }
    let active_fat = (flags & 1) as u8;
    if active_fat >= fat_count {
        return Err(Error::Corrupt("exFAT active FAT"));
    }

    let volume_length = u64_at(boot, 72);
    if volume_length < u64::from(MIN_DATA_SECTOR) || volume_length > info.block_count {
        return Err(Error::Corrupt("exFAT volume length"));
    }
    if fat_offset < MIN_DATA_SECTOR || fat_length == 0 {
        return Err(Error::Corrupt("exFAT FAT region"));
    }
    let fat_sectors_total = u64::from(fat_length)
        .checked_mul(u64::from(fat_count))
        .ok_or(Error::Corrupt("exFAT FAT length overflow"))?;
    let fat_end = u64::from(fat_offset)
        .checked_add(fat_sectors_total)
        .ok_or(Error::Corrupt("exFAT FAT end overflow"))?;
    if fat_end > volume_length {
        return Err(Error::Corrupt("exFAT FAT region outside volume"));
    }
    let heap_start = u64::from(heap_offset);
    if heap_start < fat_end || heap_start > volume_length {
        return Err(Error::Corrupt("exFAT cluster heap offset"));
    }
    if cluster_count == 0 || cluster_count > MAX_CLUSTER_COUNT {
        return Err(Error::Corrupt("exFAT cluster count"));
    }
    let heap_sectors = u64::from(cluster_count)
        .checked_mul(u64::from(sectors_per_cluster))
        .ok_or(Error::Corrupt("exFAT cluster heap overflow"))?;
    let heap_end = heap_start
        .checked_add(heap_sectors)
        .ok_or(Error::Corrupt("exFAT cluster heap overflow"))?;
    if heap_end > volume_length {
        return Err(Error::Corrupt("exFAT cluster heap outside volume"));
    }
    let fat_capacity = u64::from(fat_length)
        .checked_mul(u64::from(bytes_shift_size(bytes_shift)))
        .ok_or(Error::Corrupt("exFAT FAT capacity overflow"))?
        / 4;
    if fat_capacity < u64::from(cluster_count) + 2 {
        return Err(Error::Corrupt("exFAT FAT too small for cluster count"));
    }
    if root_cluster < 2 || root_cluster > cluster_count + 1 {
        return Err(Error::Corrupt("exFAT root directory cluster"));
    }

    let _ = heap_offset;
    Ok(Layout {
        bytes,
        sectors_per_cluster,
        fat_length,
        fat_count,
        active_fat,
        volume_flags: flags,
        cluster_count,
        root_cluster,
        volume_length,
        fat_start: u64::from(fat_offset) + u64::from(active_fat) * u64::from(fat_length),
        heap_start,
    })
}

fn bytes_shift_size(shift: u8) -> u32 {
    1u32 << shift
}

/// Compute the boot checksum for the boot region starting at `base` and verify
/// it against the checksum sector at `base + 11`.
pub(crate) fn verify_boot_checksum<D: BlockDevice>(
    device: &mut D,
    stats: &mut IoStats,
    base: u64,
    bytes: usize,
) -> Result<(), Error> {
    let mut checksum = 0u32;
    let mut sector = [0u8; MAX_SECTOR];
    for index in 0..11u64 {
        let lba = base
            .checked_add(index)
            .ok_or(Error::Corrupt("exFAT boot region overflow"))?;
        super::counted_read(device, stats, lba, &mut sector[..bytes]).map_err(device_error)?;
        for (offset, &byte) in sector[..bytes].iter().enumerate() {
            if index == 0 && matches!(offset, 106 | 107 | 112) {
                continue;
            }
            checksum = ((checksum & 1) << 31)
                .wrapping_add(checksum >> 1)
                .wrapping_add(u32::from(byte));
        }
    }
    let checksum_lba = base
        .checked_add(11)
        .ok_or(Error::Corrupt("exFAT boot region overflow"))?;
    super::counted_read(device, stats, checksum_lba, &mut sector[..bytes]).map_err(device_error)?;
    if sector[..bytes]
        .chunks_exact(4)
        .any(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) != checksum)
    {
        return Err(Error::Corrupt("exFAT boot checksum mismatch"));
    }
    Ok(())
}

/// Try the main boot region (sector 0) and fall back to the backup boot
/// region (sector 12) if the main one is malformed or fails its checksum.
pub(crate) fn parse_boot_region<D: BlockDevice>(
    device: &mut D,
    stats: &mut IoStats,
    info: BlockInfo,
) -> Result<Layout, Error> {
    if !matches!(info.block_size, 512 | 1024 | 2048 | 4096) {
        return Err(Error::Unsupported);
    }
    let bytes = info.block_size as usize;
    let mut main_error = Error::Corrupt("exFAT boot sector");
    for base in [0u64, BACKUP_BOOT_SECTOR] {
        let mut boot = [0u8; MAX_SECTOR];
        if let Err(error) = super::counted_read(device, stats, base, &mut boot[..bytes]) {
            let mapped = device_error(error);
            if base == 0 {
                main_error = mapped;
            }
            continue;
        }
        let layout = match parse_boot_sector(&boot[..bytes], info) {
            Ok(layout) => layout,
            Err(error) => {
                if base == 0 {
                    main_error = error;
                }
                continue;
            }
        };
        match verify_boot_checksum(device, stats, base, bytes) {
            Ok(()) => return Ok(layout),
            Err(error) => {
                if base == 0 {
                    main_error = error;
                }
            }
        }
    }
    Err(main_error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;
    use block_device::MemBlockDevice;

    const BS: usize = 512;

    fn put_u16(bytes: &mut [u8], at: usize, value: u16) {
        bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn checksum_region(sector0: &[u8; BS], sectors: &mut [[u8; BS]; 12]) {
        let mut checksum = 0u32;
        for (index, sector) in sectors.iter().take(11).enumerate() {
            for (offset, &byte) in sector.iter().enumerate() {
                if index == 0 && matches!(offset, 106 | 107 | 112) {
                    continue;
                }
                checksum = ((checksum & 1) << 31)
                    .wrapping_add(checksum >> 1)
                    .wrapping_add(u32::from(byte));
            }
        }
        let _ = sector0;
        for chunk in sectors[11].chunks_exact_mut(4) {
            chunk.copy_from_slice(&checksum.to_le_bytes());
        }
    }

    fn boot_sector() -> [u8; BS] {
        let mut boot = [0u8; BS];
        boot[0..3].copy_from_slice(&[0xeb, 0x76, 0x90]);
        boot[3..11].copy_from_slice(b"EXFAT   ");
        put_u64(&mut boot, 72, 1032);
        put_u32(&mut boot, 80, 24);
        put_u32(&mut boot, 84, 8);
        put_u32(&mut boot, 88, 32);
        put_u32(&mut boot, 92, 1000);
        put_u32(&mut boot, 96, 2);
        put_u16(&mut boot, 104, 0x0100);
        put_u16(&mut boot, 106, 0);
        boot[108] = 9;
        boot[109] = 0;
        boot[110] = 1;
        boot[112] = 0xff;
        boot[510..512].copy_from_slice(&[0x55, 0xaa]);
        boot
    }

    const SECTORS: usize = 1032;

    fn image() -> Vec<u8> {
        let mut bytes = vec![0u8; BS * SECTORS];
        let boot = boot_sector();
        let mut region = [[0u8; BS]; 12];
        region[0] = boot;
        checksum_region(&boot, &mut region);
        for (i, sector) in region.iter().enumerate() {
            bytes[i * BS..(i + 1) * BS].copy_from_slice(sector);
            bytes[(i + 12) * BS..(i + 13) * BS].copy_from_slice(sector);
        }
        bytes
    }

    fn refresh_checksums(bytes: &mut [u8]) {
        let mut region = [[0u8; BS]; 12];
        for i in 0..12 {
            region[i].copy_from_slice(&bytes[i * BS..(i + 1) * BS]);
        }
        checksum_region(&boot_sector(), &mut region);
        for (i, sector) in region.iter().enumerate() {
            bytes[i * BS..(i + 1) * BS].copy_from_slice(sector);
            bytes[(i + 12) * BS..(i + 13) * BS].copy_from_slice(sector);
        }
    }

    fn parse(bytes: &mut [u8]) -> Result<Layout, Error> {
        let mut device = MemBlockDevice::new(bytes, BS as u32);
        let info = device.info();
        let mut stats = IoStats::default();
        parse_boot_region(&mut device, &mut stats, info)
    }

    #[test]
    fn parses_valid_main_boot_region() {
        let mut bytes = image();
        let layout = parse(&mut bytes).unwrap();
        assert_eq!(layout.bytes, BS);
        assert_eq!(layout.cluster_bytes(), BS);
        assert_eq!(layout.cluster_count, 1000);
        assert_eq!(layout.root_cluster, 2);
        assert_eq!(layout.fat_start, 24);
        assert_eq!(layout.heap_start, 32);
        assert_eq!(layout.last_cluster(), 1001);
        assert_eq!(layout.cluster_lba(2), Ok(32));
        assert_eq!(layout.cluster_lba(1001), Ok(1031));
        assert!(layout.cluster_lba(0).is_err());
    }

    #[test]
    fn falls_back_to_backup_boot_region() {
        let mut bytes = image();
        // Corrupt the main checksum sector only.
        bytes[11 * BS] ^= 0xff;
        let layout = parse(&mut bytes).unwrap();
        assert_eq!(layout.cluster_count, 1000);
        // Corrupt the main signature; backup is still valid.
        let mut bytes = image();
        bytes[3] = b'X';
        assert!(parse(&mut bytes).is_ok());
        // Corrupt both regions -> error, no panic.
        let mut bytes = image();
        bytes[3] = b'X';
        bytes[12 * BS + 3] = b'X';
        assert!(matches!(parse(&mut bytes), Err(Error::Corrupt(_))));
    }

    #[test]
    fn rejects_bad_geometry_and_checksum() {
        let mut bytes = image();
        bytes[100] ^= 1; // VolumeSerialNumber is covered by checksum
        bytes[12 * BS + 100] ^= 1;
        assert!(parse(&mut bytes).is_err());

        let cases: &[(usize, u8)] = &[
            (108, 8),   // bytes per sector shift too small
            (108, 13),  // too large
            (109, 17),  // cluster > 32 MiB
            (110, 3),   // number of FATs
            (106, 1),   // active FAT selected with one FAT
            (112, 200), // percent in use
        ];
        for &(offset, value) in cases {
            let mut bytes = image();
            bytes[offset] = value;
            refresh_checksums(&mut bytes);
            assert!(parse(&mut bytes).is_err(), "offset {offset}={value}");
        }

        // Structural fields that leave the checksum valid but geometry invalid.
        let mutations: &[(usize, u64)] = &[
            (72, 23),          // volume too short
            (72, u64::MAX),    // past device
            (80, 12),          // FAT inside boot region
            (84, 0),           // FAT length 0
            (88, 40),          // heap overlaps FAT
            (92, 0),           // zero clusters
            (92, 0xFFFF_FFF6), // absurd cluster count
            (96, 1),           // root cluster too low
            (96, 5000),        // root cluster past heap
            (84, 1),           // FAT too small (still overlaps check)
        ];
        for &(offset, value) in mutations {
            let mut bytes = image();
            if matches!(offset, 80 | 84 | 88 | 92 | 96) {
                put_u32(&mut bytes, offset, value as u32);
            } else {
                put_u64(&mut bytes, offset, value);
            }
            refresh_checksums(&mut bytes);
            assert!(parse(&mut bytes).is_err(), "offset {offset}={value}");
        }
    }

    #[test]
    fn two_fats_use_active_fat_flag() {
        let mut bytes = vec![0u8; 1040 * BS];
        let mut boot = boot_sector();
        put_u64(&mut boot, 72, 1040);
        put_u32(&mut boot, 84, 8);
        put_u32(&mut boot, 88, 40);
        put_u32(&mut boot, 92, 1000);
        put_u32(&mut boot, 96, 2);
        put_u16(&mut boot, 106, 1); // VolumeFlags bit 0 selects FAT 1
        boot[110] = 2;
        bytes[..BS].copy_from_slice(&boot);
        let mut checksum = 0u32;
        for index in 0..11usize {
            for offset in 0..BS {
                if index == 0 && matches!(offset, 106 | 107 | 112) {
                    continue;
                }
                checksum = ((checksum & 1) << 31)
                    .wrapping_add(checksum >> 1)
                    .wrapping_add(u32::from(bytes[index * BS + offset]));
            }
        }
        for chunk in bytes[11 * BS..12 * BS].chunks_exact_mut(4) {
            chunk.copy_from_slice(&checksum.to_le_bytes());
        }
        let layout = parse(&mut bytes).unwrap();
        assert_eq!(layout.fat_count, 2);
        assert_eq!(layout.active_fat, 1);
        assert_eq!(layout.fat_start, 24 + 8);
        assert_eq!(layout.heap_start, 40);
    }

    #[test]
    fn rejects_wrong_block_size() {
        let bytes = image();
        // Device block size 4096 does not match the 512-byte boot sector.
        let mut padded = vec![0u8; BS * SECTORS * 8];
        padded[..bytes.len()].copy_from_slice(&bytes);
        let mut device = MemBlockDevice::new(&mut padded, 4096);
        let info = device.info();
        let mut stats = IoStats::default();
        assert!(parse_boot_region(&mut device, &mut stats, info).is_err());
    }
}
