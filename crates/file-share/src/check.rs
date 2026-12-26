//! The check of a FAT32 volume that a computer has had, before anything here
//! mounts it for writing.
//!
//! It trusts no field: every number is bounded by the device before it is
//! used, every cluster is visited once, and memory is one bit a cluster plus
//! two small windows. Anything it cannot vouch for is an error, including
//! things a repair tool would merely fix.

use alloc::vec::Vec;
use block_device::{BlockDevice, BlockInfo};

/// What is wrong, in words for a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Damage(pub &'static str);

/// Bytes of the FAT held at once; a multiple of every block size.
const WINDOW: usize = 16 * 1024;
const MIN_CLUSTERS: u32 = 65_525;
const MAX_CLUSTERS: u32 = 0x0fff_ffef;
const MASK: u32 = 0x0fff_ffff;
const BAD: u32 = 0x0fff_fff7;
const END: u32 = 0x0fff_fff8;
const CLEAN: u32 = 1 << 27;
const NO_HARD_ERROR: u32 = 1 << 26;

const IO: Damage = Damage("the disk could not be read");
const MEMORY: Damage = Damage("no memory to check the disk");

fn u16_at(bytes: &[u8], at: usize) -> u32 {
    u32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn buffer(len: usize) -> Result<Vec<u8>, Damage> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).map_err(|_| MEMORY)?;
    out.resize(len, 0);
    Ok(out)
}

struct Volume<'a> {
    device: &'a mut dyn BlockDevice,
    bytes: u32,
    /// The media byte, which the first FAT entry repeats.
    media: u32,
    per_cluster: u32,
    reserved: u32,
    fat_sectors: u32,
    fats: u32,
    data_start: u32,
    clusters: u32,
    root: u32,
    window: Vec<u8>,
    /// The first FAT sector in `window`, if any.
    held: Option<u64>,
}

impl<'a> Volume<'a> {
    fn open(device: &'a mut dyn BlockDevice) -> Result<Self, Damage> {
        let BlockInfo {
            block_size,
            block_count,
            ..
        } = device.info();
        if !matches!(block_size, 512 | 1024 | 2048 | 4096) {
            return Err(Damage("unusual block size"));
        }
        let mut boot = buffer(block_size as usize)?;
        device.read_blocks(0, &mut boot).map_err(|_| IO)?;
        if boot.get(3..11) == Some(b"EXFAT   ") {
            return Err(Damage("exFAT, which this check does not cover"));
        }
        if boot[510..512] != [0x55, 0xaa]
            || !matches!(boot[0], 0xe9 | 0xeb)
            || &boot[82..90] != b"FAT32   "
        {
            return Err(Damage("not a FAT32 boot sector"));
        }
        let per_cluster = u32::from(boot[13]);
        let reserved = u16_at(&boot, 14);
        let fats = u32::from(boot[16]);
        let total = u32_at(&boot, 32);
        let fat_sectors = u32_at(&boot, 36);
        if u16_at(&boot, 11) != block_size
            || !per_cluster.is_power_of_two()
            || per_cluster * block_size > 32 * 1024
            || reserved == 0
            || !(1..=2).contains(&fats)
            || u16_at(&boot, 17) != 0
            || u16_at(&boot, 19) != 0
            || u16_at(&boot, 22) != 0
            || u16_at(&boot, 40) != 0
            || u16_at(&boot, 42) != 0
            || u64::from(total) > block_count
            || fat_sectors == 0
        {
            return Err(Damage("impossible FAT32 geometry"));
        }
        let data_start = fats
            .checked_mul(fat_sectors)
            .and_then(|n| n.checked_add(reserved))
            .filter(|&n| n < total)
            .ok_or(Damage("the FATs do not fit"))?;
        let clusters = (total - data_start) / per_cluster;
        let root = u32_at(&boot, 44);
        if !(MIN_CLUSTERS..MAX_CLUSTERS).contains(&clusters)
            || (u64::from(clusters) + 2) * 4 > u64::from(fat_sectors) * u64::from(block_size)
            || !(2..=clusters + 1).contains(&root)
        {
            return Err(Damage("impossible cluster count"));
        }
        if boot[65] & 1 != 0 {
            return Err(Damage("marked as not cleanly unmounted"));
        }
        let backup = u16_at(&boot, 50);
        if backup != 0 && backup < reserved {
            let mut copy = buffer(block_size as usize)?;
            device
                .read_blocks(u64::from(backup), &mut copy)
                .map_err(|_| IO)?;
            // The geometry; labels and the dirty byte may differ.
            if copy[11..52] != boot[11..52] {
                return Err(Damage("the two boot sectors differ"));
            }
        }
        Ok(Self {
            device,
            bytes: block_size,
            media: u32::from(boot[21]),
            per_cluster,
            reserved,
            fat_sectors,
            fats,
            data_start,
            clusters,
            root,
            window: buffer(WINDOW)?,
            held: None,
        })
    }

    fn window_sectors(&self) -> u64 {
        WINDOW as u64 / u64::from(self.bytes)
    }

    /// An entry of the first FAT; `cluster` is at most `clusters + 1`.
    fn entry(&mut self, cluster: u32) -> Result<u32, Damage> {
        let offset = u64::from(cluster) * 4;
        let start = offset / WINDOW as u64 * self.window_sectors();
        if self.held != Some(start) {
            let count = self
                .window_sectors()
                .min(u64::from(self.fat_sectors) - start);
            let len = (count * u64::from(self.bytes)) as usize;
            self.held = None;
            self.device
                .read_blocks(u64::from(self.reserved) + start, &mut self.window[..len])
                .map_err(|_| IO)?;
            self.held = Some(start);
        }
        Ok(u32_at(&self.window, (offset % WINDOW as u64) as usize) & MASK)
    }

    fn compare_fats(&mut self) -> Result<(), Damage> {
        if self.fats < 2 {
            return Ok(());
        }
        let mut first = buffer(WINDOW)?;
        let mut second = buffer(WINDOW)?;
        let mut at = 0;
        while at < u64::from(self.fat_sectors) {
            let count = self.window_sectors().min(u64::from(self.fat_sectors) - at);
            let len = (count * u64::from(self.bytes)) as usize;
            let lba = u64::from(self.reserved) + at;
            self.device
                .read_blocks(lba, &mut first[..len])
                .map_err(|_| IO)?;
            self.device
                .read_blocks(lba + u64::from(self.fat_sectors), &mut second[..len])
                .map_err(|_| IO)?;
            if first[..len] != second[..len] {
                return Err(Damage("the two FATs differ"));
            }
            at += count;
        }
        Ok(())
    }

    /// Follows a chain, marking its clusters; returns its length.
    fn walk(&mut self, first: u32, seen: &mut [u8]) -> Result<u32, Damage> {
        let mut cluster = first;
        let mut length = 0;
        loop {
            if !(2..=self.clusters + 1).contains(&cluster) {
                return Err(Damage("a chain leaves the volume"));
            }
            let (byte, bit) = (cluster as usize / 8, 1 << (cluster % 8));
            if seen[byte] & bit != 0 {
                return Err(Damage("a chain loops or two share a cluster"));
            }
            seen[byte] |= bit;
            length += 1;
            let next = self.entry(cluster)?;
            if next >= END {
                return Ok(length);
            }
            cluster = next;
        }
    }

    /// The first two entries of a directory: itself, and its parent, which is
    /// written 0 when it is the root.
    fn check_dots(&mut self, directory: u32, parent: u32, sector: &mut [u8]) -> Result<(), Damage> {
        let first =
            u64::from(self.data_start) + u64::from(directory - 2) * u64::from(self.per_cluster);
        self.device.read_blocks(first, sector).map_err(|_| IO)?;
        let target = |raw: &[u8]| u16_at(raw, 20) << 16 | u16_at(raw, 26);
        let (dot, up) = (&sector[..32], &sector[32..64]);
        let parent_ok = target(up) == parent || (parent == self.root && target(up) == 0);
        if &dot[..11] != b".          "
            || &up[..11] != b"..         "
            || dot[11] & up[11] & 0x10 == 0
            || target(dot) != directory
            || !parent_ok
        {
            return Err(Damage("a directory's . or .. is wrong"));
        }
        Ok(())
    }

    fn walk_tree(&mut self, seen: &mut [u8]) -> Result<(), Damage> {
        let mut sector = buffer(self.bytes as usize)?;
        // Each with its parent, which its `..` must name.
        let mut directories = Vec::new();
        directories.try_reserve(1).map_err(|_| MEMORY)?;
        directories.push((self.root, 0));
        self.walk(self.root, seen)?;
        // Each directory's chain was walked when it was found, so it ends.
        while let Some((directory, parent)) = directories.pop() {
            let mut cluster = directory;
            if directory != self.root {
                self.check_dots(directory, parent, &mut sector)?;
            }
            'chain: loop {
                let first = u64::from(self.data_start)
                    + u64::from(cluster - 2) * u64::from(self.per_cluster);
                for n in 0..u64::from(self.per_cluster) {
                    self.device
                        .read_blocks(first + n, &mut sector)
                        .map_err(|_| IO)?;
                    for raw in sector.chunks_exact(32) {
                        if raw[0] == 0 {
                            break 'chain;
                        }
                        // Deleted, a part of a long name, the label, `.`, `..`.
                        if raw[0] == 0xe5 || raw[11] & 0x08 != 0 || raw[0] == b'.' {
                            continue;
                        }
                        let start = u16_at(raw, 20) << 16 | u16_at(raw, 26);
                        let size = u32_at(raw, 28);
                        if raw[11] & 0x10 != 0 {
                            self.walk(start, seen)?;
                            directories.try_reserve(1).map_err(|_| MEMORY)?;
                            directories.push((start, directory));
                        } else {
                            let length = if start == 0 {
                                0
                            } else {
                                self.walk(start, seen)?
                            };
                            let needed = size.div_ceil(self.per_cluster * self.bytes);
                            if length != needed {
                                return Err(Damage("a file's size and chain differ"));
                            }
                        }
                    }
                }
                let next = self.entry(cluster)?;
                if next >= END {
                    break;
                }
                cluster = next;
            }
        }
        Ok(())
    }
}

/// Whether the FAT32 volume on `device` is whole and was closed properly.
/// Reads only.
pub fn check(device: &mut dyn BlockDevice) -> Result<(), Damage> {
    let mut volume = Volume::open(device)?;
    let media = volume.entry(0)?;
    let flags = volume.entry(1)?;
    if media & MASK != 0x0fff_ff00 | volume.media || flags & 0x03ff_ffff != 0x03ff_ffff {
        return Err(Damage("bad first FAT entries"));
    }
    if flags & CLEAN == 0 {
        return Err(Damage("marked as not cleanly unmounted"));
    }
    if flags & NO_HARD_ERROR == 0 {
        return Err(Damage("marked as having had disk errors"));
    }
    volume.compare_fats()?;
    let mut seen = buffer((volume.clusters as usize + 2).div_ceil(8))?;
    volume.walk_tree(&mut seen)?;
    for cluster in 2..=volume.clusters + 1 {
        let used = seen[cluster as usize / 8] & (1 << (cluster % 8)) != 0;
        if !used && !matches!(volume.entry(cluster)?, 0 | BAD) {
            return Err(Damage("clusters that no file has"));
        }
    }
    Ok(())
}
