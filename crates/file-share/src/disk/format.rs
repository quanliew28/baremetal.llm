//! FAT32, without a partition table: `fs-mount` reads a volume at block 0 and
//! macOS, Windows and Linux all take such a removable disk. FAT16 and exFAT
//! are not made, since nothing here could write to the one or check either.

use block_device::{BlockDevice, BlockError, BlockInfo};

/// Below this FAT32 cannot be had: it must have 65 525 clusters.
pub const MIN_DISK: u64 = 34 * 1024 * 1024;
const MIN_CLUSTERS: u64 = 65_525;
const MAX_CLUSTERS: u64 = 0x0fff_ffee;
/// The data region starts on such a boundary.
const ALIGN: u64 = 64 * 1024;
const BACKUP: u64 = 6;
/// Sectors zeroed in one request.
const ZEROS: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatError {
    TooSmall,
    TooLarge,
    ReadOnly,
    /// A label is up to 11 ASCII letters, digits, spaces, `-` or `_`.
    Label,
    Device(BlockError),
}

pub(crate) struct Plan {
    geometry: Geometry,
    label: [u8; 11],
    named: bool,
}

struct Geometry {
    sector: u64,
    per_cluster: u64,
    total: u64,
    reserved: u64,
    fat: u64,
    clusters: u64,
}

fn geometry(sector: u64, blocks: u64) -> Result<Geometry, FormatError> {
    if blocks.saturating_mul(sector) < MIN_DISK {
        return Err(FormatError::TooSmall);
    }
    let total = u32::try_from(blocks).map_err(|_| FormatError::TooLarge)?;
    let total = u64::from(total);
    let bytes = total * sector;
    // Microsoft's table, with 512-byte clusters for the small disks.
    let cluster = match bytes {
        b if b <= 260 << 20 => 512,
        b if b <= 8 << 30 => 4096,
        b if b <= 16 << 30 => 8192,
        b if b <= 32 << 30 => 16384,
        _ => 32768,
    };
    let per_cluster = (cluster / sector).max(1);
    let align = (ALIGN / sector).max(per_cluster);
    // A FAT large enough for all the clusters that could ever follow it is
    // at most a few sectors more than needed.
    let most = total / per_cluster;
    let fat = ((most + 2) * 4).div_ceil(sector);
    let data_start = (32 + 2 * fat).next_multiple_of(align);
    let clusters = total.saturating_sub(data_start) / per_cluster;
    if clusters < MIN_CLUSTERS {
        return Err(FormatError::TooSmall);
    }
    if clusters > MAX_CLUSTERS {
        return Err(FormatError::TooLarge);
    }
    let reserved = data_start - 2 * fat;
    if reserved > u64::from(u16::MAX) {
        return Err(FormatError::TooLarge);
    }
    Ok(Geometry {
        sector,
        per_cluster,
        total,
        reserved,
        fat,
        clusters,
    })
}

fn label_bytes(label: &str) -> Result<[u8; 11], FormatError> {
    let ok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'-' | b'_');
    if label.len() > 11 || !label.bytes().all(ok) || label.starts_with(' ') {
        return Err(FormatError::Label);
    }
    let mut out = [b' '; 11];
    for (to, from) in out.iter_mut().zip(label.bytes()) {
        *to = from.to_ascii_uppercase();
    }
    Ok(out)
}

fn put16(sector: &mut [u8], at: usize, value: u16) {
    sector[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(sector: &mut [u8], at: usize, value: u32) {
    sector[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// What [`format`] would do, refused here if it cannot: before a byte changes.
pub(crate) fn plan(info: BlockInfo, label: &str) -> Result<Plan, FormatError> {
    if info.read_only {
        return Err(FormatError::ReadOnly);
    }
    if !matches!(info.block_size, 512 | 1024 | 2048 | 4096) {
        return Err(FormatError::Device(BlockError::Unsupported));
    }
    let geometry = geometry(u64::from(info.block_size), info.block_count)?;
    let named = !label.is_empty();
    let label = if named {
        label_bytes(label)?
    } else {
        *b"NO NAME    "
    };
    Ok(Plan {
        geometry,
        label,
        named,
    })
}

/// Writes an empty FAT32 volume that fills `device`. An empty `label` gives
/// the volume none.
pub fn format(device: &mut dyn BlockDevice, label: &str) -> Result<(), FormatError> {
    let Plan {
        geometry: g,
        label,
        named,
    } = plan(device.info(), label)?;
    let size = g.sector as usize;
    let io = FormatError::Device;

    // Everything before the data, and the root directory.
    let zeros = [0u8; ZEROS];
    let mut lba = 0;
    let end = g.reserved + 2 * g.fat + g.per_cluster;
    while lba < end {
        let count = (end - lba).min(ZEROS as u64 / g.sector);
        device
            .write_blocks(lba, &zeros[..count as usize * size])
            .map_err(io)?;
        lba += count;
    }

    let mut s = [0u8; 4096];
    let s = &mut s[..size];
    s[..3].copy_from_slice(&[0xeb, 0x58, 0x90]);
    s[3..11].copy_from_slice(b"BMLLM   ");
    put16(s, 11, g.sector as u16);
    s[13] = g.per_cluster as u8;
    put16(s, 14, g.reserved as u16);
    s[16] = 2; // FATs
    s[21] = 0xf8; // fixed disk
    put16(s, 24, 63); // the usual fiction for a disk addressed by block
    put16(s, 26, 255);
    put32(s, 32, g.total as u32);
    put32(s, 36, g.fat as u32);
    put32(s, 44, 2); // root cluster
    put16(s, 48, 1); // FSInfo
    put16(s, 50, BACKUP as u16);
    s[64] = 0x80;
    s[66] = 0x29;
    // No clock: a serial number from what differs between disks and formats.
    let serial = crate::version::next() as u32 ^ (g.total as u32).rotate_left(16);
    put32(s, 67, serial);
    s[71..82].copy_from_slice(&label);
    s[82..90].copy_from_slice(b"FAT32   ");
    s[510..512].copy_from_slice(&[0x55, 0xaa]);
    device.write_blocks(0, s).map_err(io)?;
    device.write_blocks(BACKUP, s).map_err(io)?;

    s.fill(0);
    put32(s, 0, 0x4161_5252);
    put32(s, 484, 0x6141_7272);
    put32(s, 488, g.clusters as u32 - 1);
    put32(s, 492, 3);
    put32(s, 508, 0xaa55_0000);
    device.write_blocks(1, s).map_err(io)?;
    device.write_blocks(BACKUP + 1, s).map_err(io)?;

    s.fill(0);
    put32(s, 0, 0x0fff_fff8);
    put32(s, 4, 0x0fff_ffff); // clean, no errors
    put32(s, 8, 0x0fff_ffff); // the root directory's one cluster
    device.write_blocks(g.reserved, s).map_err(io)?;
    device.write_blocks(g.reserved + g.fat, s).map_err(io)?;

    if named {
        s.fill(0);
        s[..11].copy_from_slice(&label);
        s[11] = 0x08;
        put16(s, 24, 0x21); // 1980-01-01
        device.write_blocks(g.reserved + 2 * g.fat, s).map_err(io)?;
    }
    device.flush().map_err(io)
}
