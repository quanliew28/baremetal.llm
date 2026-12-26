//! SMEM: the table of partitions, the items in ours, and making an item.

use crate::bytes::{u16_at, u32_at};
use crate::shared::{Shared, SMEM_SIZE};

pub const APPS: u16 = 0;
pub const ADSP: u16 = 2;
pub const GLOBAL: u16 = 0xfffe;

const TOC: u32 = SMEM_SIZE - 0x1000;
const TABLE_HEADER: u32 = 32;
const TABLE_ENTRY: u32 = 48;
const PARTITION_HEADER: u32 = 32;
const ENTRY: u32 = 16;
const CANARY: u16 = 0xa5a5;
/// Entries walked in a partition before giving up.
const MAX_ITEMS: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition {
    pub at: u32,
    pub size: u32,
    pub cacheline: u32,
}

/// Where an item's content is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    pub at: u32,
    pub size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmemError {
    NoPartition,
    /// The partition's marks or entries make no sense.
    Damaged,
    NoRoom,
    Exists,
}

fn array<const N: usize>(s: &mut dyn Shared, at: u32) -> [u8; N] {
    let mut b = [0; N];
    s.read(at, &mut b);
    b
}

/// The partition of `a` and `b`.
pub fn partition(s: &mut dyn Shared, a: u16, b: u16) -> Option<Partition> {
    let head = array::<12>(s, TOC);
    let count = u32_at(&head, 8)?;
    if &head[..4] != b"$TOC" || u32_at(&head, 4)? != 1 || count > 64 {
        return None;
    }
    for i in 0..count {
        let e = array::<20>(s, TOC + TABLE_HEADER + i * TABLE_ENTRY);
        let (at, size) = (u32_at(&e, 0)?, u32_at(&e, 4)?);
        let (h0, h1) = (u16_at(&e, 12)?, u16_at(&e, 14)?);
        if at == 0 || size == 0 || !((h0, h1) == (a, b) || (h0, h1) == (b, a)) {
            continue;
        }
        let end = at.checked_add(size)?;
        let header = array::<12>(s, at);
        if end > TOC || size < PARTITION_HEADER || &header[..4] != b"$PRT" {
            return None;
        }
        return (u32_at(&header, 8)? == size).then_some(Partition {
            at,
            size,
            cacheline: u32_at(&e, 16)?,
        });
    }
    None
}

/// The marks of the space still free, from the partition's start.
fn marks(s: &mut dyn Shared, p: Partition) -> Result<(u32, u32), SmemError> {
    let low = s.word(p.at + 12);
    let high = s.word(p.at + 16);
    if low < PARTITION_HEADER || low > high || high > p.size {
        return Err(SmemError::Damaged);
    }
    Ok((low, high))
}

/// Walks the items that grow from the start of a partition; `end` is where
/// they stop.
fn walk_low(
    s: &mut dyn Shared,
    p: Partition,
    end: u32,
    mut see: impl FnMut(u16, Item),
) -> Result<(), SmemError> {
    let mut at = PARTITION_HEADER;
    for _ in 0..MAX_ITEMS {
        if at >= end {
            return (at == end).then_some(()).ok_or(SmemError::Damaged);
        }
        let e = array::<16>(s, p.at + at);
        let size = u32_at(&e, 4).unwrap_or(0);
        let pad = u32::from(u16_at(&e, 8).unwrap_or(0));
        let head = u32::from(u16_at(&e, 10).unwrap_or(0));
        let next = u64::from(at) + u64::from(ENTRY + head) + u64::from(size);
        if u16_at(&e, 0) != Some(CANARY) || pad > size || next > u64::from(end) {
            return Err(SmemError::Damaged);
        }
        see(
            u16_at(&e, 2).unwrap_or(0),
            Item {
                at: p.at + at + ENTRY + head,
                size: size - pad,
            },
        );
        at = next as u32;
    }
    Err(SmemError::Damaged)
}

/// The items that grow down from the end (the cached ones).
fn walk_high(s: &mut dyn Shared, p: Partition, low: u32, mut see: impl FnMut(u16, Item)) {
    if !p.cacheline.is_power_of_two() || p.cacheline > 4096 {
        return;
    }
    let step = ENTRY.next_multiple_of(p.cacheline);
    let Some(mut at) = p.size.checked_sub(step) else {
        return;
    };
    for _ in 0..MAX_ITEMS {
        if at <= low {
            return;
        }
        let e = array::<16>(s, p.at + at);
        let size = u32_at(&e, 4).unwrap_or(0);
        let pad = u32::from(u16_at(&e, 8).unwrap_or(0));
        if u16_at(&e, 0) != Some(CANARY) || size > at || pad > size {
            return;
        }
        see(
            u16_at(&e, 2).unwrap_or(0),
            Item {
                at: p.at + at - size,
                size: size - pad,
            },
        );
        let Some(next) = at.checked_sub(size + step) else {
            return;
        };
        at = next;
    }
}

/// Item `id` in the partition of the two, or in the global one.
pub fn find(s: &mut dyn Shared, id: u16) -> Option<Item> {
    for (a, b) in [(APPS, ADSP), (GLOBAL, GLOBAL)] {
        let Some(p) = partition(s, a, b) else {
            continue;
        };
        let Ok((low, high)) = marks(s, p) else {
            continue;
        };
        let mut found = None;
        let mut see = |item, at| {
            if item == id {
                found = found.or(Some(at));
            }
        };
        // What can be walked is used even if the walk then stops.
        let _ = walk_low(s, p, low, &mut see);
        walk_high(s, p, high, &mut see);
        if found.is_some() {
            return found;
        }
    }
    None
}

/// Makes item `id` of `bytes` bytes in our partition with the DSP. The caller
/// holds the hardware lock of the shared memory.
pub fn alloc(s: &mut dyn Shared, id: u16, bytes: u32) -> Result<Item, SmemError> {
    let p = partition(s, APPS, ADSP).ok_or(SmemError::NoPartition)?;
    let (low, high) = marks(s, p)?;
    let mut exists = false;
    walk_low(s, p, low, |item, _| exists |= item == id)?;
    walk_high(s, p, high, |item, _| exists |= item == id);
    if exists {
        return Err(SmemError::Exists);
    }
    let size = bytes.checked_next_multiple_of(8).ok_or(SmemError::NoRoom)?;
    let end = u64::from(low) + u64::from(ENTRY) + u64::from(size);
    if end > u64::from(high) {
        return Err(SmemError::NoRoom);
    }
    let at = p.at + low;
    s.write32(at, u32::from(CANARY) | u32::from(id) << 16);
    s.write32(at + 4, size);
    s.write32(at + 8, size - bytes);
    s.write32(at + 12, 0);
    for off in (0..size).step_by(4) {
        s.write32(at + ENTRY + off, 0);
    }
    s.barrier();
    s.write32(p.at + 12, end as u32);
    s.barrier();
    Ok(Item {
        at: at + ENTRY,
        size: bytes,
    })
}
