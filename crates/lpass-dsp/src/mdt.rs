//! The DSP's image as the phone's own files hold it: `adsp.mdt` (an ELF32
//! header, the program headers and the signature's hash segment) and one
//! `adsp.bNN` for each segment with content. Nothing here checks a signature:
//! only the secure world does.

use alloc::vec::Vec;

use crate::bytes::{u16_at, u32_at};

const EHDR: usize = 52;
const PHDR: usize = 32;
const PT_LOAD: u32 = 1;
const HASH_TYPE: u32 = 2;
const RELOCATABLE: u32 = 1 << 27;

pub const MAX_SEGMENTS: usize = 48;
/// The largest metadata taken: what the secure world is given.
pub const MAX_METADATA: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdtError {
    /// Not an ELF32 header with program headers, or too long.
    Header,
    /// A segment's sizes or addresses make no sense.
    Segment,
    /// The image does not fit the memory reserved for it.
    TooLarge,
    /// The header file's length is not headers plus hash segment.
    Metadata,
    /// Nothing to load.
    Empty,
}

/// One segment to place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The number in the file's name (`bNN`).
    pub index: usize,
    /// Where in the reserved memory.
    pub offset: u32,
    pub file_size: u32,
    pub memory_size: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub segments: Vec<Segment>,
    /// Bytes from the start of the reserved memory, a multiple of 4096.
    pub size: u32,
    pub relocatable: bool,
}

/// Checks `mdt` against a reserved memory of `room` bytes at `base`.
pub fn plan(mdt: &[u8], base: u32, room: u32) -> Result<Plan, MdtError> {
    let ident = mdt.get(..6).ok_or(MdtError::Header)?;
    if ident != b"\x7fELF\x01\x01" || mdt.len() > MAX_METADATA {
        return Err(MdtError::Header);
    }
    let phoff = u32_at(mdt, 28).ok_or(MdtError::Header)? as usize;
    let phentsize = u16_at(mdt, 42).ok_or(MdtError::Header)? as usize;
    let count = u16_at(mdt, 44).ok_or(MdtError::Header)? as usize;
    if phoff != EHDR || phentsize != PHDR || !(1..=MAX_SEGMENTS).contains(&count) {
        return Err(MdtError::Header);
    }
    let headers = EHDR + PHDR * count;
    if headers > mdt.len() {
        return Err(MdtError::Header);
    }
    let field = |i: usize, at: usize| u32_at(mdt, EHDR + PHDR * i + at).unwrap_or(0);
    let mut hashes = 0u64;
    let mut load = Vec::new();
    let (mut low, mut high, mut relocatable) = (u32::MAX, 0u64, false);
    for i in 0..count {
        let (kind, paddr) = (field(i, 0), field(i, 12));
        let (file_size, memory_size, flags) = (field(i, 16), field(i, 20), field(i, 24));
        if (flags >> 24) & 7 == HASH_TYPE {
            hashes += u64::from(file_size);
            continue;
        }
        if kind != PT_LOAD || memory_size == 0 {
            continue;
        }
        let end = u64::from(paddr) + u64::from(memory_size);
        if file_size > memory_size || end > u64::from(u32::MAX) {
            return Err(MdtError::Segment);
        }
        relocatable |= flags & RELOCATABLE != 0;
        low = low.min(paddr);
        high = high.max(end);
        load.push(Segment {
            index: i,
            offset: paddr,
            file_size,
            memory_size,
        });
    }
    if load.is_empty() {
        return Err(MdtError::Empty);
    }
    if headers as u64 + hashes != mdt.len() as u64 || hashes == 0 {
        return Err(MdtError::Metadata);
    }
    let start = if relocatable { low } else { base };
    if low < start {
        return Err(MdtError::Segment);
    }
    let size = (high - u64::from(start)).next_multiple_of(4096);
    if size > u64::from(room) {
        return Err(MdtError::TooLarge);
    }
    for s in &mut load {
        s.offset -= start;
    }
    let mut sorted = load.clone();
    sorted.sort_unstable_by_key(|s| s.offset);
    if sorted
        .windows(2)
        .any(|w| u64::from(w[0].offset) + u64::from(w[0].memory_size) > u64::from(w[1].offset))
    {
        return Err(MdtError::Segment);
    }
    Ok(Plan {
        segments: load,
        size: size as u32,
        relocatable,
    })
}
