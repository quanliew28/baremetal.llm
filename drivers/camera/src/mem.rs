//! The frames' memory, its layout, and the SMMU page tables over it.

use crate::Error;

pub const PAGE: u64 = 4096;
/// The device's address of the first frame. Below the phone's RAM, so that a
/// write that got round the SMMU would not land in it.
pub const IOVA: u64 = 0x4000_0000;
/// Frames in the buffer the write master fills in turn.
pub const SLOTS: usize = 2;
/// The largest frame taken.
pub const MAX_FRAME_BYTES: u64 = 16 << 20;
/// Room past a frame: the write master runs a little past its end.
pub const SPILL: u64 = 64 << 10;
/// Unmapped bytes before the first and after the last slot.
pub const GUARD: u64 = 64 << 10;
/// The byte guards are filled with.
pub const FILL: u8 = 0xa5;
/// Third-level tables, 2 MiB each.
const THIRDS: u64 = (SLOTS as u64 * (MAX_FRAME_BYTES + SPILL)).div_ceil(2 << 20);
const TABLE_BYTES: u64 = (2 + THIRDS) * PAGE;
/// What the platform must hand in, page aligned and physically contiguous.
pub const BUFFER_BYTES: u64 =
    TABLE_BYTES + GUARD + SLOTS as u64 * (MAX_FRAME_BYTES + SPILL) + GUARD;

/// Memory the device writes. Offsets are from its start.
pub trait Memory {
    fn phys(&self) -> u64;
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn write(&mut self, at: u64, data: &[u8]);
    fn read(&mut self, at: u64, into: &mut [u8]);
    /// Cleans and invalidates the cache over the range, with a barrier.
    fn flush(&mut self, at: u64, len: u64);
}

/// Bytes a RAW10 line takes: four pixels in five bytes, rounded up to the
/// write master's 16.
pub const fn stride(width: u32) -> u32 {
    (width * 10 / 8 + 15) & !15
}

/// Where everything is for one frame size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub frame: u64,
    /// A slot: a frame and its room to spill, whole pages.
    pub slot: u64,
}

impl Layout {
    pub fn new(width: u32, height: u32) -> Result<Layout, Error> {
        let stride = stride(width);
        let frame = u64::from(stride) * u64::from(height);
        if frame == 0 || frame > MAX_FRAME_BYTES {
            return Err(Error::FrameSize);
        }
        Ok(Layout {
            width,
            height,
            stride,
            frame,
            slot: (frame + SPILL).div_ceil(PAGE) * PAGE,
        })
    }

    /// Offset of slot `n` in the buffer.
    pub fn slot_at(&self, n: usize) -> u64 {
        TABLE_BYTES + GUARD + n as u64 * self.slot
    }

    /// The device's address of slot `n`.
    pub fn iova(&self, n: usize) -> u64 {
        IOVA + n as u64 * self.slot
    }

    /// Bytes mapped for the device.
    pub fn mapped(&self) -> u64 {
        SLOTS as u64 * self.slot
    }
}

fn fill(mem: &mut impl Memory, from: u64, len: u64, byte: u8) {
    let chunk = [byte; 256];
    let mut at = from;
    while at < from + len {
        let n = (from + len - at).min(chunk.len() as u64);
        mem.write(at, &chunk[..n as usize]);
        at += n;
    }
}

/// Fills guards and slots, writes the tables, and pushes it all to memory.
/// Returns the table root's physical address.
pub(crate) fn prepare(mem: &mut impl Memory, layout: &Layout) -> Result<u64, Error> {
    let base = mem.phys();
    if mem.len() < BUFFER_BYTES || !base.is_multiple_of(PAGE) {
        return Err(Error::Buffer);
    }
    fill(mem, 0, TABLE_BYTES, 0);
    fill(mem, TABLE_BYTES, 2 * GUARD + layout.mapped(), FILL);
    // A table descriptor, and a page: non-cacheable (attribute 0), for
    // unprivileged use, outer shareable, accessed, not global.
    const TABLE: u64 = 3;
    const LEAF: u64 = 3 | 1 << 6 | 2 << 8 | 1 << 10 | 1 << 11;
    let entry = |mem: &mut dyn FnMut(u64, &[u8]), table: u64, index: u64, value: u64| {
        mem(table * PAGE + index * 8, &value.to_le_bytes());
    };
    let mut put = |at: u64, data: &[u8]| mem.write(at, data);
    entry(&mut put, 0, IOVA >> 30 & 0x1ff, (base + PAGE) | TABLE);
    let pages = layout.mapped() / PAGE;
    let data = base + layout.slot_at(0);
    for t in 0..pages.div_ceil(512) {
        let third = 2 + t;
        entry(
            &mut put,
            1,
            (IOVA >> 21 & 0x1ff) + t,
            (base + third * PAGE) | TABLE,
        );
        for p in 0..512.min(pages - t * 512) {
            entry(&mut put, third, p, (data + (t * 512 + p) * PAGE) | LEAF);
        }
    }
    mem.flush(0, layout.slot_at(SLOTS) + GUARD);
    Ok(base)
}

/// How many bytes past the frame slot `n` was written, and an error if the
/// room ran out or a guard changed.
pub(crate) fn check(mem: &mut impl Memory, layout: &Layout) -> Result<u64, Error> {
    let mut chunk = [0u8; 256];
    let mut changed = |mem: &mut dyn Memory, from: u64, len: u64| {
        let mut last = None;
        let mut at = from;
        while at < from + len {
            let n = (from + len - at).min(chunk.len() as u64) as usize;
            mem.read(at, &mut chunk[..n]);
            if let Some(i) = chunk[..n].iter().rposition(|&b| b != FILL) {
                last = Some(at - from + i as u64 + 1);
            }
            at += n as u64;
        }
        last
    };
    mem.flush(TABLE_BYTES, 2 * GUARD + layout.mapped());
    let after = layout.slot_at(SLOTS);
    if changed(mem, TABLE_BYTES, GUARD).is_some() || changed(mem, after, GUARD).is_some() {
        return Err(Error::Guard);
    }
    let mut spill = 0;
    for n in 0..SLOTS {
        let past = layout.slot_at(n) + layout.frame;
        let room = layout.slot - layout.frame;
        spill = spill.max(changed(mem, past, room).unwrap_or(0));
        if spill > room - PAGE {
            return Err(Error::Guard);
        }
    }
    Ok(spill)
}
