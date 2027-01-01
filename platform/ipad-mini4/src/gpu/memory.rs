//! Memory that the processor and the GPU share, and the GPU's page tables.

/// A piece of memory with the address that the GPU's page tables name. The
/// processor's view of it is not cached.
#[derive(Clone, Copy, Debug)]
pub struct Memory {
    at: *mut u8,
    pub physical: u64,
    pub len: usize,
}

// SAFETY: a `Memory` names memory by address; nothing in it belongs to a core.
unsafe impl Send for Memory {}

impl Memory {
    /// # Safety
    /// `at` must stay valid for reads and writes of `len` bytes, and be used
    /// through `Memory` alone.
    pub unsafe fn new(at: *mut u8, physical: u64, len: usize) -> Self {
        Self { at, physical, len }
    }

    pub fn part(&self, offset: usize, len: usize) -> Self {
        assert!(offset <= self.len && len <= self.len - offset);
        Self {
            // SAFETY: inside, as just checked.
            at: unsafe { self.at.add(offset) },
            physical: self.physical + offset as u64,
            len,
        }
    }

    pub fn clear(&self) {
        let mut i = 0;
        while i < self.len {
            // SAFETY: inside, as the conditions say; the words are aligned.
            unsafe {
                let at = self.at.add(i);
                if at.cast::<u64>().is_aligned() && i + 8 <= self.len {
                    at.cast::<u64>().write_volatile(0);
                    i += 8;
                } else {
                    at.write_volatile(0);
                    i += 1;
                }
            }
        }
    }

    /// Some of the firmware's fields are not on a multiple of their size.
    pub fn put32(&self, offset: usize, value: u32) {
        assert!(offset + 4 <= self.len);
        // SAFETY: inside.
        let at = unsafe { self.at.add(offset).cast::<u32>() };
        if at.is_aligned() {
            // SAFETY: inside, and aligned.
            unsafe { at.write_volatile(value) };
            return;
        }
        for (i, byte) in value.to_le_bytes().into_iter().enumerate() {
            // SAFETY: inside.
            unsafe { self.at.add(offset + i).write_volatile(byte) };
        }
    }

    pub fn put64(&self, offset: usize, value: u64) {
        self.put32(offset, value as u32);
        self.put32(offset + 4, (value >> 32) as u32);
    }

    pub fn put_words(&self, offset: usize, words: &[u32]) {
        for (i, word) in words.iter().enumerate() {
            self.put32(offset + 4 * i, *word);
        }
    }

    pub fn put_bytes(&self, offset: usize, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(4);
        let mut at = offset;
        for c in &mut chunks {
            self.put32(at, u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            at += 4;
        }
        assert!(at + chunks.remainder().len() <= self.len);
        for (i, byte) in chunks.remainder().iter().enumerate() {
            // SAFETY: inside, as just checked.
            unsafe { self.at.add(at + i).write_volatile(*byte) };
        }
    }

    pub fn get32(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.len);
        // SAFETY: inside.
        let at = unsafe { self.at.add(offset).cast::<u32>() };
        if at.is_aligned() {
            // SAFETY: inside and aligned.
            return unsafe { at.read_volatile() };
        }
        // SAFETY: inside.
        u32::from_le_bytes(core::array::from_fn(|i| unsafe {
            self.at.add(offset + i).read_volatile()
        }))
    }
}

pub const PAGE: u64 = 4096;

/// What a page is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// The firmware's: past the GPU's cache, closed to programs.
    Firmware,
    /// Programs', past the GPU's cache.
    Direct,
    /// Programs', through the GPU's cache.
    Cached,
}

impl Access {
    const fn bits(self) -> u64 {
        const VALID: u64 = 1;
        const PAST_CACHE: u64 = 1 << 3;
        const PROTECTED: u64 = 1 << 62;
        match self {
            Self::Firmware => VALID | PAST_CACHE | PROTECTED,
            Self::Direct => VALID | PAST_CACHE,
            Self::Cached => VALID,
        }
    }
}

/// Hands out empty pages for tables.
#[derive(Debug)]
pub struct Pages {
    memory: Memory,
    used: usize,
}

impl Pages {
    pub fn new(memory: Memory) -> Self {
        Self { memory, used: 0 }
    }

    fn take(&mut self) -> Option<Memory> {
        let size = PAGE as usize;
        if self.used + size > self.memory.len {
            return None;
        }
        let page = self.memory.part(self.used, size);
        self.used += size;
        page.clear();
        Some(page)
    }

    fn at(&self, physical: u64) -> Memory {
        let offset = (physical - self.memory.physical) as usize;
        self.memory.part(offset, PAGE as usize)
    }
}

/// One address space: a table of 1024 words over tables of 512 entries over
/// tables of 512 pages, 40-bit addresses.
#[derive(Clone, Copy, Debug)]
pub struct Space {
    top: Memory,
}

impl Space {
    pub fn new(pages: &mut Pages) -> Option<Self> {
        Some(Self { top: pages.take()? })
    }

    pub fn root(&self) -> u64 {
        self.top.physical
    }

    /// Whole pages from `address`; false if there is no room for the tables.
    pub fn map(
        &self,
        pages: &mut Pages,
        address: u64,
        physical: u64,
        len: u64,
        access: Access,
    ) -> bool {
        assert!((address | physical).is_multiple_of(PAGE) && address + len <= 1 << 40);
        for i in 0..len.div_ceil(PAGE) {
            let at = address + i * PAGE;
            let Some(leaf) = self.leaf(pages, at) else {
                return false;
            };
            let entry = (physical + i * PAGE) | access.bits();
            leaf.put64((at >> 12) as usize % 512 * 8, entry);
        }
        true
    }

    fn leaf(&self, pages: &mut Pages, at: u64) -> Option<Memory> {
        let slot = (at >> 30) as usize * 4;
        let middle = match self.top.get32(slot) {
            0 => {
                let new = pages.take()?;
                self.top.put32(slot, (new.physical >> 8) as u32 | 1);
                new
            }
            old => pages.at(u64::from(old & !0xF) << 8),
        };
        let slot = (at >> 21) as usize % 512 * 8;
        let old = u64::from(middle.get32(slot)) | u64::from(middle.get32(slot + 4)) << 32;
        if old & 1 != 0 {
            return Some(pages.at(old & 0xFF_FFFF_F000));
        }
        let new = pages.take()?;
        middle.put64(slot, new.physical | 1);
        Some(new)
    }

    #[cfg(test)]
    pub fn walk(&self, pages: &Pages, at: u64) -> Option<u64> {
        let top = self.top.get32((at >> 30) as usize * 4);
        if top & 1 == 0 {
            return None;
        }
        let read = |table: &Memory, slot: usize| {
            u64::from(table.get32(slot * 8)) | u64::from(table.get32(slot * 8 + 4)) << 32
        };
        let middle = read(
            &pages.at(u64::from(top & !0xF) << 8),
            (at >> 21) as usize % 512,
        );
        if middle & 1 == 0 {
            return None;
        }
        let entry = read(
            &pages.at(middle & 0xFF_FFFF_F000),
            (at >> 12) as usize % 512,
        );
        (entry & 1 != 0).then_some(entry)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// Memory for tests, with a made-up physical address.
    pub fn memory(len: usize, physical: u64) -> Memory {
        let words: &'static mut [u64] = Box::leak(vec![0u64; len.div_ceil(8)].into_boxed_slice());
        // SAFETY: leaked, and named by nothing else.
        unsafe { Memory::new(words.as_mut_ptr().cast(), physical, len) }
    }

    #[test]
    fn words_go_where_they_are_put() {
        let m = memory(64, 0);
        m.put32(0x0E, 0x1234_5678);
        m.put64(0x20, 0x1_0000_0002);
        m.put_bytes(0x30, b"abcdef");
        assert_eq!(m.get32(0x0E), 0x1234_5678);
        assert_eq!(m.get32(0x0C), 0x5678_0000);
        assert_eq!((m.get32(0x20), m.get32(0x24)), (2, 1));
        assert_eq!(m.get32(0x34), 0x6665);
        m.part(0x20, 0x20).clear();
        assert_eq!((m.get32(0x24), m.get32(0x34)), (0, 0));
        assert_eq!(m.get32(0x0E), 0x1234_5678);
    }

    #[test]
    fn maps_pages_and_nothing_beside_them() {
        let mut pages = Pages::new(memory(16 * 4096, 0x8_4000_0000));
        let space = Space::new(&mut pages).unwrap();
        assert_eq!(space.root(), 0x8_4000_0000);
        assert!(space.map(
            &mut pages,
            0xE1_C020_0000,
            0x8_1234_5000,
            0x2001,
            Access::Firmware
        ));
        assert!(space.map(
            &mut pages,
            0x1_001F_F000,
            0x8_2000_0000,
            0x2000,
            Access::Cached
        ));
        assert!(space.map(
            &mut pages,
            0x1_0020_1000,
            0x2_0E10_4000,
            0x1000,
            Access::Direct
        ));
        for (at, entry) in [
            (0xE1_C01F_F000, None),
            (0xE1_C020_0000, Some(0x4000_0008_1234_5009)),
            (0xE1_C020_2000, Some(0x4000_0008_1234_7009)),
            (0xE1_C020_3000, None),
            (0x1_001F_F000, Some(0x8_2000_0001)),
            (0x1_0020_0000, Some(0x8_2000_1001)),
            (0x1_0020_1000, Some(0x2_0E10_4009)),
            (0x1_0020_2000, None),
            (0x2_0000_0000, None),
        ] {
            assert_eq!(space.walk(&pages, at), entry, "{at:x}");
        }
        // One top, two middle, three last tables.
        assert_eq!(pages.used, 6 * 4096);
    }

    #[test]
    fn says_when_there_is_no_room_for_tables() {
        let mut pages = Pages::new(memory(2 * 4096, 0x8_0000_0000));
        let space = Space::new(&mut pages).unwrap();
        assert!(!space.map(&mut pages, 0, 0x8_1000_0000, 4096, Access::Cached));
    }
}
