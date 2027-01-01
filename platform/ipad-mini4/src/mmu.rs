//! Identity map of the iPad mini 4 (4 KiB granule, 39-bit addresses).
//!
//! * devices `0x2_0000_0000..0x2_2000_0000`: Device-nGnRnE, as Apple's buses
//!   want it (a posted write is an error there)
//! * the RAM the boot loader gave us: Normal write-back, to the page. What lies
//!   beside it belongs to the firmware and must not even be read ahead.
//! * the framebuffer: Normal non-cacheable

use platform_qemu_virt::fdt::MemoryRegion;
pub use platform_qemu_virt::mmu::{
    clean_invalidate_range, clean_range, dc_civac, dsb_ish, dsb_sy, ic_iallu, invalidate_range, isb,
};

const PAGE: u64 = 4096;
const BLOCK: u64 = 2 << 20;
/// First address the map cannot hold: 39 bits.
const END: u64 = 1 << 39;
pub const DEVICES: MemoryRegion = MemoryRegion {
    base: 0x2_0000_0000,
    size: 0x2000_0000,
};

const VALID: u64 = 1;
const TABLE_OR_PAGE: u64 = 0b11;
const ACCESSED: u64 = 1 << 10;
const INNER_SHARED: u64 = 3 << 8;
const NEVER_EXECUTE: u64 = 3 << 53;
const ADDRESS: u64 = 0x0000_FFFF_FFFF_F000;
// MAIR: 0 Device-nGnRnE, 1 Normal write-back, 2 Normal non-cacheable.
const MAIR: u64 = 0x44 << 16 | 0xFF << 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Device,
    Cached,
    Uncached,
}

impl Kind {
    const fn bits(self) -> u64 {
        ACCESSED
            | match self {
                Self::Device => NEVER_EXECUTE,
                Self::Cached => 1 << 2 | INNER_SHARED,
                Self::Uncached => 2 << 2 | INNER_SHARED | NEVER_EXECUTE,
            }
    }
}

#[repr(C, align(4096))]
#[derive(Clone, Copy)]
pub struct Table([u64; 512]);

impl Table {
    pub const EMPTY: Self = Self([0; 512]);
}

/// Builds tables in `pool`, whose first entry is the top table.
pub struct Builder<'a> {
    pool: &'a mut [Table],
    base: u64,
    used: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    NoTables,
    OutOfRange,
}

impl<'a> Builder<'a> {
    /// `base`: the address of `pool`.
    pub fn new(pool: &'a mut [Table], base: u64) -> Self {
        pool.fill(Table::EMPTY);
        Self {
            pool,
            base,
            used: 1,
        }
    }

    fn table(&mut self, parent: usize, entry: usize) -> Result<usize, MapError> {
        let old = self.pool[parent].0[entry];
        if old & TABLE_OR_PAGE == TABLE_OR_PAGE {
            return Ok((((old & ADDRESS) - self.base) / PAGE) as usize);
        }
        let new = self.used;
        if new >= self.pool.len() {
            return Err(MapError::NoTables);
        }
        self.used += 1;
        if old & VALID != 0 {
            // A block becomes the same map in pages.
            for (i, slot) in self.pool[new].0.iter_mut().enumerate() {
                *slot = (old + i as u64 * PAGE) | TABLE_OR_PAGE;
            }
        }
        self.pool[parent].0[entry] = (self.base + new as u64 * PAGE) | TABLE_OR_PAGE;
        Ok(new)
    }

    /// Maps the whole pages inside `region`, in blocks where they fit.
    pub fn map(&mut self, region: MemoryRegion, kind: Kind) -> Result<(), MapError> {
        let mut at = region.base.next_multiple_of(PAGE);
        let end = region
            .base
            .checked_add(region.size)
            .ok_or(MapError::OutOfRange)?
            & !(PAGE - 1);
        if end > END {
            return Err(MapError::OutOfRange);
        }
        while at < end {
            let l2 = self.table(0, (at >> 30) as usize)?;
            let entry = (at >> 21) as usize % 512;
            if at.is_multiple_of(BLOCK) && end - at >= BLOCK {
                self.pool[l2].0[entry] = at | kind.bits() | VALID;
                at += BLOCK;
                continue;
            }
            let l3 = self.table(l2, entry)?;
            self.pool[l3].0[(at >> 12) as usize % 512] = at | kind.bits() | TABLE_OR_PAGE;
            at += PAGE;
        }
        Ok(())
    }

    #[cfg(test)]
    fn walk(&self, address: u64) -> Option<u64> {
        let mut table = 0;
        for shift in [30, 21, 12] {
            let entry = self.pool[table].0[(address >> shift) as usize % 512];
            if entry & VALID == 0 {
                return None;
            }
            if shift == 12 || entry & TABLE_OR_PAGE == VALID {
                assert_eq!(entry & ADDRESS, address >> shift << shift);
                return Some(entry & !ADDRESS & !TABLE_OR_PAGE);
            }
            table = (((entry & ADDRESS) - self.base) / PAGE) as usize;
        }
        None
    }
}

/// One top table, one for the devices, two for 2 GiB of RAM, and pages at the
/// edges of the RAM ranges and the framebuffer.
const POOL: usize = 32;
static mut TABLES: [Table; POOL] = [Table::EMPTY; POOL];

/// Builds the map and turns the MMU and the caches on. Call once, on the first
/// core, with the MMU off.
pub fn init(ram: &[MemoryRegion], framebuffer: Option<MemoryRegion>) -> Result<(), MapError> {
    let start = &raw mut TABLES;
    // SAFETY: one core runs, `init` is called once, and nothing else names
    // TABLES; the walker reads it only after the switch below.
    let pool = unsafe { &mut *start };
    let top = pool.as_ptr() as u64;
    let mut map = Builder::new(pool, top);
    map.map(DEVICES, Kind::Device)?;
    for region in ram {
        map.map(*region, Kind::Cached)?;
    }
    if let Some(fb) = framebuffer {
        // Whole pages around it: the last row may end inside one.
        let base = fb.base & !(PAGE - 1);
        let size = (fb.base + fb.size).next_multiple_of(PAGE) - base;
        map.map(MemoryRegion { base, size }, Kind::Uncached)?;
    }
    enable(top);
    Ok(())
}

/// Takes the caches away from `len` bytes at `start`, whole 2 MiB blocks that
/// [`init`] mapped as such: a device reads and writes them too. False, and
/// nothing changed, if they are not. Programs cannot run there any more.
///
/// # Safety
/// The caller must own the memory, with nothing in it that is still needed,
/// and be the only one that changes the map.
pub unsafe fn uncache(start: usize, len: usize) -> bool {
    let block = BLOCK as usize;
    if !start.is_multiple_of(block) || !len.is_multiple_of(block) {
        return false;
    }
    let top = (&raw mut TABLES).cast::<u64>();
    let entry = |at: usize| {
        // SAFETY: the tables that `init` built; a valid entry of the first
        // names another one of them. Volatile, since the walker reads them.
        unsafe {
            let upper = top.add(at >> 30).read_volatile();
            if upper & TABLE_OR_PAGE != TABLE_OR_PAGE {
                return None;
            }
            let entry = ((upper & ADDRESS) as *mut u64).add(at >> 21 & 511);
            (entry.read_volatile() & TABLE_OR_PAGE == VALID).then_some(entry)
        }
    };
    let blocks = || (start..start + len).step_by(block);
    if !blocks().all(|at| entry(at).is_some()) {
        return false;
    }
    clean_invalidate_range(start, start + len);
    dsb_sy();
    for at in blocks() {
        let Some(entry) = entry(at) else { return false };
        // SAFETY: the memory is the caller's alone, so nobody uses it while it
        // is not mapped. No entry at all between the two, as the architecture
        // asks; the other core forgets the old one as well.
        unsafe {
            entry.write_volatile(0);
            core::arch::asm!(
                "dsb ishst",
                "tlbi vaae1is, {}",
                "dsb ish",
                "isb",
                in(reg) at >> 12,
                options(nostack)
            );
            entry.write_volatile(at as u64 | Kind::Uncached.bits() | VALID);
            core::arch::asm!("dsb ishst", "isb", options(nostack));
        }
    }
    // What was read ahead before the change.
    clean_invalidate_range(start, start + len);
    dsb_sy();
    true
}

fn enable(top: u64) {
    // SAFETY: the documented order for turning the MMU on at EL1. The map is
    // the identity and holds the running code, its stack and data; the tables
    // were written with the MMU off, so they are in memory.
    unsafe {
        let sizes: u64;
        core::arch::asm!("mrs {}, id_aa64mmfr0_el1", out(reg) sizes, options(nomem, nostack));
        // Physical size: what this core has, at most 40 bits.
        let ips = (sizes & 0xF).min(2);
        // 39-bit addresses, 4 KiB pages, write-back shared walks, no TTBR1.
        let tcr = 25 | 1 << 8 | 1 << 10 | 3 << 12 | 1 << 23 | ips << 32;
        core::arch::asm!(
            "dsb sy",
            "msr mair_el1, {mair}",
            "msr tcr_el1, {tcr}",
            "msr ttbr0_el1, {top}",
            "isb",
            "tlbi vmalle1",
            "ic iallu",
            "dsb sy",
            "isb",
            mair = in(reg) MAIR,
            tcr = in(reg) tcr,
            top = in(reg) top,
            options(nostack)
        );
        let mut sctlr: u64;
        core::arch::asm!("mrs {}, sctlr_el1", out(reg) sctlr, options(nomem, nostack));
        // No alignment checks (A, SA); MMU, data and instruction cache on.
        sctlr = sctlr & !(1 << 1 | 1 << 3) | 1 | 1 << 2 | 1 << 12;
        core::arch::asm!("msr sctlr_el1, {}", "isb", in(reg) sctlr, options(nostack));

        // The second core reads this with its MMU still off.
        let shared = &raw mut platform_qemu_virt::worker::BMLLM_SECONDARY_MMU;
        *shared = [MAIR, tcr, top, sctlr];
        clean_invalidate_range(shared as usize, shared as usize + 32);
        dsb_sy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x8_0010_0000;

    fn region(base: u64, end: u64) -> MemoryRegion {
        MemoryRegion {
            base,
            size: end - base,
        }
    }

    #[test]
    fn maps_exactly_the_given_pages() {
        let mut pool = vec![Table::EMPTY; POOL];
        let mut map = Builder::new(&mut pool, BASE);
        map.map(DEVICES, Kind::Device).unwrap();
        map.map(region(0x8_0000_4000, 0x8_7A12_3000), Kind::Cached)
            .unwrap();
        map.map(region(0x8_7E40_0000, 0x8_7F00_0000), Kind::Uncached)
            .unwrap();
        for (address, kind) in [
            (0x1_FFFF_F000, None),
            (0x2_0000_0000, Some(Kind::Device)),
            (0x2_1FFF_F000, Some(Kind::Device)),
            (0x2_2000_0000, None),
            (0x8_0000_3000, None),
            (0x8_0000_4000, Some(Kind::Cached)),
            (0x8_0020_0000, Some(Kind::Cached)),
            (0x8_4000_0000, Some(Kind::Cached)),
            (0x8_7A12_2000, Some(Kind::Cached)),
            (0x8_7A12_3000, None),
            (0x8_7E3F_F000, None),
            (0x8_7E40_0000, Some(Kind::Uncached)),
            (0x8_7EFF_F000, Some(Kind::Uncached)),
            (0x8_7F00_0000, None),
        ] {
            assert_eq!(map.walk(address), kind.map(Kind::bits), "{address:x}");
        }
        assert!(map.used < 10);
    }

    #[test]
    fn a_page_inside_a_block_can_differ() {
        let mut pool = vec![Table::EMPTY; 4];
        let mut map = Builder::new(&mut pool, BASE);
        map.map(region(0x8_0000_0000, 0x8_0040_0000), Kind::Cached)
            .unwrap();
        map.map(region(0x8_0020_1000, 0x8_0020_2000), Kind::Uncached)
            .unwrap();
        assert_eq!(map.walk(0x8_0020_0000), Some(Kind::Cached.bits()));
        assert_eq!(map.walk(0x8_0020_1000), Some(Kind::Uncached.bits()));
        assert_eq!(map.walk(0x8_0020_2000), Some(Kind::Cached.bits()));
        // The pool is full now, and nothing outside 39 bits fits.
        let far = region(0x2_0000_0000, 0x2_0000_1000);
        assert_eq!(map.map(far, Kind::Device), Err(MapError::NoTables));
        let out = region(END - PAGE, END + PAGE);
        assert_eq!(map.map(out, Kind::Device), Err(MapError::OutOfRange));
    }
}
