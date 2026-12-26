//! One match register and one unused context of the applications SMMU for the
//! chip's stream 0x1c01, exactly: the hypervisor takes no entry that covers it
//! together with the root port's 0x1c00, which stays unmatched and faults. The
//! tables map the arena at its own addresses and nothing else. Anything set up for
//! these streams already is a surprise and is left alone.

pub const STREAM: u32 = 0x1c01;
/// The bit in which the root port's stream differs: an entry for either is
/// a surprise.
pub const STREAM_MASK: u32 = 1;
/// One table of the first level and two of the second: the arena may cross
/// one 1 GiB boundary.
pub const TABLE_ENTRIES: usize = 3 * 512;
const BLOCK: u64 = 2 << 20;

const SCR0: u32 = 0x000;
const IDR0: u32 = 0x020;
const IDR1: u32 = 0x024;
const SGFSR: u32 = 0x048;
const SMR: u32 = 0x800;
const S2CR: u32 = 0xc00;
const CB_SCTLR: u32 = 0x00;
const CB_TCR2: u32 = 0x10;
const CB_TTBR0: u32 = 0x20;
const CB_TTBR1: u32 = 0x28;
const CB_TCR: u32 = 0x30;
const CB_MAIR0: u32 = 0x38;
const CB_MAIR1: u32 = 0x3c;
const CB_FSR: u32 = 0x58;
const CB_FAR: u32 = 0x60;
const CB_TLBIASID: u32 = 0x610;
const CB_TLBSYNC: u32 = 0x7f0;
const CB_TLBSTATUS: u32 = 0x7f4;

const VALID: u32 = 1 << 31;
/// The stream faults.
const S2CR_FAULT: u32 = 2 << 16;
const CBAR_STAGE_1: u32 = 1 << 16 | 3 << 8 | 0xf << 12;
const SCTLR_ON: u32 = 1 | 1 << 1 | 1 << 2 | 1 << 5 | 1 << 8 | 1 << 12;
/// 39-bit addresses, TTBR1 off.
const TCR: u32 = 25 | 1 << 8 | 1 << 10 | 3 << 12 | 1 << 23;
const TCR2: u32 = 1 | 1 << 4 | 7 << 15;
/// Attribute 0: normal memory, not cached.
const MAIR0: u32 = 0xf404_ff44;
/// A 2 MiB block, attribute 0, outer shareable, accessed, read and write.
const BLOCK_DESC: u64 = 1 | 1 << 6 | 2 << 8 | 1 << 10 | 1 << 11;
const FAULTS: u32 = 0xc000_01fe;
const POLLS: u32 = 100_000;
/// The architecture's most match registers; the count is not trusted beyond.
const MAX_MATCHES: u32 = 128;

/// The SMMU's register window of 1 MiB. Its reads are plain loads: the
/// hypervisor traps them.
pub trait Regs {
    fn read(&mut self, at: u32) -> u32;
    fn write(&mut self, at: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmmuError {
    /// Off, unmatched streams pass, or not a shape this is written for.
    NotAsKnown,
    /// Somebody matches PCIe0's streams already.
    Taken,
    /// No free match register or context.
    Full,
    /// This register did not take what was written.
    Refused { at: u32, wrote: u32, found: u32 },
}

/// Fills the three tables, which lie at physical address `at`, to map
/// `base..base+len` onto itself in 2 MiB blocks.
pub fn build_tables(tables: &mut [u64; TABLE_ENTRIES], at: u64, base: u64, len: u64) -> bool {
    let end = base.checked_add(len);
    let ok = at.is_multiple_of(4096)
        && base.is_multiple_of(BLOCK)
        && len.is_multiple_of(BLOCK)
        && len != 0
        && end.is_some_and(|end| end <= 1 << 32 && (end - 1) >> 30 <= (base >> 30) + 1);
    if !ok {
        return false;
    }
    tables.fill(0);
    let first = base >> 30;
    let mut pa = base;
    while pa < base + len {
        let gib = (pa >> 30) - first;
        tables[(pa >> 30) as usize] = (at + 4096 * (1 + gib)) | 3;
        tables[512 * (1 + gib as usize) + ((pa / BLOCK) % 512) as usize] = pa | BLOCK_DESC;
        pa += BLOCK;
    }
    true
}

#[derive(Clone, Copy, Debug)]
pub struct Attached {
    matching: u32,
    context: u32,
    page: u32,
    bank: u32,
    old_smr: u32,
    old_s2cr: u32,
    /// The global fault status from before, not ours.
    old_global: u32,
}

fn find(r: &mut impl Regs) -> Result<Attached, SmmuError> {
    let (idr0, idr1) = (r.read(IDR0), r.read(IDR1));
    let page: u32 = if idr1 >> 31 != 0 { 0x1_0000 } else { 0x1000 };
    let pages = 2u32 << ((idr1 >> 28) & 7);
    let (matches, contexts) = ((idr0 & 0xff).min(MAX_MATCHES), idr1 & 0xff);
    // On, no extended ids, and a stream without an entry faults.
    if r.read(SCR0) & (1 << 10 | 1 << 3 | 1) != 1 << 10
        || u64::from(pages) * u64::from(page) * 2 != 0x10_0000
    {
        return Err(SmmuError::NotAsKnown);
    }
    let mut used = [false; 256];
    let mut free = None;
    for n in 0..matches {
        let (smr, s2cr) = (r.read(SMR + 4 * n), r.read(S2CR + 4 * n));
        if smr & VALID == 0 {
            free = free.or(Some(n));
            continue;
        }
        used[(s2cr & 0xff) as usize] = true;
        let mask = (smr >> 16) & 0x7fff;
        if ((smr & 0x7fff) ^ STREAM) & !(mask | STREAM_MASK) == 0 {
            return Err(SmmuError::Taken);
        }
    }
    let matching = free.ok_or(SmmuError::Full)?;
    let bank = pages * page;
    // From the last on, as the other drivers here do.
    let context = (0..contexts.min(pages))
        .rev()
        .find(|&c| {
            !used[c as usize]
                && r.read(bank + c * page + CB_SCTLR) & 1 == 0
                && r.read(bank + c * page + CB_FSR) & FAULTS == 0
        })
        .ok_or(SmmuError::Full)?;
    Ok(Attached {
        matching,
        context,
        page,
        bank: bank + context * page,
        old_smr: r.read(SMR + 4 * matching),
        old_s2cr: r.read(S2CR + 4 * matching),
        old_global: r.read(SGFSR),
    })
}

fn forget(r: &mut impl Regs, a: &Attached) -> bool {
    r.write(a.bank + CB_TLBIASID, a.context);
    r.write(a.bank + CB_TLBSYNC, 0);
    (0..POLLS).any(|_| r.read(a.bank + CB_TLBSTATUS) & 1 == 0)
}

/// Sends the streams through the tables at physical address `tables`, which
/// the caller has built and cleaned from the caches.
pub fn attach(r: &mut impl Regs, tables: u64) -> Result<Attached, SmmuError> {
    let a = find(r)?;
    let root = tables | u64::from(a.context) << 48;
    r.write(a.bank + CB_SCTLR, 0);
    r.write(a.page + 0x800 + 4 * a.context, 1); // 64-bit
    r.write(a.page + 4 * a.context, CBAR_STAGE_1);
    r.write(a.bank + CB_TCR2, TCR2);
    r.write(a.bank + CB_TCR, TCR);
    r.write(a.bank + CB_TTBR0, root as u32);
    r.write(a.bank + CB_TTBR0 + 4, (root >> 32) as u32);
    r.write(a.bank + CB_TTBR1, 0);
    r.write(a.bank + CB_TTBR1 + 4, 0);
    r.write(a.bank + CB_MAIR0, MAIR0);
    r.write(a.bank + CB_MAIR1, 0);
    r.write(a.bank + CB_FSR, FAULTS);
    let clean = forget(r, &a);
    r.write(a.bank + CB_SCTLR, SCTLR_ON);
    r.write(S2CR + 4 * a.matching, a.context);
    let smr = VALID | STREAM;
    r.write(SMR + 4 * a.matching, smr);
    let mut refused = (!clean).then(|| SmmuError::Refused {
        at: a.bank + CB_TLBSTATUS,
        wrote: 0,
        found: r.read(a.bank + CB_TLBSTATUS),
    });
    for (at, wrote, mask) in [
        (a.bank + CB_TTBR0, root as u32, !0),
        (a.bank + CB_SCTLR, SCTLR_ON, 1),
        (S2CR + 4 * a.matching, a.context, 0x3_00ff),
        (SMR + 4 * a.matching, smr, !0),
    ] {
        let found = r.read(at);
        if (found ^ wrote) & mask != 0 && refused.is_none() {
            refused = Some(SmmuError::Refused { at, wrote, found });
        }
    }
    match refused {
        None => Ok(a),
        Some(e) => {
            detach(r, &a);
            Err(e)
        }
    }
}

/// `(status, address)` of a fault of the context, or a new global one.
pub fn fault(r: &mut impl Regs, a: &Attached) -> Option<(u32, u64)> {
    let status = r.read(a.bank + CB_FSR) & FAULTS;
    if status != 0 {
        let low = r.read(a.bank + CB_FAR);
        let high = r.read(a.bank + CB_FAR + 4);
        r.write(a.bank + CB_FSR, status);
        return Some((status, u64::from(high) << 32 | u64::from(low)));
    }
    let global = r.read(SGFSR);
    (global & !a.old_global != 0).then_some((global, 0))
}

/// Only with the chip in reset.
pub fn detach(r: &mut impl Regs, a: &Attached) {
    // The streams fault while the context goes.
    r.write(S2CR + 4 * a.matching, S2CR_FAULT | a.context);
    r.write(a.bank + CB_SCTLR, 0);
    forget(r, a);
    r.write(a.bank + CB_FSR, FAULTS);
    r.write(SMR + 4 * a.matching, a.old_smr);
    r.write(S2CR + 4 * a.matching, a.old_s2cr);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use std::boxed::Box;

    struct Fake {
        regs: BTreeMap<u32, u32>,
        /// Writes to match registers are ignored.
        locked: bool,
    }

    impl Regs for Fake {
        fn read(&mut self, at: u32) -> u32 {
            *self.regs.get(&at).unwrap_or(&0)
        }
        fn write(&mut self, at: u32, value: u32) {
            if self.locked && (SMR..S2CR).contains(&at) {
                return;
            }
            // A context's fault status is cleared by writing ones.
            let value = match at % 0x1000 {
                CB_FSR if at >= 0x8000 => self.read(at) & !value,
                _ => value,
            };
            self.regs.insert(at, value);
        }
    }

    fn fake() -> Fake {
        // 4 matches, 4 KiB pages, 128 of them a half, 8 contexts; SCR0 as the
        // phone was found; somebody's stream in match 0, context 7.
        let regs = [
            (IDR0, 4),
            (IDR1, 6 << 28 | 8),
            (SCR0, 0x0026_0406),
            (SMR, VALID),
            (S2CR, 7),
        ];
        Fake {
            regs: regs.into_iter().collect(),
            locked: false,
        }
    }

    #[test]
    fn a_free_match_and_context_are_used_and_put_back() {
        let mut f = fake();
        let a = attach(&mut f, 0x9000_0000).unwrap();
        assert_eq!((a.matching, a.context), (1, 6));
        assert_eq!(f.read(SMR + 4), VALID | 0x1c01);
        assert_eq!(f.read(S2CR + 4), 6);
        assert_eq!(f.read(a.bank + CB_TTBR0 + 4), 6 << 16);
        assert_eq!(fault(&mut f, &a), None);
        f.write(a.bank + CB_FAR, 0x1234_0000);
        f.regs.insert(a.bank + CB_FSR, 2);
        assert_eq!(fault(&mut f, &a), Some((2, 0x1234_0000)));
        detach(&mut f, &a);
        assert_eq!((f.read(SMR + 4), f.read(S2CR + 4)), (0, 0));
        assert_eq!(f.read(a.bank + CB_SCTLR), 0);
    }

    #[test]
    fn surprises_are_left_alone() {
        let mut f = fake();
        // Somebody's mask covers the chip's stream.
        f.write(SMR + 8, VALID | 0xf << 16 | 0x1c00);
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Taken);
        let mut f = fake();
        f.write(SMR + 8, VALID | 0x1c01);
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Taken);
        for bad in [0x0026_0407, 0x0026_040e, 0x0026_0006] {
            let mut f = fake();
            f.write(SCR0, bad);
            assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::NotAsKnown);
        }
        let mut f = fake();
        for n in 1..4 {
            f.write(SMR + 4 * n, VALID | n);
        }
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Full);
        let mut f = fake();
        f.locked = true;
        assert!(matches!(
            attach(&mut f, 0x9000_0000),
            Err(SmmuError::Refused { .. })
        ));
    }

    #[test]
    fn tables_map_the_arena_and_nothing_else() {
        let mut t = Box::new([0; TABLE_ENTRIES]);
        // 32 MiB over a 1 GiB boundary.
        assert!(build_tables(&mut t, 0x1000_0000, 0xbf00_0000, 32 << 20));
        assert_eq!(t[2], 0x1000_1003);
        assert_eq!(t[3], 0x1000_2003);
        let mapped: std::vec::Vec<u64> = t[512..].iter().copied().filter(|&e| e != 0).collect();
        assert_eq!(mapped.len(), 16);
        assert_eq!(mapped[0], 0xbf00_0000 | BLOCK_DESC);
        assert_eq!(mapped[15], 0xc0e0_0000 | BLOCK_DESC);
        assert_eq!(t[..512].iter().filter(|&&e| e != 0).count(), 2);
        for (base, len) in [
            (0x9010_0000, BLOCK),
            (0x9000_0000, 0x1000),
            (0x9000_0000, 0),
            (0xffe0_0000, 2 * BLOCK),
            (u64::MAX - BLOCK + 1, 2 * BLOCK),
        ] {
            assert!(!build_tables(&mut t, 0x1000_0000, base, len), "{base:#x}");
        }
    }
}
