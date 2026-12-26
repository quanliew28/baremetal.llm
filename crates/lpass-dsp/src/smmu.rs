//! The DSP reads our sample buffers through the application processors' SMMU,
//! as stream 0x1801. This gives that stream page tables of ours over one
//! buffer, in a match register and a context nobody uses, and puts both back.
//! Anything set up for the stream already is a surprise, and is left alone.

/// The DSP's audio stream (`qcom,msm-audio-ion`).
pub const STREAM: u32 = 0x1801;
/// Where our buffer is in the stream's addresses.
const IOVA: u64 = 0x1000_0000;
/// What the DSP is told: the stream's low four bits in bits 32 to 35
/// (`qcom,smmu-sid-mask`).
pub const DSP_ADDRESS: u64 = IOVA | (STREAM as u64 & 0xf) << 32;
/// Entries of the three tables.
pub const TABLE_ENTRIES: usize = 3 * 512;
/// Most pages one buffer has.
pub const MAX_PAGES: usize = 64;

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
const CB_TLBIASID: u32 = 0x610;
const CB_TLBSYNC: u32 = 0x7f0;
const CB_TLBSTATUS: u32 = 0x7f4;

const CBAR_STAGE_1: u32 = 1 << 16 | 3 << 8 | 0xf << 12;
const SCTLR_ON: u32 = 1 | 1 << 1 | 1 << 2 | 1 << 5 | 1 << 8 | 1 << 12;
const TCR_39_BITS: u32 = 25 | 1 << 8 | 1 << 10 | 3 << 12 | 1 << 23;
const TCR2: u32 = 1 | 1 << 4 | 7 << 15;
/// Attribute 0 is normal memory, not cached.
const MAIR0: u32 = 0xf404_ff44;
/// A page: not cached (attribute 0), outer shareable, both levels.
const PTE: u64 = 3 | 1 << 6 | 2 << 8 | 1 << 10 | 1 << 11;
const POLLS: u32 = 100_000;

/// The SMMU's register window of 1 MiB.
pub trait Regs {
    fn read(&mut self, at: u32) -> u32;
    fn write(&mut self, at: u32, value: u32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmmuError {
    /// Not a shape this is written for.
    Geometry,
    /// Something covers the stream already.
    Taken,
    /// No free match register or context.
    Full,
    /// It did not take what was written.
    Refused,
}

/// Three tables of 512 entries, in place at physical address `at`, mapping
/// `pages` pages from `buffer`.
pub fn build_tables(tables: &mut [u64; TABLE_ENTRIES], at: u64, buffer: u64, pages: usize) -> bool {
    if pages > MAX_PAGES || !at.is_multiple_of(4096) || !buffer.is_multiple_of(4096) {
        return false;
    }
    tables.fill(0);
    tables[(IOVA >> 30) as usize & 511] = (at + 4096) | 3;
    tables[512 + ((IOVA >> 21) as usize & 511)] = (at + 8192) | 3;
    for i in 0..pages {
        tables[1024 + i] = (buffer + 4096 * i as u64) | PTE;
    }
    true
}

/// What was there before, to put back.
#[derive(Clone, Copy, Debug)]
pub struct Attached {
    matching: u32,
    context: u32,
    page: u32,
    bank: u32,
    old_smr: u32,
    old_s2cr: u32,
    old_cbar: u32,
    old_cba2r: u32,
    old: [u32; 10],
}

/// The context registers kept, in the order they are written back.
const KEPT: [u32; 10] = [
    CB_TCR2,
    CB_TCR,
    CB_TTBR0,
    CB_TTBR0 + 4,
    CB_TTBR1,
    CB_TTBR1 + 4,
    CB_MAIR0,
    CB_MAIR1,
    CB_SCTLR,
    CB_SCTLR,
];

fn find(r: &mut impl Regs) -> Result<Attached, SmmuError> {
    let (idr0, idr1) = (r.read(IDR0), r.read(IDR1));
    let page: u32 = if idr1 >> 31 != 0 { 0x1_0000 } else { 0x1000 };
    let pages = 2u32 << ((idr1 >> 28) & 7);
    let (matches, contexts) = ((idr0 & 0xff).min(128), idr1 & 0xff);
    // On, extended ids off, and a stream without an entry faults.
    if r.read(SCR0) & (1 << 10 | 1 << 3 | 1) != 1 << 10
        || u64::from(pages) * u64::from(page) * 2 != 0x10_0000
    {
        return Err(SmmuError::Geometry);
    }
    let mut used = [false; 256];
    let mut free = None;
    for n in 0..matches {
        let (smr, s2cr) = (r.read(SMR + 4 * n), r.read(S2CR + 4 * n));
        if smr >> 31 == 0 {
            free = free.or(Some(n));
            continue;
        }
        if (s2cr >> 16) & 3 == 0 {
            used[(s2cr & 0xff) as usize] = true;
        }
        let mask = (smr >> 16) & 0x7fff;
        if ((smr & 0x7fff) ^ STREAM) & !mask == 0 {
            return Err(SmmuError::Taken);
        }
    }
    let matching = free.ok_or(SmmuError::Full)?;
    let bank = pages * page;
    let context = (0..contexts.min(pages))
        .rev()
        .find(|&c| !used[c as usize] && r.read(bank + c * page + CB_SCTLR) & 1 == 0)
        .ok_or(SmmuError::Full)?;
    Ok(Attached {
        matching,
        context,
        page,
        bank: bank + context * page,
        old_smr: r.read(SMR + 4 * matching),
        old_s2cr: r.read(S2CR + 4 * matching),
        old_cbar: r.read(page + 4 * context),
        old_cba2r: r.read(page + 0x800 + 4 * context),
        old: [0; 10],
    })
}

fn forget(r: &mut impl Regs, a: &Attached) -> bool {
    r.write(a.bank + CB_TLBIASID, a.context);
    r.write(a.bank + CB_TLBSYNC, 0);
    (0..POLLS).any(|_| r.read(a.bank + CB_TLBSTATUS) & 1 == 0)
}

/// Sends the stream through the tables at physical address `tables`, which the
/// caller has built and cleaned from the caches.
pub fn attach(r: &mut impl Regs, tables: u64) -> Result<Attached, SmmuError> {
    let mut a = find(r)?;
    for (old, at) in a.old.iter_mut().zip(KEPT) {
        *old = r.read(a.bank + at);
    }
    let root = tables | u64::from(a.context) << 48;
    r.write(a.bank + CB_SCTLR, 0);
    r.write(a.page + 0x800 + 4 * a.context, 1); // 64-bit
    r.write(a.page + 4 * a.context, CBAR_STAGE_1);
    r.write(a.bank + CB_TCR2, TCR2);
    r.write(a.bank + CB_TCR, TCR_39_BITS);
    r.write(a.bank + CB_TTBR0, root as u32);
    r.write(a.bank + CB_TTBR0 + 4, (root >> 32) as u32);
    r.write(a.bank + CB_TTBR1, 0);
    r.write(a.bank + CB_TTBR1 + 4, 0);
    r.write(a.bank + CB_MAIR0, MAIR0);
    r.write(a.bank + CB_MAIR1, 0);
    r.write(a.bank + CB_FSR, u32::MAX);
    let clean = forget(r, &a);
    r.write(a.bank + CB_SCTLR, SCTLR_ON);
    r.write(S2CR + 4 * a.matching, a.context);
    r.write(SMR + 4 * a.matching, 1 << 31 | STREAM);
    let took = clean
        && r.read(SMR + 4 * a.matching) == 1 << 31 | STREAM
        && r.read(S2CR + 4 * a.matching) & 0x300ff == a.context
        && r.read(a.bank + CB_SCTLR) & 1 != 0
        && r.read(a.bank + CB_TTBR0) == root as u32;
    if took {
        Ok(a)
    } else {
        detach(r, &a);
        Err(SmmuError::Refused)
    }
}

/// Faults the DSP has had: the context's status and the SMMU's.
pub fn faults(r: &mut impl Regs, a: &Attached) -> (u32, u32) {
    (r.read(a.bank + CB_FSR), r.read(SGFSR))
}

pub fn detach(r: &mut impl Regs, a: &Attached) {
    // The stream faults while its context is put back.
    let s2cr = r.read(S2CR + 4 * a.matching);
    r.write(
        S2CR + 4 * a.matching,
        (s2cr & !0x300ff) | 2 << 16 | a.context,
    );
    r.write(a.bank + CB_SCTLR, 0);
    forget(r, a);
    for (old, at) in a.old.iter().zip(KEPT).take(8) {
        r.write(a.bank + at, *old);
    }
    r.write(a.page + 0x800 + 4 * a.context, a.old_cba2r);
    r.write(a.page + 4 * a.context, a.old_cbar);
    r.write(S2CR + 4 * a.matching, a.old_s2cr);
    r.write(SMR + 4 * a.matching, a.old_smr);
    r.write(a.bank + CB_SCTLR, a.old[9]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;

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
            if !(self.locked && (SMR..S2CR).contains(&at)) {
                self.regs.insert(at, value);
            }
        }
    }

    fn fake() -> Fake {
        // 4 matches, 4 KiB pages, 128 of them a half, 8 contexts.
        let mut regs = BTreeMap::new();
        regs.insert(IDR0, 4);
        regs.insert(IDR1, 6 << 28 | 8);
        // As the phone was found.
        regs.insert(SCR0, 0x0026_0406);
        // Somebody's stream in match 0, context 7.
        regs.insert(SMR, 1 << 31);
        regs.insert(S2CR, 7);
        Fake {
            regs,
            locked: false,
        }
    }

    #[test]
    fn a_free_match_and_context_are_used_and_put_back() {
        let mut f = fake();
        let before = f.regs.clone();
        let a = attach(&mut f, 0x9000_0000).unwrap();
        assert_eq!((a.matching, a.context), (1, 6));
        assert_eq!(f.read(SMR + 4), 1 << 31 | STREAM);
        assert_eq!(f.read(S2CR + 4), 6);
        detach(&mut f, &a);
        for (at, v) in &f.regs {
            // The fault status is cleared by writing it; the TLB registers act.
            if ![0x58, 0x610, 0x7f0].contains(&(at % 0x1000)) {
                assert_eq!(*v, *before.get(at).unwrap_or(&0), "{at:#x}");
            }
        }
    }

    #[test]
    fn surprises_are_left_alone() {
        let mut f = fake();
        f.write(SMR + 8, 1 << 31 | 0xf << 16 | 0x1800);
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Taken);
        let mut f = fake();
        f.write(IDR1, 0);
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Geometry);
        // Off, extended ids, unknown streams let through.
        for bad in [0x0026_0407, 0x0026_040e, 0x0026_0006] {
            let mut f = fake();
            f.write(SCR0, bad);
            assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Geometry);
        }
        let mut f = fake();
        for n in 1..4 {
            f.write(SMR + 4 * n, 1 << 31 | n);
        }
        assert_eq!(attach(&mut f, 0).unwrap_err(), SmmuError::Full);
        let mut f = fake();
        f.locked = true;
        assert_eq!(attach(&mut f, 0x9000_0000).unwrap_err(), SmmuError::Refused);
    }

    #[test]
    fn tables_map_the_buffer_only() {
        let mut t = [0; TABLE_ENTRIES];
        assert!(build_tables(&mut t, 0x1000_0000, 0x2000_0000, 16));
        assert_eq!(t[0], 0x1000_1003);
        assert_eq!(t[512 + 128], 0x1000_2003);
        assert_eq!(t[1024], 0x2000_0000 | PTE);
        assert_eq!(t[1024 + 16], 0);
        assert!(!build_tables(&mut t, 0x1000_0000, 0x2000_0001, 1));
        assert!(!build_tables(
            &mut t,
            0x1000_0000,
            0x2000_0000,
            MAX_PAGES + 1
        ));
        assert_eq!(DSP_ADDRESS, 0x1_1000_0000);
    }
}
