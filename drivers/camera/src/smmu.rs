//! Two match entries and one unused context of the applications SMMU for the
//! IFE's write streams (DT `msm_cam_smmu_ife`: `0x800`, `0x840` and their
//! aliases; mask `0x400`). Taken back: the entries as found, the context off; its other registers,
//! which mean nothing then, keep our values.

use crate::clocks::set_checked;
use crate::hw::{reg, wait, Block, Hw, Journal, Reg, Undo};

use crate::Error;

const fn at(offset: u32) -> Reg {
    reg(Block::Smmu, offset)
}

const SCR0: u32 = 0x000;
const IDR0: u32 = 0x020;
const IDR1: u32 = 0x024;
const SGFSR: u32 = 0x048;
const SMR: u32 = 0x800;
const S2CR: u32 = 0xc00;
const SCR0_DISABLED: u32 = 1;
const SCR0_UNMATCHED_FAULTS: u32 = 1 << 10;
const VALID: u32 = 1 << 31;
pub const STREAMS: [u32; 2] = [0x800, 0x840];
pub const STREAM_MASK: u32 = 0x400;
const MAX_CONTEXTS: u32 = 128;
/// The architecture's most. The count is not trusted beyond it: on 2026-12-25
/// a scan that went by the count alone never came back from a read.
const MAX_ENTRIES: u32 = 128;
/// Global and context pages together.
const WINDOW: u32 = 0x10_0000;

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
const SCTLR_ON: u32 = 1 << 0 | 1 << 1 | 1 << 2 | 1 << 5 | 1 << 8 | 1 << 12;
/// 39-bit addresses, write-back inner-shareable walks, TTBR1 off.
const TCR: u32 = 25 | 1 << 8 | 1 << 10 | 3 << 12 | 1 << 23;
const TCR2: u32 = 1 | 1 << 4 | 7 << 15;
const MAIR0: u32 = 0xf404_ff44;
const CBAR_STAGE1: u32 = 1 << 16 | 3 << 8 | 0xf << 12;
const FAULTS: u32 = 0xc000_01fe;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub match_entries: u32,
    pub free_entries: u32,
    pub contexts: u32,
    /// Whether a stream nobody matches faults (else it passes unchecked).
    pub unmatched_faults: bool,
    pub disabled: bool,
    /// An entry already matches the IFE's streams.
    pub taken: bool,
}

struct Scan {
    seen: Seen,
    used: [bool; 256],
    free: [u32; 2],
    page: u32,
    pages: u32,
}

fn scan(hw: &mut impl Hw) -> Scan {
    let scr0 = hw.read(at(SCR0));
    let (idr0, idr1) = (hw.read(at(IDR0)), hw.read(at(IDR1)));
    let mut s = Scan {
        seen: Seen {
            match_entries: (idr0 & 0xff).min(MAX_ENTRIES),
            free_entries: 0,
            contexts: idr1 & 0xff,
            unmatched_faults: scr0 & SCR0_UNMATCHED_FAULTS != 0,
            disabled: scr0 & SCR0_DISABLED != 0,
            taken: false,
        },
        used: [false; 256],
        free: [0; 2],
        page: if idr1 >> 31 != 0 { 0x1_0000 } else { 0x1000 },
        pages: 2 << (idr1 >> 28 & 7),
    };
    for n in 0..s.seen.match_entries {
        let smr = hw.read(at(SMR + 4 * n));
        if smr & VALID == 0 {
            if let Some(free) = s.free.get_mut(s.seen.free_entries as usize) {
                *free = n;
            }
            s.seen.free_entries += 1;
            continue;
        }
        s.used[(hw.read(at(S2CR + 4 * n)) & 0xff) as usize] = true;
        let (id, mask) = (smr & 0x7fff, smr >> 16 & 0x7fff);
        s.seen.taken |= STREAMS
            .iter()
            .any(|&sid| (id ^ sid) & !(mask | STREAM_MASK) == 0);
    }
    s
}

/// The registers the scan goes by: SCR0, IDR0, IDR1.
pub fn ids(hw: &mut impl Hw) -> [u32; 3] {
    [SCR0, IDR0, IDR1].map(|r| hw.read(at(r)))
}

/// What is there; reads only.
pub fn look(hw: &mut impl Hw) -> Seen {
    scan(hw).seen
}

/// The context in use; to ask it for faults.
#[derive(Clone, Copy, Debug)]
pub struct Context {
    base: u32,
}

impl Context {
    /// The faults it and the global unit have recorded.
    pub fn faults(&self, hw: &mut impl Hw) -> Result<(), Error> {
        let status = hw.read(at(self.base + CB_FSR)) & FAULTS;
        let global = hw.read(at(SGFSR));
        if status == 0 && global == 0 {
            return Ok(());
        }
        Err(Error::Fault {
            status,
            global,
            address: hw.read(at(self.base + CB_FAR)),
        })
    }
}

/// Routes the streams into a context that translates with the tables at
/// `root`. With `allow_open` it goes on although unmatched streams pass.
pub(crate) fn up(
    hw: &mut impl Hw,
    journal: &mut Journal,
    root: u64,
    allow_open: bool,
) -> Result<Context, Error> {
    let s = scan(hw);
    if s.seen.disabled {
        return Err(Error::Smmu("the SMMU is off: nothing would be confined"));
    }
    if !s.seen.unmatched_faults && !allow_open {
        return Err(Error::Smmu("streams nobody matches pass the SMMU"));
    }
    if s.seen.taken {
        return Err(Error::Smmu("the IFE's streams are somebody's"));
    }
    if s.seen.free_entries < 2 {
        return Err(Error::Smmu("no two match entries free"));
    }
    if 2 * s.page * s.pages != WINDOW || s.seen.contexts > MAX_CONTEXTS {
        return Err(Error::Smmu("an SMMU layout not known here"));
    }
    // From the last on, as the audio DSP's driver does: that is known to work.
    let n = (0..s.seen.contexts.min(s.pages))
        .rev()
        .find(|&n| {
            let base = (s.pages + n) * s.page;
            !s.used[n as usize]
                && hw.read(at(base + CB_SCTLR)) & 1 == 0
                && hw.read(at(base + CB_FSR)) & FAULTS == 0
        })
        .ok_or(Error::Smmu("no context free"))?;
    let context = Context {
        base: (s.pages + n) * s.page,
    };
    let cb = |o: u32| at(context.base + o);
    // Context off, forgotten, and its faults cleared; the entries go first.
    journal.later(&[
        Undo::Write(cb(CB_SCTLR), 0),
        Undo::Write(cb(CB_TLBIASID), n),
        Undo::Write(cb(CB_TLBSYNC), 0),
        Undo::Wait {
            at: cb(CB_TLBSTATUS),
            mask: 1,
            want: 0,
        },
        Undo::Write(cb(CB_FSR), FAULTS),
    ]);
    let table = root | u64::from(n) << 48;
    set_checked(hw, cb(CB_SCTLR), 0, !0)?;
    set_checked(hw, at(s.page + 0x800 + 4 * n), 1, 1)?; // CBA2R: 64-bit
    set_checked(hw, at(s.page + 4 * n), CBAR_STAGE1, 0x3_0000)?;
    hw.write(cb(CB_TCR2), TCR2);
    set_checked(hw, cb(CB_TCR), TCR, !0)?;
    set_checked(hw, cb(CB_TTBR0), table as u32, !0)?;
    set_checked(hw, cb(CB_TTBR0 + 4), (table >> 32) as u32, !0)?;
    set_checked(hw, cb(CB_TTBR1), 0, !0)?;
    set_checked(hw, cb(CB_TTBR1 + 4), 0, !0)?;
    set_checked(hw, cb(CB_MAIR0), MAIR0, !0)?;
    set_checked(hw, cb(CB_MAIR1), 0, !0)?;
    hw.write(cb(CB_FSR), FAULTS);
    hw.write(cb(CB_TLBIASID), n);
    hw.write(cb(CB_TLBSYNC), 0);
    if !wait(hw, cb(CB_TLBSTATUS), 1, 0, 10_000) {
        return Err(Error::Smmu("the context does not finish forgetting"));
    }
    set_checked(hw, cb(CB_SCTLR), SCTLR_ON, 1)?;
    for (&entry, &stream) in s.free.iter().zip(&STREAMS) {
        let (smr, s2cr) = (at(SMR + 4 * entry), at(S2CR + 4 * entry));
        let old = (hw.read(smr), hw.read(s2cr));
        journal.later(&[Undo::Write(smr, old.0), Undo::Write(s2cr, old.1)]);
        // Translate through `n`, non-shareable out.
        set_checked(hw, s2cr, n | 3 << 8, 0x3_00ff)?;
        set_checked(hw, smr, VALID | STREAM_MASK << 16 | stream, !0)?;
    }
    Ok(context)
}
