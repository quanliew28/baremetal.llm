//! The hardware as the driver sees it, and the journal that puts it back.

use alloc::vec::Vec;

/// A register block. Offsets are bytes from the block's base.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Block {
    /// `0x0010_0000`.
    Gcc,
    /// `0x0ad0_0000`. Only read or written with GCC's camera clocks running.
    Camcc,
    /// The TLMM's south tile, `0x0f50_0000`.
    TlmmSouth,
    /// The TLMM's north tile, `0x0f90_0000`.
    TlmmNorth,
    /// The applications SMMU, `0x1500_0000`.
    Smmu,
    /// CSID-lite 0, `0x0acd_9200`.
    Csid,
    /// IFE-lite 0, `0x0acd_9000`.
    Ife,
    /// CSIPHY n, `0x0ac6_a000 + 0x2000 n`.
    Csiphy(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reg {
    pub block: Block,
    pub offset: u32,
}

pub const fn reg(block: Block, offset: u32) -> Reg {
    Reg { block, offset }
}

/// What the platform does for the driver. Every call returns.
pub trait Hw {
    fn read(&mut self, at: Reg) -> u32;
    fn write(&mut self, at: Reg, value: u32);
    fn delay_us(&mut self, us: u32);
    /// A level vote of NOM (256) for `mmcx.lvl` or `mx.lvl`. `false`: not taken.
    fn level_nom(&mut self, resource: &str) -> bool;
    /// Votes a PM8150A LDO (`ldocN`) on at `millivolts`, or off.
    fn rail(&mut self, resource: &str, millivolts: u32, on: bool) -> bool;
    /// The mark on the screen that says a camera is powered.
    fn mark(&mut self, on: bool);
}

/// One thing to do when putting back.
#[derive(Clone, Copy, Debug)]
pub enum Undo {
    /// The bits of `mask` become those of `old` again.
    Restore {
        at: Reg,
        mask: u32,
        old: u32,
    },
    Write(Reg, u32),
    /// Waits, boundedly, for `value & mask == want`.
    Wait {
        at: Reg,
        mask: u32,
        want: u32,
    },
    Delay(u32),
    RailOff(&'static str, u32),
    Pm8008Off {
        ldo: u8,
    },
    Pm8008Enable {
        old: u8,
    },
    Unmark,
}

/// The longest wait for a status bit while putting back.
const UNDO_WAIT_US: u32 = 10_000;

/// Changes made, the last one on top.
#[derive(Debug, Default)]
pub struct Journal(Vec<Undo>);

impl Journal {
    pub fn push(&mut self, undo: Undo) {
        self.0.push(undo);
    }

    /// Pushes a sequence given in the order it is to run.
    pub fn later(&mut self, run: &[Undo]) {
        self.0.extend(run.iter().rev());
    }

    pub fn pop(&mut self) -> Option<Undo> {
        self.0.pop()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Runs an entry that needs no I2C.
pub fn undo_plain(hw: &mut impl Hw, undo: Undo) {
    match undo {
        Undo::Restore { at, mask, old } => {
            let now = hw.read(at);
            hw.write(at, (now & !mask) | (old & mask));
        }
        Undo::Write(at, value) => hw.write(at, value),
        Undo::Wait { at, mask, want } => {
            wait(hw, at, mask, want, UNDO_WAIT_US);
        }
        Undo::Delay(us) => hw.delay_us(us),
        Undo::RailOff(name, mv) => {
            hw.rail(name, mv, false);
        }
        Undo::Unmark => hw.mark(false),
        Undo::Pm8008Off { .. } | Undo::Pm8008Enable { .. } => {}
    }
}

/// Polls every 10 us for at most `us`.
pub fn wait(hw: &mut impl Hw, at: Reg, mask: u32, want: u32, us: u32) -> bool {
    for _ in 0..=us / 10 {
        if hw.read(at) & mask == want {
            return true;
        }
        hw.delay_us(10);
    }
    false
}
