//! GCC's camera clocks, camcc's power domain, PLL0, RCGs and branches.
//!
//! camcc is touched only after GCC's camera AHB and XO branches report
//! running, and a camera block only after [`titan`] has seen every branch of
//! its clocks running.

use crate::hw::{reg, wait, Block, Hw, Journal, Reg, Undo};
use crate::Error;

const fn gcc(offset: u32) -> Reg {
    reg(Block::Gcc, offset)
}
pub(crate) const fn camcc(offset: u32) -> Reg {
    reg(Block::Camcc, offset)
}

pub(crate) const GCC_AHB: u32 = 0xb008;
pub(crate) const GCC_XO: u32 = 0xb040;
const GCC_HF_AXI: u32 = 0xb02c;
const GCC_SF_AXI: u32 = 0xb030;
/// A branch's status: the clock is off.
pub(crate) const OFF: u32 = 1 << 31;
pub(crate) const TITAN_GDSC: u32 = 0xc144;
const GDSC_COLLAPSE: u32 = 1;
const GDSC_ON: u32 = 1 << 31;
const UPDATE: u32 = 1;
const RCG_FIELDS: u32 = 0x371f;
const BRANCH_US: u32 = 500;
const PLL_LOCK_US: u32 = 1000;

/// Turns a branch on and waits for it to run. One already enabled is left so.
pub(crate) fn branch(hw: &mut impl Hw, journal: &mut Journal, at: Reg) -> Result<(), Error> {
    let found = hw.read(at);
    if found & 1 == 0 {
        journal.push(Undo::Restore {
            at,
            mask: 1,
            old: found,
        });
        hw.write(at, found | 1);
    }
    if hw.read(at) & 1 == 0 || !wait(hw, at, OFF, 0, BRANCH_US) {
        return Err(Error::Clock(at.offset));
    }
    Ok(())
}

/// Whether camcc's registers can be read: both GCC branches run.
pub(crate) fn camcc_reachable(hw: &mut impl Hw) -> bool {
    [GCC_AHB, GCC_XO]
        .into_iter()
        .all(|o| hw.read(gcc(o)) & (OFF | 1) == 1)
}

/// GCC's two branches and camcc's top power domain.
pub(crate) fn power_domain(hw: &mut impl Hw, journal: &mut Journal) -> Result<(), Error> {
    branch(hw, journal, gcc(GCC_AHB))?;
    branch(hw, journal, gcc(GCC_XO))?;
    let at = camcc(TITAN_GDSC);
    let found = hw.read(at);
    if found & GDSC_COLLAPSE == 0 && found & GDSC_ON != 0 {
        return Ok(());
    }
    journal.later(&[
        Undo::Restore {
            at,
            mask: GDSC_COLLAPSE,
            old: found,
        },
        Undo::Wait {
            at,
            mask: GDSC_ON,
            want: if found & GDSC_COLLAPSE != 0 {
                0
            } else {
                GDSC_ON
            },
        },
    ]);
    hw.write(at, found & !GDSC_COLLAPSE);
    hw.delay_us(1);
    if !wait(hw, at, GDSC_ON, GDSC_ON, 100) {
        return Err(Error::PowerDomain);
    }
    Ok(())
}

/// Sets an RCG's source and divider field (2n - 1) and has it take them.
fn rcg(
    hw: &mut impl Hw,
    journal: &mut Journal,
    cmd: u32,
    source: u32,
    divider: u32,
) -> Result<(), Error> {
    let (cmd_at, cfg_at) = (camcc(cmd), camcc(cmd + 4));
    let found = hw.read(cfg_at);
    let value = (found & !RCG_FIELDS) | source << 8 | divider;
    journal.later(&[
        Undo::Restore {
            at: cfg_at,
            mask: RCG_FIELDS,
            old: found,
        },
        Undo::Restore {
            at: cmd_at,
            mask: UPDATE,
            old: UPDATE,
        },
        Undo::Wait {
            at: cmd_at,
            mask: UPDATE,
            want: 0,
        },
    ]);
    hw.write(cfg_at, value);
    if hw.read(cfg_at) & RCG_FIELDS != value & RCG_FIELDS {
        return Err(Error::Readback(cfg_at));
    }
    let now = hw.read(cmd_at);
    hw.write(cmd_at, now | UPDATE);
    if !wait(hw, cmd_at, UPDATE, 0, BRANCH_US) {
        return Err(Error::Clock(cmd));
    }
    Ok(())
}

/// The sensor's 19.2 MHz clock: the crystal through `mclkN`.
pub(crate) fn mclk(hw: &mut impl Hw, journal: &mut Journal, n: u8) -> Result<(), Error> {
    let cmd = 0x5000 + 0x1c * u32::from(n);
    let at = camcc(cmd + 0x18);
    if hw.read(at) & 1 != 0 {
        return Err(Error::Busy("the sensor's MCLK is on already"));
    }
    rcg(hw, journal, cmd, 0, 1)?;
    branch(hw, journal, at)
}

/// camcc's PLL0 at 1200 MHz (Lucid).
fn pll0(hw: &mut impl Hw, journal: &mut Journal) -> Result<(), Error> {
    const MODE: u32 = 0x00;
    const OPMODE: u32 = 0x38;
    const USER_CTL: u32 = 0x0c;
    const CONFIG: [(u32, u32); 9] = [
        (0x04, 0x3e),        // L
        (0x08, 0x44),        // CAL_L
        (0x40, 0x8000),      // ALPHA
        (0x18, 0x2048_5699), // CONFIG_CTL
        (0x1c, 0x0000_2261),
        (0x20, 0x329a_699c),
        (USER_CTL, 0x0000_3100),
        (0x10, 0x0000_0805),
        (0x14, 0),
    ];
    if hw.read(camcc(MODE)) & 1 != 0 {
        return Err(Error::Busy("camcc's PLL0 runs already"));
    }
    // Outputs off, standby, back into reset.
    journal.later(&[
        Undo::Restore {
            at: camcc(MODE),
            mask: 1,
            old: 0,
        },
        Undo::Restore {
            at: camcc(USER_CTL),
            mask: 7,
            old: 0,
        },
        Undo::Write(camcc(OPMODE), 0),
        Undo::Restore {
            at: camcc(MODE),
            mask: 1 << 2,
            old: 0,
        },
    ]);
    let set = |hw: &mut _, offset: u32, value: u32, mask: u32| {
        set_checked(hw, camcc(offset), value, mask)
    };
    for (offset, value) in CONFIG {
        set(hw, offset, value, !0)?;
    }
    let mode = |hw: &mut _| Hw::read(hw, camcc(MODE));
    let v = mode(hw) | 1 << 23;
    set(hw, MODE, v, 1 << 23)?;
    let v = mode(hw) & !1;
    set(hw, MODE, v, 1)?;
    set(hw, OPMODE, 0, 1)?;
    let v = mode(hw) | 1 << 2;
    set(hw, MODE, v, 1 << 2)?;
    set(hw, OPMODE, 1, 1)?;
    if !wait(hw, camcc(MODE), 1 << 31, 1 << 31, PLL_LOCK_US) {
        return Err(Error::Pll);
    }
    let v = hw.read(camcc(USER_CTL)) | 7;
    set(hw, USER_CTL, v, 7)?;
    let v = mode(hw) | 1;
    set(hw, MODE, v, 1)
}

/// Writes and reads back the bits of `mask`.
pub(crate) fn set_checked(hw: &mut impl Hw, at: Reg, value: u32, mask: u32) -> Result<(), Error> {
    hw.write(at, value);
    if hw.read(at) & mask != value & mask {
        return Err(Error::Readback(at));
    }
    Ok(())
}

/// Every clock CSID-lite 0, IFE-lite 0 and CSIPHY `phy` need, after the level
/// votes. The votes are not taken back: what they replaced cannot be read.
pub(crate) fn titan(hw: &mut impl Hw, journal: &mut Journal, phy: u8) -> Result<(), Error> {
    for rail in ["mmcx.lvl", "mx.lvl"] {
        if !hw.level_nom(rail) {
            return Err(Error::Level);
        }
    }
    pll0(hw, journal)?;
    let phy = 0x20 * u32::from(phy);
    // Source 2 is PLL0's even output (600 MHz), 3 its odd one (400 MHz).
    let rcgs = [
        (0x7058, 2, 14),      // slow_ahb 80
        (0xc0f8, 3, 1),       // camnoc_axi 400
        (0xa068, 3, 1),       // cphy_rx 400
        (0x6000 + phy, 2, 3), // csiNphytimer 300
        (0xc01c, 3, 1),       // ife_lite_csid 400
        (0xc000, 3, 1),       // ife_lite 400
    ];
    for (cmd, source, divider) in rcgs {
        rcg(hw, journal, cmd, source, divider)?;
    }
    // The blocks' own clocks first, the path to memory last.
    let branches = [
        camcc(0xc0f4),       // cpas_ahb
        camcc(0xc040),       // ife_lite_ahb
        camcc(0xc018),       // ife_lite
        camcc(0xc034),       // ife_lite_csid
        camcc(0xc03c),       // ife_lite_cphy_rx
        camcc(0x601c + phy), // csiphyN
        camcc(0x6018 + phy), // csiNphytimer
        camcc(0xc11c),       // camnoc_dcd_xo
        camcc(0xc114),       // camnoc_axi
        camcc(0xc044),       // ife_lite_axi
        gcc(GCC_HF_AXI),
        gcc(GCC_SF_AXI),
    ];
    for at in branches {
        branch(hw, journal, at)?;
    }
    Ok(())
}
