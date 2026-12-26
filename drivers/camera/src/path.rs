//! CSID-lite 0 and IFE-lite 0: from a CSIPHY, or the CSID's test pattern, to
//! memory as RAW10 lines (Titan 480; RDI 0 and the bus's write master 0).

use crate::hw::{reg, wait, Block, Hw, Journal, Reg, Undo};
use crate::Error;

const fn csid(offset: u32) -> Reg {
    reg(Block::Csid, offset)
}
const fn ife(offset: u32) -> Reg {
    reg(Block::Ife, offset)
}

const RST_STROBES: u32 = 0x010;
const RX_IRQ_MASK: u32 = 0x024;
const RX_IRQ_CLEAR: u32 = 0x028;
const RDI0_IRQ_MASK: u32 = 0x034;
const RDI0_IRQ_CLEAR: u32 = 0x038;
const TOP_IRQ_STATUS: u32 = 0x070;
const TOP_IRQ_MASK: u32 = 0x074;
const TOP_IRQ_CLEAR: u32 = 0x078;
const IRQ_CMD: u32 = 0x080;
const RX_CFG0: u32 = 0x100;
const RX_CFG1: u32 = 0x104;
const RDI0_CFG0: u32 = 0x200;
const RDI0_CTRL: u32 = 0x208;
const TPG_CTRL: u32 = 0x600;
const RAW10_DT: u32 = 0x2b;
const TPG_VC: u32 = 0xa;

const IFE_RESET: u32 = 0x000c;
const IFE_REG_UPDATE: u32 = 0x0020;
const IFE_IRQ_CMD: u32 = 0x0024;
const IFE_IRQ_MASK0: u32 = 0x0028;
const IFE_IRQ_CLEAR0: u32 = 0x0034;
const IFE_IRQ_CLEAR1: u32 = 0x0038;
const IFE_IRQ_STATUS0: u32 = 0x0040;
const RESET_DONE: u32 = 1 << 17;
const BUS_IRQ_MASK0: u32 = 0x1a18;
const BUS_IRQ_CLEAR0: u32 = 0x1a20;
const BUS_IRQ_STATUS0: u32 = 0x1a28;
const BUS_IRQ_GLOBAL_CLEAR: u32 = 0x1a30;
const WM0_CFG: u32 = 0x1c00;
const WM0_ADDR: u32 = 0x1c04;
const WM0_STRIDE: u32 = 0x1c14;
/// RDI 0's register update taken, and its frame written.
const RUP0: u32 = 1;
const DONE0: u32 = 1 << 4;
const RESET_US: u32 = 100_000;

/// Where the pixels come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The CSID's colour bars.
    Pattern,
    Phy {
        index: u8,
        lanes: u8,
        lane_assign: u16,
        cphy: bool,
    },
}

fn csid_reset(hw: &mut impl Hw) -> Result<(), Error> {
    let put = |hw: &mut _, o: u32, v: u32| Hw::write(hw, csid(o), v);
    put(hw, RX_IRQ_MASK, 0);
    put(hw, RDI0_IRQ_MASK, 0);
    put(hw, RX_IRQ_CLEAR, 0x0fff_ffff);
    for r in 0..4 {
        put(hw, RDI0_IRQ_CLEAR + 0x10 * r, 0x7fff);
    }
    put(hw, RX_CFG1, 0x80);
    for r in 0..4 {
        put(hw, RDI0_CFG0 + 0x100 * r, 2);
    }
    // The hardware's reset, then the registers'; each shows in the top status.
    // The command takes the clear register, which still holds 1, so none may
    // follow the first strobe: it would clear what is waited for. The second
    // reset empties that register, and the mask, which is written again.
    for strobes in [0x1e, 0x1] {
        put(hw, TOP_IRQ_CLEAR, 1);
        put(hw, IRQ_CMD, 1);
        wait(hw, csid(TOP_IRQ_STATUS), 1, 0, 1000);
        if strobes != 1 {
            put(hw, TOP_IRQ_MASK, 1);
            put(hw, IRQ_CMD, 1);
        }
        put(hw, RST_STROBES, strobes);
        if strobes == 1 {
            put(hw, TOP_IRQ_MASK, 1);
            put(hw, IRQ_CMD, 1);
        }
        if !wait(hw, csid(TOP_IRQ_STATUS), 1, 1, RESET_US) {
            return Err(Error::Reset("CSID"));
        }
        put(hw, TOP_IRQ_CLEAR, 1);
        put(hw, IRQ_CMD, 1);
    }
    put(hw, TOP_IRQ_MASK, 0);
    Ok(())
}

fn ife_reset(hw: &mut impl Hw) -> Result<(), Error> {
    hw.write(ife(IFE_IRQ_CLEAR0), RESET_DONE);
    hw.write(ife(IFE_IRQ_CMD), 1);
    wait(hw, ife(IFE_IRQ_STATUS0), RESET_DONE, 0, 1000);
    hw.write(ife(IFE_IRQ_MASK0), RESET_DONE);
    hw.write(ife(IFE_RESET), 2);
    if !wait(hw, ife(IFE_IRQ_STATUS0), RESET_DONE, RESET_DONE, RESET_US) {
        return Err(Error::Reset("IFE"));
    }
    Ok(())
}

fn checked(hw: &mut impl Hw, at: Reg, value: u32) -> Result<(), Error> {
    crate::clocks::set_checked(hw, at, value, !0)
}

fn csid_config(hw: &mut impl Hw, source: Source, width: u32, height: u32) -> Result<(), Error> {
    let (cfg0, vc) = match source {
        Source::Pattern => ((4 - 1) | 0x3210 << 4, TPG_VC),
        Source::Phy {
            index,
            lanes,
            lane_assign,
            cphy,
        } => {
            let used = u32::from(lane_assign) & ((1 << (4 * u32::from(lanes))) - 1);
            let cfg = u32::from(lanes - 1)
                | used << 4
                | u32::from(cphy) << 24
                | u32::from(index & 7) << 20;
            (cfg, 0)
        }
    };
    checked(hw, csid(RX_CFG0), cfg0)?;
    checked(hw, csid(RX_CFG1), 1 << 6 | 1)?;
    if source == Source::Pattern {
        // One data type, blanking of 0x3ff lines and 0x740 pixels, colour bars.
        for (o, v) in [
            (0x604, 1 << 10 | vc),
            (0x608, 0x3ff << 12 | 0x740),
            (0x60c, 0x1234_5678),
            (0x610, width << 16 | height),
            (0x614, RAW10_DT),
            (0x618, (3 - 1) << 16 | 0x8),
            (0x640, 1 << 5),
            (0x648, 0),
        ] {
            checked(hw, csid(o), v)?;
        }
    }
    let rdi = vc << 22 | RAW10_DT << 16 | 0xf << 12 | 1 << 2 | 3;
    for (o, v) in [
        (RDI0_CFG0, rdi),
        (0x204, 2),
        // Every frame, pixel and line kept.
        (0x210, 1),
        (0x20c, 0),
        (0x218, 1),
        (0x214, 0),
        (0x224, 0),
        (0x228, 1),
        (0x22c, 0),
        (0x230, 1),
        (RDI0_CTRL, 0),
        (RDI0_CFG0, rdi | 1 << 31),
    ] {
        checked(hw, csid(o), v)?;
    }
    // Resume at a frame's start.
    checked(hw, csid(RDI0_CTRL), 1)
}

fn ife_config(hw: &mut impl Hw, address: u32, stride: u32) -> Result<(), Error> {
    hw.write(ife(IFE_IRQ_CLEAR0), !0);
    hw.write(ife(IFE_IRQ_CLEAR1), !0);
    hw.write(ife(IFE_IRQ_CMD), 1);
    for (o, v) in [
        (0x1a08, 0x3ff_ffff), // clock gating override
        (0x1a34, 0),
        (0x1adc, 0),
        (0x1c64, 0xf),    // burst limit
        (0x1c0c, 0xffff), // the frame as it comes
        (0x1c10, 0),
        (WM0_STRIDE, stride),
        (0x1c18, 0),
        (0x1c08, 0),
        (0x1c38, 0),
        (0x1c3c, 1),
        (0x1c30, 0),
        (0x1c34, 1),
        (BUS_IRQ_CLEAR0, RUP0 | DONE0),
        (BUS_IRQ_GLOBAL_CLEAR, 1),
        (BUS_IRQ_MASK0, RUP0 | DONE0),
    ] {
        hw.write(ife(o), v);
    }
    hw.write(ife(WM0_ADDR), address);
    hw.write(ife(WM0_CFG), 1 | 1 << 16);
    if hw.read(ife(WM0_ADDR)) != address || hw.read(ife(WM0_STRIDE)) != stride {
        return Err(Error::Readback(ife(WM0_ADDR)));
    }
    hw.write(ife(IFE_REG_UPDATE), 1);
    Ok(())
}

/// Resets and configures both, the first frame going to `address`. Undone by
/// halting the path, then resetting the IFE so that nothing is in flight when
/// the SMMU is taken back.
pub(crate) fn up(
    hw: &mut impl Hw,
    journal: &mut Journal,
    source: Source,
    address: u32,
    width: u32,
    height: u32,
) -> Result<(), Error> {
    csid_reset(hw)?;
    ife_reset(hw)?;
    journal.later(&[
        Undo::Write(csid(TPG_CTRL), 0),
        Undo::Write(csid(RDI0_IRQ_MASK), 0),
        Undo::Write(csid(RX_IRQ_MASK), 0),
        Undo::Write(csid(RDI0_CTRL), 2),
        Undo::Restore {
            at: csid(RDI0_CFG0),
            mask: 1 << 31,
            old: 0,
        },
        Undo::Write(ife(WM0_CFG), 0),
        Undo::Write(ife(IFE_REG_UPDATE), 1),
        Undo::Delay(1000),
        Undo::Write(ife(BUS_IRQ_MASK0), 0),
        Undo::Write(ife(IFE_IRQ_CLEAR0), RESET_DONE),
        Undo::Write(ife(IFE_IRQ_CMD), 1),
        Undo::Write(ife(IFE_RESET), 2),
        Undo::Wait {
            at: ife(IFE_IRQ_STATUS0),
            mask: RESET_DONE,
            want: RESET_DONE,
        },
        Undo::Write(ife(IFE_IRQ_MASK0), 0),
        Undo::Write(csid(RX_CFG0), 0),
    ]);
    csid_config(hw, source, width, height)?;
    ife_config(hw, address, crate::mem::stride(width))?;
    // Latched events only, nothing raises an interrupt we handle.
    hw.write(csid(RX_IRQ_MASK), 0x0fff_ffff);
    Ok(())
}

pub(crate) fn pattern_start(hw: &mut impl Hw) -> Result<(), Error> {
    checked(hw, csid(TPG_CTRL), 4 << 20 | 0x80 << 8 | 3 << 4 | 7)
}

/// Whether write master 0 finished a frame since the last [`next`].
pub(crate) fn done(hw: &mut impl Hw) -> bool {
    hw.read(ife(BUS_IRQ_STATUS0)) & DONE0 != 0
}

/// Acknowledges the frame and gives the address of the next one.
pub(crate) fn next(hw: &mut impl Hw, address: u32) {
    hw.write(ife(BUS_IRQ_CLEAR0), DONE0 | RUP0);
    hw.write(ife(BUS_IRQ_GLOBAL_CLEAR), 1);
    hw.write(ife(WM0_ADDR), address);
    hw.write(ife(IFE_REG_UPDATE), 1);
}
