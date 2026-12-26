//! The CSIPHY (`qcom,csiphy-v1.2.1`), D-PHY and C-PHY. The values are those
//! of the vendor's `cam_csiphy_1_2_1_hwreg.h` as HakiOS applies them.

use crate::hw::{reg, Block, Hw, Journal, Reg, Undo};
use crate::table::{Mode, Table};
use crate::Error;

/// Blocks of the five D-PHY lane positions (data 0, clock, data 1, 2, 3).
const DPHY_LANES: [(u32, u32); 5] = [
    (0x000, 0x900),
    (0x700, 0xc80),
    (0x200, 0xa00),
    (0x400, 0xb00),
    (0x600, 0xc00),
];
const CLOCK_LANE: usize = 1;
const TRIOS: [(u32, u32); 3] = [(0x100, 0x980), (0x300, 0xa80), (0x500, 0xb80)];
/// C-PHY rows: up to this many bits a second a trio; `0x44`, `0x64`, `0x6c`
/// of the trio and `0x34` of its second block.
const CPHY_RATES: [(u64, u32, u32, u32, Option<u32>); 3] = [
    (5_700_000_000, 0x32, 0x0b, 0x25, None),
    (7_980_000_000, 0xb2, 0x33, 0x1d, Some(0x03)),
    (10_260_000_000, 0xb2, 0x33, 0x25, Some(0x02)),
];

fn put(hw: &mut impl Hw, at: Reg, value: u32) -> Result<(), Error> {
    crate::clocks::set_checked(hw, at, value, 0xff)
}

fn reset(at: impl Fn(u32) -> Reg) -> [Undo; 7] {
    [
        Undo::Write(at(0x814), 0),
        Undo::Delay(5),
        Undo::Write(at(0x818), 0),
        Undo::Write(at(0x81c), 0),
        Undo::Write(at(0x800), 1),
        Undo::Delay(1),
        Undo::Write(at(0x800), 0),
    ]
}

fn dphy(hw: &mut impl Hw, at: &impl Fn(u32) -> Reg, settle: u16) -> Result<(), Error> {
    for (i, (b, m)) in DPHY_LANES.into_iter().enumerate() {
        let clock = i == CLOCK_LANE;
        for (o, v) in [
            (b + 0x30, 0x00),
            (m, 0x05),
            (m + 0x8, 0x10),
            (m + 0x4, 0x00),
            (m + 0x4, 0x07),
            (b + 0x04, 0x0c),
            (b + 0x2c, 0x01),
            (b + 0x34, 0x07),
            (b + 0x10, 0x02),
            (b + 0x1c, 0x08),
            (b + 0x3c, 0xb8),
            (b + 0x08, u32::from(settle) & 0xff),
            (b, if clock { 0x80 } else { 0x8d }),
            (b + 0x38, if clock { 0x1f } else { 0xfe }),
            (b + 0x14, 0x60),
        ] {
            put(hw, at(o), v)?;
        }
        if clock {
            put(hw, at(b + 0x0c), 0xa5)?;
            put(hw, at(b + 0x28), 0x04)?;
        }
        hw.write(at(0x800), 0x02);
        hw.write(at(0x884), 0x01);
    }
    Ok(())
}

fn cphy(hw: &mut impl Hw, at: &impl Fn(u32) -> Reg, settle: u16, rate: u64) -> Result<(), Error> {
    let settle = u32::from(settle);
    for (b, m) in TRIOS {
        for (o, v) in [
            (m + 0x10, 0x00),
            (m + 0x14, 0x00),
            (m + 0x18, 0x00),
            (m + 0x10, 0x08),
            (m + 0x14, 0x08),
            (m + 0x18, 0x1a),
            (m + 0x0c, 0xaf),
        ] {
            put(hw, at(o), v)?;
        }
        hw.delay_us(1);
        for (o, v) in [
            (b + 0x5c, 0x46),
            (b + 0x68, 0xa0),
            (b + 0x04, 0x06),
            (b + 0x0c, settle & 0xff),
            (b + 0x08, settle >> 8),
            (b + 0x14, 0x20),
            (b + 0x50, 0x00),
            (b + 0x88, 0x00),
            (b + 0x8c, 0x7f),
            (b + 0x90, 0x7f),
            (b + 0x18, 0x3e),
            (b + 0x1c, 0x41),
            (b + 0x20, 0x41),
            (b + 0x24, 0x7f),
            (b + 0x28, 0x00),
            (b + 0x2c, 0x00),
            (b + 0x60, 0x02),
            (b + 0xcc, 0x41),
            (b + 0xdc, 0x50),
            (m + 0x04, 0x20),
            (m + 0x08, 0x05),
            (m, 0x60),
            (m + 0x2c, 0x35),
            (m + 0x30, 0x01),
        ] {
            put(hw, at(o), v)?;
        }
        hw.write(at(0x800), 0x0e);
        hw.write(at(0x884), 0x01);
    }
    let &(_, r44, r64, r6c, rb4) = CPHY_RATES
        .iter()
        .find(|r| rate <= r.0)
        .ok_or(Error::Lanes)?;
    for (b, m) in TRIOS {
        put(hw, at(b + 0x44), r44)?;
        put(hw, at(b + 0x64), r64)?;
        put(hw, at(b + 0x6c), r6c)?;
        if let Some(v) = rb4 {
            put(hw, at(m + 0x34), v)?;
            hw.delay_us(1);
        }
    }
    Ok(())
}

/// Resets the PHY and sets it up for the mode.
pub(crate) fn up(
    hw: &mut impl Hw,
    journal: &mut Journal,
    index: u8,
    table: &Table,
    mode: &Mode,
) -> Result<(), Error> {
    let at = |o: u32| reg(Block::Csiphy(index), o);
    let mut enable = 0;
    for lane in table.lanes(mode) {
        if lane > if mode.cphy { 2 } else { 3 } {
            return Err(Error::Lanes);
        }
        // D-PHY data lane n at bit 2n and the clock at 7; C-PHY trio n at 2n+1.
        enable |= if mode.cphy {
            1 << (2 * lane + 1)
        } else {
            1 << (2 * lane) | 0x80
        };
    }
    let back = reset(at);
    journal.later(&back);
    for undo in back {
        crate::hw::undo_plain(hw, undo);
    }
    put(hw, at(0x814), enable)?;
    put(hw, at(0x818), 0x01)?;
    put(hw, at(0x81c), if mode.cphy { 0x52 } else { 0x02 })?;
    hw.write(at(0x800), 0x03);
    hw.delay_us(1);
    hw.write(at(0x800), if mode.cphy { 0x0e } else { 0x02 });
    if mode.cphy {
        let rate = u64::from(mode.pixel_clock) * 10 / u64::from(mode.lanes);
        cphy(hw, &at, mode.settle, rate)?;
    } else {
        dphy(hw, &at, mode.settle)?;
    }
    // Interrupt masks as the vendor sets them, clears, and one global clear.
    let masks = [
        0xff, 0xff, 0xfb, 0xff, 0x7f, 0xff, 0xff, 0xef, 0xff, 0xff, 0xff,
    ];
    for (i, mask) in (0..).zip(masks) {
        hw.write(at(0x82c + 4 * i), mask);
        hw.write(at(0x858 + 4 * i), 0xff);
    }
    hw.write(at(0x828), 1);
    hw.write(at(0x828), 0);
    Ok(())
}
