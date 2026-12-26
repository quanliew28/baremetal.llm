//! The PM8008's camera LDOs, on QUP SE16's I2C pins (GPIO 48 and 49). Its
//! reset pin is GPIO 77 (DT `pm8008_active`: an output, high). Only the chip
//! enable and the mode, set point and enable of a sensor's LDOs are written.

use crate::hw::{Hw, Journal, Undo};
use crate::i2c::{drive, pin, pin_io, Bus, PIN_BITS};
use crate::Error;

const BUS: Bus = Bus { sda: 48, scl: 49 };
const RESET_PIN: u8 = 77;
const CHIP: u8 = 0x08;
const REGULATORS: u8 = 0x09;
const REVID: u16 = 0x0100;
const CHIP_ENABLE: u16 = 0x0950;
const STATUS1: u16 = 0x08;
const VSET: u16 = 0x40;
const MODE: u16 = 0x45;
const ENABLE: u16 = 0x46;
const READY: u8 = 0x80;
const OVER_CURRENT: u8 = 0x20;
/// The bus is shared with the phone's firmware and a transfer can go unanswered.
const GOES: u32 = 4;
const READY_TRIES: u32 = 10;
const OUTPUT: u32 = 1 << 9;

const fn ldo_base(n: u8) -> u16 {
    0x4000 + 0x100 * (n as u16 - 1)
}

fn get(hw: &mut impl Hw, chip: u8, at: u16, into: &mut [u8]) -> Result<(), Error> {
    for _ in 0..GOES {
        if BUS.transfer(hw, chip, &at.to_be_bytes(), into).is_ok() {
            return Ok(());
        }
        hw.delay_us(1000);
    }
    Err(Error::Pm8008Silent)
}

fn byte(hw: &mut impl Hw, chip: u8, at: u16) -> Result<u8, Error> {
    let mut b = [0];
    get(hw, chip, at, &mut b)?;
    Ok(b[0])
}

/// Writes one register and reads it back.
fn put(hw: &mut impl Hw, chip: u8, at: u16, value: u8) -> Result<(), Error> {
    let [hi, lo] = at.to_be_bytes();
    for _ in 0..GOES {
        let sent = BUS.transfer(hw, chip, &[hi, lo, value], &mut []).is_ok();
        if sent && byte(hw, chip, at) == Ok(value) {
            return Ok(());
        }
        hw.delay_us(1000);
    }
    Err(Error::Pm8008Write)
}

/// Whether the reset pin is a driven-high GPIO.
pub fn out_of_reset(hw: &mut impl Hw) -> bool {
    let cfg = hw.read(pin(RESET_PIN));
    cfg >> 2 & 0xf == 0 && cfg & OUTPUT != 0 && hw.read(pin_io(RESET_PIN)) & 2 != 0
}

pub fn revision(hw: &mut impl Hw) -> Result<[u8; 4], Error> {
    let mut id = [0; 4];
    get(hw, CHIP, REVID, &mut id)?;
    Ok(id)
}

pub fn chip_enabled(hw: &mut impl Hw) -> Result<bool, Error> {
    Ok(byte(hw, CHIP, CHIP_ENABLE)? & 1 != 0)
}

/// Status, set point in millivolts and enable of LDO `n`.
pub fn ldo_state(hw: &mut impl Hw, n: u8) -> Result<(u8, u16, u8), Error> {
    let status = byte(hw, REGULATORS, ldo_base(n) + STATUS1)?;
    let mut vset = [0; 2];
    get(hw, REGULATORS, ldo_base(n) + VSET, &mut vset)?;
    let enable = byte(hw, REGULATORS, ldo_base(n) + ENABLE)?;
    Ok((status, u16::from_le_bytes(vset), enable))
}

/// Lets the chip out of reset and enables it, if it is not already.
pub fn up(hw: &mut impl Hw, journal: &mut Journal) -> Result<(), Error> {
    if !out_of_reset(hw) {
        let cfg = hw.read(pin(RESET_PIN));
        let io = hw.read(pin_io(RESET_PIN));
        journal.later(&[
            Undo::Restore {
                at: pin_io(RESET_PIN),
                mask: 2,
                old: io,
            },
            Undo::Restore {
                at: pin(RESET_PIN),
                mask: PIN_BITS,
                old: cfg,
            },
        ]);
        hw.write(pin_io(RESET_PIN), 2);
        hw.write(pin(RESET_PIN), (cfg & !PIN_BITS) | OUTPUT | 3 | drive(2));
        if !out_of_reset(hw) {
            return Err(Error::Pin(RESET_PIN));
        }
        hw.delay_us(5000);
    }
    revision(hw)?;
    let enable = byte(hw, CHIP, CHIP_ENABLE)?;
    if enable & 1 == 0 {
        journal.push(Undo::Pm8008Enable { old: enable });
        put(hw, CHIP, CHIP_ENABLE, enable | 1)?;
    }
    Ok(())
}

/// Puts LDO `n` on at `mv`. One that is on already is left as it is, if its
/// set point is the same; another set point ends the attempt.
pub fn ldo_on(hw: &mut impl Hw, journal: &mut Journal, n: u8, mv: u16) -> Result<(), Error> {
    let (_, set, enable) = ldo_state(hw, n)?;
    if enable & 0x80 != 0 {
        return if set == mv {
            Ok(())
        } else {
            Err(Error::LdoVoltage(n))
        };
    }
    let base = ldo_base(n);
    let [lo, hi] = mv.to_le_bytes();
    put(hw, REGULATORS, base + VSET, lo)?;
    put(hw, REGULATORS, base + VSET + 1, hi)?;
    let mode = byte(hw, REGULATORS, base + MODE)?;
    put(hw, REGULATORS, base + MODE, (mode & !7) | 7)?;
    journal.push(Undo::Pm8008Off { ldo: n });
    put(hw, REGULATORS, base + ENABLE, enable | 0x80)?;
    for _ in 0..READY_TRIES {
        // 20 us and the set point at the stepper's 38.4 mV/us.
        hw.delay_us(21 + u32::from(mv) * 10 / 384);
        let status = byte(hw, REGULATORS, base + STATUS1)?;
        // All ones is the bus not answering, not a status.
        if status == 0xff {
            continue;
        }
        if status & OVER_CURRENT != 0 {
            hw.delay_us(2000);
            if byte(hw, REGULATORS, base + STATUS1)? & OVER_CURRENT != 0 {
                return Err(Error::OverCurrent(n));
            }
        }
        if status & READY != 0 {
            return Ok(());
        }
    }
    Err(Error::LdoNotReady(n))
}

/// Every LDO in `on` is still ready and not over its current.
pub fn healthy(hw: &mut impl Hw, on: &[u8]) -> Result<(), Error> {
    for &n in on {
        let mut status = byte(hw, REGULATORS, ldo_base(n) + STATUS1)?;
        if status & OVER_CURRENT != 0 {
            hw.delay_us(2000);
            status = byte(hw, REGULATORS, ldo_base(n) + STATUS1)?;
        }
        if status & OVER_CURRENT != 0 {
            return Err(Error::OverCurrent(n));
        }
        if status & READY == 0 {
            return Err(Error::LdoNotReady(n));
        }
    }
    Ok(())
}

/// The undo of [`ldo_on`] and [`up`]; `false` if the chip would not take it.
pub fn undo_ldo(hw: &mut impl Hw, n: u8) -> bool {
    let at = ldo_base(n) + ENABLE;
    byte(hw, REGULATORS, at)
        .and_then(|v| put(hw, REGULATORS, at, v & !0x80))
        .is_ok()
}

pub fn undo_enable(hw: &mut impl Hw, old: u8) -> bool {
    put(hw, CHIP, CHIP_ENABLE, old).is_ok()
}
