//! A sensor's power, reset and clock, as its module file orders them, and its
//! registers over I2C. Everything is undone in the reverse order.

use alloc::vec::Vec;

use crate::hw::{Hw, Journal, Undo};
use crate::i2c::{drive, pin, pin_io, Bus, PIN_BITS};
use crate::sensor::{Sensor, Supply};
use crate::table::{Act, Rail, Table, Write};
use crate::{clocks, pm8008, Error};

const OUTPUT: u32 = 1 << 9;
/// Function 1 of a CSI MCLK pin.
const CAM_MCLK: u32 = 1 << 2;
/// How often the chip ID is asked for before giving up, 2 ms apart.
const ID_TRIES: u32 = 20;
/// Between reset going low and the clock stopping.
const RESET_HOLD_US: u32 = 2000;

fn save_pin(hw: &mut impl Hw, journal: &mut Journal, n: u8) {
    let (cfg, io) = (hw.read(pin(n)), hw.read(pin_io(n)));
    journal.later(&[
        Undo::Restore {
            at: pin_io(n),
            mask: 2,
            old: io,
        },
        Undo::Restore {
            at: pin(n),
            mask: PIN_BITS,
            old: cfg,
        },
    ]);
}

fn set_pin(hw: &mut impl Hw, n: u8, low_bits: u32) {
    let cfg = hw.read(pin(n)) & !PIN_BITS;
    hw.write(pin(n), cfg | low_bits);
}

fn supply_on(
    hw: &mut impl Hw,
    journal: &mut Journal,
    supply: Supply,
    ldos: &mut Vec<u8>,
) -> Result<(), Error> {
    match supply {
        Supply::None => Err(Error::Table(crate::table::TableError::Power)),
        Supply::Pm8008(n, mv) => {
            pm8008::ldo_on(hw, journal, n, mv)?;
            ldos.push(n);
            Ok(())
        }
        Supply::Rpmh { name, mv, keep } => {
            if !keep {
                journal.push(Undo::RailOff(name, u32::from(mv)));
            }
            if !hw.rail(name, u32::from(mv), true) {
                return Err(Error::Rail(name));
            }
            hw.delay_us(500);
            Ok(())
        }
    }
}

/// Powers the sensor up, the screen mark first. Returns the PM8008 LDOs used.
pub(crate) fn up(
    hw: &mut impl Hw,
    journal: &mut Journal,
    sensor: Sensor,
    table: &Table,
) -> Result<Vec<u8>, Error> {
    let desc = sensor.desc();
    hw.mark(true);
    journal.push(Undo::Unmark);
    clocks::power_domain(hw, journal)?;
    pm8008::up(hw, journal)?;
    save_pin(hw, journal, desc.mclk_pin);
    save_pin(hw, journal, desc.reset);
    let mut ldos = Vec::new();
    ldos.try_reserve(8).map_err(|_| Error::Memory)?;
    for step in &table.power_up {
        match step.act {
            Act::Reset(high) => {
                if high {
                    // Low again before anything below it goes.
                    journal.later(&[
                        Undo::Write(pin_io(desc.reset), 0),
                        Undo::Delay(RESET_HOLD_US),
                    ]);
                }
                hw.write(pin_io(desc.reset), if high { 2 } else { 0 });
                set_pin(hw, desc.reset, OUTPUT | drive(2));
            }
            Act::Mclk(true) => {
                clocks::mclk(hw, journal, desc.mclk)?;
                set_pin(hw, desc.mclk_pin, CAM_MCLK | drive(4));
            }
            Act::Supply(rail, true) => {
                let supply = match rail {
                    Rail::Vana => desc.vana,
                    Rail::Vdig => desc.vdig,
                    Rail::Vio => desc.vio,
                    Rail::Custom1 => desc.custom1,
                };
                supply_on(hw, journal, supply, &mut ldos)?;
            }
            // Turning off is the journal's job.
            Act::Mclk(false) | Act::Supply(_, false) => {}
        }
        hw.delay_us(step.delay_us);
    }
    Ok(ldos)
}

pub(crate) fn bus(sensor: Sensor) -> Bus {
    let desc = sensor.desc();
    Bus {
        sda: desc.sda,
        scl: desc.scl,
    }
}

/// Reads the chip ID and compares it under the table's mask.
pub(crate) fn chip_id(hw: &mut impl Hw, sensor: Sensor, mask: u16) -> Result<u16, Error> {
    let desc = sensor.desc();
    let mut id = [0; 2];
    for _ in 0..ID_TRIES {
        let at = desc.id_at.to_be_bytes();
        if bus(sensor).transfer(hw, desc.slave, &at, &mut id).is_ok() {
            let found = u16::from_be_bytes(id);
            return if found & mask == desc.id & mask {
                Ok(found)
            } else {
                Err(Error::ChipId(found))
            };
        }
        hw.delay_us(2000);
    }
    Err(Error::SensorSilent)
}

/// Writes a table; every byte must be acknowledged.
pub(crate) fn write(hw: &mut impl Hw, sensor: Sensor, writes: &[Write]) -> Result<(), Error> {
    for w in writes {
        let [a, b] = w.at.to_be_bytes();
        let [hi, lo] = w.value.to_be_bytes();
        let out = [a, b, hi, lo];
        let data = if w.two { &out[..] } else { &[a, b, lo][..] };
        bus(sensor)
            .transfer(hw, sensor.desc().slave, data, &mut [])
            .map_err(|_| Error::SensorWrite(w.at))?;
        hw.delay_us(w.delay_us);
    }
    Ok(())
}
