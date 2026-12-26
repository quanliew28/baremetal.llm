//! Pins of this phone: the codec's reset and SoundWire lines, the amplifiers'
//! reset, bus and sound lines. Numbers from the phone's device tree; the
//! register layout and the tiles from mainline's `pinctrl-sm8250.c`.

use crate::journal::Journal;
use crate::{Bus, Fault};

const TLMM_WEST: u32 = 0x0f10_0000;
const TLMM_SOUTH: u32 = 0x0f50_0000;
const TLMM_NORTH: u32 = 0x0f90_0000;

/// The LPASS's own pin controller, and its slew register.
const LPI: u32 = 0x033c_0000;
const LPI_SLEW: u32 = 0x0355_a000;

const CFG: u32 = 0x3ff;
const OUTPUT: u32 = 1 << 9;
const DRIVE_8_MA: u32 = 3 << 6;
const DRIVE_16_MA: u32 = 7 << 6;
const OUT: u32 = 1 << 1;

pub const AMP_RESET: u32 = 114;
pub const CODEC_RESET: u32 = 32;
pub const I2C_SDA: u32 = 119;
pub const I2C_SCL: u32 = 120;

/// The control register of a TLMM pin this crate drives.
pub const fn tlmm(pin: u32) -> u32 {
    let tile = match pin {
        32 => TLMM_SOUTH,
        114 | 119 | 120 => TLMM_NORTH,
        _ => TLMM_WEST,
    };
    tile + 0x1000 * pin
}

/// The pin's in/out register.
pub const fn tlmm_io(pin: u32) -> u32 {
    tlmm(pin) + 4
}

/// Holds a pin low, as a GPIO.
pub fn drive_low(bus: &mut impl Bus, pin: u32) {
    bus.write(tlmm_io(pin), 0);
    bus.write(tlmm(pin), OUTPUT);
}

/// The codec out of its reset: low 20 us, then high.
pub fn codec_release(bus: &mut impl Bus, journal: &mut Journal) -> Result<(), Fault> {
    journal.set(bus, tlmm_io(CODEC_RESET), OUT, 0)?;
    journal.set(bus, tlmm(CODEC_RESET), CFG, DRIVE_16_MA | OUTPUT)?;
    bus.delay_us(30);
    journal.set(bus, tlmm_io(CODEC_RESET), OUT, OUT)?;
    bus.delay_us(30);
    Ok(())
}

/// The amplifiers out of their reset. Both share the line.
pub fn amps_release(bus: &mut impl Bus, journal: &mut Journal) -> Result<(), Fault> {
    journal.set(bus, tlmm_io(AMP_RESET), OUT, 0)?;
    journal.set(bus, tlmm(AMP_RESET), CFG, OUTPUT)?;
    bus.delay_us(2_000);
    journal.set(bus, tlmm_io(AMP_RESET), OUT, OUT)?;
    bus.delay_us(10_000);
    Ok(())
}

/// The three TX SoundWire lines (LPASS pins 0, 1, 2): function 1, 2 mA, slew
/// rate 1, the clock without a pull, the data lines kept.
pub fn soundwire_on(bus: &mut impl Bus, journal: &mut Journal) -> Result<(), Fault> {
    journal.set(bus, LPI_SLEW, 0x3f, 0x15)?;
    for (pin, pull) in [(0, 0), (1, 2), (2, 2)] {
        journal.set(bus, LPI + 0x1000 * pin, CFG, 1 << 2 | pull)?;
        journal.set(bus, LPI + 0x1000 * pin + 4, OUT, 0)?;
    }
    Ok(())
}

/// The speakers' sound lines: bit clock (133), word select (135), data (137).
pub fn i2s_on(bus: &mut impl Bus, journal: &mut Journal) -> Result<(), Fault> {
    for (pin, function, output) in [(133, 1, OUTPUT), (135, 1, OUTPUT), (137, 3, 0)] {
        journal.set(bus, tlmm(pin), CFG, function << 2 | DRIVE_8_MA | output)?;
    }
    Ok(())
}
