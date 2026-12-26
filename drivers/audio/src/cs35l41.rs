//! One Cirrus CS35L41 amplifier without its protection firmware: the sound
//! goes from the I2S input straight to the output stage, boost off, lowest
//! analog gain, the digital volume at -40 dB.
//!
//! Registers: Linux v6.12 `include/sound/cs35l41.h`, `cs35l41-lib.c` (the
//! revision B2 errata) and HakiOS `hakios.speaker.c` (order, mute bit, clock
//! and port settings).

use crate::i2c::I2c;
use crate::{Bus, Fault};

pub const SPEAKER: u8 = 0x41;
pub const EARPIECE: u8 = 0x40;

const DEVID: u32 = 0x0000;
const REVID: u32 = 0x0004;
const TEST_KEY: u32 = 0x0040;
const PWR_CTRL1: u32 = 0x2014;
const PWR_CTRL2: u32 = 0x2018;
const AMP_OUT_MUTE: u32 = 0x2024;
const PLL_CLK_CTRL: u32 = 0x2c04;
const GLOBAL_CLK_CTRL: u32 = 0x2c0c;
const SP_ENABLES: u32 = 0x4800;
const SP_FORMAT: u32 = 0x4808;
const SP_FRAME_RX_SLOT: u32 = 0x4820;
const SP_RX_WL: u32 = 0x4840;
const DAC_SOURCE: u32 = 0x4c00;
const DIG_VOL: u32 = 0x6000;
const AMP_GAIN: u32 = 0x6c04;
const IRQ1_STATUS1: u32 = 0x1_0010;
const IRQ1_STATUS3: u32 = 0x1_0018;
const IRQ1_STATUS4: u32 = 0x1_001c;

const CHIP_ID: u32 = 0x0003_5a40;
const REVISION: u32 = 0xb2;

const GLOBAL_EN: u32 = 1;
/// Output stage on, temperature monitor on; the boost bits are zero.
const PWR2_ON: u32 = 1 | 1 << 10;
const MUTE: u32 = 1 << 4;
/// The bits of PWR_CTRL2 that matter here: output stage, boost, temperature.
const PWR2_MASK: u32 = 0x431;
/// Both analog gain fields.
const GAIN_MASK: u32 = 0x3ff;
const PUP_DONE: u32 = 1 << 24;
const PDN_DONE: u32 = 1 << 23;
const OTP_BOOT_DONE: u32 = 2;
const OTP_BOOT_ERR: u32 = 1 << 31;

/// Short of the output, over-temperature and its warning, boost short, under-
/// and over-voltage.
pub const FAULTS: u32 = 0x8000_0000 | 0x2_0000 | 0x8000 | 0x100 | 0x80 | 0x40;

/// The digital volume, in eighths of a dB below full: never less.
pub const ATTENUATION: u32 = 320;
/// Bit 15 is the reset value (believed the output's own high-pass, not
/// verified); bits 2:0 the longest soft ramp, 30 ms.
const VOLUME_BASE: u32 = 0x8000 | 7;
/// A code below the range mutes.
const VOLUME_MUTE: u32 = VOLUME_BASE | 0x400 << 3;

/// The register value for `eighths` below 0 dB (signed, 11 bits, bits 13:3).
/// Values that would be louder than [`ATTENUATION`] are made that.
pub fn volume_word(eighths: u32) -> u32 {
    let below = eighths.clamp(ATTENUATION, 816);
    VOLUME_BASE | (0x800 - below) << 3
}

#[derive(Clone, Copy, Debug)]
pub struct Amp(pub u8);

impl Amp {
    pub fn read<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>, reg: u32) -> Result<u32, Fault> {
        Ok(i2c.read(bus, self.0, reg)?)
    }

    pub fn write<B: Bus>(
        self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        reg: u32,
        value: u32,
    ) -> Result<(), Fault> {
        Ok(i2c.write(bus, self.0, reg, value)?)
    }

    /// Changes the bits of `mask` and reads them back.
    fn set<B: Bus>(
        self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        reg: u32,
        mask: u32,
        value: u32,
    ) -> Result<(), Fault> {
        let old = if mask == u32::MAX {
            0
        } else {
            self.read(bus, i2c, reg)?
        };
        self.write(bus, i2c, reg, (old & !mask) | value)?;
        if self.read(bus, i2c, reg)? & mask != value {
            return Err(Fault::ReadBack(reg));
        }
        Ok(())
    }

    /// The chip and revision, which must be the ones this phone has.
    pub fn identify<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(u32, u32), Fault> {
        let id = self.read(bus, i2c, DEVID)?;
        if id != CHIP_ID {
            return Err(Fault::Surprise {
                what: "amplifier chip id",
                found: id,
            });
        }
        let revision = self.read(bus, i2c, REVID)?;
        if revision != REVISION {
            return Err(Fault::Surprise {
                what: "amplifier revision",
                found: revision,
            });
        }
        Ok((id, revision))
    }

    fn wait<B: Bus>(
        self,
        bus: &mut B,
        i2c: &mut impl I2c<B>,
        reg: u32,
        bit: u32,
        what: &'static str,
    ) -> Result<(), Fault> {
        for _ in 0..100 {
            if self.read(bus, i2c, reg)? & bit != 0 {
                return Ok(());
            }
            bus.delay_us(1_000);
        }
        Err(Fault::Timeout(what))
    }

    /// Everything set, the output muted and off. Straight after the reset.
    pub fn set_up<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(), Fault> {
        self.wait(bus, i2c, IRQ1_STATUS4, OTP_BOOT_DONE, "amplifier boot")?;
        let boot = self.read(bus, i2c, IRQ1_STATUS3)?;
        if boot & OTP_BOOT_ERR != 0 {
            return Err(Fault::Surprise {
                what: "amplifier boot error",
                found: boot,
            });
        }
        // The errata of revision B2, under the test key.
        for (reg, value) in [
            (TEST_KEY, 0x55),
            (TEST_KEY, 0xaa),
            (0x4100, 0),
            (0x4310, 0),
            (0x4400, 0),
            (0x381c, 0x51),
            (0x02bc_20e0, 0),
            (0x02bc_2020, 0),
            (PWR_CTRL2, 0),
            (AMP_GAIN, 0),
            (0x4c28, 0),
            (0x4c2c, 0),
            (TEST_KEY, 0xcc),
            (TEST_KEY, 0x33),
        ] {
            self.write(bus, i2c, reg, value)?;
        }
        self.set(bus, i2c, AMP_OUT_MUTE, MUTE, MUTE)?;
        self.set(bus, i2c, DIG_VOL, u32::MAX, VOLUME_MUTE)?;
        // Analog gain code 0, the lowest.
        self.set(bus, i2c, AMP_GAIN, GAIN_MASK, 0)?;
        self.set(bus, i2c, PWR_CTRL1, GLOBAL_EN, 0)?;
        self.set(bus, i2c, PWR_CTRL2, PWR2_MASK, 0)?;
        self.set(bus, i2c, DAC_SOURCE, u32::MAX, 0x08)?;
        self.set(bus, i2c, GLOBAL_CLK_CTRL, 0x1f, 3)?;
        // 16 bits of I2S, the bit clock (1.536 MHz) as the PLL's reference.
        self.set(bus, i2c, SP_FORMAT, 0xff00_0755, 0x1000_0200)?;
        self.set(bus, i2c, SP_RX_WL, 0x3f, 16)?;
        // The loudspeaker takes the right slot.
        let slot = if self.0 == SPEAKER { 1 } else { 0x100 };
        self.set(bus, i2c, SP_FRAME_RX_SLOT, 0x3f3f, slot)?;
        self.set(bus, i2c, SP_ENABLES, 0x3_0000, 0x1_0000)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 0x800, 0x800)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 0x7e0, 0x1b << 5)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 0x10, 0)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 7, 0)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 0x800, 0)?;
        self.set(bus, i2c, PLL_CLK_CTRL, 0x10, 0x10)
    }

    /// Powers the muted output up. The bit clock must be running.
    pub fn power_up<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(), Fault> {
        self.write(bus, i2c, IRQ1_STATUS1, u32::MAX)?;
        self.set(bus, i2c, PWR_CTRL2, PWR2_MASK, PWR2_ON)?;
        self.set(bus, i2c, PWR_CTRL1, GLOBAL_EN, GLOBAL_EN)?;
        self.wait(bus, i2c, IRQ1_STATUS1, PUP_DONE, "amplifier power-up")?;
        self.write(bus, i2c, IRQ1_STATUS1, PUP_DONE)?;
        self.check(bus, i2c)
    }

    /// The protection bits, and the settings that keep the level down.
    pub fn check<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(), Fault> {
        let status = self.read(bus, i2c, IRQ1_STATUS1)?;
        // All ones is a transfer that failed, and it is a fault either way.
        if status & FAULTS != 0 {
            return Err(Fault::Protection {
                amplifier: self.0,
                status: status & FAULTS,
            });
        }
        Ok(())
    }

    /// Reads back what holds the level down: volume, gain and boost.
    pub fn verify_level<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(), Fault> {
        let volume = self.read(bus, i2c, DIG_VOL)?;
        if volume != volume_word(ATTENUATION) {
            return Err(Fault::Surprise {
                what: "amplifier volume",
                found: volume,
            });
        }
        for (reg, what, mask, want) in [
            (AMP_GAIN, "amplifier gain", GAIN_MASK, 0),
            (PWR_CTRL2, "amplifier boost", PWR2_MASK, PWR2_ON),
        ] {
            let found = self.read(bus, i2c, reg)? & mask;
            if found != want {
                return Err(Fault::Surprise { what, found });
            }
        }
        Ok(())
    }

    /// Unmutes and raises the volume from silence to -40 dB in 6 dB steps.
    pub fn unmute<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) -> Result<(), Fault> {
        let mut below = ATTENUATION + 6 * 48;
        self.set(bus, i2c, DIG_VOL, u32::MAX, volume_word(below))?;
        self.set(bus, i2c, AMP_OUT_MUTE, MUTE, 0)?;
        while below > ATTENUATION {
            below -= 48;
            self.check(bus, i2c)?;
            self.set(bus, i2c, DIG_VOL, u32::MAX, volume_word(below))?;
            bus.delay_us(30_000);
        }
        Ok(())
    }

    /// Silences and powers down, going on past any failure. The reset line is
    /// pulled low by the caller afterwards in every case.
    pub fn shut_down<B: Bus>(self, bus: &mut B, i2c: &mut impl I2c<B>) {
        let _ = i2c.write(bus, self.0, AMP_OUT_MUTE, MUTE);
        let _ = i2c.write(bus, self.0, DIG_VOL, VOLUME_MUTE);
        let _ = i2c.write(bus, self.0, PWR_CTRL1, 0);
        let _ = self.wait(bus, i2c, IRQ1_STATUS1, PDN_DONE, "amplifier power-down");
        let _ = i2c.write(bus, self.0, PWR_CTRL2, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_volume_is_never_above_the_ceiling() {
        assert_eq!(volume_word(0), volume_word(ATTENUATION));
        // -40 dB as a signed 11-bit number of eighths.
        assert_eq!(volume_word(ATTENUATION) >> 3 & 0x7ff, 0x800 - 320);
        assert_eq!(volume_word(u32::MAX), volume_word(816));
        assert_eq!(VOLUME_MUTE >> 3 & 0x7ff, 0x400);
    }
}
