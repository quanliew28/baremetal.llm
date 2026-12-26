//! The phone's microphone and loudspeaker, in bounded steps over a register bus.
//! `docs/phase37/INTERNAL-AUDIO.md` has the sources and the protection.
//!
//! The addresses are alioth's. Every step says what it will touch before it
//! touches it, checks what it finds, stops at the first surprise and puts back
//! what it changed.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod codec;
pub mod cs35l41;
pub mod i2c;
pub mod journal;
pub mod limiter;
pub mod lpass;
pub mod mic;
pub mod pins;
pub mod speaker;
pub mod swr;
pub mod voice;

#[cfg(test)]
mod sim;

/// Registers and time. Addresses are physical; the implementation refuses
/// the ones outside the blocks this crate names.
pub trait Bus {
    fn read(&mut self, address: u32) -> u32;
    fn write(&mut self, address: u32, value: u32);
    fn delay_us(&mut self, us: u32);
    fn now_us(&mut self) -> u64;
}

/// Lines for the person who runs a step.
pub trait Log {
    fn line(&mut self, text: core::fmt::Arguments<'_>);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DspError {
    /// The audio DSP is not up.
    NotReady,
    Timeout,
    /// It refused, with its status.
    Refused(u32),
    /// A stream died or lost a buffer.
    Lost,
}

/// The little of the audio DSP these steps need. Calls may wait, with a bound.
pub trait Dsp {
    /// Votes and the transmit macro's clocks. Only after `Ok` do the LPASS
    /// registers answer. A failure holds nothing.
    fn lpass_on(&mut self) -> Result<(), DspError>;
    /// Closes every stream and gives back every clock and vote.
    fn lpass_off(&mut self);
    /// `TX_CDC_DMA_TX_3`: one channel, 16 bits, 48 kHz.
    fn capture_open(&mut self) -> Result<(), DspError>;
    /// What has come, never waiting.
    fn capture_read(&mut self, out: &mut [i16]) -> Result<usize, DspError>;
    fn capture_close(&mut self);
    /// The bit clock and `TERTIARY_MI2S_RX`: two channels, 16 bits, 48 kHz.
    fn playback_open(&mut self) -> Result<(), DspError>;
    /// Takes what fits of the interleaved samples, never waiting.
    fn playback_write(&mut self, stereo: &[i16]) -> Result<usize, DspError>;
    fn playback_close(&mut self);
}

/// Why a step stopped. Nothing of the sound is in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Dsp(DspError),
    /// A register did not read back as written.
    ReadBack(u32),
    /// What was read is not what this phone has.
    Surprise {
        what: &'static str,
        found: u32,
    },
    /// Something did not come in time.
    Timeout(&'static str),
    I2c(i2c::I2cError),
    /// The amplifier's own protection, with its status bits.
    Protection {
        amplifier: u8,
        status: u32,
    },
    Cancelled,
    /// A time or power limit of ours.
    Limit(&'static str),
}

impl From<DspError> for Fault {
    fn from(e: DspError) -> Self {
        Self::Dsp(e)
    }
}

impl From<i2c::I2cError> for Fault {
    fn from(e: i2c::I2cError) -> Self {
        Self::I2c(e)
    }
}
