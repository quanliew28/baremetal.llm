//! A made-up phone for the tests: registers, the SoundWire master with a codec
//! behind it, the two amplifiers and the audio DSP, with faults to order.

use std::collections::{BTreeMap, VecDeque};
use std::vec::Vec;

use crate::i2c::{I2c, I2cError};
use crate::{Bus, Dsp, DspError, Log};

const SWR: u32 = 0x0323_0000;

#[derive(Default)]
pub struct Sim {
    pub regs: BTreeMap<u32, u32>,
    /// Writes to these addresses are lost.
    pub stuck: Vec<u32>,
    pub written: Vec<u32>,
    pub us: u64,
    pub no_codec: bool,
    pub no_link: bool,
    pub silent_codec: bool,
    pub version: u32,
    pub codec: BTreeMap<u16, u8>,
    /// Writes to these codec registers are lost.
    pub codec_stuck: Vec<u16>,
    fifo: VecDeque<u32>,
    bank: u32,
}

impl Sim {
    pub fn new() -> Self {
        let mut s = Self {
            version: 0x0105_0001,
            ..Self::default()
        };
        // What the boot chain might have left in the pins and macros.
        s.regs.insert(crate::pins::tlmm(114), 0x0000_0001);
        s.regs.insert(crate::pins::tlmm(32), 0x0000_0002);
        s.regs.insert(0x0337_0080, 0x0000_0100);
        for (reg, value) in [
            (0x3401, 0x0d),
            (0x3402, 0x01),
            (0x3403, 0x00),
            (0x3404, 0x01),
        ] {
            s.codec.insert(reg, value);
        }
        s
    }

    fn command(&mut self, word: u32, read: bool) {
        let reg = word as u16;
        let id = word >> 16 & 0xf;
        if read {
            if self.silent_codec {
                return;
            }
            let value = u32::from(*self.codec.get(&reg).unwrap_or(&0));
            self.fifo.push_back(value | id << 8);
        } else {
            if !self.codec_stuck.contains(&reg) {
                self.codec.insert(reg, (word >> 24) as u8);
            }
            if reg == 0x60 || reg == 0x70 {
                self.bank = u32::from(reg == 0x70);
            }
        }
    }
}

impl Bus for Sim {
    fn read(&mut self, at: u32) -> u32 {
        match at.wrapping_sub(SWR) {
            0x000 => self.version,
            0x014 => u32::from(!self.no_link && self.regs.get(&(SWR + 4)) == Some(&3)),
            0x30c => (self.fifo.len() as u32) << 16,
            0x318 => self.fifo.pop_front().unwrap_or(0xffff_ffff),
            0x530..=0x58c => {
                let n = (at - SWR - 0x530) / 8;
                match (self.no_codec, n, (at - SWR - 0x530) % 8) {
                    (false, 1, 0) => 0x0117_0223,
                    (false, 1, 4) => 0x000d,
                    _ => 0,
                }
            }
            0x1090 => u32::from(!self.no_codec) << 2,
            0x104c => self.bank,
            _ => *self.regs.get(&at).unwrap_or(&0),
        }
    }

    fn write(&mut self, at: u32, value: u32) {
        self.written.push(at);
        if self.stuck.contains(&at) {
            return;
        }
        match at.wrapping_sub(SWR) {
            0x300 => self.command(value, false),
            0x304 => self.command(value, true),
            _ => {
                self.regs.insert(at, value);
            }
        }
    }

    fn delay_us(&mut self, us: u32) {
        self.us += u64::from(us);
    }

    fn now_us(&mut self) -> u64 {
        self.us += 1;
        self.us
    }
}

/// The amplifiers' registers, with the protection bits and the level checked
/// at every write.
#[derive(Default)]
pub struct Amps {
    pub regs: BTreeMap<(u8, u32), u32>,
    pub transfers: u32,
    /// This transfer (counted from 1) and all after it fail.
    pub fail_from: u32,
    /// The status of amplifier 0x41 once it has been powered up this often.
    pub trip_after_reads: Option<(u32, u32)>,
    pub status_reads: u32,
    pub wrong_id: bool,
    pub never_up: bool,
    /// The loudest volume word seen while unmuted, in eighths below full.
    pub loudest: u32,
}

impl Amps {
    pub fn new() -> Self {
        let mut a = Self {
            loudest: u32::MAX,
            ..Self::default()
        };
        for device in [0x40, 0x41] {
            a.regs.insert((device, 0), 0x35a40);
            a.regs.insert((device, 4), 0xb2);
            a.regs.insert((device, 0x1001c), 2);
        }
        a
    }

    fn get(&self, device: u8, reg: u32) -> u32 {
        *self.regs.get(&(device, reg)).unwrap_or(&0)
    }

    /// Below full scale, from the signed 11-bit field.
    pub fn attenuation(word: u32) -> u32 {
        (0x800 - (word >> 3 & 0x7ff)) & 0x7ff
    }

    fn watch(&mut self, device: u8) {
        let unmuted = self.get(device, 0x2024) & 0x10 == 0 && self.get(device, 0x2014) & 1 != 0;
        if unmuted {
            assert_eq!(self.get(device, 0x6c04), 0, "gain raised");
            assert_eq!(self.get(device, 0x2018) & 0x30, 0, "boost on");
            assert_eq!(device, 0x41, "the earpiece was powered");
            self.loudest = self
                .loudest
                .min(Self::attenuation(self.get(device, 0x6000)));
        }
    }

    fn step(&mut self) -> Result<(), I2cError> {
        self.transfers += 1;
        if self.fail_from != 0 && self.transfers >= self.fail_from {
            return Err(I2cError::Nack);
        }
        Ok(())
    }
}

impl I2c<Sim> for Amps {
    fn read(&mut self, _: &mut Sim, device: u8, reg: u32) -> Result<u32, I2cError> {
        self.step()?;
        if reg == 0 && self.wrong_id {
            return Ok(0x1234);
        }
        let mut value = self.get(device, reg);
        if reg == 0x10010 && device == 0x41 {
            self.status_reads += 1;
            if let Some((after, bits)) = self.trip_after_reads {
                if self.status_reads > after {
                    value |= bits;
                }
            }
        }
        Ok(value)
    }

    fn write(&mut self, _: &mut Sim, device: u8, reg: u32, value: u32) -> Result<(), I2cError> {
        self.step()?;
        if reg == 0x10010 {
            // Write one to clear.
            let now = self.get(device, reg);
            self.regs.insert((device, reg), now & !value);
        } else {
            self.regs.insert((device, reg), value);
        }
        if reg == 0x2014 && !self.never_up {
            let bit = if value & 1 != 0 { 1 << 24 } else { 1 << 23 };
            let status = self.get(device, 0x10010);
            self.regs.insert((device, 0x10010), status | bit);
        }
        self.watch(device);
        Ok(())
    }
}

#[derive(Default)]
pub struct FakeDsp {
    pub lpass: bool,
    pub capture: bool,
    pub playback: bool,
    pub offs: u32,
    pub fail_lpass: bool,
    pub fail_open: bool,
    pub deaf: bool,
    pub stall: bool,
    pub lose_after: Option<u32>,
    pub reads: u32,
    pub played: Vec<i16>,
    /// Given up: every stream call says so.
    pub dead: bool,
    /// Speech only between these reads; quiet otherwise. `None`: always loud.
    pub speech: Option<(u32, u32)>,
    /// The most samples one write takes.
    pub most: Option<usize>,
    pub starts: u32,
    pub stops: u32,
    pub fail_start: bool,
}

impl Dsp for FakeDsp {
    fn lpass_on(&mut self) -> Result<(), DspError> {
        if self.fail_lpass {
            return Err(DspError::Refused(3));
        }
        self.lpass = true;
        Ok(())
    }
    fn lpass_off(&mut self) {
        self.lpass = false;
        self.offs += 1;
    }
    fn capture_open(&mut self) -> Result<(), DspError> {
        if self.fail_open {
            return Err(DspError::Timeout);
        }
        self.capture = true;
        Ok(())
    }
    fn capture_read(&mut self, out: &mut [i16]) -> Result<usize, DspError> {
        assert!(self.capture && self.lpass);
        self.reads += 1;
        if self.dead || self.lose_after.is_some_and(|n| self.reads > n) {
            return Err(DspError::Lost);
        }
        // Sound comes at its rate: every other read finds nothing yet.
        if self.deaf || self.reads.is_multiple_of(2) {
            return Ok(0);
        }
        let loud = self
            .speech
            .is_none_or(|(from, to)| (from..to).contains(&self.reads));
        let level = if loud { 3_000 } else { 20 };
        for (n, s) in out.iter_mut().enumerate() {
            *s = if n / 24 % 2 == 0 { level } else { -level };
        }
        Ok(out.len())
    }
    fn capture_close(&mut self) {
        self.capture = false;
    }
    fn playback_open(&mut self) -> Result<(), DspError> {
        if self.fail_open {
            return Err(DspError::Timeout);
        }
        self.playback = true;
        Ok(())
    }
    fn playback_write(&mut self, stereo: &[i16]) -> Result<usize, DspError> {
        assert!(self.playback);
        if self.dead {
            return Err(DspError::Lost);
        }
        if self.stall {
            return Ok(0);
        }
        let n = stereo.len().min(self.most.unwrap_or(usize::MAX));
        self.played.extend_from_slice(&stereo[..n]);
        Ok(n)
    }
    fn playback_close(&mut self) {
        self.playback = false;
    }
}

impl crate::voice::DspHost for FakeDsp {
    fn start(&mut self) -> Result<(), &'static str> {
        if self.fail_start {
            return Err("made up");
        }
        self.starts += 1;
        Ok(())
    }
    fn stop(&mut self) {
        assert!(
            !self.capture && !self.playback,
            "stopped with a stream open"
        );
        self.stops += 1;
        self.dead = false;
    }
    fn alive(&mut self) -> bool {
        !self.dead
    }
}

/// Keeps what is said.
#[derive(Default)]
pub struct Lines(pub Vec<std::string::String>);

impl Log for Lines {
    fn line(&mut self, text: core::fmt::Arguments<'_>) {
        self.0.push(std::format!("{text}"));
    }
}
