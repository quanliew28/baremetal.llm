//! I2C by hand over two TLMM pins, at 100 kHz or less. A line is high when its
//! pin is an input with a pull-up, low when it drives 0. The pins are given
//! back as they were found after every transfer.

use crate::hw::{reg, Block, Hw, Reg};

const PULL_UP: u32 = 3;
const OUTPUT: u32 = 1 << 9;
/// Pull, function, drive and output enable.
pub(crate) const PIN_BITS: u32 = 0x3ff;
const HALF_BIT_US: u32 = 5;
const STRETCH_POLLS: u32 = 100;

/// A pin's configuration register; its IO register is 4 above.
pub(crate) const fn pin(n: u8) -> Reg {
    // GPIO 48 and 49 are in the south tile, every other pin used here north.
    let block = if n == 48 || n == 49 {
        Block::TlmmSouth
    } else {
        Block::TlmmNorth
    };
    reg(block, 0x1000 * n as u32)
}

pub(crate) const fn pin_io(n: u8) -> Reg {
    let at = pin(n);
    reg(at.block, at.offset + 4)
}

/// Drive strength field for `ma` milliamperes.
pub(crate) const fn drive(ma: u32) -> u32 {
    (ma / 2 - 1) << 6
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I2cError {
    /// A line is held low before the start.
    Busy,
    /// Nobody acknowledged.
    Nack,
    /// The clock was held low too long.
    Stretched,
}

#[derive(Clone, Copy, Debug)]
pub struct Bus {
    pub sda: u8,
    pub scl: u8,
}

struct Taken<'a, H: Hw> {
    hw: &'a mut H,
    bus: Bus,
    stretched: bool,
}

impl<H: Hw> Taken<'_, H> {
    fn line(&mut self, n: u8, high: bool) {
        let out = self.hw.read(pin_io(n));
        self.hw.write(pin_io(n), out & !2);
        let cfg = self.hw.read(pin(n)) & !PIN_BITS;
        let oe = if high { 0 } else { OUTPUT };
        self.hw.write(pin(n), cfg | PULL_UP | oe | drive(2));
    }
    fn level(&mut self, n: u8) -> bool {
        self.hw.read(pin_io(n)) & 1 != 0
    }
    fn half(&mut self) {
        self.hw.delay_us(HALF_BIT_US);
    }
    fn clock_up(&mut self) {
        self.line(self.bus.scl, true);
        let mut polls = 0;
        while !self.level(self.bus.scl) {
            if polls == STRETCH_POLLS {
                self.stretched = true;
                break;
            }
            polls += 1;
            self.half();
        }
        self.half();
    }
    fn start(&mut self) {
        self.line(self.bus.sda, true);
        self.half();
        self.clock_up();
        self.line(self.bus.sda, false);
        self.half();
        self.line(self.bus.scl, false);
        self.half();
    }
    fn stop(&mut self) {
        self.line(self.bus.sda, false);
        self.half();
        self.clock_up();
        self.line(self.bus.sda, true);
        self.half();
    }
    fn bit(&mut self, out: bool) -> bool {
        self.line(self.bus.sda, out);
        self.half();
        self.clock_up();
        let seen = self.level(self.bus.sda);
        self.line(self.bus.scl, false);
        seen
    }
    fn send(&mut self, byte: u8) -> bool {
        for i in (0..8).rev() {
            self.bit(byte >> i & 1 != 0);
        }
        !self.bit(true)
    }
    fn receive(&mut self, more: bool) -> u8 {
        let mut byte = 0;
        for _ in 0..8 {
            byte = byte << 1 | u8::from(self.bit(true));
        }
        self.bit(!more);
        byte
    }
}

impl Bus {
    /// Writes `out` to the 7-bit address, then reads `into` after a repeated
    /// start.
    pub fn transfer(
        self,
        hw: &mut impl Hw,
        address: u8,
        out: &[u8],
        into: &mut [u8],
    ) -> Result<(), I2cError> {
        let pins = [self.sda, self.scl];
        let found = pins.map(|n| (hw.read(pin(n)), hw.read(pin_io(n))));
        let mut t = Taken {
            hw,
            bus: self,
            stretched: false,
        };
        t.line(self.sda, true);
        t.line(self.scl, true);
        t.half();
        let result = if t.level(self.sda) && t.level(self.scl) {
            t.start();
            let mut answered = t.send(address << 1);
            for &byte in out {
                answered = answered && t.send(byte);
            }
            if answered && !into.is_empty() {
                t.start();
                answered = t.send(address << 1 | 1);
                if answered {
                    let n = into.len();
                    for (i, byte) in into.iter_mut().enumerate() {
                        *byte = t.receive(i + 1 < n);
                    }
                }
            }
            t.stop();
            match (t.stretched, answered) {
                (true, _) => Err(I2cError::Stretched),
                (false, false) => Err(I2cError::Nack),
                (false, true) => Ok(()),
            }
        } else {
            Err(I2cError::Busy)
        };
        for (n, (cfg, io)) in pins.into_iter().zip(found) {
            hw.write(pin_io(n), io & 2);
            hw.write(pin(n), cfg);
        }
        result
    }
}
