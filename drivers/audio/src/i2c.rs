//! I2C by hand on the amplifiers' two pins (GPIO119 data, GPIO120 clock, taken
//! from serial engine 3 for one transfer and given back). The amplifiers have
//! 32-bit registers and addresses.
//!
//! A line is pulled low or let go. The clock is seen high before a bit counts,
//! and a START waits a whole low time: a repeated START too soon after an
//! acknowledge turns a read into a write.

use crate::pins::{tlmm, tlmm_io, I2C_SCL, I2C_SDA};
use crate::Bus;

const HALF_US: u32 = 5;
/// Waits of a half bit for a clock that is held low.
const STRETCH: u32 = 100;
const OUTPUT: u32 = 1 << 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I2cError {
    /// A line does not rise: nothing was driven.
    Busy,
    /// Nobody acknowledged.
    Nack,
    /// The clock or the data line was held low.
    Held,
}

pub trait I2c<B: Bus> {
    fn read(&mut self, bus: &mut B, device: u8, register: u32) -> Result<u32, I2cError>;
    fn write(&mut self, bus: &mut B, device: u8, register: u32, value: u32)
        -> Result<(), I2cError>;
}

#[derive(Debug, Default)]
pub struct BitBang {
    held: bool,
}

impl BitBang {
    fn line(&mut self, bus: &mut impl Bus, pin: u32, release: bool) {
        bus.write(tlmm_io(pin), 0);
        bus.write(tlmm(pin), if release { 0 } else { OUTPUT });
        // The write has reached the pin once it can be read back.
        bus.read(tlmm(pin));
    }

    fn level(bus: &mut impl Bus, pin: u32) -> bool {
        bus.read(tlmm_io(pin)) & 1 != 0
    }

    fn clock_up(&mut self, bus: &mut impl Bus) {
        self.line(bus, I2C_SCL, true);
        for _ in 0..STRETCH {
            if Self::level(bus, I2C_SCL) {
                return;
            }
            bus.delay_us(HALF_US);
        }
        self.held = true;
    }

    fn start(&mut self, bus: &mut impl Bus) {
        bus.delay_us(HALF_US);
        self.line(bus, I2C_SDA, true);
        let free = (0..20).any(|_| {
            let high = Self::level(bus, I2C_SDA);
            if !high {
                bus.delay_us(HALF_US);
            }
            high
        });
        self.held |= !free;
        self.clock_up(bus);
        bus.delay_us(HALF_US);
        self.line(bus, I2C_SDA, false);
        bus.delay_us(HALF_US);
        self.line(bus, I2C_SCL, false);
        bus.delay_us(HALF_US);
    }

    fn stop(&mut self, bus: &mut impl Bus) {
        self.line(bus, I2C_SDA, false);
        bus.delay_us(HALF_US);
        self.clock_up(bus);
        bus.delay_us(HALF_US);
        self.line(bus, I2C_SDA, true);
        bus.delay_us(HALF_US);
    }

    fn bit(&mut self, bus: &mut impl Bus, out: bool) -> bool {
        self.line(bus, I2C_SDA, out);
        bus.delay_us(HALF_US);
        self.clock_up(bus);
        bus.delay_us(HALF_US);
        let got = Self::level(bus, I2C_SDA);
        self.line(bus, I2C_SCL, false);
        bus.delay_us(1);
        got
    }

    /// Sends a byte; whether it was acknowledged.
    fn send(&mut self, bus: &mut impl Bus, byte: u8) -> bool {
        for n in (0..8).rev() {
            self.bit(bus, byte >> n & 1 != 0);
        }
        !self.bit(bus, true)
    }

    fn receive(&mut self, bus: &mut impl Bus, more: bool) -> u8 {
        let mut byte = 0;
        for _ in 0..8 {
            byte = byte << 1 | u8::from(self.bit(bus, true));
        }
        self.bit(bus, !more);
        byte
    }

    /// Takes the pins, runs `transfer`, and gives the pins back as they were.
    fn with_pins<B: Bus, T>(
        &mut self,
        bus: &mut B,
        transfer: impl FnOnce(&mut Self, &mut B) -> Option<T>,
    ) -> Result<T, I2cError> {
        let found = [I2C_SDA, I2C_SCL].map(|p| (p, bus.read(tlmm(p)), bus.read(tlmm_io(p))));
        self.line(bus, I2C_SDA, true);
        self.line(bus, I2C_SCL, true);
        bus.delay_us(10);
        let idle = Self::level(bus, I2C_SDA) && Self::level(bus, I2C_SCL);
        let result = if idle {
            self.held = false;
            self.start(bus);
            let value = transfer(self, bus);
            self.stop(bus);
            match value {
                _ if self.held => Err(I2cError::Held),
                Some(value) => Ok(value),
                None => Err(I2cError::Nack),
            }
        } else {
            Err(I2cError::Busy)
        };
        for (pin, cfg, io) in found {
            bus.write(tlmm_io(pin), io & 2);
            bus.write(tlmm(pin), cfg);
        }
        result
    }

    fn address(&mut self, bus: &mut impl Bus, device: u8, register: u32) -> bool {
        self.send(bus, device << 1) && register.to_be_bytes().iter().all(|&b| self.send(bus, b))
    }
}

impl<B: Bus> I2c<B> for BitBang {
    fn read(&mut self, bus: &mut B, device: u8, register: u32) -> Result<u32, I2cError> {
        self.with_pins(bus, |me, bus| {
            if !me.address(bus, device, register) {
                return None;
            }
            me.start(bus);
            me.send(bus, device << 1 | 1).then(|| {
                let bytes = [true, true, true, false].map(|more| me.receive(bus, more));
                u32::from_be_bytes(bytes)
            })
        })
    }

    fn write(
        &mut self,
        bus: &mut B,
        device: u8,
        register: u32,
        value: u32,
    ) -> Result<(), I2cError> {
        self.with_pins(bus, |me, bus| {
            (me.address(bus, device, register)
                && value.to_be_bytes().iter().all(|&b| me.send(bus, b)))
            .then_some(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pins;
    use std::vec::Vec;

    /// A device on the two lines, decoding what the master does with them.
    #[derive(Default)]
    struct Wire {
        cfg: [u32; 2],
        us: u64,
        /// The device pulls the data line low.
        ack: bool,
        /// Somebody holds a line low for good.
        stuck: [bool; 2],
        present: bool,
        bits: u32,
        shift: u8,
        bytes: Vec<u8>,
        reading: bool,
        out: u32,
        started: bool,
        value: u32,
    }

    const DEVICE: u8 = 0x41;

    impl Wire {
        fn level(&self, pin: usize) -> bool {
            !(self.cfg[pin] & OUTPUT != 0 || self.stuck[pin] || (pin == 0 && self.ack))
        }

        fn edge(&mut self, pin: usize, release: bool) {
            let before = [self.level(0), self.level(1)];
            self.cfg[pin] = if release { 0 } else { OUTPUT };
            let after = [self.level(0), self.level(1)];
            if before[1] && after[1] && before[0] != after[0] {
                // START or STOP while the clock is high.
                self.started = !after[0];
                if self.started {
                    self.bits = 0;
                    self.reading = false;
                    if self.bytes.len() > 5 {
                        self.bytes.clear();
                    }
                }
                return;
            }
            if !self.started {
                return;
            }
            if !before[1] && after[1] && self.bits < 8 && !self.reading {
                self.shift = self.shift << 1 | u8::from(after[0]);
                self.bits += 1;
            } else if before[1] && !after[1] {
                self.clock_fell();
            }
        }

        fn clock_fell(&mut self) {
            if self.reading {
                self.out += 1;
                // Eight bits from us, then the master's acknowledge.
                let bit = self.out % 9;
                self.ack =
                    bit != 8 && self.value >> (31 - (self.out / 9 * 8 + bit).min(31)) & 1 == 0;
                return;
            }
            if self.bits == 8 {
                self.bytes.push(self.shift);
                self.bits = 9;
                self.ack = self.present;
            } else if self.bits == 9 {
                self.ack = false;
                self.bits = 0;
                if self.bytes.last() == Some(&(DEVICE << 1 | 1)) {
                    self.reading = true;
                    self.out = 0;
                    self.ack = self.value >> 31 & 1 == 0;
                }
            }
        }
    }

    impl Bus for Wire {
        fn read(&mut self, at: u32) -> u32 {
            let pin = usize::from(at & !4 == pins::tlmm(I2C_SCL));
            if at & 4 != 0 {
                u32::from(self.level(pin))
            } else {
                self.cfg[pin]
            }
        }
        fn write(&mut self, at: u32, value: u32) {
            if at & 4 == 0 {
                let pin = usize::from(at == pins::tlmm(I2C_SCL));
                self.edge(pin, value & OUTPUT == 0);
            }
        }
        fn delay_us(&mut self, us: u32) {
            self.us += u64::from(us);
        }
        fn now_us(&mut self) -> u64 {
            self.us
        }
    }

    fn device() -> Wire {
        Wire {
            present: true,
            value: 0x0003_5a40,
            ..Wire::default()
        }
    }

    #[test]
    fn a_register_is_read() {
        let mut wire = device();
        assert_eq!(
            BitBang::default().read(&mut wire, DEVICE, 0),
            Ok(0x0003_5a40)
        );
        assert_eq!(wire.bytes, [0x82, 0, 0, 0, 0, 0x83]);
    }

    #[test]
    fn a_register_is_written_big_endian() {
        let mut wire = device();
        BitBang::default()
            .write(&mut wire, DEVICE, 0x0001_2004, 0xa1b2_c3d4)
            .unwrap();
        assert_eq!(wire.bytes, [0x82, 0, 1, 0x20, 4, 0xa1, 0xb2, 0xc3, 0xd4]);
        assert_eq!(wire.cfg, [0, 0], "the pins given back");
    }

    #[test]
    fn no_answer_and_held_lines_are_errors() {
        let mut wire = Wire::default();
        assert_eq!(
            BitBang::default().read(&mut wire, DEVICE, 0),
            Err(I2cError::Nack)
        );
        for stuck in [[true, false], [false, true]] {
            let mut wire = device();
            wire.stuck = stuck;
            assert_eq!(
                BitBang::default().read(&mut wire, DEVICE, 0),
                Err(I2cError::Busy)
            );
        }
    }
}
