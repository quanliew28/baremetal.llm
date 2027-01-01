//! The battery gauge, a TI BQ27540 behind the fifth serial port.
//!
//! It speaks HDQ on one wire: a long low pulse, then eight bits of a register
//! number, lowest first, then the gauge sends that register's eight bits. A
//! short low pulse is a one, a longer one a zero. The serial port makes the
//! pulses: one byte for each bit. What it sends also comes back, as sender and
//! receiver share the wire. Only reads are sent; a write would have the top bit
//! of the register number set.

use crate::mmio;
use core::sync::atomic::{AtomicU32, Ordering};

const UART: usize = 0x2_0A0D_4000;
const ULCON: usize = UART;
const UCON: usize = UART + 0x04;
const UFCON: usize = UART + 0x08;
const UTRSTAT: usize = UART + 0x10;
const UFSTAT: usize = UART + 0x18;
const UTXH: usize = UART + 0x20;
const URXH: usize = UART + 0x24;
const UBRDIV: usize = UART + 0x28;

const fn divisor(baud: u32) -> u32 {
    (24_000_000 + baud * 8) / (baud * 16) - 1
}

const ONE: u32 = 0xFE;
const ZERO: u32 = 0xC0;

/// What the battery says about itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Battery {
    pub percent: u8,
    pub millivolts: u16,
    /// Positive while it charges.
    pub milliamps: i16,
    pub deci_celsius: i32,
    pub cycles: u16,
}

/// One register's bits, from the eight bytes that the serial port saw: a one
/// holds the wire low for at most 50 us, a zero for at least 80 us; a bit at
/// 57600 baud takes 17 us.
fn decode(pulses: &[u8; 8]) -> u8 {
    pulses
        .iter()
        .enumerate()
        .fold(0, |v, (i, p)| v | u8::from(*p >= 0xF8) << i)
}

fn deci_celsius(deci_kelvin: u16) -> Option<i32> {
    let value = i32::from(deci_kelvin) - 2731;
    (-300..=1000).contains(&value).then_some(value)
}

fn read(register: usize) -> u32 {
    // SAFETY: the serial port's registers, mapped and powered on by the loader.
    unsafe { mmio::read(register) }
}

fn write(register: usize, value: u32) {
    // SAFETY: as above; nothing else uses this port.
    unsafe { mmio::write(register, value) }
}

fn received() -> Option<u8> {
    (read(UFSTAT) & 0x10F != 0).then(|| read(URXH) as u8)
}

fn sent() -> bool {
    mmio::wait(5_000, || read(UTRSTAT) & 0b100 != 0)
}

fn pulses(register: u8, wake: u32, gap: u64) -> ([u8; 24], usize) {
    let mut pulses = [0; 24];
    write(ULCON, 0b111); // 8 bits, 2 stop bits: 191 us for each
    write(UCON, 0x405); // as the loader leaves it
    write(UBRDIV, divisor(wake));
    write(UFCON, 0b111); // empties both queues
    write(UTXH, 0); // the wake pulse, 3.8 ms low
    sent();
    mmio::delay_us(gap);
    write(UBRDIV, divisor(57_600));
    write(UFCON, 0b111);
    for bit in 0..8 {
        write(UTXH, if register >> bit & 1 != 0 { ONE } else { ZERO });
    }
    let mut n = 0;
    while n < pulses.len() {
        let mut got = None;
        mmio::wait(4_000, || {
            got = received();
            got.is_some()
        });
        let Some(pulse) = got else { break };
        pulses[n] = pulse;
        n += 1;
    }
    (pulses, n)
}

fn byte(register: u8) -> Option<u8> {
    let (pulses, n) = pulses(register, 2400, 100);
    let (echo, answer) = pulses[..n].split_first_chunk::<8>()?;
    (decode(echo) == register).then_some(decode(answer.first_chunk()?))
}

/// A register pair, read until it holds still.
fn word(register: u8) -> Option<u16> {
    for _ in 0..4 {
        let (Some(low), Some(high), Some(again)) =
            (byte(register), byte(register + 1), byte(register))
        else {
            continue;
        };
        if low == again {
            return Some(u16::from_le_bytes([low, high]));
        }
    }
    None
}

/// Asks the gauge; about 60 ms.
pub fn read_battery() -> Option<Battery> {
    let battery = Battery {
        deci_celsius: deci_celsius(word(0x06)?)?,
        millivolts: word(0x08)?,
        milliamps: word(0x14)? as i16,
        cycles: word(0x2A)?,
        percent: u8::try_from(word(0x2C)?).ok().filter(|p| *p <= 100)?,
    };
    (2500..=4600)
        .contains(&battery.millivolts)
        .then_some(battery)
}

/// What an app shows of the battery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub percent: u8,
    /// Positive while it charges.
    pub milliamps: i16,
}

/// The last answer: a mark, the percentage, the current.
static LEVEL: AtomicU32 = AtomicU32::new(0);
const KNOWN: u32 = 1 << 31;

/// Asks the gauge for [`level`].
pub fn refresh() {
    let level = read_battery().map_or(0, |b| {
        KNOWN | u32::from(b.percent) << 16 | u32::from(b.milliamps as u16)
    });
    LEVEL.store(level, Ordering::Relaxed);
}

/// The answer of the last [`refresh`], at once.
pub fn level() -> Option<Level> {
    let level = LEVEL.load(Ordering::Relaxed);
    (level & KNOWN != 0).then_some(Level {
        percent: (level >> 16) as u8,
        milliamps: level as i16,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pulses_become_bits() {
        assert_eq!(
            decode(&[0xC0, 0xFE, 0xFC, 0x80, 0xE0, 0xF0, 0, 0xC0]),
            0b110
        );
        assert_eq!(decode(&[0xFF, 0xC0, 0, 0, 0, 0, 0, 0xF8]), 0x81);
    }

    #[test]
    fn kelvin_becomes_celsius() {
        assert_eq!(deci_celsius(2981), Some(250));
        assert_eq!(deci_celsius(0), None);
        assert_eq!(deci_celsius(0xFFFF), None);
    }

    #[test]
    fn divisors_match_the_loaders() {
        assert_eq!(divisor(115_200), 12);
        assert_eq!(divisor(9600), 155);
    }
}
