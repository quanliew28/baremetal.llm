//! The wires around the touch controller: SPI bus 1, four pins, a clock, and
//! one supply of the power chip behind I2C bus 0.
//!
//! The registers are those that the Linux drivers for these Apple blocks and
//! m1n1 (MIT, `src/i2c.c`) document; the values for this board come from the
//! Orchard project's notes on the iPad mini 4.

use super::z2::{self, Wire};
use crate::mmio;
use input_drivers::ft3658u::BusError;

const SPI: usize = 0x2_0A08_4000;
const CONTROL: usize = SPI;
const CONFIG: usize = SPI + 0x04;
const STATUS: usize = SPI + 0x08;
const SEND: usize = SPI + 0x10;
const RECEIVED: usize = SPI + 0x20;
const DIVIDER: usize = SPI + 0x30;
const RECEIVE_COUNT: usize = SPI + 0x34;
const WORD_DELAY: usize = SPI + 0x38;
const SEND_COUNT: usize = SPI + 0x4C;
/// Bytes, clock high when idle, sampled on its second edge.
const MODE_3: u32 = 0x4018 | 1 << 1 | 1 << 2;
const BY_HAND: u32 = 1 << 5;
const RUN: u32 = 0b1101; // and both queues empty
const QUEUE: usize = 16;
/// 1 MHz from the bus's 60.
const MEGAHERTZ: u32 = 60;

const POWER_SPI1: usize = 0x2_0E02_0188;
const TOUCH_CLOCK: usize = 0x2_0E01_E000;
/// 24 MHz by 732: 32.8 kHz. The top bit would keep the clock off.
const TOUCH_CLOCK_DIVIDER: u32 = 732;
const TOUCH_CLOCK_ON: u32 = 1 << 19;
const TOUCH_CLOCK_BUSY: u32 = 1 << 18;

const PINS: usize = 0x2_0E30_0000;
const CHIP_SELECT: usize = 15;
const SUPPLY: usize = 47;
const RESET: usize = 56;
const REPORT: usize = 106;

const I2C: usize = 0x2_0A11_0000;
const I2C_SEND: usize = I2C;
const I2C_RECEIVED: usize = I2C + 0x04;
const I2C_STATUS: usize = I2C + 0x14;
const I2C_CONTROL: usize = I2C + 0x1C;
const START: u32 = 1 << 8;
const STOP: u32 = 1 << 9;
const READ: u32 = 1 << 10;
const ENDED: u32 = 1 << 27;
const POWER_CHIP: u32 = 0x3C;
/// Three switches; the last is the touch controller's analog supply, the other
/// two are shared by it. No voltage is set here.
const SWITCHES: u16 = 0x84;
const TOUCH_SWITCHES: u8 = 0b111;

fn get(register: usize) -> u32 {
    // SAFETY: only the registers named above are passed. They are mapped, and
    // of blocks that the loader left on or that `power_on` turned on.
    unsafe { mmio::read(register) }
}

fn set(register: usize, value: u32) {
    // SAFETY: as in `get`; the values are the ones this module documents, and
    // nothing else drives these blocks.
    unsafe { mmio::write(register, value) }
}

fn set_pin(pin: usize, high: bool) {
    // The four pins already have their direction from the loader.
    let register = PINS + pin * 4;
    set(register, get(register) & !1 | u32::from(high));
}

/// Whether a frame waits.
pub fn reports() -> bool {
    get(PINS + REPORT * 4) & 1 == 0
}

fn i2c_start(register: u16) {
    set(I2C_CONTROL, get(I2C_CONTROL) | 0b11 << 9); // empties both queues
    set(I2C_STATUS, u32::MAX);
    set(I2C_SEND, START | POWER_CHIP << 1);
    set(I2C_SEND, u32::from(register >> 8));
    set(I2C_SEND, u32::from(register & 0xFF));
}

/// Reads a register of the power chip. For the main program only, as the bus
/// has no lock.
pub fn i2c_read(register: u16) -> Option<u8> {
    i2c_start(register);
    set(I2C_SEND, START | POWER_CHIP << 1 | 1);
    set(I2C_SEND, READ | STOP | 1);
    let mut got = 1 << 8;
    let came = mmio::wait(50_000, || {
        got = get(I2C_RECEIVED);
        got & 1 << 8 == 0
    });
    let ended = mmio::wait(50_000, || get(I2C_STATUS) & ENDED != 0);
    (came && ended).then_some(got as u8)
}

pub fn i2c_write(register: u16, value: u8) -> bool {
    i2c_start(register);
    set(I2C_SEND, STOP | u32::from(value));
    mmio::wait(50_000, || get(I2C_STATUS) & ENDED != 0)
}

/// What stopped the start before the controller was asked anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerFailure {
    Bus,
    Clock,
    /// The power chip's switches did not take this value.
    Switches(u8),
}

/// Turns the controller on and lets it out of reset. Gives the power chip's
/// switches as they were.
pub fn power_on(spi: &mut Spi) -> Result<u8, PowerFailure> {
    set(POWER_SPI1, get(POWER_SPI1) | 0xF);
    if !mmio::wait(10_000, || get(POWER_SPI1) >> 4 & 0xF == 0xF) {
        return Err(PowerFailure::Bus);
    }
    set_pin(CHIP_SELECT, true);
    set_pin(RESET, false);
    mmio::delay_us(5_000);
    let old = i2c_read(SWITCHES).ok_or(PowerFailure::Bus)?;
    if old & TOUCH_SWITCHES != TOUCH_SWITCHES {
        if !i2c_write(SWITCHES, old | TOUCH_SWITCHES) {
            return Err(PowerFailure::Bus);
        }
        let now = i2c_read(SWITCHES).ok_or(PowerFailure::Bus)?;
        if now != old | TOUCH_SWITCHES {
            return Err(PowerFailure::Switches(now));
        }
    }
    set_pin(SUPPLY, true);
    mmio::delay_us(5_000);
    set(TOUCH_CLOCK, TOUCH_CLOCK_DIVIDER);
    mmio::delay_us(8);
    set(TOUCH_CLOCK, TOUCH_CLOCK_ON | TOUCH_CLOCK_DIVIDER);
    if !mmio::wait(50_000, || get(TOUCH_CLOCK) & TOUCH_CLOCK_BUSY == 0) {
        return Err(PowerFailure::Clock);
    }
    mmio::delay_us(15_000);
    let bus = |_| PowerFailure::Bus;
    spi.transfer(&mut [0x19, 0xC1]).map_err(bus)?;
    mmio::delay_us(10_000);
    z2::ask(spi).map_err(bus)?;
    set_pin(RESET, true);
    mmio::delay_us(30_000);
    Ok(old)
}

/// The controller back in reset and without its own supply.
pub fn power_off() {
    set_pin(RESET, false);
    set_pin(SUPPLY, false);
}

#[derive(Debug)]
pub struct Spi;

impl Wire for Spi {
    fn transfer(&mut self, bytes: &mut [u8]) -> Result<(), BusError> {
        let len = bytes.len();
        if len == 0 {
            return Ok(());
        }
        set_pin(CHIP_SELECT, false);
        mmio::delay_us(10);
        set(CONTROL, 0);
        set(SEND_COUNT, len as u32);
        set(RECEIVE_COUNT, len as u32);
        set(DIVIDER, MEGAHERTZ);
        set(WORD_DELAY, 0);
        set(STATUS, get(STATUS));
        set(CONFIG, MODE_3);
        set(CONTROL, RUN);
        set(CONFIG, MODE_3 | BY_HAND);
        let (mut sent, mut received) = (0, 0);
        // A byte takes 8 us; interrupts may take some time of their own.
        let ok = mmio::wait(len as u64 * 20 + 20_000, || {
            while sent < len && sent - received < QUEUE {
                set(SEND, u32::from(bytes[sent]));
                sent += 1;
            }
            let status = get(STATUS);
            set(STATUS, status);
            let waiting = (status >> 11 & 0x1F) as usize;
            for _ in 0..waiting.min(sent - received) {
                bytes[received] = get(RECEIVED) as u8;
                received += 1;
            }
            received == len
        });
        set(CONFIG, MODE_3);
        set(CONTROL, 0);
        set(STATUS, get(STATUS));
        mmio::delay_us(10);
        set_pin(CHIP_SELECT, true);
        mmio::delay_us(25);
        if ok {
            Ok(())
        } else {
            Err(BusError::Timeout)
        }
    }

    fn wait_us(&mut self, us: u64) {
        mmio::delay_us(us);
    }
}
