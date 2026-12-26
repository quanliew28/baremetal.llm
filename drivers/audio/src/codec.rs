//! The WCD938x codec's main microphone path (ADC1), over SoundWire. Registers,
//! values and order from HakiOS `hakios.mic.c`; the device id from the phone's
//! device tree (`wcd938x-tx-slave`).

use crate::swr::{Device, Master, ALL};
use crate::{Bus, Fault};

/// The codec's transmit device on SoundWire.
pub const TX_ID: u64 = 0x000d_0117_0223;

const CHIP_ID0: u16 = 0x3401;
const SWR_TX_CLK_RATE: u16 = 0x3405;
const EFUSE_30: u16 = 0x34ce;
const SCP_CONTROL: u16 = 0x0044;
const SCP_INT_MASK_1: u16 = 0x0041;

/// `(register, mask, value)`, in order, after the interrupt levels.
const INIT_A: [(u16, u8, u8); 6] = [
    // The four mic biases at 2750 mV, as the device tree gives them.
    (0x3022, 0x3f, 35),
    (0x3023, 0x3f, 35),
    (0x3025, 0x3f, 35),
    (0x3026, 0x3f, 35),
    (0x3103, 0x0e, 0x0e),
    (0x3103, 0x80, 0x80),
];
const INIT_B: [(u16, u8, u8); 4] = [
    (0x312a, 0x10, 0x00),
    (0x3029, 0xf0, 0x80),
    (0x3001, 0x80, 0x80),
    (0x3001, 0x40, 0x40),
];
const INIT_C: [(u16, u8, u8); 17] = [
    (0x3001, 0x40, 0x00),
    (0x3132, 0xf0, 0x00),
    (0x3140, 0x1f, 0x15),
    (0x3141, 0x1f, 0x15),
    (0x30dd, 0xc0, 0x80),
    (0x345b, 0x02, 0x02),
    (0x31e1, 0xff, 0x14),
    (0x31df, 0x1f, 0x08),
    (0x34d0, 0xff, 0x55),
    (0x34d1, 0xff, 0x44),
    (0x34d2, 0xff, 0x11),
    (0x34d3, 0xff, 0x00),
    (0x34d4, 0xff, 0x00),
    (0x306b, 0xe0, 0xe0),
    (0x306e, 0xe0, 0xe0),
    (0x3071, 0xe0, 0xe0),
    (0x3074, 0xe0, 0xe0),
];
/// ADC1 with its mic bias, in normal mode.
const ADC1_ON: [(u16, u8, u8); 18] = [
    (0x3409, 0xf0, 0xf0),
    (0x3408, 0x10, 0x10),
    (0x3417, 0x01, 0x01),
    (0x306c, 0x01, 0x01),
    (0x306f, 0x01, 0x01),
    (0x3072, 0x01, 0x01),
    (0x3075, 0x01, 0x01),
    (0x3022, 0xc0, 0x40),
    // "ADC1 Volume" 20, the main microphone's on this phone.
    (0x300e, 0x1f, 20),
    (0x3408, 0x08, 0x08),
    (0x3408, 0x10, 0x10),
    (0x3457, 0x02, 0x02),
    (0x3457, 0x01, 0x00),
    (0x300f, 0x40, 0x40),
    (0x3410, 0x0f, 0x03),
    (0x3409, 0x10, 0x10),
    (0x300f, 0x40, 0x00),
    (0x3103, 0x80, 0x80),
];

#[derive(Debug)]
pub struct Codec<'a> {
    pub master: &'a mut Master,
    pub device: Device,
}

impl Codec<'_> {
    pub fn read(&mut self, bus: &mut impl Bus, reg: u16) -> Result<u8, Fault> {
        self.master.read(bus, self.device.0, reg)
    }

    fn write(&mut self, bus: &mut impl Bus, reg: u16, value: u8) {
        self.master.write(bus, self.device.0, reg, value);
    }

    /// Changes the bits of `mask` and reads them back.
    fn set(&mut self, bus: &mut impl Bus, reg: u16, mask: u8, value: u8) -> Result<(), Fault> {
        let now = self.read(bus, reg)?;
        if now & mask != value {
            self.write(bus, reg, (now & !mask) | value);
            if self.read(bus, reg)? & mask != value {
                return Err(Fault::ReadBack(u32::from(reg)));
            }
        }
        Ok(())
    }

    fn table(&mut self, bus: &mut impl Bus, table: &[(u16, u8, u8)]) -> Result<(), Fault> {
        table
            .iter()
            .try_for_each(|&(r, m, v)| self.set(bus, r, m, v))
    }

    /// The broadcast after the master starts: the devices' interrupt mask.
    pub fn greet(&mut self, bus: &mut impl Bus) {
        self.master.write(bus, ALL, SCP_INT_MASK_1, 0x04);
        bus.delay_us(10_000);
    }

    /// The four chip id registers.
    pub fn chip_id(&mut self, bus: &mut impl Bus) -> Result<[u8; 4], Fault> {
        let mut id = [0; 4];
        for (reg, byte) in (CHIP_ID0..).zip(&mut id) {
            *byte = self.read(bus, reg)?;
        }
        Ok(id)
    }

    pub fn init(&mut self, bus: &mut impl Bus) -> Result<(), Fault> {
        for reg in 0x3474..0x3477 {
            self.set(bus, reg, 0xff, 0)?;
        }
        self.table(bus, &INIT_A)?;
        bus.delay_us(1_000);
        self.set(bus, 0x3103, 0x40, 0x40)?;
        bus.delay_us(1_000);
        self.table(bus, &INIT_B)?;
        bus.delay_us(10_000);
        self.table(bus, &INIT_C)?;
        self.set(bus, 0x308f, 0x01, 0)?;
        let efuse = self.read(bus, EFUSE_30)?;
        self.set(bus, 0x3103, 0x0e, (efuse & 7) << 1)?;
        self.set(bus, 0x30e2, 0xc0, 0)
    }

    pub fn adc1_on(&mut self, bus: &mut impl Bus) -> Result<(), Fault> {
        self.table(bus, &ADC1_ON)
    }

    /// The codec's data port 1 (ADC1) in `bank`.
    fn port(&mut self, bus: &mut impl Bus, bank: u8) {
        let m = 0x10 * u16::from(bank);
        for (reg, value) in [
            (0x120 + m, 0x01),
            (0x122 + m, 1),
            (0x123 + m, 0),
            (0x124 + m, 1),
            (0x125 + m, 0),
            (0x128 + m, 0),
        ] {
            self.write(bus, reg, value);
        }
    }

    /// The bus widened to 50 x 16 and ADC1's port opened on both sides, in the
    /// bank not in use, then switched to, then in the other one.
    pub fn datapath_on(&mut self, bus: &mut impl Bus) -> Result<(), Fault> {
        let next = u8::from(self.read(bus, SCP_CONTROL)? & 0x40 == 0);
        // The codec's TX clock rate 9.6 MHz (0) in the bank to come.
        let nibble = |bank: u8| if bank != 0 { 0xf0 } else { 0x0f };
        self.set(bus, SWR_TX_CLK_RATE, nibble(next), 0)?;
        let bank = self.master.bank(bus) ^ 1;
        self.master
            .write(bus, ALL, 0x00e0 + 0x10 * u16::from(bank), 1);
        self.port(bus, bank);
        self.master.port(bus, bank);
        self.master.wide_frame(bus, bank);
        self.master
            .write(bus, ALL, 0x0060 + 0x10 * u16::from(bank), 1 << 3 | 7);
        bus.delay_us(10_000);
        let now = self.master.bank(bus);
        if now != bank {
            return Err(Fault::Surprise {
                what: "SoundWire bank",
                found: u32::from(now),
            });
        }
        self.port(bus, bank ^ 1);
        self.master.port(bus, bank ^ 1);
        self.set(bus, SWR_TX_CLK_RATE, nibble(next ^ 1), 0)
    }

    /// Lets go of ADC1's input once the filter has settled.
    pub fn settled(&mut self, bus: &mut impl Bus) -> Result<(), Fault> {
        self.set(bus, 0x300f, 0x40, 0)
    }
}
