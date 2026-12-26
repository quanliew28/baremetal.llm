//! The LPASS's transmit SoundWire master (`0x3230000`, version 1.5.1 in the
//! device tree), polled. Addresses and order from HakiOS `hakios.mic.c`.

use crate::{Bus, Fault};

pub const BASE: u32 = 0x0323_0000;
const COMP_HW_VERSION: u32 = BASE;
const COMP_CFG: u32 = BASE + 0x04;
const COMP_SW_RESET: u32 = BASE + 0x08;
const COMP_STATUS: u32 = BASE + 0x14;
const INTERRUPT_EN: u32 = BASE + 0x204;
const INTERRUPT_CLEAR: u32 = BASE + 0x208;
const CPU1_INTERRUPT_EN: u32 = BASE + 0x210;
const CMD_WR: u32 = BASE + 0x300;
const CMD_RD: u32 = BASE + 0x304;
const CMD_STATUS: u32 = BASE + 0x30c;
const CMD_CFG: u32 = BASE + 0x314;
const RD_FIFO: u32 = BASE + 0x318;
const ENUMERATOR_CFG: u32 = BASE + 0x500;
const MCP_BUS_CTRL: u32 = BASE + 0x1044;
const MCP_CFG: u32 = BASE + 0x1048;
const MCP_STATUS: u32 = BASE + 0x104c;
const MCP_SLV_STATUS: u32 = BASE + 0x1090;
const DP_PORT_CTRL: u32 = BASE + 0x1024;
const DP_PORT_CTRL_2: u32 = BASE + 0x1028;
const DP_SAMPLECTRL2: u32 = BASE + 0x103c;

const FRAME_CTRL: u32 = BASE + 0x101c;
const INTERRUPTS: u32 = 0x1_fdfd;
/// The device every device answers to.
pub const ALL: u8 = 0xf;

#[derive(Debug, Default)]
pub struct Master {
    write_id: u32,
    read_id: u32,
    on: bool,
}

/// Where the codec's TX device sits on the bus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Device(pub u8);

/// The master's version word; its major must be 1.5.
pub fn version(bus: &mut impl Bus) -> u32 {
    bus.read(COMP_HW_VERSION)
}

impl Master {
    /// Needs the votes and the SoundWire clock of the TX macro.
    pub fn start(&mut self, bus: &mut impl Bus) -> Result<(), Fault> {
        let found = version(bus);
        if found >> 16 != 0x0105 {
            return Err(Fault::Surprise {
                what: "SoundWire master version",
                found,
            });
        }
        self.on = true;
        bus.write(COMP_SW_RESET, 1);
        bus.write(COMP_SW_RESET, 1);
        bus.write(MCP_BUS_CTRL, 1);
        // Frame of 50 rows by 2 columns, sample period for 9.6 MHz.
        let ssp = 9_600_000 * 2 / (50 * 2 * 4_000);
        bus.write(FRAME_CTRL, 1 << 3 | (ssp - 1) << 16);
        bus.write(ENUMERATOR_CFG, 1);
        let cfg = bus.read(MCP_CFG);
        bus.write(MCP_CFG, (cfg & !0x3e_0000) | 0x1f << 17);
        bus.write(CMD_CFG, 3);
        bus.write(MCP_BUS_CTRL, 2);
        bus.write(COMP_CFG, 2);
        bus.write(INTERRUPT_CLEAR, u32::MAX);
        bus.write(INTERRUPT_EN, INTERRUPTS);
        bus.write(CPU1_INTERRUPT_EN, INTERRUPTS);
        bus.write(COMP_CFG, 3);
        for _ in 0..100 {
            if bus.read(COMP_STATUS) & 1 != 0 {
                let cfg = bus.read(CMD_CFG);
                bus.write(CMD_CFG, cfg | 1 << 31);
                return Ok(());
            }
            bus.delay_us(510);
        }
        Err(Fault::Timeout("SoundWire link"))
    }

    pub fn stop(&mut self, bus: &mut impl Bus) {
        if core::mem::take(&mut self.on) {
            bus.write(COMP_CFG, 0);
            bus.write(INTERRUPT_EN, 0);
            bus.write(CPU1_INTERRUPT_EN, 0);
            bus.write(COMP_SW_RESET, 1);
        }
    }

    /// Waits for the device with `id` (48 bits) to enumerate and be attached.
    pub fn wait_for(&mut self, bus: &mut impl Bus, id: u64) -> Result<Device, Fault> {
        for _ in 0..200 {
            for n in 1..=11u8 {
                let low = bus.read(BASE + 0x530 + 8 * u32::from(n));
                let high = bus.read(BASE + 0x534 + 8 * u32::from(n));
                let status = bus.read(MCP_SLV_STATUS) >> (2 * n) & 3;
                let found = (u64::from(high) << 32 | u64::from(low)) & 0xffff_ffff_ffff;
                if found == id && (status == 1 || status == 2) {
                    return Ok(Device(n));
                }
            }
            bus.delay_us(1_000);
        }
        Err(Fault::Timeout("codec on SoundWire"))
    }

    /// A register written; the write FIFO has room first.
    pub fn write(&mut self, bus: &mut impl Bus, device: u8, reg: u16, value: u8) {
        for _ in 0..20 {
            if (bus.read(CMD_STATUS) >> 8 & 0x1f) < 16 {
                break;
            }
            bus.delay_us(500);
        }
        self.write_id = if self.write_id < 14 {
            self.write_id + 1
        } else {
            0
        };
        let id = if device == ALL { 0xf } else { self.write_id };
        let word = u32::from(reg) | id << 16 | u32::from(device) << 20 | u32::from(value) << 24;
        bus.write(CMD_WR, word);
        bus.delay_us(155);
    }

    /// A register read; the answer must carry the command's number.
    pub fn read(&mut self, bus: &mut impl Bus, device: u8, reg: u16) -> Result<u8, Fault> {
        self.read_id = if self.read_id < 14 {
            self.read_id + 1
        } else {
            0
        };
        let word = u32::from(reg) | self.read_id << 16 | u32::from(device) << 20 | 1 << 24;
        bus.write(CMD_RD, word);
        bus.delay_us(255);
        for _ in 0..4 {
            for _ in 0..20 {
                if bus.read(CMD_STATUS) >> 16 & 0x1f != 0 {
                    break;
                }
                bus.delay_us(500);
            }
            let answer = bus.read(RD_FIFO);
            if answer >> 8 & 0xf == self.read_id {
                return Ok(answer as u8);
            }
            bus.delay_us(505);
        }
        Err(Fault::Timeout("SoundWire answer"))
    }

    /// The bank the bus runs from.
    pub fn bank(&mut self, bus: &mut impl Bus) -> u8 {
        (bus.read(MCP_STATUS) & 1) as u8
    }

    /// The master's port 2 (the codec's ADC1): channel 1, interval field 1,
    /// offset 1, lane 0.
    pub fn port(&mut self, bus: &mut impl Bus, bank: u8) {
        let at = |base: u32| base + 0x200 + 0x40 * u32::from(bank);
        bus.write(at(DP_PORT_CTRL), 0x01 << 24 | 1 << 8 | 1);
        bus.write(at(DP_SAMPLECTRL2), 0);
        bus.write(at(DP_PORT_CTRL_2), 0);
    }

    /// Sets up bank `bank` for 50 x 16 at 9.6 MHz. The bus changes over when
    /// the devices are told the same.
    pub fn wide_frame(&mut self, bus: &mut impl Bus, bank: u8) {
        let at = FRAME_CTRL + 0x40 * u32::from(bank);
        let frame = (bus.read(at) & !0xff_07ff) | 1 << 3 | 7 | (6 - 1) << 16;
        bus.write(at, frame);
    }
}
