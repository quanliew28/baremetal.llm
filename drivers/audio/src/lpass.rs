//! The LPASS's TX and VA codec macros: the clocks SoundWire runs on, and the
//! decimator that the main microphone goes through. Only to be touched after
//! the DSP granted the votes and the TX clocks: a macro register without them
//! hangs the bus.

use crate::journal::Journal;
use crate::{Bus, Fault};

const TX: u32 = 0x0322_0000;
const VA: u32 = 0x0337_0000;

const TX_MCLK: u32 = TX;
const TX_FS_CNT: u32 = TX + 0x04;
const TX_SWR: u32 = TX + 0x08;
const TX_FREQ_MCLK: u32 = TX + 0x90;
const ADC_MUX_CFG0: u32 = TX + 0x100;
const ADC_MUX_CFG1: u32 = TX + 0x104;
const PATH_CTL: u32 = TX + 0x400;
const PATH_CFG0: u32 = TX + 0x404;
const VOL_CTL: u32 = TX + 0x40c;
const PATH_SEC2: u32 = TX + 0x418;
const PATH_SEC7: u32 = TX + 0x42c;

const VA_MCLK: u32 = VA;
const VA_FS_CNT: u32 = VA + 0x04;
const VA_TOP: u32 = VA + 0x80;
const VA_CORE_ID_0: u32 = VA + 0xc0;
const VA_CORE_ID_1: u32 = VA + 0xc4;

/// What a look reads, by name.
pub const LOOK: [(&str, u32); 8] = [
    ("TX MCLK_CONTROL", TX_MCLK),
    ("TX FS_CNT_CONTROL", TX_FS_CNT),
    ("TX SWR_CONTROL", TX_SWR),
    ("VA MCLK_CONTROL", VA_MCLK),
    ("VA FS_CNT_CONTROL", VA_FS_CNT),
    ("VA TOP_CFG0", VA_TOP),
    ("VA CORE_ID_0", VA_CORE_ID_0),
    ("VA CORE_ID_1", VA_CORE_ID_1),
];

/// The frame generator and the TX macro's clocks, the SoundWire clock last.
pub fn clocks_on(bus: &mut impl Bus, j: &mut Journal) -> Result<(), Fault> {
    // The device tree's fs-gen sequence.
    j.set(bus, VA_MCLK, 1, 1)?;
    j.set(bus, VA_FS_CNT, 3, 3)?;
    j.set(bus, VA_FS_CNT, 3, 1)?;
    j.set(bus, VA_TOP, 2, 2)?;
    // 9.6 MHz; it reads back as zero.
    j.blind(bus, TX_FREQ_MCLK, u32::MAX, 1);
    j.set(bus, TX_MCLK, 1, 1)?;
    j.set(bus, TX_FS_CNT, 1, 1)?;
    j.set(bus, TX_SWR, 2, 2)?;
    j.set(bus, TX_SWR, 1, 1)?;
    j.set(bus, TX_SWR, 2, 0)
}

/// This chip's digital codec is a version 1 ("bolero" 1.x): 2.0 and 2.1 set up
/// their microphone clocks otherwise, so they are a surprise.
pub fn check_version(bus: &mut impl Bus) -> Result<(), Fault> {
    let id = (bus.read(VA_CORE_ID_0) & 0xff, bus.read(VA_CORE_ID_1) & 0xff);
    if id == (0x01, 0x0f) || id == (0x02, 0x0e) {
        return Err(Fault::Surprise {
            what: "digital codec version",
            found: id.0 << 8 | id.1,
        });
    }
    Ok(())
}

/// Decimator 0 from the SoundWire microphone 0 at 48 kHz, muted.
pub fn decimator_on(bus: &mut impl Bus, j: &mut Journal) -> Result<(), Fault> {
    j.set(bus, PATH_SEC7, 0x3f, 0x0a)?;
    j.set(bus, PATH_CFG0, 0x80, 0)?;
    j.set(bus, ADC_MUX_CFG0, 0x0f, 1)?;
    j.set(bus, ADC_MUX_CFG1, 0x03, 1)?;
    j.set(bus, PATH_CTL, 0x0f, 0x04)?;
    j.set(bus, PATH_CFG0, 0x06, 0)?;
    j.set(bus, PATH_CTL, 0x10, 0x10)?;
    j.set(bus, PATH_CTL, 0x20, 0x20)?;
    // A 150 Hz high-pass filter while it settles.
    j.set(bus, PATH_CFG0, 0x60, 2 << 5)?;
    j.set(bus, PATH_SEC2, 0x03, 0x02)?;
    bus.delay_us(6_000);
    j.set(bus, PATH_SEC2, 0x02, 0)?;
    let gain = bus.read(VOL_CTL);
    j.set(bus, VOL_CTL, 0xff, gain)
}

/// 200 ms after the start.
pub fn unmute(bus: &mut impl Bus, j: &mut Journal) -> Result<(), Fault> {
    j.set(bus, PATH_CTL, 0x10, 0)
}

/// 300 ms after the start: the filter gate.
pub fn settle(bus: &mut impl Bus, j: &mut Journal) -> Result<(), Fault> {
    j.set(bus, PATH_SEC2, 0x03, 0x02)?;
    bus.delay_us(21);
    j.set(bus, PATH_SEC2, 0x03, 0x01)
}

/// The decimator muted and off, before the journal is restored.
pub fn quiet(bus: &mut impl Bus, j: &mut Journal) {
    j.blind(bus, PATH_CTL, 0x10, 0x10);
    j.blind(bus, PATH_CTL, 0x20, 0);
}
