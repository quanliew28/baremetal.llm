//! The mailbox to the always-on processor (AOSS), which is told that the DSP's
//! image is loaded. Words in its message memory, and its doorbell.

use crate::dsp::Hw;

const MAGIC: u32 = 0x00;
const MAGIC_VALUE: u32 = 0x4d41_494c;
const VERSION: u32 = 0x04;
const THEIR_LINK: u32 = 0x0c;
const THEIR_LINK_ACK: u32 = 0x10;
const THEIR_CHANNEL: u32 = 0x14;
const THEIR_CHANNEL_ACK: u32 = 0x18;
const OUR_LINK: u32 = 0x24;
const OUR_LINK_ACK: u32 = 0x28;
const OUR_CHANNEL: u32 = 0x2c;
const OUR_CHANNEL_ACK: u32 = 0x30;
const BOX_SIZE: u32 = 0x34;
const BOX: u32 = 0x38;
const UP: u32 = 0xffff;
const DOWN: u32 = 0xffff_0000;
/// Bytes of a message.
const MESSAGE: u32 = 64;
/// Bytes of the message memory (the device tree's).
const SIZE: u32 = 0x400;
const WAIT_MS: u64 = 1000;

fn wait(hw: &mut impl Hw, at: u32, value: u32) -> bool {
    let end = hw.now_ms() + WAIT_MS;
    // The count bounds a clock that stands.
    for _ in 0..WAIT_MS * 10 {
        if hw.aoss_read(at) == value {
            return true;
        }
        if hw.now_ms() > end {
            break;
        }
        hw.pause_us(100);
    }
    hw.aoss_read(at) == value
}

fn set(hw: &mut impl Hw, at: u32, value: u32) {
    hw.aoss_write(at, value);
    hw.ring_aop();
}

/// Where our message goes, with the link and both channels up.
fn open(hw: &mut impl Hw) -> Result<u32, &'static str> {
    if hw.aoss_read(MAGIC) != MAGIC_VALUE || hw.aoss_read(VERSION) != 1 {
        return Err("AOSS mailbox not recognised");
    }
    let (at, size) = (hw.aoss_read(BOX), hw.aoss_read(BOX_SIZE));
    if size < MESSAGE + 4 || at % 4 != 0 || !(0x3c..SIZE).contains(&at) || size > SIZE - at {
        return Err("AOSS mailbox has no room for a message");
    }
    if [
        OUR_LINK,
        OUR_LINK_ACK,
        OUR_CHANNEL,
        THEIR_CHANNEL,
        OUR_CHANNEL_ACK,
    ]
    .iter()
    .all(|&r| hw.aoss_read(r) == UP)
    {
        return Ok(at);
    }
    let their = hw.aoss_read(THEIR_LINK);
    hw.aoss_write(THEIR_LINK_ACK, their);
    set(hw, OUR_LINK, UP);
    if !wait(hw, OUR_LINK_ACK, UP) {
        set(hw, OUR_LINK, DOWN);
        return Err("AOSS does not acknowledge our link");
    }
    set(hw, OUR_CHANNEL, UP);
    if !wait(hw, THEIR_CHANNEL, UP) {
        set(hw, OUR_CHANNEL, DOWN);
        set(hw, OUR_LINK, DOWN);
        return Err("AOSS does not open its channel");
    }
    set(hw, THEIR_CHANNEL_ACK, UP);
    if !wait(hw, OUR_CHANNEL_ACK, UP) {
        set(hw, OUR_CHANNEL, DOWN);
        set(hw, OUR_LINK, DOWN);
        return Err("AOSS does not acknowledge our channel");
    }
    Ok(at)
}

/// Tells the always-on processor whether the DSP's image is loaded.
pub fn load_state(hw: &mut impl Hw, on: bool) -> Result<(), &'static str> {
    let text: &[u8] = if on {
        b"{class: image, res: load_state, name: adsp, val: on}"
    } else {
        b"{class: image, res: load_state, name: adsp, val: off}"
    };
    let at = open(hw)?;
    if hw.aoss_read(at) != 0 {
        return Err("AOSS mailbox still holds a message");
    }
    for i in 0..MESSAGE / 4 {
        let mut word = [0; 4];
        for (b, k) in word.iter_mut().zip(i as usize * 4..) {
            *b = text.get(k).copied().unwrap_or(0);
        }
        hw.aoss_write(at + 4 + 4 * i, u32::from_le_bytes(word));
    }
    set(hw, at, MESSAGE);
    if !wait(hw, at, 0) {
        hw.aoss_write(at, 0);
        return Err("AOSS does not take the message");
    }
    Ok(())
}
