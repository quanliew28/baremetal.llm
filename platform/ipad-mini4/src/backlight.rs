//! The light behind the screen: a level from 0 to 2047 that the display block
//! sends to the driver chip on a wire of its own.

use crate::mmio;
use core::sync::atomic::{AtomicU32, Ordering};

const SEND: usize = 0x2_0E20_0010;
const COMMAND: usize = SEND + 4;
const SET_LEVEL: u32 = 0xA << 28;
const LEVEL: u32 = 0x7FF;
/// One start bit and how the message is laid out, as the loader has it.
const GO: u32 = 0x71;
/// For a kernel that was started while the screen was dark.
const USUAL: u32 = 1609;

/// What the loader chose.
static FULL: AtomicU32 = AtomicU32::new(0);

fn full() -> u32 {
    let known = FULL.load(Ordering::Relaxed);
    if known != 0 {
        return known;
    }
    // SAFETY: a register of a block that the loader left on.
    let now = unsafe { mmio::read(COMMAND) } & LEVEL;
    let full = if now < USUAL / 2 { USUAL } else { now };
    FULL.store(full, Ordering::Relaxed);
    full
}

/// Sets the light to so many percent of the loader's level.
pub fn set(percent: u32) {
    let level = full() * percent.min(100) / 100;
    // SAFETY: the level command that this block documents, with a level that is
    // at most the loader's.
    unsafe {
        mmio::write(COMMAND, SET_LEVEL | level);
        mmio::write(SEND, GO);
    }
}
