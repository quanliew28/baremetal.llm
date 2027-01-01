//! The chip's watchdog: resets the iPad, which then starts iPadOS as usual,
//! when the timer tick has not come for [`LIMIT_S`]. Also the way to restart.

use crate::mmio;
use core::sync::atomic::{AtomicBool, Ordering};

const BASE: usize = 0x2_0E02_7000;
const COUNT: usize = BASE + 0x10;
const ALARM: usize = BASE + 0x14;
const CONTROL: usize = BASE + 0x1C;
const RESET_ON_ALARM: u32 = 4;
const HZ: u32 = 24_000_000;
/// Long enough to read an error on the screen.
pub const LIMIT_S: u32 = 120;

static ON: AtomicBool = AtomicBool::new(false);

fn arm(ticks: u32) {
    // SAFETY: the watchdog of this chip, always powered; these three registers
    // only say when it resets the iPad.
    unsafe {
        mmio::write(CONTROL, 0);
        mmio::write(COUNT, 0);
        mmio::write(ALARM, ticks);
        mmio::write(CONTROL, RESET_ON_ALARM);
    }
}

pub fn start() {
    arm(LIMIT_S * HZ);
    ON.store(true, Ordering::Release);
}

pub fn feed() {
    if ON.load(Ordering::Acquire) {
        // SAFETY: as in `arm`; the count goes back to zero.
        unsafe { mmio::write(COUNT, 0) };
    }
}

pub fn restart() -> ! {
    ON.store(false, Ordering::Release);
    arm(HZ / 100);
    loop {
        core::hint::spin_loop();
    }
}
