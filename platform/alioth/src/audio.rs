//! The hardware side of the microphone and loudspeaker: the registers
//! `phone-audio` names and no others, the timer, the mark on the screen, and
//! the amplifiers' reset for a panic.

use core::sync::atomic::{AtomicBool, Ordering};

use phone_audio::pins::{tlmm, AMP_RESET, CODEC_RESET, I2C_SCL, I2C_SDA};
use phone_audio::Bus;

static SPEAKER_TOUCHED: AtomicBool = AtomicBool::new(false);

/// Rows at the top of the screen that are red while sound is on.
const MARK_ROWS: usize = 24;
const RED: u32 = 0x00ff_0000;

/// `(first, bytes)` of the blocks of the LPASS.
const BLOCKS: [(u32, u32); 5] = [
    (0x0322_0000, 0x1000), // TX macro
    (0x0323_0000, 0x2000), // TX SoundWire master
    (0x0337_0000, 0x1000), // VA macro
    (0x033c_0000, 0x3000), // LPASS pins 0..=2
    (0x0355_a000, 4),      // their slew rates
];

fn allowed(at: u32) -> bool {
    at.is_multiple_of(4)
        && (BLOCKS
            .iter()
            .any(|&(from, len)| at.wrapping_sub(from) < len)
            || [CODEC_RESET, AMP_RESET, I2C_SDA, I2C_SCL, 133, 135, 137]
                .iter()
                .any(|&pin| at.wrapping_sub(tlmm(pin)) < 8))
}

/// The registers. Refused addresses read as zero and ignore writes.
#[derive(Debug)]
pub struct Registers(());

impl Registers {
    /// Call from the main core, one at a time. The LPASS blocks may only be
    /// touched once the audio DSP has granted their votes and clocks, which
    /// `phone-audio` sees to.
    pub fn take() -> Self {
        Self(())
    }

    /// As [`Registers::take`], for a step that drives the amplifiers: from
    /// here on [`quiesce`] acts.
    pub fn with_speaker() -> Self {
        SPEAKER_TOUCHED.store(true, Ordering::Release);
        Self(())
    }
}

impl Bus for Registers {
    fn read(&mut self, at: u32) -> u32 {
        if !allowed(at) {
            return 0;
        }
        // SAFETY: an aligned register of a listed block, in the identity-mapped
        // device memory of the SM8250 (`mmu.rs` maps the low 10 GiB so).
        unsafe { crate::mmio::read32(at as usize) }
    }

    fn write(&mut self, at: u32, value: u32) {
        if allowed(at) {
            // SAFETY: as for `read`; only this driver writes these registers.
            unsafe { crate::mmio::write32(at as usize, value) }
        }
    }

    fn delay_us(&mut self, us: u32) {
        let end = self.now_us() + u64::from(us);
        while self.now_us() < end {
            core::hint::spin_loop();
        }
    }

    fn now_us(&mut self) -> u64 {
        crate::timer::now_ns() / 1_000
    }
}

/// Mutes the amplifiers by holding their reset, if a step ever drove them.
/// For the panic handler and before a restart: it waits for nothing.
pub fn quiesce() {
    if SPEAKER_TOUCHED.load(Ordering::Acquire) {
        phone_audio::speaker::quiesce(&mut Registers(()));
    }
}

/// The red bar: the microphone or the loudspeaker is on.
pub fn mark(on: bool) {
    let pixels = crate::board::FB_STRIDE_BYTES as usize / 4 * MARK_ROWS;
    let first = crate::board::CONT_SPLASH_BASE as usize as *mut u32;
    let colour = if on { RED } else { 0 };
    for n in 0..pixels {
        // SAFETY: inside the framebuffer, which is mapped and at least
        // `MARK_ROWS` strides long.
        unsafe { first.add(n).write_volatile(colour) }
    }
}
