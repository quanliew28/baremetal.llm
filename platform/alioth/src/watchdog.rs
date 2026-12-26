//! Qualcomm APSS watchdog (`qcom,msm-watchdog` at `0x17c1_0000`).
//!
//! Register offsets from the Phase 0 audit (`docs/hardware/boot-path.md`):
//! `RST 0x04`, `EN 0x08`, `STS 0x0c`, `BARK 0x10`, `BITE 0x14`.
//!
//! **Hardware safety:** reading `EN/STS/BARK/BITE` is harmless, but writing
//! `RST` (petting) or arming the watchdog without knowing the handoff state is
//! a hardware risk. The petting write path is therefore compiled **only** with
//! the explicit Cargo feature `wdt-pet`; by default `pet()` returns false and
//! never touches a WDT register. The board init records the read-only state in
//! the ramoops log and leaves the watchdog alone.

/// APSS watchdog register block on alioth (4 KiB, from live DTB/Phase 0).
pub const APSS_WDT_BASE: u64 = 0x17c1_0000;
#[cfg(feature = "wdt-pet")]
const REG_RST: usize = 0x04;
const REG_EN: usize = 0x08;
const REG_STS: usize = 0x0c;
const REG_BARK: usize = 0x10;
const REG_BITE: usize = 0x14;

/// Read-only snapshot of the watchdog registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchdogState {
    pub en_raw: u32,
    pub status_bits: u32,
    pub bark_ticks: u32,
    pub bite_ticks: u32,
}

impl WatchdogState {
    pub fn enabled(&self) -> bool {
        self.en_raw & 1 != 0
    }

    pub fn unmasked_interrupt_enabled(&self) -> bool {
        self.en_raw & 2 != 0
    }
}

/// APSS watchdog handle. Construction and state reads only perform MMIO reads.
#[derive(Debug, Clone, Copy)]
pub struct ApassWatchdog {
    base: usize,
}

fn read32(addr: usize) -> u32 {
    // SAFETY: `addr` is within the documented APSS WDT MMIO block (identity
    // mapped Device-nGnRE by the alioth board MMU); volatile 32-bit read is
    // required for MMIO and has no side effects on these status registers.
    unsafe { crate::mmio::read32(addr) }
}

#[cfg(feature = "wdt-pet")]
fn write32(addr: usize, value: u32) {
    // SAFETY: only called from `pet()` when the explicit `wdt-pet` build flag
    // is enabled; `addr` is the documented APSS WDT RST register. Callers of
    // board init accept the hardware risk of writing this register.
    unsafe { crate::mmio::write32(addr, value) };
}

impl ApassWatchdog {
    /// # Safety
    ///
    /// `base` must be the identity-mapped Device-nGnRE MMIO base of the APSS
    /// watchdog block (`APSS_WDT_BASE` on alioth) and must remain mapped and
    /// exclusively owned by this driver for its lifetime.
    pub const unsafe fn new(base: usize) -> Self {
        Self { base }
    }

    pub fn base(&self) -> usize {
        self.base
    }

    /// Reads `EN`, `STS`, `BARK`, `BITE` without writing any register.
    ///
    /// # Safety
    ///
    /// The handle must have been created by [`ApassWatchdog::new`] with a live
    /// identity-mapped watchdog MMIO window.
    pub unsafe fn state(&self) -> WatchdogState {
        WatchdogState {
            en_raw: read32(self.base + REG_EN),
            status_bits: read32(self.base + REG_STS),
            bark_ticks: read32(self.base + REG_BARK),
            bite_ticks: read32(self.base + REG_BITE),
        }
    }

    /// True only when the crate was built with the opt-in `wdt-pet` feature.
    pub const fn petting_compiled_in() -> bool {
        cfg!(feature = "wdt-pet")
    }

    /// Pets the watchdog (`WDT0_RST = 1`). Returns false without writing when
    /// the `wdt-pet` feature is not enabled.
    ///
    /// # Safety
    ///
    /// The handle must have been created by [`ApassWatchdog::new`] with a live
    /// identity-mapped watchdog MMIO window, and the caller must accept the
    /// hardware risk of petting a watchdog whose handoff state is unverified.
    pub unsafe fn pet(&self) -> bool {
        #[cfg(feature = "wdt-pet")]
        {
            write32(self.base + REG_RST, 1);
            true
        }
        #[cfg(not(feature = "wdt-pet"))]
        {
            false
        }
    }
}
