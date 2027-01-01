//! ARM generic timer (virtual counter/timer) implementing `platform_api::Clock`
//! and a periodic tick interrupt used as the GICv3 proof of interrupt handling.

use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use platform_api::Clock;

use crate::gic;

static TIMER_INTID: AtomicU32 = AtomicU32::new(27);
static TIMER_INTERVAL: AtomicU64 = AtomicU64::new(0);
static TIMER_TICKS: AtomicU64 = AtomicU64::new(0);
static TIMER_FREQ_HZ: AtomicU64 = AtomicU64::new(0);

fn read_cntfrq() -> u64 {
    let value: u64;
    // SAFETY: CNTFRQ_EL0 is a read-only counter frequency register.
    unsafe {
        core::arch::asm!("mrs {}, cntfrq_el0", out(reg) value, options(nostack));
    }
    value
}

/// Reads the architected timer frequency (CNTFRQ_EL0) in Hz.
pub fn read_frequency() -> u64 {
    read_cntfrq()
}

/// Cached timer frequency captured by [`init`] (falls back to CNTFRQ_EL0 if
/// called before init).
pub fn cached_frequency() -> u64 {
    let cached = TIMER_FREQ_HZ.load(Ordering::Acquire);
    if cached != 0 {
        cached
    } else {
        read_frequency()
    }
}

/// Converts raw counter ticks to nanoseconds. Uses 64-bit arithmetic for
/// normal counter frequencies (<= 1 GHz) to stay cheap under emulation, with
/// a 128-bit fallback for extreme frequencies.
pub fn ticks_to_ns(ticks: u64, freq_hz: u64) -> u64 {
    let freq = freq_hz.max(1);
    let secs = ticks / freq;
    let rem = ticks % freq;
    let rem_ns = match rem.checked_mul(1_000_000_000) {
        Some(scaled) => scaled / freq,
        // 128-bit intermediate avoids overflow for decades of uptime.
        None => ((u128::from(ticks) * 1_000_000_000) / u128::from(freq)) as u64,
    };
    secs.saturating_mul(1_000_000_000).saturating_add(rem_ns)
}

/// Monotonic nanoseconds usable from any CPU (notably secondary workers,
/// which have no `GenericTimer` value).
pub fn now_ns() -> u64 {
    ticks_to_ns(read_cntvct(), cached_frequency())
}

fn read_cntvct() -> u64 {
    let value: u64;
    // SAFETY: reading CNTVCT_EL0 is the architected way to read the virtual
    // counter; it has no side effects.
    unsafe {
        core::arch::asm!("mrs {}, cntvct_el0", out(reg) value, options(nostack));
    }
    value
}

fn write_cntv_cval(value: u64) {
    // SAFETY: programming CNTV_CVAL_EL0 re-arms the virtual timer.
    unsafe {
        core::arch::asm!("msr cntv_cval_el0, {}", in(reg) value, options(nostack));
    }
}

fn write_cntv_ctl(value: u64) {
    // SAFETY: programming CNTV_CTL_EL0 enables/masks the virtual timer.
    unsafe {
        core::arch::asm!("msr cntv_ctl_el0, {}", in(reg) value, options(nostack));
    }
}

/// Monotonic clock backed by the architected virtual counter.
#[derive(Debug, Clone, Copy)]
pub struct GenericTimer {
    freq: u64,
}

impl GenericTimer {
    pub fn frequency_hz(&self) -> u64 {
        self.freq
    }
}

impl Clock for GenericTimer {
    fn now_ns(&self) -> u64 {
        ticks_to_ns(read_cntvct(), self.freq)
    }
}

/// Arms the virtual timer as a periodic interrupt (`period_hz`) routed to
/// `intid` (PPI from the device tree) and enables that PPI in the GIC.
pub fn init(intid: u32, period_hz: u64) -> GenericTimer {
    gic::enable_ppi(intid);
    start(intid, period_hz)
}

/// [`init`] without the GIC: for a board whose timer interrupt needs no
/// interrupt controller (Apple cores: it arrives as an FIQ).
pub fn start(intid: u32, period_hz: u64) -> GenericTimer {
    let freq = read_cntfrq();
    TIMER_FREQ_HZ.store(freq, Ordering::Release);
    let interval = (freq / period_hz.max(1)).max(1);
    TIMER_INTID.store(intid, Ordering::Release);
    TIMER_INTERVAL.store(interval, Ordering::Release);
    TIMER_TICKS.store(0, Ordering::Release);
    write_cntv_ctl(0);
    write_cntv_cval(read_cntvct().wrapping_add(interval));
    write_cntv_ctl(1); // ENABLE=1, IMASK=0
                       // SAFETY: ISB ensures the timer control write takes effect before return.
    unsafe { core::arch::asm!("isb", options(nostack)) };
    GenericTimer { freq }
}

/// PPI INTID used by the timer interrupt.
pub fn intid() -> u32 {
    TIMER_INTID.load(Ordering::Acquire)
}

/// Raw virtual counter value (CNTVCT_EL0); used for deadline spins/tests.
pub fn counter_value() -> u64 {
    read_cntvct()
}

/// Number of timer interrupts handled so far.
pub fn ticks() -> u64 {
    TIMER_TICKS.load(Ordering::Acquire)
}

/// Called from the IRQ handler after the GIC reports `intid`. Rearms the
/// compare value before the interrupt is deactivated so the level input drops.
pub fn on_interrupt() {
    let interval = TIMER_INTERVAL.load(Ordering::Acquire);
    let now = read_cntvct();
    write_cntv_cval(now.wrapping_add(interval));
    TIMER_TICKS.fetch_add(1, Ordering::Release);
}
