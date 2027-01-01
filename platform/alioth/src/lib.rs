//! Xiaomi POCO F3 (`alioth`, Snapdragon 870 / SM8250) board support.
//!
//! * stage 1 (`stage1`, default on the first RAM-only `fastboot boot`): record
//!   boot facts, verify the FDT at `x0`, paint an unmistakable test pattern to
//!   the ABL continuous-splash framebuffer `0x9c000000`, append the facts to
//!   the ramoops console at `0xb0000000`, then idle in a WFE loop. No GIC,
//!   timer interrupts, PSCI, secondaries, watchdog or other MMIO.
//! * stage 2 (opt-in, default OFF): full alioth bring-up behind a bootarg or
//!   compile-time switch.
//!
//! Generic MMU-adjacent pieces (FDT parser, heap, GICv3, architected timer,
//! PSCI, worker pool) are reused from `platform-qemu-virt`; the alioth memory
//! map, stage-1 path and screen console live in this crate.
//!
//! Nothing here has been validated on physical hardware. See
//! `docs/deployment.md`.
#![no_std]

pub mod adsp;
pub mod audio;
pub mod board;
pub mod boot;
pub mod camera;
pub mod cpufreq;
pub mod facts;
pub mod failsafe;
pub mod gpu;
pub mod memclk;
use sm8250::mmio;
pub mod mmu;
pub mod platform;
pub mod ramoops;
pub mod random;
pub use screen_console as screen;
pub mod spmi;
pub mod stage1;
pub mod stall;
pub mod touch;
pub mod uart;
pub mod ufs_dsu;
pub mod ufs_dump;
pub mod ufs_gpt;
pub mod ufs_state;
pub mod usb;
pub mod watchdog;
pub mod wifi;

pub use boot::boot;
pub use platform::{AliothConsole, AliothCpuTopology, KernelPlatform};

// Re-export the generic platform pieces under the same module names the
// kernel used to import from platform-qemu-virt.
pub use platform_qemu_virt::{cpu, fdt, gic, heap, memory, psci, timer, worker};

/// Maps a DTB CPU `reg`/MPIDR value to the 0..7 worker index used by the
/// kernel secondary stacks and worker masks. QEMU virt puts the core index in
/// Aff0 (`0..n`); alioth's DTB encodes cores 0..7 as `0x0, 0x100 .. 0x700`
/// (Aff1 incremented, Aff0 zero), so fall back to Aff1 when Aff0 is zero.
pub fn alioth_core_id(mpidr: u64) -> usize {
    let aff0 = (mpidr & 0xff) as usize;
    if aff0 != 0 || mpidr == 0 {
        aff0
    } else {
        ((mpidr >> 8) & 0xff) as usize
    }
}

pub use board::{
    framebuffer_format, framebuffer_info, framebuffer_nc_region, init, AliothBoard,
    CONT_SPLASH_BASE, CONT_SPLASH_SIZE, FB_HEIGHT, FB_STRIDE_BYTES, FB_WIDTH, GICD_BASE, GICR_BASE,
    RAM_BANK0_BASE, RAM_BANK0_SIZE, RAM_BANK1_BASE, RAM_BANK1_SIZE, TIMER_FREQ_HZ,
};
pub use ramoops::{
    RamoopsLog, HEADER_SIZE, MAGIC, RAMOOPS_BASE, RAMOOPS_CONSOLE_SIZE, RAMOOPS_SIZE,
};
pub use sm8250::epss::{EpssFreq, XO_HZ};
pub use sm8250::tsens::AliothCpuThermal;
pub use usb::read_byte;
pub use watchdog::{ApassWatchdog, WatchdogState, APSS_WDT_BASE};

/// Init error used by the alioth bring-up path.
#[derive(Clone, Copy, Debug)]
pub enum InitError {
    Fdt(fdt::FdtError),
    Mmu,
    NoGic,
    NoMemory,
    MemoryMapOverflow,
}

impl core::fmt::Display for InitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Fdt(e) => write!(f, "FDT: {e}"),
            Self::Mmu => f.write_str("alioth MMU setup failed"),
            Self::NoGic => f.write_str("no GICv3 node in DTB"),
            Self::NoMemory => f.write_str("no usable free RAM"),
            Self::MemoryMapOverflow => f.write_str("too many memory exclusions"),
        }
    }
}

use core::sync::atomic::{AtomicU64, Ordering};

static TICK_MAX: AtomicU64 = AtomicU64::new(0);
static TICK_TOTAL: AtomicU64 = AtomicU64::new(0);

/// `(longest, total)` time in the timer interrupt since the last call, in
/// microseconds.
pub fn take_tick_us() -> (u64, u64) {
    let us = |ticks: u64| ticks.saturating_mul(1_000_000) / board::TIMER_FREQ_HZ;
    (
        us(TICK_MAX.swap(0, Ordering::Relaxed)),
        us(TICK_TOTAL.swap(0, Ordering::Relaxed)),
    )
}

/// Single IRQ dispatch called by the kernel's IRQ stub (stage 2 only).
pub fn on_irq() {
    let intid = gic::acknowledge();
    if intid >= 1020 {
        return;
    }
    if intid == timer::intid() {
        let start = timer::counter_value();
        timer::on_interrupt();
        failsafe::on_tick();
        cpufreq::on_tick();
        // Poll the opt-in USB CDC-ACM console from the timer tick (try-lock).
        crate::usb::poll();
        // Opt-in touch sampling, last so that nothing above waits on it.
        crate::touch::on_tick();
        let ticks = timer::counter_value().wrapping_sub(start);
        TICK_MAX.fetch_max(ticks, Ordering::Relaxed);
        TICK_TOTAL.fetch_add(ticks, Ordering::Relaxed);
    }
    gic::end_interrupt(intid);
}
