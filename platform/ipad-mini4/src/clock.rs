//! The CPU cluster's clock: seven steps that the chip switches by itself,
//! voltage included.

use crate::mmio;

/// Control register of the cluster (64 bits), as in m1n1's `cpufreq.c`.
const CONTROL: usize = 0x2_0222_0020;
const STEP_SHIFT: u32 = 22;
const STEP_MASK: u64 = 7 << STEP_SHIFT;
const APPLY: u64 = 1 << 25;
const BUSY: u64 = 1 << 31;
/// MHz of each step, from the device tree of this iPad. Step 0 is not used.
pub const MHZ: [u32; 8] = [0, 300, 396, 600, 840, 1128, 1392, 1512];

const fn with_step(control: u64, step: u32) -> u64 {
    control & !STEP_MASK | APPLY | (step as u64) << STEP_SHIFT
}

fn control() -> u64 {
    // SAFETY: the cluster's own register, powered while a core runs.
    unsafe { (CONTROL as *const u64).read_volatile() }
}

pub fn step() -> u32 {
    ((control() & STEP_MASK) >> STEP_SHIFT) as u32
}

/// Goes to `step` (1 to 7); false when it is none or the switch did not end.
pub fn set_step(step: u32) -> bool {
    if !(1..=7).contains(&step) {
        return false;
    }
    let settled = || control() & BUSY == 0;
    if !mmio::wait(1000, settled) {
        return false;
    }
    // SAFETY: the same register; the step is one of the seven that the chip
    // has, and its other bits stay.
    unsafe { (CONTROL as *mut u64).write_volatile(with_step(control(), step)) };
    mmio::wait(1000, settled)
}

/// MHz as this core runs now, from a chain of additions of one cycle each.
pub fn measure_mhz() -> u32 {
    const ROUNDS: u64 = 100_000;
    const LINKS: u64 = 20;
    let start = platform_qemu_virt::timer::counter_value();
    // SAFETY: arithmetic on two registers of its own.
    unsafe {
        core::arch::asm!(
            "2:",
            ".rept 20",
            "add {x}, {x}, #1",
            ".endr",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            x = inout(reg) 0u64 => _,
            n = inout(reg) ROUNDS => _,
            options(nomem, nostack)
        );
    }
    let ticks = platform_qemu_virt::timer::counter_value() - start;
    (ROUNDS * LINKS * 24 / ticks.max(1)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_changes_only_its_field() {
        assert_eq!(with_step(0, 7), 0x3C0_0000);
        assert_eq!(with_step(u64::MAX, 1), u64::MAX & !(6 << 22));
        assert_eq!(with_step(1 << 42 | 5 << 22, 6), 1 << 42 | 1 << 25 | 6 << 22);
    }
}
