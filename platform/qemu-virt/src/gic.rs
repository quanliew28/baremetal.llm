//! Minimal GICv3 driver: distributor, one redistributor (the boot core) and
//! the EL1 system-register CPU interface. Enough for SGIs/PPIs (the generic
//! timer PPI); SPIs are handled by the same distributor setup if enabled.

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::fdt::GicInfo;

const GICD_CTLR: usize = 0x0000;
const GICD_CTLR_RWP: u32 = 1 << 31;
const GICD_CTLR_DS: u32 = 1 << 6;
const GICD_CTLR_ARE_NS: u32 = 1 << 4;
const GICD_CTLR_ENABLE_G1A: u32 = 1 << 1;
const GICD_CTLR_ENABLE_G1: u32 = 1 << 0;

const GICR_WAKER: usize = 0x0014;
const GICR_WAKER_PROCESSOR_SLEEP: u32 = 1 << 1;
const GICR_WAKER_CHILDREN_ASLEEP: u32 = 1 << 2;
const GICR_SGI_BASE: usize = 0x1_0000;
const GICR_IGROUPR0: usize = 0x0080;
const GICR_ISENABLER0: usize = 0x0100;
const GICR_ICENABLER0: usize = 0x0180;
const GICR_IPRIORITYR0: usize = 0x0400;

const GICR_TYPER: usize = 0x0008;

static DIST_BASE: AtomicUsize = AtomicUsize::new(0);
static REDIST_BASE: AtomicUsize = AtomicUsize::new(0);

fn read32(addr: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        let value: u32;
        // SAFETY: `addr` is a GIC MMIO register address from the device tree,
        // mapped as Device-nGnRE. A plain load, as a hypervisor that traps the
        // GIC cannot complete one with write-back.
        unsafe {
            core::arch::asm!("ldr {v:w}, [{a}]", v = out(reg) value, a = in(reg) addr,
                options(nostack, preserves_flags));
        }
        value
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: as above.
    unsafe {
        (addr as *const u32).read_volatile()
    }
}

fn write32(addr: usize, value: u32) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as `read32`; writing a GIC MMIO register has the documented
    // side effect of configuring that register.
    unsafe {
        core::arch::asm!("str {v:w}, [{a}]", v = in(reg) value, a = in(reg) addr,
            options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: as above.
    unsafe {
        (addr as *mut u32).write_volatile(value)
    };
}

fn write8(addr: usize, value: u8) {
    // SAFETY: as above, byte-wide access is valid for IPRIORITYR bytes.
    unsafe { (addr as *mut u8).write_volatile(value) };
}

fn read64(addr: usize) -> u64 {
    // SAFETY: as `read32`, 64-bit GICR_TYPER register.
    unsafe { (addr as *const u64).read_volatile() }
}

fn dsb() {
    // SAFETY: DSB SY is a barrier with no memory operand requirements.
    unsafe { core::arch::asm!("dsb sy", options(nostack)) };
}

fn isb() {
    // SAFETY: ISB is a barrier with no memory operand requirements.
    unsafe { core::arch::asm!("isb", options(nostack)) };
}

fn wait_rwp(dist: usize) {
    let mut spins = 0u32;
    while read32(dist + GICD_CTLR) & GICD_CTLR_RWP != 0 {
        core::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins > 1_000_000 {
            break;
        }
    }
}

/// Initialises the distributor, wakes the boot core's redistributor and
/// enables the EL1 CPU interface for Group 1 non-secure interrupts.
pub fn init(info: GicInfo) {
    let dist = info.dist_base as usize;
    let redist = info.redist_base as usize;
    DIST_BASE.store(dist, Ordering::Release);
    REDIST_BASE.store(redist, Ordering::Release);

    // Distributor: affinity routing on, single security state if supported,
    // enable Group 1.
    let ctlr = GICD_CTLR_DS | GICD_CTLR_ARE_NS | GICD_CTLR_ENABLE_G1A | GICD_CTLR_ENABLE_G1;
    write32(dist + GICD_CTLR, ctlr);
    wait_rwp(dist);

    // Wake the redistributor of the boot core (redistributors are ordered by
    // affinity; core 0 is the first frame). Stride is 0x20000 or 0x40000 with
    // VLPIs; the boot core is always the first frame.
    let typer = read64(redist + GICR_TYPER);
    let _vlpis = (typer >> 1) & 1;
    let waker = redist + GICR_WAKER;
    let mut value = read32(waker);
    value &= !GICR_WAKER_PROCESSOR_SLEEP;
    write32(waker, value);
    let mut spins = 0u32;
    while read32(waker) & GICR_WAKER_CHILDREN_ASLEEP != 0 {
        core::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins > 1_000_000 {
            break;
        }
    }

    // All SGIs/PPIs belong to Group 1 non-secure.
    let sgi = redist + GICR_SGI_BASE;
    write32(sgi + GICR_IGROUPR0, u32::MAX);
    write32(sgi + GICR_ICENABLER0, u32::MAX);
    write32(sgi + GICR_ICENABLER0 + 4, u32::MAX);

    // CPU interface system registers (ICC_*).
    // ICC_SRE_EL1: S3_0_C12_C12_5
    let mut sre: u64 = 0;
    // SAFETY: accessing the GICv3 CPU interface system registers from EL1 is
    // required by the architecture; GICD_CTLR.ARE_NS is already enabled.
    unsafe {
        core::arch::asm!("mrs {}, s3_0_c12_c12_5", out(reg) sre, options(nostack));
        sre |= 1; // SRE: enable system register access
        core::arch::asm!("msr s3_0_c12_c12_5, {}", in(reg) sre, options(nostack));
        core::arch::asm!("isb", options(nostack));
    }

    // ICC_CTLR_EL1: S3_0_C12_C12_4 - EOImode=1 (priority drop then deactivate).
    let mut ctlr_el1: u64 = 0;
    // SAFETY: as above.
    unsafe {
        core::arch::asm!("mrs {}, s3_0_c12_c12_4", out(reg) ctlr_el1, options(nostack));
        ctlr_el1 |= 1 << 1;
        core::arch::asm!("msr s3_0_c12_c12_4, {}", in(reg) ctlr_el1, options(nostack));
    }

    // ICC_PMR_EL1: S3_0_C4_C6_0 - allow all priorities.
    // SAFETY: as above.
    unsafe {
        core::arch::asm!("msr s3_0_c4_c6_0, {}", in(reg) 0xffu64, options(nostack));
    }
    // ICC_IGRPEN1_EL1: S3_0_C12_C12_7 - enable Group 1 interrupts.
    // SAFETY: as above.
    unsafe {
        core::arch::asm!("msr s3_0_c12_c12_7, {}", in(reg) 1u64, options(nostack));
        core::arch::asm!("isb", options(nostack));
    }
    dsb();
    isb();
}

/// Enables a PPI (16..31) on the boot core's redistributor.
pub fn enable_ppi(intid: u32) {
    let redist = REDIST_BASE.load(Ordering::Acquire);
    if redist == 0 || !(16..32).contains(&intid) {
        return;
    }
    let sgi = redist + GICR_SGI_BASE;
    let priority_word = sgi + GICR_IPRIORITYR0 + ((intid as usize) & !3);
    // SAFETY: priority register word for the PPI lies in the mapped GICR
    // frame; byte-level access below is simpler and also valid.
    let _ = priority_word;
    write8(sgi + GICR_IPRIORITYR0 + intid as usize, 0x80);
    write32(sgi + GICR_ISENABLER0, 1 << intid);
    dsb();
    isb();
}

/// Reads the active interrupt ID from ICC_IAR1_EL1.
pub fn acknowledge() -> u32 {
    let value: u64;
    // SAFETY: reading ICC_IAR1_EL1 acknowledges the highest-priority pending
    // Group 1 interrupt as required inside the IRQ handler.
    unsafe {
        core::arch::asm!("mrs {}, s3_0_c12_c12_0", out(reg) value, options(nostack));
    }
    value as u32
}

/// EOIs and deactivates `intid` (EOImode=1).
pub fn end_interrupt(intid: u32) {
    let value = u64::from(intid);
    // SAFETY: writing the acked INTID to ICC_EOIR1_EL1/ICC_DIR_EL1 completes
    // the interrupt in the GIC CPU interface.
    unsafe {
        core::arch::asm!("msr s3_0_c12_c12_1, {}", in(reg) value, options(nostack));
        core::arch::asm!("msr s3_0_c12_c11_1, {}", in(reg) value, options(nostack));
        core::arch::asm!("isb", options(nostack));
    }
}
