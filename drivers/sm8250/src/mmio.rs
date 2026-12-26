//! Device registers by the plain load and store, `ldr w, [x]` and
//! `str w, [x]`.
//!
//! `read_volatile` leaves the form of the instruction to the compiler. In a
//! loop it may choose `ldr w, [x], #4`. The phone's hypervisor traps some
//! registers, those of the applications SMMU among them, and the processor
//! describes a trapped access to it only for forms without write-back (Arm
//! ARM, ESR_EL2.ISV). On 2026-12-25 such a load of an SMMU match register
//! never came back and held the core until the watchdog.

/// # Safety
/// `at` is a mapped, aligned device register whose reading is allowed now.
#[inline(always)]
pub unsafe fn read32(at: usize) -> u32 {
    // SAFETY: the caller's.
    #[cfg(not(target_arch = "aarch64"))]
    return unsafe { (at as *const u32).read_volatile() };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the caller's; one load without other effects on the program.
    unsafe {
        let value: u32;
        core::arch::asm!("ldr {v:w}, [{at}]", v = out(reg) value, at = in(reg) at,
            options(nostack, preserves_flags));
        value
    }
}

/// # Safety
/// As for [`read32`], and the driver owns the register.
#[inline(always)]
pub unsafe fn write32(at: usize, value: u32) {
    // SAFETY: the caller's.
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        (at as *mut u32).write_volatile(value)
    };
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the caller's; one store.
    unsafe {
        core::arch::asm!("str {v:w}, [{at}]", v = in(reg) value, at = in(reg) at,
            options(nostack, preserves_flags));
    }
}
