//! Registers and short waits.

use platform_qemu_virt::timer;

/// # Safety
/// `address` must be a readable, 4-byte aligned register of a powered block.
pub unsafe fn read(address: usize) -> u32 {
    // SAFETY: the caller's promise.
    unsafe { (address as *const u32).read_volatile() }
}

/// # Safety
/// `address` must be a writable, 4-byte aligned register of a powered block,
/// and `value` one that it may take now.
pub unsafe fn write(address: usize, value: u32) {
    // SAFETY: the caller's promise.
    unsafe { (address as *mut u32).write_volatile(value) }
}

/// Microseconds since the counter started.
pub fn now_us() -> u64 {
    // 24 MHz on every Apple chip of this kind.
    timer::counter_value() / 24
}

pub fn delay_us(us: u64) {
    let start = now_us();
    while now_us() - start < us {
        core::hint::spin_loop();
    }
}

/// Waits until `ready` says yes; false after `us`.
pub fn wait(us: u64, mut ready: impl FnMut() -> bool) -> bool {
    let start = now_us();
    loop {
        if ready() {
            return true;
        }
        if now_us() - start > us {
            return false;
        }
        core::hint::spin_loop();
    }
}
