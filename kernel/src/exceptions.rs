//! Exception vectors' Rust side, panic handler and alloc failure path.

use core::panic::PanicInfo;

/// Register/state snapshot pushed by the vector stubs in `main.rs`.
#[repr(C)]
#[derive(Debug)]
pub struct TrapFrame {
    pub x: [u64; 31],
    pub sp: u64,
    pub elr: u64,
    pub spsr: u64,
    pub esr: u64,
    pub far: u64,
}

fn halt() -> ! {
    // alioth: with `bmllm.failsafe=reset` this resets the phone instead.
    #[cfg(feature = "alioth")]
    platform_alioth::failsafe::on_fatal();
    // The iPad goes on taking what the host sends, such as a better kernel.
    #[cfg(feature = "ipad-mini4")]
    crate::board::rescue();
    #[cfg(not(feature = "ipad-mini4"))]
    loop {
        // SAFETY: waiting for interrupt with interrupts masked parks the core.
        unsafe { core::arch::asm!("wfi", options(nomem, nostack)) };
    }
}

/// Called from all unexpected synchronous/FIQ/SError vectors.
#[no_mangle]
pub extern "C" fn unexpected_exception(frame: *const TrapFrame) -> ! {
    // SAFETY: the assembly vector stub passes a pointer to a TrapFrame it
    // just constructed on the current stack; it is valid for this call.
    let f = unsafe { &*frame };
    #[cfg(feature = "alioth")]
    platform_alioth::failsafe::entering_fatal(flight_recorder::Kind::Exception, f.esr as u32);
    println!(
        "BMLLM: EXCEPTION esr=0x{:08x} elr=0x{:016x} far=0x{:016x} spsr=0x{:08x}",
        f.esr, f.elr, f.far, f.spsr
    );
    println!("BMLLM: EXCEPTION sp=0x{:016x}", f.sp);
    for i in 0..31 {
        if i % 4 == 0 {
            print!("BMLLM: EXCEPTION");
        }
        print!(" x{}=0x{:016x}", i, f.x[i]);
        if i % 4 == 3 || i == 30 {
            println!();
        }
    }
    halt()
}

/// Called from the IRQ vector stub (all caller-saved GPR/FP registers are saved).
#[no_mangle]
pub extern "C" fn irq_handler() {
    crate::board::on_irq();
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    // The line only: a message may hold text of a file or a conversation.
    #[cfg(feature = "alioth")]
    platform_alioth::failsafe::entering_fatal(
        flight_recorder::Kind::Panic,
        info.location().map_or(0, |l| l.line()),
    );
    match info.location() {
        Some(loc) => {
            print!(
                "BMLLM: PANIC at {}:{}:{}: ",
                loc.file(),
                loc.line(),
                loc.column()
            );
        }
        None => print!("BMLLM: PANIC: "),
    }
    println!("{}", info.message());
    crate::stack_guard::report();
    halt()
}
