//! Unattended-test failsafe for alioth stage 2: every way a run can end
//! brings the phone back to a state the host can drive (Android/adb), with
//! no button presses.
//!
//! Opt-in by bootargs (all default OFF):
//!
//! * `bmllm.failsafe=reset` — panic and unexpected exceptions print their
//!   report, wait [`FATAL_GRACE_SECONDS`] (screen/serial stay readable), then
//!   PSCI SYSTEM_RESET instead of halting.
//! * `bmllm.deadline=<seconds>` — if the run has not reached the final hold
//!   ([`mark_done`]) within this many seconds of stage-2 start, the timer
//!   tick prints `FAILSAFE deadline` and resets (catches infinite loops that
//!   keep interrupts running).
//! * `bmllm.wdt=on` — arms the APSS hardware watchdog (bark 11 s, bite 13 s,
//!   32.768 kHz sleep clock) and pets it from the 100 Hz timer tick, so a
//!   hang with interrupts masked (or a dead timer) is reset by hardware.
//!
//! Register offsets (`RST 0x04`, `EN 0x08`, `BARK 0x10`, `BITE 0x14`) and the
//! block address come from [`crate::watchdog`] / the alioth DT
//! (`qcom,wdt@17c10000`).
//!
//! Defaults stay OFF on purpose (audit F16-04): arming the APSS watchdog by
//! default requires unverified WDT register writes at boot, and a default
//! reset-on-fatal would turn diagnostic panics into reboot loops and hide the
//! report from an interactive session. Unattended runs must pass
//! `bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=<s` (see
//! `docs/deployment.md`). If PSCI SYSTEM_RESET unexpectedly returns and the
//! watchdog was not armed, `system_reset_now` parks in `wfe`; there is no
//! safer fallback register write to attempt without an approved hardware
//! experiment.

use crate::stall::{RebootLine, Stall, Verdict, LONG_SECONDS};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use flight_recorder::{Kind, Service, EVENTS, RECORDER};
use platform_qemu_virt::psci::Psci;

use crate::watchdog::APSS_WDT_BASE;

static STALL: Stall = Stall::new();
// SAFETY: borrowed only in `watch_main_loop`, by the tick on core 0, which
// does not interrupt itself.
static mut REBOOT_LINE: RebootLine = RebootLine::new();

/// Asks the boot ROM to stay in the bootloader after the next reset.
pub(crate) fn restart_into_bootloader() {
    const IMEM_RESTART_REASON: usize = 0x146b_f65c;
    const REASON_BOOTLOADER: u32 = 0x7766_5500;
    // SAFETY: 0x146bf65c is the `qcom,msm-imem-restart_reason` cell of the
    // alioth DT (`qcom,msm-imem@146bf000` + 0x65c), in the default
    // Device-nGnRE map; one aligned 32-bit write consumed by the boot chain on
    // the next boot.
    unsafe { crate::mmio::write32(IMEM_RESTART_REASON, REASON_BOOTLOADER) };
    core::sync::atomic::fence(Ordering::SeqCst);
}

/// Seconds a fatal report stays up before the failsafe reset.
pub const FATAL_GRACE_SECONDS: u64 = 3;
const WDT_SLEEP_CLK_HZ: u32 = 32_768;
const WDT_BARK_SECONDS: u32 = 11;
const WDT_BITE_SECONDS: u32 = 13;
const WDT_RST: usize = 0x04;
const WDT_EN: usize = 0x08;
const WDT_BARK: usize = 0x10;
const WDT_BITE: usize = 0x14;

static RESET_ON_FATAL: AtomicBool = AtomicBool::new(false);
static WDT_ARMED: AtomicBool = AtomicBool::new(false);
static DONE: AtomicBool = AtomicBool::new(false);
static IN_RESET: AtomicBool = AtomicBool::new(false);
/// CNTVCT value after which the deadline fires; 0 = no deadline.
static DEADLINE: AtomicU64 = AtomicU64::new(0);
/// CNTVCT value at which a hung GPU ends the run; 0: none hung.
static HUNG_DEADLINE: AtomicU64 = AtomicU64::new(0);
/// A hung GPU this warm ends the run at once, as an unreadable one does.
const HUNG_STOP_MC: i32 = 65_000;
static PSCI_SET: AtomicBool = AtomicBool::new(false);
static mut PSCI: Option<Psci> = None;
/// The record was printed on the way down.
static DUMPED: AtomicBool = AtomicBool::new(false);
/// Counter ticks between two heartbeat lines (`bmllm.rec=<seconds>`), and
/// when the next is due. 0: none.
static HEARTBEAT: AtomicU64 = AtomicU64::new(0);
static HEARTBEAT_DUE: AtomicU64 = AtomicU64::new(0);
/// Events of the record printed on the way down; `report` prints all.
const DUMP_EVENTS: usize = 16;
/// Time for the last lines to leave over USB before a reset.
const DRAIN_TICKS: u64 = crate::board::TIMER_FREQ_HZ / 50;

/// The record's clock: the counter, in microseconds.
pub fn now_us() -> u64 {
    (u128::from(crate::timer::counter_value()) * 1_000_000
        / u128::from(crate::board::TIMER_FREQ_HZ)) as u64
}

fn core_id() -> u8 {
    // A host test cannot read the core's number.
    #[cfg(test)]
    return 0;
    #[cfg(not(test))]
    return crate::worker::caller() as u8;
}

/// Adds an event to the flight record. From any context.
pub fn note(kind: Kind, arg: u32) {
    RECORDER.record(now_us(), core_id(), kind, arg);
}

/// `service` was served now.
pub fn served(service: Service) {
    RECORDER.served(service, now_us());
}

/// The whole flight record to the console. Not for interrupt context.
pub fn report() {
    RECORDER.report(now_us(), core_id(), EVENTS, &mut |line| {
        crate::uart::print(format_args!("{line}\n"));
    });
}

/// Once, on the way to a reset or a halt: what led here. Never waits for a
/// console that is busy.
fn dump() {
    if DUMPED.swap(true, Ordering::AcqRel) {
        return;
    }
    RECORDER.report(now_us(), core_id(), DUMP_EVENTS, &mut |line| {
        crate::uart::try_print(format_args!("{line}\n"));
        crate::usb::poll();
    });
}

/// First thing in the panic and exception handlers: notes it, and from now on
/// no console waits without end.
pub fn entering_fatal(kind: Kind, arg: u32) {
    crate::usb::fatal();
    crate::audio::quiesce();
    note(kind, arg);
}

fn has(bootargs: Option<&str>, token: &str) -> bool {
    bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == token))
}

fn deadline_seconds(bootargs: Option<&str>) -> Option<u64> {
    bootargs?
        .split_whitespace()
        .find_map(|t| t.strip_prefix("bmllm.deadline="))
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
}

fn wdt_write(off: usize, value: u32) {
    // SAFETY: APSS_WDT_BASE + off (< 0x20) is the `qcom,msm-watchdog` block
    // from the alioth DT, inside the default Device-nGnRE map; aligned 32-bit
    // register write. Only reached when the boot asked for `bmllm.wdt=on`.
    unsafe { crate::mmio::write32(APSS_WDT_BASE as usize + off, value) }
}

/// Reads the failsafe bootargs; call once after PSCI and the timer are up
/// (before interrupts can call [`on_tick`] with a deadline set).
pub fn configure(bootargs: Option<&str>, psci: Psci, counter_hz: u64) {
    // SAFETY: single-threaded boot; written once before PSCI_SET publishes it.
    unsafe {
        *core::ptr::addr_of_mut!(PSCI) = Some(psci);
    }
    PSCI_SET.store(true, Ordering::Release);
    // The caches are on: the record can count.
    RECORDER.start();
    note(Kind::Boot, 0);
    crate::ramoops::last_boot(|line| {
        crate::uart::print(format_args!("BMLLM: LAST {line}\n"));
    });
    if let Some(seconds) = bootargs.and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.rec="))
            .and_then(|v| v.parse::<u64>().ok())
    }) {
        let every = seconds.saturating_mul(counter_hz);
        HEARTBEAT_DUE.store(
            crate::timer::counter_value().saturating_add(every),
            Ordering::Release,
        );
        HEARTBEAT.store(every, Ordering::Release);
    }

    let reset = has(bootargs, "bmllm.failsafe=reset");
    RESET_ON_FATAL.store(reset, Ordering::Release);

    let deadline = deadline_seconds(bootargs);
    if let Some(secs) = deadline {
        let now = crate::timer::counter_value();
        DEADLINE.store(
            now.saturating_add(secs.saturating_mul(counter_hz)),
            Ordering::Release,
        );
        RECORDER.set_deadline_us(Some(
            now_us().saturating_add(secs.saturating_mul(1_000_000)),
        ));
    }

    let stall = crate::stall::limit_seconds(bootargs);
    let long = stall.max(LONG_SECONDS);
    STALL.configure(
        stall.saturating_mul(counter_hz),
        if stall == 0 {
            0
        } else {
            long.saturating_mul(counter_hz)
        },
    );

    let wdt = has(bootargs, "bmllm.wdt=on");
    if wdt {
        wdt_write(WDT_EN, 0);
        wdt_write(WDT_RST, 1);
        wdt_write(WDT_BARK, WDT_BARK_SECONDS * WDT_SLEEP_CLK_HZ);
        wdt_write(WDT_BITE, WDT_BITE_SECONDS * WDT_SLEEP_CLK_HZ);
        wdt_write(WDT_EN, 1);
        wdt_write(WDT_RST, 1);
        WDT_ARMED.store(true, Ordering::Release);
        RECORDER.set_watchdog_armed();
    }
    crate::uart::print(format_args!(
        "BMLLM: failsafe reset_on_fatal={} deadline={}s stall={}s wdt={}\n",
        reset,
        deadline.unwrap_or(0),
        stall,
        if wdt {
            "armed (bite 13 s, pet 100 Hz)"
        } else {
            "off"
        }
    ));
}

/// The run reached its final hold: the deadline no longer applies (the
/// watchdog keeps being petted while the hold loop runs).
pub fn mark_done() {
    // Nothing turns from here on: what follows waits for a command.
    STALL.stop();
    DONE.store(true, Ordering::Release);
    RECORDER.set_deadline_us(None);
}

/// A GPU hung and nothing but a reset stops it: reset in `seconds`, or at the
/// first tick that finds it too warm, whatever the boot arguments say.
pub fn reset_after_hang(seconds: u64) {
    let hz = crate::timer::read_frequency().max(1);
    let at = crate::timer::counter_value().saturating_add(seconds.saturating_mul(hz));
    HUNG_DEADLINE.store(at.max(1), Ordering::Release);
}

/// Called from the 100 Hz timer interrupt.
pub fn on_tick() {
    watch_main_loop();
    if WDT_ARMED.load(Ordering::Acquire) && !IN_RESET.load(Ordering::Acquire) && !STALL.is_stalled()
    {
        wdt_write(WDT_RST, 1);
        served(Service::Watchdog);
    }
    served(Service::Tick);
    let every = HEARTBEAT.load(Ordering::Acquire);
    if every != 0 && crate::timer::counter_value() >= HEARTBEAT_DUE.load(Ordering::Acquire) {
        HEARTBEAT_DUE.fetch_add(every, Ordering::AcqRel);
        // From the tick, so that it comes while the main program stands still.
        RECORDER.heartbeat(now_us(), &mut |line| {
            crate::uart::try_print(format_args!("{line}\n"));
        });
    }
    let hung = HUNG_DEADLINE.load(Ordering::Acquire);
    if hung != 0
        && (crate::timer::counter_value() >= hung
            || crate::gpu::temperature().is_none_or(|t| t >= HUNG_STOP_MC))
        && !IN_RESET.swap(true, Ordering::AcqRel)
    {
        crate::uart::try_print(format_args!("BMLLM: FAILSAFE GPU hung; resetting\n"));
        note(Kind::GpuHung, 0);
        system_reset_now();
    }
    let deadline = DEADLINE.load(Ordering::Acquire);
    if deadline != 0
        && !DONE.load(Ordering::Acquire)
        && crate::timer::counter_value() >= deadline
        && !IN_RESET.swap(true, Ordering::AcqRel)
    {
        crate::uart::try_print(format_args!(
            "BMLLM: FAILSAFE deadline passed before the run finished; resetting\n"
        ));
        note(Kind::Deadline, 0);
        system_reset_now();
    }
}

/// The main loop turned; also from inside a step that goes on for long but is
/// seen to move.
pub fn turned() {
    STALL.turned(crate::timer::counter_value());
}

/// Marks work that may keep the loop from turning for longer, until dropped.
#[must_use = "dropping the mark ends the long step"]
pub struct LongStep(());

pub fn long_step() -> LongStep {
    STALL.long_begin(crate::timer::counter_value());
    LongStep(())
}

impl Drop for LongStep {
    fn drop(&mut self) {
        STALL.long_end(crate::timer::counter_value());
    }
}

/// Where the tick came in on this core, core 0.
fn interrupted() -> (u64, u64) {
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        let (pc, state): (u64, u64);
        // SAFETY: two reads without side effects. The tick takes no further
        // exception, so they still hold what the interrupt saved.
        unsafe {
            core::arch::asm!(
                "mrs {}, elr_el1",
                "mrs {}, spsr_el1",
                out(reg) pc,
                out(reg) state,
                options(nomem, nostack)
            )
        };
        (pc, state)
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    (0, 0)
}

/// From the tick: record a loop that stopped turning, and while it has, take a
/// serial `reboot` in its place. [`on_tick`] stops feeding the watchdog.
fn watch_main_loop() {
    let line = |line: core::fmt::Arguments<'_>| crate::uart::try_print(format_args!("{line}\n"));
    match STALL.check(crate::timer::counter_value()) {
        Verdict::Fine => return,
        Verdict::Back => {
            line(format_args!(
                "BMLLM: STALL over, the main loop turned again"
            ));
            return;
        }
        Verdict::Stalled(ticks) => {
            let (pc, state) = interrupted();
            let seconds = ticks / crate::timer::read_frequency().max(1);
            note(Kind::Stall, seconds as u32);
            // Nobody looks after them now. All three only pull reset lines.
            crate::audio::quiesce();
            crate::camera::quiesce();
            crate::wifi::quiesce();
            // Core 0's own place: the loop's only when the loop runs there.
            let main = crate::worker::caller();
            line(format_args!(
                "BMLLM: STALL main loop silent_s={seconds} main_core={main} core0_elr=0x{pc:x} core0_spsr=0x{state:x} wdt={}",
                u8::from(WDT_ARMED.load(Ordering::Acquire))
            ));
            // The record goes to the log, which is cleaned from the cache as
            // it is written, so it lasts through the reset.
            RECORDER.report(now_us(), core_id(), DUMP_EVENTS, &mut |l| line(l));
        }
        Verdict::Still => {}
    }
    // SAFETY: only the tick, on core 0 with interrupts masked, comes here.
    let serial = unsafe { &mut *core::ptr::addr_of_mut!(REBOOT_LINE) };
    for _ in 0..64 {
        let Some(byte) = crate::usb::try_read_byte() else {
            break;
        };
        if let Some(bootloader) = serial.push(byte) {
            if bootloader {
                restart_into_bootloader();
            }
            system_reset_now();
        }
    }
}

/// Fatal path (panic / unexpected exception). Returns only when the
/// failsafe is off, so the caller halts as before.
pub fn on_fatal() {
    crate::camera::quiesce();
    crate::wifi::quiesce();
    crate::adsp::quiesce();
    dump();
    if !RESET_ON_FATAL.load(Ordering::Acquire) || !PSCI_SET.load(Ordering::Acquire) {
        return;
    }
    if IN_RESET.swap(true, Ordering::AcqRel) {
        system_reset_now();
    }
    crate::uart::try_print(format_args!(
        "BMLLM: FAILSAFE fatal error; PSCI SYSTEM_RESET in {} s\n",
        FATAL_GRACE_SECONDS
    ));
    let hz = crate::timer::read_frequency().max(1);
    let start = crate::timer::counter_value();
    while crate::timer::counter_value().wrapping_sub(start) < FATAL_GRACE_SECONDS * hz {
        if WDT_ARMED.load(Ordering::Acquire) {
            wdt_write(WDT_RST, 1);
        }
        crate::usb::poll();
        core::hint::spin_loop();
    }
    system_reset_now();
}

/// PSCI SYSTEM_RESET; if it returns, park and let the watchdog (if armed)
/// bite.
pub fn system_reset_now() -> ! {
    crate::audio::quiesce();
    crate::camera::quiesce();
    crate::wifi::quiesce();
    crate::adsp::quiesce();
    IN_RESET.store(true, Ordering::Release);
    note(Kind::Reset, 0);
    dump();
    let start = crate::timer::counter_value();
    while crate::timer::counter_value().wrapping_sub(start) < DRAIN_TICKS {
        crate::usb::poll();
    }
    if PSCI_SET.load(Ordering::Acquire) {
        // SAFETY: PSCI was written once in `configure` before PSCI_SET was
        // published with Release; it is never written again.
        if let Some(psci) = unsafe { *core::ptr::addr_of!(PSCI) } {
            let _ = psci.system_reset();
        }
    }
    loop {
        // SAFETY: WFE only waits for an event.
        unsafe { core::arch::asm!("wfe", options(nomem, nostack)) };
    }
}
