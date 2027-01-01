//! The serial port: console output kept from the start of the boot, typed
//! input, and files from the host ([`crate::loader`]).

pub mod dwc2;
mod hw;
#[cfg(test)]
mod tests;

use crate::loader::{Loader, Request};
use crate::{mmio, storage::Room};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use dwc2::{Counts, Dwc2};
use hw::Hardware;
use usb_acm::gate::TxGate;
use usb_acm::link::OutLog;
use usb_acm::{ByteRing, Descriptors, Inbox, TEST_PID, TEST_VID};

const LOG: usize = 64 * 1024;
static mut LOG_MEMORY: [u8; LOG] = [0; LOG];

struct Port {
    controller: Option<Dwc2<Hardware>>,
    log: OutLog<'static>,
    gate: TxGate,
    typed: ByteRing<4096>,
    /// Where typed bytes go instead, for a program that reads many.
    inbox: Option<Inbox<'static>>,
    loader: Loader<Room>,
}

impl Port {
    fn poll(&mut self) {
        let (typed, inbox, loader) = (&mut self.typed, &mut self.inbox, &mut self.loader);
        if let Some(controller) = &mut self.controller {
            controller.poll(&mut self.log, &mut |bytes| {
                loader.feed(bytes, &mut |byte| match inbox {
                    Some(inbox) => {
                        inbox.push(byte);
                    }
                    None => {
                        typed.push_drop_newest(byte);
                    }
                });
            });
        }
    }
}

static mut PORT: Option<Port> = None;
fn port_ptr() -> *mut Option<Port> {
    &raw mut PORT
}

static BUSY: AtomicBool = AtomicBool::new(false);
/// Counts how often the port became free again.
static TURNS: AtomicU32 = AtomicU32::new(0);

/// Finds a port that its user never gives back: nothing would answer the host
/// any more, while the tick keeps the watchdog quiet.
#[derive(Debug, Default)]
struct Jam {
    turns: AtomicU32,
    ticks: AtomicU32,
}

/// Five seconds of ticks; no use of the port takes a tenth of one.
const JAM_TICKS: u32 = 500;

impl Jam {
    /// For a tick that found the port in use; true at each [`JAM_TICKS`]
    /// without a change.
    fn is_jammed(&self, turns: u32) -> bool {
        let ticks = if self.turns.swap(turns, Ordering::Relaxed) == turns {
            self.ticks.load(Ordering::Relaxed).wrapping_add(1)
        } else {
            0
        };
        self.ticks.store(ticks, Ordering::Relaxed);
        ticks != 0 && ticks.is_multiple_of(JAM_TICKS)
    }
}

/// What the tick found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    Nothing,
    /// The host wants the program to be left. The port is free.
    Call,
    /// Somebody keeps the port and does not go on.
    Jammed,
}

/// Runs `f` on the port unless it is in use: by the code this interrupt broke
/// into, or by the other core.
fn try_port<R>(f: impl FnOnce(&mut Port) -> R) -> Option<R> {
    if BUSY.swap(true, Ordering::Acquire) {
        return None;
    }
    // SAFETY: BUSY was free, so this is the only reference to PORT until it is
    // free again.
    let result = unsafe { (*port_ptr()).as_mut() }.map(f);
    TURNS.fetch_add(1, Ordering::Relaxed);
    BUSY.store(false, Ordering::Release);
    result
}

/// [`try_port`] that waits for the other core, but not for ever.
fn port<R>(f: impl FnOnce(&mut Port) -> R) -> Option<R> {
    mmio::wait(100_000, || !BUSY.load(Ordering::Relaxed));
    try_port(f)
}

/// Starts to keep the console's text. Call once, with the MMU on.
pub fn keep_log() {
    let start = &raw mut LOG_MEMORY;
    // SAFETY: called once, before anything else names LOG_MEMORY.
    let memory: &'static mut [u8] = unsafe { &mut *start };
    let port = Port {
        controller: None,
        log: OutLog::new(memory, 0),
        gate: TxGate::new(),
        typed: ByteRing::new(),
        inbox: None,
        loader: Loader::new(),
    };
    // SAFETY: called once, before the tick and the second core can reach PORT.
    unsafe { *port_ptr() = Some(port) };
}

/// Starts the controller.
pub fn start() {
    // SAFETY: called once by `boot`, after the MMU map with the device window.
    let (hardware, phy) = unsafe { Hardware::new() };
    crate::uart::print(format_args!(
        "BMLLM: usb phy cfg={:08x} {:08x} powered={}\n",
        phy.config[0], phy.config[1], phy.powered
    ));
    if !phy.powered {
        return;
    }
    let names = Descriptors::new(
        TEST_VID,
        TEST_PID,
        0x0100,
        "baremetal.llm",
        "baremetal.llm iPad mini 4",
        "BMLLM-IPAD",
    )
    .with_bulk_in(0x80 | dwc2::BULK_IN as u8)
    .with_power(crate::charge::HOST_MA);
    let mut controller = Dwc2::new(hardware, names);
    match controller.start() {
        Ok(()) => {
            port(|p| p.controller = Some(controller));
            crate::uart::print(format_args!("BMLLM: usb serial port started\n"));
        }
        Err(dwc2::NoController(id)) => crate::uart::print(format_args!(
            "BMLLM: usb FAIL: no controller, id={id:08x}\n"
        )),
    }
}

/// Leaves the bus for good.
pub fn stop() {
    port(|p| {
        if let Some(mut controller) = p.controller.take() {
            controller.stop();
        }
    });
}

/// For the tick alone.
pub fn poll() -> Found {
    static JAM: Jam = Jam {
        turns: AtomicU32::new(0),
        ticks: AtomicU32::new(0),
    };
    let called = try_port(|p| {
        p.poll();
        p.loader.rescue()
    });
    match called {
        Some(true) => Found::Call,
        Some(false) => Found::Nothing,
        None if JAM.is_jammed(TURNS.load(Ordering::Relaxed)) => Found::Jammed,
        None => Found::Nothing,
    }
}

/// Frees the port from a program that will not go on, and drops the file it
/// was waiting for.
pub fn take_over() {
    BUSY.store(false, Ordering::Release);
    drop(take_file());
}

pub fn read_byte() -> Option<u8> {
    try_port(|p| {
        p.poll();
        p.typed.pop()
    })
    .flatten()
}

/// From now on [`read`] gets the typed bytes, up to `room` at a time.
pub fn open_inbox(room: usize) {
    let memory = alloc::vec![0; room].leak();
    port(|p| p.inbox = Some(Inbox::new(memory)));
}

/// Bytes for the inbox that arrived so far.
pub fn read(out: &mut [u8]) -> usize {
    try_port(|p| {
        p.poll();
        p.inbox.as_mut().map_or(0, |i| i.take(out))
    })
    .unwrap_or(0)
}

/// Writes bytes as fast as the host takes them. 0x1E is not for programs.
pub fn write_bytes(bytes: &[u8]) {
    // A second program at the port gets no more than this kept for it.
    bytes
        .chunks(usb_acm::link::LIVE_BYTES / 2)
        .for_each(write_part);
}

pub fn write_str(text: &str) {
    write_part(text.as_bytes());
}

fn write_part(bytes: &[u8]) {
    let wait = port(|p| {
        let open = p.controller.as_ref().is_some_and(Dwc2::is_open);
        open && p.gate.should_wait(p.log.free(), bytes.len())
    });
    if wait == Some(true) {
        let made_room = mmio::wait(50_000, || {
            port(|p| {
                p.poll();
                p.log.free() >= bytes.len()
            }) == Some(true)
        });
        if !made_room {
            port(|p| p.gate.gave_up());
        }
    }
    port(|p| {
        p.log.push(bytes);
        p.poll();
    });
}

/// Gives the host `us` to take the rest of the text.
pub fn drain(us: u64) {
    mmio::wait(us, || {
        port(|p| {
            p.poll();
            p.log.is_idle()
        }) != Some(false)
    });
}

/// Whether a host has agreed to what the port asked for and is still there;
/// `None` while the port is in use.
pub fn has_host() -> Option<bool> {
    try_port(|p| p.controller.as_mut().is_some_and(Dwc2::has_host))
}

/// Prints what a restart of the port found.
pub fn tell_failure() {
    let report = try_port(|p| p.controller.as_mut()?.failure.take()).flatten();
    if let Some(report) = report {
        crate::uart::print(format_args!(
            "BMLLM: usb FAIL ticks={} {}\n",
            crate::timer::ticks(),
            report.text()
        ));
    }
}

pub fn counts() -> Counts {
    port(|p| p.controller.as_ref().map(|c| c.counts))
        .flatten()
        .unwrap_or_default()
}

/// The host's request, handed out once. `args` gets the text after its first
/// word.
pub fn take_request(args: &mut dyn FnMut(&str)) -> Option<Request> {
    try_port(|p| {
        let request = p.loader.request()?;
        args(p.loader.line());
        p.loader.answered();
        Some(request)
    })
    .flatten()
}

pub fn receive(room: Room) {
    port(|p| p.loader.receive(room));
}

/// Bytes still to come of the file under way.
pub fn left() -> Option<usize> {
    port(|p| {
        p.poll();
        p.loader.left()
    })
    .flatten()
}

pub fn take_file() -> Option<Room> {
    port(|p| p.loader.take()).flatten()
}
