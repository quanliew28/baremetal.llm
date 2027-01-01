//! What the kernel did last, in a fixed size: a ring of events, a few gauges
//! and the longest time between services. For interrupt and panic paths too:
//! no allocation, no lock, only atomics. It holds numbers only, so no file
//! name, chat text or code can get into it.
//!
//! The caller gives the time (microseconds since the counter started) and the
//! core, so that this is testable on a host. It lives in ordinary RAM and is
//! lost with a reset: what is to be kept has to be printed.

#![no_std]
#![forbid(unsafe_code)]

use core::fmt::Arguments;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// Events kept.
pub const EVENTS: usize = 64;
/// No line of a report is longer: the interrupt's printer cuts at 160.
pub const LINE_MAX: usize = 150;
/// A value nobody has set.
const NONE: u64 = u64::MAX;

macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($item:ident = $text:literal,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(u8)]
        pub enum $name { $($item,)* }

        impl $name {
            const ALL: &'static [Self] = &[$(Self::$item,)*];

            pub const fn name(self) -> &'static str {
                match self { $(Self::$item => $text,)* }
            }

            #[allow(dead_code)]
            fn from_code(code: u64) -> Option<Self> {
                Self::ALL.get(usize::try_from(code).ok()?).copied()
            }
        }
    };
}

named! {
    /// What happened. The argument is a number that depends on the kind.
    Kind {
        None = "-",
        Boot = "boot",
        UsbReset = "usb-reset",
        UsbDisconnect = "usb-disconnect",
        UsbConnect = "usb-connect",
        UsbConfigured = "usb-configured",
        UsbDetach = "usb-detach",
        UsbAttach = "usb-attach",
        UsbLink = "usb-link",
        UsbCommandFail = "usb-cmd-fail",
        UsbBusError = "usb-bus-error",
        UsbOverflow = "usb-event-overflow",
        UsbRepair = "usb-repair",
        DiskGiven = "disk-given",
        DiskTaken = "disk-taken",
        Model = "model-state",
        Panic = "panic",
        Exception = "exception",
        Deadline = "deadline",
        GpuHung = "gpu-hung",
        Stall = "main-stall",
        Heat = "heat",
        Reset = "reset",
    }
}

named! {
    /// What has to be served again and again.
    Service {
        Usb = "usb",
        Tick = "tick",
        Watchdog = "wdt",
        MainLoop = "main",
        Display = "display",
        Thermal = "thermal",
    }
}

named! {
    /// What the model is doing.
    ModelState {
        Unknown = "-",
        Idle = "idle",
        Loading = "loading",
        Generating = "generating",
    }
}

const SERVICES: usize = Service::ALL.len();

struct Slot {
    /// Sequence plus one above bit 15, then kind and core. Zero is empty.
    /// NONE reserves this slot for a writer and cannot encode a u32 sequence.
    meta: AtomicU64,
    /// Milliseconds in the upper half, the argument below.
    data: AtomicU64,
}

/// One event read back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub at_ms: u32,
    pub core: u8,
    pub kind: Kind,
    pub arg: u32,
}

pub struct Recorder {
    idle_waits: AtomicU64,
    idle_us: AtomicU64,
    on: AtomicBool,
    head: AtomicU32,
    slots: [Slot; EVENTS],
    last: [AtomicU64; SERVICES],
    longest: [AtomicU64; SERVICES],
    /// Counter time of the boot deadline, `NONE` without one.
    deadline_us: AtomicU64,
    watchdog_armed: AtomicBool,
    temp_max_mc: AtomicU64,
    heap_used: AtomicU64,
    heap_high: AtomicU64,
    heap_largest: AtomicU64,
    usb_configured: AtomicBool,
    usb_link: AtomicU32,
    usb_endpoints: AtomicU32,
    usb_out: AtomicU64,
    usb_in: AtomicU64,
    model: AtomicU32,
    error: AtomicU64,
}

impl core::fmt::Debug for Recorder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Recorder").finish_non_exhaustive()
    }
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new()
    }
}

/// The kernel's one.
pub static RECORDER: Recorder = Recorder::new();

fn ms(us: u64) -> u32 {
    (us / 1000).min(u64::from(u32::MAX)) as u32
}

impl Recorder {
    pub const fn new() -> Self {
        Self {
            idle_waits: AtomicU64::new(0),
            idle_us: AtomicU64::new(0),
            on: AtomicBool::new(false),
            head: AtomicU32::new(0),
            slots: [const {
                Slot {
                    meta: AtomicU64::new(0),
                    data: AtomicU64::new(0),
                }
            }; EVENTS],
            last: [const { AtomicU64::new(0) }; SERVICES],
            longest: [const { AtomicU64::new(0) }; SERVICES],
            deadline_us: AtomicU64::new(NONE),
            watchdog_armed: AtomicBool::new(false),
            temp_max_mc: AtomicU64::new(0),
            heap_used: AtomicU64::new(0),
            heap_high: AtomicU64::new(0),
            heap_largest: AtomicU64::new(0),
            usb_configured: AtomicBool::new(false),
            usb_link: AtomicU32::new(u32::MAX),
            usb_endpoints: AtomicU32::new(0),
            usb_out: AtomicU64::new(0),
            usb_in: AtomicU64::new(0),
            model: AtomicU32::new(0),
            error: AtomicU64::new(0),
        }
    }

    /// Nothing is recorded before this: atomic additions need the caches on.
    pub fn start(&self) {
        self.on.store(true, Release);
    }

    fn is_on(&self) -> bool {
        self.on.load(Acquire)
    }

    pub fn record(&self, now_us: u64, core: u8, kind: Kind, arg: u32) {
        if !self.is_on() {
            return;
        }
        let sequence = self.head.fetch_add(1, Relaxed);
        if matches!(
            kind,
            Kind::Panic | Kind::Exception | Kind::Deadline | Kind::GpuHung | Kind::UsbCommandFail
        ) {
            self.error
                .store((kind as u64) << 32 | u64::from(arg), Relaxed);
        }
        self.publish(sequence, now_us, core, kind, arg);
    }

    fn publish(&self, sequence: u32, now_us: u64, core: u8, kind: Kind, arg: u32) {
        let slot = &self.slots[sequence as usize % EVENTS];
        // A preempted writer may still own this slot after a whole lap.
        // Never spin in an interrupt. Leave a gap rather than mixing events.
        // Load the slot before checking age: if a later writer publishes
        // after that check, the compare_exchange below must fail.
        let previous = slot.meta.load(Acquire);
        if previous == NONE
            || self.head.load(Relaxed).wrapping_sub(sequence) > EVENTS as u32
            || slot
                .meta
                .compare_exchange(previous, NONE, AcqRel, Relaxed)
                .is_err()
        {
            return;
        }
        slot.data
            .store(u64::from(ms(now_us)) << 32 | u64::from(arg), Release);
        slot.meta.store(
            (u64::from(sequence) + 1) << 16 | (kind as u64) << 8 | u64::from(core),
            Release,
        );
    }

    /// The kept events, oldest first. One that is being written is left out.
    pub fn events(&self, mut each: impl FnMut(Event)) {
        let head = self.head.load(Acquire);
        for sequence in head.saturating_sub(EVENTS as u32)..head {
            let slot = &self.slots[sequence as usize % EVENTS];
            let meta = slot.meta.load(Acquire);
            let data = slot.data.load(Acquire);
            if meta >> 16 != u64::from(sequence) + 1 || slot.meta.load(Acquire) != meta {
                continue;
            }
            if let Some(kind) = Kind::from_code((meta >> 8) & 0xff) {
                each(Event {
                    at_ms: (data >> 32) as u32,
                    core: meta as u8,
                    kind,
                    arg: data as u32,
                });
            }
        }
    }

    /// `service` was served now.
    pub fn served(&self, service: Service, now_us: u64) {
        if !self.is_on() {
            return;
        }
        let at = service as usize;
        let before = self.last[at].swap(now_us.max(1), Relaxed);
        if before != 0 {
            self.longest[at].fetch_max(now_us.saturating_sub(before), Relaxed);
        }
    }

    /// The longest time between two services, and since the last one; `None`
    /// for what was never served.
    /// The main core waited `us` for an interrupt.
    pub fn idled(&self, us: u64) {
        self.idle_waits.fetch_add(1, Relaxed);
        self.idle_us.fetch_add(us, Relaxed);
    }

    pub fn gap_us(&self, service: Service, now_us: u64) -> Option<(u64, u64)> {
        let at = service as usize;
        let last = self.last[at].load(Relaxed);
        (last != 0).then(|| (self.longest[at].load(Relaxed), now_us.saturating_sub(last)))
    }

    pub fn set_deadline_us(&self, at: Option<u64>) {
        self.deadline_us.store(at.unwrap_or(NONE), Relaxed);
    }

    pub fn set_watchdog_armed(&self) {
        self.watchdog_armed.store(true, Relaxed);
    }

    pub fn temperature_mc(&self, mc: i32) {
        if self.is_on() {
            self.temp_max_mc.fetch_max(mc.max(0) as u64, Relaxed);
        }
    }

    /// A sample of the heap. The high mark is of the samples only.
    pub fn heap(&self, used: u64, largest_free: u64) {
        if self.is_on() {
            self.heap_used.store(used, Relaxed);
            self.heap_high.fetch_max(used, Relaxed);
            self.heap_largest.store(largest_free, Relaxed);
        }
    }

    /// The USB device's state: configured, link state and the endpoints with a
    /// transfer under way. True if the link state changed.
    pub fn usb(&self, configured: bool, link: u32, endpoints: u32) -> bool {
        self.usb_configured.store(configured, Relaxed);
        self.usb_endpoints.store(endpoints, Relaxed);
        self.is_on() && self.usb_link.swap(link, Relaxed) != link
    }

    /// Bytes of completed bulk transfers, from and to the computer.
    pub fn usb_moved(&self, from_host: u64, to_host: u64) {
        if self.is_on() {
            self.usb_out.fetch_add(from_host, Relaxed);
            self.usb_in.fetch_add(to_host, Relaxed);
        }
    }

    /// True if it changed.
    pub fn model(&self, state: ModelState) -> bool {
        self.is_on() && self.model.swap(state as u32, Relaxed) != state as u32
    }

    fn error_kind(&self) -> (&'static str, u32) {
        let error = self.error.load(Relaxed);
        let kind = Kind::from_code(error >> 32).unwrap_or(Kind::None);
        (kind.name(), error as u32)
    }

    fn age_ms(&self, service: Service, now_us: u64) -> i64 {
        self.gap_us(service, now_us)
            .map_or(-1, |(_, age)| i64::from(ms(age)))
    }

    /// One line, for a host that logs the console: what is there after a reset
    /// that printed nothing.
    pub fn heartbeat(&self, now_us: u64, line: &mut dyn FnMut(Arguments<'_>)) {
        let (error, arg) = self.error_kind();
        line(format_args!(
            "BMLLM: REC hb t={} main={} usb={} temp={} link={} rx_k={} tx_k={} err={}/{}",
            ms(now_us),
            self.age_ms(Service::MainLoop, now_us),
            self.age_ms(Service::Usb, now_us),
            self.temp_max_mc.load(Relaxed),
            self.usb_link.load(Relaxed) as i32,
            (self.usb_out.load(Relaxed) >> 10).min(999_999_999),
            (self.usb_in.load(Relaxed) >> 10).min(999_999_999),
            error,
            arg
        ));
    }

    /// The whole record: gauges, gaps and the last `events` events, one line a
    /// call. Times in milliseconds, -1 for what never happened.
    pub fn report(
        &self,
        now_us: u64,
        core: u8,
        events: usize,
        line: &mut dyn FnMut(Arguments<'_>),
    ) {
        let deadline = self.deadline_us.load(Relaxed);
        let left = if deadline == NONE {
            -1
        } else {
            (deadline.saturating_sub(now_us) / 1_000_000) as i64
        };
        line(format_args!(
            "BMLLM: REC now t={} core={} wdt_armed={} wdt_ago={} deadline_left_s={} temp_max={}",
            ms(now_us),
            core,
            u8::from(self.watchdog_armed.load(Relaxed)),
            self.age_ms(Service::Watchdog, now_us),
            left,
            self.temp_max_mc.load(Relaxed)
        ));
        line(format_args!(
            "BMLLM: REC heap used={} high_sampled={} largest_free={}",
            self.heap_used.load(Relaxed),
            self.heap_high.load(Relaxed),
            self.heap_largest.load(Relaxed)
        ));
        let (error, arg) = self.error_kind();
        let model = ModelState::from_code(u64::from(self.model.load(Relaxed)));
        line(format_args!(
            "BMLLM: REC usb cfg={} link={} eps=0x{:x} rx={} tx={} model={} err={}/{}",
            u8::from(self.usb_configured.load(Relaxed)),
            self.usb_link.load(Relaxed) as i32,
            self.usb_endpoints.load(Relaxed),
            self.usb_out.load(Relaxed),
            self.usb_in.load(Relaxed),
            model.unwrap_or(ModelState::Unknown).name(),
            error,
            arg
        ));
        line(format_args!(
            "BMLLM: REC idle waits={} total_ms={}",
            self.idle_waits.load(Relaxed),
            self.idle_us.load(Relaxed) / 1_000
        ));
        for &service in Service::ALL {
            if let Some((longest, age)) = self.gap_us(service, now_us) {
                line(format_args!(
                    "BMLLM: REC gap {} longest={} since={}",
                    service.name(),
                    ms(longest),
                    ms(age)
                ));
            }
        }
        let mut total = 0usize;
        self.events(|_| total += 1);
        let mut skip = total.saturating_sub(events);
        self.events(|e| {
            if skip > 0 {
                skip -= 1;
                return;
            }
            line(format_args!(
                "BMLLM: REC ev t={} core={} {} {}",
                e.at_ms,
                e.core,
                e.kind.name(),
                e.arg
            ));
        });
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::format;
    use std::string::String;
    use std::vec::Vec;

    fn report(r: &Recorder, events: usize) -> Vec<String> {
        let mut lines = Vec::new();
        r.report(u64::MAX / 2, 7, events, &mut |l| lines.push(format!("{l}")));
        lines
    }

    fn all(r: &Recorder) -> Vec<Event> {
        let mut out = Vec::new();
        r.events(|e| out.push(e));
        out
    }

    #[test]
    fn nothing_is_recorded_before_the_start() {
        let r = Recorder::new();
        r.record(1, 0, Kind::Panic, 1);
        r.served(Service::Usb, 5);
        assert!(all(&r).is_empty());
        assert_eq!(r.gap_us(Service::Usb, 9), None);
    }

    #[test]
    fn the_ring_keeps_the_newest_in_order() {
        let r = Recorder::new();
        r.start();
        for i in 0..200u32 {
            r.record(u64::from(i) * 1000, 3, Kind::UsbReset, i);
        }
        let got = all(&r);
        assert_eq!(got.len(), EVENTS);
        assert_eq!((got[0].arg, got[EVENTS - 1].arg), (136, 199));
        assert_eq!((got[0].at_ms, got[0].core), (136, 3));
        assert_eq!(
            report(&r, 2).iter().filter(|l| l.contains(" ev ")).count(),
            2
        );
    }

    #[test]
    fn the_longest_gap_stays_and_the_open_one_grows() {
        let r = Recorder::new();
        r.start();
        for t in [1_000, 2_000, 357_000, 358_000] {
            r.served(Service::MainLoop, t);
        }
        assert_eq!(
            r.gap_us(Service::MainLoop, 1_358_000),
            Some((355_000, 1_000_000))
        );
    }

    #[test]
    fn errors_stay_after_their_event_is_gone() {
        let r = Recorder::new();
        r.start();
        r.record(1, 0, Kind::Exception, 0x9600_0010);
        for _ in 0..EVENTS {
            r.record(2, 0, Kind::UsbReset, 0);
        }
        assert!(report(&r, 0)
            .iter()
            .any(|l| l.ends_with("err=exception/2516582416")));
    }

    #[test]
    fn every_line_fits_the_interrupts_printer_at_the_largest_values() {
        let r = Recorder::new();
        r.start();
        for &s in Service::ALL {
            r.served(s, 1);
            r.served(s, u64::MAX / 4);
        }
        r.set_deadline_us(Some(u64::MAX - 1));
        r.set_watchdog_armed();
        r.temperature_mc(i32::MAX);
        r.heap(u64::MAX, u64::MAX);
        r.usb(true, u32::MAX - 1, u32::MAX);
        r.usb_moved(u64::MAX / 2, u64::MAX / 2);
        r.model(ModelState::Generating);
        for &k in Kind::ALL {
            r.record(u64::MAX, u8::MAX, k, u32::MAX);
        }
        r.record(u64::MAX, u8::MAX, Kind::UsbCommandFail, u32::MAX);
        let mut lines = report(&r, EVENTS);
        r.heartbeat(u64::MAX, &mut |l| lines.push(format!("{l}")));
        for line in lines {
            assert!(line.len() <= LINE_MAX, "{} {line}", line.len());
        }
    }

    #[test]
    fn a_busy_slot_never_blocks_an_interrupt_or_loses_the_error_gauge() {
        let r = Recorder::new();
        r.start();
        let slot = &r.slots[0];
        slot.meta.store(NONE, Release);
        slot.data.store(42, Release);
        r.record(10, 3, Kind::Exception, 9);
        assert_eq!(slot.meta.load(Acquire), NONE);
        assert_eq!(slot.data.load(Acquire), 42);
        assert_eq!(r.error_kind(), ("exception", 9));
        assert!(all(&r).is_empty());
    }

    #[test]
    fn a_late_writer_cannot_replace_a_newer_lap() {
        let r = Recorder::new();
        r.start();
        let delayed = r.head.fetch_add(1, Relaxed);
        for i in 1..=EVENTS as u32 {
            r.record(1000, 2, Kind::UsbReset, i);
        }
        let before = all(&r);
        r.publish(delayed, 0, 1, Kind::UsbReset, 0);
        assert_eq!(before.len(), EVENTS);
        assert_eq!(all(&r), before);
    }

    #[test]
    fn writers_on_several_cores_never_give_a_torn_event() {
        let r = std::sync::Arc::new(Recorder::new());
        r.start();
        let writers: Vec<_> = (0..4u8)
            .map(|core| {
                let r = r.clone();
                std::thread::spawn(move || {
                    for i in 0..20_000u32 {
                        let tag = u32::from(core) << 24 | i;
                        r.record(u64::from(tag) * 1000, core, Kind::UsbReset, tag);
                    }
                })
            })
            .collect();
        for _ in 0..500 {
            r.events(|e| assert_eq!((e.arg >> 24, e.arg), (u32::from(e.core), e.at_ms)));
        }
        for w in writers {
            w.join().unwrap();
        }
    }

    #[test]
    fn idle_time_is_added_up_and_printed() {
        let r = Recorder::new();
        r.idled(9_000);
        r.idled(4_000);
        let mut lines = Vec::new();
        r.report(0, 0, 0, &mut |l| lines.push(format!("{l}")));
        assert!(lines
            .iter()
            .any(|l| l == "BMLLM: REC idle waits=2 total_ms=13"));
    }
}
