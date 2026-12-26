//! Whether the main loop still turns. The timer tick feeds the watchdog; with
//! this it stops doing so when the loop has not turned for a limit, so a loop
//! that froze ends in a reset instead of holding the phone to the deadline.
//! All times are system counter ticks given by the caller.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// The longest an ordinary turn may take.
pub const LIMIT_SECONDS: u64 = 60;
/// Inside a marked long step. The longest load recorded took 82 s.
pub const LONG_SECONDS: u64 = 300;

/// What a tick finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Fine,
    /// The first tick past the limit, with the ticks since the last turn.
    Stalled(u64),
    /// Still past it.
    Still,
    /// It turned again before anything reset.
    Back,
}

pub struct Stall {
    /// 0: not watching.
    limit: AtomicU64,
    long: AtomicU64,
    /// 0: the loop has not begun, or has ended.
    last: AtomicU64,
    long_steps: AtomicU32,
    stalled: AtomicBool,
}

impl Stall {
    pub const fn new() -> Self {
        Self {
            limit: AtomicU64::new(0),
            long: AtomicU64::new(0),
            last: AtomicU64::new(0),
            long_steps: AtomicU32::new(0),
            stalled: AtomicBool::new(false),
        }
    }

    pub fn configure(&self, limit: u64, long: u64) {
        self.long.store(long.max(limit), Release);
        self.limit.store(limit, Release);
    }

    /// The loop turned. The first call begins the watching.
    pub fn turned(&self, now: u64) {
        self.last.store(now.max(1), Release);
    }

    /// The loop has ended for good.
    pub fn stop(&self) {
        self.last.store(0, Release);
    }

    pub fn long_begin(&self, now: u64) {
        self.long_steps.fetch_add(1, AcqRel);
        if self.last.load(Acquire) != 0 {
            self.turned(now);
        }
    }

    pub fn long_end(&self, now: u64) {
        // What follows the step gets the ordinary limit from here.
        if self.last.load(Acquire) != 0 {
            self.turned(now);
        }
        self.long_steps.fetch_sub(1, AcqRel);
    }

    pub fn is_stalled(&self) -> bool {
        self.stalled.load(Acquire)
    }

    /// From the tick.
    pub fn check(&self, now: u64) -> Verdict {
        // The steps before the turn: `long_end`, on another core, stores the
        // turn and then ends the step, so whoever sees the step ended sees
        // that turn too. The other way round, an old turn meets the short limit.
        let limit = match self.long_steps.load(Acquire) {
            0 => self.limit.load(Acquire),
            _ => self.long.load(Acquire),
        };
        let last = self.last.load(Acquire);
        let silent = now.saturating_sub(last);
        let past = last != 0 && self.limit.load(Acquire) != 0 && silent > limit;
        match (past, self.stalled.swap(past, AcqRel)) {
            (true, false) => Verdict::Stalled(silent),
            (true, true) => Verdict::Still,
            (false, true) => Verdict::Back,
            (false, false) => Verdict::Fine,
        }
    }
}

impl Default for Stall {
    fn default() -> Self {
        Self::new()
    }
}

/// `bmllm.stall=off` or `bmllm.stall=<seconds>`; the seconds of an ordinary
/// turn, 0 for off.
pub fn limit_seconds(bootargs: Option<&str>) -> u64 {
    let value = bootargs.and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.stall="))
    });
    match value {
        Some("off") => 0,
        Some(n) => n.parse().ok().filter(|&n| n > 0).unwrap_or(LIMIT_SECONDS),
        None => LIMIT_SECONDS,
    }
}

/// The serial lines that still work from the tick when the loop is dead.
#[derive(Default)]
pub struct RebootLine {
    line: [u8; 24],
    len: usize,
    too_long: bool,
}

impl RebootLine {
    pub const fn new() -> Self {
        Self {
            line: [0; 24],
            len: 0,
            too_long: false,
        }
    }

    /// `Some(bootloader)` when a line asked for a reboot.
    pub fn push(&mut self, byte: u8) -> Option<bool> {
        match byte {
            b'\r' | b'\n' => {
                let asked = (!self.too_long)
                    .then(|| &self.line[..self.len])
                    .and_then(|line| match line.trim_ascii() {
                        b"reboot" => Some(false),
                        b"reboot bootloader" => Some(true),
                        _ => None,
                    });
                (self.len, self.too_long) = (0, false);
                asked
            }
            usb_acm::link::CANCEL_LINE => {
                (self.len, self.too_long) = (0, false);
                None
            }
            _ => {
                match self.line.get_mut(self.len) {
                    Some(slot) => {
                        *slot = byte;
                        self.len += 1;
                    }
                    None => self.too_long = true,
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loop_that_stops_turning_is_found_once_and_never_before() {
        let stall = Stall::new();
        stall.configure(60, 300);
        // Boot takes as long as it takes: nothing is watched yet.
        assert_eq!(stall.check(10_000), Verdict::Fine);
        for now in (10_000..10_600).step_by(50) {
            stall.turned(now);
            assert_eq!(stall.check(now), Verdict::Fine);
        }
        assert_eq!(stall.check(10_550 + 60), Verdict::Fine);
        assert_eq!(stall.check(10_550 + 61), Verdict::Stalled(61));
        assert!(stall.is_stalled());
        assert_eq!(stall.check(10_550 + 900), Verdict::Still);
        stall.turned(11_500);
        assert_eq!(stall.check(11_500), Verdict::Back);
        assert!(!stall.is_stalled());
        stall.stop();
        assert_eq!(stall.check(99_999), Verdict::Fine);
    }

    #[test]
    fn a_marked_long_step_has_its_own_limit_nested_or_not() {
        let stall = Stall::new();
        stall.configure(60, 300);
        stall.turned(100);
        stall.long_begin(150);
        stall.long_begin(150);
        assert_eq!(stall.check(150 + 300), Verdict::Fine);
        assert_eq!(stall.check(150 + 301), Verdict::Stalled(301));
        stall.long_end(500);
        assert_eq!(stall.check(560), Verdict::Back);
        stall.long_end(600);
        assert_eq!(stall.check(660), Verdict::Fine);
        assert_eq!(stall.check(661), Verdict::Stalled(61));
        // Before the loop begins, a long step starts no watching.
        let early = Stall::new();
        early.configure(60, 300);
        early.long_begin(5);
        early.long_end(9);
        assert_eq!(early.check(10_000), Verdict::Fine);
    }

    /// The loop on one core ends long steps, each longer than the short limit,
    /// while the tick on another looks.
    #[test]
    fn a_long_step_that_ends_during_the_look_is_no_stall() {
        extern crate std;
        let (stall, clock) = (Stall::new(), AtomicU64::new(1));
        let done = AtomicBool::new(false);
        stall.configure(60, 300);
        stall.turned(1);
        std::thread::scope(|s| {
            s.spawn(|| {
                for t in (1..200_000_000).step_by(100) {
                    stall.long_begin(t);
                    clock.store(t + 100, Release);
                    stall.long_end(t + 100);
                }
                done.store(true, Release);
            });
            let mut wrong = 0;
            while !done.load(Acquire) {
                wrong += u32::from(stall.check(clock.load(Acquire)) != Verdict::Fine);
            }
            assert_eq!(wrong, 0);
        });
    }

    #[test]
    fn it_can_be_switched_off() {
        let stall = Stall::new();
        stall.turned(1);
        assert_eq!(stall.check(u64::MAX), Verdict::Fine);
        assert_eq!(limit_seconds(None), LIMIT_SECONDS);
        assert_eq!(limit_seconds(Some("a bmllm.stall=off b")), 0);
        assert_eq!(limit_seconds(Some("bmllm.stall=5")), 5);
        assert_eq!(limit_seconds(Some("bmllm.stall=0")), LIMIT_SECONDS);
    }

    #[test]
    fn only_a_whole_reboot_line_reboots() {
        let mut line = RebootLine::new();
        let mut feed = |text: &[u8]| text.iter().find_map(|&b| line.push(b));
        assert_eq!(feed(b"status\nreboo\n"), None);
        assert_eq!(feed(b"reboot\r"), Some(false));
        assert_eq!(feed(b" reboot bootloader \n"), Some(true));
        assert_eq!(feed(&[b'x'; 40]), None);
        assert_eq!(feed(b"reboot\n"), None);
        assert_eq!(feed(b"reboot\n"), Some(false));
    }
}
