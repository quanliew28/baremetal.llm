//! The buttons on the phone's side (`bmllm.buttons=on`, default off), read
//! every 40 ms over the same observer channels as the battery. Nothing is
//! written to the PMIC, and holding power still resets the phone as before.
//! Facts: `docs/phase37/SENSORS.md`.

use super::{console, Arbiter, Hardware, Log, Reader, BATTERY, PERIPHERALS};
use battery_telemetry::{PmicRead, ReadError, SID_PM8150};
use spin_mutex::Mutex;

const POLL_EVERY_US: u64 = 40_000;
const PON_STATUS: u16 = 0x0810;
const GPIO6_SUBTYPE: u16 = 0xC505;
const GPIO6_STATUS: u16 = 0xC510;
const GPIO6_MODE: u16 = 0xC540;
const GPIO6_ENABLE: u16 = 0xC546;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Power,
    VolumeUp,
    VolumeDown,
}

const ALL: [Button; 3] = [Button::Power, Button::VolumeUp, Button::VolumeDown];

struct Buttons<A> {
    reader: Reader<A>,
    /// GPIO 6 is an input, so its level is the volume-up button.
    up_works: bool,
    /// The last look and what was last told, one bit for each of [`ALL`].
    seen: u8,
    held: u8,
    due_us: u64,
}

impl<A: Arbiter> Buttons<A> {
    fn start(arbiter: A, log: Log) -> Option<Self> {
        let mut reader = Reader::named("buttons", arbiter);
        let ready = reader.channels(BATTERY..PERIPHERALS.len(), log).is_ok();
        let input = if ready { input(&mut reader) } else { Ok(false) };
        reader.report(log);
        let up_works = input.ok().filter(|_| ready)?;
        let mut this = Self {
            reader,
            up_works,
            seen: 0,
            held: 0,
            due_us: 0,
        };
        // Held at boot (volume down starts fastboot): no press until let go.
        let now = this.look().ok();
        this.reader.report(log);
        (this.seen, this.held) = (now?, now?);
        log(format_args!(
            "BMLLM: buttons on, volume up {}, held=0x{:x}\n",
            if up_works { "too" } else { "withheld" },
            this.held
        ));
        Some(this)
    }

    fn look(&mut self) -> Result<u8, ReadError> {
        let mut byte = [0];
        self.reader.read(SID_PM8150, PON_STATUS, &mut byte)?;
        let pon = byte[0];
        let mut now = pon & 1 | (pon & 2) << 1;
        if self.up_works {
            self.reader.read(SID_PM8150, GPIO6_STATUS, &mut byte)?;
            // The button pulls the pin low.
            now |= (!byte[0] & 1) << 1;
        }
        Ok(now)
    }

    /// Calls `pressed` for each button that went down: two equal looks.
    fn poll(&mut self, now_us: u64, log: Log, pressed: &mut dyn FnMut(Button)) {
        if self.reader.stopped.is_some() || now_us < self.due_us {
            return;
        }
        self.due_us = now_us.saturating_add(POLL_EVERY_US);
        let Ok(now) = self.look() else {
            return self.reader.report(log);
        };
        let steady = !(now ^ self.seen);
        self.seen = now;
        let held = self.held & !steady | now & steady;
        for (i, &button) in ALL.iter().enumerate() {
            if held & !self.held & 1 << i != 0 {
                log(format_args!("BMLLM: button {button:?}\n"));
                pressed(button);
            }
        }
        self.held = held;
    }
}

/// Whether GPIO 6 is a pin of the kind expected, enabled and an input.
fn input<A: Arbiter>(reader: &mut Reader<A>) -> Result<bool, ReadError> {
    let mut read = |addr| {
        let mut byte = [0];
        reader.read(SID_PM8150, addr, &mut byte).map(|()| byte[0])
    };
    let subtype = read(GPIO6_SUBTYPE)?;
    let mode = read(GPIO6_MODE)?;
    let enable = read(GPIO6_ENABLE)?;
    let input = match subtype {
        // Low voltage and medium voltage kinds: 0 is input, 2 both ways.
        0x10..=0x13 => matches!(mode & 3, 0 | 2),
        _ => false,
    };
    Ok(input && enable & 0x80 != 0)
}

static BUTTONS: Mutex<Option<Buttons<Hardware>>> = Mutex::new(None);

/// At boot, as [`super::configure`].
pub fn configure(bootargs: Option<&str>) {
    // The voice conversation is worked by the volume buttons.
    let asked = |args: &str| {
        args.split_whitespace()
            .any(|w| w == "bmllm.buttons=on" || w == "bmllm.voice=on")
    };
    if bootargs.is_some_and(asked) && super::map("buttons") {
        *BUTTONS.lock() = Buttons::start(Hardware, &mut console);
    }
}

/// From the main loop, at every turn.
pub fn poll(pressed: &mut dyn FnMut(Button)) {
    if let Some(buttons) = BUTTONS.lock().as_mut() {
        buttons.poll(crate::failsafe::now_us(), &mut console, pressed);
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::super::{tests::Sim, Stop};
    use super::*;
    use std::vec::Vec;

    fn sim() -> Sim {
        let mut sim = Sim::good();
        for (addr, value) in [
            (PON_STATUS, 0),
            (GPIO6_SUBTYPE, 0x10),
            (GPIO6_STATUS, 1),
            (GPIO6_MODE, 0),
            (GPIO6_ENABLE, 0x80),
        ] {
            sim.regs.insert((SID_PM8150, addr), value);
        }
        sim
    }

    fn presses(mut sim: Sim, looks: &[(u8, u8)]) -> Vec<Button> {
        let mut out = Vec::new();
        let mut b = Buttons::start(&mut sim, &mut |_| {}).expect("starts");
        for (i, &(pon, gpio)) in looks.iter().enumerate() {
            b.reader.arbiter.regs.insert((SID_PM8150, PON_STATUS), pon);
            b.reader
                .arbiter
                .regs
                .insert((SID_PM8150, GPIO6_STATUS), gpio);
            let now = 1 + i as u64 * POLL_EVERY_US;
            b.poll(now, &mut |_| {}, &mut |x| out.push(x));
            b.poll(now + 1, &mut |_| {}, &mut |x| out.push(x));
        }
        out
    }

    #[test]
    fn a_press_is_told_once_and_a_flicker_never() {
        use Button::*;
        let still = (0, 1);
        assert_eq!(presses(sim(), &[still, (1, 1), still, still]), []);
        assert_eq!(presses(sim(), &[(1, 1), (1, 1), (1, 1), still]), [Power]);
        assert_eq!(
            presses(sim(), &[(2, 1), (2, 1), still, still]),
            [VolumeDown]
        );
        assert_eq!(presses(sim(), &[(0, 0), (0, 0), (0, 0)]), [VolumeUp]);
        let twice = [(2, 1), (2, 1), still, still, (2, 1), (2, 1)];
        assert_eq!(presses(sim(), &twice), [VolumeDown, VolumeDown]);
        assert_eq!(presses(sim(), &[(3, 0), (3, 0)]), ALL);
    }

    #[test]
    fn a_button_held_at_boot_must_be_let_go_first() {
        let mut s = sim();
        s.regs.insert((SID_PM8150, PON_STATUS), 2);
        let looks = [(2, 1), (2, 1), (0, 1), (0, 1), (2, 1), (2, 1)];
        assert_eq!(presses(s, &looks), [Button::VolumeDown]);
    }

    #[test]
    fn volume_up_is_left_out_unless_its_pin_is_an_input() {
        for (addr, value) in [(GPIO6_SUBTYPE, 1), (GPIO6_MODE, 1), (GPIO6_ENABLE, 0)] {
            let mut s = sim();
            s.regs.insert((SID_PM8150, addr), value);
            assert_eq!(presses(s, &[(0, 0), (0, 0)]), []);
        }
    }

    #[test]
    fn a_failed_read_ends_it() {
        let mut s = sim();
        let mut b = Buttons::start(&mut s, &mut |_| {}).unwrap();
        b.reader.arbiter.status = 3;
        let mut out = Vec::new();
        for i in 0..5 {
            b.poll(1 + i * POLL_EVERY_US, &mut |_| {}, &mut |x| out.push(x));
        }
        assert!(matches!(b.reader.stopped, Some(Stop::Read(..))));
        assert_eq!(out, []);
        let mut s = sim();
        s.status = 5;
        assert!(Buttons::start(&mut s, &mut |_| {}).is_none());
    }
}
