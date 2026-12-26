//! No register has been read on the phone. The "Android" values below are
//! Android's figures of 2026-12-15 turned back into raw register values.

use battery_telemetry::*;
use std::collections::BTreeMap;

/// Registers as a map; a read of anything not set fails.
#[derive(Clone, Default)]
struct Regs {
    map: BTreeMap<(u8, u16), u8>,
    errors: BTreeMap<(u8, u16), ReadError>,
    /// Registers that change on every read.
    unstable: Vec<u16>,
    reads: Vec<(u8, u16)>,
}

impl Regs {
    fn set(&mut self, sid: u8, addr: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.map.insert((sid, addr + i as u16), b);
        }
    }

    fn voltage(&mut self, raw: u16) {
        self.set(2, 0x41A0, &raw.to_le_bytes());
        self.set(2, 0x41A6, &raw.to_le_bytes());
    }

    fn current(&mut self, raw: i16) {
        self.set(2, 0x41A2, &raw.to_le_bytes());
        self.set(2, 0x41A8, &raw.to_le_bytes());
    }
}

impl PmicRead for Regs {
    fn read(&mut self, sid: u8, addr: u16, buf: &mut [u8]) -> Result<(), ReadError> {
        assert!((1..=8).contains(&buf.len()));
        self.reads.push((sid, addr));
        if let Some(&error) = self.errors.get(&(sid, addr)) {
            return Err(error);
        }
        for (i, out) in buf.iter_mut().enumerate() {
            let at = addr + i as u16;
            *out = *self.map.get(&(sid, at)).ok_or(ReadError::NoChannel)?;
        }
        if self.unstable.contains(&addr) {
            *self.map.get_mut(&(sid, addr)).unwrap() ^= 1;
        }
        Ok(())
    }
}

/// Full and on a charger, as Android reported it.
fn android() -> Regs {
    let mut r = Regs::default();
    r.set(2, 0x0104, &[0x51, 0x20]);
    r.set(2, 0x4210, &[0]);
    r.set(2, 0x4009, &[255, 255]);
    r.voltage(35922);
    r.current(6);
    r.set(2, 0x1006, &[5]);
    r.set(2, 0x1310, &[0x10]);
    r.set(2, 0x1410, &[0]);
    r.set(0, 0xB180, &[0xA5]);
    r.set(0, 0xB191, &3446u16.to_le_bytes());
    for i in 0..8 {
        r.set(0, 0xB181 + 2 * i, &11u16.to_le_bytes());
    }
    r
}

/// Unplugged, half full, drawing 0.5 A.
fn unplugged() -> Regs {
    let mut r = android();
    r.set(2, 0x4009, &[128, 128]);
    r.voltage(31130);
    r.current(1024);
    r.set(2, 0x1310, &[0]);
    r
}

#[test]
fn androids_figures_come_back() {
    let s = Snapshot::read(&mut android(), 1000);
    assert_eq!(s.percent.value, Ok(100));
    assert_eq!(s.microvolts.value, Ok(4_384_998));
    assert_eq!(s.microamps.value, Ok(2_929));
    assert_eq!(s.charger.value, Ok(ChargerState::Done));
    assert_eq!(s.usb_present.value, Ok(true));
    assert_eq!(s.dc_present.value, Ok(false));
    assert_eq!(s.full_milliamp_hours.value, Ok(3446));
    assert_eq!(s.cycles.value, Ok(11));
    assert_eq!(s.deci_celsius.value, Err(Unavailable::NeedsGaugeMemory));
    assert_eq!(s.microvolts.unit, Unit::Microvolt);
    assert_eq!(
        s.microvolts.source,
        Some(Source {
            sid: 2,
            addr: 0x41A0
        })
    );
}

#[test]
fn readings_age() {
    let s = Snapshot::read(&mut android(), 1000);
    assert_eq!(s.percent.age_ms(4000), 3000);
    assert_eq!(s.percent.fresh(4000, 3000), Some(100));
    assert_eq!(s.percent.fresh(4001, 3000), None);
    assert_eq!(s.percent.age_ms(0), 0);
}

#[test]
fn percent_is_full_or_empty_only_at_the_ends() {
    assert_eq!(percent_from_raw(0), 0);
    assert_eq!(percent_from_raw(1), 1);
    assert_eq!(percent_from_raw(128), 50);
    assert_eq!(percent_from_raw(254), 99);
    assert_eq!(percent_from_raw(255), 100);
}

#[test]
fn current_is_signed() {
    assert_eq!(microamps_from_raw(-2048), Ok(-999_999));
    assert!(microamps_from_raw(i16::MIN).is_err());
    assert!(microamps_from_raw(i16::MAX).is_err());
}

#[test]
fn impossible_values_are_refused() {
    for raw in [0, 0xFFFF] {
        let mut r = android();
        r.voltage(raw);
        let s = Snapshot::read(&mut r, 0);
        assert!(matches!(
            s.microvolts.value,
            Err(Unavailable::Impossible(_))
        ));
        // A gauge with no voltage is not believed about charge either.
        assert_eq!(s.percent.value, Err(Unavailable::GaugeSuspect));
    }
    let mut r = android();
    r.set(0, 0xB191, &[0xFF, 0xFF]);
    r.set(0, 0xB183, &[0xFF, 0xFF]);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(
        s.full_milliamp_hours.value,
        Err(Unavailable::Impossible(65535))
    );
    assert_eq!(s.cycles.value, Err(Unavailable::Impossible(65535)));
}

#[test]
fn an_unwritten_record_is_not_a_capacity() {
    let mut r = android();
    r.set(0, 0xB180, &[0]);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.full_milliamp_hours.value, Err(Unavailable::NotSet));
    assert_eq!(s.cycles.value, Err(Unavailable::NotSet));
}

#[test]
fn copies_that_never_agree_give_nothing() {
    let mut r = android();
    r.set(2, 0x4009, &[100, 101]);
    r.set(2, 0x41A6, &[0]);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.percent.value, Err(Unavailable::Incoherent));
    assert_eq!(s.microvolts.value, Err(Unavailable::Incoherent));
    assert_eq!(r.reads.iter().filter(|&&a| a == (2, 0x4009)).count(), 5);
}

#[test]
fn an_update_between_the_copies_is_read_again() {
    let mut r = android();
    let low = 35922u16.to_le_bytes()[0];
    r.set(2, 0x41A6, &[low ^ 1]);
    r.unstable = vec![0x41A0];
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.microvolts.value, microvolts_from_raw(35922 ^ 1));
}

#[test]
fn nothing_else_is_read_from_the_wrong_chip() {
    let mut r = android();
    r.set(2, 0x0104, &[0x51, 0x1E]);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.percent.value, Err(Unavailable::WrongPmic));
    assert_eq!(s.charger.value, Err(Unavailable::WrongPmic));
    assert_eq!(r.reads, [(2, 0x0104)]);
}

#[test]
fn arbiter_failures_are_passed_on() {
    let mut r = android();
    r.errors.insert((2, 0x41A2), ReadError::Denied);
    r.errors.insert((2, 0x1006), ReadError::Timeout);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.microamps.value, Err(Unavailable::Read(ReadError::Denied)));
    assert_eq!(s.charger.value, Err(Unavailable::Read(ReadError::Timeout)));
    assert_eq!(s.percent.value, Ok(100));
}

#[test]
fn a_missing_battery_has_no_gauge_values() {
    let mut r = android();
    r.set(2, 0x4210, &[1]);
    let s = Snapshot::read(&mut r, 0);
    assert_eq!(s.percent.value, Err(Unavailable::NoBattery));
    assert_eq!(s.microvolts.value, Err(Unavailable::NoBattery));
    assert_eq!(s.usb_present.value, Ok(true));
}

fn feed(e: &mut Estimator, r: &mut Regs, from_ms: u64, count: u64) -> Result<RunTime, NoEstimate> {
    let mut last = Err(NoEstimate::TooShort);
    for i in 0..count {
        last = e.update(&Snapshot::read(r, from_ms + i * 5000));
    }
    last
}

#[test]
fn run_time_needs_history() {
    let mut r = unplugged();
    let mut e = Estimator::new();
    assert_eq!(feed(&mut e, &mut r, 0, 15), Err(NoEstimate::TooShort));
    let run = e.update(&Snapshot::read(&mut r, 75_000)).unwrap();
    assert_eq!(run.average_microamps, 499_999);
    // Half of 3446 mAh at 0.5 A.
    assert_eq!(run.minutes, 206);
}

#[test]
fn many_quick_samples_are_not_history() {
    let mut r = unplugged();
    let mut e = Estimator::new();
    for i in 0..100 {
        assert_eq!(
            e.update(&Snapshot::read(&mut r, i * 100)),
            Err(NoEstimate::TooShort)
        );
    }
}

#[test]
fn run_time_starts_over_after_a_charger_or_a_gap() {
    let mut r = unplugged();
    let mut e = Estimator::new();
    assert!(feed(&mut e, &mut r, 0, 16).is_ok());
    assert_eq!(
        feed(&mut e, &mut android(), 80_000, 1),
        Err(NoEstimate::NotDischarging)
    );
    assert_eq!(feed(&mut e, &mut r, 85_000, 1), Err(NoEstimate::TooShort));
    assert!(feed(&mut e, &mut r, 90_000, 16).is_ok());
    assert_eq!(feed(&mut e, &mut r, 900_000, 1), Err(NoEstimate::TooShort));
    r.errors.insert((2, 0x41A2), ReadError::Failed);
    assert_eq!(feed(&mut e, &mut r, 905_000, 1), Err(NoEstimate::Missing));
}
