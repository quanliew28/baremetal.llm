//! Charging. The power chip (Dialog D2207) charges the battery by itself with
//! what its input current limit leaves over; the loader leaves that at 100 mA,
//! less than the iPad uses. While a computer has agreed to 500 mA this module
//! raises the limit to that, the most a USB 2 port has to give.
//!
//! The one register written is that limit. The battery's own current, voltage
//! and temperature limits stay as the loader set them. Register and formula:
//! the Orchard project's notes on the iPad mini 4 and its siblings.

use crate::gauge::{self, Battery};
use crate::touch::bus::{i2c_read, i2c_write};
use crate::uart::print;
use crate::{mmio, usb};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

const LIMIT: u16 = 0x04C0;
/// What the host is asked for.
pub const HOST_MA: u16 = 500;
/// As the loader leaves it: 100 mA.
const LOW: u8 = code(100);
const HIGH: u8 = code(HOST_MA);
const CHECK_US: u64 = 1_000_000;
const BATTERY_US: u64 = 30_000_000;

/// mA = 12.5 * code + 75
const fn code(milliamps: u16) -> u8 {
    ((milliamps - 75) * 2 / 25) as u8
}

static ALLOWED: AtomicBool = AtomicBool::new(true);
/// A write did not stay: no more tries.
static FAILED: AtomicBool = AtomicBool::new(false);
static NEXT: AtomicU64 = AtomicU64::new(0);
static NEXT_BATTERY: AtomicU64 = AtomicU64::new(0);
static BATTERY_FIT: AtomicBool = AtomicBool::new(false);
/// The limit as last read.
static SEEN: AtomicU8 = AtomicU8::new(0);

/// `bmllm.charge=off`: as the loader leaves it, also after a kernel that
/// charged.
pub fn forbid() {
    ALLOWED.store(false, Ordering::Relaxed);
}

/// Tighter than what a lithium battery stands.
fn is_fit(battery: Option<Battery>) -> bool {
    battery.is_some_and(|b| {
        (50..=400).contains(&b.deci_celsius) && (3000..=4350).contains(&b.millivolts)
    })
}

/// What to write, if anything. A limit that is neither of ours was set by
/// something unknown, and stays.
fn change(seen: u8, host: bool, fit: bool) -> Option<u8> {
    let wanted = if host && fit { HIGH } else { LOW };
    (matches!(seen, LOW | HIGH) && seen != wanted).then_some(wanted)
}

/// From the loops that wait for input: does something once a second.
pub fn tend() {
    let now = mmio::now_us();
    if FAILED.load(Ordering::Relaxed) || now < NEXT.load(Ordering::Relaxed) {
        return;
    }
    let Some(host) = usb::has_host() else {
        return;
    };
    NEXT.store(now + CHECK_US, Ordering::Relaxed);
    if host && now >= NEXT_BATTERY.load(Ordering::Relaxed) {
        NEXT_BATTERY.store(now + BATTERY_US, Ordering::Relaxed);
        BATTERY_FIT.store(is_fit(gauge::read_battery()), Ordering::Relaxed);
    }
    let Some(seen) = i2c_read(LIMIT) else {
        return;
    };
    SEEN.store(seen, Ordering::Relaxed);
    let host = host && ALLOWED.load(Ordering::Relaxed);
    let Some(new) = change(seen, host, BATTERY_FIT.load(Ordering::Relaxed)) else {
        return;
    };
    let ok = i2c_write(LIMIT, new) && i2c_read(LIMIT) == Some(new);
    print(format_args!(
        "BMLLM: CHARGE limit {seen:#04x} -> {new:#04x} ok={ok}\n"
    ));
    if ok {
        SEEN.store(new, Ordering::Relaxed);
    } else {
        // Back to the least, and no more tries.
        FAILED.store(true, Ordering::Relaxed);
        i2c_write(LIMIT, LOW);
    }
}

/// For the host's question about the battery.
pub fn report() {
    print(format_args!(
        "BMLLM: CHARGE on={} limit={:02x?} host={:?} fit={}\n",
        ALLOWED.load(Ordering::Relaxed),
        i2c_read(LIMIT),
        usb::has_host(),
        BATTERY_FIT.load(Ordering::Relaxed),
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_the_documented_ones() {
        assert_eq!((LOW, HIGH, code(425), code(850)), (0x02, 0x22, 0x1C, 0x3E));
    }

    #[test]
    fn only_a_host_and_a_fit_battery_raise_the_limit() {
        assert_eq!(change(LOW, true, true), Some(HIGH));
        assert_eq!(change(HIGH, true, true), None);
        assert_eq!(change(LOW, false, true), None);
        assert_eq!(change(HIGH, false, true), Some(LOW));
        assert_eq!(change(HIGH, true, false), Some(LOW));
        assert_eq!(change(0x6C, true, true), None);
        assert_eq!(change(0x6C, false, false), None);
    }

    #[test]
    fn a_cold_hot_empty_or_silent_battery_is_not_fit() {
        let good = Battery {
            percent: 36,
            millivolts: 3387,
            milliamps: 0,
            deci_celsius: 250,
            cycles: 33,
        };
        assert!(is_fit(Some(good)));
        for bad in [
            Battery {
                deci_celsius: 49,
                ..good
            },
            Battery {
                deci_celsius: 401,
                ..good
            },
            Battery {
                millivolts: 2999,
                ..good
            },
            Battery {
                millivolts: 4351,
                ..good
            },
        ] {
            assert!(!is_fit(Some(bad)));
        }
        assert!(!is_fit(None));
    }
}
