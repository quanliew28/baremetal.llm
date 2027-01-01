//! The chip's own temperature sensors: two in the SoC, three by the cores.
//!
//! Apple's device tree names their registers (`tempsensor0` to `4`); the
//! loader leaves them running. A reading has the signed temperature in 1/64 C
//! in its low half and bit 31 set once it is there. The cores' sensors hold
//! their limits, -25 and 125 C, in the same unit, which confirms the scale.

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use platform_api::ThermalSensor;

use crate::{clock, mmio};

const READINGS: [usize; 5] = [
    0x2_0E02_B018,
    0x2_0E02_B05C,
    0x2_0223_0020,
    0x2_0223_0060,
    0x2_0223_0220,
];

fn millicelsius(reading: u32) -> Option<i32> {
    let value = i32::from(reading as u16 as i16) * 1000 / 64;
    (reading >> 31 != 0 && (-25_000..=125_000).contains(&value)).then_some(value)
}

/// The hottest place; none if any sensor has no plausible value.
pub fn hottest() -> Option<i32> {
    READINGS.iter().try_fold(i32::MIN, |hottest, &register| {
        // SAFETY: a mapped sensor register that only reads.
        let reading = unsafe { mmio::read(register) };
        Some(hottest.max(millicelsius(reading)?))
    })
}

#[derive(Debug)]
pub struct Sensor;

impl ThermalSensor for Sensor {
    fn read_millicelsius(&self) -> Option<i32> {
        hottest()
    }
}

/// The chip's limits. Apple's own controller for this iPad aims at 80 C on the
/// die and raises an alarm at 100 C.
pub const LIMITS: platform_api::ThermalLimits = platform_api::ThermalLimits {
    warn: 70_000,
    throttle: 75_000,
    max: 85_000,
    resume_below: 68_000,
};

/// Above this the clock goes down one step each time, ...
const WARM: i32 = 74_000;
/// ... above this two, ...
const HOT: i32 = 78_000;
/// ... and below this it comes back, more slowly.
const COOL: i32 = 70_000;
/// The slowest step that heat picks by itself.
const SLOWEST: u8 = 2;
/// The step while nothing runs.
const IDLE: u8 = 2;
/// Looks at the sensors this often, in microseconds.
const PERIOD: u64 = 50_000;
/// Cool periods in a row before the clock goes up a step.
const PATIENCE: u8 = 6;

/// The step to run at now, and how many cool periods in a row there were.
fn next_step(now: u8, wanted: u8, cool: u8, temperature: Option<i32>) -> (u8, u8) {
    let down = |by: u8| (now.saturating_sub(by).max(SLOWEST).min(wanted), 0);
    match temperature {
        Some(t) if t < COOL && now < wanted && cool + 1 >= PATIENCE => (now + 1, 0),
        Some(t) if t < COOL => (now.min(wanted), (cool + 1).min(PATIENCE)),
        Some(t) if t < WARM => (now.min(wanted), 0),
        Some(t) if t < HOT => down(1),
        // Too hot, or nobody knows.
        _ => down(2),
    }
}

static WANTED: AtomicU8 = AtomicU8::new(0);
static BUSY: AtomicBool = AtomicBool::new(false);
static COOL_PERIODS: AtomicU8 = AtomicU8::new(0);
static NEXT: AtomicU64 = AtomicU64::new(0);

/// The last minute and more: time in ms, temperature in 1/10 C, step.
const KEPT: usize = 2048;
static HISTORY: [AtomicU64; KEPT] = [const { AtomicU64::new(0) }; KEPT];
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// Starts to look after the clock, which now runs at `step`.
pub fn guard(step: u8) {
    WANTED.store(step, Ordering::Relaxed);
}

/// The fastest step from now on; heat can still lower it.
pub fn set_fastest(step: u8) {
    if (1..=7).contains(&step) {
        WANTED.store(step, Ordering::Relaxed);
    }
}

/// Whether there is something to compute. Work begins at full speed if it is
/// cool enough for that; without work the clock goes down.
pub fn set_busy(busy: bool) {
    let was = BUSY.swap(busy, Ordering::Relaxed);
    let wanted = WANTED.load(Ordering::Relaxed);
    if busy && !was && wanted != 0 && hottest().is_some_and(|t| t < COOL) {
        clock::set_step(wanted.into());
    }
}

/// Whether heat holds the clock down.
pub fn slowed() -> bool {
    BUSY.load(Ordering::Relaxed) && (clock::step() as u8) < WANTED.load(Ordering::Relaxed)
}

/// From the tick.
pub fn tick() {
    let wanted = WANTED.load(Ordering::Relaxed);
    let now = mmio::now_us();
    if wanted == 0 || now < NEXT.load(Ordering::Relaxed) {
        return;
    }
    NEXT.store(now + PERIOD, Ordering::Relaxed);
    let wanted = if BUSY.load(Ordering::Relaxed) {
        wanted
    } else {
        wanted.min(IDLE)
    };
    let (step, temperature) = (clock::step() as u8, hottest());
    let (next, cool) = next_step(
        step,
        wanted,
        COOL_PERIODS.load(Ordering::Relaxed),
        temperature,
    );
    COOL_PERIODS.store(cool, Ordering::Relaxed);
    if next != step {
        clock::set_step(next.into());
    }
    let tenths = temperature.map_or(0, |t| (t / 100).clamp(0, 0xFFFF)) as u64;
    let n = COUNT.load(Ordering::Relaxed);
    HISTORY[n % KEPT].store(
        (now / 1000) << 24 | tenths << 8 | u64::from(next),
        Ordering::Relaxed,
    );
    COUNT.store(n + 1, Ordering::Relaxed);
}

/// The last `n` entries, oldest first: ms, tenths of a degree, step.
pub fn history(n: usize) -> impl Iterator<Item = (u64, u16, u8)> {
    let end = COUNT.load(Ordering::Relaxed);
    let n = n.min(end).min(KEPT);
    (end - n..end).map(|i| {
        let entry = HISTORY[i % KEPT].load(Ordering::Relaxed);
        (entry >> 24, (entry >> 8) as u16, entry as u8)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_seen_on_the_ipad() {
        assert_eq!(millicelsius(0x8170_0868), Some(33_625));
        assert_eq!(millicelsius(0xC17E_0925), Some(36_578));
        assert_eq!(millicelsius(0x0170_0868), None);
        assert_eq!(millicelsius(0x8000_7FFF), None);
        assert_eq!(millicelsius(0x8000_FFC0), Some(-1000));
    }

    #[test]
    fn heat_slows_the_clock_and_cold_brings_it_back() {
        assert_eq!(next_step(7, 7, 3, Some(75_000)), (6, 0));
        assert_eq!(next_step(7, 7, 3, Some(80_000)), (5, 0));
        assert_eq!(next_step(2, 7, 0, Some(90_000)), (2, 0));
        assert_eq!(next_step(5, 7, 4, Some(72_000)), (5, 0));
        assert_eq!(next_step(5, 7, 0, Some(50_000)), (5, 1));
        assert_eq!(next_step(5, 7, PATIENCE - 1, Some(50_000)), (6, 0));
        assert_eq!(next_step(7, 7, PATIENCE, Some(50_000)), (7, PATIENCE));
        assert_eq!(next_step(7, 7, 0, None), (5, 0));
        assert_eq!(next_step(1, 1, 0, None), (1, 0));
        assert_eq!(next_step(7, IDLE, 0, Some(40_000)).0, IDLE);
    }
}
