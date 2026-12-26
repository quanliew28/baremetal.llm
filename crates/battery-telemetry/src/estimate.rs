//! Time left on battery, only once the discharge has been watched for a while.

use crate::Snapshot;

/// Samples kept, and needed before an answer.
const SAMPLES: usize = 16;
/// The samples must cover at least this long.
const MIN_SPAN_MS: u64 = 60_000;
/// A longer silence starts the history again.
const MAX_GAP_MS: u64 = 30_000;
/// Closer samples are not kept, so that the history covers time.
const MIN_GAP_MS: u64 = 5_000;
/// Below this a current gives no useful estimate.
const MIN_DISCHARGE_UA: i32 = 50_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoEstimate {
    /// A value it needs is unavailable.
    Missing,
    /// Charging, on external power, or drawing almost nothing.
    NotDischarging,
    /// Not watched long enough.
    TooShort,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunTime {
    pub minutes: u32,
    /// The current it assumes, the average over the history.
    pub average_microamps: u32,
}

#[derive(Debug)]
pub struct Estimator {
    /// `(time, discharge current)`, a ring.
    samples: [(u64, u32); SAMPLES],
    len: usize,
    next: usize,
    last_seen_ms: u64,
}

impl Default for Estimator {
    fn default() -> Self {
        Self::new()
    }
}

impl Estimator {
    pub const fn new() -> Self {
        Self {
            samples: [(0, 0); SAMPLES],
            len: 0,
            next: 0,
            last_seen_ms: 0,
        }
    }

    /// Takes one snapshot and answers from the history so far.
    pub fn update(&mut self, s: &Snapshot) -> Result<RunTime, NoEstimate> {
        let now = s.microamps.taken_ms;
        if now < self.last_seen_ms || now - self.last_seen_ms > MAX_GAP_MS {
            self.len = 0;
        }
        self.last_seen_ms = now;

        let (Ok(current), Ok(percent), Ok(full), Ok(usb), Ok(dc)) = (
            s.microamps.value,
            s.percent.value,
            s.full_milliamp_hours.value,
            s.usb_present.value,
            s.dc_present.value,
        ) else {
            self.len = 0;
            return Err(NoEstimate::Missing);
        };
        if usb || dc || current < MIN_DISCHARGE_UA {
            self.len = 0;
            return Err(NoEstimate::NotDischarging);
        }

        let newest = (self.next + SAMPLES - 1) % SAMPLES;
        if self.len == 0 || now - self.samples[newest].0 >= MIN_GAP_MS {
            self.samples[self.next] = (now, current.unsigned_abs());
            self.next = (self.next + 1) % SAMPLES;
            self.len = (self.len + 1).min(SAMPLES);
        }
        let oldest = (self.next + SAMPLES - self.len) % SAMPLES;
        if self.len < SAMPLES || now - self.samples[oldest].0 < MIN_SPAN_MS {
            return Err(NoEstimate::TooShort);
        }
        let sum: u64 = self.samples.iter().map(|&(_, ua)| u64::from(ua)).sum();
        let average = sum / SAMPLES as u64;
        // mAh * percent / 100 is the charge left; in µAh that is mAh * percent * 10.
        let micro_amp_hours = u64::from(full) * u64::from(percent) * 10;
        Ok(RunTime {
            minutes: (micro_amp_hours * 60 / average) as u32,
            average_microamps: average as u32,
        })
    }
}
