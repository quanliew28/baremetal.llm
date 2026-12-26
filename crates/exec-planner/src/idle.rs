//! Tuning while nobody uses the device.
//!
//! A runner only hands out [`Do`] steps, and a step carries nothing but a
//! [`Plan`]: worker counts, chunk and kernel choice. Readings come in by
//! value. There is no type here through which a clock, a power rail or a
//! thermal limit could be written.

use alloc::vec::Vec;

use crate::{Do, Experiment, Plan, Sample, Tuner};

/// The longest a day of uptime.
const DAY_MS: u64 = 24 * 60 * 60 * 1000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Battery {
    #[default]
    Unknown,
    /// The platform knows it has none.
    Absent,
    Present {
        percent: u8,
        charging: Option<bool>,
    },
}

/// What the platform knows now. `None` is "unknown", which is never safe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readings {
    /// Since the last touch or key.
    pub quiet_ms: Option<u64>,
    pub replying: Option<bool>,
    pub downloading: Option<bool>,
    pub temp_mc: Option<i32>,
    /// The temperature at which the platform stops work.
    pub stop_mc: Option<i32>,
    pub cooling: Option<bool>,
    pub battery: Battery,
    pub free_bytes: Option<u64>,
    pub watchdog_late: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    pub quiet_ms: u64,
    /// Kept below the stop temperature. 15 °C under the 70 °C stop is the
    /// 55 °C the guard itself asks for before work resumes, and more than the
    /// 8 °C rise it treats as too fast, so a step started here has room.
    pub margin_mc: i32,
    pub min_percent: u8,
    /// Enough while charging.
    pub min_percent_charging: u8,
    pub min_free_bytes: u64,
    pub experiments_per_day: u32,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            quiet_ms: 2 * 60 * 1000,
            margin_mc: 15_000,
            min_percent: 50,
            min_percent_charging: 20,
            min_free_bytes: 256 << 20,
            experiments_per_day: 12,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Go,
    /// Why not, in words.
    Wait(&'static str),
}

impl Policy {
    /// Whether work may run now.
    #[must_use]
    pub fn gate(&self, r: &Readings) -> Gate {
        use Gate::Wait;
        match r.quiet_ms {
            None => return Wait("time of the last touch or key unknown"),
            Some(ms) if ms < self.quiet_ms => return Wait("the device is in use"),
            Some(_) => {}
        }
        match r.replying {
            None => return Wait("unknown whether a reply is running"),
            Some(true) => return Wait("a reply is running"),
            Some(false) => {}
        }
        match r.downloading {
            None => return Wait("unknown whether a download is running"),
            Some(true) => return Wait("a download is running"),
            Some(false) => {}
        }
        match (r.temp_mc, r.stop_mc) {
            (None, _) => return Wait("temperature unknown"),
            (_, None) => return Wait("stop temperature unknown"),
            (Some(t), Some(stop)) if t >= stop.saturating_sub(self.margin_mc) => {
                return Wait("too warm")
            }
            _ => {}
        }
        match r.cooling {
            None => return Wait("unknown whether the device is cooling down"),
            Some(true) => return Wait("cooling down"),
            Some(false) => {}
        }
        match r.battery {
            Battery::Unknown => return Wait("battery unknown"),
            Battery::Absent => {}
            Battery::Present { percent, charging } => {
                if percent > 100 {
                    return Wait("battery reading out of range");
                }
                let Some(charging) = charging else {
                    return Wait("unknown whether the battery is charging");
                };
                let needed = if charging {
                    self.min_percent_charging
                } else {
                    self.min_percent
                };
                if percent < needed {
                    return Wait("battery low");
                }
            }
        }
        match r.free_bytes {
            None => return Wait("free memory unknown"),
            Some(n) if n < self.min_free_bytes => return Wait("little free memory"),
            Some(_) => {}
        }
        match r.watchdog_late {
            None => Wait("watchdog state unknown"),
            Some(true) => Wait("the watchdog is late"),
            Some(false) => Gate::Go,
        }
    }
}

/// What the runner says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleStep {
    Wait(&'static str),
    Do(Do),
}

/// Runs one [`Tuner`] while the policy allows. Before every step call
/// [`IdleRunner::step`]; while a step runs, ask [`IdleRunner::go_on`] often
/// (between layers) and abandon the step as soon as it says `false`.
#[derive(Debug)]
pub struct IdleRunner {
    policy: Policy,
    tuner: Tuner,
    day: u64,
    today: u32,
    waiting: bool,
}

impl IdleRunner {
    #[must_use]
    pub fn new(policy: Policy, tuner: Tuner) -> IdleRunner {
        IdleRunner {
            policy,
            tuner,
            day: 0,
            today: 0,
            waiting: false,
        }
    }

    /// Takes a tuner for another goal; the day's count stays.
    pub fn replace(&mut self, tuner: Tuner) {
        self.tuner = tuner;
    }

    /// The last plan that may be used.
    #[must_use]
    pub fn best(&self) -> Plan {
        self.tuner.best()
    }

    #[must_use]
    pub fn records(&self) -> &[Experiment] {
        self.tuner.records()
    }

    #[must_use]
    pub fn refused(&self) -> Vec<Plan> {
        self.tuner.refused().to_vec()
    }

    fn pause(&mut self, why: &'static str) -> IdleStep {
        if !self.waiting {
            self.waiting = true;
            self.tuner.interrupted();
        }
        IdleStep::Wait(why)
    }

    /// What to do now. `uptime_ms` counts from boot.
    pub fn step(&mut self, readings: &Readings, uptime_ms: u64) -> IdleStep {
        if let Gate::Wait(why) = self.policy.gate(readings) {
            return self.pause(why);
        }
        let day = uptime_ms / DAY_MS;
        if day != self.day {
            (self.day, self.today) = (day, 0);
        }
        let new = self.tuner.starts_experiment();
        if new && self.today >= self.policy.experiments_per_day {
            return self.pause("enough experiments for today");
        }
        self.waiting = false;
        let step = self.tuner.next(uptime_ms);
        if new && !matches!(step, Do::Finished(_)) {
            self.today += 1;
        }
        IdleStep::Do(step)
    }

    /// Whether the step in hand may go on. On `false` it is dropped.
    pub fn go_on(&mut self, readings: &Readings) -> bool {
        match self.policy.gate(readings) {
            Gate::Go => true,
            Gate::Wait(why) => {
                self.pause(why);
                false
            }
        }
    }

    pub fn measured(&mut self, sample: Option<Sample>, uptime_ms: u64) {
        self.tuner.measured(sample, uptime_ms);
    }

    pub fn checked(&mut self, same: bool, uptime_ms: u64) {
        self.tuner.checked(same, uptime_ms);
    }
}
