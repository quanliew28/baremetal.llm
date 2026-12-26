//! Where the time between submissions goes, and so why the GPU was idle.
//!
//! All times are **host-observed**: the CPU's clock, read at fixed points of
//! the calling thread. Only `busy` is the GPU's own counter. The parts follow
//! one another with no gap, so their sum is the time from the first offloaded
//! call to the last, and the GPU's idle time is that sum less `busy`.
//!
//! Nothing is allocated or printed while tokens are made. Off, a mark is one
//! test of a flag.

use core::time::Duration;

use compute::Phase;

use crate::sys::Instant;

/// How much is recorded. Per layer is what `bmllm.profile=1` already gives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceLevel {
    #[default]
    Off,
    Summary,
}

/// The sums for one phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseTrace {
    pub submissions: u64,
    /// From the last read back to the next offloaded call: the CPU's own
    /// operations and everything outside the backend.
    pub between: Duration,
    /// Repacking and writing activations, and planning dispatches.
    pub prepare: Duration,
    /// Building the command stream and handing it to the GPU.
    pub record: Duration,
    /// Submitted, while the caller computes its own rows.
    pub beside: Duration,
    /// Blocked until the fence was seen.
    pub wait: Duration,
    /// Copying outputs from the GPU's memory.
    pub readback: Duration,
    /// The GPU's counter, where it was read.
    pub busy: Duration,
}

impl PhaseTrace {
    pub fn total(&self) -> Duration {
        self.between + self.prepare + self.record + self.beside + self.wait + self.readback
    }

    /// Time in which the GPU had nothing to do, or had not yet started or
    /// reported what it had.
    pub fn idle(&self) -> Duration {
        self.total().saturating_sub(self.busy)
    }
}

impl core::fmt::Display for PhaseTrace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let us = |d: Duration| d.as_micros();
        // In flight and not busy: the start of the work, and the time until
        // the CPU looked.
        let unseen = (self.record + self.beside + self.wait).saturating_sub(self.busy);
        write!(
            f,
            "host_observed=1 submissions={} total_us={} busy_us={} idle_us={} between_us={} \
             prepare_us={} record_us={} beside_us={} wait_us={} readback_us={} \
             flight_not_busy_us={}",
            self.submissions,
            us(self.total()),
            us(self.busy),
            us(self.idle()),
            us(self.between),
            us(self.prepare),
            us(self.record),
            us(self.beside),
            us(self.wait),
            us(self.readback),
            us(unseen),
        )
    }
}

/// The part of the calling thread's time that ends at a mark.
#[derive(Clone, Copy)]
pub(crate) enum Part {
    Between,
    Prepare,
    Record,
    Beside,
    Wait,
    Readback,
}

#[derive(Default)]
pub(crate) struct Trace {
    pub(crate) level: TraceLevel,
    last: Option<Instant>,
    phase: usize,
    pub(crate) phases: [PhaseTrace; 2],
}

impl Trace {
    /// A new run: what came before is not counted.
    pub(crate) fn restart(&mut self) {
        self.last = None;
    }

    /// An offloaded call of `phase` begins.
    pub(crate) fn enter(&mut self, phase: Phase) {
        self.phase = usize::from(phase == Phase::Decode);
        self.mark(Part::Between);
    }

    pub(crate) fn mark(&mut self, part: Part) {
        if self.level == TraceLevel::Off {
            return;
        }
        let now = Instant::now();
        if let Some(last) = self.last.replace(now) {
            let time = now.duration_since(last);
            let p = &mut self.phases[self.phase];
            match part {
                Part::Between => p.between += time,
                Part::Prepare => p.prepare += time,
                Part::Record => p.record += time,
                Part::Beside => p.beside += time,
                Part::Wait => p.wait += time,
                Part::Readback => p.readback += time,
            }
        }
    }

    /// A submission completed, the GPU busy for `busy` of it.
    pub(crate) fn submitted(&mut self, busy: Duration) {
        if self.level != TraceLevel::Off {
            let p = &mut self.phases[self.phase];
            p.submissions += 1;
            p.busy += busy;
        }
    }
}
