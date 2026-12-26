//! What each experiment found, for a screen to show and a store to keep.

use alloc::vec::Vec;
use core::fmt::{self, Write};

use crate::store::{open, plan_from, seal, write_plan, Out};
use crate::{ContextClass, Goal, Identity, Plan, Reject, Stats, Why};

/// Most experiments a log holds; the oldest are dropped first.
pub const MAX_EXPERIMENTS: usize = 64;
/// A log is never longer than this.
pub const MAX_LOG_BYTES: usize = 16 * 1024;

const HEADER: &str = "bmllm-log 1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The candidate replaced the plan before.
    Better,
    Worse,
    Undecided,
    /// Never to be used with this identity.
    Refused,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Gain,
    Slower,
    TooSmall,
    WithinSpread,
    NotEveryRound,
    TokensDiffer,
    Failed,
    NotHot,
    NoTemperature,
}

impl From<Why> for Reason {
    fn from(why: Why) -> Reason {
        match why {
            Why::TooSmall => Reason::TooSmall,
            Why::WithinSpread => Reason::WithinSpread,
            Why::NotEveryRound => Reason::NotEveryRound,
        }
    }
}

const DECISIONS: [(Decision, &str); 4] = [
    (Decision::Better, "better"),
    (Decision::Worse, "worse"),
    (Decision::Undecided, "undecided"),
    (Decision::Refused, "refused"),
];

const REASONS: [(Reason, &str); 9] = [
    (Reason::Gain, "a clear gain"),
    (Reason::Slower, "clearly slower"),
    (Reason::TooSmall, "gain too small"),
    (Reason::WithinSpread, "gain within the spread"),
    (Reason::NotEveryRound, "did not win every round"),
    (Reason::TokensDiffer, "other tokens"),
    (Reason::Failed, "a measurement failed"),
    (Reason::NotHot, "the device was not hot"),
    (Reason::NoTemperature, "no temperature reading"),
];

fn word<T: PartialEq + Copy>(table: &[(T, &'static str)], value: T) -> &'static str {
    table.iter().find(|e| e.0 == value).map_or("?", |e| e.1)
}

fn value<T: Copy>(table: &[(T, &str)], name: &str) -> Option<T> {
    table.iter().find(|e| e.1 == name).map(|e| e.0)
}

/// One comparison of a candidate (`after`) with the best so far (`before`).
/// Stats are in the unit of the goal's probe; all zero if not measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Experiment {
    pub goal: Goal,
    pub context: ContextClass,
    pub before: Plan,
    pub after: Plan,
    pub before_stats: Stats,
    pub after_stats: Stats,
    pub decision: Decision,
    pub reason: Reason,
}

struct Short(Plan);

impl fmt::Display for Short {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = self.0;
        write!(
            f,
            "read {} write {} batch {} kquant {}",
            p.prefill_workers,
            p.decode_workers,
            p.batch,
            u8::from(p.fast_kquant)
        )
    }
}

/// Two lines for a screen.
impl fmt::Display for Experiment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (a, b) = (self.before_stats, self.after_stats);
        writeln!(
            f,
            "{} ({}): {} -> {}",
            self.goal.name(),
            self.context.name(),
            Short(self.before),
            Short(self.after)
        )?;
        write!(
            f,
            "{} +-{} (n={}) -> {} +-{} (n={}): {}, {}",
            a.median,
            a.spread,
            a.n,
            b.median,
            b.spread,
            b.n,
            word(&DECISIONS, self.decision),
            word(&REASONS, self.reason)
        )
    }
}

/// Writes the newest [`MAX_EXPERIMENTS`] of `records` into `out` and returns
/// the length; `None` if it does not fit.
#[must_use]
pub fn encode_log(
    identity: &Identity<'_>,
    records: &[Experiment],
    out: &mut [u8],
) -> Option<usize> {
    let records = records.get(records.len().saturating_sub(MAX_EXPERIMENTS)..)?;
    let mut text = Out::new(out, HEADER, identity)?;
    for r in records {
        write!(text, "{},{},", r.goal.name(), r.context.name()).ok()?;
        write_plan(&mut text, r.before).ok()?;
        text.write_char(',').ok()?;
        write_plan(&mut text, r.after).ok()?;
        for s in [r.before_stats, r.after_stats] {
            write!(text, ",{},{},{}", s.n, s.median, s.spread).ok()?;
        }
        let decision = word(&DECISIONS, r.decision);
        writeln!(text, ",{decision},{}", word(&REASONS, r.reason)).ok()?;
    }
    seal(text).filter(|&n| n <= MAX_LOG_BYTES)
}

fn experiment(line: &str) -> Option<Experiment> {
    let mut fields = line.split(',');
    let mut next = || fields.next();
    let goal = Goal::from_name(next()?)?;
    let context = ContextClass::from_name(next()?)?;
    let before = plan_from(&mut next)?;
    let after = plan_from(&mut next)?;
    let mut stats = || {
        Some(Stats {
            n: next()?.parse().ok()?,
            median: next()?.parse().ok()?,
            spread: next()?.parse().ok()?,
        })
    };
    let (before_stats, after_stats) = (stats()?, stats()?);
    let decision = value(&DECISIONS, next()?)?;
    let reason = value(&REASONS, next()?)?;
    next().is_none().then_some(Experiment {
        goal,
        context,
        before,
        after,
        before_stats,
        after_stats,
        decision,
        reason,
    })
}

/// The experiments in `bytes`, if the log is whole and of `identity`.
pub fn decode_log(bytes: &[u8], identity: &Identity<'_>) -> Result<Vec<Experiment>, Reject> {
    let (lines, stale) = open(bytes, MAX_LOG_BYTES, HEADER, identity)?;
    let mut out = Vec::new();
    for line in lines {
        if out.len() >= MAX_EXPERIMENTS {
            return Err(Reject::Damaged);
        }
        out.push(experiment(line).ok_or(Reject::Damaged)?);
    }
    stale.map_or(Ok(out), |field| Err(Reject::Stale(field)))
}
