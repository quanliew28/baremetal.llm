//! A tuner that is driven step by step, so that a main loop never blocks: ask
//! [`Tuner::next`] what to do, do it, report back.

use alloc::vec::Vec;

use crate::record::{Decision, Experiment, Reason, MAX_EXPERIMENTS};
use crate::{
    judge, Candidates, ContextClass, Dimension, Goal, Manual, Plan, Probe, Stats, Tuned, Verdict,
    BATCHES, DEFAULT_REPEATS, MARGIN_PERCENT, MAX_REPEATS, MAX_WORKERS, MIN_REPEATS,
};

/// Most worker counts tried; further ones are ignored.
pub const MAX_WORKER_CANDIDATES: usize = 16;
/// Most refused plans remembered.
pub const MAX_REFUSED: usize = 32;
/// A hot-device measurement below this temperature does not count.
pub const DEFAULT_HOT_FROM_MILLICELSIUS: i32 = 50_000;

/// What to do now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Do {
    /// Run `what` under `plan` and report it with [`Tuner::measured`].
    Measure {
        plan: Plan,
        /// Counted measurements this plan still has in this comparison, this
        /// one included; 0 for a warm-up, whose value is not used.
        left: u8,
        what: Probe,
    },
    /// Run the fixed prompt under `plan`, compare its tokens with those of
    /// [`Tuner::reference`], and report with [`Tuner::checked`].
    Check { plan: Plan },
    /// Nothing more to do.
    Finished(Finished),
}

/// One measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    /// In the unit of the [`Probe`]; 0 counts as a failure.
    pub value: u64,
    /// At the end of the measurement, if there is a sensor.
    pub temp_mc: Option<i32>,
}

/// Why the tuner stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Done,
    /// The limit of time or of measurements.
    Budget,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Finished {
    /// The plan to use: the start plan, or one that passed its check.
    pub tuned: Tuned,
    pub end: End,
}

/// Why a goal cannot be tuned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Energy without a power reading.
    NotMeasured,
}

/// Bounds on one tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Time spent measuring and checking, milliseconds; pauses do not count.
    pub budget_ms: u64,
    pub max_measurements: u32,
    /// Counted rounds of a comparison, kept within [`MIN_REPEATS`] and
    /// [`MAX_REPEATS`].
    pub repeats: u8,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            budget_ms: 10 * 60 * 1000,
            max_measurements: 600,
            repeats: DEFAULT_REPEATS,
        }
    }
}

/// What to tune for, from where.
#[derive(Clone, Copy, Debug)]
pub struct Setup<'a> {
    pub goal: Goal,
    pub context: ContextClass,
    /// The reference: the caller's safe plan.
    pub start: Plan,
    /// What was set by hand. It is in every plan tried and never changed.
    pub manual: Manual,
    pub candidates: Candidates<'a>,
    /// Plans whose tokens differed before, never to be tried again.
    pub refused: &'a [Plan],
    /// Whether the platform has a real power reading.
    pub power_reading: bool,
    pub limits: Limits,
}

#[derive(Clone, Copy, Debug)]
struct Comparison {
    candidate: Plan,
    /// Warm-ups done of the two.
    warm: u8,
    /// Counted pairs done; the pair in hand may hold one value.
    rounds: u8,
    held: Option<u64>,
    cand: Option<u64>,
    pairs: [(u64, u64); MAX_REPEATS as usize],
}

// One per tuner, so the size of the largest does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug)]
enum State {
    /// Choose what comes next.
    Choose,
    /// Quick protocol: the held plan has not been measured for this probe.
    Baseline,
    Trial(Plan),
    Compare(Comparison),
    Check(Plan, Stats, Stats),
    Over(End),
}

/// The sweeps: one change at a time, each against the best so far.
#[derive(Debug)]
pub struct Tuner {
    /// One measurement per plan and no checks, as [`crate::tune`] does.
    quick: bool,
    sweeps: &'static [(Probe, &'static [Dimension])],
    goal_sweep: [Dimension; 3],
    goal_dimensions: usize,
    goal_probe: Probe,
    goal: Goal,
    context: ContextClass,
    reference: Plan,
    best: Plan,
    manual: Manual,
    workers: [u16; MAX_WORKER_CANDIDATES],
    worker_count: usize,
    batches: [u16; BATCHES.len()],
    batch_count: usize,
    kquant: bool,
    refused: Vec<Plan>,
    records: Vec<Experiment>,
    limits: Limits,
    hot_from_mc: i32,

    sweep: usize,
    dimension: usize,
    item: usize,
    state: State,
    /// A comparison is chosen and none of its steps handed out.
    fresh: bool,
    /// Quick: the value of the held plan for this sweep.
    held: Option<u64>,
    /// The step handed out and not yet reported, and when.
    issued: Option<(Do, u64)>,
    begun_ms: Option<u64>,
    active_ms: u64,
    longest_ms: u64,
    measured: u32,
    complete: bool,
}

const QUICK: &[(Probe, &[Dimension])] = &[
    (
        Probe::Prefill,
        &[
            Dimension::PrefillWorkers,
            Dimension::Batch,
            Dimension::Kquant,
        ],
    ),
    (Probe::Decode, &[Dimension::DecodeWorkers]),
];

impl Tuner {
    fn empty(start: Plan, candidates: &Candidates<'_>, limits: Limits) -> Tuner {
        let mut workers = [0u16; MAX_WORKER_CANDIDATES];
        let worker_count = candidates.workers.len().min(MAX_WORKER_CANDIDATES);
        for (to, from) in workers.iter_mut().zip(candidates.workers) {
            *to = *from;
        }
        let mut batches = [0u16; BATCHES.len()];
        let batch_count = candidates.batches.len().min(BATCHES.len());
        for (to, from) in batches.iter_mut().zip(candidates.batches) {
            *to = *from;
        }
        Tuner {
            quick: true,
            sweeps: QUICK,
            goal_sweep: [Dimension::DecodeWorkers; 3],
            goal_dimensions: 0,
            goal_probe: Probe::Decode,
            goal: Goal::Throughput,
            context: ContextClass::Short,
            reference: start,
            best: start,
            manual: Manual::default(),
            workers,
            worker_count,
            batches,
            batch_count,
            kquant: candidates.kquant,
            refused: Vec::new(),
            records: Vec::new(),
            limits,
            hot_from_mc: DEFAULT_HOT_FROM_MILLICELSIUS,
            sweep: 0,
            dimension: 0,
            item: 0,
            state: State::Baseline,
            fresh: false,
            held: None,
            issued: None,
            begun_ms: None,
            active_ms: 0,
            longest_ms: 0,
            measured: 0,
            complete: true,
        }
    }

    /// The tuner behind [`crate::tune`]: prompt speed then writing speed, one
    /// measurement each, no checks. Its budget is wall time from the first
    /// [`Tuner::next`].
    #[must_use]
    pub fn quick(start: Plan, candidates: &Candidates<'_>, budget_ms: u64) -> Tuner {
        let limits = Limits {
            budget_ms,
            max_measurements: u32::MAX,
            repeats: 1,
        };
        Tuner::empty(start, candidates, limits)
    }

    /// A tuner for one goal: each candidate is measured in turns with the best
    /// so far (A B B A ...), after one warm-up each, and replaces it only if
    /// [`judge`] says `Better` and its tokens then check.
    pub fn new(setup: &Setup<'_>) -> Result<Tuner, Refused> {
        if setup.goal == Goal::Energy && !setup.power_reading {
            return Err(Refused::NotMeasured);
        }
        let start = setup.start.overridden(setup.manual);
        let mut limits = setup.limits;
        limits.repeats = limits.repeats.clamp(MIN_REPEATS, MAX_REPEATS);
        let mut t = Tuner::empty(start, &setup.candidates, limits);
        t.quick = false;
        t.goal = setup.goal;
        t.context = setup.context;
        t.manual = setup.manual;
        t.goal_probe = setup.goal.probe();
        for (to, from) in t.goal_sweep.iter_mut().zip(setup.goal.dimensions()) {
            *to = *from;
        }
        t.goal_dimensions = setup.goal.dimensions().len();
        t.refused = setup.refused.iter().copied().take(MAX_REFUSED).collect();
        t.state = State::Choose;
        Ok(t)
    }

    /// The plan whose tokens every checked plan must reproduce.
    #[must_use]
    pub fn reference(&self) -> Plan {
        self.reference
    }

    /// The best plan so far that may be used.
    #[must_use]
    pub fn best(&self) -> Plan {
        self.best
    }

    #[must_use]
    pub fn goal(&self) -> Goal {
        self.goal
    }

    #[must_use]
    pub fn context(&self) -> ContextClass {
        self.context
    }

    /// Plans whose tokens differed, the ones given at the start included.
    #[must_use]
    pub fn refused(&self) -> &[Plan] {
        &self.refused
    }

    /// The finished comparisons, oldest first.
    #[must_use]
    pub fn records(&self) -> &[Experiment] {
        &self.records
    }

    /// Whether the next step would begin a new comparison.
    pub fn starts_experiment(&mut self) -> bool {
        self.choose();
        self.fresh
    }

    /// Goes from one finished comparison to the next, or to the end.
    fn choose(&mut self) {
        while matches!(self.state, State::Choose) {
            match self.candidate() {
                None => self.next_sweep(),
                Some(plan) if self.quick => self.state = State::Trial(plan),
                Some(candidate) => {
                    self.fresh = true;
                    self.state = State::Compare(Comparison {
                        candidate,
                        warm: 0,
                        rounds: 0,
                        held: None,
                        cand: None,
                        pairs: [(0, 0); MAX_REPEATS as usize],
                    });
                }
            }
        }
    }

    /// Stops for good; the best plan stays.
    pub fn cancel(&mut self) {
        if !matches!(self.state, State::Over(_)) {
            self.issued = None;
            self.complete = false;
            self.state = State::Over(End::Cancelled);
        }
    }

    /// The step in hand was abandoned, or the device was left alone for a
    /// while: what it would have measured is dropped, and the plans are warmed
    /// up again before the comparison goes on. Finished rounds are kept.
    pub fn interrupted(&mut self) {
        // A step cut short still used time and counts against the limit.
        if let Some((Do::Measure { .. }, _)) = self.issued.take() {
            self.measured = self.measured.saturating_add(1);
        }
        if let State::Compare(c) = &mut self.state {
            (c.warm, c.held, c.cand) = (0, None, None);
        }
    }

    fn probe(&self) -> Option<(Probe, &[Dimension])> {
        if self.quick {
            self.sweeps.get(self.sweep).copied()
        } else {
            let dimensions = self.goal_sweep.get(..self.goal_dimensions)?;
            (self.sweep == 0).then_some((self.goal_probe, dimensions))
        }
    }

    /// The next untried change of the best plan in this sweep.
    fn candidate(&mut self) -> Option<Plan> {
        loop {
            let (_, dimensions) = self.probe()?;
            let dimension = *dimensions.get(self.dimension)?;
            let item = self.item;
            self.item += 1;
            let best = self.best;
            let manual = self.manual;
            let plan = match dimension {
                Dimension::PrefillWorkers => {
                    (item < self.worker_count && manual.prefill_workers.is_none()).then(|| Plan {
                        prefill_workers: self.workers[item],
                        ..best
                    })
                }
                Dimension::DecodeWorkers => {
                    (item < self.worker_count && manual.decode_workers.is_none()).then(|| Plan {
                        decode_workers: self.workers[item],
                        ..best
                    })
                }
                Dimension::Batch => {
                    (item < self.batch_count && manual.batch.is_none()).then(|| Plan {
                        batch: self.batches[item],
                        ..best
                    })
                }
                Dimension::Kquant => (item == 0 && self.kquant && manual.fast_kquant.is_none())
                    .then_some(Plan {
                        fast_kquant: !best.fast_kquant,
                        ..best
                    }),
            };
            match plan {
                Some(plan) => {
                    let workers = 1..=MAX_WORKERS;
                    let valid = workers.contains(&plan.prefill_workers)
                        && workers.contains(&plan.decode_workers)
                        && BATCHES.contains(&plan.batch);
                    // A manual value may be one that `valid` does not list.
                    if plan != best && (valid || !self.quick) && !self.refused.contains(&plan) {
                        return Some(plan);
                    }
                }
                None => {
                    self.dimension += 1;
                    self.item = 0;
                    if self.probe().is_some_and(|(_, d)| self.dimension >= d.len()) {
                        return None;
                    }
                }
            }
        }
    }

    fn next_sweep(&mut self) {
        self.sweep += 1;
        self.dimension = 0;
        self.item = 0;
        self.held = None;
        self.state = match self.probe() {
            Some(_) if self.quick => State::Baseline,
            Some(_) => State::Choose,
            None => State::Over(if self.complete {
                End::Done
            } else {
                End::Budget
            }),
        };
    }

    fn finished(&self, end: End) -> Do {
        Do::Finished(Finished {
            tuned: Tuned {
                plan: self.best,
                measured: self.measured,
                complete: self.complete,
            },
            end,
        })
    }

    /// Whether another step may begin.
    fn affordable(&self, now_ms: u64) -> bool {
        let used = if self.quick {
            now_ms.saturating_sub(self.begun_ms.unwrap_or(now_ms))
        } else {
            self.active_ms
        };
        used.saturating_add(self.longest_ms) < self.limits.budget_ms
            && self.measured < self.limits.max_measurements
    }

    /// What to do now. Asked again before a report, it says the same.
    pub fn next(&mut self, now_ms: u64) -> Do {
        self.begun_ms.get_or_insert(now_ms);
        if let Some((step, _)) = self.issued {
            return step;
        }
        loop {
            let probe = self.probe().map(|p| p.0);
            let step = match (self.state, probe) {
                (State::Over(end), _) => return self.finished(end),
                (_, None) => {
                    self.next_sweep();
                    continue;
                }
                (State::Choose, _) => {
                    self.choose();
                    continue;
                }
                (State::Baseline, Some(what)) => Do::Measure {
                    plan: self.best,
                    left: 1,
                    what,
                },
                (State::Trial(plan), Some(what)) => Do::Measure {
                    plan,
                    left: 1,
                    what,
                },
                (State::Compare(c), Some(what)) => {
                    let candidate_side = if c.warm < 2 {
                        c.warm == 1
                    } else {
                        // A B, then B A, and so on.
                        let second = c.held.is_some() || c.cand.is_some();
                        (c.rounds % 2 == 1) != second
                    };
                    Do::Measure {
                        plan: if candidate_side {
                            c.candidate
                        } else {
                            self.best
                        },
                        left: if c.warm < 2 {
                            0
                        } else {
                            self.limits.repeats.saturating_sub(c.rounds)
                        },
                        what,
                    }
                }
                (State::Check(plan, ..), _) => Do::Check { plan },
            };
            if !self.affordable(now_ms) {
                self.complete = false;
                match self.state {
                    // Quick goes on refusing, so that every sweep ends alike.
                    State::Baseline => self.next_sweep(),
                    State::Trial(_) => self.state = State::Choose,
                    _ => self.state = State::Over(End::Budget),
                }
                continue;
            }
            self.fresh = false;
            self.issued = Some((step, now_ms));
            return step;
        }
    }

    fn took(&mut self, since: u64, now_ms: u64) {
        let took = now_ms.saturating_sub(since);
        self.longest_ms = self.longest_ms.max(took);
        self.active_ms = self.active_ms.saturating_add(took);
    }

    /// The result of the [`Do::Measure`] in hand; `None` if it failed. Ignored
    /// if none is in hand.
    pub fn measured(&mut self, sample: Option<Sample>, now_ms: u64) {
        let Some((Do::Measure { plan, what, .. }, since)) = self.issued else {
            return;
        };
        self.issued = None;
        self.took(since, now_ms);
        self.measured = self.measured.saturating_add(1);
        let value = sample.map(|s| s.value).filter(|&v| v > 0);
        match self.state {
            State::Baseline => match value {
                Some(v) => {
                    self.held = Some(v);
                    self.state = State::Choose;
                }
                None => self.next_sweep(),
            },
            State::Trial(_) => {
                if let (Some(rate), Some(held)) = (value, self.held) {
                    let better = u128::from(rate) * 100
                        > u128::from(held) * u128::from(100 + MARGIN_PERCENT);
                    if better {
                        self.best = plan;
                        // The kernels' trial is the last of its sweep.
                        self.held = Some(rate);
                    }
                }
                self.state = State::Choose;
            }
            State::Compare(mut c) => {
                let cold = what == Probe::HotDecode
                    && sample
                        .and_then(|s| s.temp_mc)
                        .is_none_or(|t| t < self.hot_from_mc);
                let untold =
                    what == Probe::SustainedDecode && sample.and_then(|s| s.temp_mc).is_none();
                let fault = if value.is_none() {
                    Some(Reason::Failed)
                } else if cold {
                    Some(Reason::NotHot)
                } else if untold {
                    Some(Reason::NoTemperature)
                } else {
                    None
                };
                if let Some(reason) = fault {
                    self.record(
                        c.candidate,
                        Stats::default(),
                        Stats::default(),
                        Decision::Undecided,
                        reason,
                    );
                    self.state = State::Choose;
                    return;
                }
                if c.warm < 2 {
                    c.warm += 1;
                } else {
                    if plan == c.candidate {
                        c.cand = value;
                    } else {
                        c.held = value;
                    }
                    if let (Some(a), Some(b)) = (c.held, c.cand) {
                        if let Some(pair) = c.pairs.get_mut(usize::from(c.rounds)) {
                            *pair = (a, b);
                        }
                        c.rounds += 1;
                        (c.held, c.cand) = (None, None);
                    }
                }
                if c.rounds < self.limits.repeats {
                    self.state = State::Compare(c);
                    return;
                }
                let pairs = c.pairs.get(..usize::from(c.rounds)).unwrap_or_default();
                let (before, after, verdict) = judge(pairs, what.lower_is_better());
                match verdict {
                    Verdict::Better => self.state = State::Check(c.candidate, before, after),
                    Verdict::Worse => {
                        self.record(c.candidate, before, after, Decision::Worse, Reason::Slower);
                        self.state = State::Choose;
                    }
                    Verdict::Undecided(why) => {
                        self.record(c.candidate, before, after, Decision::Undecided, why.into());
                        self.state = State::Choose;
                    }
                }
            }
            State::Choose | State::Check(..) | State::Over(_) => {}
        }
    }

    /// Whether the tokens under the plan of the [`Do::Check`] in hand were
    /// those of the reference. Ignored if none is in hand.
    pub fn checked(&mut self, same: bool, now_ms: u64) {
        let Some((Do::Check { plan }, since)) = self.issued else {
            return;
        };
        self.issued = None;
        self.took(since, now_ms);
        if let State::Check(_, before, after) = self.state {
            if same {
                self.record(plan, before, after, Decision::Better, Reason::Gain);
                self.best = plan;
            } else {
                self.record(plan, before, after, Decision::Refused, Reason::TokensDiffer);
                if self.refused.len() < MAX_REFUSED {
                    self.refused.push(plan);
                } else {
                    // No room to remember it: try nothing more.
                    self.complete = false;
                    self.state = State::Over(End::Budget);
                    return;
                }
            }
            self.state = State::Choose;
        }
    }

    fn record(
        &mut self,
        after: Plan,
        before_stats: Stats,
        after_stats: Stats,
        decision: Decision,
        reason: Reason,
    ) {
        if self.records.len() >= MAX_EXPERIMENTS {
            self.records.remove(0);
        }
        self.records.push(Experiment {
            goal: self.goal,
            context: self.context,
            before: self.best,
            after,
            before_stats,
            after_stats,
            decision,
            reason,
        });
    }
}
