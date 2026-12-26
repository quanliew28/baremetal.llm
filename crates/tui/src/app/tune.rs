//! Tuning the writing workers while nobody uses the device: at most one token
//! a turn of the main loop, in a session the chat does not see.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use exec_planner::{
    decode_goal, decode_log, decode_refused, encode_goal, encode_log, encode_refused, Candidates,
    ContextClass, Decision, Do, Experiment, Gate, Goal, Identity, IdleRunner, IdleStep, Limits,
    Manual, Plan, Policy, Readings, Sample, Setup, Tuner, MAX_EXPERIMENTS, MAX_LOG_BYTES,
    MAX_PROFILE_BYTES, MAX_REFUSED, MAX_REFUSED_BYTES,
};

use super::App;
use crate::engine::{Engine, TuneShape};

/// The text every measurement writes on from.
pub const PROMPT: &str = "The water cycle begins when the sun warms the sea.";
const PROMPT_TOKENS: usize = 32;
/// Tokens written after the prompt's last; their time is the measurement.
const SHORT_WINDOW: usize = 16;
const LONG_WINDOW: usize = 64;
/// Reject a warming run instead of storing its transient speed as sustainable.
const MAX_RISE_MC: i32 = 2_000;
const CLASS: ContextClass = ContextClass::Short;

const DIR: &str = "tune";
const PROFILE_FILE: &str = "tune/profile";
const REFUSED_FILE: &str = "tune/refused";
const LOG_FILE: &str = "tune/log";

/// What a stored result depends on; see [`Identity`].
#[derive(Clone, Debug)]
pub struct Names {
    pub device: String,
    pub cpu: String,
    pub model: String,
    pub quantization: String,
    pub kernels: String,
    pub runtime: String,
}

impl Names {
    fn identity(&self) -> Identity<'_> {
        Identity {
            device: &self.device,
            cpu: &self.cpu,
            model: &self.model,
            quantization: &self.quantization,
            kernels: &self.kernels,
            runtime: &self.runtime,
        }
    }
}

/// What is stored of a tuning. Empty: nothing.
#[derive(Clone, Debug, Default)]
pub struct Stored {
    pub profile: Vec<u8>,
    pub refused: Vec<u8>,
    pub log: Vec<u8>,
}

/// One run of the fixed prompt under a plan, in progress.
#[derive(Debug)]
struct Run {
    plan: Plan,
    fed: usize,
    start_mc: i32,
    written: Vec<u32>,
    ns: u64,
}

#[derive(Debug)]
enum Stage {
    /// The start plan's tokens are not known yet.
    Reference,
    Search(Vec<u32>),
    Over(String),
}

/// The tuning of one loaded model. Call [`Tuning::turn`] once a turn.
#[derive(Debug)]
pub struct Tuning {
    names: Names,
    sustained: bool,
    policy: Policy,
    start: Plan,
    workers: Vec<u16>,
    prompt: Vec<u32>,
    stage: Stage,
    runner: Option<IdleRunner>,
    run: Option<Run>,
    /// The engine holds a session of ours.
    held: bool,
    refused: Vec<Plan>,
    records: Vec<Experiment>,
    announced: Option<Plan>,
    shown: usize,
    waiting: Option<&'static str>,
    paused: bool,
    tokens: u64,
    lines: Vec<String>,
    save: Option<Stored>,
}

/// Worker counts worth trying on a pool of `n`.
fn candidates(n: usize) -> Vec<u16> {
    let mut out: Vec<u16> = Vec::new();
    for count in [n / 2, n * 3 / 4, n.saturating_sub(1), n / 4, 2, 1] {
        let count = u16::try_from(count).unwrap_or(0);
        if count > 0 && usize::from(count) < n && !out.contains(&count) {
            out.push(count);
        }
    }
    out
}

fn rate(stats: exec_planner::Stats) -> String {
    let tok = |v: u64| format!("{}.{:03}", v / 1000, v % 1000);
    format!("{}+-{}", tok(stats.median), tok(stats.spread))
}

impl Tuning {
    /// Starts from the engine as it is, or from what `stored` holds for the
    /// same `names`, which is applied at once.
    pub fn new(engine: &mut dyn Engine, names: Names, policy: Policy, stored: &Stored) -> Self {
        Self::with_sustained(engine, names, policy, stored, false)
    }

    pub fn with_sustained(
        engine: &mut dyn Engine,
        names: Names,
        policy: Policy,
        stored: &Stored,
        sustained: bool,
    ) -> Self {
        let goal = if sustained {
            Goal::Sustained
        } else {
            Goal::Throughput
        };
        let shape = engine.tune_shape();
        let pool = shape.map_or(1, |s: TuneShape| s.pool_workers);
        let n = u16::try_from(pool).unwrap_or(1);
        let start = Plan {
            prefill_workers: n,
            decode_workers: n,
            batch: 16,
            fast_kquant: true,
        };
        let prompt = engine
            .tune_tokens(PROMPT, PROMPT_TOKENS)
            .unwrap_or_default();
        let identity = names.identity();
        let refused = decode_refused(&stored.refused, &identity).unwrap_or_default();
        let records = decode_log(&stored.log, &identity).unwrap_or_default();
        let kept = decode_goal(&stored.profile, &identity, goal, CLASS).ok();
        let mut tuning = Tuning {
            names,
            sustained,
            policy,
            start,
            workers: candidates(pool),
            prompt,
            stage: Stage::Reference,
            runner: None,
            run: None,
            held: false,
            refused,
            shown: 0,
            records,
            announced: None,
            waiting: None,
            paused: false,
            tokens: 0,
            lines: Vec::new(),
            save: None,
        };
        match shape {
            None => tuning.over("this engine cannot be tuned"),
            Some(s) if s.workers != s.pool_workers => tuning.over("workers set by hand"),
            Some(_) if tuning.prompt.is_empty() => tuning.over("the prompt has no tokens"),
            Some(_) if tuning.workers.is_empty() => tuning.over("one worker: nothing to try"),
            Some(_) => {
                if let Some(plan) = kept.filter(|p| p.decode_workers <= n) {
                    engine.tune_apply(Some(usize::from(plan.decode_workers)));
                    tuning.over(&format!("stored write_workers={}", plan.decode_workers));
                }
            }
        }
        tuning
    }

    fn goal(&self) -> Goal {
        if self.sustained {
            Goal::Sustained
        } else {
            Goal::Throughput
        }
    }

    fn window(&self) -> usize {
        if self.sustained {
            LONG_WINDOW
        } else {
            SHORT_WINDOW
        }
    }

    fn over(&mut self, why: &str) {
        self.lines.push(format!("state {why}"));
        self.stage = Stage::Over(why.into());
    }

    /// Whether a session of its own is held.
    pub fn is_running(&self) -> bool {
        self.held
    }

    fn close(&mut self, engine: &mut dyn Engine) {
        engine.tune_close();
        self.run = None;
        self.held = false;
    }

    /// Tokens run by the tuner so far.
    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    /// Ends all tuning; a plan already in use stays.
    pub fn stop(&mut self, engine: &mut dyn Engine) {
        self.close(engine);
        if !matches!(self.stage, Stage::Over(_)) {
            self.over("off");
        }
    }

    /// What is to be stored, once, after a tuning finished.
    pub fn take_save(&mut self) -> Option<Stored> {
        self.save.take()
    }

    /// For a screen: the state and the last four comparisons.
    pub fn status(&self) -> String {
        let state = match &self.stage {
            Stage::Over(why) => why.clone(),
            _ => match self.waiting {
                Some(why) => format!("waiting: {why}"),
                None => "measuring".into(),
            },
        };
        let mut out = format!("tuning: {state}; {} tokens run", self.tokens);
        let records = self.records.iter().rev().take(4).rev();
        for record in records {
            out.push('\n');
            out.push_str(&format!("{record}"));
        }
        out.push_str("\n(rates are tokens per 1000 s)");
        out
    }

    fn pause(&mut self, engine: &mut dyn Engine, why: &'static str) {
        let held = self.held;
        self.close(engine);
        if held {
            self.paused = true;
            self.lines
                .push(format!("paused tokens={} reason={why}", self.tokens));
        }
        if self.waiting != Some(why) {
            self.waiting = Some(why);
            self.lines
                .push(format!("wait tokens={} reason={why}", self.tokens));
        }
    }

    /// One token of the run of `plan`. The finished run's written tokens and
    /// time, once.
    fn piece(
        &mut self,
        engine: &mut dyn Engine,
        plan: Plan,
        temp_mc: Option<i32>,
        clock: &mut dyn FnMut() -> u64,
    ) -> Option<(Vec<u32>, u64)> {
        let current = temp_mc?;
        let window = self.window();
        if self.sustained
            && self
                .run
                .as_ref()
                .is_some_and(|run| current.saturating_sub(run.start_mc) >= MAX_RISE_MC)
        {
            self.close(engine);
            self.over("temperature rose during sustained measurement");
            return None;
        }
        if self.run.as_ref().is_none_or(|r| r.plan != plan) {
            if !engine.tune_open(PROMPT_TOKENS + window) {
                self.over("no memory for a second session");
                return None;
            }
            self.held = true;
            self.run = Some(Run {
                plan,
                fed: 0,
                start_mc: current,
                written: vec![],
                ns: 0,
            });
        }
        let run = self.run.as_mut()?;
        let reading = self.prompt.get(run.fed).copied();
        let token = reading.or_else(|| run.written.last().copied())?;
        let before = clock();
        let next = engine.tune_feed(token, usize::from(plan.decode_workers));
        let after = clock();
        let Some(next) = next else {
            self.close(engine);
            self.over("a step failed");
            return None;
        };
        self.tokens += 1;
        if reading.is_some() {
            run.fed += 1;
            if run.fed == self.prompt.len() {
                run.written.push(next);
            }
            return None;
        }
        run.written.push(next);
        run.ns = run.ns.saturating_add(after.saturating_sub(before));
        if run.written.len() <= window {
            return None;
        }
        let run = self.run.take()?;
        Some((run.written, run.ns))
    }

    fn refuse(&mut self, plan: Plan) {
        if self.refused.len() < MAX_REFUSED && !self.refused.contains(&plan) {
            self.refused.push(plan);
        }
    }

    /// At most one token of work. `readings` decide whether there is any;
    /// `clock` is in nanoseconds. Returns lines for the log.
    pub fn turn(
        &mut self,
        engine: &mut dyn Engine,
        readings: &Readings,
        uptime_ms: u64,
        clock: &mut dyn FnMut() -> u64,
    ) -> Vec<String> {
        self.work(engine, readings, uptime_ms, clock);
        core::mem::take(&mut self.lines)
    }

    fn resume(&mut self) {
        self.waiting = None;
        if core::mem::take(&mut self.paused) {
            self.lines.push(format!("resume tokens={}", self.tokens));
        }
    }

    fn work(
        &mut self,
        engine: &mut dyn Engine,
        readings: &Readings,
        uptime_ms: u64,
        clock: &mut dyn FnMut() -> u64,
    ) {
        match &self.stage {
            Stage::Over(_) => {}
            Stage::Reference => {
                if let Gate::Wait(why) = self.policy.gate(readings) {
                    return self.pause(engine, why);
                }
                self.resume();
                if let Some((written, _)) = self.piece(engine, self.start, readings.temp_mc, clock)
                {
                    self.search(engine, written);
                }
            }
            Stage::Search(_) => {
                let Some(runner) = &mut self.runner else {
                    return;
                };
                let step = match runner.step(readings, uptime_ms) {
                    IdleStep::Wait(why) => return self.pause(engine, why),
                    IdleStep::Do(step) => step,
                };
                self.resume();
                let (plan, check) = match step {
                    Do::Measure { plan, .. } => (plan, false),
                    Do::Check { plan } => (plan, true),
                    Do::Finished(done) => {
                        return self.finish(engine, done.tuned.plan, done.tuned.complete)
                    }
                };
                if plan != self.start && self.announced != Some(plan) {
                    self.announced = Some(plan);
                    self.lines.push(format!(
                        "experiment write_workers={} tokens={}",
                        plan.decode_workers, self.tokens
                    ));
                }
                let Some((written, ns)) = self.piece(engine, plan, readings.temp_mc, clock) else {
                    return;
                };
                let same = matches!(&self.stage, Stage::Search(reference) if *reference == written);
                if !same {
                    self.refuse(plan);
                    self.lines.push(format!(
                        "refused write_workers={}: other tokens",
                        plan.decode_workers
                    ));
                }
                let window = self.window();
                let Some(runner) = &mut self.runner else {
                    return;
                };
                if check {
                    runner.checked(same, uptime_ms);
                } else {
                    let value = (window as u64 * 1_000_000_000_000).checked_div(ns);
                    let sample = value.filter(|_| same).map(|value| Sample {
                        value,
                        temp_mc: readings.temp_mc,
                    });
                    runner.measured(sample, uptime_ms);
                }
                self.collect();
            }
        }
    }

    fn search(&mut self, engine: &mut dyn Engine, reference: Vec<u32>) {
        let setup = Setup {
            goal: self.goal(),
            context: CLASS,
            start: self.start,
            manual: Manual::default(),
            candidates: Candidates {
                workers: &self.workers,
                batches: &[],
                kquant: false,
            },
            refused: &self.refused,
            power_reading: false,
            limits: Limits {
                budget_ms: 30 * 60 * 1000,
                ..Limits::default()
            },
        };
        match Tuner::new(&setup) {
            Ok(tuner) => {
                self.runner = Some(IdleRunner::new(self.policy, tuner));
                self.shown = 0;
                self.stage = Stage::Search(reference);
            }
            Err(_) => {
                self.close(engine);
                self.over("not measurable");
            }
        }
    }

    fn collect(&mut self) {
        let Some(runner) = &self.runner else {
            return;
        };
        let new = runner.records().get(self.shown..).unwrap_or_default();
        for record in new {
            let after = record.after.decode_workers;
            let decision = match record.decision {
                Decision::Better => "better",
                Decision::Worse => "worse",
                Decision::Undecided => "undecided",
                Decision::Refused => "refused",
            };
            self.lines.push(format!(
                "record write_workers={}->{after} tok_s={}->{} rounds={} {decision} {:?}",
                record.before.decode_workers,
                rate(record.before_stats),
                rate(record.after_stats),
                record.after_stats.n,
                record.reason,
            ));
            if self.records.len() >= MAX_EXPERIMENTS {
                self.records.remove(0);
            }
            self.records.push(*record);
        }
        self.shown = runner.records().len();
    }

    fn finish(&mut self, engine: &mut dyn Engine, best: Plan, complete: bool) {
        self.close(engine);
        self.collect();
        let gain = self
            .records
            .iter()
            .rev()
            .find(|r| r.decision == Decision::Better && r.after == best)
            .filter(|_| best != self.start);
        let why = match gain {
            Some(r) => {
                engine.tune_apply(Some(usize::from(best.decode_workers)));
                format!(
                    "result write_workers={}->{} tok_s={}->{} rounds={}",
                    self.start.decode_workers,
                    best.decode_workers,
                    rate(r.before_stats),
                    rate(r.after_stats),
                    r.after_stats.n
                )
            }
            None => format!(
                "result no gain write_workers={}{}",
                self.start.decode_workers,
                if complete { "" } else { " (incomplete)" }
            ),
        };
        // "No gain" from a tuning cut short is not worth keeping.
        if complete || best != self.start {
            self.save = Some(self.encoded(best));
        }
        self.lines.push(why.clone());
        self.stage = Stage::Over(why);
    }

    fn encoded(&self, plan: Plan) -> Stored {
        let identity = self.names.identity();
        let fill = |max: usize, f: &dyn Fn(&mut [u8]) -> Option<usize>| {
            let mut out = vec![0; max];
            let len = f(&mut out).unwrap_or(0);
            out.truncate(len);
            out
        };
        Stored {
            profile: fill(MAX_PROFILE_BYTES, &|out| {
                encode_goal(&identity, self.goal(), CLASS, plan, out)
            }),
            refused: fill(MAX_REFUSED_BYTES, &|out| {
                encode_refused(&identity, &self.refused, out)
            }),
            log: fill(MAX_LOG_BYTES, &|out| {
                encode_log(&identity, &self.records, out)
            }),
        }
    }
}

impl App {
    /// The engine of the loaded model, if one is ready.
    pub fn tune_engine(&mut self) -> Option<&mut dyn Engine> {
        self.cfg.engine_mut()
    }

    /// What was stored; empty where there is nothing.
    pub fn tune_load(&mut self) -> Stored {
        let mut out = Stored::default();
        let Some(host) = self.cfg.store_host.as_mut() else {
            return out;
        };
        host.with_store_persist(&mut |store| {
            let mut read = |path: &str, max: usize| {
                let mut bytes = vec![0; max];
                let len = store.read_at(path, 0, &mut bytes).unwrap_or(0);
                bytes.truncate(len);
                bytes
            };
            out.profile = read(PROFILE_FILE, MAX_PROFILE_BYTES);
            out.refused = read(REFUSED_FILE, MAX_REFUSED_BYTES);
            out.log = read(LOG_FILE, MAX_LOG_BYTES);
        });
        out
    }

    /// Stores a tuning. False where it is kept for this run only.
    pub fn tune_save(&mut self, stored: &Stored) -> bool {
        let Some(host) = self.cfg.store_host.as_mut() else {
            return false;
        };
        let volatile = host.is_volatile();
        let mut written = false;
        host.with_store_persist(&mut |store| {
            // The directory may be there already; the writes say if not.
            let _exists = store.create_dir_all(DIR);
            written = store.write_atomic(PROFILE_FILE, &stored.profile).is_ok()
                && store.write_atomic(REFUSED_FILE, &stored.refused).is_ok()
                && store.write_atomic(LOG_FILE, &stored.log).is_ok();
        });
        written && !volatile
    }

    /// The argument of a `/tune` just typed, if the guest command `tune` was
    /// added with [`App::set_guest_command`]. Call before the guests' turn.
    pub fn take_tune_command(&mut self) -> Option<String> {
        let (name, argument) = self.take_guest_request()?;
        if name == "tune" {
            return Some(argument);
        }
        self.ask_for_guest(name, &argument);
        None
    }

    /// Shows the tuner's answer under the chat.
    pub fn tune_say(&mut self, text: &str) {
        for line in text.lines() {
            self.note_reply_end(line);
        }
    }
}

#[cfg(test)]
mod tests;
