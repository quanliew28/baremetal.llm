//! Tries to improve an app, one bounded piece of work a turn.
//!
//! [`Evolution::step`] observes the app, asks a [`Proposer`] for a candidate,
//! judges it with [`crate::score`] and records the outcome. A version reaches
//! the app only through [`Manager::update`], so probation and taking back apply.
//! See `docs/self-evolution/EVOLUTION.md`.

mod records;
pub(crate) use records::DIR;
mod rules;

use alloc::collections::{BTreeSet, VecDeque};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::mem::{discriminant, Discriminant};

use applang::ast::App;
use applang::parser::parse;
use applang::print::print;
use applang::program::{Program, Use, BYTECODE_VERSION};
use applang::vm::{Entry, Limits, Vm};
use applang::{compile, Diagnostic, Value};
use storage_api::FileStore;

pub use records::{
    Budget, Decision, Evidence, Experiment, Numbers, Records, Spent, Standing, KEPT, KEPT_HISTORY,
    MAX_PATCH, MAX_REASON,
};

use crate::experience::{Entry as Memory, Experience, Query};
use crate::manager::Manager;
use crate::model::{AppId, Origin, API_VERSION};
use crate::score::{
    compare_with, fnv, hot_spots, measure, parent_tests, unmeasurable, without_test_words, HotSpot,
    Metrics, Objective, ParentTests, Rules as Judging, Verdict, Workload,
};
use crate::trial::{run_entry, Script as Host, Trial, TrustedTest};

/// Turns a proposer may answer [`Step::Working`] for one candidate.
const MAX_WORKING: u32 = 100_000;
const MAX_FAILURES_TOLD: usize = 6;
/// Rewrites [`Rules`] tries in one turn.
const TRIES: usize = 8;

/// Hash of a source in its one printed form, so layout and comments do not
/// tell two candidates apart. `None` if it cannot be read.
pub fn candidate_hash(source: &str) -> Option<u64> {
    let parsed = parse(source);
    parsed
        .diagnostics
        .is_empty()
        .then(|| fnv(print(&parsed.app).as_bytes()).max(1))
}

/// What a proposer is asked.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub app: AppId,
    pub parent: u32,
    pub source: String,
    pub objective: Objective,
    pub metrics: Numbers,
    /// Where the instructions of the worst event go.
    pub hot: Vec<HotSpot>,
    /// The same in words.
    pub hot_words: Vec<String>,
    /// What the parent fails, if anything.
    pub failure: Option<String>,
    /// Earlier attempts that did not work, as data.
    pub avoid: Vec<String>,
    /// Changes that worked against the same kind of failure, as data.
    pub repairs: Vec<String>,
    /// Hashes of candidates known to fail; they would be refused.
    pub known: Vec<u64>,
}

/// One turn of a proposer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// Ask again.
    Working,
    Candidate {
        source: String,
        note: String,
        tokens: u32,
    },
    /// It has no more ideas.
    Nothing,
    Failed(String),
}

pub trait Proposer {
    /// Must return soon: a slow one answers [`Step::Working`].
    fn propose(&mut self, request: &Request) -> Step;

    fn name(&self) -> &str {
        "proposer"
    }
}

/// Rewrites that keep what the program means, one candidate for each place
/// one applies.
#[derive(Clone, Debug, Default)]
pub struct Rules {
    source: u64,
    offered: BTreeSet<u64>,
    work: Option<rules::Work>,
}

impl Proposer for Rules {
    fn name(&self) -> &str {
        "rules"
    }

    fn propose(&mut self, request: &Request) -> Step {
        let source = fnv(request.source.as_bytes());
        if source != self.source {
            self.source = source;
            self.offered.clear();
            self.work = rules::Work::of(&request.source);
        }
        let Some(work) = &mut self.work else {
            return Step::Nothing;
        };
        for _ in 0..TRIES {
            let Some(found) = work.next() else {
                return Step::Nothing;
            };
            let Some((candidate, note)) = found else {
                continue;
            };
            let hash = fnv(candidate.as_bytes()).max(1);
            if request.known.contains(&hash) || !self.offered.insert(hash) {
                continue;
            }
            return Step::Candidate {
                source: candidate,
                note: String::from(note),
                tokens: 0,
            };
        }
        Step::Working
    }
}

/// Gives the steps it was made with, then [`Step::Nothing`].
#[derive(Clone, Debug, Default)]
pub struct Script {
    pub steps: VecDeque<Step>,
}

impl Script {
    /// One candidate for each source.
    pub fn of<I: IntoIterator<Item = String>>(sources: I) -> Self {
        Self {
            steps: sources
                .into_iter()
                .map(|source| Step::Candidate {
                    source,
                    note: String::from("scripted"),
                    tokens: 10,
                })
                .collect(),
        }
    }
}

impl Proposer for Script {
    fn name(&self) -> &str {
        "script"
    }

    fn propose(&mut self, _: &Request) -> Step {
        self.steps.pop_front().unwrap_or(Step::Nothing)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    Off,
    /// Only when the user asks; then as [`Self::Suggest`].
    Manual,
    /// Stops at a proposal that waits for the user.
    #[default]
    Suggest,
    /// Records what would be better and changes nothing.
    Evaluate,
    AutoPromote,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stage {
    #[default]
    Idle,
    Observe,
    Hypothesis,
    Generate,
    Compile,
    Validate,
    Measure,
    Compare,
    /// A proposal waits for [`Evolution::approve`] or [`Evolution::decline`].
    Waiting,
    Promote,
    Record,
    Finished,
}

/// For the screen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub stage: Stage,
    pub words: String,
    pub experiments: u32,
    pub candidates: u32,
    pub promoted: u32,
    pub rejected: u32,
    pub tokens: u64,
    pub time_ns: u64,
    /// Percent gained by the last candidate that was better.
    pub gain: Option<u32>,
}

struct Parent {
    number: u32,
    /// In its printed form.
    source: String,
    app: App,
    granted: Vec<Use>,
    limits: Limits,
    trusted: Vec<TrustedTest>,
    workload: Workload,
    metrics: Metrics,
    program: Rc<Program>,
    hot: Option<Vec<HotSpot>>,
    /// Hash of its source as kept. The number alone does not tell it: another
    /// app can come under the same id.
    identity: u64,
}

#[derive(Default)]
struct Candidate {
    source: String,
    note: String,
    program: Option<Rc<Program>>,
    tests: Option<ParentTests>,
    metrics: Option<Metrics>,
    evidence: Evidence,
}

/// One session of one app.
pub struct Evolution {
    app: AppId,
    objective: Objective,
    policy: Policy,
    budget: Budget,
    judging: Judging,
    hidden: Vec<TrustedTest>,
    device: String,
    model: String,
    progress: Progress,
    started: Option<u64>,
    without_gain: u32,
    working: u32,
    proposer: String,
    seen: BTreeSet<u64>,
    request: Option<Request>,
    parent: Option<Parent>,
    candidate: Candidate,
    /// The record of the experiment under way.
    record: Option<Experiment>,
    /// Worth remembering as a failure or a success.
    remember: bool,
}

impl core::fmt::Debug for Evolution {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Evolution")
            .field("app", &self.app)
            .field("progress", &self.progress)
            .finish_non_exhaustive()
    }
}

/// The kind of failure a text tells of.
fn error_kind(why: &str) -> &'static str {
    const KINDS: [&str; 16] = [
        "OutOfFuel",
        "OutOfMemory",
        "TooDeep",
        "TooManyWidgets",
        "DivideByZero",
        "Overflow",
        "NoSuchItem",
        "NotAsExpected",
        "Type",
        "Host",
        "no gain",
        "does not show",
        "worse",
        "differ",
        "gone or changed",
        "test",
    ];
    KINDS
        .into_iter()
        .find(|k| why.contains(k))
        .unwrap_or("other")
}

/// Lines only in `old` with `-`, only in `new` with `+`.
fn patch(old: &str, new: &str) -> String {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();
    let head = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let a = a.get(head..).unwrap_or(&[]);
    let b = b.get(head..).unwrap_or(&[]);
    let tail = a
        .iter()
        .rev()
        .zip(b.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let a = a.get(..a.len() - tail).unwrap_or(&[]);
    let b = b.get(..b.len() - tail).unwrap_or(&[]);
    let mut out = format!("@@ line {}\n", head + 1);
    // The longest common subsequence, for changes small enough to afford it.
    let (rows, columns) = (a.len() + 1, b.len() + 1);
    let mut table = Vec::new();
    if rows.saturating_mul(columns) <= 1 << 16 {
        table.resize(rows * columns, 0u16);
        for i in (0..a.len()).rev() {
            for j in (0..b.len()).rev() {
                let at = |i: usize, j: usize| table.get(i * columns + j).copied().unwrap_or(0);
                let n = if a.get(i) == b.get(j) {
                    at(i + 1, j + 1).saturating_add(1)
                } else {
                    at(i + 1, j).max(at(i, j + 1))
                };
                if let Some(cell) = table.get_mut(i * columns + j) {
                    *cell = n;
                }
            }
        }
    }
    let length = |i: usize, j: usize| table.get(i * columns + j).copied().unwrap_or(0);
    let (mut i, mut j) = (0, 0);
    while (i < a.len() || j < b.len()) && out.len() <= MAX_PATCH {
        let (x, y) = (a.get(i), b.get(j));
        if x.is_some() && x == y && !table.is_empty() {
            i += 1;
            j += 1;
            continue;
        }
        let take_old = x.is_some() && (y.is_none() || length(i + 1, j) >= length(i, j + 1));
        let (mark, line) = if take_old { ('-', x) } else { ('+', y) };
        out.push(mark);
        out.push_str(line.copied().unwrap_or(""));
        out.push('\n');
        if take_old {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut end = out.len().min(MAX_PATCH);
    while !out.is_char_boundary(end) {
        end -= 1;
    }
    out.truncate(end);
    out
}

/// Which version is active, and the hash of its source.
fn active_source(manager: &mut Manager<'_>, app: &AppId) -> Option<(u32, u64)> {
    let active = manager.manifest(app).ok()?.active;
    let version = manager.version(app, active).ok()?;
    Some((active, fnv(version.source.as_bytes())))
}

/// The kind of each state's first value.
fn first_kinds(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
) -> Option<Vec<(String, Discriminant<Value>)>> {
    let mut vm = Vm::new(Rc::clone(program), granted, limits).ok()?;
    let (mut host, mut unused) = (Host::default(), Trial::default());
    run_entry(&mut vm, &mut host, Entry::Init, Value::None, &mut unused).ok()?;
    program
        .states
        .iter()
        .map(|name| {
            // Whole and other numbers are one kind.
            let kind = match vm.state(name)? {
                Value::Float(_) => discriminant(&Value::Int(0)),
                other => discriminant(other),
            };
            Some((name.clone(), kind))
        })
        .collect()
}

/// What must hold of a candidate's parts, whatever it was asked to do.
fn keeps_shape(parent: &Parent, app: &App, program: &Rc<Program>) -> Result<(), String> {
    if app.name != parent.app.name {
        return Err(String::from("it renames the app"));
    }
    if program
        .uses
        .iter()
        .any(|u| !parent.program.uses.contains(u))
    {
        return Err(String::from("it asks for a use the parent does not"));
    }
    if parent.program.uses.contains(&Use::Storage) && !program.uses.contains(&Use::Storage) {
        return Err(String::from("it would no longer keep the states"));
    }
    // Another kind of first value would drop what the user has.
    let kinds = |p: &Rc<Program>| first_kinds(p, &parent.granted, parent.limits);
    let old = kinds(&parent.program).ok_or("the parent cannot start")?;
    let new = kinds(program).ok_or("it cannot start")?;
    for (name, kind) in &old {
        match new.iter().find(|s| s.0 == *name) {
            None => return Err(format!("the state \"{name}\" is gone")),
            Some(s) if s.1 != *kind => {
                return Err(format!("the state \"{name}\" changes its kind"))
            }
            Some(_) => {}
        }
    }
    Ok(())
}

fn runtime() -> String {
    format!("bytecode {BYTECODE_VERSION} api {API_VERSION}")
}

impl Evolution {
    pub fn new(app: AppId, objective: Objective, policy: Policy) -> Self {
        Self {
            app,
            objective,
            policy,
            budget: Budget::default(),
            judging: Judging::default(),
            hidden: Vec::new(),
            device: String::new(),
            model: String::new(),
            progress: Progress::default(),
            started: None,
            without_gain: 0,
            working: 0,
            proposer: String::new(),
            seen: BTreeSet::new(),
            request: None,
            parent: None,
            candidate: Candidate::default(),
            record: None,
            remember: false,
        }
    }

    pub fn set_budget(&mut self, budget: Budget) {
        self.budget = budget;
    }

    /// Tests run on candidates that no proposer is shown, beside the
    /// manager's trusted ones.
    pub fn set_hidden(&mut self, tests: Vec<TrustedTest>) {
        self.hidden = tests;
    }

    /// Names kept with what is learned.
    pub fn set_context(&mut self, device: &str, model: &str) {
        self.device = String::from(device);
        self.model = String::from(model);
    }

    /// A changed feature was asked for: results may differ from the parent's.
    pub fn allow_changed_behaviour(&mut self) {
        self.judging.behaviour_may_change = true;
    }

    /// `false`, with the reason in [`Self::progress`], if the policy says no.
    pub fn start(&mut self, asked_by_user: bool) -> bool {
        if self.progress.stage != Stage::Idle {
            return false;
        }
        match self.policy {
            Policy::Off => self.finish("evolution is off"),
            Policy::Manual if !asked_by_user => {
                self.progress.words = String::from("evolution runs only when you ask");
                false
            }
            _ => {
                self.go(Stage::Observe, "looking at the app");
                true
            }
        }
    }

    pub fn progress(&self) -> &Progress {
        &self.progress
    }

    /// The record of the experiment under way or waiting.
    pub fn proposal(&self) -> Option<&Experiment> {
        (self.progress.stage == Stage::Waiting)
            .then_some(self.record.as_ref())
            .flatten()
    }

    /// The waiting proposal is activated at the next step.
    pub fn approve(&mut self) -> bool {
        if self.progress.stage != Stage::Waiting {
            return false;
        }
        self.go(Stage::Promote, "activating the proposal");
        true
    }

    pub fn decline(&mut self) -> bool {
        if self.progress.stage != Stage::Waiting {
            return false;
        }
        self.decide(Decision::Declined, String::from("declined by the user"));
        self.remember = true;
        true
    }

    /// Ends the session. The app is as it was before the step under way.
    pub fn cancel(&mut self) {
        if self.progress.stage != Stage::Finished {
            self.finish("cancelled");
        }
    }

    fn go(&mut self, stage: Stage, words: &str) {
        self.progress.stage = stage;
        self.progress.words = format!(
            "experiment {}: {words} ({} of {} candidates)",
            self.progress.experiments + 1,
            self.progress.candidates,
            self.budget.candidates
        );
    }

    fn finish(&mut self, why: &str) -> bool {
        self.progress.stage = Stage::Finished;
        self.progress.words = format!(
            "finished: {why}; {} experiments, {} promoted, {} rejected",
            self.progress.experiments, self.progress.promoted, self.progress.rejected
        );
        self.parent = None;
        self.request = None;
        self.candidate = Candidate::default();
        self.record = None;
        false
    }

    /// Does one piece of work. A finished, idle or waiting session does none.
    pub fn step(
        &mut self,
        manager: &mut Manager<'_>,
        proposer: &mut dyn Proposer,
        now_ns: u64,
    ) -> Progress {
        let stage = self.progress.stage;
        if matches!(stage, Stage::Idle | Stage::Finished | Stage::Waiting) {
            return self.progress.clone();
        }
        let started = *self.started.get_or_insert(now_ns);
        self.progress.time_ns = now_ns.saturating_sub(started);
        // What is decided is still written; approval is the user's time.
        let timed = !matches!(stage, Stage::Promote | Stage::Record);
        if timed && self.progress.time_ns > self.budget.time_ns {
            self.finish("the time is used up");
            return self.progress.clone();
        }
        match stage {
            Stage::Observe => self.observe(manager),
            Stage::Hypothesis => self.hypothesis(manager, proposer),
            Stage::Generate => self.generate(proposer),
            Stage::Compile => self.compile(manager),
            Stage::Validate => self.validate(),
            Stage::Measure => self.measure(),
            Stage::Compare => self.compare(manager),
            Stage::Promote => self.promote(manager),
            Stage::Record => self.write(manager),
            Stage::Idle | Stage::Finished | Stage::Waiting => {}
        }
        self.progress.clone()
    }

    fn over_budget(&self) -> Option<&'static str> {
        let b = &self.budget;
        if self.without_gain >= b.rounds_without_gain {
            Some("no gain in the last rounds")
        } else if self.progress.experiments >= b.experiments {
            Some("the experiments are used up")
        } else if self.progress.candidates >= b.candidates {
            Some("the candidates are used up")
        } else if self.progress.tokens > b.tokens {
            Some("the tokens are used up")
        } else {
            None
        }
    }

    fn observe(&mut self, manager: &mut Manager<'_>) {
        if let Some(why) = self.over_budget() {
            self.finish(why);
            return;
        }
        if let Err(why) = reconcile(manager, &self.device, &self.model) {
            self.finish(&why);
            return;
        }
        let Ok(active) = manager.manifest(&self.app).map(|m| m.active) else {
            self.finish("there is no such app");
            return;
        };
        let now = active_source(manager, &self.app);
        let same = |p: &Parent| now == Some((p.number, p.identity));
        if !self.parent.as_ref().is_some_and(same) {
            match self.look(manager, active) {
                Ok(parent) => self.parent = Some(parent),
                Err(why) => {
                    self.finish(&why);
                    return;
                }
            }
        }
        self.go(Stage::Hypothesis, "finding where the cost is");
    }

    /// The parent and its baseline.
    fn look(&mut self, manager: &mut Manager<'_>, number: u32) -> Result<Parent, String> {
        let version = manager
            .version(&self.app, number)
            .map_err(|e| e.to_string())?;
        let granted = manager
            .manifest(&self.app)
            .map_err(|e| e.to_string())?
            .granted
            .clone();
        let limits = manager.limits();
        let mut trusted = manager.trusted_of(&self.app);
        trusted.extend(self.hidden.iter().cloned());
        let identity = fnv(version.source.as_bytes());
        let parsed = parse(&version.source);
        if !parsed.diagnostics.is_empty() {
            return Err(String::from("the active version cannot be read"));
        }
        let source = print(&parsed.app);
        let program = compile(&source)
            .map(Rc::new)
            .map_err(|_| String::from("the active version does not compile"))?;
        let seed = Records::new(manager.files())
            .next_id()
            .map_err(|e| e.to_string())?;
        let workload = Workload::derive(&program, &granted, limits, &trusted, seed);
        let metrics = measure(&program, &granted, limits, &workload, &trusted);
        if let Some(why) = &metrics.unmeasured {
            return Err(format!("the app cannot be measured: {why}"));
        }
        if let Some(why) = unmeasurable(self.objective, &metrics) {
            return Err(why);
        }
        Ok(Parent {
            number,
            source,
            app: parsed.app,
            granted,
            limits,
            trusted,
            workload,
            metrics,
            program,
            hot: None,
            identity,
        })
    }

    fn hypothesis(&mut self, manager: &mut Manager<'_>, proposer: &mut dyn Proposer) {
        let Some(parent) = &mut self.parent else {
            self.go(Stage::Observe, "looking at the app");
            return;
        };
        let hot = parent.hot.get_or_insert_with(|| {
            hot_spots(
                &parent.program,
                &parent.granted,
                parent.limits,
                &parent.workload,
            )
        });
        let lines: Vec<&str> = parent.source.lines().collect();
        let hot_words = hot
            .iter()
            .map(|h| {
                let text = usize::try_from(h.line)
                    .ok()
                    .and_then(|n| lines.get(n.checked_sub(1)?))
                    .map_or("", |l| l.trim());
                format!(
                    "about {} % of the slowest event is at line {} in {}: {text}",
                    h.percent, h.line, h.function
                )
            })
            .collect();
        let (experience, _) = Experience::load(manager.files());
        let app = self.app.as_str();
        let runtime = runtime();
        let past = |worked| Query {
            app: String::from(app),
            objective: Some(self.objective),
            worked: Some(worked),
            ..Query::default()
        };
        let avoid = experience
            .search(&past(false), MAX_FAILURES_TOLD)
            .into_iter()
            .filter(|f| f.entry.app == app)
            .map(|f| format!("{}: {}", f.entry.change, f.entry.result))
            .collect();
        let failure = parent
            .metrics
            .failure
            .as_deref()
            .map(|why| without_test_words(why, false));
        let repairs = failure.as_deref().map_or_else(Vec::new, |why| {
            experience
                .repairs_for(error_kind(why), why)
                .into_iter()
                .map(|f| format!("{}: {}", f.entry.change, f.entry.result))
                .collect()
        });
        let known = experience
            .entries()
            .iter()
            .filter(|e| {
                !e.worked
                    && e.app == app
                    && e.objective == Some(self.objective)
                    && e.runtime == runtime
                    && e.candidate != 0
            })
            .map(|e| e.candidate)
            .collect();
        self.proposer = String::from(proposer.name());
        self.request = Some(Request {
            app: self.app.clone(),
            parent: parent.number,
            source: parent.source.clone(),
            objective: self.objective,
            metrics: Numbers::from(&parent.metrics),
            hot: hot.clone(),
            hot_words,
            failure,
            avoid,
            repairs,
            known,
        });
        self.working = 0;
        self.go(Stage::Generate, "asking for a change");
    }

    fn generate(&mut self, proposer: &mut dyn Proposer) {
        let Some(request) = &self.request else {
            self.go(Stage::Observe, "looking at the app");
            return;
        };
        match proposer.propose(request) {
            Step::Working => {
                self.working += 1;
                if self.working > MAX_WORKING {
                    self.finish("the proposer does not finish");
                } else {
                    self.go(Stage::Generate, "waiting for a change");
                }
            }
            Step::Nothing => {
                self.finish("nothing more to try");
            }
            Step::Failed(why) => {
                if self.open() {
                    self.decide(Decision::Failed, why);
                }
            }
            Step::Candidate {
                source,
                note,
                tokens,
            } => {
                self.progress.candidates += 1;
                self.progress.tokens = self.progress.tokens.saturating_add(u64::from(tokens));
                self.candidate = Candidate {
                    source,
                    note,
                    ..Candidate::default()
                };
                if !self.open() {
                    return;
                }
                if self.progress.tokens > self.budget.tokens {
                    self.decide(Decision::Failed, String::from("the tokens are used up"));
                } else {
                    self.go(Stage::Compile, "compiling the change");
                }
            }
        }
    }

    /// Starts the record of an experiment.
    fn open(&mut self) -> bool {
        let Some(parent) = &self.parent else {
            return false;
        };
        self.remember = false;
        self.record = Some(Experiment {
            // Taken when first written: another session may write before.
            id: 0,
            app: String::from(self.app.as_str()),
            parent: parent.number,
            candidate: None,
            candidate_hash: 0,
            objective: self.objective,
            proposer: self.proposer.clone(),
            note: self.candidate.note.clone(),
            patch: String::new(),
            baseline: Numbers::from(&parent.metrics),
            measured: None,
            evidence: Evidence::default(),
            budget: self.budget,
            spent: Spent::default(),
            decision: Decision::Rejected,
            reason: String::new(),
            standing: Standing::NotActivated,
        });
        true
    }

    fn decide(&mut self, decision: Decision, reason: String) {
        if let Some(record) = &mut self.record {
            record.decision = decision;
            record.reason = reason;
        }
        self.go(Stage::Record, "writing the outcome down");
    }

    /// A candidate found wanting, to be remembered as such.
    fn reject(&mut self, why: String) {
        self.remember = true;
        self.decide(Decision::Rejected, why);
    }

    fn compile(&mut self, manager: &mut Manager<'_>) {
        let Some(parent) = &self.parent else {
            self.finish("the parent is gone");
            return;
        };
        let parsed = parse(&self.candidate.source);
        let mut app = parsed.app;
        // A conversion of old states is run once, when its version comes in.
        app.functions.retain(|f| f.name != "migrate");
        let source = print(&app);
        let found: Result<Program, Vec<Diagnostic>> = if parsed.diagnostics.is_empty() {
            compile(&source)
        } else {
            Err(parsed.diagnostics)
        };
        let hash = fnv(source.as_bytes()).max(1);
        let text = patch(&parent.source, &source);
        let same = source == parent.source;
        if let Some(record) = &mut self.record {
            record.candidate_hash = hash;
            record.patch = text;
        }
        let program = match found {
            Ok(program) => Rc::new(program),
            Err(found) => {
                let why = found
                    .first()
                    .map_or_else(String::new, |d| format!("{}: {d}", d.kind.name()));
                self.reject(format!("it does not compile, {why}"));
                return;
            }
        };
        // Refused without a run.
        if same {
            self.decide(Decision::Rejected, String::from("it changes nothing"));
            return;
        }
        if !self.seen.insert(hash) {
            self.decide(Decision::Rejected, String::from("tried already"));
            return;
        }
        let (experience, _) = Experience::load(manager.files());
        let known = experience
            .known_failure(hash, self.app.as_str())
            .filter(|e| e.objective == Some(self.objective) && e.runtime == runtime())
            .map(|e| format!("known to fail: {}", e.result));
        if let Some(why) = known {
            self.decide(Decision::Rejected, why);
            return;
        }
        if let Err(why) = keeps_shape(parent, &app, &program) {
            self.reject(why);
            return;
        }
        self.candidate.source = source;
        self.candidate.program = Some(program);
        self.go(Stage::Validate, "running the parent's tests on it");
    }

    fn validate(&mut self) {
        let Some(parent) = &self.parent else {
            self.finish("the parent is gone");
            return;
        };
        let tests = parent_tests(
            &parent.source,
            &self.candidate.source,
            &parent.granted,
            parent.limits,
        );
        self.candidate.evidence.parent_run = tests.run;
        self.candidate.evidence.parent_missing =
            u16::try_from(tests.missing.len()).unwrap_or(u16::MAX);
        if let Some(record) = &mut self.record {
            record.evidence = self.candidate.evidence.clone();
        }
        if let Some(name) = tests.missing.first() {
            let why = format!("the test \"{name}\" is gone or changed");
            self.reject(why);
        } else if let Some(why) = &tests.failed {
            let why = format!("the parent's tests fail on it: {why}");
            self.reject(why);
        } else {
            self.candidate.tests = Some(tests);
            self.go(Stage::Measure, "testing and measuring it");
        }
    }

    fn measure(&mut self) {
        let (Some(parent), Some(program)) = (&self.parent, &self.candidate.program) else {
            self.finish("the candidate is gone");
            return;
        };
        let mut metrics = measure(
            program,
            &parent.granted,
            parent.limits,
            &parent.workload,
            &parent.trusted,
        );
        metrics.parent_tests = self.candidate.tests.take();
        self.candidate.evidence.tested = metrics.tested;
        if let Some(record) = &mut self.record {
            record.measured = Some(Numbers::from(&metrics));
            record.evidence = self.candidate.evidence.clone();
        }
        self.candidate.metrics = Some(metrics);
        self.go(Stage::Compare, "comparing it with the parent");
    }

    fn compare(&mut self, manager: &mut Manager<'_>) {
        let (Some(parent), Some(metrics)) = (&self.parent, &self.candidate.metrics) else {
            self.finish("the candidate is gone");
            return;
        };
        match compare_with(self.objective, self.judging, &parent.metrics, metrics) {
            Verdict::Reject { why } => self.reject(why),
            Verdict::Promote { gain } => {
                self.progress.gain = Some(gain);
                let reason = format!(
                    "{gain} % better in {}: instructions {} to {}, worst event {} to {}, peak bytes {} to {}",
                    self.objective.name(),
                    parent.metrics.cost.total,
                    metrics.cost.total,
                    parent.metrics.cost.worst,
                    metrics.cost.worst,
                    parent.metrics.cost.peak_memory,
                    metrics.cost.peak_memory,
                );
                self.remember = true;
                match self.policy {
                    Policy::Evaluate => self.decide(Decision::Eligible, reason),
                    Policy::AutoPromote => {
                        self.decide(Decision::Eligible, reason);
                        self.go(Stage::Promote, "activating it");
                    }
                    _ => {
                        self.decide(Decision::Proposed, reason);
                        if self.save(manager) {
                            self.go(Stage::Waiting, "a change waits for you");
                        }
                    }
                }
            }
        }
    }

    fn promote(&mut self, manager: &mut Manager<'_>) {
        let Some(parent) = &self.parent else {
            self.finish("the parent is gone");
            return;
        };
        if active_source(manager, &self.app) != Some((parent.number, parent.identity)) {
            self.remember = false;
            self.decide(
                Decision::Rejected,
                String::from("the app changed meanwhile"),
            );
            return;
        }
        let note = format!("evolved: {}", self.candidate.note);
        let done = manager.update(
            &self.app,
            &self.candidate.source,
            Origin::Evolution,
            &note,
            &parent.granted,
        );
        match done {
            Ok(installed) => {
                if let Some(record) = &mut self.record {
                    record.candidate = Some(installed.version);
                    record.decision = Decision::Promoted;
                    record.standing = Standing::Probation;
                }
                self.go(Stage::Record, "writing the outcome down");
            }
            Err(error) => self.reject(format!("it could not be activated: {error}")),
        }
    }

    fn save(&mut self, manager: &mut Manager<'_>) -> bool {
        let Some(record) = &mut self.record else {
            return true;
        };
        record.spent = Spent {
            experiments: self.progress.experiments + 1,
            candidates: self.progress.candidates,
            tokens: self.progress.tokens,
            time_ns: self.progress.time_ns,
        };
        let mut records = Records::new(manager.files());
        if record.id == 0 {
            match records.next_id() {
                Ok(id) => record.id = id,
                Err(error) => return self.finish(&format!("the records cannot be read: {error}")),
            }
        }
        match records.write(record) {
            Ok(()) => true,
            Err(error) => self.finish(&format!("the record could not be written: {error}")),
        }
    }

    fn write(&mut self, manager: &mut Manager<'_>) {
        if !self.save(manager) {
            return;
        }
        let Some(record) = self.record.take() else {
            self.go(Stage::Observe, "looking at the app");
            return;
        };
        let better = matches!(record.decision, Decision::Promoted | Decision::Eligible);
        // What was tried on a parent that is gone says nothing of what is
        // there now.
        let parent_there = record.decision == Decision::Promoted
            || self
                .parent
                .as_ref()
                .is_some_and(|p| active_source(manager, &self.app) == Some((p.number, p.identity)));
        if self.remember && parent_there {
            let parent_failure = self
                .parent
                .as_ref()
                .and_then(|p| p.metrics.failure.as_deref());
            let error = if better {
                parent_failure.map_or("", error_kind)
            } else {
                error_kind(&record.reason)
            };
            let entry = Memory {
                app: record.app.clone(),
                task: self
                    .parent
                    .as_ref()
                    .map_or_else(String::new, |p| p.app.name.clone()),
                tool: format!("evolve/{}", record.proposer),
                error: String::from(error),
                objective: Some(record.objective),
                device: self.device.clone(),
                model: self.model.clone(),
                runtime: runtime(),
                change: record.note.clone(),
                result: record.reason.clone(),
                worked: better,
                candidate: record.candidate_hash,
                ..Memory::default()
            };
            learn(manager.files(), entry);
        }
        self.progress.experiments += 1;
        if better {
            self.progress.promoted += u32::from(record.decision == Decision::Promoted);
            self.without_gain = 0;
        } else {
            self.progress.rejected += u32::from(record.decision != Decision::Failed);
            self.without_gain += 1;
        }
        self.candidate = Candidate::default();
        let words = format!("{:?}: {}", record.decision, record.reason);
        match self.over_budget() {
            Some(why) => {
                self.finish(why);
            }
            None => self.go(Stage::Observe, &words),
        }
    }
}

/// Adds to what is remembered. A full or refusing medium loses only this.
fn learn(files: &mut dyn FileStore, entry: Memory) {
    let (mut experience, _) = Experience::load(files);
    experience.record(entry);
    let _ = experience.save(files);
}

/// What became of the promoted versions: proven, built upon, or taken back.
/// One taken back marks its experiment and is remembered as a failure.
pub fn reconcile(manager: &mut Manager<'_>, device: &str, model: &str) -> Result<(), String> {
    let (all, _) = Records::new(manager.files())
        .list()
        .map_err(|e| format!("the records cannot be read: {e}"))?;
    for mut record in all {
        let Some(version) = record.candidate else {
            continue;
        };
        if record.decision != Decision::Promoted || record.standing == Standing::TakenBack {
            continue;
        }
        let Some(id) = AppId::new(&record.app) else {
            continue;
        };
        let Ok(manifest) = manager.manifest(&id).cloned() else {
            continue;
        };
        // Another app under the same id is not judged by this record, nor is
        // one whose version is gone and cannot be told.
        let made = manager
            .version(&id, version)
            .ok()
            .and_then(|v| candidate_hash(&v.source));
        if made != Some(record.candidate_hash) {
            continue;
        }
        let standing = if manifest.active == version {
            if manifest.quarantined {
                Standing::TakenBack
            } else if manifest.good == Some(version) {
                Standing::Proven
            } else {
                Standing::Probation
            }
        } else {
            // Parents have lower numbers: walk down from the active one.
            let mut at = manifest.active;
            loop {
                if at == version {
                    break Standing::Superseded;
                }
                if at < version {
                    break Standing::TakenBack;
                }
                match manager.version(&id, at).ok().and_then(|v| v.parent) {
                    Some(parent) if parent < at => at = parent,
                    // The line is no longer whole: as last known.
                    _ => break record.standing,
                }
            }
        };
        if standing == record.standing {
            continue;
        }
        record.standing = standing;
        Records::new(manager.files())
            .write(&record)
            .map_err(|e| format!("a record could not be written: {e}"))?;
        if standing == Standing::TakenBack {
            learn(
                manager.files(),
                Memory {
                    app: record.app.clone(),
                    tool: format!("evolve/{}", record.proposer),
                    error: String::from("taken back"),
                    objective: Some(record.objective),
                    device: String::from(device),
                    model: String::from(model),
                    runtime: runtime(),
                    change: record.note.clone(),
                    result: String::from("activated and then taken back"),
                    worked: false,
                    candidate: record.candidate_hash,
                    ..Memory::default()
                },
            );
        }
    }
    Ok(())
}
