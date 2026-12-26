//! Judges a candidate against its parent: right first, measurably better second.
//!
//! [`measure`] runs the tests and a scripted [`Workload`] and gives numbers that
//! do not depend on a clock. [`compare`] applies the hard conditions and only
//! then looks at the numbers. See `docs/self-evolution/EVOLUTION.md`.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::builtins::HostCall;
use applang::parser::parse;
use applang::print::print;
use applang::program::{Program, Use};
use applang::verify::to_bytes;
use applang::vm::{Entry, Fault, Host, Limits, Node, Run, Vm};
use applang::widgets::{Param, Widget, WIDGETS};
use applang::{compile, Value};

use crate::model::Tested;
use crate::store::encode_states;
use crate::trial::{
    entered, run_entry, trial, Script, Step, Trial, TrustedTest, MAX_TICKS, MAX_TRUSTED,
};

/// The objective's number must be better by at least this, in percent.
pub const MIN_GAIN: u64 = 5;
/// No other number may be worse by more than this, in percent,
pub const MAX_LOSS: u64 = 25;
/// beyond these amounts, below which a difference says nothing.
pub const SLACK_INSTRUCTIONS: u64 = 64;
pub const SLACK_BYTES: u64 = 1024;
/// Repeats a measured time needs.
pub const MIN_REPEATS: u32 = 5;

/// Instructions one measurement may spend on its workload.
const MAX_SPENT: u64 = 100_000_000;
/// Steps whose results are kept for the comparison; a longer workload is
/// refused.
const MAX_SEEN: usize = 2048;
const MAX_DERIVED: usize = 64;
/// Memory is looked at every so many instructions, twice as many after each
/// [`SAMPLES_PER_SLICE`] looks, so that looking stays bounded.
const FIRST_SLICE: u64 = 32;
const SAMPLES_PER_SLICE: u32 = 1024;
const TICK_NS: u64 = 100_000_000;
/// Calls of one step compared one by one; the rest are compared as one.
const MAX_CALLS: usize = 64;
/// Items of one list that the derived steps tap.
const LIST_TAPS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Objective {
    /// The longest wait for one event: measured time, else its instructions.
    Latency = 0,
    /// The most bytes held.
    Memory = 1,
    /// All instructions of the workload.
    Instructions = 2,
    /// Instructions spent making views.
    Responsiveness = 3,
    /// Fewer failures.
    Correctness = 4,
    /// Only with a measurement of the platform.
    Energy = 5,
    /// Bytes asked of the model.
    InferenceCost = 6,
}

impl Objective {
    pub const ALL: [Objective; 7] = [
        Self::Latency,
        Self::Memory,
        Self::Instructions,
        Self::Responsiveness,
        Self::Correctness,
        Self::Energy,
        Self::InferenceCost,
    ];
    pub const fn name(self) -> &'static str {
        match self {
            Self::Latency => "latency",
            Self::Memory => "memory",
            Self::Instructions => "instructions",
            Self::Responsiveness => "responsiveness",
            Self::Correctness => "correctness",
            Self::Energy => "energy",
            Self::InferenceCost => "inference cost",
        }
    }
}

/// A time the platform measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timing {
    pub median_ns: u64,
    /// Longest minus shortest.
    pub spread_ns: u64,
    pub repeats: u32,
}

impl Timing {
    /// `None` with fewer than [`MIN_REPEATS`] samples.
    pub fn from_samples(samples: &[u64]) -> Option<Self> {
        let repeats = u32::try_from(samples.len()).ok()?;
        if repeats < MIN_REPEATS {
            return None;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        Some(Self {
            median_ns: median(&sorted),
            spread_ns: sorted.last()?.saturating_sub(*sorted.first()?),
            repeats,
        })
    }
}

/// Of a sorted list; 0 if it is empty.
fn median(sorted: &[u64]) -> u64 {
    sorted.get(sorted.len() / 2).copied().unwrap_or(0)
}

/// What a part of the workload cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    pub events: u32,
    /// Handlers and views together.
    pub total: u64,
    /// Of one event with the view after it.
    pub median: u64,
    pub worst: u64,
    /// Of the views alone.
    pub view: u64,
    pub peak_memory: usize,
}

/// What is run to measure: the same for the parent and the candidate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Workload {
    /// The steps of the trusted tests; their expectations are not checked here.
    pub scripts: Vec<Vec<Step>>,
    /// Made from the app itself, with values no test names.
    pub fresh: Vec<Step>,
    /// For each of `fresh`: which of the things with a tapped label is meant,
    /// from 0. A missing one is the first.
    pub places: Vec<usize>,
}

impl Workload {
    /// Taps every button, enters values, ticks: found by trying the parent.
    /// The same input gives the same workload; `seed` changes the values.
    pub fn derive(
        parent: &Rc<Program>,
        granted: &[Use],
        limits: Limits,
        trusted: &[TrustedTest],
        seed: u64,
    ) -> Self {
        let scripts = trusted
            .iter()
            .take(MAX_TRUSTED)
            .map(|t| t.steps.clone())
            .collect();
        let (fresh, places) = derive_steps(parent, granted, limits, seed);
        Self {
            scripts,
            fresh,
            places,
        }
    }
}

/// The result of one step, as hashes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    pub states: Vec<(String, u64)>,
    pub view: u64,
    /// What was asked of the platform, in order.
    pub calls: Vec<u64>,
    pub trap: u64,
}

/// The parent's own tests, held against the candidate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParentTests {
    pub run: u16,
    /// Gone from the candidate, or changed in it.
    pub missing: Vec<String>,
    pub failed: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metrics {
    pub tested: Tested,
    /// Trusted tests given; all of them must pass.
    pub trusted_given: u16,
    /// Of a trusted test it says only that one failed.
    pub failure: Option<String>,
    pub uses: Vec<Use>,
    /// Of the whole workload.
    pub cost: Cost,
    /// Of its derived part alone.
    pub fresh: Cost,
    pub widgets: usize,
    pub bytecode_size: usize,
    /// Bytes passed to `ask`.
    pub asked: u64,
    pub timing: Option<Timing>,
    /// `None`: not measured.
    pub energy_uj: Option<u64>,
    /// `None`: not measured.
    pub temperature_mc: Option<i32>,
    /// Set by whoever compares; without it nothing is promoted.
    pub parent_tests: Option<ParentTests>,
    /// Why the numbers cannot be trusted.
    pub unmeasured: Option<String>,
    pub seen: Vec<Seen>,
    /// Instructions of setting the states and making the first view.
    pub start: u64,
    /// What each run showed before its first step.
    pub starts: Vec<Seen>,
}

/// Faults a trap can be told by, without its message.
const TRAPS: [&str; 10] = [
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
];

/// `why` without the words of a trusted test: that one failed, and the kind of
/// trap if the app trapped. `named` keeps the test's name. Other texts are
/// returned as they are.
pub(crate) fn without_test_words(why: &str, named: bool) -> String {
    let Some(rest) = why.strip_prefix("trusted test \"") else {
        return why.to_string();
    };
    let trap = |text: &str| TRAPS.into_iter().find(|t| text.starts_with(t));
    let (name, kind) = if let Some((name, detail)) = rest.split_once("\": step ") {
        let detail = detail.split_once(": ").map_or("", |d| d.1);
        (Some(name), trap(detail))
    } else if let Some((name, after)) = rest.rsplit_once("\" failed") {
        (Some(name), after.strip_prefix(": ").and_then(trap))
    } else {
        (None, None)
    };
    let mut out = match name.filter(|_| named) {
        Some(name) => format!("trusted test \"{name}\" failed"),
        None => String::from("a trusted test failed"),
    };
    if let Some(kind) = kind {
        out.push_str(": ");
        out.push_str(kind);
    }
    out
}

// ---- running a workload ----

fn hash(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// FNV-1a.
pub(crate) fn fnv(bytes: &[u8]) -> u64 {
    hash(0xcbf2_9ce4_8422_2325, bytes)
}

fn value_hash(h: u64, value: &Value) -> Option<u64> {
    let record = encode_states(0, &[(String::new(), value.clone())], usize::MAX)?;
    Some(hash(h, &record))
}

#[derive(Default)]
struct Recorder {
    script: Script,
    calls: Vec<u64>,
    asked: u64,
    /// An argument could not be compared.
    unknown: bool,
}

impl Host for Recorder {
    fn call(&mut self, call: HostCall, args: &[Value]) -> Result<Value, String> {
        let mut h = fnv(&[call as u8]);
        for a in args {
            h = value_hash(h, a).unwrap_or_else(|| {
                self.unknown = true;
                0
            });
            if let (HostCall::Ask, Value::Text(t)) = (call, a) {
                self.asked = self.asked.saturating_add(t.len() as u64);
            }
        }
        match self.calls.get_mut(MAX_CALLS) {
            Some(rest) => *rest = hash(*rest, &h.to_le_bytes()),
            None => self.calls.push(h),
        }
        self.script.call(call, args)
    }
}

/// What one step did.
struct Done {
    event: Option<u64>,
    view: u64,
    trap: Option<String>,
}

struct Rig {
    vm: Vm,
    host: Recorder,
    trial: Trial,
    /// The most bytes seen held at once.
    peak: usize,
    slice: u64,
    looks: u32,
    /// Times something did not fit in the memory.
    refused: u32,
    /// Instructions of the start.
    start: u64,
}

impl Rig {
    fn new(program: &Rc<Program>, granted: &[Use], limits: Limits) -> Result<Self, String> {
        let granted: Vec<Use> = granted
            .iter()
            .copied()
            .filter(|u| program.uses.contains(u))
            .collect();
        let vm = Vm::new(Rc::clone(program), &granted, limits)
            .map_err(|e| format!("the program is refused: {e:?}"))?;
        let mut rig = Self {
            vm,
            host: Recorder::default(),
            trial: Trial::default(),
            peak: 0,
            slice: FIRST_SLICE,
            looks: 0,
            refused: 0,
            start: 0,
        };
        rig.run(Entry::Init, Value::None)?;
        rig.start = rig.vm.spent();
        rig.run(Entry::View, Value::None)?;
        rig.start = rig.start.saturating_add(rig.vm.spent());
        Ok(rig)
    }

    fn run(&mut self, entry: Entry, argument: Value) -> Result<(), String> {
        self.vm.start(entry, argument);
        let result = loop {
            let run = self.vm.run(self.slice, &mut self.host);
            let held = self.vm.memory().0;
            self.peak = self.peak.max(held);
            // Looking costs as much as there is held.
            self.slice = self.slice.max(held as u64 / 64);
            self.looks += 1;
            if self.looks == SAMPLES_PER_SLICE {
                self.looks = 0;
                self.slice = self.slice.saturating_mul(2);
            }
            match run {
                Run::Done => break Ok(()),
                Run::Paused => {}
                // The line is left out: a rewritten program has other lines.
                Run::Trapped(trap) => {
                    self.refused += u32::from(trap.fault == Fault::OutOfMemory);
                    break Err(format!("{:?}", trap.fault));
                }
            }
        };
        self.trial.spent = self.trial.spent.saturating_add(self.vm.spent());
        self.trial.measure(&self.vm);
        result
    }

    fn event_index(&self, name: &str) -> Option<u16> {
        let at = self
            .vm
            .program()
            .events
            .iter()
            .position(|e| e.name == name)?;
        u16::try_from(at).ok()
    }

    /// An event and the view after it, added to `done`.
    fn event(&mut self, index: u16, argument: Value, done: &mut Done) {
        let result = self.run(Entry::Event(index), argument);
        let spent = self.vm.spent();
        if let Err(trap) = result {
            done.trap.get_or_insert(trap);
        }
        let view = self.view(done);
        done.event = Some(done.event.unwrap_or(0).saturating_add(spent + view));
    }

    fn view(&mut self, done: &mut Done) -> u64 {
        if let Err(trap) = self.run(Entry::View, Value::None) {
            done.trap.get_or_insert(trap);
        }
        let spent = self.vm.spent();
        done.view = done.view.saturating_add(spent);
        spent
    }

    /// `place`: which of the things with a tapped label.
    fn step(&mut self, step: &Step, place: usize) -> Done {
        let mut done = Done {
            event: None,
            view: 0,
            trap: None,
        };
        let limit = self.vm.limits().text;
        match step {
            Step::Tap(label) => match find(self.vm.view(), label, place, limit) {
                Some(press) => self.event(press.handler, press.argument, &mut done),
                None => done.trap = Some(format!("no button \"{label}\"")),
            },
            Step::Enter(name, value) => {
                let at = self.vm.program().states.iter().position(|s| s == name);
                let taken = at
                    .and_then(|at| Some((at, entered(self.vm.view(), at, value)?)))
                    .is_some_and(|(at, v)| self.vm.set_state(at, v));
                if !taken {
                    self.refused += 1;
                    done.trap = Some(format!("nothing takes \"{name}\""));
                }
                self.view(&mut done);
            }
            Step::Tick(times) => {
                for _ in 0..(*times).min(MAX_TICKS) {
                    self.host.script.now_ns = self.host.script.now_ns.saturating_add(TICK_NS);
                    match self.event_index("tick") {
                        Some(at) => self.event(at, Value::None, &mut done),
                        None => break,
                    }
                    if self.trial.spent > MAX_SPENT {
                        break;
                    }
                }
            }
            Step::Clock(seconds) => {
                self.host.script.now_ns = (seconds * 1e9) as u64;
                self.view(&mut done);
            }
            Step::Answer(text) | Step::Fetched(text) => {
                let name = if matches!(step, Step::Answer(_)) {
                    "answer"
                } else {
                    "fetched"
                };
                if let Some(at) = self.event_index(name) {
                    self.event(at, Value::text(text), &mut done);
                }
            }
            Step::StateIs(..) | Step::TextVisible(_) | Step::ButtonThere(_) | Step::NoTrap => {}
        }
        done
    }

    fn seen(&mut self, trap: Option<&str>) -> Result<Seen, String> {
        let program = self.vm.program();
        let mut states = Vec::with_capacity(program.states.len());
        for name in &program.states {
            let value = self.vm.state(name).ok_or("a state is gone")?;
            let h = value_hash(fnv(b"s"), value).ok_or("a state is too large to compare")?;
            states.push((name.clone(), h));
        }
        let view = view_hash(program, self.vm.view()).ok_or("the view is too large to compare")?;
        Ok(Seen {
            states,
            view,
            calls: core::mem::take(&mut self.host.calls),
            trap: trap.map_or(0, |t| fnv(t.as_bytes())),
        })
    }
}

fn shown(node: &Node) -> bool {
    node.widget != Widget::Dialog || node.args.first().is_some_and(Value::is_true)
}

/// What can be seen, in order; handlers and states by name, since their
/// numbers differ between versions.
fn view_hash(program: &Program, view: &[Node]) -> Option<u64> {
    let mut h = fnv(b"view");
    let mut nodes: Vec<Option<&Node>> = view.iter().rev().map(Some).collect();
    while let Some(node) = nodes.pop() {
        let Some(node) = node else {
            h = hash(h, b")");
            continue;
        };
        if !shown(node) {
            continue;
        }
        h = hash(h, &[b'(', node.widget as u8]);
        let params = WIDGETS
            .get(node.widget as usize)
            .map_or(&[][..], |w| w.params);
        for (param, arg) in params.iter().zip(&node.args) {
            let index = match arg {
                Value::Int(n) => usize::try_from(*n).ok(),
                _ => None,
            };
            let name = match (param, index) {
                (Param::Handler | Param::OptionalHandler, Some(i)) => {
                    program.events.get(i).map(|e| &e.name)
                }
                (Param::State, Some(i)) => program.states.get(i),
                _ => None,
            };
            h = match name {
                Some(name) => hash(hash(h, name.as_bytes()), b";"),
                None => value_hash(h, arg)?,
            };
        }
        nodes.push(None);
        nodes.extend(node.children.iter().rev().map(Some));
    }
    Some(h)
}

/// Something that can be tapped.
struct Pressable {
    label: String,
    handler: u16,
    argument: Value,
    /// Its place in its list.
    item: usize,
}

/// What can be tapped, buttons before list items as a tap on a label looks for
/// them, and the states that can be entered.
fn offered(states: usize, view: &[Node], limit: usize) -> (Vec<Pressable>, Vec<(Widget, usize)>) {
    let mut buttons = Vec::new();
    let mut listed = Vec::new();
    let mut inputs = Vec::new();
    let mut nodes: Vec<&Node> = view.iter().rev().collect();
    while let Some(node) = nodes.pop() {
        if !shown(node) {
            continue;
        }
        nodes.extend(node.children.iter().rev());
        let handler = match node.args.get(1) {
            Some(Value::Int(h)) => u16::try_from(*h).ok(),
            _ => None,
        };
        let mut button = |label: String| {
            if let Some(handler) = handler {
                buttons.push(Pressable {
                    argument: Value::text(&label),
                    label,
                    handler,
                    item: 0,
                });
            }
        };
        match (node.widget, node.args.first()) {
            (Widget::Button, Some(v)) => button(v.show(limit)),
            (Widget::Buttons, Some(Value::Text(words))) => {
                words.split_whitespace().for_each(|w| button(w.into()));
            }
            (Widget::Buttons, Some(Value::List(items))) => {
                items.iter().for_each(|i| button(i.show(limit)));
            }
            (Widget::List, Some(Value::List(items))) => {
                if let Some(handler) = handler {
                    listed.extend(items.iter().enumerate().map(|(item, v)| Pressable {
                        label: v.show(limit),
                        handler,
                        argument: v.clone(),
                        item,
                    }));
                }
            }
            (Widget::Input | Widget::Slider | Widget::Toggle, Some(Value::Int(at))) => {
                if let Ok(at) = usize::try_from(*at) {
                    if at < states {
                        inputs.push((node.widget, at));
                    }
                }
            }
            _ => {}
        }
    }
    buttons.append(&mut listed);
    (buttons, inputs)
}

/// The `place`-th thing labelled `label`.
fn find(view: &[Node], label: &str, place: usize, limit: usize) -> Option<Pressable> {
    offered(0, view, limit)
        .0
        .into_iter()
        .filter(|p| p.label == label)
        .nth(place)
}

fn derive_steps(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    seed: u64,
) -> (Vec<Step>, Vec<usize>) {
    let Ok(mut rig) = Rig::new(program, granted, limits) else {
        return (Vec::new(), Vec::new());
    };
    let mut steps: Vec<Step> = Vec::new();
    let mut places: Vec<usize> = Vec::new();
    let mut random = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        // xorshift64
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    let mut push = |rig: &mut Rig, step: Step, place: usize, steps: &mut Vec<Step>| {
        if steps.len() < MAX_DERIVED && rig.trial.spent <= MAX_SPENT / 4 {
            rig.step(&step, place);
            steps.push(step);
            places.push(place);
        }
    };
    // Twice over, so that the second round meets what the first one made.
    for _ in 0..2 {
        let mut entered_states = BTreeSet::new();
        let mut pressed = BTreeSet::new();
        loop {
            let before = steps.len();
            let (presses, inputs) = offered(program.states.len(), rig.vm.view(), limits.text);
            if let Some(&(widget, at)) = inputs.iter().find(|i| !entered_states.contains(&i.1)) {
                entered_states.insert(at);
                if let Some(name) = program.states.get(at) {
                    let number = 11 + next() % 89;
                    let value = match widget {
                        Widget::Input => Value::text(&number.to_string()),
                        Widget::Slider => Value::Int(number as i64),
                        _ => Value::Bool(next() % 2 == 0),
                    };
                    push(&mut rig, Step::Enter(name.clone(), value), 0, &mut steps);
                }
            } else {
                // Each button of a label, and the handlers behind them.
                let mut met: BTreeMap<&str, usize> = BTreeMap::new();
                let found = presses.iter().find_map(|p| {
                    let place = met.entry(&p.label).or_default();
                    let at = *place;
                    *place += 1;
                    let key = (p.label.clone(), at, p.handler);
                    (p.item < LIST_TAPS && !pressed.contains(&key)).then_some(key)
                });
                if let Some(key) = found {
                    let (label, place) = (key.0.clone(), key.1);
                    pressed.insert(key);
                    push(&mut rig, Step::Tap(label), place, &mut steps);
                }
            }
            if steps.len() == before {
                break;
            }
        }
        for event in &program.events {
            let step = match event.name.as_str() {
                "tick" => Step::Tick(3),
                "answer" => Step::Answer(format!("answer {}", next() % 1000)),
                "fetched" => Step::Fetched(format!("page {}", next() % 1000)),
                _ => continue,
            };
            push(&mut rig, step, 0, &mut steps);
        }
    }
    (steps, places)
}

/// Whether the run stays within `memory` bytes as it did within all of them.
fn fits(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    memory: usize,
    steps: &[Step],
    places: &[usize],
    refused: u32,
) -> bool {
    let limits = Limits { memory, ..limits };
    let Ok(mut rig) = Rig::new(program, granted, limits) else {
        return false;
    };
    for (at, step) in steps.iter().enumerate() {
        rig.step(step, places.get(at).copied().unwrap_or(0));
        if rig.refused > refused {
            return false;
        }
    }
    true
}

/// The most bytes a run holds, to within a 32nd: `seen` unless the machine
/// cannot do it in that. Looking between instructions misses what is held for
/// a few of them; the machine's own limit does not.
fn most_held(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    seen: usize,
    steps: &[Step],
    places: &[usize],
    refused: u32,
) -> usize {
    let room = |n: usize| n.saturating_add(n / 32 + 64).min(limits.memory);
    let fits = |memory| fits(program, granted, limits, memory, steps, places, refused);
    let mut low = room(seen);
    if low == limits.memory || fits(low) {
        return seen;
    }
    // Twice as much until it fits, then halving.
    let mut high = low;
    while high < limits.memory {
        high = high.saturating_mul(2).min(limits.memory);
        if high == limits.memory || fits(high) {
            break;
        }
        low = high;
    }
    while high > room(low) {
        let middle = low + (high - low) / 2;
        if fits(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

#[derive(Default)]
struct Tally {
    events: Vec<u64>,
    view: u64,
    total: u64,
    peak: usize,
}

impl Tally {
    fn add(&mut self, done: &Done) {
        self.view = self.view.saturating_add(done.view);
        // The view after an event is in both.
        self.total = self.total.saturating_add(done.event.unwrap_or(done.view));
        if let Some(event) = done.event {
            self.events.push(event);
        }
    }

    fn cost(mut self) -> Cost {
        self.events.sort_unstable();
        Cost {
            events: u32::try_from(self.events.len()).unwrap_or(u32::MAX),
            total: self.total,
            median: median(&self.events),
            worst: self.events.last().copied().unwrap_or(0),
            view: self.view,
            peak_memory: self.peak,
        }
    }
}

/// Runs the tests and the workload. The same input gives the same result; time,
/// energy and temperature are `None` until the platform sets them.
pub fn measure(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    workload: &Workload,
    trusted: &[TrustedTest],
) -> Metrics {
    let tests = trial(program, granted, limits, trusted);
    let mut out = Metrics {
        tested: tests.tested,
        trusted_given: u16::try_from(trusted.len()).unwrap_or(u16::MAX),
        failure: tests
            .first_failure
            .map(|why| without_test_words(&why, true)),
        uses: program.uses.clone(),
        widgets: tests.widgets,
        bytecode_size: to_bytes(program).len(),
        ..Metrics::default()
    };
    let (mut all, mut fresh) = (Tally::default(), Tally::default());
    let mut spent = 0u64;
    let scripts = workload
        .scripts
        .iter()
        .take(MAX_TRUSTED)
        .map(|s| (s, &[][..], false));
    let derived = (&workload.fresh, &workload.places[..], true);
    for (steps, places, is_fresh) in scripts.chain([derived]) {
        let mut rig = match Rig::new(program, granted, limits) {
            Ok(rig) => rig,
            Err(why) => {
                out.unmeasured = Some(why);
                break;
            }
        };
        out.start = rig.start;
        match rig.seen(None) {
            Ok(seen) => out.starts.push(seen),
            Err(why) => {
                out.unmeasured = Some(why);
                break;
            }
        }
        for (at, step) in steps.iter().enumerate() {
            let done = rig.step(step, places.get(at).copied().unwrap_or(0));
            all.add(&done);
            if is_fresh {
                fresh.add(&done);
            }
            out.widgets = out.widgets.max(rig.trial.widgets);
            if out.seen.len() == MAX_SEEN || spent.saturating_add(rig.trial.spent) > MAX_SPENT {
                out.unmeasured = Some(String::from("the workload is too long"));
                break;
            }
            match rig.seen(done.trap.as_deref()) {
                Ok(seen) => out.seen.push(seen),
                Err(why) => {
                    out.unmeasured = Some(why);
                    break;
                }
            }
        }
        spent = spent.saturating_add(rig.trial.spent);
        out.asked = out.asked.saturating_add(rig.host.asked);
        if rig.host.unknown {
            out.unmeasured = Some(String::from("a call is too large to compare"));
        }
        if out.unmeasured.is_some() {
            break;
        }
        let peak = most_held(
            program,
            granted,
            limits,
            rig.peak,
            steps,
            places,
            rig.refused,
        );
        all.peak = all.peak.max(peak);
        if is_fresh {
            fresh.peak = fresh.peak.max(peak);
        }
    }
    out.cost = all.cost();
    out.fresh = fresh.cost();
    out
}

/// Holds the parent's own tests against the candidate: each must be there
/// unchanged, and pass.
pub fn parent_tests(parent: &str, candidate: &str, granted: &[Use], limits: Limits) -> ParentTests {
    let old = parse(parent).app;
    let mut new = parse(candidate).app;
    let missing: Vec<String> = old
        .tests
        .iter()
        .filter(|t| !new.tests.contains(t))
        .map(|t| t.name.clone())
        .collect();
    let run = u16::try_from(old.tests.len()).unwrap_or(u16::MAX);
    new.tests = old.tests;
    let failed = match compile(&print(&new)) {
        Err(found) => Some(found.first().map_or_else(
            || String::from("they do not compile against it"),
            ToString::to_string,
        )),
        Ok(program) => {
            let result = trial(&Rc::new(program), granted, limits, &[]);
            (!result.passed()).then(|| {
                result
                    .first_failure
                    .unwrap_or_else(|| String::from("a test failed"))
            })
        }
    };
    ParentTests {
        run,
        missing,
        failed,
    }
}

// ---- the verdict ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// By how many percent the objective's number is better.
    Promote {
        gain: u32,
    },
    Reject {
        why: String,
    },
}

/// What was asked beyond the objective.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    /// A changed feature was asked for: results may differ from the parent's.
    pub behaviour_may_change: bool,
}

/// [`compare_with`] the strict rules.
pub fn compare(objective: Objective, before: &Metrics, after: &Metrics) -> Verdict {
    compare_with(objective, Rules::default(), before, after)
}

fn failures(m: &Metrics) -> u64 {
    let tests = u64::from(m.tested.own_failed) + u64::from(m.tested.trusted_failed);
    tests.max(u64::from(m.failure.is_some()))
}

/// Why nothing can be said of `objective`, if so.
pub fn unmeasurable(objective: Objective, parent: &Metrics) -> Option<String> {
    let no = match objective {
        Objective::Energy if parent.energy_uj.is_none() => "energy is not measured here",
        Objective::InferenceCost if parent.asked == 0 => "the app asks the model nothing",
        Objective::Correctness if failures(parent) == 0 => "no test of it fails",
        Objective::Latency if parent.cost.events == 0 => "nothing in it takes an event",
        Objective::Instructions if parent.cost.total == 0 => "it runs nothing",
        _ => return None,
    };
    Some(String::from(no))
}

/// By how many percent `after` is less than `before`.
fn gain(before: u64, after: u64) -> u64 {
    if after >= before {
        return 0;
    }
    ((u128::from(before - after) * 100) / u128::from(before)) as u64
}

fn worse(before: u64, after: u64, slack: u64) -> bool {
    let most = u128::from(before) * u128::from(100 + MAX_LOSS) / 100;
    u128::from(after) > most.max(u128::from(before) + u128::from(slack))
}

/// Both measured times, if there are two.
fn times(before: &Metrics, after: &Metrics) -> Option<(Timing, Timing)> {
    let (a, b) = (before.timing?, after.timing?);
    (a.repeats >= MIN_REPEATS && b.repeats >= MIN_REPEATS).then_some((a, b))
}

/// Whether `b` asks nothing that `a` does not, or for the same in order.
fn same_calls(objective: Objective, a: &Seen, b: &Seen) -> bool {
    if objective == Objective::InferenceCost {
        // Asking less is the point; asking anything new is not.
        b.calls.iter().all(|c| a.calls.contains(c))
    } else {
        a.calls == b.calls
    }
}

fn check_results(objective: Objective, before: &Metrics, after: &Metrics) -> Result<(), String> {
    if before.starts.len() != after.starts.len() {
        return Err(String::from("its results differ from the parent's"));
    }
    for (a, b) in before.starts.iter().zip(&after.starts) {
        let what = if a.view != b.view {
            "the first view differs"
        } else if a.states.iter().any(|s| !b.states.contains(s)) {
            "a first state differs"
        } else if !same_calls(objective, a, b) {
            "it asks the platform for something else at the start"
        } else {
            continue;
        };
        return Err(format!("{what} from the parent's"));
    }
    if before.seen.len() != after.seen.len() {
        return Err(String::from("its results differ from the parent's"));
    }
    for (step, (a, b)) in before.seen.iter().zip(&after.seen).enumerate() {
        let what = if a.trap != b.trap {
            "one of them fails"
        } else if a.view != b.view {
            "the view differs"
        } else if a.states.iter().any(|s| !b.states.contains(s)) {
            "a state differs"
        } else if !same_calls(objective, a, b) {
            "it asks the platform for something else"
        } else {
            continue;
        };
        return Err(format!(
            "after step {} of the workload {what} from the parent's",
            step + 1
        ));
    }
    Ok(())
}

fn judge(
    objective: Objective,
    rules: Rules,
    before: &Metrics,
    after: &Metrics,
) -> Result<u64, String> {
    // Right first.
    if let Some(why) = after.unmeasured.as_ref().or(before.unmeasured.as_ref()) {
        return Err(format!("it cannot be measured: {why}"));
    }
    if let Some(why) = &after.failure {
        return Err(why.clone());
    }
    if !after.tested.all_passed() || after.tested.trusted_passed != after.trusted_given {
        return Err(String::from("not every test passed"));
    }
    if after.uses.iter().any(|u| !before.uses.contains(u)) {
        return Err(String::from("it asks for a use the parent does not"));
    }
    let Some(tests) = &after.parent_tests else {
        return Err(String::from("the parent's tests were not run on it"));
    };
    if let Some(name) = tests.missing.first() {
        return Err(format!("the test \"{name}\" is gone or changed"));
    }
    if let Some(why) = &tests.failed {
        return Err(format!("the parent's tests fail on it: {why}"));
    }
    if objective != Objective::Correctness && !rules.behaviour_may_change {
        check_results(objective, before, after)?;
    }
    if let Some(why) = unmeasurable(objective, before) {
        return Err(format!("{} cannot be judged: {why}", objective.name()));
    }
    // Doing less of the workload is not doing it better.
    if objective != Objective::Correctness {
        let failed_anew = before.seen.iter().zip(&after.seen);
        if failed_anew
            .into_iter()
            .any(|(a, b)| a.trap == 0 && b.trap != 0)
        {
            return Err(String::from("it fails where the parent does not"));
        }
        if after.cost.events < before.cost.events || after.fresh.events < before.fresh.events {
            return Err(String::from("it runs less of the workload than the parent"));
        }
    }

    // Better second.
    let timed = times(before, after);
    let number = |a: u64, b: u64, what: &str| -> Result<u64, String> {
        let found = gain(a, b);
        if found < MIN_GAIN {
            return Err(format!(
                "no gain: {what} {a} before, {b} after; {MIN_GAIN} % less is needed"
            ));
        }
        Ok(found)
    };
    // The gain must show on the derived steps too, which no test names.
    let fresh = |a: u64, b: u64| -> Result<(), String> {
        if before.fresh.events > 0 && gain(a, b) < MIN_GAIN {
            return Err(format!(
                "the gain does not show on inputs no test names: {a} before, {b} after"
            ));
        }
        Ok(())
    };
    let found = match objective {
        Objective::Latency => {
            let found = match timed {
                Some((a, b)) => {
                    let spread = a.spread_ns.max(b.spread_ns);
                    if a.median_ns.saturating_sub(b.median_ns) <= spread {
                        return Err(String::from("the measured times do not differ"));
                    }
                    number(a.median_ns, b.median_ns, "ns")?
                }
                None => number(
                    before.cost.worst,
                    after.cost.worst,
                    "instructions of the worst event (not timed)",
                )?,
            };
            fresh(before.fresh.worst, after.fresh.worst)?;
            found
        }
        Objective::Memory => {
            let (a, b) = (before.cost.peak_memory, after.cost.peak_memory);
            let found = number(a as u64, b as u64, "peak bytes")?;
            fresh(
                before.fresh.peak_memory as u64,
                after.fresh.peak_memory as u64,
            )?;
            found
        }
        Objective::Instructions => {
            let found = number(before.cost.total, after.cost.total, "instructions")?;
            fresh(before.fresh.total, after.fresh.total)?;
            found
        }
        Objective::Responsiveness => {
            let found = number(before.cost.view, after.cost.view, "instructions of views")?;
            fresh(before.fresh.view, after.fresh.view)?;
            found
        }
        Objective::Correctness => number(failures(before), failures(after), "failures")?,
        Objective::Energy => match (before.energy_uj, after.energy_uj) {
            (Some(a), Some(b)) => number(a, b, "microjoules")?,
            _ => return Err(String::from("energy was not measured of both")),
        },
        Objective::InferenceCost => number(before.asked, after.asked, "bytes asked")?,
    };

    // Nothing else much worse.
    let (a, b) = (&before.cost, &after.cost);
    let others = [
        (
            "instructions of the start",
            before.start,
            after.start,
            SLACK_INSTRUCTIONS,
        ),
        (
            "median instructions",
            a.median,
            b.median,
            SLACK_INSTRUCTIONS,
        ),
        ("worst instructions", a.worst, b.worst, SLACK_INSTRUCTIONS),
        ("instructions", a.total, b.total, SLACK_INSTRUCTIONS),
        ("instructions of views", a.view, b.view, SLACK_INSTRUCTIONS),
        (
            "peak bytes",
            a.peak_memory as u64,
            b.peak_memory as u64,
            SLACK_BYTES,
        ),
        (
            "bytecode bytes",
            before.bytecode_size as u64,
            after.bytecode_size as u64,
            SLACK_BYTES,
        ),
        ("widgets", before.widgets as u64, after.widgets as u64, 8),
        ("bytes asked", before.asked, after.asked, 0),
    ];
    for (what, a, b, slack) in others {
        // A wrong parent may have stopped early: its numbers bound nothing
        // that it did not do.
        if objective == Objective::Correctness && a == 0 {
            continue;
        }
        if worse(a, b, slack) {
            return Err(format!("{what} got worse: {a} before, {b} after"));
        }
    }
    if let Some((a, b)) = timed {
        if worse(a.median_ns, b.median_ns, a.spread_ns.max(b.spread_ns)) {
            return Err(format!(
                "the time got worse: {} ns before, {} ns after",
                a.median_ns, b.median_ns
            ));
        }
    }
    if let (Some(a), Some(b)) = (before.energy_uj, after.energy_uj) {
        if worse(a, b, 0) {
            return Err(String::from("energy got worse"));
        }
    }
    Ok(found)
}

/// Every hard condition first, then the objective's number.
pub fn compare_with(
    objective: Objective,
    rules: Rules,
    before: &Metrics,
    after: &Metrics,
) -> Verdict {
    match judge(objective, rules, before, after) {
        Ok(gain) => Verdict::Promote {
            gain: u32::try_from(gain).unwrap_or(u32::MAX),
        },
        Err(why) => Verdict::Reject { why },
    }
}

/// Where instructions go.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotSpot {
    /// The function or handler.
    pub function: String,
    /// In the source; from 1.
    pub line: u32,
    /// Of the worst event's instructions.
    pub percent: u8,
}

/// An event to sample: its cost, handler, argument and the states before it.
type Sampled = (u64, u16, Value, Vec<(String, Value)>);

/// Samples of one event.
const SAMPLES: u64 = 32;

/// Finds the worst event of the workload's derived part, then runs it again
/// with its fuel cut at 32 evenly spaced points: the line the machine stops at
/// is a sample of where the instructions go. Empty if there is nothing to
/// sample.
pub fn hot_spots(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    workload: &Workload,
) -> Vec<HotSpot> {
    let Ok(mut rig) = Rig::new(program, granted, limits) else {
        return Vec::new();
    };
    // The worst tap, with the states from just before it.
    let mut worst: Option<Sampled> = None;
    for (at, step) in workload.fresh.iter().enumerate() {
        let place = workload.places.get(at).copied().unwrap_or(0);
        if let Step::Tap(label) = step {
            if let Some(press) = find(rig.vm.view(), label, place, limits.text) {
                let states = program
                    .states
                    .iter()
                    .filter_map(|n| Some((n.clone(), rig.vm.state(n)?.clone())))
                    .collect();
                let done = rig.step(step, place);
                let cost = done.event.unwrap_or(0).saturating_sub(done.view);
                if worst.as_ref().is_none_or(|w| cost > w.0) {
                    worst = Some((cost, press.handler, press.argument, states));
                }
                continue;
            }
        }
        rig.step(step, place);
        if rig.trial.spent > MAX_SPENT / 4 {
            break;
        }
    }
    let Some((cost, handler, argument, states)) = worst else {
        return Vec::new();
    };
    let mut found: Vec<(String, u32, u64)> = Vec::new();
    let mut taken = 0u64;
    for sample in 0..SAMPLES {
        let fuel = (cost.saturating_mul(2 * sample + 1) / (2 * SAMPLES)).max(1);
        let cut = Limits { fuel, ..limits };
        let Ok(mut vm) = Vm::new(Rc::clone(program), granted, cut) else {
            break;
        };
        let (mut host, mut unused) = (Script::default(), Trial::default());
        // With little fuel the setup itself may not fit; no sample then.
        if run_entry(&mut vm, &mut host, Entry::Init, Value::None, &mut unused).is_err() {
            continue;
        }
        for (at, (_, value)) in states.iter().enumerate() {
            vm.set_state(at, value.clone());
        }
        vm.start(Entry::Event(handler), argument.clone());
        let stopped = loop {
            match vm.run(u64::MAX, &mut host) {
                Run::Done => break None,
                Run::Paused => {}
                Run::Trapped(trap) => break Some(trap),
            }
        };
        let Some(trap) = stopped else {
            continue;
        };
        taken += 1;
        match found
            .iter_mut()
            .find(|f| f.0 == trap.function && f.1 == trap.line)
        {
            Some(f) => f.2 += 1,
            None => found.push((trap.function, trap.line, 1)),
        }
    }
    found.sort_by(|a, b| b.2.cmp(&a.2).then(a.1.cmp(&b.1)));
    found
        .into_iter()
        .take(4)
        .map(|(function, line, n)| HotSpot {
            function,
            line,
            percent: (n * 100 / taken.max(1)) as u8,
        })
        .collect()
}
