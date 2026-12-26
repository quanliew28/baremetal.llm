//! Runs an app where nobody sees it: its own tests, the trusted ones, and
//! measurements that do not depend on the clock.
//!
//! The host here is scripted: nothing reaches the device or the network, the
//! clock is virtual, and every limit of the machine holds as in use.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::json;
use applang::builtins::HostCall;
use applang::program::{Program, Use};
use applang::verify::to_bytes;
use applang::vm::{Entry, Fault, Host, Limits, Node, Run, Trap, Vm};
use applang::widgets::Widget;
use applang::Value;

use crate::model::Tested;

/// Steps of one trusted test, and ticks of one step.
pub const MAX_STEPS: usize = 256;
pub const MAX_TICKS: u32 = 1000;
/// Trusted tests run of one app.
pub const MAX_TRUSTED: usize = 64;
/// Ticks of the health check.
const HEALTH_TICKS: u32 = 3;
/// Instructions everything tried for one new version may use together, unless
/// [`crate::manager::Config::test_fuel`] says else. [`trial`] is held to it.
pub const TEST_FUEL: u64 = 3_000_000;
const SLICE: u64 = 1 << 20;
const TICK_NS: u64 = 100_000_000;

/// One thing a trusted test does or expects.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Presses the button, or else the list item, with this label.
    Tap(String),
    /// As the user would in the input, slider or toggle bound to the state.
    Enter(String, Value),
    Tick(u32),
    /// Seconds on the virtual clock.
    Clock(f64),
    /// The reply to `ask`.
    Answer(String),
    /// The reply to `fetch`.
    Fetched(String),
    StateIs(String, Value),
    /// Some text of the view holds this.
    TextVisible(String),
    ButtonThere(String),
    /// No step so far trapped; every trap fails a test anyway.
    NoTrap,
}

/// A test the app does not know of. Kept apart from the app's source.
#[derive(Clone, Debug, PartialEq)]
pub struct TrustedTest {
    pub name: String,
    pub steps: Vec<Step>,
}

impl TrustedTest {
    /// One step a line; empty lines and lines starting with `#` are skipped.
    ///
    /// ```text
    /// tap 7
    /// enter seconds 30
    /// tick 5
    /// clock 12.5
    /// answer some words
    /// fetched some words
    /// expect state shown "5"
    /// expect text Notes
    /// expect button Save
    /// expect no-trap
    /// ```
    /// Values are written as JSON, with `none` for `null`.
    pub fn parse(name: &str, text: &str) -> Result<Self, String> {
        let mut steps = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if steps.len() == MAX_STEPS {
                return Err(format!("more than {MAX_STEPS} steps"));
            }
            let step =
                parse_step(line).ok_or_else(|| format!("line {}: not a step", number + 1))?;
            steps.push(step);
        }
        Ok(Self {
            name: name.to_string(),
            steps,
        })
    }
}

fn word(line: &str) -> (&str, &str) {
    match line.split_once(char::is_whitespace) {
        Some((first, rest)) => (first, rest.trim_start()),
        None => (line, ""),
    }
}

fn parse_step(line: &str) -> Option<Step> {
    let (verb, rest) = word(line);
    let given = |text: &str| (!text.is_empty()).then(|| text.to_string());
    Some(match verb {
        "tap" => Step::Tap(given(rest)?),
        "enter" => {
            let (state, value) = word(rest);
            Step::Enter(given(state)?, parse_value(value)?)
        }
        "tick" => Step::Tick(rest.parse().ok().filter(|&n| n <= MAX_TICKS)?),
        "clock" => Step::Clock(rest.parse().ok().filter(|n: &f64| n.is_finite())?),
        "answer" => Step::Answer(rest.to_string()),
        "fetched" => Step::Fetched(rest.to_string()),
        "expect" => {
            let (what, rest) = word(rest);
            match what {
                "state" => {
                    let (state, value) = word(rest);
                    Step::StateIs(given(state)?, parse_value(value)?)
                }
                "text" => Step::TextVisible(given(rest)?),
                "button" => Step::ButtonThere(given(rest)?),
                "no-trap" if rest.is_empty() => Step::NoTrap,
                _ => return None,
            }
        }
        _ => return None,
    })
}

fn parse_value(text: &str) -> Option<Value> {
    if text == "none" {
        return Some(Value::None);
    }
    from_json(&json::parse(text.as_bytes()).ok()?)
}

/// The parser bounds the depth.
fn from_json(value: &json::Value) -> Option<Value> {
    Some(match value {
        json::Value::Null => Value::None,
        json::Value::Bool(b) => Value::Bool(*b),
        json::Value::Int(n) => Value::Int(i64::try_from(*n).ok()?),
        json::Value::Float(n) => Value::Float(*n),
        json::Value::Text(t) => Value::text(t),
        json::Value::Array(items) => Value::list(
            items
                .iter()
                .map(from_json)
                .collect::<Option<Vec<Value>>>()?,
        ),
        json::Value::Object(members) => Value::Map(Rc::new(
            members
                .iter()
                .map(|(k, v)| Some((Rc::from(k.as_str()), from_json(v)?)))
                .collect::<Option<Vec<_>>>()?,
        )),
    })
}

/// What a test run found.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trial {
    pub tested: Tested,
    /// Instructions of everything that ran.
    pub spent: u64,
    /// The most bytes one machine held.
    pub peak_memory: usize,
    /// The most widgets one view had.
    pub widgets: usize,
    pub bytecode_size: usize,
    /// What went wrong first: a test, or the health check.
    pub first_failure: Option<String>,
    /// The most `spent` may come to.
    pub(crate) budget: Option<u64>,
}

impl Trial {
    /// Every test passed and the health check did.
    pub fn passed(&self) -> bool {
        self.first_failure.is_none() && self.tested.all_passed()
    }

    fn fail(&mut self, what: impl FnOnce() -> String) {
        if self.first_failure.is_none() {
            self.first_failure = Some(what());
        }
    }

    /// Its instructions are used up: nothing more is run.
    fn over(&self) -> bool {
        self.budget.is_some_and(|most| self.spent > most)
    }

    /// Why an entry of this trial stopped.
    pub(crate) fn why(&self, trap: &Trap) -> String {
        match self.budget {
            Some(most) if self.over() => {
                format!("the tests together take more than {most} instructions")
            }
            _ => trap_text(trap),
        }
    }

    pub(crate) fn measure(&mut self, vm: &Vm) {
        self.peak_memory = self.peak_memory.max(vm.memory().1);
        self.widgets = self.widgets.max(count(vm.view()));
    }
}

fn count(view: &[Node]) -> usize {
    let mut nodes: Vec<&Node> = view.iter().collect();
    let mut n = 0;
    while let Some(node) = nodes.pop() {
        n += 1;
        nodes.extend(node.children.iter());
    }
    n
}

/// The platform of a trial.
#[derive(Debug, Default)]
pub(crate) struct Script {
    pub now_ns: u64,
}

impl Host for Script {
    fn call(&mut self, call: HostCall, _: &[Value]) -> Result<Value, String> {
        Ok(match call {
            HostCall::Now => Value::Float(self.now_ns as f64 / 1e9),
            HostCall::Temperature => Value::Float(40.0),
            HostCall::Battery => Value::Int(80),
            HostCall::MemoryUsed => Value::Int(1 << 30),
            HostCall::MemoryTotal => Value::Int(8 << 30),
            HostCall::Ask | HostCall::Fetch => Value::None,
        })
    }
}

pub(crate) fn trap_text(trap: &Trap) -> String {
    format!(
        "{:?} at line {} in {}",
        trap.fault, trap.line, trap.function
    )
}

/// Runs one entry to its end, adding what it used to `trial`; stopped if
/// that passes the trial's budget.
pub(crate) fn run_entry(
    vm: &mut Vm,
    host: &mut dyn Host,
    entry: Entry,
    argument: Value,
    trial: &mut Trial,
) -> Result<(), Trap> {
    let spent_out = || Trap {
        fault: Fault::OutOfFuel,
        line: 0,
        function: String::new(),
    };
    let left = trial.budget.map(|most| most.saturating_sub(trial.spent));
    if trial.over() || left == Some(0) {
        trial.spent = trial.budget.map_or(trial.spent, |m| m.saturating_add(1));
        return Err(spent_out());
    }
    vm.start(entry, argument);
    let result = loop {
        let slice = left.map_or(SLICE, |left| {
            SLICE.min(left.saturating_sub(vm.spent()).saturating_add(1))
        });
        match vm.run(slice, host) {
            Run::Done => break Ok(()),
            Run::Paused if left.is_some_and(|left| vm.spent() > left) => {
                break Err(spent_out());
            }
            Run::Paused => {}
            Run::Trapped(trap) => break Err(trap),
        }
    };
    trial.spent = trial.spent.saturating_add(vm.spent());
    trial.measure(vm);
    vm.cancel();
    if trial.over() {
        return Err(spent_out());
    }
    result
}

/// What pressing something does.
pub(crate) struct Press {
    /// Index in [`Program::events`].
    pub handler: u16,
    pub argument: Value,
}

fn shown(node: &Node) -> bool {
    node.widget != Widget::Dialog || node.args.first().is_some_and(Value::is_true)
}

/// The nodes that can be seen, in the order of the view.
fn visible(view: &[Node]) -> Vec<&Node> {
    let mut out = Vec::new();
    let mut nodes: Vec<&Node> = view.iter().rev().collect();
    while let Some(node) = nodes.pop() {
        if shown(node) {
            nodes.extend(node.children.iter().rev());
            out.push(node);
        }
    }
    out
}

/// What a tap on `label` does: buttons first, then list items, as in a test
/// of the app itself.
pub(crate) fn find_press(view: &[Node], label: &str, limit: usize) -> Option<Press> {
    let nodes = visible(view);
    let handler = |node: &Node| match node.args.get(1) {
        Some(Value::Int(h)) => u16::try_from(*h).ok(),
        _ => None,
    };
    for node in &nodes {
        let Some(first) = node.args.first() else {
            continue;
        };
        let hit = match (node.widget, first) {
            (Widget::Button, v) => v.show(limit) == label,
            (Widget::Buttons, Value::Text(words)) => words.split_whitespace().any(|w| w == label),
            (Widget::Buttons, Value::List(items)) => items.iter().any(|i| i.show(limit) == label),
            _ => false,
        };
        if let (true, Some(handler)) = (hit, handler(node)) {
            return Some(Press {
                handler,
                argument: Value::text(label),
            });
        }
    }
    for node in &nodes {
        if let (Widget::List, Some(Value::List(items))) = (node.widget, node.args.first()) {
            let item = items.iter().find(|i| i.show(limit) == label);
            if let (Some(item), Some(handler)) = (item, handler(node)) {
                return Some(Press {
                    handler,
                    argument: item.clone(),
                });
            }
        }
    }
    None
}

/// What the input, slider or toggle bound to state `index` would store.
pub(crate) fn entered(view: &[Node], index: usize, value: &Value) -> Option<Value> {
    let node = visible(view).into_iter().find(|n| {
        matches!(n.widget, Widget::Input | Widget::Slider | Widget::Toggle)
            && n.args.first() == Some(&Value::Int(index as i64))
    })?;
    let number = |v: &Value| match v {
        Value::Int(n) => Some(*n as f64),
        Value::Float(n) => Some(*n),
        _ => None,
    };
    match node.widget {
        Widget::Input => match value {
            Value::Text(_) => Some(value.clone()),
            Value::Int(_) | Value::Float(_) => Some(Value::text(&value.show(64))),
            _ => None,
        },
        Widget::Slider => {
            let (low, high) = (number(node.args.get(1)?)?, number(node.args.get(2)?)?);
            let mut n = number(value)?.max(low).min(high);
            let step = node.args.get(3).and_then(number).filter(|s| *s > 0.0);
            if let Some(step) = step {
                // Nearest step from the low end; `as` saturates.
                let steps = ((n - low) / step + 0.5) as u64;
                n = (low + steps as f64 * step).min(high);
            }
            let whole = [node.args.get(1), node.args.get(2)]
                .iter()
                .all(|a| matches!(a, Some(Value::Int(_))))
                && !matches!(node.args.get(3), Some(Value::Float(_)));
            Some(if whole {
                Value::Int(n as i64)
            } else {
                Value::Float(n)
            })
        }
        _ => Some(Value::Bool(value.is_true())),
    }
}

/// Some text of the view holds `wanted`.
fn text_visible(view: &[Node], wanted: &str, limit: usize) -> bool {
    visible(view).into_iter().any(|node| {
        let args = match node.widget {
            Widget::Text
            | Widget::Title
            | Widget::Button
            | Widget::Buttons
            | Widget::List
            | Widget::Table => node.args.first(),
            Widget::Input => return false,
            Widget::Toggle => node.args.get(1),
            Widget::Label => node.args.get(2),
            Widget::Card => node.args.first(),
            Widget::Dialog => node.args.get(1),
            _ => None,
        };
        args.is_some_and(|a| *a != Value::None && a.show(limit).contains(wanted))
    })
}

/// Equal by worth: `2` is `2.0`.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(a), Value::Float(b)) | (Value::Float(b), Value::Int(a)) => *a as f64 == *b,
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| same(a, b))
        }
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.iter().any(|(k2, v2)| k == k2 && same(v, v2)))
        }
        _ => a == b,
    }
}

/// One app under test.
struct Bench {
    vm: Vm,
    host: Script,
}

impl Bench {
    fn run(&mut self, entry: Entry, argument: Value, trial: &mut Trial) -> Result<(), String> {
        run_entry(&mut self.vm, &mut self.host, entry, argument, trial).map_err(|t| trial.why(&t))
    }

    fn view(&mut self, trial: &mut Trial) -> Result<(), String> {
        self.run(Entry::View, Value::None, trial)
    }

    /// The event of this name, if the app has one.
    fn event(&mut self, name: &str, argument: Value, trial: &mut Trial) -> Result<(), String> {
        let at = self.vm.program().events.iter().position(|e| e.name == name);
        match at {
            Some(at) => self.run(Entry::Event(at as u16), argument, trial),
            None => Ok(()),
        }
    }

    fn tick(&mut self, times: u32, trial: &mut Trial) -> Result<(), String> {
        for _ in 0..times {
            self.host.now_ns = self.host.now_ns.saturating_add(TICK_NS);
            self.event("tick", Value::None, trial)?;
            self.view(trial)?;
        }
        Ok(())
    }

    fn state_index(&self, name: &str) -> Result<usize, String> {
        self.vm
            .program()
            .states
            .iter()
            .position(|s| s == name)
            .ok_or_else(|| format!("there is no state \"{name}\""))
    }

    fn step(&mut self, step: &Step, trial: &mut Trial) -> Result<(), String> {
        let limit = self.vm.limits().text;
        match step {
            Step::Tap(label) => {
                let press = find_press(self.vm.view(), label, limit)
                    .ok_or_else(|| format!("there is no button \"{label}\""))?;
                self.run(Entry::Event(press.handler), press.argument, trial)?;
            }
            Step::Enter(name, value) => {
                let at = self.state_index(name)?;
                let value = entered(self.vm.view(), at, value)
                    .ok_or_else(|| format!("nothing takes that for \"{name}\""))?;
                if !self.vm.set_state(at, value) {
                    return Err(format!("\"{name}\" cannot hold that"));
                }
            }
            Step::Tick(times) => return self.tick((*times).min(MAX_TICKS), trial),
            Step::Clock(seconds) => {
                self.host.now_ns = (seconds * 1e9) as u64;
            }
            Step::Answer(text) => self.event("answer", Value::text(text), trial)?,
            Step::Fetched(text) => self.event("fetched", Value::text(text), trial)?,
            Step::StateIs(name, wanted) => {
                let got = self.vm.state(name).ok_or("no such state")?;
                if !same(got, wanted) {
                    return Err(format!(
                        "\"{name}\" is {}, not {}",
                        got.show(60),
                        wanted.show(60)
                    ));
                }
                return Ok(());
            }
            Step::TextVisible(text) => {
                return text_visible(self.vm.view(), text, limit)
                    .then_some(())
                    .ok_or_else(|| format!("the view does not show \"{text}\""));
            }
            Step::ButtonThere(label) => {
                return find_press(self.vm.view(), label, limit)
                    .map(|_| ())
                    .ok_or_else(|| format!("there is no button \"{label}\""));
            }
            Step::NoTrap => return Ok(()),
        }
        self.view(trial)
    }
}

fn bench(program: &Rc<Program>, granted: &[Use], limits: Limits) -> Result<Bench, String> {
    let vm = Vm::new(Rc::clone(program), granted, limits)
        .map_err(|e| format!("the program is refused: {e:?}"))?;
    Ok(Bench {
        vm,
        host: Script::default(),
    })
}

/// States by name.
pub(crate) type States = Vec<(String, Value)>;

/// Starts the app, puts `states` in, shows it and ticks it.
pub(crate) fn health(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    states: &States,
    trial: &mut Trial,
) -> Result<(), String> {
    let mut bench = bench(program, granted, limits)?;
    bench.run(Entry::Init, Value::None, trial)?;
    for (name, value) in states {
        let at = bench.state_index(name)?;
        if !bench.vm.set_state(at, value.clone()) {
            return Err(format!("the kept state \"{name}\" does not fit"));
        }
    }
    bench.view(trial)?;
    bench.tick(HEALTH_TICKS, trial)
}

fn trusted_test(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    test: &TrustedTest,
    trial: &mut Trial,
) -> Result<(), String> {
    if test.steps.len() > MAX_STEPS {
        return Err(String::from("too many steps"));
    }
    let mut bench = bench(program, granted, limits)?;
    bench.run(Entry::Init, Value::None, trial)?;
    bench.view(trial)?;
    for (at, step) in test.steps.iter().enumerate() {
        bench
            .step(step, trial)
            .map_err(|why| format!("step {}: {why}", at + 1))?;
    }
    Ok(())
}

/// The app's own tests, the health check with `states` (states of an earlier
/// version, carried over), and the trusted tests, all within `fuel`
/// instructions. What is not reached is counted neither passed nor failed.
pub(crate) fn examine(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    trusted: &[TrustedTest],
    states: &States,
    fuel: u64,
) -> Trial {
    let mut trial = Trial {
        budget: Some(fuel),
        bytecode_size: to_bytes(program).len(),
        ..Trial::default()
    };
    for (index, test) in program.tests.iter().enumerate() {
        if trial.over() {
            break;
        }
        let result = bench(program, granted, limits)
            .and_then(|mut b| b.run(Entry::Test(index as u16), Value::None, &mut trial));
        match result {
            Ok(()) => trial.tested.own_passed = trial.tested.own_passed.saturating_add(1),
            Err(why) => {
                trial.tested.own_failed = trial.tested.own_failed.saturating_add(1);
                trial.fail(|| format!("test \"{}\": {why}", test.name));
            }
        }
    }
    if !trial.over() {
        if let Err(why) = health(program, granted, limits, states, &mut trial) {
            trial.fail(|| format!("health check: {why}"));
        }
    }
    for test in trusted.iter().take(MAX_TRUSTED) {
        if trial.over() {
            break;
        }
        match trusted_test(program, granted, limits, test, &mut trial) {
            Ok(()) => trial.tested.trusted_passed = trial.tested.trusted_passed.saturating_add(1),
            Err(why) => {
                trial.tested.trusted_failed = trial.tested.trusted_failed.saturating_add(1);
                trial.fail(|| format!("trusted test \"{}\": {why}", test.name));
            }
        }
    }
    trial
}

/// Runs the app's own tests, the health check and the trusted tests. The same
/// input gives the same report. All of it may use [`TEST_FUEL`] instructions.
pub fn trial(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    trusted: &[TrustedTest],
) -> Trial {
    let granted: Vec<Use> = granted
        .iter()
        .copied()
        .filter(|u| program.uses.contains(u))
        .collect();
    examine(program, &granted, limits, trusted, &Vec::new(), TEST_FUEL)
}
