//! Saved workflows: a named list of tool calls, run again without a model.
//!
//! A workflow is made from a finished agent run ([`from_history`]) or written
//! by hand in its text form ([`Workflow::parse`]). It reaches the outside only
//! through the agent's [`Registry`], with what the caller grants at the start
//! and never more than the workflow's own `may` line. See
//! `docs/self-evolution/WORKFLOWS.md`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use agent::history::{History, MAX_RECORDS};
use agent::json;
use agent::policy::Caps;
use agent::registry::Registry;
use agent::schema::{self, Kind};
use agent::tools::{Effect, ToolError, ToolSpec, Work};
use agent::Value;
use persist::SlotStore;
use storage_api::{FileStore, StorageError};

use crate::experience::clean;
use crate::experience::codec::{open, seal, Bad, Reader, Writer};
use crate::model::{AppId, MAX_ID};

/// Steps of one workflow.
pub const MAX_STEPS: usize = 16;
/// Values asked for at a start.
pub const MAX_INPUTS: usize = 8;
/// Arguments of one step.
pub const MAX_ARGS: usize = 16;
/// Bytes of the text form.
pub const MAX_TEXT: usize = 16 * 1024;
/// Bytes of one fixed or given value.
pub const MAX_VALUE: usize = 4 * 1024;
/// Bytes of a step's result that later steps can read.
pub const MAX_RESULT: usize = 8 * 1024;
pub const MAX_RETRIES: u8 = 3;
/// The longest a run may be allowed, pauses for the user not counted.
pub const MAX_SECONDS: u32 = 600;
/// Workflows kept at once.
pub const MAX_WORKFLOWS: usize = 32;

const MAX_NAME: usize = 64;
const MAX_PATH: usize = 4;
const MAX_DEPTH: usize = 8;
/// Of a result or error in the record of a run.
const SHORT: usize = 200;
pub(crate) const DIR: &str = "workflow";
const MAGIC: [u8; 4] = *b"BMWF";
const FORMAT: u16 = 1;
const HEADER: &str = "workflow 1";

const CAPS: [Caps; 15] = [
    Caps::READ_SYSTEM,
    Caps::READ_APPS,
    Caps::DRAFT_APPS,
    Caps::ACTIVATE_APPS,
    Caps::READ_MEMORY,
    Caps::WRITE_MEMORY,
    Caps::RUN_BENCHMARK,
    Caps::READ_PLANS,
    Caps::TRY_PLANS,
    Caps::DRAW,
    Caps::INPUT,
    Caps::TIME,
    Caps::OWN_STORAGE,
    Caps::INFERENCE,
    Caps::NETWORK,
];

/// Where an argument comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    Fixed(Value),
    /// Given by the user at the start.
    Input(String),
    /// A field of an earlier step's result. `step` counts from 0; `path` is
    /// names and list places joined by `.`.
    Field {
        step: usize,
        path: String,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    Is,
    IsNot,
    /// Numbers only.
    Below,
    /// Numbers only.
    Above,
}

const TESTS: [(Test, &str); 4] = [
    (Test::Is, "is"),
    (Test::IsNot, "is-not"),
    (Test::Below, "below"),
    (Test::Above, "above"),
];

/// A test of one field of a result.
#[derive(Clone, Debug, PartialEq)]
pub struct Condition {
    /// Counts from 0.
    pub step: usize,
    pub path: String,
    pub test: Test,
    pub value: Value,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    pub tool: String,
    pub args: Vec<(String, Source)>,
    /// Of an earlier result; if it does not hold, the step is passed over.
    pub when: Option<Condition>,
    /// Of this step's own result; if it holds, the run ends here.
    pub stop: Option<Condition>,
    /// The run ends after this step, whatever it gave.
    pub last: bool,
    /// Further tries after a failure.
    pub retries: u8,
    /// Ask the user before every try. A tool that changes what the user runs
    /// is asked for whether this is set or not.
    pub confirm: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Workflow {
    /// As an app id: `[a-z0-9-]`.
    pub name: String,
    /// Set by [`save`].
    pub version: u32,
    /// The most a run of it may do.
    pub may: Caps,
    pub seconds: u32,
    pub inputs: Vec<String>,
    pub steps: Vec<Step>,
}

/// What is wrong with a workflow or its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Invalid {
    /// Line of the text, from 1; 0 if it is not about a line.
    pub line: usize,
    pub why: String,
}

impl core::fmt::Display for Invalid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self.line {
            0 => f.write_str(&self.why),
            n => write!(f, "line {n}: {}", self.why),
        }
    }
}

fn invalid(why: impl Into<String>) -> Invalid {
    Invalid {
        line: 0,
        why: why.into(),
    }
}

/// Whether `value` is at most `most` bytes, not nested too deep, and holds
/// only finite numbers. Looks without recursion.
fn fits(value: &Value, most: usize) -> bool {
    let mut todo = Vec::from([(value, 0usize)]);
    let mut size = 0usize;
    while let Some((value, depth)) = todo.pop() {
        if depth > MAX_DEPTH {
            return false;
        }
        size = size.saturating_add(match value {
            Value::Text(t) => t.len() + 2,
            Value::Float(n) if !n.is_finite() => return false,
            Value::Array(items) => {
                if items.len() > most {
                    return false;
                }
                todo.extend(items.iter().map(|v| (v, depth + 1)));
                2
            }
            Value::Object(members) => {
                if members.len() > most {
                    return false;
                }
                for (name, v) in members {
                    size = size.saturating_add(name.len() + 3);
                    todo.push((v, depth + 1));
                }
                2
            }
            _ => 8,
        });
        if size > most || todo.len() > most {
            return false;
        }
    }
    true
}

/// Only for a value that [`fits`].
fn written(value: &Value) -> String {
    let mut out = String::new();
    json::write(&mut out, value);
    out
}

fn word(text: &str, extra: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_NAME
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || extra.contains(c))
}

fn good_path(path: &str) -> bool {
    path.split('.').count() <= MAX_PATH && path.split('.').all(|part| word(part, "-"))
}

fn follow<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(value, |at, part| match at {
        Value::Array(items) => items.get(part.parse::<usize>().ok()?),
        _ => at.get(part),
    })
}

fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Int(n) => Some(*n as f64),
        Value::Float(n) => Some(*n),
        _ => None,
    }
}

/// Equal, with a whole number equal to the same number with a point.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => a == b,
        _ => match (number(a), number(b)) {
            (Some(a), Some(b)) => a == b,
            _ => a == b,
        },
    }
}

impl Condition {
    fn holds(&self, result: &Value) -> Result<bool, String> {
        let found = follow(result, &self.path)
            .ok_or_else(|| format!("there is no field {} to test", self.path))?;
        match self.test {
            Test::Is => Ok(same(found, &self.value)),
            Test::IsNot => Ok(!same(found, &self.value)),
            Test::Below | Test::Above => {
                let (a, b) = number(found)
                    .zip(number(&self.value))
                    .ok_or_else(|| format!("{} is not a number", self.path))?;
                Ok(match self.test {
                    Test::Below => a < b,
                    _ => a > b,
                })
            }
        }
    }

    fn text(&self) -> String {
        let test = TESTS
            .iter()
            .find(|t| t.0 == self.test)
            .map_or("is", |t| t.1);
        format!("{} {test} {}", self.path, written(&self.value))
    }
}

impl Workflow {
    /// Without steps; five minutes, and nothing allowed.
    pub fn new(name: &str) -> Self {
        Self {
            name: String::from(name),
            version: 0,
            may: Caps::NONE,
            seconds: 300,
            inputs: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// Whether it is within every bound and refers only to what there is.
    pub fn check(&self) -> Result<(), Invalid> {
        if AppId::new(&self.name).is_none() {
            return Err(invalid(
                "a name is 1 to 24 of a-z, 0-9 and -, not starting with -",
            ));
        }
        if !(1..=MAX_SECONDS).contains(&self.seconds) {
            return Err(invalid(format!("the limit is 1 to {MAX_SECONDS} seconds")));
        }
        if self.inputs.len() > MAX_INPUTS {
            return Err(invalid("too many inputs"));
        }
        for (at, input) in self.inputs.iter().enumerate() {
            if !word(input, "-") || self.inputs.iter().take(at).any(|i| i == input) {
                return Err(invalid("an input's name is bad or given twice"));
            }
        }
        if self.steps.is_empty() || self.steps.len() > MAX_STEPS {
            return Err(invalid(format!("there must be 1 to {MAX_STEPS} steps")));
        }
        for (at, step) in self.steps.iter().enumerate() {
            self.check_step(at, step)
                .map_err(|why| invalid(format!("step {}: {why}", at + 1)))?;
        }
        if self.write().len() > MAX_TEXT {
            return Err(invalid("the workflow is too large"));
        }
        Ok(())
    }

    fn check_step(&self, at: usize, step: &Step) -> Result<(), &'static str> {
        if !word(&step.tool, ".-") {
            return Err("a bad tool name");
        }
        if step.args.len() > MAX_ARGS {
            return Err("too many arguments");
        }
        if step.retries > MAX_RETRIES {
            return Err("too many retries");
        }
        for (i, (name, source)) in step.args.iter().enumerate() {
            if !word(name, "-") || step.args.iter().take(i).any(|a| a.0 == *name) {
                return Err("an argument's name is bad or given twice");
            }
            match source {
                Source::Fixed(value) if !fits(value, MAX_VALUE) => {
                    return Err("a fixed value is too large")
                }
                Source::Fixed(_) => {}
                Source::Input(input) if !self.inputs.contains(input) => {
                    return Err("an input that is not declared")
                }
                Source::Input(_) => {}
                Source::Field { step, path } => {
                    if *step >= at {
                        return Err("a field of a step that is not earlier");
                    }
                    if !good_path(path) {
                        return Err("a bad field path");
                    }
                }
            }
        }
        for (condition, latest) in [(&step.when, at), (&step.stop, at + 1)] {
            let Some(c) = condition else { continue };
            if c.step >= latest || (latest > at && c.step != at) {
                return Err("a condition on the wrong step");
            }
            if !good_path(&c.path) || !fits(&c.value, MAX_VALUE) {
                return Err("a bad condition");
            }
        }
        Ok(())
    }

    /// Makes argument `arg` of step `step` (from 0) one the user gives at the
    /// start, under the name `input`.
    pub fn ask(&mut self, step: usize, arg: &str, input: &str) -> Result<(), Invalid> {
        let mut changed = self.clone();
        let source = changed
            .steps
            .get_mut(step)
            .and_then(|s| s.args.iter_mut().find(|a| a.0 == arg))
            .ok_or_else(|| invalid("there is no such argument"))?;
        source.1 = Source::Input(String::from(input));
        if !changed.inputs.iter().any(|i| i == input) {
            changed.inputs.push(String::from(input));
        }
        changed.check()?;
        *self = changed;
        Ok(())
    }

    /// The text form, which [`Workflow::parse`] reads back as it is, of a
    /// workflow that passes [`Workflow::check`].
    pub fn write(&self) -> String {
        let mut out = format!("{HEADER}\nname {}\n", self.name);
        let _ = writeln!(out, "version {}", self.version);
        out.push_str("may");
        for name in self.may.names() {
            out.push(' ');
            out.push_str(name);
        }
        let _ = writeln!(out, "\nlimit {}", self.seconds);
        for input in &self.inputs {
            let _ = writeln!(out, "input {input}");
        }
        for step in &self.steps {
            let _ = writeln!(out, "step {}", step.tool);
            for (name, source) in &step.args {
                let _ = match source {
                    Source::Fixed(v) => writeln!(out, "arg {name} fixed {}", written(v)),
                    Source::Input(i) => writeln!(out, "arg {name} input {i}"),
                    Source::Field { step, path } => {
                        writeln!(out, "arg {name} from {} {path}", step + 1)
                    }
                };
            }
            if let Some(c) = &step.when {
                let _ = writeln!(out, "when {} {}", c.step + 1, c.text());
            }
            if let Some(c) = &step.stop {
                let _ = writeln!(out, "stop-if {}", c.text());
            }
            if step.last {
                out.push_str("stop\n");
            }
            if step.retries > 0 {
                let _ = writeln!(out, "retry {}", step.retries);
            }
            if step.confirm {
                out.push_str("confirm\n");
            }
        }
        out.push_str("end\n");
        out
    }

    /// Reads the text form. Anything not in it is refused; empty lines, lines
    /// starting with `#` and spaces at the ends of a line are let by.
    pub fn parse(text: &str) -> Result<Self, Invalid> {
        if text.len() > MAX_TEXT {
            return Err(invalid("the text is too large"));
        }
        let mut flow = Self::new("");
        let mut seen: Vec<&str> = Vec::new();
        let mut started = false;
        let mut ended = false;
        let mut in_step: Vec<&str> = Vec::new();
        for (number, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fail = |why: &str| Invalid {
                line: number + 1,
                why: String::from(why),
            };
            if ended {
                return Err(fail("there is text after end"));
            }
            if !started {
                if line != HEADER {
                    return Err(fail("the first line must be: workflow 1"));
                }
                started = true;
                continue;
            }
            let (key, rest) = split(line);
            let header = matches!(key, "name" | "version" | "may" | "limit");
            if header || key == "input" {
                if !flow.steps.is_empty() {
                    return Err(fail("this belongs before the first step"));
                }
                if header && seen.contains(&key) {
                    return Err(fail("given twice"));
                }
                seen.push(key);
            }
            match key {
                "name" => flow.name = String::from(rest),
                "version" => flow.version = rest.parse().map_err(|_| fail("not a number"))?,
                "limit" => flow.seconds = rest.parse().map_err(|_| fail("not a number"))?,
                "may" => {
                    for name in rest.split_whitespace() {
                        let cap = CAPS
                            .into_iter()
                            .find(|c| c.names().next() == Some(name))
                            .ok_or_else(|| fail("an unknown capability"))?;
                        flow.may = flow.may.with(cap);
                    }
                }
                "input" => {
                    if flow.inputs.len() >= MAX_INPUTS {
                        return Err(fail("too many inputs"));
                    }
                    flow.inputs.push(String::from(rest));
                }
                "step" => {
                    if flow.steps.len() >= MAX_STEPS {
                        return Err(fail("too many steps"));
                    }
                    flow.steps.push(Step {
                        tool: String::from(rest),
                        ..Step::default()
                    });
                    in_step.clear();
                }
                "end" if rest.is_empty() => ended = true,
                "arg" | "when" | "stop-if" | "stop" | "retry" | "confirm" => {
                    let at = flow.steps.len().checked_sub(1);
                    let Some((at, step)) = at.zip(flow.steps.last_mut()) else {
                        return Err(fail("this belongs in a step"));
                    };
                    if key != "arg" {
                        if in_step.contains(&key) {
                            return Err(fail("given twice"));
                        }
                        in_step.push(key);
                    }
                    match key {
                        "arg" => {
                            if step.args.len() >= MAX_ARGS {
                                return Err(fail("too many arguments"));
                            }
                            step.args.push(argument(rest).map_err(fail)?);
                        }
                        "when" => {
                            let (from, rest) = split(rest);
                            let from = step_number(from).map_err(fail)?;
                            step.when = Some(condition(from, rest).map_err(fail)?);
                        }
                        "stop-if" => step.stop = Some(condition(at, rest).map_err(fail)?),
                        "stop" if rest.is_empty() => step.last = true,
                        "confirm" if rest.is_empty() => step.confirm = true,
                        "retry" => {
                            step.retries = rest.parse().map_err(|_| fail("not a number"))?;
                        }
                        _ => return Err(fail("nothing may follow this word")),
                    }
                }
                _ => return Err(fail("an unknown line")),
            }
        }
        if !ended {
            return Err(invalid("the text does not end with: end"));
        }
        if !["name", "may"].iter().all(|k| seen.contains(k)) {
            return Err(invalid("name and may must be given"));
        }
        flow.check()?;
        Ok(flow)
    }
}

/// The first word and the rest.
fn split(line: &str) -> (&str, &str) {
    match line.split_once(' ') {
        Some((a, b)) => (a, b.trim_start()),
        None => (line, ""),
    }
}

fn step_number(text: &str) -> Result<usize, &'static str> {
    text.parse::<usize>()
        .ok()
        .and_then(|n| n.checked_sub(1))
        .ok_or("steps are numbered from 1")
}

fn value_of(text: &str) -> Result<Value, &'static str> {
    json::parse(text.as_bytes()).map_err(|_| "not a JSON value")
}

fn argument(rest: &str) -> Result<(String, Source), &'static str> {
    let (name, rest) = split(rest);
    let (kind, rest) = split(rest);
    let source = match kind {
        "fixed" => Source::Fixed(value_of(rest)?),
        "input" => Source::Input(String::from(rest)),
        "from" => {
            let (step, path) = split(rest);
            Source::Field {
                step: step_number(step)?,
                path: String::from(path),
            }
        }
        _ => return Err("write: arg NAME fixed|input|from ..."),
    };
    Ok((String::from(name), source))
}

fn condition(step: usize, rest: &str) -> Result<Condition, &'static str> {
    let (path, rest) = split(rest);
    let (test, rest) = split(rest);
    let test = TESTS
        .iter()
        .find(|t| t.1 == test)
        .ok_or("the test is is, is-not, below or above")?
        .0;
    Ok(Condition {
        step,
        path: String::from(path),
        test,
        value: value_of(rest)?,
    })
}

// ---- making one from a run ----

/// One tool call of a run, as it was.
#[derive(Clone, Debug, PartialEq)]
pub struct Called {
    pub tool: String,
    pub input: Value,
    /// `None` if it is not known whole.
    pub result: Option<Value>,
    pub ok: bool,
}

#[derive(Clone, Debug)]
pub struct Made {
    pub workflow: Workflow,
    /// What was linked, what was left fixed and what was left out; for the
    /// user to read before saving.
    pub notes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MakeError {
    /// The run has not ended.
    Unfinished,
    /// The run's record no longer holds its first calls.
    Forgotten,
    /// The arguments of this call (from 1) are not whole in the record.
    Cut(usize),
    /// No call of the run succeeded.
    NothingDone,
    TooManySteps,
    Invalid(Invalid),
}

/// From the record of an ended run. The record keeps only the start of a long
/// text: arguments that were cut refuse the whole, a cut result is noted and
/// nothing is linked to it.
pub fn from_history(name: &str, run: &History, tools: &Registry) -> Result<Made, MakeError> {
    if !run.ended {
        return Err(MakeError::Unfinished);
    }
    if run.records.len() >= MAX_RECORDS && run.records.first().is_some_and(|r| r.step > 1) {
        return Err(MakeError::Forgotten);
    }
    let mut calls = Vec::new();
    for record in run.records.iter().filter(|r| !r.call.is_empty()) {
        let (tool, input) = split(&record.call);
        let input = match json::parse(input.as_bytes()) {
            Ok(input) => input,
            Err(_) if record.ok => return Err(MakeError::Cut(calls.len() + 1)),
            Err(_) => Value::Object(Vec::new()),
        };
        calls.push(Called {
            tool: String::from(tool),
            input,
            result: record
                .ok
                .then(|| json::parse(record.result.as_bytes()).ok())
                .flatten(),
            ok: record.ok,
        });
    }
    from_calls(name, &calls, tools)
}

/// From calls known in full. An argument whose value an earlier result holds
/// is linked to the latest such result; every other one stays fixed.
pub fn from_calls(name: &str, calls: &[Called], tools: &Registry) -> Result<Made, MakeError> {
    let mut flow = Workflow::new(name);
    let mut notes = Vec::new();
    let mut results: Vec<Option<&Value>> = Vec::new();
    for (number, call) in calls.iter().enumerate() {
        let tool = clean(&call.tool, MAX_NAME);
        let spec = tools.find(&call.tool).filter(|_| call.ok);
        let checked = spec.and_then(|s| Some((s, schema::check(s.input, &call.input).ok()?)));
        let Some((spec, Value::Object(input))) = checked else {
            notes.push(format!(
                "call {} of the run, {tool}, failed or cannot be made; it is left out",
                number + 1
            ));
            continue;
        };
        if flow.steps.len() >= MAX_STEPS {
            return Err(MakeError::TooManySteps);
        }
        let at = flow.steps.len() + 1;
        let mut args = Vec::new();
        for (arg, value) in input {
            if !fits(&value, MAX_VALUE) {
                return Err(MakeError::Invalid(invalid("an argument is too large")));
            }
            let source = match find(&results, &value) {
                Some((step, path)) => {
                    notes.push(format!(
                        "step {at}: {arg} is taken from {path} of step {}",
                        step + 1
                    ));
                    Source::Field { step, path }
                }
                None => {
                    let shown = clean(&written(&value), 60);
                    notes.push(format!("step {at}: {arg} is fixed at {shown}"));
                    Source::Fixed(value)
                }
            };
            args.push((arg, source));
        }
        if call.result.is_none() {
            notes.push(format!(
                "step {at}: its result is not known whole; nothing is linked to it"
            ));
        }
        results.push(call.result.as_ref().filter(|r| fits(r, MAX_RESULT)));
        flow.may = flow.may.with(spec.needs);
        flow.steps.push(Step {
            tool: String::from(spec.name),
            args,
            ..Step::default()
        });
    }
    if flow.steps.is_empty() {
        return Err(MakeError::NothingDone);
    }
    flow.check().map_err(MakeError::Invalid)?;
    Ok(Made {
        workflow: flow,
        notes,
    })
}

/// The latest result with a field equal to `value`. True, false, null and
/// empty texts are in too many places to mean anything.
fn find(results: &[Option<&Value>], value: &Value) -> Option<(usize, String)> {
    let wanted = match value {
        Value::Int(_) | Value::Float(_) => written(value),
        Value::Text(t) if !t.is_empty() => t.clone(),
        _ => return None,
    };
    for (step, result) in results.iter().enumerate().rev() {
        let Some(result) = result else { continue };
        let mut todo = Vec::from([(String::new(), *result)]);
        let mut next = 0;
        while let Some((path, at)) = todo.get(next).map(|(p, v)| (p.clone(), *v)) {
            next += 1;
            let join = |part: &str| match path.is_empty() {
                true => String::from(part),
                false => format!("{path}.{part}"),
            };
            match at {
                Value::Object(members) => {
                    todo.extend(members.iter().map(|(n, v)| (join(n), v)));
                }
                Value::Array(items) => {
                    let places = items.iter().enumerate();
                    todo.extend(places.map(|(i, v)| (join(&i.to_string()), v)));
                }
                leaf => {
                    let equal = match leaf {
                        Value::Text(t) => *t == wanted,
                        Value::Int(_) | Value::Float(_) => {
                            same(leaf, value)
                                || matches!(value, Value::Text(_)) && written(leaf) == wanted
                        }
                        _ => false,
                    };
                    if equal && good_path(&path) {
                        return Some((step, path));
                    }
                }
            }
        }
    }
    None
}

// ---- running ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartError {
    Invalid(Invalid),
    /// An input is missing, unknown, given twice or too large.
    Input(String),
    /// Step (from 1) names a tool that is not there, or an argument it has not.
    Unknown {
        step: usize,
        what: String,
    },
    /// What the steps need and the start does not allow.
    Denied(Caps),
}

/// What a step did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Did {
    Done,
    /// Its condition did not hold.
    Skipped,
    Failed,
    /// The user said no.
    Refused,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRecord {
    /// From 1.
    pub step: usize,
    pub tool: String,
    /// The arguments it was last tried with, cut.
    pub args: String,
    pub tries: u8,
    pub did: Did,
    /// The result or the error, cut.
    pub note: String,
}

/// Why a run ended. Steps count from 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    /// Every step was gone through.
    Finished,
    /// The step said to stop here.
    Stopped {
        step: usize,
    },
    Failed {
        step: usize,
        why: String,
    },
    Refused {
        step: usize,
    },
    Cancelled {
        step: usize,
    },
    TimeUp {
        step: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunRecord {
    pub workflow: String,
    pub version: u32,
    /// The steps reached, in order, one each.
    pub steps: Vec<StepRecord>,
    pub end: Option<End>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// Call [`Runner::step`] again.
    Working,
    /// See [`Runner::pending`]; then [`Runner::confirm`] or
    /// [`Runner::refuse`].
    Confirm,
    /// See [`Runner::record`].
    Ended,
}

#[derive(Debug)]
enum Phase {
    Ready,
    Asking(Value),
    Confirmed(Value),
    Running,
    Ended,
}

/// One run. The [`Registry`] given to it must not be in use for anything else
/// until the run has ended.
#[derive(Debug)]
pub struct Runner {
    flow: Workflow,
    inputs: Vec<(String, Value)>,
    caps: Caps,
    at: usize,
    tries: u8,
    args: String,
    phase: Phase,
    /// Of each step passed; `None` if it gave none that can be read.
    results: Vec<Option<Value>>,
    used_ns: u64,
    last_ns: Option<u64>,
    record: RunRecord,
}

impl Runner {
    /// Checks everything that can be known before the first call: the inputs,
    /// the tools, their argument names and what they need. Nothing runs unless
    /// all of it is in order.
    pub fn start(
        flow: &Workflow,
        inputs: &[(&str, Value)],
        granted: Caps,
        tools: &Registry,
    ) -> Result<Self, StartError> {
        flow.check().map_err(StartError::Invalid)?;
        for (at, (name, value)) in inputs.iter().enumerate() {
            if !flow.inputs.iter().any(|i| i == name)
                || inputs.iter().take(at).any(|i| i.0 == *name)
                || !fits(value, MAX_VALUE)
            {
                return Err(StartError::Input(clean(name, MAX_NAME)));
            }
        }
        if let Some(missing) = flow
            .inputs
            .iter()
            .find(|i| !inputs.iter().any(|given| given.0 == *i))
        {
            return Err(StartError::Input(missing.clone()));
        }
        let caps = granted.both(flow.may);
        let mut needed = Caps::NONE;
        for (at, step) in flow.steps.iter().enumerate() {
            let unknown = |what: &str| StartError::Unknown {
                step: at + 1,
                what: String::from(what),
            };
            let spec = tools.find(&step.tool).ok_or_else(|| unknown(&step.tool))?;
            if let Some((name, _)) = step
                .args
                .iter()
                .find(|a| !spec.input.iter().any(|f| f.name == a.0))
            {
                return Err(unknown(name));
            }
            needed = needed.with(spec.needs);
        }
        if !caps.contains(needed) {
            return Err(StartError::Denied(needed.without(caps)));
        }
        Ok(Self {
            inputs: inputs
                .iter()
                .map(|(n, v)| (String::from(*n), v.clone()))
                .collect(),
            caps,
            at: 0,
            tries: 0,
            args: String::new(),
            phase: Phase::Ready,
            results: Vec::new(),
            used_ns: 0,
            last_ns: None,
            record: RunRecord {
                workflow: flow.name.clone(),
                version: flow.version,
                steps: Vec::new(),
                end: None,
            },
            flow: flow.clone(),
        })
    }

    pub fn record(&self) -> &RunRecord {
        &self.record
    }

    /// The step that waits for the user: its number from 1, its tool and the
    /// arguments it would be called with.
    pub fn pending(&self) -> Option<(usize, &str, &Value)> {
        let Phase::Asking(args) = &self.phase else {
            return None;
        };
        let step = self.flow.steps.get(self.at)?;
        Some((self.at + 1, &step.tool, args))
    }

    /// Allows the one try that waits.
    pub fn confirm(&mut self) -> bool {
        match core::mem::replace(&mut self.phase, Phase::Ready) {
            Phase::Asking(args) => {
                self.phase = Phase::Confirmed(args);
                true
            }
            other => {
                self.phase = other;
                false
            }
        }
    }

    /// Ends the run without the step that waits.
    pub fn refuse(&mut self) -> bool {
        if !matches!(self.phase, Phase::Asking(_)) {
            return false;
        }
        self.note_step(Did::Refused, "");
        self.end(End::Refused { step: self.at + 1 });
        true
    }

    /// Ends the run now; a running tool is cancelled.
    pub fn cancel(&mut self, tools: &mut Registry) {
        if matches!(self.phase, Phase::Ended) {
            return;
        }
        if matches!(self.phase, Phase::Running) {
            tools.cancel();
        }
        self.note_step(Did::Cancelled, "");
        self.end(End::Cancelled { step: self.at + 1 });
    }

    /// One bounded piece of work. Time spent waiting for the user does not
    /// count.
    pub fn step(&mut self, now_ns: u64, tools: &mut Registry) -> Turn {
        match self.phase {
            Phase::Ended => return Turn::Ended,
            Phase::Asking(_) => {
                self.last_ns = None;
                return Turn::Confirm;
            }
            _ => {}
        }
        if let Some(last) = self.last_ns {
            self.used_ns = self.used_ns.saturating_add(now_ns.saturating_sub(last));
        }
        self.last_ns = Some(now_ns);
        // A run that has not ended has a step to do.
        let Some(step) = self.flow.steps.get(self.at).cloned() else {
            return Turn::Ended;
        };
        if self.used_ns > u64::from(self.flow.seconds) * 1_000_000_000 {
            if matches!(self.phase, Phase::Running) {
                tools.cancel();
            }
            self.note_step(Did::Cancelled, "the time is used up");
            self.end(End::TimeUp { step: self.at + 1 });
            return Turn::Ended;
        }
        match core::mem::replace(&mut self.phase, Phase::Ready) {
            Phase::Ready => self.prepare(&step, now_ns, tools),
            Phase::Confirmed(args) => self.begin(&step, &args, now_ns, tools),
            Phase::Running => {
                self.phase = Phase::Running;
                match tools.poll(now_ns) {
                    Ok(Work::Running) => {}
                    Ok(Work::Done(value)) => self.done(&step, value),
                    Err(error) => self.failed(&step, error),
                }
            }
            other => self.phase = other,
        }
        match self.phase {
            Phase::Ended => Turn::Ended,
            Phase::Asking(_) => {
                self.last_ns = None;
                Turn::Confirm
            }
            _ => Turn::Working,
        }
    }

    fn result(&self, step: usize) -> Result<&Value, String> {
        self.results
            .get(step)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("step {} gave no result to read", step + 1))
    }

    fn prepare(&mut self, step: &Step, now_ns: u64, tools: &mut Registry) {
        // A step already tried has passed its condition.
        if self.tries == 0 {
            self.args.clear();
            if let Some(when) = &step.when {
                match self.result(when.step).and_then(|r| when.holds(r)) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.note_step(Did::Skipped, "its condition did not hold");
                        return self.next(None);
                    }
                    Err(why) => return self.fail(why),
                }
            }
        }
        let Some(spec) = tools.find(&step.tool).copied() else {
            return self.fail(String::from("the tool is gone"));
        };
        let args = match self.arguments(step, &spec) {
            Ok(args) => args,
            Err(why) => return self.fail(why),
        };
        self.args = Registry::result_text(&args, SHORT);
        if step.confirm || spec.effect == Effect::Activates {
            self.phase = Phase::Asking(args);
        } else {
            self.begin(step, &args, now_ns, tools);
        }
    }

    fn arguments(&self, step: &Step, spec: &ToolSpec) -> Result<Value, String> {
        let mut members = Vec::new();
        for (name, source) in &step.args {
            let value = match source {
                Source::Fixed(value) => value.clone(),
                Source::Input(input) => self
                    .inputs
                    .iter()
                    .find(|i| i.0 == *input)
                    .map(|i| i.1.clone())
                    .ok_or_else(|| format!("the input {input} is missing"))?,
                Source::Field { step, path } => follow(self.result(*step)?, path)
                    .cloned()
                    .ok_or_else(|| format!("step {} has no field {path}", step + 1))?,
            };
            if !fits(&value, MAX_VALUE) {
                return Err(format!("{name} is too large"));
            }
            let text = spec
                .input
                .iter()
                .any(|f| f.name == name && matches!(f.kind, Kind::Text(_)));
            let value = match value {
                Value::Int(_) | Value::Float(_) | Value::Bool(_) if text => {
                    Value::Text(written(&value))
                }
                other => other,
            };
            members.push((name.clone(), value));
        }
        schema::check(spec.input, &Value::Object(members)).map_err(|e| e.to_string())
    }

    fn begin(&mut self, step: &Step, args: &Value, now_ns: u64, tools: &mut Registry) {
        self.tries = self.tries.saturating_add(1);
        match tools.call(&step.tool, args, self.caps, now_ns) {
            Ok(Work::Running) => self.phase = Phase::Running,
            Ok(Work::Done(value)) => self.done(step, value),
            Err(error) => self.failed(step, error),
        }
    }

    fn done(&mut self, step: &Step, value: Value) {
        self.phase = Phase::Ready;
        let result = fits(&value, MAX_RESULT).then_some(value);
        let note = match &result {
            Some(value) => Registry::result_text(value, SHORT),
            None => String::from("the result is too large to read"),
        };
        self.note_step(Did::Done, &note);
        let stop = step
            .stop
            .as_ref()
            .map(|c| match &result {
                Some(r) => c.holds(r),
                None => Err(String::from("its result is too large to test")),
            })
            .unwrap_or(Ok(false));
        match stop {
            Ok(stop) if stop || step.last => self.end(End::Stopped { step: self.at + 1 }),
            Ok(_) => self.next(result),
            Err(why) => self.end(End::Failed {
                step: self.at + 1,
                why,
            }),
        }
    }

    fn failed(&mut self, step: &Step, error: ToolError) {
        // Trying again cannot help against a refusal or a bad call.
        let again = matches!(
            error,
            ToolError::Failed(_) | ToolError::TimedOut | ToolError::NotFound(_)
        );
        let text = Registry::error_text(&error, None, SHORT);
        if again && self.tries <= step.retries {
            self.phase = Phase::Ready;
        } else {
            self.fail(text);
        }
    }

    fn fail(&mut self, why: String) {
        let why = clean(&why, SHORT);
        self.note_step(Did::Failed, &why);
        self.end(End::Failed {
            step: self.at + 1,
            why,
        });
    }

    fn note_step(&mut self, did: Did, note: &str) {
        let Some(step) = self.flow.steps.get(self.at) else {
            return;
        };
        self.record.steps.push(StepRecord {
            step: self.at + 1,
            tool: step.tool.clone(),
            args: self.args.clone(),
            tries: self.tries,
            did,
            note: String::from(note),
        });
    }

    fn next(&mut self, result: Option<Value>) {
        self.results.push(result);
        self.at += 1;
        self.tries = 0;
        self.args.clear();
        self.phase = Phase::Ready;
        if self.at >= self.flow.steps.len() {
            self.end(End::Finished);
        }
    }

    fn end(&mut self, end: End) {
        self.record.end = Some(end);
        self.phase = Phase::Ended;
    }
}

// ---- the store ----

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreError {
    Storage(StorageError),
    NotFound,
    /// The record is there and is not whole or not a workflow.
    Damaged(String),
    /// Written by a newer build; left as it is.
    Newer,
    Invalid(Invalid),
    /// There are [`MAX_WORKFLOWS`] already.
    Full,
}

fn path(name: &str) -> Result<String, StoreError> {
    // Nothing but a good name becomes part of a path.
    let name = AppId::new(name).ok_or(StoreError::NotFound)?;
    Ok(format!("{DIR}/{}", name.as_str()))
}

/// The names there are records of, in order, whole or not.
pub fn list(files: &mut dyn FileStore) -> Result<Vec<String>, StoreError> {
    let entries = match files.list(DIR) {
        Ok(entries) => entries,
        Err(StorageError::NotFound) => return Ok(Vec::new()),
        Err(error) => return Err(StoreError::Storage(error)),
    };
    let mut names: Vec<String> = entries
        .iter()
        .filter_map(|e| e.name.split('.').next())
        .filter(|n| AppId::new(n).is_some())
        .map(String::from)
        .collect();
    names.sort();
    names.dedup();
    Ok(names)
}

pub fn load(files: &mut dyn FileStore, name: &str) -> Result<Workflow, StoreError> {
    let path = path(name)?;
    let mut slots = SlotStore::new(files);
    let read = slots.size(&path).and_then(|size| {
        if size > (MAX_TEXT + 64) as u64 {
            return Err(StorageError::Corrupt("the record is too large"));
        }
        slots.read_all(&path)
    });
    let all = match read {
        Ok(all) => all,
        // A file is there and no copy of it is whole.
        Err(StorageError::NotFound) if list(files)?.iter().any(|n| n == name) => {
            return Err(StoreError::Damaged(String::from("no copy is whole")))
        }
        Err(StorageError::NotFound) => return Err(StoreError::NotFound),
        Err(StorageError::Corrupt(why)) => return Err(StoreError::Damaged(why.to_string())),
        Err(error) => return Err(StoreError::Storage(error)),
    };
    let bad = |b: Bad| match b {
        Bad::Newer => StoreError::Newer,
        Bad::Damaged(why) => StoreError::Damaged(String::from(why)),
    };
    let mut r = Reader(open(MAGIC, FORMAT, &all).map_err(bad)?);
    let text = r.text(MAX_TEXT).map_err(bad)?;
    r.end().map_err(bad)?;
    let flow = Workflow::parse(&text).map_err(|e| StoreError::Damaged(e.to_string()))?;
    if flow.name != name {
        return Err(StoreError::Damaged(String::from("it is of another name")));
    }
    Ok(flow)
}

/// The name of `flow`, or with a number after it if other steps are kept under
/// that name.
pub fn free_name(files: &mut dyn FileStore, flow: &Workflow) -> Result<String, StoreError> {
    let taken = list(files)?;
    for n in 1..=MAX_WORKFLOWS + 1 {
        let tail = match n {
            1 => String::new(),
            n => format!("-{n}"),
        };
        let room = MAX_ID.saturating_sub(tail.len()).min(flow.name.len());
        let start = flow.name.get(..room).unwrap_or(&flow.name);
        let name = format!("{}{tail}", start.trim_end_matches('-'));
        if !taken.contains(&name) {
            return Ok(name);
        }
        let same = |old: Workflow| {
            (old.steps, old.inputs, old.may) == (flow.steps.clone(), flow.inputs.clone(), flow.may)
        };
        if load(files, &name).is_ok_and(same) {
            return Ok(name);
        }
    }
    Err(StoreError::Full)
}

/// Writes it under its name as the version after the one there, and sets
/// `flow.version`. A damaged or newer record is not written over; remove it
/// first.
pub fn save(files: &mut dyn FileStore, flow: &mut Workflow) -> Result<u32, StoreError> {
    flow.check().map_err(StoreError::Invalid)?;
    let path = path(&flow.name)?;
    let version = match load(files, &flow.name) {
        Ok(old) => old.version.saturating_add(1),
        Err(StoreError::NotFound) => {
            if list(files)?.len() >= MAX_WORKFLOWS {
                return Err(StoreError::Full);
            }
            1
        }
        Err(error) => return Err(error),
    };
    let mut saved = flow.clone();
    saved.version = version;
    saved.check().map_err(StoreError::Invalid)?;
    let mut w = Writer::default();
    w.text(&saved.write());
    files.create_dir_all(DIR).map_err(StoreError::Storage)?;
    SlotStore::new(files)
        .write_atomic(&path, &seal(MAGIC, FORMAT, &w.0))
        .map_err(StoreError::Storage)?;
    flow.version = version;
    Ok(version)
}

pub fn remove(files: &mut dyn FileStore, name: &str) -> Result<(), StoreError> {
    let path = path(name)?;
    match SlotStore::new(files).remove(&path) {
        Ok(()) => Ok(()),
        Err(StorageError::NotFound) => Err(StoreError::NotFound),
        Err(error) => Err(StoreError::Storage(error)),
    }
}
