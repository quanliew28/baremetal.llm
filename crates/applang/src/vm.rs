//! Runs a verified [`Program`] within limits, a slice at a time.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{size_of, take};

use crate::builtins::{Builtin, HostCall, BUILTINS, HOST_CALLS};
use crate::math::{self, Arith, Function as Math, MathError, Num};
use crate::program::{Const, Op, Program, Use, USES};
use crate::value::{self, MAX_NESTING};
use crate::verify::Invalid;
use crate::widgets::{Widget, WidgetInfo, WIDGETS};
use crate::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Instructions of one event, its view included. Long built-in functions
    /// count for more.
    pub fuel: u64,
    /// Bytes held by states, stack and view together.
    pub memory: usize,
    /// Calls inside one another.
    pub calls: usize,
    /// Widgets of one view, and how deep they are nested.
    pub widgets: usize,
    pub depth: usize,
    pub text: usize,
    pub items: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            fuel: 2_000_000,
            memory: 4 << 20,
            calls: 32,
            widgets: 512,
            depth: 12,
            text: 64 * 1024,
            items: 4096,
        }
    }
}

/// How an app was stopped. It can be opened again; nothing else is affected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    OutOfFuel,
    OutOfMemory,
    TooDeep,
    TooManyWidgets,
    /// `text + number` and the like, in words for the model.
    Type(String),
    DivideByZero,
    Overflow,
    NoSuchItem,
    /// The platform refused or failed.
    Host(String),
    /// A test's `expect` was not true.
    NotAsExpected,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trap {
    pub fault: Fault,
    /// In the source; 0 if unknown.
    pub line: u32,
    pub function: String,
}

/// The platform's side. Called only for what [`Program::uses`] names *and*
/// [`Vm::new`] was told is allowed.
pub trait Host {
    fn call(&mut self, call: HostCall, args: &[Value]) -> Result<Value, String>;
}

/// A piece of the view.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub widget: Widget,
    /// As [`crate::widgets::WIDGETS`] says. A state or handler is its index.
    pub args: Vec<Value>,
    pub children: Vec<Node>,
    pub line: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    /// Sets the states anew.
    Init,
    View,
    /// Index in [`Program::events`]. An argument the handler has no parameter
    /// for is dropped; one it lacks is `none`.
    Event(u16),
    /// Index in [`Program::tests`]; begins with fresh states.
    Test(u16),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Run {
    Done,
    /// The slice is used up; go on with [`Vm::run`].
    Paused,
    /// The entry was abandoned. The states are those from before it.
    Trapped(Trap),
}

/// The most one instruction may do, in units of fuel.
const WORK_CAP: u64 = 100_000;
/// Bytes of keys compared at once, and for one unit of fuel.
const COMPARE_PIECE: usize = 256;
const COMPARE_RATE: u64 = 128;
/// Widgets inside one another, whatever the limits say: trees of them are
/// dropped and compared by recursion.
const MAX_DEPTH: usize = 64;
/// Of a platform's error, what is kept.
const MAX_HOST_MESSAGE: usize = 200;

#[derive(Debug)]
enum Slot {
    Value(Value),
    /// A list, map or text being gone through, and the place in it.
    Iterator(Value, usize),
}

/// What happens with the result of a function.
#[derive(Debug)]
enum Then {
    /// It goes to the caller.
    Give,
    Drop,
    /// The view was run for a test's `tap`.
    Press(Value),
    /// The view was run for a test's `enter`.
    Fill(usize, Value),
}

#[derive(Debug)]
struct Frame {
    function: u16,
    ip: usize,
    /// Where its locals begin.
    base: usize,
    then: Then,
}

type Step<T = ()> = Result<T, Fault>;

/// One app's states and its machine.
#[derive(Debug)]
pub struct Vm {
    program: Rc<Program>,
    limits: Limits,
    allowed: Vec<Use>,
    /// The constants as values, and where they are: they are not the app's.
    consts: Vec<Value>,
    own: BTreeSet<usize>,
    states: Vec<Value>,
    /// The states as they were when the entry began.
    before: Vec<Value>,
    /// Set while the entry was paused; put in the states when it ends.
    entered: Vec<(usize, Value)>,
    entry: Option<Entry>,
    pending: Option<Fault>,
    stack: Vec<Slot>,
    frames: Vec<Frame>,
    /// The view being made: what is at its top and what is still open.
    building: Vec<Node>,
    open: Vec<Node>,
    widgets: usize,
    view: Vec<Node>,
    spent: u64,
    /// At least the bytes held: what was last counted and all made since.
    used: usize,
    peak: usize,
}

const VALUE: usize = size_of::<Value>();
const ENTRY: usize = size_of::<(Rc<str>, Value)>();
const NODE: usize = size_of::<Node>();

fn text_bytes(length: usize) -> usize {
    16 + length
}
fn list_bytes(capacity: usize) -> usize {
    40 + capacity * VALUE
}
fn map_bytes(capacity: usize) -> usize {
    40 + capacity * ENTRY
}

fn kind_error(what: &str, a: &Value, b: &Value) -> Fault {
    Fault::Type(format!("cannot {what} {} and {}", a.kind(), b.kind()))
}

fn needs(what: &str, got: &Value) -> Fault {
    Fault::Type(format!("{what}, not {}", got.kind()))
}

fn number(value: &Value) -> Option<Num> {
    match value {
        Value::Int(n) => Some(Num::Int(*n)),
        Value::Float(f) => Some(Num::Float(*f)),
        _ => None,
    }
}

fn from_num(n: Num) -> Value {
    match n {
        Num::Int(n) => Value::Int(n),
        Num::Float(f) => Value::Float(f),
    }
}

fn math_fault(error: MathError) -> Fault {
    match error {
        MathError::Overflow => Fault::Overflow,
        MathError::DivideByZero => Fault::DivideByZero,
        MathError::Domain(what) => Fault::Type(String::from(what)),
    }
}

/// A whole number, also one written as `2.0`.
fn whole(value: &Value, what: &str) -> Step<i64> {
    match *value {
        Value::Int(n) => Ok(n),
        Value::Float(f) if math::floor(f) == f => math::to_int(f).map_err(math_fault),
        _ => Err(needs(what, value)),
    }
}

/// A place in something of `length`, counted from the end if below zero.
fn place(index: &Value, length: usize) -> Step<usize> {
    let index = whole(index, "an index must be a whole number")?;
    let at = if index < 0 {
        index.checked_add(length as i64)
    } else {
        Some(index)
    };
    at.and_then(|at| usize::try_from(at).ok())
        .filter(|&at| at < length)
        .ok_or(Fault::NoSuchItem)
}

impl Vm {
    /// Verifies `program`. What it uses beyond `allowed` traps when called.
    pub fn new(program: Rc<Program>, allowed: &[Use], limits: Limits) -> Result<Self, Invalid> {
        crate::verify::verify(&program)?;
        let consts: Vec<Value> = program
            .consts
            .iter()
            .map(|c| match c {
                Const::Int(n) => Value::Int(*n),
                Const::Float(f) => Value::Float(*f),
                Const::Text(t) => Value::text(t),
            })
            .collect();
        let own = consts.iter().filter_map(Value::address).collect();
        let states = vec![Value::None; program.states.len()];
        Ok(Self {
            program,
            limits,
            allowed: allowed.to_vec(),
            consts,
            own,
            states,
            before: Vec::new(),
            entered: Vec::new(),
            entry: None,
            pending: None,
            stack: Vec::new(),
            frames: Vec::new(),
            building: Vec::new(),
            open: Vec::new(),
            widgets: 0,
            view: Vec::new(),
            spent: 0,
            used: 0,
            peak: 0,
        })
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    pub fn limits(&self) -> Limits {
        self.limits
    }

    /// Begins an entry, abandoning one that is paused.
    pub fn start(&mut self, entry: Entry, argument: Value) {
        self.cancel();
        self.spent = 0;
        self.entry = Some(entry);
        self.before = self.states.clone();
        if let Err(fault) = self.begin(entry, argument) {
            self.pending = Some(fault);
        }
    }

    fn begin(&mut self, entry: Entry, argument: Value) -> Step {
        let program = Rc::clone(&self.program);
        match entry {
            Entry::Init => {
                value::dismantle(argument);
                self.states.fill(Value::None);
                self.enter(&program, program.init, 0, Then::Drop)
            }
            Entry::View => {
                value::dismantle(argument);
                self.clear_building();
                self.enter(&program, program.view, 0, Then::Drop)
            }
            Entry::Event(index) => {
                let Some(event) = program.events.get(usize::from(index)) else {
                    value::dismantle(argument);
                    return Err(Fault::NoSuchItem);
                };
                let bytes = match self.measure_new(&argument) {
                    Ok(bytes) => bytes,
                    Err(fault) => {
                        value::dismantle(argument);
                        return Err(fault);
                    }
                };
                self.charge(bytes)?;
                self.push_value(argument)?;
                self.enter(&program, event.function, 1, Then::Drop)
            }
            Entry::Test(index) => {
                value::dismantle(argument);
                let test = program
                    .tests
                    .get(usize::from(index))
                    .ok_or(Fault::NoSuchItem)?;
                self.states.fill(Value::None);
                self.enter(&program, test.function, 0, Then::Drop)?;
                // Runs first; the test goes on when it returns.
                self.enter(&program, program.init, 0, Then::Drop)
            }
        }
    }

    /// Goes on for at most `slice` instructions.
    pub fn run(&mut self, slice: u64, host: &mut dyn Host) -> Run {
        if self.entry.is_none() {
            return Run::Done;
        }
        if let Some(fault) = self.pending.take() {
            return self.trap(fault, 0, String::new());
        }
        let program = Rc::clone(&self.program);
        let start = self.spent;
        loop {
            let Some(frame) = self.frames.last() else {
                self.finish();
                return Run::Done;
            };
            if self.spent - start >= slice {
                return Run::Paused;
            }
            let (function, at) = (usize::from(frame.function), frame.ip);
            if let Err(fault) = self.step(&program, host) {
                let function = program.functions.get(function);
                let line = function.and_then(|f| f.lines.get(at).copied());
                let name = function.map_or_else(String::new, |f| f.name.clone());
                return self.trap(fault, line.unwrap_or(0), name);
            }
        }
    }

    fn trap(&mut self, fault: Fault, line: u32, function: String) -> Run {
        self.cancel();
        Run::Trapped(Trap {
            fault,
            line,
            function,
        })
    }

    /// Abandons a paused entry; the states are those from before it.
    pub fn cancel(&mut self) {
        if self.entry.take().is_some() {
            self.states = take(&mut self.before);
        }
        self.pending = None;
        // What was entered is in the states from before.
        self.entered = Vec::new();
        self.frames = Vec::new();
        self.stack = Vec::new();
        self.clear_building();
    }

    fn finish(&mut self) {
        match self.entry.take() {
            Some(Entry::View) => self.view = take(&mut self.building),
            Some(Entry::Test(_)) => self.states = take(&mut self.before),
            _ => {}
        }
        for (index, value) in take(&mut self.entered) {
            if let Some(state) = self.states.get_mut(index) {
                *state = value;
            }
        }
        self.before = Vec::new();
        self.stack = Vec::new();
        self.frames = Vec::new();
        self.clear_building();
    }

    fn clear_building(&mut self) {
        self.building = Vec::new();
        self.open = Vec::new();
        self.widgets = 0;
    }

    /// What the last finished [`Entry::View`] made.
    pub fn view(&self) -> &[Node] {
        &self.view
    }

    pub fn state_names(&self) -> &[String] {
        &self.program.states
    }

    /// While an entry is paused, what was set since it began is given.
    pub fn state(&self, name: &str) -> Option<&Value> {
        let at = self.program.states.iter().position(|s| s == name)?;
        let entered = self.entered.iter().find(|e| e.0 == at);
        entered.map(|e| &e.1).or_else(|| self.states.get(at))
    }

    /// What the user entered in a bound widget, or a restored state. `false`:
    /// no such state, or too large.
    ///
    /// While an entry is paused it goes on with the values it has, and what is
    /// set here takes effect when it ends, over anything it stored there, also
    /// if it traps or is cancelled.
    pub fn set_state(&mut self, index: usize, value: Value) -> bool {
        let Ok(bytes) = self.measure_new(&value) else {
            value::dismantle(value);
            return false;
        };
        if index >= self.states.len() {
            value::dismantle(value);
            return false;
        }
        // A paused entry has the states in use; those it would be undone to
        // are the app's.
        let paused = self.entry.is_some();
        // A test has its own states; what is set is for the app's.
        let testing = matches!(self.entry, Some(Entry::Test(_)));
        let slots = if paused {
            &mut self.before
        } else {
            &mut self.states
        };
        // What the state held makes room for what it gets.
        let old = slots.get_mut(index).map(take);
        let (live, _) = self.measure();
        let fits = live.saturating_add(bytes) <= self.limits.memory;
        let slots = if paused {
            &mut self.before
        } else {
            &mut self.states
        };
        let Some(slot) = slots.get_mut(index) else {
            value::dismantle(value);
            return false;
        };
        if !fits {
            *slot = old.unwrap_or_default();
            value::dismantle(value);
            return false;
        }
        self.used = live + bytes;
        self.peak = self.peak.max(self.used);
        if paused && !testing {
            match self.entered.iter_mut().find(|e| e.0 == index) {
                Some(entry) => entry.1 = value.clone(),
                None => self.entered.push((index, value.clone())),
            }
        }
        *slot = value;
        true
    }

    /// Instructions since the last [`Self::start`].
    pub fn spent(&self) -> u64 {
        self.spent
    }

    /// Bytes held now, and the most so far.
    pub fn memory(&self) -> (usize, usize) {
        let (live, _) = self.measure();
        (live, self.peak.max(live))
    }

    /// The bytes held, and how many values were looked at to know.
    fn measure(&self) -> (usize, u64) {
        let mut bytes = (self.states.len() + self.before.len()) * VALUE
            + self.entered.capacity() * size_of::<(usize, Value)>()
            + self.stack.capacity() * size_of::<Slot>()
            + self.frames.len() * size_of::<Frame>()
            + (self.view.capacity() + self.building.capacity() + self.open.capacity()) * NODE;
        let mut values: Vec<&Value> = Vec::new();
        values.extend(self.states.iter().chain(&self.before));
        values.extend(self.entered.iter().map(|e| &e.1));
        values.extend(self.stack.iter().map(|slot| match slot {
            Slot::Value(v) | Slot::Iterator(v, _) => v,
        }));
        values.extend(self.frames.iter().filter_map(|f| match &f.then {
            Then::Press(v) | Then::Fill(_, v) => Some(v),
            _ => None,
        }));
        let mut nodes: Vec<&Node> = self
            .view
            .iter()
            .chain(&self.building)
            .chain(&self.open)
            .collect();
        while let Some(node) = nodes.pop() {
            bytes += node.args.capacity() * VALUE + node.children.capacity() * NODE;
            values.extend(&node.args);
            nodes.extend(&node.children);
        }
        let mut seen = BTreeSet::new();
        let mut looked = 0;
        while let Some(value) = values.pop() {
            looked += 1;
            let Some(address) = value.address() else {
                continue;
            };
            // What is held once can be met only once; the rest is noted.
            if value.holders() > 1 && (self.own.contains(&address) || !seen.insert(address)) {
                continue;
            }
            match value {
                Value::Text(t) => bytes += text_bytes(t.len()),
                Value::List(list) => {
                    bytes += list_bytes(list.capacity());
                    values.extend(list.iter().filter(|v| v.address().is_some()));
                    looked += list.len() as u64;
                }
                Value::Map(map) => {
                    bytes += map_bytes(map.capacity());
                    for (key, value) in map.iter() {
                        let address = Rc::as_ptr(key).cast::<u8>() as usize;
                        let once = Rc::strong_count(key) == 1;
                        if once || (!self.own.contains(&address) && seen.insert(address)) {
                            bytes += text_bytes(key.len());
                        }
                        values.push(value);
                    }
                }
                _ => {}
            }
        }
        (bytes, looked)
    }

    /// The bytes of a value from outside, if the app may hold it at all.
    fn measure_new(&self, value: &Value) -> Step<usize> {
        let mut bytes = 0usize;
        let mut seen = BTreeSet::new();
        let mut values = vec![value];
        while let Some(value) = values.pop() {
            if let Value::Float(f) = value {
                if !f.is_finite() {
                    return Err(Fault::Type(String::from("a number is not finite")));
                }
            }
            if value.address().is_some_and(|a| !seen.insert(a)) {
                continue;
            }
            let (size, fits) = match value {
                Value::Text(t) => (text_bytes(t.len()), t.len() <= self.limits.text),
                Value::List(l) => (list_bytes(l.capacity()), l.len() <= self.limits.items),
                Value::Map(m) => (
                    map_bytes(m.capacity())
                        + m.iter().map(|(k, _)| text_bytes(k.len())).sum::<usize>(),
                    m.len() <= self.limits.items
                        && m.iter().all(|(k, _)| k.len() <= self.limits.text),
                ),
                _ => (0, true),
            };
            bytes = bytes.saturating_add(size);
            if !fits || bytes > self.limits.memory {
                return Err(Fault::OutOfMemory);
            }
            match value {
                Value::List(l) => values.extend(l.iter()),
                Value::Map(m) => values.extend(m.iter().map(|(_, v)| v)),
                _ => {}
            }
        }
        value::nesting(value, MAX_NESTING, &mut 0).ok_or(Fault::TooDeep)?;
        Ok(bytes)
    }

    /// Room for `bytes` more, asked for before they are allocated. What is to
    /// be kept must be where [`Self::measure`] finds it.
    fn charge(&mut self, bytes: usize) -> Step {
        if self.used.saturating_add(bytes) > self.limits.memory {
            let (live, looked) = self.measure();
            self.used = live;
            self.spent += looked / 2;
            if live.saturating_add(bytes) > self.limits.memory {
                return Err(Fault::OutOfMemory);
            }
        }
        self.used += bytes;
        self.peak = self.peak.max(self.used);
        Ok(())
    }

    /// Fuel for one instruction or a part of the work of one.
    fn work(&mut self, units: u64) -> Step {
        self.spent = self.spent.saturating_add(units);
        if units > WORK_CAP || self.spent > self.limits.fuel {
            Err(Fault::OutOfFuel)
        } else {
            Ok(())
        }
    }

    /// The most one comparison or search may still do.
    fn budget(&self) -> u64 {
        WORK_CAP.min(self.limits.fuel.saturating_sub(self.spent))
    }

    fn reserve(&mut self, more: usize) -> Step {
        let need = self.stack.len().saturating_add(more);
        let capacity = self.stack.capacity();
        if need > capacity {
            let target = need.max(2 * capacity);
            self.charge((target - capacity).saturating_mul(size_of::<Slot>()))?;
            self.stack
                .try_reserve_exact(target - self.stack.len())
                .map_err(|_| Fault::OutOfMemory)?;
        }
        Ok(())
    }

    fn push_value(&mut self, value: Value) -> Step {
        self.reserve(1)?;
        self.stack.push(Slot::Value(value));
        Ok(())
    }

    fn pop(&mut self) -> Step<Value> {
        match self.stack.pop() {
            Some(Slot::Value(v)) => Ok(v),
            _ => Err(broken()),
        }
    }

    /// The value `back` places under the top, still on the stack.
    fn peek(&self, back: usize) -> Step<Value> {
        let at = self.stack.len().checked_sub(back + 1).ok_or_else(broken)?;
        match self.stack.get(at) {
            Some(Slot::Value(v)) => Ok(v.clone()),
            _ => Err(broken()),
        }
    }

    /// The top `n` values, in the order pushed, still on the stack.
    fn top(&self, n: usize) -> Step<Vec<Value>> {
        let at = self.stack.len().checked_sub(n).ok_or_else(broken)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(n)
            .map_err(|_| Fault::OutOfMemory)?;
        for slot in self.stack.get(at..).unwrap_or(&[]) {
            match slot {
                Slot::Value(v) => values.push(v.clone()),
                Slot::Iterator(..) => return Err(broken()),
            }
        }
        Ok(values)
    }

    /// Puts `value` in the place of the top `n`.
    fn give(&mut self, n: usize, value: Value) -> Step {
        self.stack.truncate(self.stack.len().saturating_sub(n));
        self.push_value(value)
    }

    fn jump(&mut self, to: u16) {
        if let Some(frame) = self.frames.last_mut() {
            frame.ip = usize::from(to);
        }
    }

    /// Calls a function whose `given` arguments are on top of the stack.
    fn enter(&mut self, program: &Program, function: u16, given: usize, then: Then) -> Step {
        if self.frames.len() >= self.limits.calls {
            return Err(Fault::TooDeep);
        }
        let f = program
            .functions
            .get(usize::from(function))
            .ok_or_else(broken)?;
        let params = usize::from(f.params);
        self.stack
            .truncate(self.stack.len() - given.saturating_sub(params));
        let given = given.min(params);
        let more = usize::from(f.locals) - given;
        self.work(more as u64 / 8)?;
        self.reserve(more + usize::from(f.stack))?;
        let base = self.stack.len().checked_sub(given).ok_or_else(broken)?;
        for _ in 0..more {
            self.stack.push(Slot::Value(Value::None));
        }
        self.charge(size_of::<Frame>())?;
        self.frames.push(Frame {
            function,
            ip: 0,
            base,
            then,
        });
        Ok(())
    }

    fn step(&mut self, program: &Program, host: &mut dyn Host) -> Step {
        self.work(1)?;
        let frame = self.frames.last_mut().ok_or_else(broken)?;
        let function = program
            .functions
            .get(usize::from(frame.function))
            .ok_or_else(broken)?;
        let op = *function.code.get(frame.ip).ok_or_else(broken)?;
        let at = frame.ip;
        let base = frame.base;
        frame.ip += 1;
        match op {
            Op::Const(i) => {
                let value = self.consts.get(usize::from(i)).ok_or_else(broken)?.clone();
                self.push_value(value)
            }
            Op::Int(n) => self.push_value(Value::Int(i64::from(n))),
            Op::None => self.push_value(Value::None),
            Op::True => self.push_value(Value::Bool(true)),
            Op::False => self.push_value(Value::Bool(false)),
            Op::LoadLocal(i) => {
                let value = match self.stack.get(base + usize::from(i)) {
                    Some(Slot::Value(v)) => v.clone(),
                    _ => return Err(broken()),
                };
                self.push_value(value)
            }
            Op::StoreLocal(i) => {
                let value = self.pop()?;
                let slot = self.stack.get_mut(base + usize::from(i));
                *slot.ok_or_else(broken)? = Slot::Value(value);
                Ok(())
            }
            Op::LoadState(i) => {
                let value = self.states.get(usize::from(i)).ok_or_else(broken)?.clone();
                self.push_value(value)
            }
            Op::StoreState(i) => {
                let value = self.pop()?;
                *self.states.get_mut(usize::from(i)).ok_or_else(broken)? = value;
                Ok(())
            }
            Op::Pop => {
                self.stack.pop();
                Ok(())
            }
            Op::Dup => {
                let value = self.peek(0)?;
                self.push_value(value)
            }
            Op::Add | Op::Sub | Op::Mul | Op::Lt | Op::Le | Op::Gt | Op::Ge
                if self.whole_numbers(op) =>
            {
                Ok(())
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Mod => {
                let (a, b) = (self.peek(1)?, self.peek(0)?);
                let result = self.arithmetic(op, &a, &b)?;
                self.give(2, result)
            }
            Op::Neg => {
                let a = self.peek(0)?;
                let n = number(&a).ok_or_else(|| needs("`-` needs a number", &a))?;
                let result = math::neg(n).map_err(math_fault)?;
                self.give(1, from_num(result))
            }
            Op::Not => {
                let a = self.pop()?;
                self.push_value(Value::Bool(!a.is_true()))
            }
            Op::Eq | Op::Ne => {
                let (a, b) = (self.peek(1)?, self.peek(0)?);
                let budget = self.budget();
                let mut left = budget;
                let same = value::equals(&a, &b, &mut left).ok_or(Fault::OutOfFuel)?;
                self.work(budget - left)?;
                self.give(2, Value::Bool(same == (op == Op::Eq)))
            }
            Op::Lt | Op::Le | Op::Gt | Op::Ge => {
                let (a, b) = (self.peek(1)?, self.peek(0)?);
                if let Value::Text(t) = &a {
                    self.work(t.len() as u64 / 64)?;
                }
                let order = value::compare(&a, &b).ok_or_else(|| kind_error("compare", &a, &b))?;
                let result = match op {
                    Op::Lt => order.is_lt(),
                    Op::Le => order.is_le(),
                    Op::Gt => order.is_gt(),
                    _ => order.is_ge(),
                };
                self.give(2, Value::Bool(result))
            }
            Op::Jump(to) => {
                self.jump(to);
                Ok(())
            }
            Op::JumpIfFalse(to) => {
                if !self.pop()?.is_true() {
                    self.jump(to);
                }
                Ok(())
            }
            Op::JumpIfFalseKeep(to) | Op::JumpIfTrueKeep(to) => {
                if self.peek(0)?.is_true() == matches!(op, Op::JumpIfTrueKeep(_)) {
                    self.jump(to);
                } else {
                    self.stack.pop();
                }
                Ok(())
            }
            Op::List(n) => {
                let items = self.top(usize::from(n))?;
                for item in &items {
                    self.may_hold(item)?;
                }
                let mut list = self.list_room(items.len())?;
                list.extend(items);
                self.give(usize::from(n), Value::list(list))
            }
            Op::Map(n) => self.map(usize::from(n)),
            Op::Index => {
                let (a, i) = (self.peek(1)?, self.peek(0)?);
                let result = self.index(&a, &i)?;
                self.give(2, result)
            }
            Op::SetIndex => {
                let (a, i, v) = (self.peek(2)?, self.peek(1)?, self.peek(0)?);
                let result = self.set_index(&a, &i, v)?;
                self.give(3, result)
            }
            Op::Iterate => {
                let source = self.pop()?;
                if !matches!(source, Value::List(_) | Value::Map(_) | Value::Text(_)) {
                    return Err(needs("`for` needs a list; use range(...)", &source));
                }
                self.stack.push(Slot::Iterator(source, 0));
                Ok(())
            }
            Op::Next(to) => self.next(to),
            Op::Call(f) => {
                let params = program
                    .functions
                    .get(usize::from(f))
                    .map_or(0, |f| usize::from(f.params));
                self.enter(program, f, params, Then::Give)
            }
            Op::Builtin(builtin, n) => {
                let args = self.top(usize::from(n))?;
                let result = self.builtin(builtin, &args)?;
                self.give(args.len(), result)
            }
            Op::Host(call, n) => {
                let args = self.top(usize::from(n))?;
                let result = self.host(program, host, call, &args)?;
                self.give(args.len(), result)
            }
            Op::Return => {
                let result = self.pop()?;
                let frame = self.frames.pop().ok_or_else(broken)?;
                self.stack.truncate(frame.base);
                match frame.then {
                    Then::Give => self.push_value(result),
                    Then::Drop => Ok(()),
                    Then::Press(label) => self.press(program, label),
                    Then::Fill(state, value) => self.fill(state, value),
                }
            }
            Op::Widget(widget) => {
                let line = function.lines.get(at).copied().unwrap_or(0);
                self.widget(widget, line)
            }
            Op::Close => {
                let parents = self.open.len().checked_sub(1).ok_or_else(broken)?;
                self.node_room(parents)?;
                let node = self.open.pop().ok_or_else(broken)?;
                self.children().push(node);
                Ok(())
            }
            Op::Tap => {
                let label = self.peek(0)?;
                let label = self.as_text(&label)?;
                self.stack.pop();
                self.clear_building();
                self.enter(program, program.view, 0, Then::Press(label))
            }
            Op::Enter => {
                let value = self.pop()?;
                let state = self.pop()?;
                let state = whole(&state, "`enter` needs a state")?;
                self.clear_building();
                self.enter(program, program.view, 0, Then::Fill(state as usize, value))
            }
            Op::Expect => {
                if self.pop()?.is_true() {
                    Ok(())
                } else {
                    Err(Fault::NotAsExpected)
                }
            }
        }
    }

    /// The quick way for two whole numbers on top. `false`: not done, for
    /// other values and for a result that does not fit.
    fn whole_numbers(&mut self, op: Op) -> bool {
        let [.., Slot::Value(a), Slot::Value(Value::Int(b))] = self.stack.as_mut_slice() else {
            return false;
        };
        let Value::Int(x) = *a else {
            return false;
        };
        let y = *b;
        let result = match op {
            Op::Add => x.checked_add(y).map(Value::Int),
            Op::Sub => x.checked_sub(y).map(Value::Int),
            Op::Mul => x.checked_mul(y).map(Value::Int),
            Op::Lt => Some(Value::Bool(x < y)),
            Op::Le => Some(Value::Bool(x <= y)),
            Op::Gt => Some(Value::Bool(x > y)),
            Op::Ge => Some(Value::Bool(x >= y)),
            _ => None,
        };
        let Some(result) = result else {
            return false;
        };
        *a = result;
        self.stack.pop();
        true
    }

    fn arithmetic(&mut self, op: Op, a: &Value, b: &Value) -> Step<Value> {
        let (arith, what) = match op {
            Op::Add => (Arith::Add, "add"),
            Op::Sub => (Arith::Sub, "subtract"),
            Op::Mul => (Arith::Mul, "multiply"),
            Op::Div => (Arith::Div, "divide"),
            _ => (Arith::Mod, "take the remainder of"),
        };
        if let (Some(a), Some(b)) = (number(a), number(b)) {
            return math::arith(arith, a, b).map(from_num).map_err(math_fault);
        }
        match (a, b) {
            (Value::Text(x), Value::Text(y)) if arith == Arith::Add => {
                let mut out = self.string(x.len().saturating_add(y.len()))?;
                out.push_str(x);
                out.push_str(y);
                self.new_text(&out)
            }
            (Value::List(x), Value::List(y)) if arith == Arith::Add => {
                let mut list = self.list_room(x.len().saturating_add(y.len()))?;
                list.extend(x.iter().chain(y.iter()).cloned());
                Ok(Value::list(list))
            }
            (Value::Text(_), _) | (_, Value::Text(_)) if arith == Arith::Add => Err(Fault::Type(
                format!("cannot add {} and {}; use str(...)", a.kind(), b.kind()),
            )),
            _ => Err(kind_error(what, a, b)),
        }
    }

    /// An empty string with room for a text of `length`.
    fn string(&mut self, length: usize) -> Step<String> {
        if length > self.limits.text {
            return Err(Fault::OutOfMemory);
        }
        let mut out = String::new();
        out.try_reserve_exact(length)
            .map_err(|_| Fault::OutOfMemory)?;
        Ok(out)
    }

    fn new_text(&mut self, text: &str) -> Step<Value> {
        if text.len() > self.limits.text {
            return Err(Fault::OutOfMemory);
        }
        self.work(text.len() as u64 / 64)?;
        self.charge(text_bytes(text.len()))?;
        Ok(Value::text(text))
    }

    /// `value` as a text, itself if it is one.
    fn as_text(&mut self, value: &Value) -> Step<Value> {
        if let Value::Text(_) = value {
            return Ok(value.clone());
        }
        let (shown, all) = value::write(value, self.limits.text);
        // Showing costs more than copying.
        self.work(shown.len() as u64 / 8)?;
        if !all {
            return Err(Fault::OutOfMemory);
        }
        self.new_text(&shown)
    }

    /// An empty list with room for `n` items.
    fn list_room(&mut self, n: usize) -> Step<Vec<Value>> {
        if n > self.limits.items {
            return Err(Fault::OutOfMemory);
        }
        self.work(n as u64 / 8)?;
        self.charge(list_bytes(n))?;
        let mut list = Vec::new();
        list.try_reserve_exact(n).map_err(|_| Fault::OutOfMemory)?;
        Ok(list)
    }

    /// Whether `item` may go into a list or map.
    fn may_hold(&mut self, item: &Value) -> Step {
        let mut looked = 0;
        let fits = value::nesting(item, MAX_NESTING - 1, &mut looked);
        self.work(looked)?;
        fits.map(|_| ()).ok_or(Fault::TooDeep)
    }

    fn map(&mut self, n: usize) -> Step {
        let items = self.top(2 * n)?;
        if n > self.limits.items {
            return Err(Fault::OutOfMemory);
        }
        self.work(n as u64)?;
        self.charge(map_bytes(n))?;
        let mut map: Vec<(Rc<str>, Value)> = Vec::new();
        map.try_reserve_exact(n).map_err(|_| Fault::OutOfMemory)?;
        let mut places: BTreeMap<&str, usize> = BTreeMap::new();
        for pair in items.chunks_exact(2) {
            let [key, value] = pair else {
                return Err(broken());
            };
            let Value::Text(key) = key else {
                return Err(needs("a key of a map must be text", key));
            };
            self.work(value::key_cost(key.len(), n))?;
            self.may_hold(value)?;
            // A key given again changes its value and keeps its place.
            match places.get(&**key) {
                Some(&at) => {
                    if let Some(entry) = map.get_mut(at) {
                        entry.1 = value.clone();
                    }
                }
                None => {
                    places.insert(&**key, map.len());
                    map.push((Rc::clone(key), value.clone()));
                }
            }
        }
        self.give(2 * n, Value::Map(Rc::new(map)))
    }

    fn lookup(&mut self, map: &[(Rc<str>, Value)], key: &Value) -> Step<Option<usize>> {
        let Value::Text(key) = key else {
            return Err(needs("a key of a map must be text", key));
        };
        self.work(map.len() as u64 / 8 + key.len() as u64 / 64)?;
        // Only a key of the same length is read, and only as far as it agrees.
        let budget = self.budget();
        let mut compared = 0u64;
        let mut found = None;
        'keys: for (at, (other, _)) in map.iter().enumerate() {
            if other.len() != key.len() {
                continue;
            }
            if !Rc::ptr_eq(other, key) {
                let pieces = other.as_bytes().chunks(COMPARE_PIECE);
                for (a, b) in pieces.zip(key.as_bytes().chunks(COMPARE_PIECE)) {
                    compared += a.len() as u64;
                    if compared / COMPARE_RATE > budget {
                        break 'keys;
                    }
                    if a != b {
                        continue 'keys;
                    }
                }
            }
            found = Some(at);
            break;
        }
        self.work(compared / COMPARE_RATE)?;
        Ok(found)
    }

    fn index(&mut self, a: &Value, i: &Value) -> Step<Value> {
        match a {
            Value::List(list) => Ok(list
                .get(place(i, list.len())?)
                .ok_or(Fault::NoSuchItem)?
                .clone()),
            Value::Text(text) => {
                self.work(text.len() as u64 / 32)?;
                let at = place(i, text.chars().count())?;
                let c = text.chars().nth(at).ok_or(Fault::NoSuchItem)?;
                self.new_text(c.encode_utf8(&mut [0; 4]))
            }
            Value::Map(map) => {
                let at = self.lookup(map, i)?;
                let entry = at.and_then(|at| map.get(at));
                Ok(entry.ok_or(Fault::NoSuchItem)?.1.clone())
            }
            _ => Err(needs("only a list, map or text has items", a)),
        }
    }

    fn set_index(&mut self, a: &Value, i: &Value, v: Value) -> Step<Value> {
        self.may_hold(&v)?;
        match a {
            Value::List(list) => {
                let at = place(i, list.len())?;
                let mut copy = self.list_room(list.len())?;
                copy.extend(list.iter().cloned());
                *copy.get_mut(at).ok_or(Fault::NoSuchItem)? = v;
                Ok(Value::list(copy))
            }
            Value::Map(map) => {
                let at = self.lookup(map, i)?;
                let n = map.len() + usize::from(at.is_none());
                if n > self.limits.items {
                    return Err(Fault::OutOfMemory);
                }
                self.work(n as u64 / 2)?;
                self.charge(map_bytes(n))?;
                let mut copy = Vec::new();
                copy.try_reserve_exact(n).map_err(|_| Fault::OutOfMemory)?;
                copy.extend(map.iter().cloned());
                match (at.and_then(|at| copy.get_mut(at)), i) {
                    (Some(entry), _) => entry.1 = v,
                    (None, Value::Text(key)) => copy.push((Rc::clone(key), v)),
                    _ => return Err(broken()),
                }
                Ok(Value::Map(Rc::new(copy)))
            }
            _ => Err(needs("only items of a list or map can be set", a)),
        }
    }

    fn next(&mut self, to: u16) -> Step {
        let Some(Slot::Iterator(source, at)) = self.stack.last_mut() else {
            return Err(broken());
        };
        let mut letter = [0; 4];
        let (item, text) = match source {
            Value::List(list) => (list.get(*at).cloned(), None),
            Value::Map(map) => (map.get(*at).map(|(k, _)| Value::Text(Rc::clone(k))), None),
            Value::Text(t) => {
                let c = t.get(*at..).and_then(|rest| rest.chars().next());
                (None, c.map(|c| &*c.encode_utf8(&mut letter)))
            }
            _ => return Err(broken()),
        };
        *at += text.map_or(1, str::len);
        let item = match text {
            Some(text) => Some(self.new_text(text)?),
            None => item,
        };
        match item {
            Some(item) => self.push_value(item),
            None => {
                self.stack.pop();
                self.jump(to);
                Ok(())
            }
        }
    }

    fn host(
        &mut self,
        program: &Program,
        host: &mut dyn Host,
        call: HostCall,
        args: &[Value],
    ) -> Step<Value> {
        let &(name, _, _, needed) = HOST_CALLS.iter().find(|h| h.1 == call).ok_or_else(broken)?;
        let word = USES.iter().find(|u| u.1 == needed).map_or("", |u| u.0);
        if !program.uses.contains(&needed) {
            return Err(Fault::Host(format!(
                "{name}() needs the line `uses {word}`"
            )));
        }
        if !self.allowed.contains(&needed) {
            return Err(Fault::Host(format!(
                "{name}() is refused: `uses {word}` is not allowed here"
            )));
        }
        self.work(100)?;
        match host.call(call, args) {
            Ok(value) => {
                let bytes = match self.measure_new(&value) {
                    Ok(bytes) => bytes,
                    Err(fault) => {
                        value::dismantle(value);
                        return Err(fault);
                    }
                };
                self.work(bytes as u64 / 64)?;
                self.charge(bytes)?;
                Ok(value)
            }
            Err(mut message) => {
                let mut end = message.len().min(MAX_HOST_MESSAGE);
                while !message.is_char_boundary(end) {
                    end -= 1;
                }
                message.truncate(end);
                Err(Fault::Host(message))
            }
        }
    }

    fn builtin(&mut self, builtin: Builtin, args: &[Value]) -> Step<Value> {
        use Builtin as B;
        const NONE: &Value = &Value::None;
        let a = args.first().unwrap_or(NONE);
        let b = args.get(1);
        let name = BUILTINS.iter().find(|x| x.1 == builtin).map_or("", |x| x.0);
        let wants = |what: &str, got: &Value| needs(&format!("{name}() needs {what}"), got);
        let num = |v: &Value| number(v).ok_or_else(|| wants("a number", v));
        let text = |v: &Value| match v {
            Value::Text(t) => Ok(Rc::clone(t)),
            _ => Err(wants("text", v)),
        };
        let list = |v: &Value| match v {
            Value::List(l) => Ok(Rc::clone(l)),
            _ => Err(wants("a list", v)),
        };
        let math = |f| {
            math::apply(f, num(a)?.to_f64())
                .map(from_num)
                .map_err(math_fault)
        };
        Ok(match builtin {
            B::Str => self.as_text(a)?,
            B::Num => match a {
                Value::Int(_) | Value::Float(_) => a.clone(),
                Value::Text(t) => {
                    self.work(t.len() as u64 / 16)?;
                    parse_number(t)
                }
                _ => Value::None,
            },
            B::Len => Value::Int(match a {
                Value::Text(t) => {
                    self.work(t.len() as u64 / 64)?;
                    t.chars().count() as i64
                }
                Value::List(l) => l.len() as i64,
                Value::Map(m) => m.len() as i64,
                _ => return Err(wants("a list, map or text", a)),
            }),
            B::Append => {
                let items = list(a)?;
                let item = b.unwrap_or(NONE);
                self.may_hold(item)?;
                let mut out = self.list_room(items.len() + 1)?;
                out.extend(items.iter().cloned());
                out.push(item.clone());
                Value::list(out)
            }
            B::Remove => {
                let key = b.unwrap_or(NONE);
                match a {
                    Value::List(items) => {
                        let at = place(key, items.len())?;
                        let mut out = self.list_room(items.len() - 1)?;
                        out.extend(items.iter().take(at).cloned());
                        out.extend(items.iter().skip(at + 1).cloned());
                        Value::list(out)
                    }
                    Value::Map(map) => {
                        let at = self.lookup(map, key)?.ok_or(Fault::NoSuchItem)?;
                        self.work(map.len() as u64 / 2)?;
                        self.charge(map_bytes(map.len() - 1))?;
                        let mut out = Vec::new();
                        out.try_reserve_exact(map.len() - 1)
                            .map_err(|_| Fault::OutOfMemory)?;
                        out.extend(map.iter().take(at).cloned());
                        out.extend(map.iter().skip(at + 1).cloned());
                        Value::Map(Rc::new(out))
                    }
                    _ => return Err(wants("a list or map", a)),
                }
            }
            B::Keys => {
                let Value::Map(map) = a else {
                    return Err(wants("a map", a));
                };
                let mut out = self.list_room(map.len())?;
                out.extend(map.iter().map(|(k, _)| Value::Text(Rc::clone(k))));
                Value::list(out)
            }
            B::Has => {
                let item = b.unwrap_or(NONE);
                Value::Bool(match a {
                    Value::List(items) => {
                        let budget = self.budget();
                        let mut left = budget;
                        let mut found = false;
                        for x in items.iter() {
                            if value::equals(x, item, &mut left).ok_or(Fault::OutOfFuel)? {
                                found = true;
                                break;
                            }
                        }
                        self.work(budget - left)?;
                        found
                    }
                    Value::Map(map) => self.lookup(map, item)?.is_some(),
                    Value::Text(t) => {
                        let part = text(item)?;
                        self.work((t.len() + part.len()) as u64 / 32)?;
                        t.contains(&*part)
                    }
                    _ => return Err(wants("a list, map or text", a)),
                })
            }
            B::Calc => match a {
                Value::Int(_) | Value::Float(_) => a.clone(),
                _ => {
                    let source = text(a)?;
                    self.work(source.len().min(4096) as u64)?;
                    match crate::calc::calc(&source) {
                        Some(n) => from_num(n),
                        None => self.new_text("error")?,
                    }
                }
            },
            B::Abs => from_num(math::abs(num(a)?).map_err(math_fault)?),
            B::Min | B::Max => {
                let other = b.unwrap_or(NONE);
                if let Value::Text(t) = a {
                    self.work(t.len() as u64 / 64)?;
                }
                let order =
                    value::compare(a, other).ok_or_else(|| kind_error("compare", a, other))?;
                if order.is_gt() == (builtin == B::Max) {
                    a.clone()
                } else {
                    other.clone()
                }
            }
            B::Round => {
                let n = num(a)?;
                let digits = match b {
                    None | Some(Value::None) => None,
                    Some(d) => Some(whole(d, "round() needs a whole number of digits")?),
                };
                from_num(round_to(n, digits).map_err(math_fault)?)
            }
            B::Floor => match num(a)? {
                Num::Int(n) => Value::Int(n),
                Num::Float(f) => Value::Int(math::to_int(math::floor(f)).map_err(math_fault)?),
            },
            B::Sqrt => math(Math::Sqrt)?,
            B::Sin => math(Math::Sin)?,
            B::Cos => math(Math::Cos)?,
            B::Tan => math(Math::Tan)?,
            B::Log => math(Math::Ln)?,
            B::Exp => math(Math::Exp)?,
            B::Pow => {
                let power = num(b.unwrap_or(NONE))?;
                from_num(math::power(num(a)?, power).map_err(math_fault)?)
            }
            B::Upper | B::Lower => {
                let source = text(a)?;
                self.work(source.len() as u64 / 8)?;
                let mut out = self.string(source.len())?;
                for c in source.chars() {
                    if builtin == B::Upper {
                        out.extend(c.to_uppercase());
                    } else {
                        out.extend(c.to_lowercase());
                    }
                    if out.len() > self.limits.text {
                        return Err(Fault::OutOfMemory);
                    }
                }
                self.new_text(&out)?
            }
            B::Split => {
                let source = text(a)?;
                let separator = match b {
                    None | Some(Value::None) => None,
                    Some(s) => Some(text(s)?),
                };
                self.split(&source, separator.as_deref())?
            }
            B::Join => {
                let items = list(a)?;
                let separator = match b {
                    None | Some(Value::None) => Rc::from(""),
                    Some(s) => text(s)?,
                };
                self.work(items.len() as u64)?;
                let mut out = String::new();
                for (i, item) in items.iter().enumerate() {
                    let between: &str = if i == 0 { "" } else { &separator };
                    let room = self.limits.text.saturating_sub(out.len());
                    let room = room.checked_sub(between.len()).ok_or(Fault::OutOfMemory)?;
                    out.push_str(between);
                    match item {
                        Value::Text(t) if t.len() <= room => out.push_str(t),
                        Value::Text(_) => return Err(Fault::OutOfMemory),
                        _ => {
                            let (shown, all) = value::write(item, room);
                            if !all {
                                return Err(Fault::OutOfMemory);
                            }
                            self.work(shown.len() as u64 / 8)?;
                            out.push_str(&shown);
                        }
                    }
                }
                self.new_text(&out)?
            }
            B::Replace => {
                let source = text(a)?;
                let old = text(b.unwrap_or(NONE))?;
                let new = text(args.get(2).unwrap_or(NONE))?;
                if old.is_empty() {
                    return Err(Fault::Type(String::from(
                        "replace() needs a text to look for",
                    )));
                }
                self.work((source.len() + old.len()) as u64 / 16)?;
                let count = source.matches(&*old).count();
                let length = (source.len() - count * old.len())
                    .saturating_add(count.saturating_mul(new.len()));
                let mut out = self.string(length)?;
                let mut rest = 0;
                for (at, _) in source.match_indices(&*old) {
                    out.push_str(source.get(rest..at).unwrap_or(""));
                    out.push_str(&new);
                    rest = at + old.len();
                }
                out.push_str(source.get(rest..).unwrap_or(""));
                self.new_text(&out)?
            }
            B::Slice => self.slice(a, b.unwrap_or(NONE), args.get(2).unwrap_or(NONE))?,
            B::Sum => {
                let items = list(a)?;
                self.work(items.len() as u64 / 4)?;
                let mut sum = Num::Int(0);
                for item in items.iter() {
                    sum = math::arith(Arith::Add, sum, num(item)?).map_err(math_fault)?;
                }
                from_num(sum)
            }
            B::Sort => {
                let items = list(a)?;
                let texts = matches!(items.first(), Some(Value::Text(_)));
                let mut cost = 0u64;
                for item in items.iter() {
                    cost += match item {
                        Value::Text(t) if texts => 1 + t.len() as u64 / 256,
                        Value::Int(_) | Value::Float(_) if !texts => 1,
                        _ => return Err(wants("a list of only numbers or only texts", item)),
                    };
                }
                let rounds = u64::from(usize::BITS - items.len().leading_zeros());
                self.work(cost.saturating_mul(rounds))?;
                let mut out = self.list_room(items.len())?;
                out.extend(items.iter().cloned());
                out.sort_by(|a, b| value::compare(a, b).unwrap_or(core::cmp::Ordering::Equal));
                Value::list(out)
            }
            B::Range => {
                let bound = |v: &Value| whole(v, "range() needs whole numbers");
                let (from, to) = match b {
                    Some(to) if *to != Value::None => (bound(a)?, bound(to)?),
                    _ => (0, bound(a)?),
                };
                let count = if to > from { to.abs_diff(from) } else { 0 };
                let count = usize::try_from(count).map_err(|_| Fault::OutOfMemory)?;
                let mut out = self.list_room(count)?;
                self.work(count as u64)?;
                out.extend((from..to).map(Value::Int));
                Value::list(out)
            }
            B::Pi => Value::Float(core::f64::consts::PI),
        })
    }

    fn split(&mut self, source: &str, separator: Option<&str>) -> Step<Value> {
        if separator == Some("") {
            return Err(Fault::Type(String::from(
                "split() needs a text to split at",
            )));
        }
        self.work(source.len() as u64 / 16)?;
        let parts = || -> alloc::boxed::Box<dyn Iterator<Item = &str> + '_> {
            match separator {
                Some(s) => alloc::boxed::Box::new(source.split(s)),
                None => alloc::boxed::Box::new(source.split_whitespace()),
            }
        };
        let (mut count, mut bytes) = (0, 0);
        for part in parts() {
            count += 1;
            bytes += text_bytes(part.len());
            if count > self.limits.items {
                return Err(Fault::OutOfMemory);
            }
        }
        self.work(4 * count as u64)?;
        // Asked for at once: the parts cannot be counted until they are kept.
        self.charge(list_bytes(count) + bytes)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| Fault::OutOfMemory)?;
        out.extend(parts().map(Value::text));
        Ok(Value::list(out))
    }

    fn slice(&mut self, a: &Value, start: &Value, end: &Value) -> Step<Value> {
        let length = match a {
            Value::List(l) => l.len(),
            Value::Text(t) => {
                self.work(t.len() as u64 / 32)?;
                t.chars().count()
            }
            _ => return Err(needs("slice() needs a list or text", a)),
        };
        // Places outside are moved to the nearest end.
        let clamp = |v: &Value| -> Step<usize> {
            let n = whole(v, "slice() needs whole numbers")?;
            let n = if n < 0 {
                n.saturating_add(length as i64)
            } else {
                n
            };
            Ok(n.clamp(0, length as i64) as usize)
        };
        let from = clamp(start)?;
        let to = match end {
            Value::None => length,
            end => clamp(end)?,
        };
        let count = to.saturating_sub(from);
        match a {
            Value::List(items) => {
                let mut out = self.list_room(count)?;
                out.extend(items.iter().skip(from).take(count).cloned());
                Ok(Value::list(out))
            }
            Value::Text(text) => {
                let byte = |n| text.char_indices().nth(n).map_or(text.len(), |(at, _)| at);
                let part = text.get(byte(from)..byte(from + count)).unwrap_or("");
                self.new_text(part)
            }
            _ => Err(broken()),
        }
    }

    /// The children of the innermost open widget, or the top of the view.
    fn children(&mut self) -> &mut Vec<Node> {
        match self.open.last_mut() {
            Some(node) => &mut node.children,
            None => &mut self.building,
        }
    }

    /// Room for one more child under the first `parents` open widgets.
    fn node_room(&mut self, parents: usize) -> Step {
        let list = match parents.checked_sub(1) {
            Some(at) => &self.open.get(at).ok_or_else(broken)?.children,
            None => &self.building,
        };
        if list.len() < list.capacity() {
            return Ok(());
        }
        let (length, capacity) = (list.len(), list.capacity());
        let target = (2 * capacity).max(4);
        self.charge((target - capacity) * NODE)?;
        let list = match parents.checked_sub(1) {
            Some(at) => &mut self.open.get_mut(at).ok_or_else(broken)?.children,
            None => &mut self.building,
        };
        list.try_reserve_exact(target - length)
            .map_err(|_| Fault::OutOfMemory)
    }

    fn widget(&mut self, widget: Widget, line: u32) -> Step {
        let info = WIDGETS
            .iter()
            .find(|w| w.widget == widget)
            .ok_or_else(broken)?;
        let n = info.params.len();
        let args = self.top(n)?;
        check_widget(info, &args)?;
        let in_canvas = self.open.last().is_some_and(|w| w.widget == Widget::Canvas);
        let shape = matches!(
            widget,
            Widget::Line | Widget::Rect | Widget::Circle | Widget::Label
        );
        if in_canvas != shape {
            return Err(Fault::Type(String::from(
                "line, rect, circle and label go in a canvas, and only they do",
            )));
        }
        if self.widgets >= self.limits.widgets
            || self.open.len() >= self.limits.depth.min(MAX_DEPTH)
        {
            return Err(Fault::TooManyWidgets);
        }
        self.widgets += 1;
        self.node_room(self.open.len())?;
        self.charge(n * VALUE + NODE)?;
        if info.holds {
            self.open.try_reserve(1).map_err(|_| Fault::OutOfMemory)?;
        }
        let node = Node {
            widget,
            args,
            children: Vec::new(),
            line,
        };
        if info.holds {
            self.open.push(node);
        } else {
            self.children().push(node);
        }
        self.stack.truncate(self.stack.len() - n);
        Ok(())
    }

    /// The view has been made for `tap(label)`: runs the handler of the first
    /// button, or else list item, that shows `label`.
    fn press(&mut self, program: &Program, label: Value) -> Step {
        let Value::Text(wanted) = &label else {
            return Err(broken());
        };
        let mut search = Search {
            wanted,
            limit: self.limits.text,
            left: self.budget(),
            labels: Vec::new(),
        };
        let budget = search.left;
        let found = search.find(&self.building)?;
        let used = budget - search.left;
        let labels = search.labels;
        self.work(used)?;
        let Some((handler, item)) = found else {
            let mut message = format!("tap: there is no button \"{}\"", short(wanted));
            if labels.is_empty() {
                message.push_str("; the view has no buttons");
            } else {
                message.push_str("; the buttons are: ");
                message.push_str(&labels.join(", "));
            }
            return Err(Fault::Type(message));
        };
        let event = program.events.get(handler).ok_or_else(broken)?;
        let argument = item.unwrap_or_else(|| label.clone());
        self.clear_building();
        self.push_value(argument)?;
        self.enter(program, event.function, 1, Then::Drop)
    }

    /// The view has been made for `enter(state, value)`: sets the state as the
    /// widget bound to it would.
    fn fill(&mut self, state: usize, value: Value) -> Step {
        let mut nodes: Vec<&Node> = self.building.iter().rev().collect();
        let mut bound = None;
        while let Some(node) = nodes.pop() {
            if matches!(node.widget, Widget::Input | Widget::Slider | Widget::Toggle)
                && node.args.first() == Some(&Value::Int(state as i64))
            {
                bound = Some((node.widget, node.args.clone()));
                break;
            }
            if is_shown(node) {
                nodes.extend(node.children.iter().rev());
            }
        }
        let Some((widget, args)) = bound else {
            let name = self.program.states.get(state).map_or("", String::as_str);
            return Err(Fault::Type(format!(
                "enter: the view has no input, slider or toggle for \"{}\"",
                short(name)
            )));
        };
        self.clear_building();
        let value = match widget {
            Widget::Input => match value {
                Value::Text(_) => value,
                Value::Int(_) | Value::Float(_) => self.as_text(&value)?,
                _ => return Err(needs("an input takes text", &value)),
            },
            Widget::Slider => slide(&value, &args)?,
            _ => Value::Bool(value.is_true()),
        };
        *self.states.get_mut(state).ok_or_else(broken)? = value;
        Ok(())
    }
}

/// Only reachable if the verifier let something through.
fn broken() -> Fault {
    Fault::Type(String::from("the program is broken"))
}

/// Whether what a widget holds can be seen.
fn is_shown(node: &Node) -> bool {
    node.widget != Widget::Dialog || node.args.first().is_some_and(Value::is_true)
}

fn short(text: &str) -> &str {
    let mut end = text.len().min(40);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

/// A button's label being looked for.
struct Search<'a> {
    wanted: &'a str,
    limit: usize,
    left: u64,
    /// Some of those there are.
    labels: Vec<String>,
}

impl Search<'_> {
    fn take(&mut self, units: u64) -> Step {
        self.left = self.left.checked_sub(units).ok_or(Fault::OutOfFuel)?;
        Ok(())
    }

    /// `value` as a label: showing what is no text costs more than copying.
    fn label(&mut self, value: &Value) -> Step<String> {
        let shown = value.show(self.limit);
        if !matches!(value, Value::Text(_)) {
            self.take(shown.len() as u64 / 8)?;
        }
        Ok(shown)
    }

    fn matches(&mut self, label: &str) -> Step<bool> {
        self.take(1 + label.len() as u64 / 64)?;
        if label == self.wanted {
            return Ok(true);
        }
        if self.labels.len() < 20 {
            self.labels.push(format!("\"{}\"", short(label)));
        }
        Ok(false)
    }

    /// The handler, and the item if a list's was touched. Buttons come first.
    fn find(&mut self, view: &[Node]) -> Step<Option<(usize, Option<Value>)>> {
        for lists in [false, true] {
            let mut nodes: Vec<&Node> = view.iter().rev().collect();
            while let Some(node) = nodes.pop() {
                if is_shown(node) {
                    nodes.extend(node.children.iter().rev());
                }
                let (Some(first), Some(Value::Int(handler))) =
                    (node.args.first(), node.args.get(1))
                else {
                    continue;
                };
                let handler = *handler as usize;
                match (node.widget, first) {
                    (Widget::Button, label) if !lists => {
                        let label = self.label(label)?;
                        if self.matches(&label)? {
                            return Ok(Some((handler, None)));
                        }
                    }
                    (Widget::Buttons, Value::Text(words)) if !lists => {
                        // Reading them costs, however few there are.
                        self.take(words.len() as u64 / 64)?;
                        for word in words.split_whitespace() {
                            if self.matches(word)? {
                                return Ok(Some((handler, None)));
                            }
                        }
                    }
                    (Widget::Buttons, Value::List(items)) if !lists => {
                        for item in items.iter() {
                            let label = self.label(item)?;
                            if self.matches(&label)? {
                                return Ok(Some((handler, None)));
                            }
                        }
                    }
                    (Widget::List, Value::List(items)) if lists => {
                        for item in items.iter() {
                            let label = self.label(item)?;
                            if self.matches(&label)? {
                                return Ok(Some((handler, Some(item.clone()))));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(None)
    }
}

/// Whether the arguments are ones the screen can draw.
fn check_widget(info: &WidgetInfo, args: &[Value]) -> Step {
    use crate::widgets::Param;
    let name = info.name;
    let wants = |what: &str, got: &Value| needs(&format!("{name} needs {what}"), got);
    let numbers = |range: core::ops::Range<usize>| -> Step {
        for value in args.get(range).unwrap_or(&[]) {
            number(value).ok_or_else(|| wants("a number", value))?;
        }
        Ok(())
    };
    for (param, value) in info.params.iter().zip(args) {
        let Param::Option(option) = param else {
            continue;
        };
        let words: &[&str] = match *option {
            "size" => &["small", "normal", "large", "huge"],
            "color" => &["accent", "good", "warn", "bad", "dim"],
            _ => continue,
        };
        let known = match value {
            Value::None => true,
            Value::Text(t) => words.contains(&&**t),
            _ => false,
        };
        if !known {
            return Err(Fault::Type(format!(
                "{option} must be one of: {}",
                words.join(", ")
            )));
        }
    }
    let first = args.first().unwrap_or(&Value::None);
    match info.widget {
        Widget::Buttons => match first {
            Value::Text(_) | Value::List(_) => Ok(()),
            _ => Err(wants("a text or a list", first)),
        },
        Widget::List | Widget::Table | Widget::Chart => match first {
            Value::List(_) => Ok(()),
            _ => Err(wants("a list", first)),
        },
        Widget::Slider => {
            numbers(1..3)?;
            match args.get(3) {
                None | Some(Value::None) => Ok(()),
                Some(_) => numbers(3..4),
            }
        }
        Widget::Progress | Widget::Canvas => numbers(0..1),
        Widget::Grid => match whole(first, "grid needs a number of columns")? {
            1.. => Ok(()),
            _ => Err(wants("one column at least", first)),
        },
        Widget::Line | Widget::Rect => numbers(0..4),
        Widget::Circle => numbers(0..3),
        Widget::Label => numbers(0..2),
        _ => Ok(()),
    }
}

/// What a slider `[state, min, max, step]` holds when set to `value`.
fn slide(value: &Value, args: &[Value]) -> Step<Value> {
    let get = |i: usize| args.get(i).and_then(number);
    let wanted = number(value).ok_or_else(|| needs("a slider takes a number", value))?;
    let (Some(min), Some(max)) = (get(1), get(2)) else {
        return Err(broken());
    };
    let less = |a: Num, b: Num| {
        value::compare(&from_num(a), &from_num(b)).is_some_and(core::cmp::Ordering::is_lt)
    };
    let clamp = |x: Num| {
        if less(max, x) {
            max
        } else if less(x, min) {
            min
        } else {
            x
        }
    };
    let mut result = clamp(wanted);
    if let Some(step) = get(3).filter(|&s| less(Num::Int(0), s)) {
        let apart = math::arith(Arith::Sub, result, min).map_err(math_fault)?;
        let steps = math::round(apart.to_f64() / step.to_f64());
        let steps = match step {
            Num::Int(_) => Num::Int(math::to_int(steps).map_err(math_fault)?),
            Num::Float(_) => Num::Float(steps),
        };
        let apart = math::arith(Arith::Mul, steps, step).map_err(math_fault)?;
        result = clamp(math::arith(Arith::Add, min, apart).map_err(math_fault)?);
    }
    Ok(from_num(result))
}

/// The number a text spells, else `none`.
fn parse_number(text: &str) -> Value {
    let text = text.trim();
    if let Ok(n) = text.parse() {
        return Value::Int(n);
    }
    // `inf` and `nan` are words, not numbers.
    let digits = text
        .bytes()
        .all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b));
    match text.parse::<f64>() {
        Ok(f) if digits && f.is_finite() => Value::Float(f),
        _ => Value::None,
    }
}

/// `n` rounded to `digits` after the point; with none, to a whole number.
fn round_to(n: Num, digits: Option<i64>) -> Result<Num, MathError> {
    let ten = |places: i64| math::power(Num::Float(10.0), Num::Int(places)).map(Num::to_f64);
    match (n, digits) {
        (Num::Int(n), digits) => {
            let places = digits.map_or(0, |d| d.saturating_neg()).max(0);
            if places == 0 {
                return Ok(Num::Int(n));
            }
            let Some(unit) = u32::try_from(places)
                .ok()
                .and_then(|p| 10i128.checked_pow(p))
            else {
                return Ok(Num::Int(0));
            };
            let wide = i128::from(n);
            let half = if wide < 0 { -(unit / 2) } else { unit / 2 };
            i64::try_from((wide + half) / unit * unit)
                .map(Num::Int)
                .map_err(|_| MathError::Overflow)
        }
        (Num::Float(f), None) => math::to_int(math::round(f)).map(Num::Int),
        (Num::Float(f), Some(d)) => {
            let unit = ten(d.clamp(-300, 300))?;
            let scaled = f * unit;
            // A number too large to scale has no digits that far down.
            if scaled.is_finite() {
                math::finite(math::round(scaled) / unit)
            } else {
                Ok(n)
            }
        }
    }
}
