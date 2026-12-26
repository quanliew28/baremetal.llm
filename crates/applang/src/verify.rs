//! What must hold of a program before it is run, and its byte form.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::builtins::{HostCall, BUILTINS, HOST_CALLS};
use crate::program::*;
use crate::widgets::{Param, Widget, WIDGETS};
use crate::Program;

/// Why bytes are no program, or a program may not be run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invalid {
    Damaged,
    Version(u16),
    TooLarge(&'static str),
    /// Function and instruction, and what is wrong there.
    Code(u16, u16, &'static str),
    Table(&'static str),
}

/// Names of the app, states, functions, events and tests, in bytes.
pub const MAX_NAME: usize = 256;
const MAX_USES: usize = 16;
/// Widgets open at once inside one function.
const MAX_OPEN: usize = 32;
/// Work of checking all functions; past it a program is too tangled.
const MAX_CHECK_WORK: usize = 8_000_000;
/// Notes on stacks while one function is checked: 4 MiB.
const MAX_CELLS: usize = 512 * 1024;

const MAGIC: &[u8; 4] = b"TAPB";
/// Magic, version, total length, CRC-32.
const HEADER: usize = 14;
const CRC_AT: usize = 10;

/// Checks everything the machine relies on: every index, jump, the depth of
/// the stack at each instruction, and that a view changes no state.
pub fn verify(program: &Program) -> Result<(), Invalid> {
    tables(program)?;
    let mut budget = MAX_CHECK_WORK;
    for (index, function) in program.functions.iter().enumerate() {
        Checker::new(program, index as u16, function).run(&mut budget)?;
    }
    reachability(program)
}

fn tables(program: &Program) -> Result<(), Invalid> {
    let name = |s: &String| {
        if s.len() > MAX_NAME {
            Err(Invalid::TooLarge("name"))
        } else {
            Ok(())
        }
    };
    let count = |n: usize, most: usize, what| {
        if n > most {
            Err(Invalid::TooLarge(what))
        } else {
            Ok(())
        }
    };
    count(program.uses.len(), MAX_USES, "uses")?;
    count(program.states.len(), MAX_STATES, "states")?;
    count(program.consts.len(), MAX_CONSTS, "constants")?;
    count(program.functions.len(), MAX_FUNCTIONS, "functions")?;
    count(program.events.len(), MAX_FUNCTIONS, "events")?;
    count(program.tests.len(), MAX_FUNCTIONS, "tests")?;
    name(&program.name)?;
    program.states.iter().try_for_each(name)?;
    for constant in &program.consts {
        match constant {
            Const::Float(f) if !f.is_finite() => {
                return Err(Invalid::Table("a constant is not a finite number"))
            }
            Const::Text(t) if t.len() > MAX_SOURCE_BYTES => {
                return Err(Invalid::TooLarge("constant"))
            }
            _ => {}
        }
    }
    for function in &program.functions {
        name(&function.name)?;
        count(function.code.len(), MAX_CODE, "code")?;
        if usize::from(function.locals) > MAX_LOCALS || function.params > function.locals {
            return Err(Invalid::Table("locals of a function"));
        }
        if usize::from(function.stack) > MAX_STACK {
            return Err(Invalid::TooLarge("stack"));
        }
        if function.lines.len() != function.code.len() {
            return Err(Invalid::Table("lines of a function"));
        }
    }
    let plain = |index: u16| {
        program
            .functions
            .get(usize::from(index))
            .is_some_and(|f| f.params == 0)
    };
    if !plain(program.init) {
        return Err(Invalid::Table("init"));
    }
    if !plain(program.view) {
        return Err(Invalid::Table("view"));
    }
    for event in &program.events {
        name(&event.name)?;
        if usize::from(event.function) >= program.functions.len() {
            return Err(Invalid::Table("function of an event"));
        }
    }
    for test in &program.tests {
        name(&test.name)?;
        if !plain(test.function) {
            return Err(Invalid::Table("function of a test"));
        }
    }
    let unique = |mut names: Vec<&str>| {
        names.sort_unstable();
        names.windows(2).all(|w| w.first() != w.last())
    };
    if !unique(program.states.iter().map(String::as_str).collect()) {
        return Err(Invalid::Table("two states of one name"));
    }
    if !unique(program.events.iter().map(|e| e.name.as_str()).collect()) {
        return Err(Invalid::Table("two events of one name"));
    }
    if encoded_size(program) > MAX_PROGRAM_BYTES {
        return Err(Invalid::TooLarge("program"));
    }
    Ok(())
}

/// What is known of a value on the stack.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Any,
    /// A whole number written in the code.
    Int(i64),
    None,
    Iterator,
}

/// A stack as a list from its top, so that instructions share what is below.
#[derive(Clone, Copy)]
struct Cell {
    slot: Slot,
    below: u32,
}

const EMPTY: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct State {
    top: u32,
    depth: u16,
    /// Widgets opened by this function and not yet closed.
    open: u16,
}

struct Checker<'a> {
    program: &'a Program,
    index: u16,
    function: &'a Function,
    cells: Vec<Cell>,
    at: Vec<Option<State>>,
    queued: Vec<bool>,
    queue: Vec<usize>,
}

type Step = Result<(), &'static str>;

impl<'a> Checker<'a> {
    fn new(program: &'a Program, index: u16, function: &'a Function) -> Self {
        Self {
            program,
            index,
            function,
            cells: Vec::new(),
            at: vec![None; function.code.len()],
            queued: vec![false; function.code.len()],
            queue: Vec::new(),
        }
    }

    fn fail(&self, at: usize, what: &'static str) -> Invalid {
        Invalid::Code(self.index, at as u16, what)
    }

    fn run(mut self, budget: &mut usize) -> Result<(), Invalid> {
        for (at, &op) in self.function.code.iter().enumerate() {
            self.operands(op).map_err(|what| self.fail(at, what))?;
        }
        if self.function.code.is_empty() {
            return Err(self.fail(0, "the code runs past its end"));
        }
        let start = State {
            top: EMPTY,
            depth: 0,
            open: 0,
        };
        self.reach(0, start, budget)
            .map_err(|what| self.fail(0, what))?;
        while let Some(at) = self.queue.pop() {
            if let Some(q) = self.queued.get_mut(at) {
                *q = false;
            }
            self.step(at, budget).map_err(|what| self.fail(at, what))?;
        }
        Ok(())
    }

    /// What holds of an instruction whether it is reached or not.
    fn operands(&self, op: Op) -> Step {
        let program = self.program;
        let ok = match op {
            Op::Const(i) => usize::from(i) < program.consts.len(),
            Op::LoadLocal(i) | Op::StoreLocal(i) => i < self.function.locals,
            Op::LoadState(i) | Op::StoreState(i) => usize::from(i) < program.states.len(),
            Op::Jump(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfFalseKeep(t)
            | Op::JumpIfTrueKeep(t)
            | Op::Next(t) => usize::from(t) < self.function.code.len(),
            Op::Call(f) => usize::from(f) < program.functions.len(),
            Op::Builtin(builtin, n) => BUILTINS
                .iter()
                .any(|b| b.1 == builtin && b.2 <= n && n <= b.3),
            Op::Host(call, n) => HOST_CALLS.iter().any(|h| h.1 == call && h.2 == n),
            _ => true,
        };
        if ok {
            Ok(())
        } else {
            Err("an index or a count is out of range")
        }
    }

    fn cell(&mut self, slot: Slot, below: u32) -> Result<u32, &'static str> {
        if self.cells.len() >= MAX_CELLS {
            return Err("the code is too tangled");
        }
        self.cells.push(Cell { slot, below });
        Ok((self.cells.len() - 1) as u32)
    }

    fn push(&mut self, state: &mut State, slot: Slot) -> Step {
        if usize::from(state.depth) >= usize::from(self.function.stack) {
            return Err("the stack is deeper than the function says");
        }
        state.top = self.cell(slot, state.top)?;
        state.depth += 1;
        Ok(())
    }

    fn take(&mut self, state: &mut State) -> Result<Slot, &'static str> {
        let cell = self
            .cells
            .get(state.top as usize)
            .ok_or("the stack is empty")?;
        state.top = cell.below;
        state.depth -= 1;
        Ok(cell.slot)
    }

    /// Takes a value, which may not be an iterator.
    fn value(&mut self, state: &mut State) -> Result<Slot, &'static str> {
        match self.take(state)? {
            Slot::Iterator => Err("an iterator is used as a value"),
            slot => Ok(slot),
        }
    }

    fn values(&mut self, state: &mut State, n: usize) -> Step {
        for _ in 0..n {
            self.value(state)?;
        }
        Ok(())
    }

    /// Instruction `to` can be reached with `state`.
    fn reach(&mut self, to: usize, state: State, budget: &mut usize) -> Step {
        let Some(&old) = self.at.get(to) else {
            return Err("the code runs past its end");
        };
        let merged = match old {
            None => state,
            Some(old) => {
                if old.depth != state.depth || old.open != state.open {
                    return Err("the stack or the open widgets differ between two ways here");
                }
                // Compare down to the part both share.
                let (mut a, mut b) = (old.top, state.top);
                let mut kept = Vec::new();
                let mut forgotten = 0;
                while a != b {
                    *budget = budget.checked_sub(1).ok_or("the code is too tangled")?;
                    let (Some(&x), Some(&y)) =
                        (self.cells.get(a as usize), self.cells.get(b as usize))
                    else {
                        return Err("the stack is empty");
                    };
                    if (x.slot == Slot::Iterator) != (y.slot == Slot::Iterator) {
                        return Err("the iterators differ between two ways here");
                    }
                    let slot = if x.slot == y.slot { x.slot } else { Slot::Any };
                    kept.push(slot);
                    if slot != x.slot {
                        forgotten = kept.len();
                    }
                    (a, b) = (x.below, y.below);
                }
                if forgotten == 0 {
                    return Ok(());
                }
                // Something known before is no longer: build the stack anew.
                let mut top = old.top;
                for _ in 0..forgotten {
                    top = self.cells.get(top as usize).map_or(EMPTY, |c| c.below);
                }
                for &slot in kept.iter().take(forgotten).rev() {
                    top = self.cell(slot, top)?;
                }
                State { top, ..old }
            }
        };
        if let Some(at) = self.at.get_mut(to) {
            *at = Some(merged);
        }
        if let Some(q) = self.queued.get_mut(to) {
            if !*q {
                *q = true;
                self.queue.push(to);
            }
        }
        Ok(())
    }

    fn step(&mut self, at: usize, budget: &mut usize) -> Step {
        *budget = budget.checked_sub(1).ok_or("the code is too tangled")?;
        let (Some(&op), Some(&Some(mut s))) = (self.function.code.get(at), self.at.get(at)) else {
            return Err("the code runs past its end");
        };
        let program = self.program;
        match op {
            Op::Const(i) => {
                let slot = match program.consts.get(usize::from(i)) {
                    Some(&Const::Int(n)) => Slot::Int(n),
                    _ => Slot::Any,
                };
                self.push(&mut s, slot)?;
            }
            Op::Int(n) => self.push(&mut s, Slot::Int(i64::from(n)))?,
            Op::None => self.push(&mut s, Slot::None)?,
            Op::True | Op::False | Op::LoadLocal(_) | Op::LoadState(_) => {
                self.push(&mut s, Slot::Any)?
            }
            Op::StoreLocal(_) | Op::StoreState(_) | Op::Expect | Op::Tap => {
                self.value(&mut s)?;
            }
            Op::Pop => {
                self.take(&mut s)?;
            }
            Op::Dup => {
                let slot = self.value(&mut s)?;
                self.push(&mut s, slot)?;
                self.push(&mut s, slot)?;
            }
            Op::Add
            | Op::Sub
            | Op::Mul
            | Op::Div
            | Op::Mod
            | Op::Eq
            | Op::Ne
            | Op::Lt
            | Op::Le
            | Op::Gt
            | Op::Ge
            | Op::Index => {
                self.values(&mut s, 2)?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Neg | Op::Not => {
                self.value(&mut s)?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Jump(t) => return self.reach(usize::from(t), s, budget),
            Op::JumpIfFalse(t) => {
                self.value(&mut s)?;
                self.reach(usize::from(t), s, budget)?;
            }
            Op::JumpIfFalseKeep(t) | Op::JumpIfTrueKeep(t) => {
                let slot = self.value(&mut s)?;
                let mut kept = s;
                self.push(&mut kept, slot)?;
                self.reach(usize::from(t), kept, budget)?;
            }
            Op::List(n) => {
                self.values(&mut s, usize::from(n))?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Map(n) => {
                self.values(&mut s, 2 * usize::from(n))?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::SetIndex => {
                self.values(&mut s, 3)?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Iterate => {
                self.value(&mut s)?;
                self.push(&mut s, Slot::Iterator)?;
            }
            Op::Next(t) => {
                let mut done = s;
                if self.take(&mut done)? != Slot::Iterator {
                    return Err("`next` needs an iterator");
                }
                self.reach(usize::from(t), done, budget)?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Call(f) => {
                let params = program
                    .functions
                    .get(usize::from(f))
                    .map_or(0, |f| f.params);
                self.values(&mut s, usize::from(params))?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Builtin(_, n) | Op::Host(_, n) => {
                self.values(&mut s, usize::from(n))?;
                self.push(&mut s, Slot::Any)?;
            }
            Op::Return => {
                self.value(&mut s)?;
                return if s.open == 0 {
                    Ok(())
                } else {
                    Err("a widget is left open")
                };
            }
            Op::Widget(widget) => self.widget(&mut s, widget)?,
            Op::Close => {
                s.open = s.open.checked_sub(1).ok_or("nothing to close")?;
            }
            Op::Enter => {
                self.value(&mut s)?;
                let state = self.value(&mut s)?;
                index_of(state, program.states.len(), "`enter` needs a state")?;
            }
        }
        self.reach(at + 1, s, budget)
    }

    fn widget(&mut self, s: &mut State, widget: Widget) -> Step {
        let info = WIDGETS
            .iter()
            .find(|w| w.widget == widget)
            .ok_or("an unknown widget")?;
        for &param in info.params.iter().rev() {
            let slot = self.value(s)?;
            match param {
                Param::Value | Param::Option(_) => {}
                Param::State => index_of(slot, self.program.states.len(), "a state is needed")?,
                Param::Handler => index_of(slot, self.program.events.len(), "an event is needed")?,
                Param::OptionalHandler if slot == Slot::None => {}
                Param::OptionalHandler => {
                    index_of(slot, self.program.events.len(), "an event is needed")?
                }
            }
        }
        if info.holds {
            if usize::from(s.open) >= MAX_OPEN {
                return Err("widgets are nested too deep");
            }
            s.open += 1;
        }
        Ok(())
    }
}

fn index_of(slot: Slot, len: usize, what: &'static str) -> Step {
    match slot {
        Slot::Int(n) if usize::try_from(n).is_ok_and(|n| n < len) => Ok(()),
        _ => Err(what),
    }
}

/// The functions that calls lead to from `roots`.
fn reached(program: &Program, roots: impl Iterator<Item = u16>) -> Vec<bool> {
    let mut seen = vec![false; program.functions.len()];
    let mut queue: Vec<u16> = roots.collect();
    while let Some(index) = queue.pop() {
        let at = usize::from(index);
        let (Some(seen), Some(function)) = (seen.get_mut(at), program.functions.get(at)) else {
            continue;
        };
        if !core::mem::replace(seen, true) {
            queue.extend(function.code.iter().filter_map(|op| match op {
                Op::Call(f) => Some(*f),
                _ => None,
            }));
        }
    }
    seen
}

/// Where each kind of instruction may be run from.
fn reachability(program: &Program) -> Result<(), Invalid> {
    let view = reached(program, core::iter::once(program.view));
    let redrawn = reached(program, [program.init, program.view].into_iter());
    let events = program.events.iter().map(|e| e.function);
    let outside_tests = reached(program, events.clone().chain([program.init, program.view]));
    let tests = program.tests.iter().map(|t| t.function);
    let not_view = reached(program, events.chain(tests).chain([program.init]));
    for (index, function) in program.functions.iter().enumerate() {
        let is = |set: &[bool]| set.get(index).copied().unwrap_or(false);
        for (at, op) in function.code.iter().enumerate() {
            let what = match op {
                Op::StoreState(_) if is(&view) => "the view may not change a state",
                Op::Host(HostCall::Ask | HostCall::Fetch, _) if is(&redrawn) => {
                    "only an event may ask or fetch"
                }
                Op::Tap | Op::Enter | Op::Expect if is(&outside_tests) => {
                    "only a test may tap, enter or expect"
                }
                Op::Widget(_) | Op::Close if is(&not_view) => "only the view may show widgets",
                _ => continue,
            };
            return Err(Invalid::Code(index as u16, at as u16, what));
        }
    }
    Ok(())
}

fn crc32(parts: [&[u8]; 2]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 == 1 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    let mut crc = !0u32;
    for &byte in parts.iter().flat_map(|p| p.iter()) {
        crc = TABLE[usize::from(crc as u8 ^ byte)] ^ (crc >> 8);
    }
    !crc
}

/// The checksum of a byte form: of everything but the four bytes that hold it.
fn checksum(bytes: &[u8]) -> u32 {
    crc32([
        bytes.get(..CRC_AT).unwrap_or(&[]),
        bytes.get(HEADER..).unwrap_or(&[]),
    ])
}

fn op_size(op: Op) -> usize {
    match op {
        Op::Int(_) => 5,
        Op::Const(_)
        | Op::Jump(_)
        | Op::JumpIfFalse(_)
        | Op::JumpIfFalseKeep(_)
        | Op::JumpIfTrueKeep(_)
        | Op::List(_)
        | Op::Map(_)
        | Op::Next(_)
        | Op::Call(_)
        | Op::Builtin(..)
        | Op::Host(..) => 3,
        Op::LoadLocal(_)
        | Op::StoreLocal(_)
        | Op::LoadState(_)
        | Op::StoreState(_)
        | Op::Widget(_) => 2,
        _ => 1,
    }
}

fn encoded_size(program: &Program) -> usize {
    let text = |s: &String| 2 + s.len();
    let constant = |c: &Const| match c {
        Const::Int(_) | Const::Float(_) => 9,
        Const::Text(t) => 5 + t.len(),
    };
    let function = |f: &Function| {
        text(&f.name) + 8 + f.code.iter().map(|&op| op_size(op)).sum::<usize>() + 4 * f.lines.len()
    };
    HEADER
        + text(&program.name)
        + 1
        + program.uses.len()
        + 2
        + program.states.iter().map(text).sum::<usize>()
        + 2
        + program.consts.iter().map(constant).sum::<usize>()
        + 2
        + program.functions.iter().map(function).sum::<usize>()
        + 4
        + 2
        + program
            .events
            .iter()
            .map(|e| text(&e.name) + 2)
            .sum::<usize>()
        + 2
        + program
            .tests
            .iter()
            .map(|t| text(&t.name) + 2)
            .sum::<usize>()
}

struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn text(&mut self, v: &str) {
        self.u16(v.len() as u16);
        self.0.extend_from_slice(v.as_bytes());
    }

    fn op(&mut self, op: Op) {
        let (code, wide): (u8, Option<u16>) = match op {
            Op::Const(i) => (0, Some(i)),
            Op::Int(n) => {
                self.u8(1);
                return self.u32(n as u32);
            }
            Op::None => (2, None),
            Op::True => (3, None),
            Op::False => (4, None),
            Op::LoadLocal(i) => return self.pair(5, i),
            Op::StoreLocal(i) => return self.pair(6, i),
            Op::LoadState(i) => return self.pair(7, i),
            Op::StoreState(i) => return self.pair(8, i),
            Op::Pop => (9, None),
            Op::Dup => (10, None),
            Op::Add => (11, None),
            Op::Sub => (12, None),
            Op::Mul => (13, None),
            Op::Div => (14, None),
            Op::Mod => (15, None),
            Op::Neg => (16, None),
            Op::Not => (17, None),
            Op::Eq => (18, None),
            Op::Ne => (19, None),
            Op::Lt => (20, None),
            Op::Le => (21, None),
            Op::Gt => (22, None),
            Op::Ge => (23, None),
            Op::Jump(t) => (24, Some(t)),
            Op::JumpIfFalse(t) => (25, Some(t)),
            Op::JumpIfFalseKeep(t) => (26, Some(t)),
            Op::JumpIfTrueKeep(t) => (27, Some(t)),
            Op::List(n) => (28, Some(n)),
            Op::Map(n) => (29, Some(n)),
            Op::Index => (30, None),
            Op::SetIndex => (31, None),
            Op::Iterate => (32, None),
            Op::Next(t) => (33, Some(t)),
            Op::Call(f) => (34, Some(f)),
            Op::Builtin(b, n) => {
                self.pair(35, b as u8);
                return self.u8(n);
            }
            Op::Host(h, n) => {
                self.pair(36, h as u8);
                return self.u8(n);
            }
            Op::Return => (37, None),
            Op::Widget(w) => return self.pair(38, w as u8),
            Op::Close => (39, None),
            Op::Tap => (40, None),
            Op::Enter => (41, None),
            Op::Expect => (42, None),
        };
        self.u8(code);
        if let Some(wide) = wide {
            self.u16(wide);
        }
    }

    fn pair(&mut self, a: u8, b: u8) {
        self.u8(a);
        self.u8(b);
    }
}

/// Magic, version, length, CRC-32 and the tables. `program` is one that
/// [`verify`] accepts; of another the bytes may not read back.
pub fn to_bytes(program: &Program) -> Vec<u8> {
    let mut w = Writer(Vec::with_capacity(
        encoded_size(program).min(MAX_PROGRAM_BYTES),
    ));
    w.0.extend_from_slice(MAGIC);
    w.u16(BYTECODE_VERSION);
    w.u32(0);
    w.u32(0);
    w.text(&program.name);
    w.u8(program.uses.len() as u8);
    for &u in &program.uses {
        w.u8(u as u8);
    }
    w.u16(program.states.len() as u16);
    for state in &program.states {
        w.text(state);
    }
    w.u16(program.consts.len() as u16);
    for constant in &program.consts {
        match constant {
            Const::Int(n) => {
                w.u8(0);
                w.u64(*n as u64);
            }
            Const::Float(f) => {
                w.u8(1);
                w.u64(f.to_bits());
            }
            Const::Text(t) => {
                w.u8(2);
                w.u32(t.len() as u32);
                w.0.extend_from_slice(t.as_bytes());
            }
        }
    }
    w.u16(program.functions.len() as u16);
    for f in &program.functions {
        w.text(&f.name);
        w.u8(f.params);
        w.u8(f.locals);
        w.u16(f.stack);
        w.u32(f.code.len() as u32);
        for &op in &f.code {
            w.op(op);
        }
        for &line in &f.lines {
            w.u32(line);
        }
    }
    w.u16(program.init);
    w.u16(program.view);
    w.u16(program.events.len() as u16);
    for event in &program.events {
        w.text(&event.name);
        w.u16(event.function);
    }
    w.u16(program.tests.len() as u16);
    for test in &program.tests {
        w.text(&test.name);
        w.u16(test.function);
    }
    let mut bytes = w.0;
    let length = (bytes.len() as u32).to_le_bytes();
    if let Some(field) = bytes.get_mut(6..CRC_AT) {
        field.copy_from_slice(&length);
    }
    let crc = checksum(&bytes).to_le_bytes();
    if let Some(field) = bytes.get_mut(CRC_AT..HEADER) {
        field.copy_from_slice(&crc);
    }
    bytes
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], Invalid> {
        let (head, rest) = self.0.split_at_checked(n).ok_or(Invalid::Damaged)?;
        self.0 = rest;
        Ok(head)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], Invalid> {
        self.bytes(N)?.try_into().map_err(|_| Invalid::Damaged)
    }
    fn u8(&mut self) -> Result<u8, Invalid> {
        Ok(u8::from_le_bytes(self.array()?))
    }
    fn u16(&mut self) -> Result<u16, Invalid> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32, Invalid> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, Invalid> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self, length: usize) -> Result<String, Invalid> {
        let bytes = self.bytes(length)?;
        core::str::from_utf8(bytes)
            .map(String::from)
            .map_err(|_| Invalid::Damaged)
    }
    fn text(&mut self) -> Result<String, Invalid> {
        let length = usize::from(self.u16()?);
        self.string(length)
    }
    /// A count of things of at least `size` bytes each, checked before room
    /// for them is made.
    fn count(&self, n: usize, most: usize, size: usize) -> Result<usize, Invalid> {
        if n > most {
            Err(Invalid::TooLarge("count"))
        } else if n * size > self.0.len() {
            Err(Invalid::Damaged)
        } else {
            Ok(n)
        }
    }
    fn list<T>(
        &mut self,
        n: usize,
        most: usize,
        size: usize,
        mut item: impl FnMut(&mut Self) -> Result<T, Invalid>,
    ) -> Result<Vec<T>, Invalid> {
        let n = self.count(n, most, size)?;
        let mut list = Vec::new();
        list.try_reserve_exact(n)
            .map_err(|_| Invalid::TooLarge("memory"))?;
        for _ in 0..n {
            list.push(item(self)?);
        }
        Ok(list)
    }

    fn op(&mut self) -> Result<Op, Invalid> {
        Ok(match self.u8()? {
            0 => Op::Const(self.u16()?),
            1 => Op::Int(self.u32()? as i32),
            2 => Op::None,
            3 => Op::True,
            4 => Op::False,
            5 => Op::LoadLocal(self.u8()?),
            6 => Op::StoreLocal(self.u8()?),
            7 => Op::LoadState(self.u8()?),
            8 => Op::StoreState(self.u8()?),
            9 => Op::Pop,
            10 => Op::Dup,
            11 => Op::Add,
            12 => Op::Sub,
            13 => Op::Mul,
            14 => Op::Div,
            15 => Op::Mod,
            16 => Op::Neg,
            17 => Op::Not,
            18 => Op::Eq,
            19 => Op::Ne,
            20 => Op::Lt,
            21 => Op::Le,
            22 => Op::Gt,
            23 => Op::Ge,
            24 => Op::Jump(self.u16()?),
            25 => Op::JumpIfFalse(self.u16()?),
            26 => Op::JumpIfFalseKeep(self.u16()?),
            27 => Op::JumpIfTrueKeep(self.u16()?),
            28 => Op::List(self.u16()?),
            29 => Op::Map(self.u16()?),
            30 => Op::Index,
            31 => Op::SetIndex,
            32 => Op::Iterate,
            33 => Op::Next(self.u16()?),
            34 => Op::Call(self.u16()?),
            35 => {
                let id = self.u8()?;
                let builtin = BUILTINS.iter().find(|b| b.1 as u8 == id);
                Op::Builtin(builtin.ok_or(Invalid::Damaged)?.1, self.u8()?)
            }
            36 => {
                let id = self.u8()?;
                let call = HOST_CALLS.iter().find(|h| h.1 as u8 == id);
                Op::Host(call.ok_or(Invalid::Damaged)?.1, self.u8()?)
            }
            37 => Op::Return,
            38 => {
                let id = self.u8()?;
                let info = WIDGETS.iter().find(|w| w.widget as u8 == id);
                Op::Widget(info.ok_or(Invalid::Damaged)?.widget)
            }
            39 => Op::Close,
            40 => Op::Tap,
            41 => Op::Enter,
            42 => Op::Expect,
            _ => return Err(Invalid::Damaged),
        })
    }

    fn constant(&mut self) -> Result<Const, Invalid> {
        Ok(match self.u8()? {
            0 => Const::Int(self.u64()? as i64),
            1 => Const::Float(f64::from_bits(self.u64()?)),
            2 => {
                let length = self.u32()? as usize;
                Const::Text(self.string(length)?)
            }
            _ => return Err(Invalid::Damaged),
        })
    }

    fn function(&mut self) -> Result<Function, Invalid> {
        let name = self.text()?;
        let params = self.u8()?;
        let locals = self.u8()?;
        let stack = self.u16()?;
        let n = self.u32()? as usize;
        // Each instruction takes a byte at least, and four for its line.
        let code = self.list(n, MAX_CODE, 5, Self::op)?;
        let lines = self.list(n, MAX_CODE, 4, Self::u32)?;
        Ok(Function {
            name,
            params,
            locals,
            stack,
            code,
            lines,
        })
    }
}

/// Reads and verifies.
pub fn from_bytes(bytes: &[u8]) -> Result<Program, Invalid> {
    if bytes.len() > MAX_PROGRAM_BYTES {
        return Err(Invalid::TooLarge("program"));
    }
    let mut r = Reader(bytes);
    if r.bytes(4)? != MAGIC {
        return Err(Invalid::Damaged);
    }
    let version = r.u16()?;
    if version != BYTECODE_VERSION {
        return Err(Invalid::Version(version));
    }
    if r.u32()? as usize != bytes.len() || r.u32()? != checksum(bytes) {
        return Err(Invalid::Damaged);
    }
    let name = r.text()?;
    let n = usize::from(r.u8()?);
    let uses = r.list(n, MAX_USES, 1, |r| {
        let id = r.u8()?;
        let used = USES.iter().find(|u| u.1 as u8 == id);
        Ok(used.ok_or(Invalid::Damaged)?.1)
    })?;
    let n = usize::from(r.u16()?);
    let states = r.list(n, MAX_STATES, 2, Reader::text)?;
    let n = usize::from(r.u16()?);
    let consts = r.list(n, MAX_CONSTS, 5, Reader::constant)?;
    let n = usize::from(r.u16()?);
    let functions = r.list(n, MAX_FUNCTIONS, 10, Reader::function)?;
    let init = r.u16()?;
    let view = r.u16()?;
    let n = usize::from(r.u16()?);
    let events = r.list(n, MAX_FUNCTIONS, 4, |r| {
        Ok(Event {
            name: r.text()?,
            function: r.u16()?,
        })
    })?;
    let n = usize::from(r.u16()?);
    let tests = r.list(n, MAX_FUNCTIONS, 4, |r| {
        Ok(Test {
            name: r.text()?,
            function: r.u16()?,
        })
    })?;
    if !r.0.is_empty() {
        return Err(Invalid::Damaged);
    }
    let program = Program {
        name,
        uses,
        states,
        consts,
        functions,
        init,
        view,
        events,
        tests,
    };
    verify(&program)?;
    Ok(program)
}
