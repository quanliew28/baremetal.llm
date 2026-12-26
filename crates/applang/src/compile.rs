//! Source to [`Program`].
//!
//! The order of [`Program::functions`] is: the states' setup, the view, the
//! functions, the handlers, the tests.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::ast::*;
use crate::builtins::{BUILTINS, HOST_CALLS};
use crate::diagnostic::{Diagnostic, Kind};
use crate::lexer::Fault;
use crate::parser::{diagnostic, parse, MAX_KEPT};
use crate::program::*;
use crate::verify::MAX_NAME;
use crate::widgets::{Param, Widget, WidgetInfo, WIDGETS};

/// Checks and compiles `source`. Every fault that can be told apart is
/// reported, at most [`MAX_DIAGNOSTICS`], in the order of the lines.
pub fn compile(source: &str) -> Result<Program, Vec<Diagnostic>> {
    compile_with_notes(source).map(|(program, _)| program)
}

/// As [`compile`], and with what is no fault but worth saying: handlers that
/// nothing calls.
pub fn compile_with_notes(source: &str) -> Result<(Program, Vec<Diagnostic>), Vec<Diagnostic>> {
    let parsed = parse(source);
    let lines: Vec<&str> = source.lines().collect();
    let mut found = parsed.diagnostics;
    let mut compiler = Compiler::new(&parsed.app, &lines, &parsed.broken);
    // A source that was not read at all has nothing to check.
    if source.len() <= MAX_SOURCE_BYTES && !source.trim().is_empty() {
        compiler.app();
    }
    found.append(&mut compiler.faults);
    if found.is_empty() {
        return Ok((compiler.program, compiler.notes));
    }
    found.sort_by_key(|d| (d.line, d.column));
    found.dedup_by(|a, b| a.line == b.line && a.message == b.message);
    found.truncate(MAX_DIAGNOSTICS);
    Err(found)
}

pub const MAX_DIAGNOSTICS: usize = 8;

/// Items of a list put on the stack at once; longer lists are joined.
const LIST_PIECE: usize = 64;
const MAX_MAP_PAIRS: usize = 100;
const MAX_CANDIDATES: usize = 600;

const SIZES: &[&str] = &["small", "normal", "large", "huge"];
const COLORS: &[&str] = &["accent", "good", "warn", "bad", "dim"];

/// Names small models take from other languages.
const FOREIGN: &[(&str, &str)] = &[
    ("print", "show it in view: with text(value)"),
    ("int", "write num(text), or floor(number)"),
    ("float", "write num(text)"),
    ("string", "write str(value)"),
    ("length", "write len(value)"),
    ("push", "write list = append(list, item)"),
    ("time", "write now() and add the line: uses time"),
    ("random", "there is no random; make a number from now()"),
    ("eval", "write calc(text)"),
];

#[derive(Clone, Copy, PartialEq)]
enum Place {
    State,
    View,
    Function,
    Handler,
    Test,
}

enum Open {
    Loop {
        /// Where `continue` goes.
        start: usize,
        /// An iterator is on the stack.
        iterator: bool,
        breaks: Vec<usize>,
    },
    Container,
}

struct Local {
    name: String,
    /// Set on some path before here.
    set: bool,
}

struct Body {
    place: Place,
    params: usize,
    locals: Vec<Local>,
    code: Vec<Op>,
    lines: Vec<u32>,
    open: Vec<Open>,
    canvas: usize,
    /// States declared before the one being set up.
    states: usize,
}

impl Body {
    fn new(place: Place) -> Self {
        Self {
            place,
            params: 0,
            locals: Vec::new(),
            code: Vec::new(),
            lines: Vec::new(),
            open: Vec::new(),
            canvas: 0,
            states: usize::MAX,
        }
    }
    fn local(&self, name: &str) -> Option<usize> {
        self.locals.iter().position(|l| l.name == name)
    }
}

/// What a function does, itself or through those it calls.
#[derive(Clone, Copy, Default)]
struct Effects {
    writes: bool,
    requests: bool,
}

struct Compiler<'a> {
    app: &'a App,
    source: &'a [&'a str],
    broken: &'a [String],
    faults: Vec<Diagnostic>,
    notes: Vec<Diagnostic>,
    program: Program,
    body: Body,
    /// Of `app.functions`, then `app.handlers`.
    effects: Vec<Effects>,
    used_handlers: Vec<bool>,
    total_code: usize,
    full: bool,
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<u8> = b.bytes().map(|c| c.to_ascii_lowercase()).collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.bytes().map(|c| c.to_ascii_lowercase()).enumerate() {
        let mut diagonal = i;
        let mut left = i + 1;
        for (y, cell) in b.iter().zip(row.iter_mut().skip(1)) {
            let value = (diagonal + usize::from(x != *y))
                .min(*cell + 1)
                .min(left + 1);
            diagonal = *cell;
            *cell = value;
            left = value;
        }
        if let Some(first) = row.first_mut() {
            *first = i + 1;
        }
    }
    row.last().copied().unwrap_or(0)
}

/// The known name closest to `name`, if one is close.
fn nearest<'n>(name: &str, known: impl Iterator<Item = &'n str>) -> Option<&'n str> {
    if name.len() > 32 {
        return None;
    }
    let near = ((name.len() + 1) / 3).max(1);
    known
        .take(MAX_CANDIDATES)
        .filter(|k| k.len() <= 32)
        .map(|k| (edit_distance(name, k), k))
        .filter(|(d, k)| *d <= near && *d < name.len().max(k.len()))
        .min_by_key(|(d, _)| *d)
        .map(|(_, k)| k)
}

/// Every statement of a block and of the blocks in it.
fn walk<'b>(block: &'b [Stmt], visit: &mut dyn FnMut(&'b Stmt)) {
    for stmt in block {
        visit(stmt);
        match &stmt.kind {
            StmtKind::If { arms, otherwise } => {
                for (_, body) in arms {
                    walk(body, visit);
                }
                if let Some(body) = otherwise {
                    walk(body, visit);
                }
            }
            StmtKind::For { body, .. }
            | StmtKind::While { body, .. }
            | StmtKind::Call {
                body: Some(body), ..
            } => walk(body, visit),
            _ => {}
        }
    }
}

fn each_call<'b>(e: &'b Expr, visit: &mut dyn FnMut(&'b str)) {
    match &e.kind {
        ExprKind::List(items) => items.iter().for_each(|e| each_call(e, visit)),
        ExprKind::Map(pairs) => pairs.iter().for_each(|(k, v)| {
            each_call(k, visit);
            each_call(v, visit);
        }),
        ExprKind::Unary(_, a) => each_call(a, visit),
        ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
            each_call(a, visit);
            each_call(b, visit);
        }
        ExprKind::Call(name, args) => {
            visit(name);
            args.iter().for_each(|a| each_call(&a.value, visit));
        }
        _ => {}
    }
}

/// The calls a statement makes itself, not those of its blocks.
fn own_calls<'b>(stmt: &'b Stmt, visit: &mut dyn FnMut(&'b str)) {
    match &stmt.kind {
        StmtKind::Assign { index, value, .. } => {
            if let Some(index) = index {
                each_call(index, visit);
            }
            each_call(value, visit);
        }
        StmtKind::If { arms, .. } => arms.iter().for_each(|(c, _)| each_call(c, visit)),
        StmtKind::For { list, .. } => each_call(list, visit),
        StmtKind::While { condition, .. } => each_call(condition, visit),
        StmtKind::Return(Some(value)) => each_call(value, visit),
        StmtKind::Call { name, args, .. } => {
            visit(name);
            args.iter().for_each(|a| each_call(&a.value, visit));
        }
        _ => {}
    }
}

/// The value of whole-number arithmetic on constants that cannot fail.
fn constant(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Unary(UnOp::Neg, a) => constant(a)?.checked_neg(),
        ExprKind::Binary(op, a, b) => {
            let fold = match op {
                BinOp::Add => i64::checked_add,
                BinOp::Sub => i64::checked_sub,
                BinOp::Mul => i64::checked_mul,
                _ => return None,
            };
            fold(constant(a)?, constant(b)?)
        }
        _ => None,
    }
}

impl<'a> Compiler<'a> {
    fn new(app: &'a App, source: &'a [&'a str], broken: &'a [String]) -> Self {
        Self {
            app,
            source,
            broken,
            faults: Vec::new(),
            notes: Vec::new(),
            program: Program::default(),
            body: Body::new(Place::State),
            effects: Vec::new(),
            used_handlers: app.handlers.iter().map(|_| false).collect(),
            total_code: 0,
            full: false,
        }
    }

    fn fault(&mut self, at: At, kind: Kind, message: String, hint: String) {
        if self.faults.len() < MAX_KEPT {
            let fault = Fault {
                line: at.line.max(1),
                column: at.column.max(1),
                kind,
                message,
                hint: (!hint.is_empty()).then_some(hint),
            };
            self.faults.push(diagnostic(self.source, fault));
        }
    }

    fn not_allowed(&mut self, at: At, message: &str, hint: &str) {
        self.fault(at, Kind::NotAllowed, message.into(), hint.into());
    }

    fn limit(&mut self, at: At, what: &str, most: usize) {
        self.fault(
            at,
            Kind::TooLarge,
            format!("more than {most} {what}"),
            "make the app smaller".into(),
        );
    }

    fn state_index(&self, name: &str) -> Option<usize> {
        self.app
            .states
            .iter()
            .take(MAX_STATES)
            .position(|s| s.name == name)
    }

    fn function_index(&self, name: &str) -> Option<usize> {
        self.app.functions.iter().position(|f| f.name == name)
    }

    fn handler_index(&self, name: &str) -> Option<usize> {
        self.app.handlers.iter().position(|f| f.name == name)
    }

    fn is_broken(&self, name: &str) -> bool {
        self.broken.iter().any(|b| b == name)
    }

    fn unknown<'n>(
        &mut self,
        at: At,
        what: &str,
        name: &str,
        known: impl Iterator<Item = &'n str>,
        otherwise: String,
    ) {
        if self.is_broken(name) || self.faults.len() >= MAX_KEPT {
            return;
        }
        let hint = match FOREIGN.iter().find(|(n, _)| *n == name) {
            Some((_, hint)) => (*hint).into(),
            None => match nearest(name, known) {
                Some(near) => format!("did you mean `{near}`?"),
                None => otherwise,
            },
        };
        self.fault(
            at,
            Kind::UnknownName,
            format!("there is no {what} `{name}`"),
            hint,
        );
    }

    /// A name the program keeps: the machine refuses a longer one.
    fn name_fits(&mut self, at: At, what: &str, name: &str) {
        if name.len() > MAX_NAME {
            self.fault(
                at,
                Kind::TooLarge,
                format!("the name of {what} is longer than {MAX_NAME} bytes"),
                "use a shorter name".into(),
            );
        }
    }

    fn declarations(&mut self) {
        let app = self.app;
        self.name_fits(At::default(), "the app", &app.name);
        for state in &app.states {
            self.name_fits(state.at, "a state", &state.name);
        }
        for f in app.functions.iter().chain(&app.handlers) {
            self.name_fits(f.at, "a function or handler", &f.name);
        }
        for test in &app.tests {
            self.name_fits(test.at, "a test", &test.name);
        }
        let mut seen: Vec<&str> = Vec::new();
        for state in &app.states {
            if seen.contains(&state.name.as_str()) {
                self.fault(
                    state.at,
                    Kind::Duplicate,
                    format!("the state `{}` is declared twice", state.name),
                    "remove one of the two lines".into(),
                );
            }
            seen.push(&state.name);
        }
        if let Some(state) = app.states.get(MAX_STATES) {
            self.limit(state.at, "states", MAX_STATES);
        }
        let mut seen: Vec<&str> = Vec::new();
        for f in app.functions.iter().chain(&app.handlers) {
            let name = f.name.as_str();
            let taken = BUILTINS.iter().any(|b| b.0 == name)
                || HOST_CALLS.iter().any(|h| h.0 == name)
                || widget(name).is_some()
                || ["tap", "enter", "expect"].contains(&name);
            if taken {
                self.fault(
                    f.at,
                    Kind::Duplicate,
                    format!("`{name}` is already a name of the language"),
                    format!("call yours something else, such as `my_{name}`"),
                );
            } else if seen.contains(&name) {
                self.fault(
                    f.at,
                    Kind::Duplicate,
                    format!("`{name}` is defined twice"),
                    "keep one, or give them two names".into(),
                );
            }
            seen.push(name);
            for (i, param) in f.params.iter().enumerate() {
                if f.params.iter().take(i).any(|p| p == param) {
                    self.fault(
                        f.at,
                        Kind::Duplicate,
                        format!("the parameter `{param}` is named twice"),
                        "give each parameter its own name".into(),
                    );
                }
                if app.states.iter().any(|s| s.name == *param) {
                    self.fault(
                        f.at,
                        Kind::Duplicate,
                        format!("`{param}` is both a state and a parameter"),
                        "rename the parameter".into(),
                    );
                }
            }
            if f.params.len() > MAX_LOCALS {
                self.limit(f.at, "parameters", MAX_LOCALS);
            }
        }
        for h in &app.handlers {
            if h.params.len() > 1 {
                self.fault(
                    h.at,
                    Kind::WrongArguments,
                    format!("the handler `{}` takes too much", h.name),
                    format!("an event gives one value: on {}(item):", h.name),
                );
            }
        }
        for (i, test) in app.tests.iter().enumerate() {
            if app.tests.iter().take(i).any(|t| t.name == test.name) {
                self.fault(
                    test.at,
                    Kind::Duplicate,
                    "two tests have the same name".into(),
                    "give each test its own name".into(),
                );
            }
        }
    }

    fn effects(&mut self) {
        let app = self.app;
        let all: Vec<&Func> = app.functions.iter().chain(&app.handlers).collect();
        let mut effects: Vec<Effects> = Vec::new();
        let mut calls: Vec<Vec<usize>> = Vec::new();
        for f in &all {
            let mut effect = Effects::default();
            let mut called = Vec::new();
            walk(&f.body, &mut |stmt| {
                if let StmtKind::Assign { name, .. } | StmtKind::For { var: name, .. } = &stmt.kind
                {
                    effect.writes |=
                        !f.params.contains(name) && app.states.iter().any(|s| s.name == *name);
                }
                own_calls(stmt, &mut |name| {
                    effect.requests |= name == "ask" || name == "fetch";
                    if let Some(i) = all.iter().position(|f| f.name == name) {
                        if !called.contains(&i) {
                            called.push(i);
                        }
                    }
                });
            });
            effects.push(effect);
            calls.push(called);
        }
        loop {
            let mut changed = false;
            for (i, called) in calls.iter().enumerate() {
                for &j in called {
                    let other = effects.get(j).copied().unwrap_or_default();
                    if let Some(own) = effects.get_mut(i) {
                        changed |=
                            (other.writes && !own.writes) || (other.requests && !own.requests);
                        own.writes |= other.writes;
                        own.requests |= other.requests;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.effects = effects;
    }

    fn app(&mut self) {
        let app = self.app;
        self.program.name = app.name.clone();
        self.program.uses = app.uses.iter().map(|(u, _)| *u).collect();
        self.program.states = app.states.iter().map(|s| s.name.clone()).collect();
        let count = 2 + app.functions.len() + app.handlers.len() + app.tests.len();
        if count > MAX_FUNCTIONS {
            let at = At { line: 1, column: 1 };
            self.limit(at, "functions, handlers and tests", MAX_FUNCTIONS - 2);
            return;
        }
        self.declarations();
        self.effects();

        self.body = Body::new(Place::State);
        for (i, state) in app.states.iter().enumerate().take(MAX_STATES) {
            self.body.states = i;
            self.expr(&state.value);
            self.emit(Op::StoreState(i as u8), state.at);
        }
        self.program.init = self.finish("init", At::default());

        self.body = Body::new(Place::View);
        let at = match &app.view {
            Some(view) => {
                self.block(&view.body);
                view.at
            }
            None => {
                if !self.is_broken("view") {
                    self.fault(
                        At::default(),
                        Kind::Syntax,
                        "the app has no `view:`".into(),
                        "add a `view:` block with the widgets to show".into(),
                    );
                }
                At::default()
            }
        };
        self.program.view = self.finish("view", at);

        for f in &app.functions {
            self.function(f, Place::Function);
        }
        for h in &app.handlers {
            let index = self.function(h, Place::Handler);
            self.program.events.push(Event {
                name: h.name.clone(),
                function: index,
            });
        }
        for test in &app.tests {
            self.body = Body::new(Place::Test);
            self.declare_locals(&test.body);
            self.block(&test.body);
            let index = self.finish(&test.name, test.at);
            self.program.tests.push(Test {
                name: test.name.clone(),
                function: index,
            });
        }
        for (h, used) in app.handlers.iter().zip(&self.used_handlers) {
            if !used && !SYSTEM_EVENTS.contains(&h.name.as_str()) {
                let fault = Fault {
                    line: h.at.line.max(1),
                    column: 1,
                    kind: Kind::NotAllowed,
                    message: format!("nothing calls the handler `{}`", h.name),
                    hint: Some(format!("name it in a widget: button(\"Go\", {})", h.name)),
                };
                if self.notes.len() < MAX_DIAGNOSTICS {
                    self.notes.push(diagnostic(self.source, fault));
                }
            }
        }
    }

    fn function(&mut self, f: &'a Func, place: Place) -> u16 {
        self.body = Body::new(place);
        self.body.params = f.params.len();
        for param in f.params.iter().take(MAX_LOCALS) {
            self.body.locals.push(Local {
                name: param.clone(),
                set: true,
            });
        }
        self.declare_locals(&f.body);
        self.block(&f.body);
        self.finish(&f.name, f.at)
    }

    /// Makes a slot for every name the body sets that is no state.
    fn declare_locals(&mut self, block: &[Stmt]) {
        let mut names: Vec<(&str, At)> = Vec::new();
        walk(block, &mut |stmt| {
            if let StmtKind::Assign {
                name, index: None, ..
            }
            | StmtKind::For { var: name, .. } = &stmt.kind
            {
                names.push((name, stmt.at));
            }
        });
        for (name, at) in names {
            if self.state_index(name).is_none() && self.body.local(name).is_none() {
                self.slot(name, at);
            }
        }
    }

    fn slot(&mut self, name: &str, at: At) -> u8 {
        if let Some(i) = self.body.local(name) {
            return i as u8;
        }
        if self.body.locals.len() >= MAX_LOCALS {
            self.limit(at, "names in one function", MAX_LOCALS);
            return 0;
        }
        self.body.locals.push(Local {
            name: name.into(),
            set: false,
        });
        (self.body.locals.len() - 1) as u8
    }

    fn emit(&mut self, op: Op, at: At) -> usize {
        if self.total_code >= MAX_CODE {
            if !self.full {
                self.full = true;
                self.limit(at, "instructions", MAX_CODE);
            }
        } else {
            self.total_code += 1;
            self.body.code.push(op);
            self.body.lines.push(at.line);
        }
        self.body.code.len().saturating_sub(1)
    }

    fn here(&self) -> u16 {
        self.body.code.len() as u16
    }

    /// Points the jump at `from` to the next instruction.
    fn land(&mut self, from: usize) {
        let to = self.here();
        if let Some(
            Op::Jump(t)
            | Op::JumpIfFalse(t)
            | Op::JumpIfFalseKeep(t)
            | Op::JumpIfTrueKeep(t)
            | Op::Next(t),
        ) = self.body.code.get_mut(from)
        {
            *t = to;
        }
    }

    fn constant(&mut self, value: Const, at: At) {
        let same = |c: &Const| match (c, &value) {
            (Const::Float(a), Const::Float(b)) => a.to_bits() == b.to_bits(),
            (a, b) => a == b,
        };
        let index = match self.program.consts.iter().position(same) {
            Some(i) => i,
            None => {
                if self.program.consts.len() >= MAX_CONSTS {
                    self.limit(at, "different texts and numbers", MAX_CONSTS);
                    return;
                }
                self.program.consts.push(value);
                self.program.consts.len() - 1
            }
        };
        self.emit(Op::Const(index as u16), at);
    }

    fn int(&mut self, n: i64, at: At) {
        match i32::try_from(n) {
            Ok(n) => {
                self.emit(Op::Int(n), at);
            }
            Err(_) => self.constant(Const::Int(n), at),
        }
    }

    /// Ends the function being built and adds it to the program.
    fn finish(&mut self, name: &str, at: At) -> u16 {
        let end = self.body.code.len();
        let jumped_past = self.body.code.iter().any(|op| target(*op) == Some(end));
        if jumped_past || !matches!(self.body.code.last(), Some(Op::Return)) {
            self.emit(Op::None, at);
            self.emit(Op::Return, at);
        }
        let body = core::mem::replace(&mut self.body, Body::new(Place::State));
        let (code, lines) = reachable(body.code, body.lines);
        let mut function = Function {
            name: name.into(),
            params: body.params.min(MAX_LOCALS) as u8,
            locals: body.locals.len() as u8,
            stack: 0,
            code,
            lines,
        };
        let params: Vec<usize> = self
            .app
            .functions
            .iter()
            .chain(&self.app.handlers)
            .map(|f| f.params.len())
            .collect();
        let deepest = stack_depth(&function.code, &params);
        if deepest > MAX_STACK {
            self.fault(
                at,
                Kind::TooLarge,
                format!("`{name}` holds too many values at once"),
                "split long expressions into several lines".into(),
            );
        }
        function.stack = deepest.min(MAX_STACK) as u16;
        self.program.functions.push(function);
        (self.program.functions.len() - 1) as u16
    }

    fn block(&mut self, block: &'a [Stmt]) {
        for stmt in block {
            self.statement(stmt);
        }
    }

    fn set_flags(&self) -> Vec<bool> {
        self.body.locals.iter().map(|l| l.set).collect()
    }

    fn restore_flags(&mut self, flags: &[bool]) {
        for (i, local) in self.body.locals.iter_mut().enumerate() {
            local.set = flags.get(i).copied().unwrap_or(false);
        }
    }

    /// Counts what a loop sets as set: a later round may read it.
    fn set_by_loop(&mut self, body: &[Stmt]) {
        walk(body, &mut |stmt| {
            if let StmtKind::Assign { name, .. } | StmtKind::For { var: name, .. } = &stmt.kind {
                if let Some(i) = self.body.local(name) {
                    if let Some(local) = self.body.locals.get_mut(i) {
                        local.set = true;
                    }
                }
            }
        });
    }

    fn load(&mut self, name: &str, at: At) {
        let param = self.body.local(name).filter(|i| *i < self.body.params);
        if param.is_none() {
            if let Some(i) = self.state_index(name) {
                if i >= self.body.states {
                    self.fault(
                        at,
                        Kind::UnknownName,
                        format!("`{name}` is used before it is declared"),
                        format!("move `state {name}` above this line"),
                    );
                }
                self.emit(Op::LoadState(i as u8), at);
                return;
            }
        }
        if let Some(i) = self.body.local(name) {
            if !self.body.locals.get(i).is_some_and(|l| l.set) {
                self.fault(
                    at,
                    Kind::UnknownName,
                    format!("`{name}` is read before it is set"),
                    format!("set it first, or declare: state {name} = 0"),
                );
            }
            self.emit(Op::LoadLocal(i as u8), at);
            return;
        }
        let app = self.app;
        let known = self
            .body
            .locals
            .iter()
            .map(|l| l.name.as_str())
            .chain(app.states.iter().map(|s| s.name.as_str()));
        let known: Vec<&str> = known.take(MAX_CANDIDATES).collect();
        let hint = if self.function_index(name).is_some() || BUILTINS.iter().any(|b| b.0 == name) {
            format!("to call it write: {name}()")
        } else {
            format!("declare it: state {name} = 0")
        };
        let owned: Vec<String> = known.iter().map(|s| s.to_string()).collect();
        self.unknown(at, "name", name, owned.iter().map(String::as_str), hint);
        self.emit(Op::None, at);
    }

    /// Takes the value on the stack into `name`.
    fn store(&mut self, name: &str, at: At) {
        let param = self.body.local(name).filter(|i| *i < self.body.params);
        if param.is_none() {
            if let Some(i) = self.state_index(name) {
                if self.body.place == Place::View {
                    self.not_allowed(
                        at,
                        &format!("`view:` cannot change the state `{name}`"),
                        "change it in an `on` handler, or use another name here",
                    );
                    self.emit(Op::Pop, at);
                    return;
                }
                self.emit(Op::StoreState(i as u8), at);
                return;
            }
        }
        let slot = self.slot(name, at);
        if let Some(local) = self.body.locals.get_mut(usize::from(slot)) {
            local.set = true;
        }
        self.emit(Op::StoreLocal(slot), at);
    }

    fn statement(&mut self, stmt: &'a Stmt) {
        let at = stmt.at;
        match &stmt.kind {
            StmtKind::Assign {
                name,
                index,
                op,
                value,
            } => self.assign(name, index.as_ref(), *op, value, at),
            StmtKind::If { arms, otherwise } => {
                let before = self.set_flags();
                let mut after = before.clone();
                let mut ends = Vec::new();
                for (condition, body) in arms {
                    self.restore_flags(&before);
                    self.expr(condition);
                    let skip = self.emit(Op::JumpIfFalse(0), condition.at);
                    self.block(body);
                    for (a, b) in after.iter_mut().zip(self.set_flags()) {
                        *a |= b;
                    }
                    ends.push(self.emit(Op::Jump(0), at));
                    self.land(skip);
                }
                self.restore_flags(&before);
                if let Some(body) = otherwise {
                    self.block(body);
                    for (a, b) in after.iter_mut().zip(self.set_flags()) {
                        *a |= b;
                    }
                }
                for end in ends {
                    self.land(end);
                }
                self.restore_flags(&after);
            }
            StmtKind::While { condition, body } => {
                self.set_by_loop(body);
                let start = self.body.code.len();
                self.expr(condition);
                let out = self.emit(Op::JumpIfFalse(0), at);
                self.repeat(body, start, false, out, at);
            }
            StmtKind::For { var, list, body } => {
                self.expr(list);
                self.emit(Op::Iterate, at);
                self.set_by_loop(core::slice::from_ref(stmt));
                let start = self.body.code.len();
                let out = self.emit(Op::Next(0), at);
                self.store(var, at);
                self.repeat(body, start, true, out, at);
            }
            StmtKind::Break | StmtKind::Continue => {
                let leaving = matches!(stmt.kind, StmtKind::Break);
                let mut closes = 0;
                let found = self.body.open.iter().rev().find_map(|open| match open {
                    Open::Loop {
                        start, iterator, ..
                    } => Some((*start, *iterator)),
                    Open::Container => {
                        closes += 1;
                        None
                    }
                });
                let Some((start, iterator)) = found else {
                    self.not_allowed(
                        at,
                        "`break` and `continue` belong in a loop",
                        "remove it, or use `return`",
                    );
                    return;
                };
                for _ in 0..closes {
                    self.emit(Op::Close, at);
                }
                if leaving {
                    if iterator {
                        self.emit(Op::Pop, at);
                    }
                    let jump = self.emit(Op::Jump(0), at);
                    let inner = self.body.open.iter_mut().rev().find_map(|o| match o {
                        Open::Loop { breaks, .. } => Some(breaks),
                        Open::Container => None,
                    });
                    if let Some(breaks) = inner {
                        breaks.push(jump);
                    }
                } else {
                    self.emit(Op::Jump(start as u16), at);
                }
            }
            StmtKind::Return(value) => self.give_back(value.as_ref(), at),
            StmtKind::Pass => {}
            StmtKind::Call { name, args, body } => match widget(name) {
                Some(info) => self.widget(info, args, body.as_deref(), at),
                None => {
                    if body.is_some() {
                        self.fault(
                            at,
                            Kind::Syntax,
                            format!("`{name}` cannot have a block"),
                            "remove the `:`; only row, column, grid, card, scroll, dialog and canvas hold others".into(),
                        );
                    }
                    if matches!(name.as_str(), "tap" | "enter" | "expect") {
                        self.test_step(name, args, at);
                    } else {
                        self.call(name, args, at);
                        self.emit(Op::Pop, at);
                    }
                    if let Some(body) = body {
                        self.block(body);
                    }
                }
            },
        }
    }

    /// The body of a loop and the jump back; `out` is the jump that ends it.
    fn repeat(&mut self, body: &'a [Stmt], start: usize, iterator: bool, out: usize, at: At) {
        self.body.open.push(Open::Loop {
            start,
            iterator,
            breaks: Vec::new(),
        });
        self.block(body);
        self.emit(Op::Jump(start as u16), at);
        self.land(out);
        if let Some(Open::Loop { breaks, .. }) = self.body.open.pop() {
            for jump in breaks {
                self.land(jump);
            }
        }
    }

    fn give_back(&mut self, value: Option<&'a Expr>, at: At) {
        if matches!(self.body.place, Place::View | Place::Test) && value.is_some() {
            self.not_allowed(
                at,
                "there is nothing to return a value to here",
                "write `return` alone",
            );
        }
        let closes = self
            .body
            .open
            .iter()
            .filter(|o| matches!(o, Open::Container))
            .count();
        let iterators = self
            .body
            .open
            .iter()
            .filter(|o| matches!(o, Open::Loop { iterator: true, .. }))
            .count();
        match value {
            Some(value) => self.expr(value),
            None => {
                self.emit(Op::None, at);
            }
        }
        for _ in 0..closes {
            self.emit(Op::Close, at);
        }
        if iterators > 0 {
            let kept = self.slot(" result", at);
            self.emit(Op::StoreLocal(kept), at);
            for _ in 0..iterators {
                self.emit(Op::Pop, at);
            }
            self.emit(Op::LoadLocal(kept), at);
        }
        self.emit(Op::Return, at);
    }

    fn calls_a_function(&self, e: &Expr) -> bool {
        let mut found = false;
        each_call(e, &mut |name| {
            found |= self.function_index(name).is_some() || self.handler_index(name).is_some();
        });
        found
    }

    fn assign(
        &mut self,
        name: &str,
        index: Option<&'a Expr>,
        op: Option<BinOp>,
        value: &'a Expr,
        at: At,
    ) {
        let Some(index) = index else {
            if let Some(op) = op {
                self.load(name, at);
                self.expr(value);
                self.emit(operation(op), at);
            } else {
                self.expr(value);
            }
            self.store(name, at);
            return;
        };
        // A function or handler called on the way may change the list: take it last.
        let calls = self.calls_a_function(index) || self.calls_a_function(value);
        let stash = |this: &mut Self, e: &'a Expr, slot: &str| {
            this.expr(e);
            let slot = this.slot(slot, at);
            this.emit(Op::StoreLocal(slot), at);
            slot
        };
        let kept_index = (op.is_some() || calls).then(|| stash(self, index, " index"));
        let kept_value = calls.then(|| stash(self, value, " value"));
        let push_index = |this: &mut Self| match kept_index {
            Some(slot) => {
                this.emit(Op::LoadLocal(slot), at);
            }
            None => this.expr(index),
        };
        let push_value = |this: &mut Self| match kept_value {
            Some(slot) => {
                this.emit(Op::LoadLocal(slot), at);
            }
            None => this.expr(value),
        };
        self.load(name, at);
        push_index(self);
        if let Some(op) = op {
            self.load(name, at);
            push_index(self);
            self.emit(Op::Index, at);
            push_value(self);
            self.emit(operation(op), at);
        } else {
            push_value(self);
        }
        self.emit(Op::SetIndex, at);
        self.store(name, at);
    }

    fn test_step(&mut self, name: &str, args: &'a [Arg], at: At) {
        if self.body.place != Place::Test {
            self.not_allowed(
                at,
                &format!("`{name}` works only in a test"),
                "move it into a `test \"name\":` block",
            );
            return;
        }
        match (name, args) {
            ("tap", [label]) => {
                self.expr(&label.value);
                self.emit(Op::Tap, at);
            }
            ("expect", [condition]) => {
                self.expr(&condition.value);
                self.emit(Op::Expect, at);
            }
            ("enter", [state, value]) => {
                let index = match &state.value.kind {
                    ExprKind::Name(n) => self.state_index(n),
                    _ => None,
                };
                match index {
                    Some(i) => self.int(i as i64, at),
                    None => self.fault(
                        at,
                        Kind::UnknownName,
                        "`enter` needs the name of a state first".into(),
                        "write: enter(name, \"text\")".into(),
                    ),
                }
                self.expr(&value.value);
                self.emit(Op::Enter, at);
            }
            _ => {
                let form = match name {
                    "tap" => "tap(\"label\")",
                    "enter" => "enter(state, value)",
                    _ => "expect(condition)",
                };
                self.fault(
                    at,
                    Kind::WrongArguments,
                    format!("`{name}` has the wrong number of arguments"),
                    format!("write: {form}"),
                );
            }
        }
    }

    fn wrong_count(&mut self, at: At, name: &str, least: usize, most: usize, got: usize) {
        let wants = if least == most {
            format!("{least}")
        } else {
            format!("{least} to {most}")
        };
        let example: Vec<&str> = ["a", "b", "c"].into_iter().take(least).collect();
        self.fault(
            at,
            Kind::WrongArguments,
            format!("`{name}` takes {wants} arguments, not {got}"),
            format!("write: {name}({})", example.join(", ")),
        );
    }

    /// Leaves the result of the call on the stack.
    fn call(&mut self, name: &str, args: &'a [Arg], at: At) {
        if args.iter().any(|a| a.name.is_some()) {
            self.fault(
                at,
                Kind::WrongArguments,
                format!("`{name}` takes its arguments without names"),
                "remove the `name=`".into(),
            );
        }
        let count = args.len();
        let user = self
            .function_index(name)
            .map(|i| (i, false))
            .or_else(|| self.handler_index(name).map(|i| (i, true)));
        if let Some((i, handler)) = user {
            let place = if handler {
                self.app.functions.len() + i
            } else {
                i
            };
            let f = if handler {
                self.app.handlers.get(i)
            } else {
                self.app.functions.get(i)
            };
            let wants = f.map_or(0, |f| f.params.len());
            if wants != count {
                self.wrong_count(at, name, wants, wants, count);
            }
            let effect = self.effects.get(place).copied().unwrap_or_default();
            if self.body.place == Place::View && effect.writes {
                self.not_allowed(
                    at,
                    &format!("`view:` cannot call `{name}`, which changes a state"),
                    "call it from an `on` handler",
                );
            }
            if matches!(self.body.place, Place::View | Place::State) && effect.requests {
                self.not_allowed(
                    at,
                    &format!("`{name}` asks or fetches, which only a handler may start"),
                    "call it from an `on` handler",
                );
            }
            if handler {
                if let Some(used) = self.used_handlers.get_mut(i) {
                    *used = true;
                }
            }
            for arg in args {
                self.expr(&arg.value);
            }
            // init and view come first.
            self.emit(Op::Call((2 + place) as u16), at);
            return;
        }
        for arg in args {
            self.expr(&arg.value);
        }
        if let Some((_, builtin, least, most)) = BUILTINS.iter().find(|b| b.0 == name) {
            if count < usize::from(*least) || count > usize::from(*most) {
                self.wrong_count(at, name, (*least).into(), (*most).into(), count);
            }
            self.emit(Op::Builtin(*builtin, count.min(255) as u8), at);
            return;
        }
        if let Some((_, host, wants, needs)) = HOST_CALLS.iter().find(|h| h.0 == name) {
            if count != usize::from(*wants) {
                self.wrong_count(at, name, (*wants).into(), (*wants).into(), count);
            }
            if !self.app.uses.iter().any(|(u, _)| u == needs) && !self.is_broken("uses") {
                let word = USES.iter().find(|u| u.1 == *needs).map_or("", |u| u.0);
                self.fault(
                    at,
                    Kind::NotAllowed,
                    format!("`{name}` needs a permission the app does not ask for"),
                    format!("add the line: uses {word}"),
                );
            }
            if matches!(self.body.place, Place::View | Place::State)
                && (name == "ask" || name == "fetch")
            {
                self.not_allowed(
                    at,
                    &format!("only a handler may start `{name}`"),
                    "call it from an `on` handler",
                );
            }
            self.emit(Op::Host(*host, count.min(255) as u8), at);
            return;
        }
        if widget(name).is_some() {
            self.not_allowed(
                at,
                &format!("`{name}` is a widget and gives no value"),
                "write it on its own line in `view:`",
            );
        } else if matches!(name, "tap" | "enter" | "expect") {
            self.not_allowed(
                at,
                &format!("`{name}` gives no value"),
                "write it on its own line in a test",
            );
        } else {
            let app = self.app;
            let known = BUILTINS
                .iter()
                .map(|b| b.0)
                .chain(HOST_CALLS.iter().map(|h| h.0))
                .chain(WIDGETS.iter().map(|w| w.name))
                .chain(app.functions.iter().map(|f| f.name.as_str()));
            let hint = format!("define it: fn {name}():");
            self.unknown(at, "function", name, known, hint);
        }
        self.emit(Op::None, at);
    }

    fn widget(&mut self, info: &WidgetInfo, args: &'a [Arg], body: Option<&'a [Stmt]>, at: At) {
        let name = info.name;
        if self.body.place != Place::View {
            self.not_allowed(
                at,
                &format!("the widget `{name}` can only be in `view:`"),
                "move it into `view:`; a handler changes states and the view shows them",
            );
            return;
        }
        let shape = matches!(
            info.widget,
            Widget::Line | Widget::Rect | Widget::Circle | Widget::Label
        );
        if shape && self.body.canvas == 0 {
            self.not_allowed(
                at,
                &format!("`{name}` draws only on a canvas"),
                "put it in the block of canvas(100):",
            );
        } else if !shape && self.body.canvas > 0 {
            self.not_allowed(
                at,
                &format!("a canvas cannot hold `{name}`"),
                "a canvas holds only line, rect, circle and label",
            );
        }
        if info.holds && body.is_none() {
            self.fault(
                at,
                Kind::Syntax,
                format!("`{name}` needs a block"),
                format!("end the line with `:` and indent what {name} holds"),
            );
        } else if !info.holds && body.is_some() {
            self.fault(
                at,
                Kind::Syntax,
                format!("`{name}` cannot hold other widgets"),
                "remove the `:` and the indent under it".into(),
            );
        }
        match bind(info, args) {
            Ok(slots) => {
                for (param, slot) in info.params.iter().zip(slots) {
                    let value = slot.and_then(|i| args.get(i)).map(|a| &a.value);
                    self.widget_argument(name, *param, value, at);
                }
                self.emit(Op::Widget(info.widget), at);
            }
            Err(misfit) => self.misfit(info, args, misfit, at),
        }
        if let Some(body) = body {
            if info.holds {
                self.body.open.push(Open::Container);
            }
            let canvas = usize::from(info.widget == Widget::Canvas);
            self.body.canvas += canvas;
            self.block(body);
            self.body.canvas -= canvas;
            if info.holds {
                self.body.open.pop();
                self.emit(Op::Close, at);
            }
        }
    }

    fn misfit(&mut self, info: &WidgetInfo, args: &[Arg], misfit: Misfit, at: At) {
        let name = info.name;
        let shape: Vec<&str> = info
            .params
            .iter()
            .filter_map(|p| match p {
                Param::Value => Some("value"),
                Param::State => Some("state"),
                Param::Handler => Some("handler"),
                Param::Option(_) | Param::OptionalHandler => None,
            })
            .collect();
        let options: Vec<&str> = info
            .params
            .iter()
            .filter_map(|p| match p {
                Param::Option(o) => Some(*o),
                _ => None,
            })
            .collect();
        let mut hint = format!("write: {name}({})", shape.join(", "));
        if !options.is_empty() {
            hint.push_str(&format!("; may add {}=", options.join("=, ")));
        }
        let argument = |i: usize| args.get(i).and_then(|a| a.name.as_deref()).unwrap_or("");
        let message = match misfit {
            Misfit::TooMany => format!("too many arguments for `{name}`"),
            Misfit::UnknownName(i) => format!("`{name}` has no `{}=`", argument(i)),
            Misfit::Twice(_) => format!("an argument of `{name}` is given twice or out of order"),
            Misfit::Missing(_) => format!("an argument of `{name}` is missing"),
        };
        self.fault(at, Kind::WrongArguments, message, hint);
    }

    fn widget_argument(&mut self, widget: &str, param: Param, value: Option<&'a Expr>, at: At) {
        let Some(value) = value else {
            self.emit(Op::None, at);
            return;
        };
        let named = match &value.kind {
            ExprKind::Name(n) => Some(n.as_str()),
            _ => None,
        };
        match param {
            Param::State => match named.and_then(|n| self.state_index(n)) {
                Some(i) => self.int(i as i64, at),
                None => {
                    let app = self.app;
                    let name = named.unwrap_or("?");
                    let hint = format!("declare it: state {name} = \"\"");
                    if named.is_some() {
                        let states = app.states.iter().map(|s| s.name.as_str());
                        self.unknown(value.at, "state", name, states, hint);
                    } else {
                        self.fault(
                            value.at,
                            Kind::WrongArguments,
                            format!("`{widget}` needs the name of a state"),
                            format!("write: {widget}(name) with a `state name`"),
                        );
                    }
                }
            },
            Param::OptionalHandler if value.kind == ExprKind::None => {
                self.emit(Op::None, at);
            }
            Param::Handler | Param::OptionalHandler => {
                match named.and_then(|n| self.handler_index(n)) {
                    Some(i) => {
                        if let Some(used) = self.used_handlers.get_mut(i) {
                            *used = true;
                        }
                        self.int(i as i64, at);
                    }
                    None => match named {
                        Some(name) => {
                            let app = self.app;
                            let handlers = app.handlers.iter().map(|h| h.name.as_str());
                            let hint = format!("add: on {name}():");
                            self.unknown(value.at, "handler", name, handlers, hint);
                        }
                        None => self.fault(
                            value.at,
                            Kind::WrongArguments,
                            format!("`{widget}` needs the name of a handler"),
                            "give the name alone, as in button(\"C\", clear)".into(),
                        ),
                    },
                }
            }
            Param::Value | Param::Option(_) => {
                if let (Param::Option(option), ExprKind::Text(text)) = (param, &value.kind) {
                    let allowed = match option {
                        "size" => Some(SIZES),
                        "color" => Some(COLORS),
                        _ => None,
                    };
                    if let Some(allowed) = allowed.filter(|a| !a.contains(&text.as_str())) {
                        self.fault(
                            value.at,
                            Kind::WrongArguments,
                            format!("`{text}` is no {option}"),
                            format!("choose from: {}", allowed.join(", ")),
                        );
                    }
                }
                self.expr(value);
            }
        }
    }

    fn expr(&mut self, e: &'a Expr) {
        let at = e.at;
        if let Some(n) = constant(e) {
            self.int(n, at);
            return;
        }
        match &e.kind {
            ExprKind::Int(n) => self.int(*n, at),
            ExprKind::Float(n) => self.constant(Const::Float(*n), at),
            ExprKind::Text(t) => self.constant(Const::Text(t.clone()), at),
            ExprKind::Bool(b) => {
                self.emit(if *b { Op::True } else { Op::False }, at);
            }
            ExprKind::None => {
                self.emit(Op::None, at);
            }
            ExprKind::Name(name) => self.load(name, at),
            ExprKind::List(items) => {
                let mut pieces = items.chunks(LIST_PIECE);
                let first = pieces.next().unwrap_or(&[]);
                for item in first {
                    self.expr(item);
                }
                self.emit(Op::List(first.len() as u16), at);
                for piece in pieces {
                    for item in piece {
                        self.expr(item);
                    }
                    self.emit(Op::List(piece.len() as u16), at);
                    self.emit(Op::Add, at);
                }
            }
            ExprKind::Map(pairs) => {
                if pairs.len() > MAX_MAP_PAIRS {
                    self.limit(at, "entries in one map", MAX_MAP_PAIRS);
                    return;
                }
                for (key, value) in pairs {
                    if matches!(
                        key.kind,
                        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::None
                    ) {
                        self.fault(
                            key.at,
                            Kind::WrongArguments,
                            "the keys of a map are texts".into(),
                            "put quotes around the key".into(),
                        );
                    }
                    self.expr(key);
                    self.expr(value);
                }
                self.emit(Op::Map(pairs.len() as u16), at);
            }
            ExprKind::Unary(op, a) => {
                if let (UnOp::Neg, ExprKind::Float(n)) = (op, &a.kind) {
                    self.constant(Const::Float(-n), at);
                    return;
                }
                self.expr(a);
                self.emit(
                    match op {
                        UnOp::Not => Op::Not,
                        UnOp::Neg => Op::Neg,
                    },
                    at,
                );
            }
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), a, b) => {
                self.expr(a);
                let short = self.emit(
                    if *op == BinOp::And {
                        Op::JumpIfFalseKeep(0)
                    } else {
                        Op::JumpIfTrueKeep(0)
                    },
                    at,
                );
                self.expr(b);
                self.land(short);
            }
            ExprKind::Binary(BinOp::In, a, b) => {
                // `has(container, item)`: the machine takes the container
                // first, so both are kept while the order is turned.
                self.expr(a);
                // One slot for each depth: an `in` inside `b` must not use it.
                let item = self.slot(&format!(" item{}", e.depth), at);
                self.emit(Op::StoreLocal(item), at);
                self.expr(b);
                self.emit(Op::LoadLocal(item), at);
                self.emit(Op::Builtin(crate::builtins::Builtin::Has, 2), at);
            }
            ExprKind::Binary(op, a, b) => {
                self.expr(a);
                self.expr(b);
                self.emit(operation(*op), at);
            }
            ExprKind::Index(a, index) => {
                self.expr(a);
                self.expr(index);
                self.emit(Op::Index, at);
            }
            ExprKind::Call(name, args) => self.call(name, args, at),
        }
    }
}

/// The instruction of an operator other than `and`, `or` and `in`.
fn operation(op: BinOp) -> Op {
    match op {
        BinOp::Eq => Op::Eq,
        BinOp::Ne => Op::Ne,
        BinOp::Lt => Op::Lt,
        BinOp::Le => Op::Le,
        BinOp::Gt => Op::Gt,
        BinOp::Ge => Op::Ge,
        BinOp::Sub => Op::Sub,
        BinOp::Mul => Op::Mul,
        BinOp::Div => Op::Div,
        BinOp::Mod => Op::Mod,
        BinOp::Add | BinOp::And | BinOp::Or | BinOp::In => Op::Add,
    }
}

fn target(op: Op) -> Option<usize> {
    match op {
        Op::Jump(t)
        | Op::JumpIfFalse(t)
        | Op::JumpIfFalseKeep(t)
        | Op::JumpIfTrueKeep(t)
        | Op::Next(t) => Some(usize::from(t)),
        _ => None,
    }
}

/// Drops the instructions nothing reaches and moves the jumps.
fn reachable(code: Vec<Op>, lines: Vec<u32>) -> (Vec<Op>, Vec<u32>) {
    let mut live: Vec<bool> = code.iter().map(|_| false).collect();
    let mut todo = alloc::vec![0usize];
    while let Some(i) = todo.pop() {
        let (Some(op), Some(seen)) = (code.get(i), live.get_mut(i)) else {
            continue;
        };
        if core::mem::replace(seen, true) {
            continue;
        }
        todo.extend(target(*op));
        if !matches!(op, Op::Jump(_) | Op::Return) {
            todo.push(i + 1);
        }
    }
    // How many live instructions stand before each place.
    let mut moved = Vec::with_capacity(code.len() + 1);
    let mut count = 0u16;
    for &l in &live {
        moved.push(count);
        count = count.saturating_add(u16::from(l));
    }
    moved.push(count);
    let mut out = Vec::new();
    let mut kept = Vec::new();
    for ((mut op, line), l) in code.into_iter().zip(lines).zip(live) {
        if !l {
            continue;
        }
        if let Op::Jump(t)
        | Op::JumpIfFalse(t)
        | Op::JumpIfFalseKeep(t)
        | Op::JumpIfTrueKeep(t)
        | Op::Next(t) = &mut op
        {
            *t = moved.get(usize::from(*t)).copied().unwrap_or(count);
        }
        out.push(op);
        kept.push(line);
    }
    (out, kept)
}

/// The most the stack holds; `params` of the callable functions, which stand
/// after init and view.
fn stack_depth(code: &[Op], params: &[usize]) -> usize {
    let mut depth: Vec<Option<usize>> = code.iter().map(|_| None).collect();
    let mut todo = alloc::vec![(0usize, 0usize)];
    let mut most = 0;
    while let Some((i, before)) = todo.pop() {
        let (Some(op), Some(seen)) = (code.get(i), depth.get_mut(i)) else {
            continue;
        };
        if seen.is_some() {
            continue;
        }
        *seen = Some(before);
        let (takes, gives) = match *op {
            Op::Const(_)
            | Op::Int(_)
            | Op::None
            | Op::True
            | Op::False
            | Op::LoadLocal(_)
            | Op::LoadState(_) => (0, 1),
            Op::StoreLocal(_) | Op::StoreState(_) | Op::Pop => (1, 0),
            Op::JumpIfFalse(_)
            | Op::JumpIfFalseKeep(_)
            | Op::JumpIfTrueKeep(_)
            | Op::Return
            | Op::Tap
            | Op::Expect => (1, 0),
            Op::Enter => (2, 0),
            Op::Dup => (1, 2),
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
            | Op::Index => (2, 1),
            Op::Neg | Op::Not | Op::Iterate => (1, 1),
            Op::Jump(_) | Op::Close => (0, 0),
            Op::List(n) => (usize::from(n), 1),
            Op::Map(n) => (2 * usize::from(n), 1),
            Op::SetIndex => (3, 1),
            Op::Next(_) => (1, 2),
            Op::Call(f) => {
                let n = usize::from(f).checked_sub(2).and_then(|i| params.get(i));
                (n.copied().unwrap_or(0), 1)
            }
            Op::Builtin(_, n) | Op::Host(_, n) => (usize::from(n), 1),
            Op::Widget(w) => (
                WIDGETS
                    .iter()
                    .find(|i| i.widget == w)
                    .map_or(0, |i| i.params.len()),
                0,
            ),
        };
        let after = before.saturating_sub(takes) + gives;
        most = most.max(after);
        if let Some(t) = target(*op) {
            let jumped = match op {
                Op::JumpIfFalseKeep(_) | Op::JumpIfTrueKeep(_) => before,
                Op::Next(_) => before.saturating_sub(1),
                _ => after,
            };
            todo.push((t, jumped));
        }
        if !matches!(op, Op::Jump(_) | Op::Return) {
            todo.push((i + 1, after));
        }
    }
    most
}
