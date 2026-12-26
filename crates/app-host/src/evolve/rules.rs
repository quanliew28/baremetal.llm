//! Rewrites of the syntax tree that keep what a program means. An error that
//! only a removed or skipped piece of work would have raised no longer happens;
//! the comparison with the parent sees it.

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::ast::*;
use applang::builtins::{BUILTINS, HOST_CALLS};
use applang::parser::parse;
use applang::print::print;

// The recursion here is bounded by the parser's limits on blocks and
// expressions.

#[derive(Clone, Copy)]
enum Kind {
    Hoist,
    Reuse,
    Break,
    DeadLocal,
    Fold,
    Unused,
}

const KINDS: [(Kind, &str); 6] = [
    (Kind::Hoist, "compute once before the loop's use"),
    (Kind::Reuse, "keep a repeated result"),
    (Kind::Break, "stop the loop once found"),
    (Kind::DeadLocal, "remove an unused value"),
    (Kind::Fold, "compute a constant now"),
    (Kind::Unused, "remove what nothing uses"),
];

/// Matches of one kind looked at.
const MAX_MATCHES: usize = 64;

/// One source being rewritten: what is known of it, and how far it is.
#[derive(Clone, Debug)]
pub(super) struct Work {
    app: App,
    printed: String,
    facts: Facts,
    /// Every word of the source.
    taken: BTreeSet<String>,
    kind: usize,
    nth: usize,
}

impl Work {
    /// `None` if the source cannot be read.
    pub(super) fn of(source: &str) -> Option<Self> {
        let parsed = parse(source);
        if !parsed.diagnostics.is_empty() {
            return None;
        }
        let app = parsed.app;
        let printed = print(&app);
        let taken = printed
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .map(String::from)
            .collect();
        Some(Self {
            facts: Facts::of(&app),
            app,
            printed,
            taken,
            kind: 0,
            nth: 0,
        })
    }

    /// Tries one rewrite: all kinds in order, one place after another. `None`
    /// once there is no more to try; `Some(None)` if this one gave nothing.
    #[allow(clippy::type_complexity)]
    pub(super) fn next(&mut self) -> Option<Option<(String, &'static str)>> {
        let &(kind, note) = KINDS.get(self.kind)?;
        let new = rewrite(&self.app, &self.facts, &self.taken, kind, self.nth);
        self.nth += 1;
        if new.is_none() || self.nth == MAX_MATCHES {
            self.kind += 1;
            self.nth = 0;
        }
        let new = new.map(|new| print(&new));
        Some(
            new.filter(|new| *new != self.printed)
                .map(|new| (new, note)),
        )
    }
}

fn rewrite(
    app: &App,
    facts: &Facts,
    taken: &BTreeSet<String>,
    kind: Kind,
    nth: usize,
) -> Option<App> {
    let mut new = app.clone();
    let mut left = nth;
    let done = match kind {
        Kind::Unused => unused(&mut new, &mut left),
        Kind::Fold => fold(&mut new, &mut left),
        _ => {
            let mut names = Names { taken, next: 0 };
            let mut bodies: Vec<&mut Block> = Vec::new();
            bodies.extend(new.functions.iter_mut().map(|f| &mut f.body));
            bodies.extend(new.handlers.iter_mut().map(|f| &mut f.body));
            bodies.extend(new.view.iter_mut().map(|v| &mut v.body));
            bodies.into_iter().any(|body| match kind {
                Kind::Hoist => hoist(body, facts, &mut names, &mut left),
                Kind::Reuse => reuse(body, facts, &mut names, &mut left),
                Kind::Break => stop_early(body, facts, &mut left),
                _ => dead_local(body, facts, &mut left),
            })
        }
    };
    done.then_some(new)
}

/// Counts down to the wanted match.
fn this_one(left: &mut usize) -> bool {
    if *left == 0 {
        return true;
    }
    *left -= 1;
    false
}

// ---- walking ----

fn each_child(e: &Expr, visit: &mut dyn FnMut(&Expr)) {
    match &e.kind {
        ExprKind::List(items) => items.iter().for_each(visit),
        ExprKind::Map(pairs) => pairs.iter().for_each(|(k, v)| {
            visit(k);
            visit(v);
        }),
        ExprKind::Unary(_, a) => visit(a),
        ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => {
            visit(a);
            visit(b);
        }
        ExprKind::Call(_, args) => args.iter().for_each(|a| visit(&a.value)),
        _ => {}
    }
}

fn children_mut(e: &mut Expr) -> Vec<&mut Expr> {
    match &mut e.kind {
        ExprKind::List(items) => items.iter_mut().collect(),
        ExprKind::Map(pairs) => pairs.iter_mut().flat_map(|(k, v)| [k, v]).collect(),
        ExprKind::Unary(_, a) => alloc::vec![a],
        ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => alloc::vec![a, b],
        ExprKind::Call(_, args) => args.iter_mut().map(|a| &mut a.value).collect(),
        _ => Vec::new(),
    }
}

/// The expressions of a statement itself, not of blocks under it.
fn own_exprs(stmt: &Stmt) -> Vec<&Expr> {
    match &stmt.kind {
        StmtKind::Assign { index, value, .. } => index.iter().chain([value]).collect(),
        StmtKind::If { arms, .. } => arms.iter().map(|(c, _)| c).collect(),
        StmtKind::For { list, .. } => alloc::vec![list],
        StmtKind::While { condition, .. } => alloc::vec![condition],
        StmtKind::Return(value) => value.iter().collect(),
        StmtKind::Call { args, .. } => args.iter().map(|a| &a.value).collect(),
        _ => Vec::new(),
    }
}

fn own_exprs_mut(stmt: &mut Stmt) -> Vec<&mut Expr> {
    match &mut stmt.kind {
        StmtKind::Assign { index, value, .. } => index.iter_mut().chain([value]).collect(),
        StmtKind::If { arms, .. } => arms.iter_mut().map(|(c, _)| c).collect(),
        StmtKind::For { list, .. } => alloc::vec![list],
        StmtKind::While { condition, .. } => alloc::vec![condition],
        StmtKind::Return(value) => value.iter_mut().collect(),
        StmtKind::Call { args, .. } => args.iter_mut().map(|a| &mut a.value).collect(),
        _ => Vec::new(),
    }
}

/// Those evaluated whenever the statement is.
fn sure_exprs(stmt: &Stmt) -> Vec<&Expr> {
    let mut all = own_exprs(stmt);
    if matches!(stmt.kind, StmtKind::If { .. }) {
        all.truncate(1);
    }
    all
}

fn blocks(stmt: &Stmt) -> Vec<&Block> {
    match &stmt.kind {
        StmtKind::If { arms, otherwise } => arms.iter().map(|(_, b)| b).chain(otherwise).collect(),
        StmtKind::For { body, .. } | StmtKind::While { body, .. } => alloc::vec![body],
        StmtKind::Call { body, .. } => body.iter().collect(),
        _ => Vec::new(),
    }
}

fn blocks_mut(stmt: &mut Stmt) -> Vec<&mut Block> {
    match &mut stmt.kind {
        StmtKind::If { arms, otherwise } => {
            arms.iter_mut().map(|(_, b)| b).chain(otherwise).collect()
        }
        StmtKind::For { body, .. } | StmtKind::While { body, .. } => alloc::vec![body],
        StmtKind::Call { body, .. } => body.iter_mut().collect(),
        _ => Vec::new(),
    }
}

fn statements<'a>(block: &'a [Stmt], visit: &mut dyn FnMut(&'a Stmt)) {
    for stmt in block {
        visit(stmt);
        for inner in blocks(stmt) {
            statements(inner, visit);
        }
    }
}

/// Every expression and every expression in it.
fn every(e: &Expr, visit: &mut dyn FnMut(&Expr)) {
    visit(e);
    each_child(e, &mut |c| every(c, visit));
}

fn every_in(stmt: &Stmt, visit: &mut dyn FnMut(&Expr)) {
    for e in own_exprs(stmt) {
        every(e, visit);
    }
    for block in blocks(stmt) {
        for inner in block {
            every_in(inner, visit);
        }
    }
}

/// Calls evaluated whenever `e` is: not the right side of `and` and `or`.
fn sure_calls(e: &Expr, out: &mut Vec<Expr>) {
    match &e.kind {
        ExprKind::Binary(BinOp::And | BinOp::Or, a, _) => sure_calls(a, out),
        _ => {
            if matches!(e.kind, ExprKind::Call(..)) {
                out.push(e.clone());
            }
            each_child(e, &mut |c| sure_calls(c, out));
        }
    }
}

fn count_in(e: &Expr, wanted: &Expr) -> usize {
    let mut n = 0;
    every(e, &mut |x| n += usize::from(x == wanted));
    n
}

fn replace(e: &mut Expr, wanted: &Expr, name: &str) {
    if e == wanted {
        e.kind = ExprKind::Name(String::from(name));
        e.depth = 1;
        return;
    }
    for child in children_mut(e) {
        replace(child, wanted, name);
    }
}

fn replace_in(stmt: &mut Stmt, wanted: &Expr, name: &str) {
    for e in own_exprs_mut(stmt) {
        replace(e, wanted, name);
    }
    for block in blocks_mut(stmt) {
        for inner in block {
            replace_in(inner, wanted, name);
        }
    }
}

// ---- what functions do ----

#[derive(Clone, Debug, Default)]
struct Does {
    /// Asks the platform, changes a state, or calls what is unknown.
    impure: bool,
    reads: BTreeSet<Rc<str>>,
    writes: BTreeSet<Rc<str>>,
}

/// Names something may change.
type Written = BTreeSet<Rc<str>>;

/// Adds what is missing, copying only that.
fn add(to: &mut BTreeSet<Rc<str>>, from: &BTreeSet<Rc<str>>) {
    for name in from {
        if !to.contains(name) {
            to.insert(name.clone());
        }
    }
}

#[derive(Clone, Debug)]
struct Facts {
    states: BTreeSet<Rc<str>>,
    /// Where each function is in `functions`.
    index: BTreeMap<String, usize>,
    functions: Vec<Does>,
    builtin: Does,
    unknown: Does,
}

impl Facts {
    fn of(app: &App) -> Self {
        let mut index = BTreeMap::new();
        for (at, f) in app.functions.iter().enumerate() {
            index.entry(f.name.clone()).or_insert(at);
        }
        let mut facts = Self {
            states: app.states.iter().map(|s| s.name.as_str().into()).collect(),
            index,
            functions: alloc::vec![Does::default(); app.functions.len()],
            builtin: Does::default(),
            unknown: Does {
                impure: true,
                ..Does::default()
            },
        };
        // What each does itself, while those it calls still do nothing.
        let own: Vec<Does> = app.functions.iter().map(|f| facts.does(&f.body)).collect();
        let mut callers: Vec<BTreeSet<usize>> = alloc::vec![BTreeSet::new(); own.len()];
        for (at, f) in app.functions.iter().enumerate() {
            facts.calls(&f.body, &mut |callee| {
                if let Some(c) = callers.get_mut(callee) {
                    c.insert(at);
                }
            });
        }
        facts.functions = facts.told_on(own, &callers);
        facts
    }

    /// What a function calls counts as its own: told on to its callers for as
    /// long as that adds something. Sets are bits while this is done.
    fn told_on(&self, own: Vec<Does>, callers: &[BTreeSet<usize>]) -> Vec<Does> {
        let names: Vec<&Rc<str>> = self.states.iter().collect();
        let bits = |set: &BTreeSet<Rc<str>>| {
            let mut out = alloc::vec![0u64; names.len().div_ceil(64)];
            for (at, name) in names.iter().enumerate() {
                if let Some(word) = out.get_mut(at / 64).filter(|_| set.contains(*name)) {
                    *word |= 1 << (at % 64);
                }
            }
            out
        };
        let mut all: Vec<(bool, Vec<u64>, Vec<u64>)> = own
            .iter()
            .map(|d| (d.impure, bits(&d.reads), bits(&d.writes)))
            .collect();
        // Each waits once, the longest waiting first.
        let mut work: VecDeque<usize> = (0..all.len()).rev().collect();
        let mut waits = alloc::vec![true; all.len()];
        while let Some(at) = work.pop_front() {
            if let Some(w) = waits.get_mut(at) {
                *w = false;
            }
            let Some(from) = all.get(at).cloned() else {
                continue;
            };
            let impure = from.0 || from.2.iter().any(|&w| w != 0);
            for &caller in callers.get(at).into_iter().flatten() {
                let Some(to) = all.get_mut(caller) else {
                    continue;
                };
                let mut more = impure && !to.0;
                to.0 |= impure;
                for (to, from) in [(&mut to.1, &from.1), (&mut to.2, &from.2)] {
                    for (t, f) in to.iter_mut().zip(from) {
                        more |= f & !*t != 0;
                        *t |= f;
                    }
                }
                if let Some(w) = waits.get_mut(caller).filter(|w| more && !**w) {
                    *w = true;
                    work.push_back(caller);
                }
            }
        }
        let set = |words: &[u64]| {
            names
                .iter()
                .enumerate()
                .filter(|(at, _)| words.get(at / 64).is_some_and(|w| w >> (at % 64) & 1 == 1))
                .map(|(_, name)| Rc::clone(name))
                .collect()
        };
        all.iter()
            .map(|(impure, reads, writes)| Does {
                impure: *impure,
                reads: set(reads),
                writes: set(writes),
            })
            .collect()
    }

    /// The functions of the app a block calls.
    fn calls(&self, block: &[Stmt], visit: &mut dyn FnMut(usize)) {
        let mut note = |name: &str| {
            if let Some(&at) = self.index.get(name) {
                visit(at);
            }
        };
        statements(block, &mut |stmt| {
            if let StmtKind::Call { name, .. } = &stmt.kind {
                note(name);
            }
            for e in own_exprs(stmt) {
                every(e, &mut |x| {
                    if let ExprKind::Call(name, _) = &x.kind {
                        note(name);
                    }
                });
            }
        });
    }

    fn call(&self, name: &str) -> &Does {
        if BUILTINS.iter().any(|b| b.0 == name) {
            return &self.builtin;
        }
        let host = HOST_CALLS.iter().any(|h| h.0 == name);
        let found = self.index.get(name).and_then(|&at| self.functions.get(at));
        match found {
            Some(does) if !host => does,
            _ => &self.unknown,
        }
    }

    fn expr(&self, e: &Expr, out: &mut Does) {
        every(e, &mut |x| match &x.kind {
            ExprKind::Name(n) => {
                if let Some(state) = self.states.get(n.as_str()) {
                    out.reads.insert(state.clone());
                }
            }
            ExprKind::Call(name, _) => {
                let does = self.call(name);
                out.impure |= does.impure || !does.writes.is_empty();
                add(&mut out.reads, &does.reads);
                add(&mut out.writes, &does.writes);
            }
            _ => {}
        });
    }

    /// What a block does, with the states it and its calls write.
    fn does(&self, block: &[Stmt]) -> Does {
        let mut out = Does::default();
        statements(block, &mut |stmt| {
            for e in own_exprs(stmt) {
                self.expr(e, &mut out);
            }
            match &stmt.kind {
                StmtKind::Assign { name, .. } | StmtKind::For { var: name, .. }
                    if self.states.contains(name.as_str()) =>
                {
                    out.writes.insert(name.as_str().into());
                }
                StmtKind::Call { name, .. } => {
                    let does = self.call(name);
                    out.impure |= does.impure;
                    add(&mut out.reads, &does.reads);
                    add(&mut out.writes, &does.writes);
                }
                _ => {}
            }
        });
        out.impure |= !out.writes.is_empty();
        out
    }

    /// Adds what the calls in an expression may write.
    fn writes(&self, e: &Expr, out: &mut BTreeSet<Rc<str>>) {
        every(e, &mut |x| {
            if let ExprKind::Call(name, _) = &x.kind {
                add(out, &self.call(name).writes);
            }
        });
    }

    /// The names a statement and all under it may change.
    fn written(&self, stmt: &Stmt) -> BTreeSet<Rc<str>> {
        let mut out = BTreeSet::new();
        statements(core::slice::from_ref(stmt), &mut |s| {
            if let StmtKind::Assign { name, .. } | StmtKind::For { var: name, .. } = &s.kind {
                out.insert(name.as_str().into());
            }
            if let StmtKind::Call { name, .. } = &s.kind {
                add(&mut out, &self.call(name).writes);
            }
            for e in own_exprs(s) {
                self.writes(e, &mut out);
            }
        });
        out
    }

    /// The names `e` depends on; `None` if it may not be moved or repeated.
    fn pure_reads(&self, e: &Expr) -> Option<BTreeSet<Rc<str>>> {
        let mut does = Does::default();
        self.expr(e, &mut does);
        if does.impure {
            return None;
        }
        every(e, &mut |x| {
            if let ExprKind::Name(n) = &x.kind {
                does.reads.insert(n.as_str().into());
            }
        });
        Some(does.reads)
    }
}

/// Names for new locals that nothing has.
struct Names<'a> {
    taken: &'a BTreeSet<String>,
    next: u32,
}

impl Names<'_> {
    fn fresh(&mut self) -> String {
        loop {
            self.next += 1;
            let name = format!("kept{}", self.next);
            if !self.taken.contains(&name) {
                return name;
            }
        }
    }
}

fn stmt(kind: StmtKind) -> Stmt {
    Stmt {
        kind,
        at: At::default(),
    }
}

fn leaf(kind: ExprKind) -> Expr {
    Expr {
        kind,
        at: At::default(),
        depth: 1,
    }
}

fn set(name: &str, value: Expr) -> Stmt {
    stmt(StmtKind::Assign {
        name: name.to_string(),
        index: None,
        op: None,
        value,
    })
}

// ---- hoisting ----

/// `if name == none: name = call`
fn guard(name: &str, call: &Expr) -> Stmt {
    let test = Expr {
        kind: ExprKind::Binary(
            BinOp::Eq,
            Box::new(leaf(ExprKind::Name(name.to_string()))),
            Box::new(leaf(ExprKind::None)),
        ),
        at: At::default(),
        depth: 2,
    };
    stmt(StmtKind::If {
        arms: alloc::vec![(test, alloc::vec![set(name, call.clone())])],
        otherwise: None,
    })
}

/// Puts a guard before each statement that evaluates `call`.
fn guard_uses(block: &mut Block, call: &Expr, name: &str) {
    let mut at = 0;
    while at < block.len() {
        let Some(s) = block.get_mut(at) else { break };
        let here = own_exprs(s).iter().any(|e| count_in(e, call) > 0);
        if here {
            for e in own_exprs_mut(s) {
                replace(e, call, name);
            }
        }
        for inner in blocks_mut(s) {
            guard_uses(inner, call, name);
        }
        if here {
            block.insert(at, guard(name, call));
            at += 1;
        }
        at += 1;
    }
}

fn invariant_calls(
    exprs: Vec<&Expr>,
    written: &BTreeSet<Rc<str>>,
    facts: &Facts,
    out: &mut Vec<Expr>,
) {
    let mut calls = Vec::new();
    for e in exprs {
        sure_calls(e, &mut calls);
    }
    for call in calls {
        let fixed = facts
            .pure_reads(&call)
            .is_some_and(|reads| reads.is_disjoint(written));
        if fixed && !out.contains(&call) {
            out.push(call);
        }
    }
}

/// A call in a loop whose value the loop cannot change is made at most once.
fn hoist(block: &mut Block, facts: &Facts, names: &mut Names<'_>, left: &mut usize) -> bool {
    for at in 0..block.len() {
        let Some(s) = block.get(at) else { break };
        let written = facts.written(s);
        let mut in_condition = Vec::new();
        let mut in_body = Vec::new();
        match &s.kind {
            StmtKind::While { condition, body } => {
                // Evaluated at least once: moved as it is.
                invariant_calls(alloc::vec![condition], &written, facts, &mut in_condition);
                statements(body, &mut |i| {
                    invariant_calls(sure_exprs(i), &written, facts, &mut in_body);
                });
            }
            StmtKind::For { body, .. } => statements(body, &mut |i| {
                invariant_calls(sure_exprs(i), &written, facts, &mut in_body);
            }),
            _ => {}
        }
        for call in in_condition {
            if this_one(left) {
                let name = names.fresh();
                if let Some(s) = block.get_mut(at) {
                    replace_in(s, &call, &name);
                }
                block.insert(at, set(&name, call));
                return true;
            }
        }
        for call in in_body {
            if this_one(left) {
                let name = names.fresh();
                if let Some(s) = block.get_mut(at) {
                    for inner in blocks_mut(s) {
                        guard_uses(inner, &call, &name);
                    }
                }
                block.insert(at, set(&name, leaf(ExprKind::None)));
                return true;
            }
        }
        if let Some(s) = block.get_mut(at) {
            for inner in blocks_mut(s) {
                if hoist(inner, facts, names, left) {
                    return true;
                }
            }
        }
    }
    false
}

// ---- repeated calls ----

/// A pure call written twice with nothing between that could change it.
fn reuse(block: &mut Block, facts: &Facts, names: &mut Names<'_>, left: &mut usize) -> bool {
    // Of each statement, once: what its own expressions write, and all of it.
    let effects: Vec<(Written, Written)> = block
        .iter()
        .map(|s| {
            let mut inside = BTreeSet::new();
            for e in own_exprs(s) {
                facts.writes(e, &mut inside);
            }
            (inside, facts.written(s))
        })
        .collect();
    for at in 0..block.len() {
        let Some(first) = block.get(at) else { break };
        let mut calls = Vec::new();
        for e in sure_exprs(first) {
            sure_calls(e, &mut calls);
        }
        let mut seen: Vec<Expr> = Vec::new();
        for call in calls {
            let Some(reads) = facts.pure_reads(&call) else {
                continue;
            };
            if seen.contains(&call) {
                continue;
            }
            seen.push(call.clone());
            let (mut uses, mut end) = (0, at);
            for (s, (inside, written)) in block.iter().zip(&effects).skip(at) {
                // A call in the statement may change it between two reads.
                if !inside.is_disjoint(&reads) {
                    break;
                }
                let changes = !written.is_disjoint(&reads);
                // An assignment reads before it writes.
                if changes && !matches!(s.kind, StmtKind::Assign { .. }) {
                    break;
                }
                every_in(s, &mut |e| uses += usize::from(*e == call));
                end += 1;
                if changes {
                    break;
                }
            }
            if uses >= 2 && this_one(left) {
                let name = names.fresh();
                for s in block.iter_mut().take(end).skip(at) {
                    replace_in(s, &call, &name);
                }
                block.insert(at, set(&name, call));
                return true;
            }
        }
        if let Some(s) = block.get_mut(at) {
            for inner in blocks_mut(s) {
                if reuse(inner, facts, names, left) {
                    return true;
                }
            }
        }
    }
    false
}

// ---- break ----

fn literal(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Text(_)
        | ExprKind::Bool(_)
        | ExprKind::None => true,
        ExprKind::List(items) => items.iter().all(literal),
        _ => false,
    }
}

/// `for x in l: if c: found = true` needs no more once `c` held.
fn stop_early(block: &mut Block, facts: &Facts, left: &mut usize) -> bool {
    for s in block.iter_mut() {
        if let StmtKind::For { var, list, body } = &mut s.kind {
            let var = var.clone();
            let mut listed = BTreeSet::new();
            every(list, &mut |e| {
                if let ExprKind::Name(n) = &e.kind {
                    listed.insert(n.clone());
                }
            });
            if let [Stmt {
                kind:
                    StmtKind::If {
                        arms,
                        otherwise: None,
                    },
                ..
            }] = body.as_mut_slice()
            {
                if let [(condition, then)] = arms.as_mut_slice() {
                    let same_each_time = facts.pure_reads(condition).is_some_and(|reads| {
                        then.iter().all(|t| {
                            matches!(&t.kind, StmtKind::Assign { name, index: None, op: None, value }
                                if literal(value) && *name != var
                                    && !reads.contains(name.as_str()) && !listed.contains(name))
                        })
                    });
                    if same_each_time && !then.is_empty() && this_one(left) {
                        then.push(stmt(StmtKind::Break));
                        return true;
                    }
                }
            }
        }
        for inner in blocks_mut(s) {
            if stop_early(inner, facts, left) {
                return true;
            }
        }
    }
    false
}

// ---- removing ----

fn read_names(block: &[Stmt]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for s in block {
        every_in(s, &mut |e| {
            if let ExprKind::Name(n) = &e.kind {
                out.insert(n.clone());
            }
        });
    }
    // `x[i] = v` and `x += v` use what `x` holds.
    statements(block, &mut |s| {
        if let StmtKind::Assign {
            name, index, op, ..
        } = &s.kind
        {
            if index.is_some() || op.is_some() {
                out.insert(name.clone());
            }
        }
    });
    out
}

/// A local that is set and never read.
fn dead_local(body: &mut Block, facts: &Facts, left: &mut usize) -> bool {
    let read = read_names(body);
    remove_dead(body, &read, facts, left)
}

fn remove_dead(
    block: &mut Block,
    read: &BTreeSet<String>,
    facts: &Facts,
    left: &mut usize,
) -> bool {
    for at in 0..block.len() {
        let Some(s) = block.get_mut(at) else { break };
        if let StmtKind::Assign {
            name,
            index: None,
            value,
            ..
        } = &s.kind
        {
            let dead = !facts.states.contains(name.as_str())
                && !read.contains(name)
                && facts.pure_reads(value).is_some();
            if dead && this_one(left) {
                block.remove(at);
                return true;
            }
        }
        for inner in blocks_mut(s) {
            if remove_dead(inner, read, facts, left) {
                return true;
            }
        }
    }
    false
}

/// A function nothing calls, or a handler nothing names.
fn unused(app: &mut App, left: &mut usize) -> bool {
    let mut used = BTreeSet::new();
    let mut note = |e: &Expr| match &e.kind {
        ExprKind::Call(n, _) | ExprKind::Name(n) | ExprKind::Text(n) => {
            used.insert(n.clone());
        }
        _ => {}
    };
    let bodies = app
        .functions
        .iter()
        .chain(&app.handlers)
        .map(|f| &f.body)
        .chain(app.view.iter().map(|v| &v.body))
        .chain(app.tests.iter().map(|t| &t.body));
    for body in bodies {
        for s in body {
            every_in(s, &mut note);
        }
        statements(body, &mut |s| {
            if let StmtKind::Call { name, .. } = &s.kind {
                note(&leaf(ExprKind::Name(name.clone())));
            }
        });
    }
    for state in &app.states {
        every(&state.value, &mut note);
    }
    for at in 0..app.functions.len() {
        let dead = app
            .functions
            .get(at)
            .is_some_and(|f| f.name != "migrate" && !used.contains(&f.name));
        if dead && this_one(left) {
            app.functions.remove(at);
            return true;
        }
    }
    for at in 0..app.handlers.len() {
        let dead = app
            .handlers
            .get(at)
            .is_some_and(|f| !SYSTEM_EVENTS.contains(&f.name.as_str()) && !used.contains(&f.name));
        if dead && this_one(left) {
            app.handlers.remove(at);
            return true;
        }
    }
    false
}

// ---- constants ----

fn folded(e: &Expr) -> Option<ExprKind> {
    use ExprKind as K;
    Some(match &e.kind {
        K::Binary(op, a, b) => match (&a.kind, &b.kind) {
            (K::Int(a), K::Int(b)) => {
                let (a, b) = (*a, *b);
                match op {
                    BinOp::Add => K::Int(a.checked_add(b)?),
                    BinOp::Sub => K::Int(a.checked_sub(b)?),
                    BinOp::Mul => K::Int(a.checked_mul(b)?),
                    // Only what comes out even stays a whole number.
                    BinOp::Div if a.checked_rem(b)? == 0 => K::Int(a.checked_div(b)?),
                    BinOp::Eq => K::Bool(a == b),
                    BinOp::Ne => K::Bool(a != b),
                    BinOp::Lt => K::Bool(a < b),
                    BinOp::Le => K::Bool(a <= b),
                    BinOp::Gt => K::Bool(a > b),
                    BinOp::Ge => K::Bool(a >= b),
                    _ => return None,
                }
            }
            (K::Text(a), K::Text(b)) if *op == BinOp::Add && a.len() + b.len() <= 1024 => {
                K::Text(format!("{a}{b}"))
            }
            _ => return None,
        },
        K::Unary(UnOp::Not, a) => match a.kind {
            K::Bool(b) => K::Bool(!b),
            _ => return None,
        },
        _ => return None,
    })
}

fn fold_expr(e: &mut Expr, left: &mut usize) -> bool {
    if let Some(kind) = folded(e) {
        if this_one(left) {
            e.kind = kind;
            e.depth = 1;
            return true;
        }
    }
    children_mut(e).into_iter().any(|c| fold_expr(c, left))
}

fn fold_block(block: &mut Block, left: &mut usize) -> bool {
    block.iter_mut().any(|s| {
        own_exprs_mut(s).into_iter().any(|e| fold_expr(e, left))
            || blocks_mut(s).into_iter().any(|b| fold_block(b, left))
    })
}

/// Tests are not touched.
fn fold(app: &mut App, left: &mut usize) -> bool {
    app.functions
        .iter_mut()
        .chain(&mut app.handlers)
        .map(|f| &mut f.body)
        .chain(app.view.iter_mut().map(|v| &mut v.body))
        .any(|b| fold_block(b, left))
}
