//! Named changes to a syntax tree, for a model that cannot be trusted with a
//! whole file.
//!
//! One edit to a line:
//!
//! ```text
//! rename_app "Sums"
//! add_uses time
//! add_state total = 0
//! set_state total = 10
//! add_widget end button("Clear", clear)
//! add_widget in 2 text(total)
//! replace_widget 1 text(total, size="large")
//! set_option 1 color="good"
//! remove_widget 3
//! add_handler clear()
//!     total = 0
//! end
//! add_line_to clear after 1 shown = ""
//! remove_handler clear
//! ```
//!
//! `replace_handler` and `add_function` take a block as `add_handler` does.
//! A widget is named by its number in [`outline`], and so is a line of a
//! handler.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};

use crate::ast::*;
use crate::compile::compile;
use crate::diagnostic::{Diagnostic, Kind};
use crate::lexer::{lex, Fault, Line, Tok};
use crate::parser::{diagnostic, parse, parse_function, parse_line, parse_value};
use crate::print::{self, print};
use crate::program::{Use, MAX_SOURCE_BYTES, USES};
use crate::widgets::Param;

/// The most edits of one call.
pub const MAX_EDITS: usize = 256;
const OUTLINE_LINE: usize = 100;

/// Where a new widget goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    End,
    Start,
    After(usize),
    Before(usize),
    /// At the end of what the widget with this number holds.
    In(usize),
}

/// Where a new line goes in a handler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Start,
    End,
    After(usize),
    Before(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    RenameApp(String),
    AddUses(Use),
    AddState {
        name: String,
        value: Expr,
    },
    SetState {
        name: String,
        value: Expr,
    },
    AddWidget {
        at: Where,
        widget: Stmt,
    },
    /// What the old widget held stays, if the new one holds widgets too.
    ReplaceWidget {
        number: usize,
        widget: Stmt,
    },
    RemoveWidget(usize),
    /// `value` `none` takes the option away.
    SetOption {
        number: usize,
        name: String,
        value: Expr,
    },
    AddHandler(Func),
    ReplaceHandler(Func),
    AddFunction(Func),
    AddLine {
        handler: String,
        at: Position,
        statement: Stmt,
    },
    RemoveHandler(String),
}

impl fmt::Display for Edit {
    /// The text form that [`parse_edits`] reads.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = String::new();
        let line = |out: &mut String, stmt: &Stmt| {
            print::header(out, stmt);
        };
        match self {
            Self::RenameApp(name) => {
                out.push_str("rename_app ");
                print::text(&mut out, name);
            }
            Self::AddUses(wanted) => {
                let name = USES.iter().find(|u| u.1 == *wanted).map_or("", |u| u.0);
                let _ = write!(out, "add_uses {name}");
            }
            Self::AddState { name, value } | Self::SetState { name, value } => {
                let command = if matches!(self, Self::AddState { .. }) {
                    "add_state"
                } else {
                    "set_state"
                };
                let _ = write!(out, "{command} {name} = ");
                print::expr(&mut out, value, 0);
            }
            Self::AddWidget { at, widget } => {
                let _ = match at {
                    Where::End => write!(out, "add_widget end "),
                    Where::Start => write!(out, "add_widget start "),
                    Where::After(n) => write!(out, "add_widget after {n} "),
                    Where::Before(n) => write!(out, "add_widget before {n} "),
                    Where::In(n) => write!(out, "add_widget in {n} "),
                };
                line(&mut out, widget);
            }
            Self::ReplaceWidget { number, widget } => {
                let _ = write!(out, "replace_widget {number} ");
                line(&mut out, widget);
            }
            Self::RemoveWidget(number) => {
                let _ = write!(out, "remove_widget {number}");
            }
            Self::SetOption {
                number,
                name,
                value,
            } => {
                let _ = write!(out, "set_option {number} {name}=");
                print::expr(&mut out, value, 0);
            }
            Self::AddHandler(func) | Self::ReplaceHandler(func) | Self::AddFunction(func) => {
                out.push_str(match self {
                    Self::AddHandler(_) => "add_handler ",
                    Self::ReplaceHandler(_) => "replace_handler ",
                    _ => "add_function ",
                });
                print::signature(&mut out, func);
                out.push('\n');
                // The printer's own form of a function, without its head.
                let app = App {
                    functions: alloc::vec![func.clone()],
                    ..App::default()
                };
                let printed = print(&app);
                for body in printed
                    .lines()
                    .skip_while(|l| !l.starts_with("fn "))
                    .skip(1)
                {
                    out.push_str(body);
                    out.push('\n');
                }
                out.push_str("end");
            }
            Self::AddLine {
                handler,
                at,
                statement,
            } => {
                let _ = match at {
                    Position::Start => write!(out, "add_line_to {handler} start "),
                    Position::End => write!(out, "add_line_to {handler} end "),
                    Position::After(n) => write!(out, "add_line_to {handler} after {n} "),
                    Position::Before(n) => write!(out, "add_line_to {handler} before {n} "),
                };
                line(&mut out, statement);
            }
            Self::RemoveHandler(name) => {
                let _ = write!(out, "remove_handler {name}");
            }
        }
        f.write_str(&out)
    }
}

/// The words of one edit line.
struct Words<'a> {
    line: &'a Line<'a>,
    pos: usize,
}

impl<'a> Words<'a> {
    fn fault(&self, message: &str, hint: &str) -> Fault {
        Fault {
            line: self.line.number,
            column: self.line.tokens.get(self.pos).map_or(1, |t| t.column),
            kind: Kind::Syntax,
            message: message.into(),
            hint: Some(hint.into()),
        }
    }
    fn peek(&self) -> Option<&'a Tok> {
        self.line.tokens.get(self.pos).map(|t| &t.tok)
    }
    fn name(&mut self, form: &str) -> Result<&'a str, Fault> {
        match self.peek() {
            Some(Tok::Name(n)) if is_name(n) => {
                self.pos += 1;
                Ok(n)
            }
            _ => Err(self.fault("a name is missing", form)),
        }
    }
    fn word(&mut self, form: &str) -> Result<&'a str, Fault> {
        match self.peek() {
            Some(Tok::Name(n)) => {
                self.pos += 1;
                Ok(n)
            }
            _ => Err(self.fault("a word is missing", form)),
        }
    }
    fn number(&mut self, form: &str) -> Result<usize, Fault> {
        match self.peek() {
            Some(Tok::Int(n)) => {
                self.pos += 1;
                Ok(usize::try_from(*n).unwrap_or(usize::MAX))
            }
            _ => Err(self.fault("a number is missing", form)),
        }
    }
    fn assignment(&mut self, form: &str) -> Result<Expr, Fault> {
        if !matches!(self.peek(), Some(Tok::Mark("="))) {
            return Err(self.fault("`=` is missing", form));
        }
        parse_value(self.line, self.pos + 1)
    }
    fn end(&self, form: &str) -> Result<(), Fault> {
        match self.peek() {
            None => Ok(()),
            Some(_) => Err(self.fault("more follows where the edit should end", form)),
        }
    }
    /// The rest of the line as a statement of its own.
    fn statement(&self, form: &str) -> Result<Stmt, Fault> {
        let tokens = self.line.tokens.get(self.pos..).unwrap_or(&[]);
        if tokens.is_empty() {
            return Err(self.fault("the line to add is missing", form));
        }
        parse_line(&Line {
            number: self.line.number,
            indent: "",
            tokens: tokens.to_vec(),
            fault: None,
        })
    }
    fn widget(&self, form: &str) -> Result<Stmt, Fault> {
        let stmt = self.statement(form)?;
        match &stmt.kind {
            StmtKind::Call { name, .. } if widget(name).is_some() => Ok(stmt),
            _ => Err(self.fault("this is no widget", form)),
        }
    }
}

const COMMANDS: &str = "commands: rename_app, add_uses, add_state, set_state, add_widget, \
replace_widget, set_option, remove_widget, add_handler, replace_handler, add_function, \
add_line_to, remove_handler";

/// Reads edits in their text form. Every line of `text` must be one.
pub fn parse_edits(text: &str) -> Result<Vec<Edit>, Diagnostic> {
    let source: Vec<&str> = text.lines().collect();
    read(text).map_err(|fault| diagnostic(&source, fault))
}

fn read(text: &str) -> Result<Vec<Edit>, Fault> {
    let whole = |line, kind, message: &str| Fault {
        line,
        column: 1,
        kind,
        message: message.into(),
        hint: None,
    };
    if text.len() > MAX_SOURCE_BYTES {
        return Err(whole(1, Kind::TooLarge, "the edits are longer than 64 KiB"));
    }
    let lines = lex(text);
    let mut edits = Vec::new();
    let mut i = 0;
    while let Some(line) = lines.get(i) {
        i += 1;
        if let Some(found) = &line.fault {
            return Err(found.clone());
        }
        if edits.len() >= MAX_EDITS {
            return Err(whole(line.number, Kind::TooLarge, "too many edits at once"));
        }
        let mut words = Words { line, pos: 0 };
        if !line.indent.is_empty() {
            return Err(words.fault("an edit does not begin with an indent", COMMANDS));
        }
        let command = words.word(COMMANDS)?;
        let edit = match command {
            "rename_app" => {
                let form = "write: rename_app \"Name\"";
                let Some(Tok::Text(name)) = words.peek() else {
                    return Err(words.fault("the new name is missing", form));
                };
                words.pos += 1;
                words.end(form)?;
                Edit::RenameApp(name.clone())
            }
            "add_uses" => {
                let form = "choose from: time, telemetry, storage, ai, network";
                let name = words.name(form)?;
                let Some((_, wanted)) = USES.iter().find(|u| u.0 == name) else {
                    return Err(words.fault("there is no such permission", form));
                };
                words.end(form)?;
                Edit::AddUses(*wanted)
            }
            "add_state" | "set_state" => {
                let form = "write: add_state name = value";
                let name = words.name(form)?.to_string();
                let value = words.assignment(form)?;
                if command == "add_state" {
                    Edit::AddState { name, value }
                } else {
                    Edit::SetState { name, value }
                }
            }
            "add_widget" => {
                let form = "write: add_widget end text(\"hi\"), or start, after 2, before 2, in 2";
                let at = match words.word(form)? {
                    "end" => Where::End,
                    "start" => Where::Start,
                    "after" => Where::After(words.number(form)?),
                    "before" => Where::Before(words.number(form)?),
                    "in" => Where::In(words.number(form)?),
                    _ => return Err(words.fault("say where the widget goes", form)),
                };
                Edit::AddWidget {
                    at,
                    widget: words.widget(form)?,
                }
            }
            "replace_widget" => {
                let form = "write: replace_widget 2 text(\"hi\")";
                let number = words.number(form)?;
                Edit::ReplaceWidget {
                    number,
                    widget: words.widget(form)?,
                }
            }
            "remove_widget" => {
                let form = "write: remove_widget 2";
                let number = words.number(form)?;
                words.end(form)?;
                Edit::RemoveWidget(number)
            }
            "set_option" => {
                let form = "write: set_option 2 size=\"large\"";
                let number = words.number(form)?;
                let name = words.name(form)?.to_string();
                let value = words.assignment(form)?;
                Edit::SetOption {
                    number,
                    name,
                    value,
                }
            }
            "add_handler" | "replace_handler" | "add_function" => {
                // `on` or `fn` before the name is allowed.
                if matches!(words.peek(), Some(Tok::Name(n)) if n == "on" || n == "fn")
                    && matches!(line.tokens.get(2).map(|t| &t.tok), Some(Tok::Name(_)))
                {
                    words.pos += 1;
                }
                let body_start = i;
                while lines.get(i).is_some_and(|l| !l.indent.is_empty()) {
                    i += 1;
                }
                let closed = lines.get(i).is_some_and(
                    |l| matches!(l.tokens.as_slice(), [t] if t.tok == Tok::Name("end".into())),
                );
                if !closed {
                    return Err(words.fault(
                        "the block is not closed",
                        "indent its lines and write `end` on a line of its own",
                    ));
                }
                let body = lines.get(body_start..i).unwrap_or(&[]);
                i += 1;
                let func = parse_function(line, words.pos, body)?;
                match command {
                    "add_handler" => Edit::AddHandler(func),
                    "replace_handler" => Edit::ReplaceHandler(func),
                    _ => Edit::AddFunction(func),
                }
            }
            "add_line_to" => {
                let form = "write: add_line_to press end x = 1, or start, after 2, before 2";
                let handler = words.name(form)?.to_string();
                let at = match words.word(form)? {
                    "start" => Position::Start,
                    "end" => Position::End,
                    "after" => Position::After(words.number(form)?),
                    "before" => Position::Before(words.number(form)?),
                    _ => return Err(words.fault("say where the line goes", form)),
                };
                Edit::AddLine {
                    handler,
                    at,
                    statement: words.statement(form)?,
                }
            }
            "remove_handler" => {
                let form = "write: remove_handler name";
                let name = words.name(form)?.to_string();
                words.end(form)?;
                Edit::RemoveHandler(name)
            }
            _ => return Err(words.fault("there is no such edit", COMMANDS)),
        };
        edits.push(edit);
    }
    Ok(edits)
}

/// Makes all the edits and checks the whole app again, or changes nothing.
/// The line of the diagnostic is the number of the edit that could not be
/// made, or a line of the changed app as [`print`] writes it.
pub fn apply(app: &App, edits: &[Edit]) -> Result<App, Diagnostic> {
    let refused = |number: usize, source: String, no: Refusal| Diagnostic {
        line: u32::try_from(number).unwrap_or(u32::MAX),
        column: 1,
        kind: no.kind,
        message: no.message,
        source,
        hint: Some(no.hint),
    };
    if edits.len() > MAX_EDITS {
        let many = Refusal::new(Kind::TooLarge, "too many edits at once", "send fewer");
        return Err(refused(1, String::new(), many));
    }
    let mut new = app.clone();
    for (i, edit) in edits.iter().enumerate() {
        change(&mut new, edit).map_err(|no| refused(i + 1, edit.to_string(), no))?;
    }
    let source = print(&new);
    if let Err(mut found) = compile(&source) {
        let none = Refusal::new(Kind::Syntax, "the changed app is faulty", "");
        return Err(if found.is_empty() {
            refused(1, String::new(), none)
        } else {
            found.remove(0)
        });
    }
    Ok(parse(&source).app)
}

struct Refusal {
    kind: Kind,
    message: String,
    hint: String,
}

impl Refusal {
    fn new(kind: Kind, message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            hint: hint.into(),
        }
    }
}

fn missing(what: &str, name: &str) -> Refusal {
    Refusal::new(
        Kind::UnknownName,
        format!("there is no {what} `{name}`"),
        "look at the outline for the names",
    )
}

fn taken(name: &str, instead: &str) -> Refusal {
    Refusal::new(Kind::Duplicate, format!("`{name}` exists already"), instead)
}

/// The blocks under a statement.
fn children(stmt: &Stmt) -> Vec<&Block> {
    match &stmt.kind {
        StmtKind::If { arms, otherwise } => arms.iter().map(|(_, b)| b).chain(otherwise).collect(),
        StmtKind::For { body, .. } | StmtKind::While { body, .. } => alloc::vec![body],
        StmtKind::Call { body, .. } => body.iter().collect(),
        _ => Vec::new(),
    }
}

fn child_mut(stmt: &mut Stmt, which: usize) -> Option<&mut Block> {
    match &mut stmt.kind {
        StmtKind::If { arms, otherwise } => {
            if which < arms.len() {
                arms.get_mut(which).map(|(_, b)| b)
            } else {
                otherwise.as_mut()
            }
        }
        StmtKind::For { body, .. } | StmtKind::While { body, .. } => Some(body),
        StmtKind::Call { body, .. } => body.as_mut(),
        _ => None,
    }
}

fn is_widget(stmt: &Stmt) -> bool {
    matches!(&stmt.kind, StmtKind::Call { name, .. } if widget(name).is_some())
}

/// The way to a statement: at each level its index, and which block under it.
type Path = Vec<(usize, usize)>;

/// Finds the statement number `left` among those `counts` says to count.
fn find(block: &[Stmt], counts: fn(&Stmt) -> bool, left: &mut usize, path: &mut Path) -> bool {
    for (i, stmt) in block.iter().enumerate() {
        path.push((i, 0));
        if counts(stmt) {
            *left = left.saturating_sub(1);
            if *left == 0 {
                return true;
            }
        }
        for (which, child) in children(stmt).into_iter().enumerate() {
            if let Some(last) = path.last_mut() {
                last.1 = which;
            }
            if find(child, counts, left, path) {
                return true;
            }
        }
        path.pop();
    }
    false
}

/// The block that holds the statement at `path`, and its index in it.
fn holder<'a>(mut block: &'a mut Block, path: &Path) -> Option<(&'a mut Block, usize)> {
    let (last, above) = path.split_last()?;
    for &(i, which) in above {
        block = child_mut(block.get_mut(i)?, which)?;
    }
    Some((block, last.0))
}

fn locate<'a>(
    block: &'a mut Block,
    counts: fn(&Stmt) -> bool,
    number: usize,
    what: &str,
) -> Result<(&'a mut Block, usize), Refusal> {
    let mut left = number;
    let mut path = Path::new();
    let none = || {
        Refusal::new(
            Kind::UnknownName,
            format!("there is no {what} number {number}"),
            "look at the outline for the numbers",
        )
    };
    if number == 0 || !find(block, counts, &mut left, &mut path) {
        return Err(none());
    }
    holder(block, &path).ok_or_else(none)
}

/// Puts `stmt` in, in place of a lone `pass`.
fn insert(block: &mut Block, index: usize, stmt: Stmt) {
    if matches!(block.as_slice(), [only] if only.kind == StmtKind::Pass) {
        block.clear();
    }
    block.insert(index.min(block.len()), stmt);
}

fn view_of(app: &mut App) -> &mut Block {
    &mut app
        .view
        .get_or_insert_with(|| View {
            body: Block::new(),
            at: At::default(),
        })
        .body
}

fn change(app: &mut App, edit: &Edit) -> Result<(), Refusal> {
    match edit {
        Edit::RenameApp(name) => {
            if name.is_empty() || name.chars().any(|c| c.is_control()) {
                return Err(Refusal::new(
                    Kind::Syntax,
                    "this cannot name an app",
                    "write: rename_app \"Name\"",
                ));
            }
            app.name = name.clone();
        }
        Edit::AddUses(wanted) => {
            if !app.uses.iter().any(|u| u.0 == *wanted) {
                app.uses.push((*wanted, At::default()));
            }
        }
        Edit::AddState { name, value } => {
            if app.states.iter().any(|s| s.name == *name) {
                return Err(taken(name, "use set_state"));
            }
            app.states.push(State {
                name: name.clone(),
                value: value.clone(),
                at: At::default(),
            });
        }
        Edit::SetState { name, value } => {
            let state = app.states.iter_mut().find(|s| s.name == *name);
            state.ok_or_else(|| missing("state", name))?.value = value.clone();
        }
        Edit::AddWidget { at, widget: new } => {
            let view = view_of(app);
            let new = new.clone();
            match *at {
                Where::Start => insert(view, 0, new),
                Where::End => insert(view, view.len(), new),
                Where::Before(n) => {
                    let (block, i) = locate(view, is_widget, n, "widget")?;
                    insert(block, i, new);
                }
                Where::After(n) => {
                    let (block, i) = locate(view, is_widget, n, "widget")?;
                    insert(block, i + 1, new);
                }
                Where::In(n) => {
                    let (block, i) = locate(view, is_widget, n, "widget")?;
                    let body = block.get_mut(i).and_then(|s| match &mut s.kind {
                        StmtKind::Call { body, .. } => body.as_mut(),
                        _ => None,
                    });
                    let body = body.ok_or_else(|| {
                        Refusal::new(
                            Kind::NotAllowed,
                            format!("widget {n} holds nothing"),
                            "name a row, column, grid, card, scroll, dialog or canvas",
                        )
                    })?;
                    insert(body, body.len(), new);
                }
            }
        }
        Edit::ReplaceWidget {
            number,
            widget: new,
        } => {
            let (block, i) = locate(view_of(app), is_widget, *number, "widget")?;
            if let Some(old) = block.get_mut(i) {
                let mut new = new.clone();
                if let (
                    StmtKind::Call {
                        body: Some(kept), ..
                    },
                    StmtKind::Call {
                        body: Some(body), ..
                    },
                ) = (&mut old.kind, &mut new.kind)
                {
                    core::mem::swap(kept, body);
                }
                *old = new;
            }
        }
        Edit::RemoveWidget(number) => {
            let (block, i) = locate(view_of(app), is_widget, *number, "widget")?;
            if i < block.len() {
                block.remove(i);
            }
            if block.is_empty() {
                block.push(Stmt {
                    kind: StmtKind::Pass,
                    at: At::default(),
                });
            }
        }
        Edit::SetOption {
            number,
            name,
            value,
        } => {
            let (block, i) = locate(view_of(app), is_widget, *number, "widget")?;
            if let Some(Stmt {
                kind: StmtKind::Call {
                    name: kind, args, ..
                },
                ..
            }) = block.get_mut(i)
            {
                set_option(kind, args, name, value)?;
            }
        }
        Edit::AddHandler(func) => {
            if app.handlers.iter().any(|h| h.name == func.name) {
                return Err(taken(&func.name, "use replace_handler"));
            }
            app.handlers.push(func.clone());
        }
        Edit::ReplaceHandler(func) => {
            let old = app.handlers.iter_mut().find(|h| h.name == func.name);
            *old.ok_or_else(|| missing("handler", &func.name))? = func.clone();
        }
        Edit::AddFunction(func) => {
            if app.functions.iter().any(|h| h.name == func.name) {
                return Err(taken(&func.name, "choose another name"));
            }
            app.functions.push(func.clone());
        }
        Edit::AddLine {
            handler,
            at,
            statement,
        } => {
            let body = &mut app
                .handlers
                .iter_mut()
                .find(|h| h.name == *handler)
                .ok_or_else(|| missing("handler", handler))?
                .body;
            let new = statement.clone();
            match *at {
                Position::Start => insert(body, 0, new),
                Position::End => insert(body, body.len(), new),
                Position::Before(n) => {
                    let (block, i) = locate(body, |_| true, n, "line")?;
                    insert(block, i, new);
                }
                Position::After(n) => {
                    let (block, i) = locate(body, |_| true, n, "line")?;
                    insert(block, i + 1, new);
                }
            }
        }
        Edit::RemoveHandler(name) => {
            let before = app.handlers.len();
            app.handlers.retain(|h| h.name != *name);
            if app.handlers.len() == before {
                return Err(missing("handler", name));
            }
        }
    }
    Ok(())
}

fn set_option(kind: &str, args: &mut Vec<Arg>, name: &str, value: &Expr) -> Result<(), Refusal> {
    let Some(info) = widget(kind) else {
        return Err(missing("widget", kind));
    };
    let option = info
        .params
        .iter()
        .position(|p| matches!(p, Param::Option(n) if *n == name));
    let slot = option.or_else(|| {
        ARGUMENT_NAMES
            .iter()
            .find(|a| a.0 == info.name && a.1 == name)
            .map(|a| a.2)
    });
    let Some(slot) = slot else {
        return Err(Refusal::new(
            Kind::WrongArguments,
            format!("`{kind}` has no `{name}`"),
            "look at the widget's arguments",
        ));
    };
    let slots = bind(info, args).map_err(|_| {
        Refusal::new(
            Kind::WrongArguments,
            format!("the arguments of `{kind}` are faulty"),
            "use replace_widget",
        )
    })?;
    let mut values: Vec<Option<Expr>> = slots
        .iter()
        .map(|s| s.and_then(|i| args.get(i)).map(|a| a.value.clone()))
        .collect();
    if let Some(place) = values.get_mut(slot) {
        let optional = matches!(
            info.params.get(slot),
            Some(Param::Option(_) | Param::OptionalHandler)
        );
        *place = (!optional || value.kind != ExprKind::None).then(|| value.clone());
    }
    *args = info
        .params
        .iter()
        .zip(values)
        .filter_map(|(param, value)| {
            let name = match param {
                Param::Option(n) => Some(String::from(*n)),
                _ => None,
            };
            value.map(|value| Arg { name, value })
        })
        .collect();
    normalize(info, args);
    Ok(())
}

/// A short numbered listing of an app, to read in place of its source.
/// Widgets are numbered through the view, lines anew in each handler.
pub fn outline(app: &App) -> String {
    let mut out = String::from("app ");
    print::text(&mut out, &app.name);
    out.push('\n');
    if !app.uses.is_empty() {
        print::uses_line(&mut out, app);
    }
    for state in &app.states {
        let mut line = String::new();
        print::state_line(&mut line, state);
        clipped(&mut out, &line);
    }
    for f in &app.functions {
        out.push_str("fn ");
        print::signature(&mut out, f);
        out.push('\n');
    }
    if let Some(view) = &app.view {
        out.push_str("view:\n");
        list(&mut out, &view.body, is_widget, &mut 0, 1);
    }
    for h in &app.handlers {
        out.push_str("on ");
        print::signature(&mut out, h);
        out.push_str(":\n");
        list(&mut out, &h.body, |_| true, &mut 0, 1);
    }
    for test in &app.tests {
        out.push_str("test ");
        print::text(&mut out, &test.name);
        out.push('\n');
    }
    out
}

fn clipped(out: &mut String, line: &str) {
    match line.char_indices().nth(OUTLINE_LINE) {
        Some((end, _)) => {
            out.push_str(line.get(..end).unwrap_or(line));
            out.push_str("...\n");
        }
        None => {
            out.push_str(line);
            out.push('\n');
        }
    }
}

fn list(
    out: &mut String,
    block: &[Stmt],
    counts: fn(&Stmt) -> bool,
    number: &mut usize,
    level: usize,
) {
    let pad = |level: usize| "  ".repeat(level);
    for stmt in block {
        let mut line = pad(level);
        if counts(stmt) {
            *number += 1;
            let _ = write!(line, "{number} ");
        }
        print::header(&mut line, stmt);
        clipped(out, &line);
        for (i, child) in children(stmt).into_iter().enumerate() {
            if let StmtKind::If { arms, .. } = &stmt.kind {
                if i > 0 {
                    let mut line = pad(level);
                    match arms.get(i) {
                        Some((condition, _)) => {
                            line.push_str("elif ");
                            print::expr(&mut line, condition, 0);
                            line.push(':');
                        }
                        None => line.push_str("else:"),
                    }
                    clipped(out, &line);
                }
            }
            list(out, child, counts, number, level + 1);
        }
    }
}
