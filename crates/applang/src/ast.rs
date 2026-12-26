//! The syntax tree.
//!
//! Two trees are equal when they say the same, wherever it stood: [`At`] is
//! not compared.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::program::Use;
use crate::widgets::{Param, WidgetInfo, WIDGETS};

/// A place in the source, from 1; 0 if the node was not read from one.
#[derive(Clone, Copy, Debug, Default)]
pub struct At {
    pub line: u32,
    pub column: u32,
}

impl PartialEq for At {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The deepest an expression tree may be.
pub const MAX_EXPR_DEPTH: u16 = 64;
/// The deepest blocks may be nested inside a top-level block.
pub const MAX_BLOCK_DEPTH: usize = 16;
/// The deepest brackets may be nested.
pub const MAX_BRACKETS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

impl BinOp {
    pub const fn text(self) -> &'static str {
        match self {
            Self::Or => "or",
            Self::And => "and",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::In => "in",
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
        }
    }
    /// How tightly it binds; `not` is 3 and unary minus 7.
    pub const fn level(self) -> u8 {
        match self {
            Self::Or => 1,
            Self::And => 2,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge | Self::In => 4,
            Self::Add | Self::Sub => 5,
            Self::Mul | Self::Div | Self::Mod => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Not,
    Neg,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Text(String),
    Bool(bool),
    None,
    Name(String),
    List(Vec<Expr>),
    Map(Vec<(Expr, Expr)>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Call(String, Vec<Arg>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub at: At,
    /// Of the tree under it, itself included.
    pub depth: u16,
}

impl Expr {
    /// `None` if the tree would be deeper than [`MAX_EXPR_DEPTH`].
    pub fn new(kind: ExprKind, at: At) -> Option<Self> {
        let below = match &kind {
            ExprKind::List(items) => items.iter().map(|e| e.depth).max(),
            ExprKind::Map(pairs) => pairs.iter().map(|(k, v)| k.depth.max(v.depth)).max(),
            ExprKind::Unary(_, a) => Some(a.depth),
            ExprKind::Binary(_, a, b) | ExprKind::Index(a, b) => Some(a.depth.max(b.depth)),
            ExprKind::Call(_, args) => args.iter().map(|a| a.value.depth).max(),
            _ => None,
        };
        let depth = below.unwrap_or(0).saturating_add(1);
        (depth <= MAX_EXPR_DEPTH).then_some(Self { kind, at, depth })
    }
}

/// An argument of a call; `name` as in `size="large"`.
#[derive(Clone, Debug, PartialEq)]
pub struct Arg {
    pub name: Option<String>,
    pub value: Expr,
}

pub type Block = Vec<Stmt>;

#[derive(Clone, Debug, PartialEq)]
pub enum StmtKind {
    /// `name = value`, `name[index] += value`.
    Assign {
        name: String,
        index: Option<Expr>,
        op: Option<BinOp>,
        value: Expr,
    },
    If {
        arms: Vec<(Expr, Block)>,
        otherwise: Option<Block>,
    },
    For {
        var: String,
        list: Expr,
        body: Block,
    },
    While {
        condition: Expr,
        body: Block,
    },
    Break,
    Continue,
    Return(Option<Expr>),
    Pass,
    /// A function, a widget (with a block if it holds others) or a test step.
    Call {
        name: String,
        args: Vec<Arg>,
        body: Option<Block>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub at: At,
}

#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub name: String,
    pub value: Expr,
    pub at: At,
}

/// A function or an event handler.
#[derive(Clone, Debug, PartialEq)]
pub struct Func {
    pub name: String,
    pub params: Vec<String>,
    pub body: Block,
    pub at: At,
}

#[derive(Clone, Debug, PartialEq)]
pub struct View {
    pub body: Block,
    pub at: At,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestBlock {
    pub name: String,
    pub body: Block,
    pub at: At,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct App {
    pub name: String,
    pub uses: Vec<(Use, At)>,
    pub states: Vec<State>,
    pub functions: Vec<Func>,
    pub view: Option<View>,
    pub handlers: Vec<Func>,
    pub tests: Vec<TestBlock>,
}

/// Events the platform raises by itself.
pub const SYSTEM_EVENTS: &[&str] = &["tick", "answer", "fetched"];

pub fn widget(name: &str) -> Option<&'static WidgetInfo> {
    WIDGETS.iter().find(|w| w.name == name)
}

/// Other names a widget's arguments may be given by: widget, name, position.
pub const ARGUMENT_NAMES: &[(&str, &str, usize)] = &[
    ("text", "label", 0),
    ("text", "text", 0),
    ("text", "value", 0),
    ("title", "label", 0),
    ("title", "text", 0),
    ("title", "value", 0),
    ("button", "label", 0),
    ("button", "text", 0),
    ("button", "value", 0),
    ("button", "handler", 1),
    ("button", "on", 1),
    ("button", "action", 1),
    ("buttons", "label", 0),
    ("buttons", "labels", 0),
    ("buttons", "text", 0),
    ("buttons", "value", 0),
    ("buttons", "handler", 1),
    ("buttons", "on", 1),
    ("buttons", "action", 1),
    ("input", "state", 0),
    ("input", "value", 0),
    ("slider", "state", 0),
    ("slider", "value", 0),
    ("slider", "min", 1),
    ("slider", "max", 2),
    ("toggle", "state", 0),
    ("toggle", "value", 0),
    ("toggle", "label", 1),
    ("toggle", "text", 1),
    ("list", "items", 0),
    ("list", "value", 0),
    ("list", "handler", 1),
    ("list", "on", 1),
    ("list", "action", 1),
    ("table", "rows", 0),
    ("table", "value", 0),
    ("progress", "value", 0),
    ("chart", "values", 0),
    ("chart", "value", 0),
    ("grid", "columns", 0),
    ("grid", "value", 0),
    ("dialog", "when", 0),
    ("dialog", "value", 0),
    ("canvas", "height", 0),
    ("canvas", "value", 0),
    ("line", "x1", 0),
    ("line", "y1", 1),
    ("line", "x2", 2),
    ("line", "y2", 3),
    ("rect", "x", 0),
    ("rect", "y", 1),
    ("rect", "width", 2),
    ("rect", "height", 3),
    ("circle", "x", 0),
    ("circle", "y", 1),
    ("circle", "radius", 2),
    ("label", "x", 0),
    ("label", "y", 1),
    ("label", "label", 2),
    ("label", "text", 2),
    ("label", "value", 2),
];

/// Why arguments do not fit a widget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Misfit {
    TooMany,
    /// The index of the argument with a name the widget has not.
    UnknownName(usize),
    /// The index of the argument given a second time, or in place after a name.
    Twice(usize),
    /// The index of the parameter nothing was given for.
    Missing(usize),
}

/// Which argument each parameter of `info` gets.
pub fn bind(info: &WidgetInfo, args: &[Arg]) -> Result<Vec<Option<usize>>, Misfit> {
    let mut slots: Vec<Option<usize>> = info.params.iter().map(|_| None).collect();
    let mut named = false;
    for (index, arg) in args.iter().enumerate() {
        let slot = match &arg.name {
            None if named => return Err(Misfit::Twice(index)),
            None if index < slots.len() => index,
            None => return Err(Misfit::TooMany),
            Some(name) => {
                named = true;
                info.params
                    .iter()
                    .position(|p| matches!(p, Param::Option(n) if n == name))
                    .or_else(|| {
                        ARGUMENT_NAMES
                            .iter()
                            .find(|(w, n, _)| *w == info.name && n == name)
                            .map(|(_, _, i)| *i)
                    })
                    .ok_or(Misfit::UnknownName(index))?
            }
        };
        match slots.get_mut(slot) {
            Some(free @ None) => *free = Some(index),
            _ => return Err(Misfit::Twice(index)),
        }
    }
    for (slot, (param, given)) in info.params.iter().zip(&slots).enumerate() {
        if given.is_none() && matches!(param, Param::Value | Param::State | Param::Handler) {
            return Err(Misfit::Missing(slot));
        }
    }
    Ok(slots)
}

/// Puts a widget's arguments in the one fixed form: in place in the order of
/// the parameters, options by their names, handlers as bare names. Arguments
/// that do not fit are left as they are.
pub fn normalize(info: &WidgetInfo, args: &mut Vec<Arg>) {
    let Ok(slots) = bind(info, args) else {
        return;
    };
    let mut old: Vec<Option<Arg>> = core::mem::take(args).into_iter().map(Some).collect();
    for (param, slot) in info.params.iter().zip(slots) {
        let Some(mut arg) = slot.and_then(|i| old.get_mut(i)).and_then(Option::take) else {
            continue;
        };
        arg.name = match param {
            Param::Option(name) => Some(String::from(*name)),
            _ => None,
        };
        if matches!(param, Param::Handler | Param::OptionalHandler) {
            let bare = match &arg.value.kind {
                ExprKind::Text(t) if is_name(t) => Some(t.clone()),
                ExprKind::Call(name, inner) if inner.is_empty() => Some(name.clone()),
                _ => None,
            };
            if let Some(name) = bare {
                arg.value.kind = ExprKind::Name(name);
                arg.value.depth = 1;
            }
        }
        args.push(arg);
    }
}

/// Words that cannot name anything.
pub const RESERVED: &[&str] = &[
    "if", "elif", "else", "for", "in", "while", "break", "continue", "return", "pass", "and", "or",
    "not", "true", "false", "none", "True", "False", "None", "fn", "def", "function",
];

pub fn is_name(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !RESERVED.contains(&text)
}
