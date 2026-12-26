//! A compiled app: what the compiler makes, the verifier checks and the
//! machine runs. The byte form is in `docs/self-evolution/BYTECODE.md`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::builtins::{Builtin, HostCall};
use crate::widgets::Widget;

/// Raised when an instruction, a table or the byte form changes meaning.
pub const BYTECODE_VERSION: u16 = 1;

/// Hard bounds of a program, whoever made it.
pub const MAX_SOURCE_BYTES: usize = 64 * 1024;
pub const MAX_PROGRAM_BYTES: usize = 256 * 1024;
pub const MAX_CONSTS: usize = 4096;
pub const MAX_FUNCTIONS: usize = 256;
pub const MAX_CODE: usize = 16 * 1024;
pub const MAX_STATES: usize = 128;
pub const MAX_LOCALS: usize = 128;
pub const MAX_STACK: usize = 256;

/// What an app asks to be allowed; `uses time, telemetry`. The platform
/// decides, and may allow less.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Use {
    Time = 0,
    Telemetry = 1,
    /// The app's state is kept when it is closed.
    Storage = 2,
    Ai = 3,
    Network = 4,
}

pub const USES: &[(&str, Use)] = &[
    ("time", Use::Time),
    ("telemetry", Use::Telemetry),
    ("storage", Use::Storage),
    ("ai", Use::Ai),
    ("network", Use::Network),
];

#[derive(Clone, Debug, PartialEq)]
pub enum Const {
    Int(i64),
    Float(f64),
    Text(String),
}

/// One instruction of a stack machine. `a b -> c` is the stack before and
/// after, its top on the right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// `-> c`: the constant.
    Const(u16),
    Int(i32),
    None,
    True,
    False,
    LoadLocal(u8),
    StoreLocal(u8),
    LoadState(u8),
    StoreState(u8),
    Pop,
    Dup,
    /// `a b -> c`. Adding joins two texts or two lists.
    Add,
    Sub,
    Mul,
    /// Always a fraction unless it comes out even; by zero is a trap.
    Div,
    Mod,
    Neg,
    Not,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// To an instruction of the same function.
    Jump(u16),
    /// `a ->`
    JumpIfFalse(u16),
    /// `a -> a` when it jumps, `a ->` when not: `and`, `or`.
    JumpIfFalseKeep(u16),
    JumpIfTrueKeep(u16),
    /// `a1 .. an -> list`
    List(u16),
    /// `k1 v1 .. kn vn -> map`
    Map(u16),
    /// `a i -> a[i]`
    Index,
    /// `a i v -> a'`: a copy of `a` with one item changed.
    SetIndex,
    /// `list -> iterator`: a list and a place in it, only for [`Op::Next`].
    Iterate,
    /// `it -> it item`, or `it ->` and the jump when nothing is left.
    Next(u16),
    /// `a1 .. an -> result` with n the function's parameters.
    Call(u16),
    Builtin(Builtin, u8),
    Host(HostCall, u8),
    /// `a ->`, to the caller.
    Return,
    /// `a1 .. an ->`, with n from [`crate::widgets::WIDGETS`]: adds a widget
    /// to the view. One that holds others stays open until [`Op::Close`].
    Widget(Widget),
    Close,
    /// `text ->`: in a test, presses the button with this label.
    Tap,
    /// `state value ->`: in a test, as if the user had entered it.
    Enter,
    /// `a ->`: a test fails here unless it is true.
    Expect,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: u8,
    /// Parameters included.
    pub locals: u8,
    /// The most the stack holds; the verifier computes it itself.
    pub stack: u16,
    pub code: Vec<Op>,
    /// The source line of each instruction.
    pub lines: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub name: String,
    pub function: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Test {
    pub name: String,
    pub function: u16,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Program {
    pub name: String,
    pub uses: Vec<Use>,
    pub states: Vec<String>,
    pub consts: Vec<Const>,
    pub functions: Vec<Function>,
    /// Sets every state; no parameters.
    pub init: u16,
    /// Adds the widgets; no parameters, may not change a state.
    pub view: u16,
    pub events: Vec<Event>,
    pub tests: Vec<Test>,
}
