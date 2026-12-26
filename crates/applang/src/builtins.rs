//! The functions an app may call. One table for the checker, the compiler and
//! the virtual machine: a name that is not here does not exist.

use crate::program::Use;

/// Computed by the machine itself, from its arguments only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Builtin {
    /// Any value as text; a whole number without a fraction.
    Str = 0,
    /// Text to a number; `none` if it is not one.
    Num = 1,
    Len = 2,
    /// A list with a value more at its end.
    Append = 3,
    /// A list without the item at a place, or a map without a key.
    Remove = 4,
    Keys = 5,
    Has = 6,
    /// The value of arithmetic in text, `"2+3*4"`; `"error"` if it has none.
    Calc = 7,
    Abs = 8,
    Min = 9,
    Max = 10,
    Round = 11,
    Floor = 12,
    Sqrt = 13,
    Pow = 14,
    Sin = 15,
    Cos = 16,
    Tan = 17,
    Log = 18,
    Exp = 19,
    Upper = 20,
    Lower = 21,
    Split = 22,
    Join = 23,
    Replace = 24,
    Slice = 25,
    Sum = 26,
    Sort = 27,
    /// The numbers from 0 to below n, or from a to below b.
    Range = 28,
    Pi = 29,
}

/// Asked of the platform, which may refuse. Each needs its [`Use`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HostCall {
    /// Seconds since the device started, with a fraction.
    Now = 0,
    Temperature = 1,
    Battery = 2,
    MemoryUsed = 3,
    MemoryTotal = 4,
    /// Asks the model; the reply comes as the event `answer`.
    Ask = 5,
    /// Asks for a page; its text comes as the event `fetched`.
    Fetch = 6,
}

/// Name, function, fewest and most arguments.
pub const BUILTINS: &[(&str, Builtin, u8, u8)] = &[
    ("str", Builtin::Str, 1, 1),
    ("num", Builtin::Num, 1, 1),
    ("len", Builtin::Len, 1, 1),
    ("append", Builtin::Append, 2, 2),
    ("remove", Builtin::Remove, 2, 2),
    ("keys", Builtin::Keys, 1, 1),
    ("has", Builtin::Has, 2, 2),
    ("calc", Builtin::Calc, 1, 1),
    ("abs", Builtin::Abs, 1, 1),
    ("min", Builtin::Min, 2, 2),
    ("max", Builtin::Max, 2, 2),
    ("round", Builtin::Round, 1, 2),
    ("floor", Builtin::Floor, 1, 1),
    ("sqrt", Builtin::Sqrt, 1, 1),
    ("pow", Builtin::Pow, 2, 2),
    ("sin", Builtin::Sin, 1, 1),
    ("cos", Builtin::Cos, 1, 1),
    ("tan", Builtin::Tan, 1, 1),
    ("log", Builtin::Log, 1, 1),
    ("exp", Builtin::Exp, 1, 1),
    ("upper", Builtin::Upper, 1, 1),
    ("lower", Builtin::Lower, 1, 1),
    ("split", Builtin::Split, 1, 2),
    ("join", Builtin::Join, 1, 2),
    ("replace", Builtin::Replace, 3, 3),
    ("slice", Builtin::Slice, 2, 3),
    ("sum", Builtin::Sum, 1, 1),
    ("sort", Builtin::Sort, 1, 1),
    ("range", Builtin::Range, 1, 2),
    ("pi", Builtin::Pi, 0, 0),
];

/// Name, call, number of arguments, what the app must declare.
pub const HOST_CALLS: &[(&str, HostCall, u8, Use)] = &[
    ("now", HostCall::Now, 0, Use::Time),
    ("temperature", HostCall::Temperature, 0, Use::Telemetry),
    ("battery", HostCall::Battery, 0, Use::Telemetry),
    ("memory_used", HostCall::MemoryUsed, 0, Use::Telemetry),
    ("memory_total", HostCall::MemoryTotal, 0, Use::Telemetry),
    ("ask", HostCall::Ask, 1, Use::Ai),
    ("fetch", HostCall::Fetch, 1, Use::Network),
];
