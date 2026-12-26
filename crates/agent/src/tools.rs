//! The tools' common shape. Which tools there are is the platform's matter.

use alloc::string::String;

use crate::policy::Caps;
use crate::schema::Field;
use crate::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Changes nothing.
    Reads,
    /// Changes a draft or a note; nothing the user runs.
    Drafts,
    /// Changes what the user runs, and can be undone.
    Activates,
}

#[derive(Clone, Copy, Debug)]
pub struct ToolSpec {
    /// `group.action`.
    pub name: &'static str,
    /// For the model: one sentence.
    pub about: &'static str,
    pub input: &'static [Field],
    pub output: &'static [Field],
    pub needs: Caps,
    pub effect: Effect,
    /// The longest it may take; then it is cancelled.
    pub budget_ns: u64,
    /// Whether the same call gives the same result.
    pub repeatable: bool,
}

/// Why a call gave no result. The text goes to the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolError {
    UnknownTool,
    /// Which argument, and what is wrong with it.
    BadArgument(String),
    /// Not granted to this caller.
    Denied(Caps),
    /// This device or this build cannot.
    Unsupported(&'static str),
    NotFound(String),
    /// It ran and failed; for a compiler, its first diagnostic.
    Failed(String),
    TimedOut,
    Cancelled,
}

#[derive(Debug)]
pub enum Work {
    Done(Value),
    /// Ask again with [`Toolbox::poll`] in the next turn.
    Running,
}

/// The tools of a platform. A call arrives only after its name, arguments and
/// capabilities were checked. One call at a time; no method may block for
/// longer than a turn of the main loop.
pub trait Toolbox {
    fn specs(&self) -> &[ToolSpec];
    fn begin(&mut self, tool: &ToolSpec, input: &Value, now_ns: u64) -> Result<Work, ToolError>;
    /// Only after [`Work::Running`].
    fn poll(&mut self, now_ns: u64) -> Result<Work, ToolError>;
    /// Ends a running call; nothing half done may stay.
    fn cancel(&mut self);
}

/// Tools that need nothing of the platform.
pub mod basic {
    use alloc::format;
    use alloc::string::{String, ToString};
    use alloc::vec::Vec;

    use super::{Effect, ToolError, ToolSpec, Toolbox, Work};
    use crate::policy::Caps;
    use crate::schema::{Field, Kind};
    use crate::Value;

    /// Longest expression, in bytes.
    pub const MAX_EXPRESSION: usize = 256;
    /// Most brackets inside one another.
    pub const MAX_NESTING: usize = 32;

    const SPECS: &[ToolSpec] = &[ToolSpec {
        name: "calculator.evaluate",
        about: "Does arithmetic exactly: + - * / % ^ sqrt() and brackets.",
        input: &[Field {
            name: "expression",
            kind: Kind::Text(MAX_EXPRESSION),
            required: true,
            about: "e.g. (17+4)*3",
        }],
        output: &[Field {
            name: "value",
            kind: Kind::Number,
            required: true,
            about: "the result",
        }],
        needs: Caps::NONE,
        effect: Effect::Reads,
        budget_ns: 1_000_000_000,
        repeatable: true,
    }];

    /// `calculator.evaluate`.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Calculator;

    impl Toolbox for Calculator {
        fn specs(&self) -> &[ToolSpec] {
            SPECS
        }

        fn begin(&mut self, _: &ToolSpec, input: &Value, _: u64) -> Result<Work, ToolError> {
            let text = input
                .get("expression")
                .and_then(Value::text)
                .ok_or_else(|| ToolError::BadArgument("expression: missing".to_string()))?;
            let value = evaluate(text).map_err(ToolError::Failed)?;
            Ok(Work::Done(Value::Object(Vec::from([(
                String::from("value"),
                value,
            )]))))
        }

        fn poll(&mut self, _: u64) -> Result<Work, ToolError> {
            Err(ToolError::Cancelled)
        }

        fn cancel(&mut self) {}
    }

    #[derive(Clone, Copy)]
    enum Num {
        Int(i128),
        Float(f64),
    }

    impl Num {
        fn float(self) -> f64 {
            match self {
                Self::Int(n) => n as f64,
                Self::Float(n) => n,
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Op {
        Binary(u8),
        Negate,
        Root,
        Open,
    }

    impl Op {
        fn rank(self) -> u8 {
            match self {
                Self::Open | Self::Root => 0,
                Self::Binary(b'+' | b'-') => 1,
                Self::Binary(b'^') => 4,
                Self::Binary(_) => 2,
                Self::Negate => 3,
            }
        }
    }

    const TOO_BIG: &str = "the number is too big";

    /// The value of `text`: a whole number as long as it comes out whole,
    /// else a number with a fraction.
    pub fn evaluate(text: &str) -> Result<Value, String> {
        if text.len() > MAX_EXPRESSION {
            return Err("the expression is too long".into());
        }
        let b = text.as_bytes();
        let mut values: Vec<Num> = Vec::new();
        let mut ops: Vec<Op> = Vec::new();
        let mut open = 0usize;
        let mut operand = true;
        let mut at = 0;
        while let Some(&c) = b.get(at) {
            if c.is_ascii_whitespace() {
                at += 1;
                continue;
            }
            match (operand, c) {
                (true, b'0'..=b'9' | b'.') => {
                    let len = b
                        .iter()
                        .skip(at)
                        .take_while(|c| c.is_ascii_digit() || **c == b'.')
                        .count();
                    let word = text.get(at..at + len).unwrap_or("");
                    values.push(number(word)?);
                    at += len;
                    operand = false;
                    continue;
                }
                (true, b'-') => ops.push(Op::Negate),
                (true, b'+') => {}
                (true, b'(') => {
                    open += 1;
                    if open > MAX_NESTING {
                        return Err("too many brackets inside one another".into());
                    }
                    ops.push(Op::Open);
                }
                (true, b's') if text.get(at..).is_some_and(|t| t.starts_with("sqrt")) => {
                    at += 4;
                    if !text.get(at..).unwrap_or("").trim_start().starts_with('(') {
                        return Err("sqrt needs brackets".into());
                    }
                    ops.push(Op::Root);
                    continue;
                }
                (false, b'+' | b'-' | b'*' | b'/' | b'%' | b'^') => {
                    let op = Op::Binary(c);
                    while let Some(&top) = ops.last() {
                        let first =
                            top.rank() > op.rank() || (top.rank() == op.rank() && c != b'^');
                        if !first {
                            break;
                        }
                        ops.pop();
                        apply(top, &mut values)?;
                    }
                    ops.push(op);
                    operand = true;
                }
                (false, b')') => {
                    loop {
                        match ops.pop() {
                            Some(Op::Open) => break,
                            Some(op) => apply(op, &mut values)?,
                            None => return Err("a bracket was not opened".into()),
                        }
                    }
                    open = open.saturating_sub(1);
                    if let Some(Op::Root) = ops.last() {
                        ops.pop();
                        apply(Op::Root, &mut values)?;
                    }
                }
                _ => {
                    let found = text.get(at..).and_then(|t| t.chars().next());
                    return Err(format!(
                        "unexpected '{}' at byte {at}",
                        found.unwrap_or('?')
                    ));
                }
            }
            at += 1;
        }
        if operand {
            return Err("the expression ends too early".into());
        }
        while let Some(op) = ops.pop() {
            if matches!(op, Op::Open) {
                return Err("a bracket was not closed".into());
            }
            apply(op, &mut values)?;
        }
        match values.pop() {
            Some(Num::Int(n)) => Ok(Value::Int(n)),
            Some(Num::Float(n)) => Ok(Value::Float(n)),
            None => Err("there is nothing to compute".into()),
        }
    }

    fn number(word: &str) -> Result<Num, String> {
        let bad = || format!("'{word}' is not a number");
        if word.contains('.') {
            let n: f64 = word.parse().map_err(|_| bad())?;
            return finite(n);
        }
        word.parse().map(Num::Int).map_err(|_| TOO_BIG.into())
    }

    fn finite(n: f64) -> Result<Num, String> {
        match n.is_finite() {
            true => Ok(Num::Float(n)),
            false => Err(TOO_BIG.into()),
        }
    }

    fn apply(op: Op, values: &mut Vec<Num>) -> Result<(), String> {
        let short = || String::from("a value is missing");
        let last = values.pop().ok_or_else(short)?;
        let result = match op {
            Op::Open => return Err(short()),
            Op::Negate => match last {
                Num::Int(n) => Num::Int(n.checked_neg().ok_or(TOO_BIG)?),
                Num::Float(n) => Num::Float(-n),
            },
            Op::Root => root(last)?,
            Op::Binary(c) => binary(c, values.pop().ok_or_else(short)?, last)?,
        };
        values.push(result);
        Ok(())
    }

    fn binary(op: u8, a: Num, b: Num) -> Result<Num, String> {
        if matches!(op, b'/' | b'%') && b.float() == 0.0 {
            return Err("division by zero".into());
        }
        if let (Num::Int(a), Num::Int(b)) = (a, b) {
            let exact = match op {
                b'+' => Some(a.checked_add(b).ok_or(TOO_BIG)?),
                b'-' => Some(a.checked_sub(b).ok_or(TOO_BIG)?),
                b'*' => Some(a.checked_mul(b).ok_or(TOO_BIG)?),
                b'%' => {
                    // The sign of the divisor, as in the apps' language.
                    let r = a.wrapping_rem(b);
                    Some(if r != 0 && (r < 0) != (b < 0) {
                        r + b
                    } else {
                        r
                    })
                }
                b'/' if a.wrapping_rem(b) == 0 => Some(a.checked_div(b).ok_or(TOO_BIG)?),
                b'^' if b >= 0 => Some(match (a, u32::try_from(b)) {
                    (0 | 1, _) if b > 0 => a,
                    (-1, _) => 1 - 2 * (b & 1),
                    (_, Ok(e)) => a.checked_pow(e).ok_or(TOO_BIG)?,
                    (_, Err(_)) => return Err(TOO_BIG.into()),
                }),
                _ => None,
            };
            if let Some(n) = exact {
                return Ok(Num::Int(n));
            }
        }
        let (x, y) = (a.float(), b.float());
        match op {
            b'+' => finite(x + y),
            b'-' => finite(x - y),
            b'*' => finite(x * y),
            b'/' => finite(x / y),
            b'%' => {
                let r = x % y;
                finite(if r != 0.0 && (r < 0.0) != (y < 0.0) {
                    r + y
                } else {
                    r
                })
            }
            _ => power(x, b),
        }
    }

    fn power(x: f64, exponent: Num) -> Result<Num, String> {
        let y = exponent.float();
        if y == 0.5 {
            return root(Num::Float(x));
        }
        if y % 1.0 != 0.0 || y.abs() > 1e18 {
            return Err("only whole-number powers; for a root use sqrt".into());
        }
        let mut left = (y.abs()) as u64;
        let (mut base, mut out) = (x, 1.0f64);
        while left > 0 {
            if left & 1 == 1 {
                out *= base;
            }
            base *= base;
            left >>= 1;
        }
        finite(if y < 0.0 { 1.0 / out } else { out })
    }

    fn root(n: Num) -> Result<Num, String> {
        if n.float() < 0.0 {
            return Err("no square root of a negative number".into());
        }
        if let Num::Int(n) = n {
            if let Some(r) = n.checked_isqrt().filter(|r| r * r == n) {
                return Ok(Num::Int(r));
            }
        }
        let x = n.float();
        if x == 0.0 {
            return Ok(Num::Float(0.0));
        }
        // Newton's method from half the exponent; core has no square root.
        let mut r = f64::from_bits((x.to_bits() >> 1) + (1023u64 << 51));
        for _ in 0..8 {
            r = 0.5 * (r + x / r);
        }
        finite(r)
    }
}
