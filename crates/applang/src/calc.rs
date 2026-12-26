//! Arithmetic written as text, `2+3*4`, without recursion.

use alloc::vec::Vec;

use crate::math::{self, Arith, Function, Num};

/// The longest text that is read.
const MAX_CALC: usize = 4096;

#[derive(Clone, Copy, PartialEq)]
enum Pending {
    Open,
    Binary(Arith),
    Power,
    Negate,
    Function(Function),
}

impl Pending {
    fn strength(self) -> u8 {
        match self {
            Pending::Open => 0,
            Pending::Binary(Arith::Add | Arith::Sub) => 1,
            Pending::Binary(_) => 2,
            Pending::Negate | Pending::Function(_) => 3,
            Pending::Power => 4,
        }
    }
}

/// Applies the operator on top to the values on top.
fn reduce(ops: &mut Vec<Pending>, values: &mut Vec<Num>) -> Option<()> {
    let op = ops.pop()?;
    let b = values.pop()?;
    let result = match op {
        Pending::Open => return None,
        Pending::Binary(op) => math::arith(op, values.pop()?, b),
        Pending::Power => math::power(values.pop()?, b),
        Pending::Negate => math::neg(b),
        Pending::Function(f) => math::apply(f, b.to_f64()),
    };
    values.push(result.ok()?);
    Some(())
}

/// A number is complete: the functions waiting for it run.
fn complete(ops: &mut Vec<Pending>, values: &mut Vec<Num>) -> Option<()> {
    while let Some(Pending::Function(_)) = ops.last() {
        reduce(ops, values)?;
    }
    Some(())
}

/// The value of `text`, or `None` if it has none.
pub fn calc(text: &str) -> Option<Num> {
    if text.len() > MAX_CALC {
        return None;
    }
    let mut values: Vec<Num> = Vec::new();
    let mut ops: Vec<Pending> = Vec::new();
    // Whether a number (or what starts one) comes next.
    let mut operand = true;
    // A named function was read and its parenthesis must follow.
    let mut needs_open = false;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let after = rest.get(c.len_utf8()..)?;
        if c.is_whitespace() {
            rest = after;
            continue;
        }
        if needs_open && c != '(' {
            return None;
        }
        needs_open = false;
        if operand {
            if c.is_ascii_digit() || c == '.' {
                let (number, after) = number(rest)?;
                values.push(number);
                complete(&mut ops, &mut values)?;
                operand = false;
                rest = after;
                continue;
            }
            match c {
                '(' => ops.push(Pending::Open),
                '-' | '−' => ops.push(Pending::Negate),
                '+' => {}
                '√' => ops.push(Pending::Function(Function::Sqrt)),
                _ if c.is_ascii_alphabetic() => {
                    let end = rest
                        .find(|c: char| !c.is_ascii_alphabetic())
                        .unwrap_or(rest.len());
                    let (word, after) = rest.split_at_checked(end)?;
                    rest = after;
                    if word == "pi" {
                        values.push(Num::Float(core::f64::consts::PI));
                        complete(&mut ops, &mut values)?;
                        operand = false;
                        continue;
                    }
                    ops.push(Pending::Function(match word {
                        "sqrt" => Function::Sqrt,
                        "sin" => Function::Sin,
                        "cos" => Function::Cos,
                        "tan" => Function::Tan,
                        "log" => Function::Log10,
                        "ln" => Function::Ln,
                        "exp" => Function::Exp,
                        _ => return None,
                    }));
                    needs_open = true;
                    continue;
                }
                'π' => {
                    values.push(Num::Float(core::f64::consts::PI));
                    complete(&mut ops, &mut values)?;
                    operand = false;
                }
                _ => return None,
            }
        } else {
            let op = match c {
                '+' => Pending::Binary(Arith::Add),
                '-' | '−' => Pending::Binary(Arith::Sub),
                '*' | '×' => Pending::Binary(Arith::Mul),
                '/' | '÷' => Pending::Binary(Arith::Div),
                '%' => Pending::Binary(Arith::Mod),
                '^' => Pending::Power,
                ')' => {
                    while *ops.last()? != Pending::Open {
                        reduce(&mut ops, &mut values)?;
                    }
                    ops.pop();
                    complete(&mut ops, &mut values)?;
                    rest = after;
                    continue;
                }
                _ => return None,
            };
            // Powers group from the right, the others from the left.
            let least = op.strength() + u8::from(op == Pending::Power);
            while ops.last().is_some_and(|top| top.strength() >= least) {
                reduce(&mut ops, &mut values)?;
            }
            ops.push(op);
            operand = true;
        }
        rest = after;
    }
    if operand || needs_open {
        return None;
    }
    while !ops.is_empty() {
        reduce(&mut ops, &mut values)?;
    }
    values.pop().filter(|_| values.is_empty())
}

/// A number at the start of `text`: digits, a point, an exponent.
fn number(text: &str) -> Option<(Num, &str)> {
    let bytes = text.as_bytes();
    let digits = |mut at: usize| {
        while bytes.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        at
    };
    let mut end = digits(0);
    let mut whole = true;
    if bytes.get(end) == Some(&b'.') {
        whole = false;
        end = digits(end + 1);
    }
    if matches!(bytes.get(end), Some(b'e' | b'E')) {
        let sign = usize::from(matches!(bytes.get(end + 1), Some(b'+' | b'-')));
        let after = digits(end + 1 + sign);
        if after > end + 1 + sign {
            whole = false;
            end = after;
        }
    }
    let (number, rest) = text.split_at_checked(end)?;
    let value = if whole {
        Num::Int(number.parse().ok()?)
    } else {
        math::finite(number.parse().ok()?).ok()?
    };
    Some((value, rest))
}
