//! What the arguments and results of a tool look like, and the check of a
//! call against it.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::{self, Write};

use crate::{json, Value};

/// The kinds a small model can be asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// At most so many bytes.
    Text(usize),
    Int {
        min: i64,
        max: i64,
    },
    Number,
    Bool,
    /// One of these words.
    Choice(&'static [&'static str]),
    /// Only in results: any value.
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub name: &'static str,
    pub kind: Kind,
    pub required: bool,
    /// For the model: a few words.
    pub about: &'static str,
}

/// Which argument is wrong and what was expected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BadArgument {
    /// Empty if the arguments as a whole are wrong.
    pub field: String,
    pub problem: String,
}

impl fmt::Display for BadArgument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.field.is_empty() {
            true => f.write_str(&self.problem),
            false => write!(f, "{}: {}", self.field, self.problem),
        }
    }
}

fn bad(field: &str, problem: impl Into<String>) -> BadArgument {
    BadArgument {
        field: field.chars().take(40).collect(),
        problem: problem.into(),
    }
}

/// The arguments with every value in its field's kind, in the order of
/// `fields`. A text is accepted for a whole number, a number or a bool if it
/// spells one. A `null` counts as not given.
pub fn check(fields: &[Field], input: &Value) -> Result<Value, BadArgument> {
    let Value::Object(members) = input else {
        return Err(bad(
            "",
            "the arguments must be an object of names and values",
        ));
    };
    for (at, (name, _)) in members.iter().enumerate() {
        if !fields.iter().any(|f| f.name == name) {
            let known: Vec<&str> = fields.iter().map(|f| f.name).collect();
            let known = match known.is_empty() {
                true => "the tool takes none".to_string(),
                false => format!("the tool takes {}", known.join(", ")),
            };
            return Err(bad(name, format!("there is no such argument; {known}")));
        }
        if members.iter().take(at).any(|(n, _)| n == name) {
            return Err(bad(name, "it is given twice"));
        }
    }
    let mut out = Vec::new();
    for field in fields {
        match input.get(field.name) {
            Some(value) => {
                let value = convert(field.kind, value)
                    .ok_or_else(|| bad(field.name, expected(field.kind)))?;
                out.push((field.name.to_string(), value));
            }
            None if field.required => {
                let problem = format!("it is missing; {}", expected(field.kind));
                return Err(bad(field.name, problem));
            }
            None => {}
        }
    }
    Ok(Value::Object(out))
}

fn convert(kind: Kind, value: &Value) -> Option<Value> {
    let word = value.text().map(str::trim);
    match kind {
        Kind::Text(max) => value
            .text()
            .filter(|t| t.len() <= max)
            .map(|t| Value::Text(t.to_string())),
        Kind::Int { min, max } => {
            let n = match value {
                Value::Int(n) => i64::try_from(*n).ok()?,
                _ => word?.parse().ok()?,
            };
            (min..=max).contains(&n).then_some(Value::Int(n.into()))
        }
        Kind::Number => match value {
            Value::Int(n) => Some(Value::Int(*n)),
            Value::Float(n) if n.is_finite() => Some(Value::Float(*n)),
            _ => {
                let word = word?;
                match word.parse::<i64>() {
                    Ok(n) => Some(Value::Int(n.into())),
                    Err(_) => word
                        .parse::<f64>()
                        .ok()
                        .filter(|n| n.is_finite())
                        .map(Value::Float),
                }
            }
        },
        Kind::Bool => match value {
            Value::Bool(b) => Some(Value::Bool(*b)),
            _ => match word? {
                "true" => Some(Value::Bool(true)),
                "false" => Some(Value::Bool(false)),
                _ => None,
            },
        },
        Kind::Choice(words) => words
            .iter()
            .find(|w| Some(**w) == word)
            .map(|w| Value::Text((*w).to_string())),
        Kind::Any => Some(value.clone()),
    }
}

fn expected(kind: Kind) -> String {
    match kind {
        Kind::Text(max) => format!("expected a text of at most {max} bytes"),
        Kind::Int { min, max } => format!("expected a whole number from {min} to {max}"),
        Kind::Number => "expected a number".into(),
        Kind::Bool => "expected true or false".into(),
        Kind::Choice(words) => format!("expected one of {}", words.join(", ")),
        Kind::Any => "expected a value".into(),
    }
}

/// The fields as a JSON Schema object, for the OpenAI API. `maxLength` is the
/// limit in bytes; [`check`] is what enforces it.
pub fn to_json_schema(fields: &[Field]) -> String {
    let mut out = String::from("{\"type\":\"object\",\"properties\":{");
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json::quote(&mut out, field.name);
        out.push_str(":{");
        match field.kind {
            Kind::Text(max) => {
                let _ = write!(out, "\"type\":\"string\",\"maxLength\":{max},");
            }
            Kind::Int { min, max } => {
                out.push_str("\"type\":\"integer\",");
                if min != i64::MIN {
                    let _ = write!(out, "\"minimum\":{min},");
                }
                if max != i64::MAX {
                    let _ = write!(out, "\"maximum\":{max},");
                }
            }
            Kind::Number => out.push_str("\"type\":\"number\","),
            Kind::Bool => out.push_str("\"type\":\"boolean\","),
            Kind::Choice(words) => {
                out.push_str("\"type\":\"string\",\"enum\":[");
                for (i, word) in words.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json::quote(&mut out, word);
                }
                out.push_str("],");
            }
            Kind::Any => {}
        }
        out.push_str("\"description\":");
        json::quote(&mut out, field.about);
        out.push('}');
    }
    out.push_str("},\"required\":[");
    for (i, field) in fields.iter().filter(|f| f.required).enumerate() {
        if i > 0 {
            out.push(',');
        }
        json::quote(&mut out, field.name);
    }
    out.push_str("],\"additionalProperties\":false}");
    out
}
