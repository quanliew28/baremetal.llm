//! JSON with limits on everything, for input from outside.

use alloc::string::String;
use alloc::vec::Vec;

/// Arrays and objects inside one another.
pub const MAX_DEPTH: usize = 16;
/// Values in one document, containers included.
pub const MAX_VALUES: usize = 4096;
/// Members of one object.
pub const MAX_MEMBERS: usize = 64;

#[derive(Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    /// A number without fraction or exponent.
    Int(i128),
    /// Any other; never infinite.
    Float(f64),
    Text(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

/// The text of a user is in it: only the kind is shown.
impl core::fmt::Debug for Value {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Null => "Null",
            Self::Bool(_) => "Bool",
            Self::Int(_) | Self::Float(_) => "Number",
            Self::Text(_) => "Text",
            Self::Array(_) => "Array",
            Self::Object(_) => "Object",
        })
    }
}

impl Value {
    /// A member of an object. A `null` counts as not there.
    pub fn get(&self, name: &str) -> Option<&Value> {
        match self {
            Self::Object(members) => members
                .iter()
                .find(|(n, v)| n == name && *v != Self::Null)
                .map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(t) => Some(t),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        match *self {
            Self::Int(n) => Some(n as f64),
            Self::Float(n) => Some(n),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonError {
    NotUtf8,
    Syntax,
    DuplicateName,
    /// Too deep, too many values or too many members.
    TooMuch,
}

/// One document and nothing after it. The caller caps the length.
pub fn parse(bytes: &[u8]) -> Result<Value, JsonError> {
    let text = core::str::from_utf8(bytes).map_err(|_| JsonError::NotUtf8)?;
    let mut p = Parser {
        rest: text,
        values: 0,
    };
    let value = p.value(0)?;
    p.space();
    match p.rest.is_empty() {
        true => Ok(value),
        false => Err(JsonError::Syntax),
    }
}

struct Parser<'a> {
    rest: &'a str,
    values: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn take(&mut self, c: char) -> bool {
        self.space();
        match self.rest.strip_prefix(c) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, JsonError> {
        self.values += 1;
        if self.values > MAX_VALUES {
            return Err(JsonError::TooMuch);
        }
        self.space();
        match self.rest.as_bytes().first() {
            Some(b'"') => self.string().map(Value::Text),
            Some(b'{') => self.object(depth + 1),
            Some(b'[') => self.array(depth + 1),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => self.word(),
        }
    }

    fn word(&mut self) -> Result<Value, JsonError> {
        for (word, value) in [
            ("true", Value::Bool(true)),
            ("false", Value::Bool(false)),
            ("null", Value::Null),
        ] {
            if let Some(rest) = self.rest.strip_prefix(word) {
                self.rest = rest;
                return Ok(value);
            }
        }
        Err(JsonError::Syntax)
    }

    fn object(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::TooMuch);
        }
        self.take('{');
        let mut out: Vec<(String, Value)> = Vec::new();
        if self.take('}') {
            return Ok(Value::Object(out));
        }
        loop {
            self.space();
            let name = self.string()?;
            if !self.take(':') {
                return Err(JsonError::Syntax);
            }
            if out.iter().any(|(n, _)| *n == name) {
                return Err(JsonError::DuplicateName);
            }
            if out.len() >= MAX_MEMBERS {
                return Err(JsonError::TooMuch);
            }
            let value = self.value(depth)?;
            out.try_reserve(1).map_err(|_| JsonError::TooMuch)?;
            out.push((name, value));
            if self.take('}') {
                return Ok(Value::Object(out));
            }
            if !self.take(',') {
                return Err(JsonError::Syntax);
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, JsonError> {
        if depth > MAX_DEPTH {
            return Err(JsonError::TooMuch);
        }
        self.take('[');
        let mut out = Vec::new();
        if self.take(']') {
            return Ok(Value::Array(out));
        }
        loop {
            let value = self.value(depth)?;
            out.try_reserve(1).map_err(|_| JsonError::TooMuch)?;
            out.push(value);
            if self.take(']') {
                return Ok(Value::Array(out));
            }
            if !self.take(',') {
                return Err(JsonError::Syntax);
            }
        }
    }

    fn digits(bytes: &[u8], mut at: usize) -> Result<usize, JsonError> {
        let start = at;
        while bytes.get(at).is_some_and(u8::is_ascii_digit) {
            at += 1;
        }
        match at > start {
            true => Ok(at),
            false => Err(JsonError::Syntax),
        }
    }

    fn number(&mut self) -> Result<Value, JsonError> {
        let b = self.rest.as_bytes();
        let start = usize::from(b[0] == b'-');
        let mut at = Self::digits(b, start)?;
        if b[start] == b'0' && at > start + 1 {
            return Err(JsonError::Syntax);
        }
        let mut whole = true;
        if b.get(at) == Some(&b'.') {
            at = Self::digits(b, at + 1)?;
            whole = false;
        }
        if matches!(b.get(at), Some(b'e' | b'E')) {
            let sign = usize::from(matches!(b.get(at + 1), Some(b'+' | b'-')));
            at = Self::digits(b, at + 1 + sign)?;
            whole = false;
        }
        let (number, rest) = self.rest.split_at(at);
        self.rest = rest;
        if whole {
            if let Ok(n) = number.parse() {
                return Ok(Value::Int(n));
            }
        }
        match number.parse::<f64>() {
            Ok(n) if n.is_finite() => Ok(Value::Float(n)),
            _ => Err(JsonError::Syntax),
        }
    }

    fn char(&mut self) -> Result<char, JsonError> {
        let mut chars = self.rest.chars();
        let c = chars.next().ok_or(JsonError::Syntax)?;
        self.rest = chars.as_str();
        Ok(c)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        if self.char()? != '"' {
            return Err(JsonError::Syntax);
        }
        let mut out = String::new();
        loop {
            let plain = self
                .rest
                .find(|c: char| c == '"' || c == '\\' || c < ' ')
                .ok_or(JsonError::Syntax)?;
            out.try_reserve(plain + 4).map_err(|_| JsonError::TooMuch)?;
            out.push_str(&self.rest[..plain]);
            self.rest = &self.rest[plain..];
            match self.char()? {
                '"' => return Ok(out),
                '\\' => out.push(self.escape()?),
                _ => return Err(JsonError::Syntax),
            }
        }
    }

    fn escape(&mut self) -> Result<char, JsonError> {
        Ok(match self.char()? {
            c @ ('"' | '\\' | '/') => c,
            'b' => '\u{8}',
            'f' => '\u{c}',
            'n' => '\n',
            'r' => '\r',
            't' => '\t',
            'u' => self.unicode()?,
            _ => return Err(JsonError::Syntax),
        })
    }

    fn hex(&mut self) -> Result<u32, JsonError> {
        let mut n = 0;
        for _ in 0..4 {
            n = n * 16 + self.char()?.to_digit(16).ok_or(JsonError::Syntax)?;
        }
        Ok(n)
    }

    /// After `\u`. A surrogate needs its other half; alone it is refused.
    fn unicode(&mut self) -> Result<char, JsonError> {
        let mut code = self.hex()?;
        if (0xd800..0xdc00).contains(&code) {
            self.rest = self.rest.strip_prefix("\\u").ok_or(JsonError::Syntax)?;
            let low = self.hex()?;
            if !(0xdc00..0xe000).contains(&low) {
                return Err(JsonError::Syntax);
            }
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        }
        char::from_u32(code).ok_or(JsonError::Syntax)
    }
}

/// `value`, compactly, onto `out`. What lies deeper than [`MAX_DEPTH`] and a
/// number that is not finite become `null`.
pub fn write(out: &mut String, value: &Value) {
    write_at(out, value, 0);
}

fn write_at(out: &mut String, value: &Value, depth: usize) {
    match value {
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(n) => {
            let _ = core::fmt::Write::write_fmt(out, format_args!("{n}"));
        }
        Value::Float(n) if n.is_finite() => {
            let _ = core::fmt::Write::write_fmt(out, format_args!("{n:?}"));
        }
        Value::Text(t) => quote(out, t),
        Value::Array(items) if depth < MAX_DEPTH => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_at(out, item, depth + 1);
            }
            out.push(']');
        }
        Value::Object(members) if depth < MAX_DEPTH => {
            out.push('{');
            for (i, (name, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                quote(out, name);
                out.push(':');
                write_at(out, item, depth + 1);
            }
            out.push('}');
        }
        _ => out.push_str("null"),
    }
}

/// `text` with its quotes, onto `out`.
pub fn quote(out: &mut String, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < ' ' => {
                out.push_str("\\u00");
                out.push(char::from(HEX[c as usize >> 4]));
                out.push(char::from(HEX[c as usize & 15]));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
