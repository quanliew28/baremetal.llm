//! What an app computes with.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Copies share their contents; changing one changes a copy of its own.
/// `==` follows every way through shared lists and maps and has no bound:
/// for values an app made, use [`Value::eq_within`].
/// The machine counts what they hold against the app's memory, and never
/// makes a list or map nested deeper than [`MAX_NESTING`].
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Value {
    #[default]
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(Rc<str>),
    List(Rc<Vec<Value>>),
    /// In the order added.
    Map(Rc<Vec<(Rc<str>, Value)>>),
}

/// Lists and maps inside one another.
pub const MAX_NESTING: usize = 32;

impl Value {
    pub fn text(text: &str) -> Self {
        Self::Text(Rc::from(text))
    }
    pub fn list(items: Vec<Value>) -> Self {
        Self::List(Rc::new(items))
    }
    pub fn is_true(&self) -> bool {
        match self {
            Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Float(n) => *n != 0.0,
            Self::Text(t) => !t.is_empty(),
            Self::List(l) => !l.is_empty(),
            Self::Map(m) => !m.is_empty(),
        }
    }
    /// As `str(...)` shows it, at most `limit` bytes.
    pub fn show(&self, limit: usize) -> String {
        write(self, limit).0
    }

    /// As `==`, in at most about `budget` steps, which it takes from;
    /// `None` when they are used up. A list or map that both share is equal
    /// without being looked into.
    pub fn eq_within(&self, other: &Value, budget: &mut u64) -> Option<bool> {
        walk_equal(self, other, budget, true)
    }

    /// The word for the kind of value, as messages use it.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Bool(_) => "true/false",
            Self::Int(_) | Self::Float(_) => "number",
            Self::Text(_) => "text",
            Self::List(_) => "list",
            Self::Map(_) => "map",
        }
    }

    /// Where the shared contents are, to tell one from another.
    pub(crate) fn address(&self) -> Option<usize> {
        match self {
            Self::Text(t) => Some(Rc::as_ptr(t).cast::<u8>() as usize),
            Self::List(l) => Some(Rc::as_ptr(l) as usize),
            Self::Map(m) => Some(Rc::as_ptr(m) as usize),
            _ => None,
        }
    }

    /// How many share the contents.
    pub(crate) fn holders(&self) -> usize {
        match self {
            Self::Text(t) => Rc::strong_count(t),
            Self::List(l) => Rc::strong_count(l),
            Self::Map(m) => Rc::strong_count(m),
            _ => 0,
        }
    }

    pub(crate) fn child(&self, at: usize) -> Option<&Value> {
        match self {
            Self::List(l) => l.get(at),
            Self::Map(m) => m.get(at).map(|(_, v)| v),
            _ => None,
        }
    }
}

/// How `value` shows, and whether that is all of it.
pub(crate) fn write(value: &Value, limit: usize) -> (String, bool) {
    /// A list or map being shown, and how many of its items are.
    enum Open<'a> {
        List(&'a [Value], usize),
        Map(&'a [(Rc<str>, Value)], usize),
    }
    // A text on its own is shown as it is, inside a list or map in quotes.
    if let Value::Text(t) = value {
        let mut out = String::new();
        let complete = push(&mut out, t, limit);
        return (out, complete);
    }
    let mut out = String::new();
    let mut open = Vec::new();
    let mut next = Some(value);
    // Each round but the one that picks a first item adds to `out`, so the
    // work is bounded by `limit`.
    loop {
        let fits = match next.take() {
            Some(Value::None) => push(&mut out, "none", limit),
            Some(Value::Bool(b)) => push(&mut out, if *b { "true" } else { "false" }, limit),
            Some(Value::Int(n)) => push(&mut out, whole(*n, &mut [0; 20]), limit),
            Some(Value::Float(n)) => push(&mut out, &float(*n), limit),
            Some(Value::Text(t)) => quoted(&mut out, t, limit),
            Some(Value::List(list)) => {
                open.push(Open::List(list, 0));
                push(&mut out, "[", limit)
            }
            Some(Value::Map(map)) => {
                open.push(Open::Map(map, 0));
                push(&mut out, "{", limit)
            }
            None => match open.last_mut() {
                None => return (out, true),
                Some(Open::List(list, at)) => match list.get(*at) {
                    Some(item) => {
                        next = Some(item);
                        *at += 1;
                        *at == 1 || push(&mut out, ", ", limit)
                    }
                    None => {
                        open.pop();
                        push(&mut out, "]", limit)
                    }
                },
                Some(Open::Map(map, at)) => match map.get(*at) {
                    Some((key, item)) => {
                        next = Some(item);
                        *at += 1;
                        (*at == 1 || push(&mut out, ", ", limit))
                            && quoted(&mut out, key, limit)
                            && push(&mut out, ": ", limit)
                    }
                    None => {
                        open.pop();
                        push(&mut out, "}", limit)
                    }
                },
            },
        };
        if !fits {
            return (out, false);
        }
    }
}

/// `n` in digits, without the cost of the general formatting.
fn whole(n: i64, room: &mut [u8; 20]) -> &str {
    let mut rest = n.unsigned_abs();
    let mut at = room.len();
    let mut put = |byte| {
        at = at.saturating_sub(1);
        if let Some(place) = room.get_mut(at) {
            *place = byte;
        }
    };
    loop {
        put(b'0' + (rest % 10) as u8);
        rest /= 10;
        if rest == 0 {
            break;
        }
    }
    if n < 0 {
        put(b'-');
    }
    core::str::from_utf8(room.get(at..).unwrap_or(&[])).unwrap_or("")
}

/// Adds what fits of `text`; `false` if not all of it did.
fn push(out: &mut String, text: &str, limit: usize) -> bool {
    let room = limit.saturating_sub(out.len());
    let mut end = text.len().min(room);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let part = text.get(..end).unwrap_or("");
    if out.try_reserve(part.len()).is_err() {
        return false;
    }
    out.push_str(part);
    end == text.len()
}

fn quoted(out: &mut String, text: &str, limit: usize) -> bool {
    if !push(out, "\"", limit) {
        return false;
    }
    let mut rest = text;
    while !rest.is_empty() {
        let end = rest.find(['"', '\\', '\n', '\t']).unwrap_or(rest.len());
        let (plain, special) = rest.split_at_checked(end).unwrap_or((rest, ""));
        if !push(out, plain, limit) {
            return false;
        }
        let mut chars = special.chars();
        if let Some(c) = chars.next() {
            let escape = match c {
                '"' => "\\\"",
                '\\' => "\\\\",
                '\n' => "\\n",
                _ => "\\t",
            };
            if !push(out, escape, limit) {
                return false;
            }
        }
        rest = chars.as_str();
    }
    push(out, "\"", limit)
}

/// A fraction as people write it: 12 digits that count, no zeros at the end.
pub(crate) fn float(value: f64) -> String {
    if value == 0.0 {
        return String::from("0");
    }
    if !value.is_finite() {
        return String::from("error");
    }
    let long = format!("{value:.11e}");
    let (mantissa, exponent) = long.split_once('e').unwrap_or((&long, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let digits = digits.trim_end_matches('0');
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-7..15).contains(&exponent) {
        for (i, d) in digits.chars().enumerate() {
            if i == 1 {
                out.push('.');
            }
            out.push(d);
        }
        out.push_str(&format!("e{exponent}"));
    } else if exponent < 0 {
        out.push_str("0.");
        for _ in 1..-exponent {
            out.push('0');
        }
        out.push_str(digits);
    } else {
        let whole = exponent as usize + 1;
        for (i, d) in digits.chars().enumerate() {
            if i == whole {
                out.push('.');
            }
            out.push(d);
        }
        for _ in digits.len()..whole {
            out.push('0');
        }
    }
    out
}

/// Whole numbers and fractions by what they are worth.
fn compare_mixed(a: i64, b: f64) -> Ordering {
    // 2^63: every whole number is below it.
    const END: f64 = -(i64::MIN as f64);
    if b >= END {
        return Ordering::Less;
    }
    if b < -END {
        return Ordering::Greater;
    }
    let whole = b as i64;
    a.cmp(&whole).then_with(|| {
        0.0f64
            .partial_cmp(&(b - whole as f64))
            .unwrap_or(Ordering::Equal)
    })
}

/// The order of two numbers or two texts; `None` for other pairs.
pub(crate) fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
        (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
        (Value::Int(a), Value::Float(b)) => Some(compare_mixed(*a, *b)),
        (Value::Float(a), Value::Int(b)) => Some(compare_mixed(*b, *a).reverse()),
        (Value::Text(a), Value::Text(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

/// Whether two values are equal: numbers by worth, maps whatever the order of
/// their keys. Takes from `budget`; `None` when it is used up.
pub(crate) fn equals(a: &Value, b: &Value, budget: &mut u64) -> Option<bool> {
    walk_equal(a, b, budget, false)
}

/// The fuel of comparing `bytes` of the keys of a map of `keys`, as often as
/// finding or placing one among them takes.
pub(crate) fn key_cost(bytes: usize, keys: usize) -> u64 {
    let rounds = u64::from(usize::BITS - keys.leading_zeros());
    (bytes as u64).saturating_mul(rounds) / 128
}

type Entries = [(Rc<str>, Value)];

/// Two lists or maps being compared, and how far.
enum Pairs<'a> {
    List(&'a [Value], &'a [Value], usize),
    InOrder(&'a Entries, &'a Entries, usize),
    ByKey(&'a Entries, BTreeMap<&'a str, &'a Value>, usize),
}

/// [`equals`], or if `exact` what `==` says.
fn walk_equal(a: &Value, b: &Value, budget: &mut u64, exact: bool) -> Option<bool> {
    let take = |budget: &mut u64, units: u64| {
        *budget = budget.checked_sub(units)?;
        Some(())
    };
    let mut open: Vec<Pairs<'_>> = Vec::new();
    let mut next = Some((a, b));
    loop {
        let Some((a, b)) = next.take() else {
            let Some(top) = open.last_mut() else {
                return Some(true);
            };
            match top {
                Pairs::List(a, b, at) => {
                    next = a.get(*at).zip(b.get(*at));
                    *at += 1;
                }
                Pairs::InOrder(a, b, at) => {
                    if let Some(((key, a), (other, b))) = a.get(*at).zip(b.get(*at)) {
                        take(budget, key.len() as u64 / 64)?;
                        if key != other {
                            return Some(false);
                        }
                        next = Some((a, b));
                    }
                    *at += 1;
                }
                Pairs::ByKey(a, keys, at) => {
                    if let Some((key, value)) = a.get(*at) {
                        take(budget, key_cost(key.len(), a.len()))?;
                        let Some(&other) = keys.get(&**key) else {
                            return Some(false);
                        };
                        next = Some((value, other));
                    }
                    *at += 1;
                }
            }
            if next.is_none() {
                open.pop();
            }
            continue;
        };
        take(budget, 1)?;
        let same = match (a, b) {
            (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Text(a), Value::Text(b)) => {
                if a.len() != b.len() {
                    false
                } else {
                    take(budget, a.len() as u64 / 64)?;
                    a == b
                }
            }
            (Value::List(a), Value::List(b)) => {
                if Rc::ptr_eq(a, b) {
                    true
                } else if a.len() != b.len() {
                    false
                } else {
                    open.push(Pairs::List(a, b, 0));
                    true
                }
            }
            (Value::Map(a), Value::Map(b)) => {
                if Rc::ptr_eq(a, b) {
                    true
                } else if a.len() != b.len() {
                    false
                } else if exact {
                    open.push(Pairs::InOrder(a, b, 0));
                    true
                } else {
                    take(budget, a.len() as u64)?;
                    let bytes = b.iter().map(|(k, _)| k.len()).sum();
                    take(budget, key_cost(bytes, b.len()))?;
                    let keys = b.iter().map(|(k, v)| (&**k, v)).collect();
                    open.push(Pairs::ByKey(a, keys, 0));
                    true
                }
            }
            _ => !exact && compare(a, b) == Some(Ordering::Equal),
        };
        if !same {
            return Some(false);
        }
    }
}

/// How deep lists and maps are nested in `value`: 0 for one that is neither.
/// `None` if deeper than `most`. Each shared part is looked at once; `seen`
/// counts the items looked at.
pub(crate) fn nesting(value: &Value, most: usize, seen: &mut u64) -> Option<usize> {
    if !matches!(value, Value::List(_) | Value::Map(_)) {
        return Some(0);
    }
    if most == 0 {
        return None;
    }
    let mut known: BTreeMap<usize, usize> = BTreeMap::new();
    // The value, the next child, and the deepest child so far.
    let mut path: Vec<(&Value, usize, usize)> = Vec::new();
    path.push((value, 0, 0));
    loop {
        let (value, at, deepest) = path.last_mut()?;
        if let Some(child) = value.child(*at) {
            *at += 1;
            *seen += 1;
            if !matches!(child, Value::List(_) | Value::Map(_)) {
                continue;
            }
            match child.address().and_then(|a| known.get(&a)) {
                Some(&height) => *deepest = (*deepest).max(height),
                None if path.len() >= most => return None,
                None => path.push((child, 0, 0)),
            }
            if path.len() + path.last().map_or(0, |p| p.2) > most {
                return None;
            }
        } else {
            let height = *deepest + 1;
            if let Some(address) = value.address() {
                known.insert(address, height);
            }
            path.pop();
            match path.last_mut() {
                Some(parent) => parent.2 = parent.2.max(height),
                None => return (height <= most).then_some(height),
            }
        }
    }
}

/// Drops a value of any depth without deep recursion.
pub(crate) fn dismantle(value: Value) {
    let mut rest = Vec::new();
    rest.push(value);
    while let Some(value) = rest.pop() {
        match value {
            Value::List(list) => {
                if let Ok(items) = Rc::try_unwrap(list) {
                    rest.extend(items);
                }
            }
            Value::Map(map) => {
                if let Ok(entries) = Rc::try_unwrap(map) {
                    rest.extend(entries.into_iter().map(|(_, v)| v));
                }
            }
            _ => {}
        }
    }
}
