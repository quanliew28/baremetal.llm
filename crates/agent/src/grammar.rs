//! Which texts a reply may be, followed byte by byte while it is written.
//!
//! The engine asks [`Grammar::allows`] about the likeliest tokens in turn and
//! takes the first that is allowed.
//!
//! A grammar is compiled to an automaton that is always in exactly one place:
//! alternatives that begin alike are merged while it is built, and what cannot
//! be merged is refused then. Following it needs no memory of its own.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::call::{is_name, MAX_CALLS, MAX_PARAMS, MAX_REPLY};
use crate::schema::{Field, Kind};
use crate::tools::ToolSpec;
use crate::{json, Value};

/// The longest reply a grammar allows unless [`Grammar::limit`] says other.
pub const DEFAULT_MAX: usize = 8 * 1024;
/// Places in one grammar.
const MAX_NODES: usize = 64 * 1024;
/// Rules inside one another.
pub const MAX_RULE_DEPTH: usize = 16;
/// How far two alternatives may run alike.
const MAX_ALIKE: usize = 512;
/// Rules compiled, repeats counted each time.
const MAX_WORK: usize = 32 * 1024;
/// Repeats of anything longer than one byte of a class.
const MAX_UNROLL: usize = 1024;

/// Why a grammar was not built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Too many places, too deep or too long a common beginning.
    TooComplex,
    /// Two alternatives cannot be told apart byte by byte: one of them begins
    /// with open text, a number or a long repeat where the other also goes on.
    Ambiguous,
    /// No reply fits, or none within the length limit.
    Impossible,
    /// A name of a tool or field that cannot be written, or twice the same.
    BadName,
}

/// A set of ASCII bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteSet([u64; 4]);

impl ByteSet {
    /// The bytes of `text` that are ASCII.
    pub fn of(text: &str) -> Self {
        text.bytes()
            .filter(u8::is_ascii)
            .fold(Self::default(), |s, b| s.with(b))
    }
    /// `first..=last`, ASCII only.
    pub fn range(first: u8, last: u8) -> Self {
        (first..=last.min(127)).fold(Self::default(), Self::with)
    }
    pub fn or(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] | other.0[i]))
    }
    fn with(mut self, b: u8) -> Self {
        self.0[usize::from(b >> 6)] |= 1 << (b & 63);
        self
    }
    fn has(&self, b: u8) -> bool {
        self.0[usize::from(b >> 6)] & (1 << (b & 63)) != 0
    }
    fn and(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] & other.0[i]))
    }
    fn minus(self, other: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] & !other.0[i]))
    }
    fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
    /// Any byte, also of a longer character; only for literals.
    fn one(b: u8) -> Self {
        Self::default().with(b)
    }
}

/// The parts a grammar of one's own is made of.
#[derive(Clone, Debug)]
pub enum Rule {
    /// Exactly this text.
    Literal(String),
    /// One byte of the set.
    Class(ByteSet),
    Sequence(Vec<Rule>),
    /// One of these.
    Alternative(Vec<Rule>),
    Optional(Box<Rule>),
    /// At least `min`, at most `max` times.
    Repeat {
        rule: Box<Rule>,
        min: usize,
        max: usize,
    },
    /// Text of at most `max` bytes that does not contain `end`, then `end`.
    Until {
        end: String,
        max: usize,
    },
}

impl Rule {
    pub fn literal(text: &str) -> Self {
        Self::Literal(text.to_string())
    }
    pub fn optional(rule: Rule) -> Self {
        Self::Optional(Box::new(rule))
    }
    pub fn repeat(rule: Rule, min: usize, max: usize) -> Self {
        Self::Repeat {
            rule: Box::new(rule),
            min,
            max,
        }
    }
    pub fn until(end: &str, max: usize) -> Self {
        Self::Until {
            end: end.to_string(),
            max,
        }
    }
}

type Id = u32;

#[derive(Clone, Debug, PartialEq)]
enum Node {
    /// One byte picks the way on. `end`: the reply may end here.
    Step {
        edges: Vec<(ByteSet, Id)>,
        end: bool,
    },
    /// Free text up to and with `lit`. `seen`: bytes of `lit` that count as
    /// already there.
    Until {
        lit: Arc<[u8]>,
        fail: Arc<[u32]>,
        max: u32,
        seen: u32,
        next: Id,
    },
    /// The inside of a JSON text and its closing quote.
    Quoted { max: u32, next: Id },
    /// A whole number in a range, perhaps after one space.
    Int {
        min: i64,
        max: i64,
        space: bool,
        next: Id,
    },
    /// Many bytes of a set that none of `next` begins with.
    Run {
        set: ByteSet,
        min: u32,
        max: u32,
        next: Id,
    },
    /// Behind a call: the reply ends, or another call follows.
    Again,
    /// An answer, which becomes a call with `<tool_call>`.
    Answer { call: Id },
}

/// Which part of a UTF-8 character is still to come.
#[derive(Clone, Copy, Debug, Default)]
struct Utf8 {
    need: u8,
    low: u8,
    high: u8,
}

impl Utf8 {
    fn step(&mut self, b: u8) -> bool {
        if self.need > 0 {
            if !(self.low..=self.high).contains(&b) {
                return false;
            }
            *self = Self {
                need: self.need - 1,
                low: 0x80,
                high: 0xbf,
            };
            return true;
        }
        let (need, low, high) = match b {
            0x00..=0x7f => (0, 0x80, 0xbf),
            0xc2..=0xdf => (1, 0x80, 0xbf),
            0xe0 => (2, 0xa0, 0xbf),
            0xe1..=0xec | 0xee..=0xef => (2, 0x80, 0xbf),
            0xed => (2, 0x80, 0x9f),
            0xf0 => (3, 0x90, 0xbf),
            0xf1..=0xf3 => (3, 0x80, 0xbf),
            0xf4 => (3, 0x80, 0x8f),
            _ => return false,
        };
        *self = Self { need, low, high };
        true
    }
}

/// How an answer has begun, as far as it decides whether it reads as a call.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Lead {
    /// Only white space.
    #[default]
    Blank,
    /// This many bytes of "```json".
    Fence(u8),
    /// White space after a fence.
    Fenced,
    /// This many bytes of "<function=".
    Function(u8),
    /// This many bytes of "<think>".
    Think(u8),
    /// After an opening brace; then this many bytes of a key that would make
    /// the object a call.
    Object,
    Key(&'static [u8], u8),
    Prose,
}

/// Where the reply stands. Small and copied to try bytes out.
#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    node: Id,
    /// Bytes of the whole reply.
    len: u32,
    /// Bytes or digits in this node.
    count: u32,
    /// How much of an end tag is matched; of `<tool_call>` in an answer.
    matched: u32,
    utf8: Utf8,
    /// After `\` in a JSON text.
    escape: bool,
    negative: bool,
    spaced: bool,
    /// Calls written whole.
    calls: u8,
    magnitude: u64,
    lead: Lead,
    think: u8,
    thought: bool,
    /// The reply began with `<think>`.
    thinking: bool,
}

#[derive(Debug)]
struct Table {
    nodes: Vec<Node>,
    /// The fewest bytes from the start of each node to an end.
    distance: Vec<u32>,
    /// Where a further call begins.
    again: Id,
}

const FAR: u32 = u32::MAX;
const OPEN: &[u8] = b"<tool_call>";
const THINK: &[u8] = b"<think>";
const THINK_END: &[u8] = b"</think>";
const FUNCTION: &[u8] = b"<function=";

/// A grammar and how far the reply has come in it. The default allows
/// everything.
#[derive(Clone, Debug, Default)]
pub struct Grammar {
    table: Option<Arc<Table>>,
    at: Cursor,
    max: u32,
}

impl Grammar {
    /// Whether the reply may go on with `bytes`. Changes nothing.
    pub fn allows(&self, bytes: &[u8]) -> bool {
        self.after(bytes).is_some()
    }
    /// The reply went on with `bytes`, which were allowed. Others are ignored.
    pub fn accept(&mut self, bytes: &[u8]) {
        if let Some(at) = self.after(bytes) {
            self.at = at;
        }
    }
    /// Whether the reply may be complete here.
    pub fn may_end(&self) -> bool {
        match &self.table {
            Some(table) => table.may_end(&self.at),
            None => true,
        }
    }
    /// Whether nothing can follow.
    pub fn must_end(&self) -> bool {
        self.table.is_some() && (0..=u8::MAX).all(|b| !self.allows(&[b]))
    }

    /// The same grammar with replies of at most `max` bytes. Near the limit
    /// only what brings the reply to an end is allowed.
    pub fn limit(mut self, max: usize) -> Result<Self, Refused> {
        let max = u32::try_from(max.min(MAX_REPLY)).unwrap_or(FAR - 1);
        if let Some(table) = &self.table {
            if self.at.len.saturating_add(table.distance(&self.at)) > max {
                return Err(Refused::Impossible);
            }
        }
        self.max = max;
        Ok(self)
    }

    fn after(&self, bytes: &[u8]) -> Option<Cursor> {
        let mut at = self.at;
        let Some(table) = &self.table else {
            return Some(at);
        };
        for &b in bytes {
            if at.len >= self.max || !table.step(&mut at, b) {
                return None;
            }
            at.len += 1;
            if at.len.saturating_add(table.distance(&at)) > self.max {
                return None;
            }
        }
        Some(at)
    }

    /// Exactly one of these texts.
    pub fn choice(words: &[&str]) -> Result<Self, Refused> {
        let mut b = Builder::default();
        let end = b.end()?;
        let mut start = None;
        for word in words {
            let one = b.literal(word.as_bytes(), end)?;
            start = Some(match start {
                Some(other) => b.merge(other, one)?,
                None => one,
            });
        }
        let start = start.ok_or(Refused::Impossible)?;
        b.finish(start, DEFAULT_MAX)
    }

    /// Calls of exactly these tools in the XML form, up to [`MAX_CALLS`], with
    /// each value fitting its field and the parameters in the fields' order.
    /// With `allow_answer` the reply may instead be an answer, or an answer
    /// that goes over into calls.
    pub fn call(tools: &[ToolSpec], allow_answer: bool) -> Result<Self, Refused> {
        for (i, tool) in tools.iter().enumerate() {
            if !is_name(tool.name) || tools.iter().take(i).any(|t| t.name == tool.name) {
                return Err(Refused::BadName);
            }
            check_names(tool.input)?;
        }
        let mut b = Builder::default();
        if tools.is_empty() {
            if !allow_answer {
                return Err(Refused::Impossible);
            }
            // No tool to call: `<tool_call>` leads nowhere.
            let nowhere = b.push(Node::Step {
                edges: Vec::new(),
                end: false,
            })?;
            let start = b.push(Node::Answer { call: nowhere })?;
            return b.finish(start, DEFAULT_MAX);
        }
        let after = b.push(Node::Again)?;
        let mut body = None;
        for tool in tools {
            let one = b.tool(tool, after)?;
            body = Some(match body {
                Some(other) => b.merge(other, one)?,
                None => one,
            });
        }
        let body = body.ok_or(Refused::Impossible)?;
        let body = b.literal(b"\n<function=", body)?;
        b.again = b.literal(b"\n<tool_call>", body)?;
        let start = match allow_answer {
            true => b.push(Node::Answer { call: body })?,
            false => b.literal(OPEN, body)?,
        };
        b.finish(start, DEFAULT_MAX)
    }

    /// One JSON object with these fields in order; those not required may be
    /// left out. A space may follow each `:` and `,`.
    pub fn json(fields: &[Field]) -> Result<Self, Refused> {
        check_names(fields)?;
        let mut b = Builder::default();
        let end = b.end()?;
        let close = b.literal(b"}", end)?;
        // What follows field `i` and on, when nothing or something is written.
        let mut first = close;
        let mut later = close;
        for field in fields.iter().rev() {
            let mut key = String::new();
            json::quote(&mut key, field.name);
            key.push(':');
            let value = b.json_value(field.kind, later)?;
            let member = b.literal(key.as_bytes(), value)?;
            let spaced = b.literal(b" ", member)?;
            let either = b.merge(spaced, member)?;
            let with_comma = b.literal(b",", either)?;
            (first, later) = match field.required {
                true => (member, with_comma),
                false => (b.merge(member, first)?, b.merge(with_comma, later)?),
            };
        }
        let start = b.literal(b"{", first)?;
        b.finish(start, DEFAULT_MAX)
    }

    /// The texts `rule` describes, at most `max` bytes long.
    pub fn from_rule(rule: &Rule, max: usize) -> Result<Self, Refused> {
        let mut b = Builder::default();
        let end = b.end()?;
        let start = b.rule(rule, end, 0)?;
        b.finish(start, max)
    }
}

fn check_names(fields: &[Field]) -> Result<(), Refused> {
    if fields.len() > MAX_PARAMS {
        return Err(Refused::TooComplex);
    }
    let twice = |i: usize, f: &Field| fields.iter().take(i).any(|o| o.name == f.name);
    match fields
        .iter()
        .enumerate()
        .all(|(i, f)| is_name(f.name) && !twice(i, f))
    {
        true => Ok(()),
        false => Err(Refused::BadName),
    }
}

/// Builds nodes from the end backwards, so a node only leads to older ones.
#[derive(Default)]
struct Builder {
    nodes: Vec<Node>,
    distance: Vec<u32>,
    merged: BTreeMap<(Id, Id), Id>,
    work: usize,
    again: Id,
}

impl Builder {
    fn push(&mut self, node: Node) -> Result<Id, Refused> {
        if self.nodes.len() >= MAX_NODES {
            return Err(Refused::TooComplex);
        }
        let id = self.nodes.len() as Id;
        let at = |n: Id| self.distance.get(n as usize).copied().unwrap_or(FAR);
        let distance = match &node {
            Node::Step { end: true, .. } | Node::Again | Node::Answer { .. } => 0,
            Node::Step { edges, .. } => edges
                .iter()
                .map(|&(_, n)| at(n).saturating_add(1))
                .min()
                .unwrap_or(FAR),
            Node::Until {
                lit, seen, next, ..
            } => at(*next).saturating_add((lit.len() as u32).saturating_sub(*seen)),
            Node::Quoted { next, .. } => at(*next).saturating_add(1),
            Node::Int { min, max, next, .. } => at(*next).saturating_add(shortest_int(*min, *max)),
            Node::Run { min, next, .. } => at(*next).saturating_add(*min),
        };
        self.nodes.push(node);
        self.distance.push(distance);
        Ok(id)
    }

    fn end(&mut self) -> Result<Id, Refused> {
        self.push(Node::Step {
            edges: Vec::new(),
            end: true,
        })
    }

    fn step(&mut self, set: ByteSet, next: Id) -> Result<Id, Refused> {
        self.push(Node::Step {
            edges: match set.is_empty() {
                true => Vec::new(),
                false => alloc::vec![(set, next)],
            },
            end: false,
        })
    }

    fn literal(&mut self, text: &[u8], mut next: Id) -> Result<Id, Refused> {
        if text.len() > MAX_NODES {
            return Err(Refused::TooComplex);
        }
        for &b in text.iter().rev() {
            next = self.step(ByteSet::one(b), next)?;
        }
        Ok(next)
    }

    /// The node that goes on as either of two does.
    fn merge(&mut self, a: Id, b: Id) -> Result<Id, Refused> {
        self.merge_at(a, b, 0)
    }

    fn merge_at(&mut self, a: Id, b: Id, depth: usize) -> Result<Id, Refused> {
        if a == b {
            return Ok(a);
        }
        if let Some(&id) = self.merged.get(&(a, b)) {
            return Ok(id);
        }
        if depth > MAX_ALIKE {
            return Err(Refused::TooComplex);
        }
        let (x, y) = (self.nodes.get(a as usize), self.nodes.get(b as usize));
        if x == y {
            return Ok(a);
        }
        let (Some(Node::Step { edges: x, end: e }), Some(Node::Step { edges: y, end: f })) = (x, y)
        else {
            return Err(Refused::Ambiguous);
        };
        let (x, y, end) = (x.clone(), y.clone(), *e || *f);
        let mut edges = Vec::new();
        for &(set, next) in &x {
            let mut alone = set;
            for &(other, other_next) in &y {
                let both = set.and(other);
                if !both.is_empty() {
                    alone = alone.minus(both);
                    edges.push((both, self.merge_at(next, other_next, depth + 1)?));
                }
            }
            if !alone.is_empty() {
                edges.push((alone, next));
            }
        }
        for &(set, next) in &y {
            let alone = x.iter().fold(set, |s, &(other, _)| s.minus(other));
            if !alone.is_empty() {
                edges.push((alone, next));
            }
        }
        let id = self.push(Node::Step { edges, end })?;
        self.merged.insert((a, b), id);
        Ok(id)
    }

    fn until(&mut self, end: &[u8], max: usize, seen: u32, next: Id) -> Result<Id, Refused> {
        if end.is_empty() {
            return Err(Refused::Impossible);
        }
        if end.len() > MAX_ALIKE {
            return Err(Refused::TooComplex);
        }
        let mut fail = alloc::vec![0u32; end.len()];
        let mut k = 0;
        for i in 1..end.len() {
            while k > 0 && end[i] != end[k] {
                k = fail[k - 1] as usize;
            }
            k += usize::from(end[i] == end[k]);
            fail[i] = k as u32;
        }
        self.push(Node::Until {
            lit: end.into(),
            fail: fail.into(),
            max: u32::try_from(max.min(MAX_REPLY)).unwrap_or(FAR),
            seen,
            next,
        })
    }

    fn words(&mut self, words: &[String], next: Id) -> Result<Id, Refused> {
        let mut start = None;
        for word in words {
            let one = self.literal(word.as_bytes(), next)?;
            start = Some(match start {
                Some(other) => self.merge(other, one)?,
                None => one,
            });
        }
        start.ok_or(Refused::Impossible)
    }

    /// `-`, up to 15 digits and up to 9 after a point.
    fn number(&mut self, next: Id) -> Result<Id, Refused> {
        let digit = ByteSet::range(b'0', b'9');
        let mut fraction = next;
        for _ in 0..8 {
            let more = self.step(digit, fraction)?;
            fraction = self.merge(more, next)?;
        }
        let fraction = self.step(digit, fraction)?;
        let point = self.literal(b".", fraction)?;
        let after = self.merge(point, next)?;
        let mut whole = after;
        for _ in 0..14 {
            let more = self.step(digit, whole)?;
            whole = self.merge(more, after)?;
        }
        let nonzero = self.step(ByteSet::range(b'1', b'9'), whole)?;
        let zero = self.literal(b"0", after)?;
        let unsigned = self.merge(zero, nonzero)?;
        let minus = self.literal(b"-", unsigned)?;
        self.merge(minus, unsigned)
    }

    fn int(&mut self, min: i64, max: i64, space: bool, next: Id) -> Result<Id, Refused> {
        if min > max {
            return Err(Refused::Impossible);
        }
        self.push(Node::Int {
            min,
            max,
            space,
            next,
        })
    }

    /// A value of the XML form and the line that ends it.
    fn xml_value(&mut self, kind: Kind, next: Id) -> Result<Id, Refused> {
        const END: &[u8] = b"\n</parameter>\n";
        let free = |max| (max, 1);
        let (max, seen) = match kind {
            Kind::Text(max) => free(max),
            Kind::Any => free(1024),
            _ => {
                let end = self.literal(END, next)?;
                return match kind {
                    Kind::Int { min, max } => self.int(min, max, false, end),
                    Kind::Number => self.number(end),
                    Kind::Bool => self.words(&["true".into(), "false".into()], end),
                    Kind::Choice(words) => {
                        if words.iter().any(|w| w.contains('\n') || w.trim() != *w) {
                            return Err(Refused::BadName);
                        }
                        let words: Vec<String> = words.iter().map(|w| w.to_string()).collect();
                        self.words(&words, end)
                    }
                    Kind::Text(_) | Kind::Any => Err(Refused::Impossible),
                };
            }
        };
        self.until(END, max, seen, next)
    }

    /// The opening tag of a function's name is already read.
    fn tool(&mut self, tool: &ToolSpec, after: Id) -> Result<Id, Refused> {
        let mut next = self.literal(b"</function>\n</tool_call>", after)?;
        for field in tool.input.iter().rev() {
            let value = self.xml_value(field.kind, next)?;
            let value = self.literal(b">\n", value)?;
            let value = self.literal(field.name.as_bytes(), value)?;
            let with = self.literal(b"<parameter=", value)?;
            next = match field.required {
                true => with,
                false => self.merge(with, next)?,
            };
        }
        let next = self.literal(b">\n", next)?;
        self.literal(tool.name.as_bytes(), next)
    }

    fn json_value(&mut self, kind: Kind, next: Id) -> Result<Id, Refused> {
        let value = match kind {
            Kind::Text(max) => {
                let max = u32::try_from(max.min(MAX_REPLY)).unwrap_or(FAR);
                let inside = self.push(Node::Quoted { max, next })?;
                self.literal(b"\"", inside)?
            }
            Kind::Any => return self.json_value(Kind::Text(1024), next),
            Kind::Int { min, max } => return self.int(min, max, true, next),
            Kind::Number => self.number(next)?,
            Kind::Bool => self.words(&["true".into(), "false".into()], next)?,
            Kind::Choice(words) => {
                let words: Vec<String> = words
                    .iter()
                    .map(|w| {
                        let mut out = String::new();
                        crate::call::write_json(&mut out, &Value::Text(w.to_string()));
                        out
                    })
                    .collect();
                self.words(&words, next)?
            }
        };
        let spaced = self.literal(b" ", value)?;
        self.merge(spaced, value)
    }

    fn rule(&mut self, rule: &Rule, next: Id, depth: usize) -> Result<Id, Refused> {
        self.work += 1;
        if depth > MAX_RULE_DEPTH || self.work > MAX_WORK {
            return Err(Refused::TooComplex);
        }
        match rule {
            Rule::Literal(text) => self.literal(text.as_bytes(), next),
            Rule::Class(set) => self.step(*set, next),
            Rule::Sequence(rules) => rules
                .iter()
                .rev()
                .try_fold(next, |next, r| self.rule(r, next, depth + 1)),
            Rule::Alternative(rules) => {
                let mut start = None;
                for r in rules {
                    let one = self.rule(r, next, depth + 1)?;
                    start = Some(match start {
                        Some(other) => self.merge(other, one)?,
                        None => one,
                    });
                }
                start.ok_or(Refused::Impossible)
            }
            Rule::Optional(r) => {
                let with = self.rule(r, next, depth + 1)?;
                self.merge(with, next)
            }
            Rule::Repeat { rule, min, max } => self.repeat(rule, *min, *max, next, depth),
            Rule::Until { end, max } => self.until(end.as_bytes(), *max, 0, next),
        }
    }

    fn repeat(
        &mut self,
        rule: &Rule,
        min: usize,
        max: usize,
        next: Id,
        depth: usize,
    ) -> Result<Id, Refused> {
        if min > max {
            return Err(Refused::Impossible);
        }
        if max > MAX_UNROLL {
            let Rule::Class(set) = rule else {
                return Err(Refused::TooComplex);
            };
            // Without a byte in common it is clear where the run ends.
            let clear = match self.nodes.get(next as usize) {
                Some(Node::Step { edges, .. }) => edges.iter().all(|(s, _)| s.and(*set).is_empty()),
                _ => false,
            };
            if !clear {
                return Err(Refused::Ambiguous);
            }
            return self.push(Node::Run {
                set: *set,
                min: u32::try_from(min.min(MAX_REPLY)).unwrap_or(FAR),
                max: u32::try_from(max.min(MAX_REPLY)).unwrap_or(FAR),
                next,
            });
        }
        let mut start = next;
        for _ in min..max {
            let more = self.rule(rule, start, depth + 1)?;
            start = self.merge(more, next)?;
        }
        for _ in 0..min {
            start = self.rule(rule, start, depth + 1)?;
        }
        Ok(start)
    }

    fn finish(self, start: Id, max: usize) -> Result<Grammar, Refused> {
        let table = Table {
            nodes: self.nodes,
            distance: self.distance,
            again: self.again,
        };
        let mut at = Cursor::default();
        table.enter(&mut at, start);
        Grammar {
            table: Some(Arc::new(table)),
            at,
            max: FAR - 1,
        }
        .limit(max)
    }
}

/// The magnitudes a number with this sign may have.
fn magnitudes(min: i64, max: i64, negative: bool) -> Option<(u64, u64)> {
    let (low, high) = match negative {
        false => (min.max(0).unsigned_abs(), u64::try_from(max).ok()?),
        true => (
            max.min(-1).unsigned_abs(),
            (min < 0).then(|| min.unsigned_abs())?,
        ),
    };
    (low <= high).then_some((low, high))
}

/// Digits still needed after `value` to lie in `low..=high`.
fn digits_needed(value: u64, low: u64, high: u64) -> Option<u32> {
    let (mut from, mut to) = (u128::from(value), u128::from(value));
    for more in 0..=20 {
        if from <= u128::from(high) && to >= u128::from(low) {
            return Some(more);
        }
        // Nothing follows a leading zero.
        if value == 0 || from > u128::from(high) {
            return None;
        }
        from *= 10;
        to = to * 10 + 9;
    }
    None
}

fn shortest_int(min: i64, max: i64) -> u32 {
    let length = |negative: bool| {
        let (low, _) = magnitudes(min, max, negative)?;
        Some(low.checked_ilog10().unwrap_or(0) + 1 + u32::from(negative))
    };
    [length(false), length(true)]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(FAR)
}

impl Table {
    fn enter(&self, at: &mut Cursor, node: Id) {
        *at = Cursor {
            node,
            len: at.len,
            calls: at.calls,
            ..Cursor::default()
        };
        if let Some(Node::Until { seen, .. }) = self.nodes.get(node as usize) {
            at.matched = *seen;
        }
    }

    fn after_node(&self, node: Id) -> u32 {
        self.distance.get(node as usize).copied().unwrap_or(FAR)
    }

    /// Takes one byte. `at` is spoilt if the answer is no.
    fn step(&self, at: &mut Cursor, b: u8) -> bool {
        // A number or a run ends on the byte that follows it, which the next
        // node then takes. Such nodes lead only to older ones, so this ends.
        loop {
            let Some(node) = self.nodes.get(at.node as usize) else {
                return false;
            };
            match node {
                Node::Step { edges, .. } => {
                    let Some(&(_, next)) = edges.iter().find(|(set, _)| set.has(b)) else {
                        return false;
                    };
                    self.enter(at, next);
                    return true;
                }
                Node::Until {
                    lit,
                    fail,
                    max,
                    next,
                    ..
                } => {
                    if !at.utf8.step(b) {
                        return false;
                    }
                    at.count = at.count.saturating_add(1);
                    let mut m = at.matched as usize;
                    while m > 0 && lit.get(m) != Some(&b) {
                        m = fail.get(m - 1).map_or(0, |&f| f as usize);
                    }
                    m += usize::from(lit.get(m) == Some(&b));
                    if m == lit.len() {
                        self.enter(at, *next);
                        return true;
                    }
                    at.matched = m as u32;
                    let rest = if m == 0 { u32::from(at.utf8.need) } else { 0 };
                    return at.count.saturating_sub(at.matched).saturating_add(rest) <= *max;
                }
                Node::Quoted { max, next } => {
                    if at.escape {
                        at.escape = false;
                        at.count += 1;
                        return b"\"\\/bfnrt".contains(&b);
                    }
                    if at.utf8.need == 0 {
                        match b {
                            b'"' => {
                                self.enter(at, *next);
                                return true;
                            }
                            b'\\' => {
                                at.escape = true;
                                at.count += 1;
                                return at.count < *max;
                            }
                            0..=0x1f => return false,
                            _ => {}
                        }
                    }
                    if !at.utf8.step(b) {
                        return false;
                    }
                    at.count += 1;
                    return at.count.saturating_add(u32::from(at.utf8.need)) <= *max;
                }
                Node::Int {
                    min,
                    max,
                    space,
                    next,
                } => {
                    let started = at.negative || at.count > 0;
                    if b == b' ' && *space && !at.spaced && !started {
                        at.spaced = true;
                        return true;
                    }
                    if b == b'-' && !started {
                        at.negative = true;
                        return magnitudes(*min, *max, true).is_some();
                    }
                    if b.is_ascii_digit() {
                        let Some((low, high)) = magnitudes(*min, *max, at.negative) else {
                            return false;
                        };
                        if at.count > 0 && at.magnitude == 0 {
                            return false;
                        }
                        let Some(value) = at
                            .magnitude
                            .checked_mul(10)
                            .and_then(|v| v.checked_add(u64::from(b - b'0')))
                        else {
                            return false;
                        };
                        at.magnitude = value;
                        at.count += 1;
                        return digits_needed(value, low, high).is_some();
                    }
                    if self.int_needs(*min, *max, at) != 0 {
                        return false;
                    }
                    self.enter(at, *next);
                }
                Node::Run {
                    set,
                    min,
                    max,
                    next,
                } => {
                    if set.has(b) && at.count < *max {
                        at.count += 1;
                        return true;
                    }
                    if at.count < *min {
                        return false;
                    }
                    self.enter(at, *next);
                }
                Node::Again => {
                    if usize::from(at.calls) + 1 >= MAX_CALLS || b != b'\n' {
                        return false;
                    }
                    at.calls += 1;
                    // The line feed is the first byte of what follows.
                    self.enter(at, self.again);
                }
                Node::Answer { call } => return self.answer(at, b, *call),
            }
        }
    }

    fn answer(&self, at: &mut Cursor, b: u8, call: Id) -> bool {
        if !at.utf8.step(b) {
            return false;
        }
        let reasoning = at.thinking && !at.thought;
        let mut open = at.matched as usize;
        // Both tags begin with their only '<'.
        if OPEN.get(open) != Some(&b) {
            open = 0;
        }
        open += usize::from(OPEN.get(open) == Some(&b));
        if open == OPEN.len() && !reasoning {
            self.enter(at, call);
            return true;
        }
        at.matched = if reasoning { 0 } else { open as u32 };

        let blank = b.is_ascii_whitespace();
        at.count = u32::from(!reasoning && (at.count > 0 || !blank));
        at.lead = match at.lead {
            Lead::Blank | Lead::Fenced | Lead::Fence(3 | 7) if b == b'{' => Lead::Object,
            Lead::Object if blank => Lead::Object,
            Lead::Object if b == b'"' => Lead::Key(b"", 0),
            Lead::Key(b"", _) if b == b't' => Lead::Key(b"tool\"", 1),
            Lead::Key(b"", _) if b == b'n' => Lead::Key(b"name\"", 1),
            Lead::Key(key, n) if n > 0 && key.get(usize::from(n)) == Some(&b) => {
                if usize::from(n) + 1 == key.len() {
                    return false;
                }
                Lead::Key(key, n + 1)
            }
            Lead::Function(1) if b == b't' && !at.thought => Lead::Think(2),
            Lead::Think(n) if THINK.get(usize::from(n)) == Some(&b) => {
                if usize::from(n) + 1 == THINK.len() {
                    at.thinking = true;
                    at.count = 0;
                    at.matched = 0;
                }
                Lead::Think(n + 1)
            }
            Lead::Blank if blank => Lead::Blank,
            Lead::Blank if b == b'`' => Lead::Fence(1),
            Lead::Blank if b == b'<' => Lead::Function(1),
            Lead::Fence(3 | 7) | Lead::Fenced if blank => Lead::Fenced,
            Lead::Fence(n) if b"```json".get(usize::from(n)) == Some(&b) => Lead::Fence(n + 1),
            Lead::Function(n) if FUNCTION.get(usize::from(n)) == Some(&b) => {
                if usize::from(n) + 1 == FUNCTION.len() {
                    return false;
                }
                Lead::Function(n + 1)
            }
            _ => Lead::Prose,
        };

        if !at.thought {
            let mut think = usize::from(at.think);
            if THINK_END.get(think) != Some(&b) {
                think = 0;
            }
            think += usize::from(THINK_END.get(think) == Some(&b));
            at.think = think as u8;
            if think == THINK_END.len() {
                at.thought = true;
                at.lead = Lead::Blank;
                at.count = 0;
            }
        }
        true
    }

    fn int_needs(&self, min: i64, max: i64, at: &Cursor) -> u32 {
        if at.count == 0 {
            return match at.negative {
                true => magnitudes(min, max, true)
                    .map_or(FAR, |(low, _)| low.checked_ilog10().unwrap_or(0) + 1),
                false => shortest_int(min, max),
            };
        }
        magnitudes(min, max, at.negative)
            .and_then(|(low, high)| digits_needed(at.magnitude, low, high))
            .unwrap_or(FAR)
    }

    /// The fewest bytes from here to an end.
    fn distance(&self, at: &Cursor) -> u32 {
        let utf8 = u32::from(at.utf8.need);
        match self.nodes.get(at.node as usize) {
            None => FAR,
            Some(Node::Step { .. }) => self.after_node(at.node),
            Some(Node::Until { lit, next, .. }) => {
                let rest = (lit.len() as u32).saturating_sub(at.matched);
                let finish = if at.matched == 0 { utf8 } else { 0 };
                self.after_node(*next).saturating_add(rest + finish)
            }
            Some(Node::Quoted { next, .. }) => self
                .after_node(*next)
                .saturating_add(1 + utf8 + u32::from(at.escape)),
            Some(Node::Int { min, max, next, .. }) => self
                .after_node(*next)
                .saturating_add(self.int_needs(*min, *max, at)),
            Some(Node::Run { min, next, .. }) => self
                .after_node(*next)
                .saturating_add(min.saturating_sub(at.count)),
            Some(Node::Again) => 0,
            Some(Node::Answer { .. }) if at.thinking && !at.thought => {
                (THINK_END.len() as u32 + 1).saturating_sub(u32::from(at.think)) + utf8
            }
            Some(Node::Answer { .. }) => utf8.max(u32::from(at.count == 0)),
        }
    }

    fn may_end(&self, at: &Cursor) -> bool {
        let mut at = *at;
        loop {
            let next = match self.nodes.get(at.node as usize) {
                Some(Node::Step { end, .. }) => return *end,
                Some(Node::Again) => return true,
                Some(Node::Answer { .. }) => return at.count > 0 && at.utf8.need == 0,
                Some(Node::Int { min, max, next, .. }) if self.int_needs(*min, *max, &at) == 0 => {
                    *next
                }
                Some(Node::Run { min, next, .. }) if at.count >= *min => *next,
                _ => return false,
            };
            self.enter(&mut at, next);
        }
    }
}
