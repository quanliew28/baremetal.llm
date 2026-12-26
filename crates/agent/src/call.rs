//! The calls in a model's reply.
//!
//! Two forms are read: the XML form of the LFM3 and Qwen3.5 templates, which
//! may follow reasoning, and one JSON object that is the whole reply (or all
//! that follows `</think>`). `docs/self-evolution/TOOLS.md` says which texts
//! are which.

use alloc::borrow::Cow;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use crate::schema::{self, Kind};
use crate::tools::ToolSpec;
use crate::{json, Value};

/// Calls in one reply.
pub const MAX_CALLS: usize = 4;
/// Parameters of one call.
pub const MAX_PARAMS: usize = 16;
/// Bytes of one reply.
pub const MAX_REPLY: usize = 64 * 1024;
/// Bytes of a tool's or parameter's name.
pub const MAX_NAME: usize = 64;

pub(crate) const OPEN: &str = "<tool_call>";
pub(crate) const CLOSE: &str = "</tool_call>";
pub(crate) const THINK: &str = "<think>";
pub(crate) const THINK_END: &str = "</think>";
pub(crate) const FUNCTION: &str = "<function=";
const PARAMETER: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    /// An object. From the XML form every member is a text; see
    /// [`schema::check`].
    pub input: Value,
}

/// What was wrong with a reply that tried to call a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fault {
    /// One sentence for the model.
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reply {
    /// The whole reply, as it is.
    Answer(String),
    /// At least one, at most [`MAX_CALLS`].
    Calls(Vec<Call>),
    Faulty(Fault),
}

fn faulty(text: impl Into<String>) -> Reply {
    Reply::Faulty(Fault { text: text.into() })
}

pub(crate) fn too_long() -> Reply {
    faulty("The reply was too long; write one short call or a short answer.")
}

const FORM: &str = "write <tool_call>, <function=NAME>, one <parameter=NAME> block for each \
                    argument with the value on its own lines, </parameter>, </function> and \
                    </tool_call>";

/// The calls or the answer in a complete reply.
pub fn parse(reply: &str) -> Reply {
    if reply.len() > MAX_REPLY {
        return too_long();
    }
    read(reply)
}

/// [`parse`] for bytes as a model writes them. A character cut off at the end
/// is dropped; other bytes that are no UTF-8 become U+FFFD.
pub fn parse_bytes(reply: &[u8]) -> Reply {
    if reply.len() > MAX_REPLY {
        return too_long();
    }
    let mut text = String::new();
    let mut pending = Vec::new();
    decode(&mut text, &mut pending, reply);
    read(&text)
}

/// Appends `piece` to `text`; an unfinished character stays in `pending`.
pub(crate) fn decode(text: &mut String, pending: &mut Vec<u8>, piece: &[u8]) {
    pending.extend_from_slice(piece);
    let mut at = 0;
    while let Some(rest) = pending.get(at..).filter(|r| !r.is_empty()) {
        match core::str::from_utf8(rest) {
            Ok(valid) => {
                text.push_str(valid);
                at = pending.len();
            }
            Err(error) => {
                let valid = rest.get(..error.valid_up_to()).unwrap_or_default();
                text.push_str(core::str::from_utf8(valid).unwrap_or_default());
                at += valid.len();
                match error.error_len() {
                    Some(bad) => {
                        text.push('\u{fffd}');
                        at += bad;
                    }
                    None => break,
                }
            }
        }
    }
    pending.drain(..at.min(pending.len()));
}

/// Whether the reply begins with reasoning. A template that itself opens the
/// reasoning leaves the tag out of the reply; the platform puts it back.
pub(crate) fn thinks(reply: &str) -> bool {
    reply.trim_ascii_start().starts_with(THINK)
}

/// The reply after its reasoning, without leading white space; empty if the
/// reasoning does not end.
pub(crate) fn body(reply: &str) -> &str {
    if thinks(reply) && !reply.contains(THINK_END) {
        return "";
    }
    reply
        .split_once(THINK_END)
        .map_or(reply, |(_, after)| after)
        .trim_ascii_start()
}

/// The JSON of a body that is an object, fenced or not.
fn json_part(body: &str) -> Option<&str> {
    if body.starts_with('{') {
        return Some(body.trim_ascii_end());
    }
    let inner = body.strip_prefix("```")?;
    let inner = inner
        .strip_prefix("json")
        .unwrap_or(inner)
        .trim_ascii_start();
    if !inner.starts_with('{') {
        return None;
    }
    let inner = inner.trim_ascii_end();
    Some(inner.strip_suffix("```").unwrap_or(inner).trim_ascii_end())
}

pub(crate) fn read(reply: &str) -> Reply {
    if thinks(reply) {
        // What is weighed in the reasoning is not done.
        let (_, after) = reply.split_once(THINK_END).unwrap_or_default();
        return match read_after(after) {
            Reply::Answer(_) => Reply::Answer(reply.to_string()),
            other => other,
        };
    }
    read_after(reply)
}

fn read_after(reply: &str) -> Reply {
    let body = body(reply);
    let mut broken = None;
    // Calls that have begun before the body are what the reply means.
    let before = reply.get(..reply.len() - body.len()).unwrap_or_default();
    if let Some(part) = json_part(body).filter(|_| !before.contains(OPEN)) {
        match read_json(part) {
            Some(Reply::Faulty(fault)) => broken = Some(fault),
            Some(calls) => return calls,
            None => {}
        }
    }
    if let Some((_, from)) = reply.split_once(OPEN) {
        return read_xml(from);
    }
    if body.starts_with(FUNCTION) {
        return faulty(format!(
            "The call has no <tool_call> before <function=; {FORM}."
        ));
    }
    match broken {
        Some(fault) => Reply::Faulty(fault),
        None => Reply::Answer(reply.to_string()),
    }
}

const JSON_FORM: &str = "write only {\"tool\": \"NAME\", \"arguments\": {...}}";

/// `None`: an object or a broken one that was not meant as a call.
fn read_json(part: &str) -> Option<Reply> {
    let Ok(value) = json::parse(part.as_bytes()) else {
        let meant = part.contains("\"tool\"")
            || (part.contains("\"name\"") && part.contains("\"arguments\""));
        return meant.then(|| {
            faulty(format!(
                "The call is not valid JSON or has text after it; {JSON_FORM}."
            ))
        });
    };
    let name = match value.get("tool") {
        Some(name) => name,
        None => {
            value.get("arguments")?;
            value.get("name")?
        }
    };
    let Some(name) = name.text().filter(|n| is_name(n)) else {
        return Some(faulty(format!(
            "The tool's name is not valid; {JSON_FORM}."
        )));
    };
    let arguments = match value.get("arguments") {
        None => Some(Value::Object(Vec::new())),
        // OpenAI gives them as a text that holds the object.
        Some(Value::Text(text)) => json::parse(text.as_bytes()).ok(),
        Some(other) => Some(other.clone()),
    };
    Some(match arguments {
        Some(Value::Object(members)) if members.len() <= MAX_PARAMS => {
            Reply::Calls(alloc::vec![Call {
                name: name.to_string(),
                input: Value::Object(members),
            }])
        }
        Some(Value::Object(_)) => faulty(format!(
            "A call may have at most {MAX_PARAMS} arguments; give only those of the tool."
        )),
        _ => faulty(format!("\"arguments\" must be an object; {JSON_FORM}.")),
    })
}

pub(crate) fn is_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Why no call could be read.
pub(crate) enum Stop {
    /// The text ends inside the call.
    Cut,
    Bad(String),
}

/// Takes `tag`, after white space, from the start of `rest`.
fn tag(rest: &mut &str, tag: &str) -> Result<(), Stop> {
    let at = rest.trim_ascii_start();
    match at.strip_prefix(tag) {
        Some(after) => {
            *rest = after;
            Ok(())
        }
        None if tag.starts_with(at) => Err(Stop::Cut),
        None => Err(Stop::Bad(format!("{tag} was expected; {FORM}."))),
    }
}

/// `NAME>`.
fn name<'a>(rest: &mut &'a str) -> Result<&'a str, Stop> {
    match rest.split_once('>') {
        Some((name, after)) if is_name(name) => {
            *rest = after;
            Ok(name)
        }
        None if rest.is_empty() || is_name(rest) => Err(Stop::Cut),
        _ => Err(Stop::Bad(format!(
            "A name in <function=NAME> or <parameter=NAME> is not valid; {FORM}."
        ))),
    }
}

/// The lines before the first that is `</parameter>`.
fn parameter_value<'a>(rest: &mut &'a str) -> Result<&'a str, Stop> {
    let text = *rest;
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        if line.strip_suffix('\n').unwrap_or(line) == PARAMETER_END {
            let value = text.get(..at).unwrap_or_default();
            *rest = text.get(at + line.len()..).unwrap_or_default();
            return Ok(value.strip_suffix('\n').unwrap_or(value));
        }
        at += line.len();
    }
    Err(Stop::Cut)
}

/// A JSON object and `</tool_call>`, as Hermes and Qwen2.5 write calls.
fn read_json_call(rest: &mut &str) -> Result<Call, Stop> {
    let text = *rest;
    let mut quoted = false;
    let mut escaped = false;
    let mut depth = 0u32;
    for (i, b) in text.bytes().enumerate() {
        match b {
            _ if escaped => escaped = false,
            b'\\' if quoted => escaped = true,
            b'"' => quoted = !quoted,
            b'{' if !quoted => depth += 1,
            b'}' if !quoted => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > 0 {
            continue;
        }
        let (object, after) = text.split_at(i + 1);
        *rest = after;
        let mut calls = match read_json(object) {
            Some(Reply::Calls(calls)) => calls,
            Some(Reply::Faulty(fault)) => return Err(Stop::Bad(fault.text)),
            _ => return Err(Stop::Bad(format!("The call has no \"name\"; {JSON_FORM}."))),
        };
        tag(rest, CLOSE)?;
        return calls.pop().ok_or(Stop::Cut);
    }
    Err(Stop::Cut)
}

/// One call, from after its `<tool_call>`; `rest` is left after it.
pub(crate) fn read_call(rest: &mut &str) -> Result<Call, Stop> {
    let at = rest.trim_ascii_start();
    if at.starts_with('{') {
        *rest = at;
        return read_json_call(rest);
    }
    tag(rest, FUNCTION)?;
    let function = name(rest)?;
    let mut members: Vec<(String, Value)> = Vec::new();
    loop {
        let at = rest.trim_ascii_start();
        if let Some(after) = at.strip_prefix("</function>") {
            *rest = after;
            break;
        }
        if "</function>".starts_with(at) {
            return Err(Stop::Cut);
        }
        tag(rest, PARAMETER)?;
        let parameter = name(rest)?;
        match rest.strip_prefix('\n') {
            Some(after) => *rest = after,
            None if rest.is_empty() => return Err(Stop::Cut),
            None => {
                return Err(Stop::Bad(format!(
                    "The value of {parameter} must start on the line after <parameter={parameter}>."
                )))
            }
        }
        let value = parameter_value(rest)?;
        if members.iter().any(|(n, _)| n == parameter) {
            return Err(Stop::Bad(format!(
                "The parameter {parameter} is given twice; give each only once."
            )));
        }
        if members.len() >= MAX_PARAMS {
            return Err(Stop::Bad(format!(
                "A call may have at most {MAX_PARAMS} parameters; give only those of the tool."
            )));
        }
        members.push((parameter.to_string(), Value::Text(value.to_string())));
    }
    tag(rest, CLOSE)?;
    Ok(Call {
        name: function.to_string(),
        input: Value::Object(members),
    })
}

pub(crate) fn too_many() -> String {
    format!("A reply may hold at most {MAX_CALLS} calls; make fewer and wait for their results.")
}

/// From after the first `<tool_call>`.
fn read_xml(mut rest: &str) -> Reply {
    let mut calls = Vec::new();
    loop {
        match read_call(&mut rest) {
            Ok(call) => calls.push(call),
            Err(Stop::Cut) => {
                return faulty(format!("The call was cut off before </tool_call>; {FORM}."))
            }
            Err(Stop::Bad(text)) => return faulty(text),
        }
        match rest.trim_ascii_start().strip_prefix(OPEN) {
            Some(_) if calls.len() >= MAX_CALLS => return faulty(too_many()),
            Some(after) => rest = after,
            None => return Reply::Calls(calls),
        }
    }
}

/// `value` as JSON. What lies deeper than [`json::MAX_DEPTH`] becomes `null`.
pub fn write_json(out: &mut String, value: &Value) {
    write_value(out, value, 0);
}

fn write_value(out: &mut String, value: &Value, depth: usize) {
    match value {
        Value::Bool(b) => {
            let _ = write!(out, "{b}");
        }
        Value::Int(n) => {
            let _ = write!(out, "{n}");
        }
        Value::Float(n) if n.is_finite() => {
            let _ = write!(out, "{n:?}");
        }
        Value::Text(t) => json::quote(out, t),
        Value::Array(items) if depth < json::MAX_DEPTH => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item, depth + 1);
            }
            out.push(']');
        }
        Value::Object(members) if depth < json::MAX_DEPTH => {
            out.push('{');
            for (i, (name, item)) in members.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json::quote(out, name);
                out.push(':');
                write_value(out, item, depth + 1);
            }
            out.push('}');
        }
        _ => out.push_str("null"),
    }
}

/// The call in the XML form. A text with a line that is `</parameter>` cannot
/// be written in this form and will not read back.
pub fn render(call: &Call) -> String {
    let mut out = format!("{OPEN}\n{FUNCTION}{}>\n", call.name);
    if let Value::Object(members) = &call.input {
        for (name, value) in members {
            let _ = writeln!(out, "{PARAMETER}{name}>");
            match value {
                Value::Text(text) => out.push_str(text),
                other => write_json(&mut out, other),
            }
            let _ = writeln!(out, "\n{PARAMETER_END}");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

/// How the tools are told to a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// The words of the Qwen3.5 template.
    Xml,
    /// The same form in fewer tokens, for a context of 2048.
    XmlShort,
    /// For models that answer with a JSON object.
    Json,
}

const XML_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>\n";

const XML_TAIL: &str = "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

const SHORT_TAIL: &str = "</tools>\n\nTo call a function reply ONLY with:\n<tool_call>\n<function=NAME>\n<parameter=PARAM>\nvalue\n</parameter>\n</function>\n</tool_call>\nGive every required parameter. Otherwise just answer.";

const JSON_TAIL: &str = "</tools>\n\nTo use a tool reply ONLY with:\n{\"tool\": \"NAME\", \"arguments\": {\"PARAM\": value}}\nGive every required parameter. Otherwise just answer.";

/// The part of a system prompt that lists the tools.
pub fn describe(tools: &[ToolSpec], dialect: Dialect) -> String {
    let (head, tail) = frame(dialect);
    let mut out = String::from(head);
    for tool in tools {
        if dialect == Dialect::Xml {
            out.push_str("{\"type\":\"function\",\"function\":");
        }
        out.push_str("{\"name\":");
        json::quote(&mut out, tool.name);
        out.push_str(",\"description\":");
        json::quote(&mut out, tool.about);
        out.push_str(",\"parameters\":");
        if dialect == Dialect::Xml {
            out.push_str(&schema::to_json_schema(tool.input));
            out.push('}');
        } else {
            short_parameters(&mut out, tool);
        }
        out.push_str("}\n");
    }
    out.push_str(tail);
    out
}

/// [`describe`] for tools that are JSON objects already, such as a client's:
/// `{"name":…,"description":…,"parameters":…}`, one line each. They are put in
/// as they are.
pub fn describe_json(tools: &[String], dialect: Dialect) -> String {
    let (head, tail) = frame(dialect);
    let mut out = String::from(head);
    for tool in tools {
        if dialect == Dialect::Xml {
            let _ = writeln!(out, "{{\"type\":\"function\",\"function\":{tool}}}");
        } else {
            let _ = writeln!(out, "{tool}");
        }
    }
    out.push_str(tail);
    out
}

/// What goes before and after the list of tools.
fn frame(dialect: Dialect) -> (&'static str, &'static str) {
    match dialect {
        Dialect::Xml => (XML_HEAD, XML_TAIL),
        Dialect::XmlShort => ("# Tools\n\n<tools>\n", SHORT_TAIL),
        Dialect::Json => ("# Tools\n\n<tools>\n", JSON_TAIL),
    }
}

/// `{"name":"string","count":"integer 1..9, optional"}`
fn short_parameters(out: &mut String, tool: &ToolSpec) {
    out.push('{');
    for (i, field) in tool.input.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json::quote(out, field.name);
        out.push(':');
        let mut kind = match field.kind {
            Kind::Text(_) => String::from("string"),
            Kind::Int { min, max } if min != i64::MIN && max != i64::MAX => {
                format!("integer {min}..{max}")
            }
            Kind::Int { .. } => String::from("integer"),
            Kind::Number => String::from("number"),
            Kind::Bool => String::from("true|false"),
            Kind::Choice(words) => words.join("|"),
            Kind::Any => String::from("any"),
        };
        if !field.required {
            kind.push_str(", optional");
        }
        json::quote(out, &kind);
    }
    out.push('}');
}

/// A result as the model is given it. A closing tag inside the result is
/// broken up, so that the result cannot end its own wrapping.
pub fn response(result: &str) -> String {
    let inner: Cow<str> = if result.contains("</tool_response") {
        result
            .replace("</tool_response", "<\\/tool_response")
            .into()
    } else {
        result.into()
    };
    format!("<tool_response>\n{inner}\n</tool_response>")
}
