//! Tool calls, in OpenAI's form. The server never runs a tool: it tells the
//! model what there is, reads what the model asks for and hands that to the
//! client.
//!
//! How a model is told of tools and how its calls are read belong to the
//! model, not to the wire: the platform gives both, as [`Tooling`] and
//! [`ReplyReader`]. See `docs/self-evolution/TOOLS.md`, "Over HTTP".

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::error::ApiError;
use crate::json::{self, Value};
use crate::request::{ChatRequest, Role};

/// Tools of one request.
pub const MAX_TOOLS: usize = 32;
/// Bytes of a tool's name, of `A-Z a-z 0-9 _ . -`.
pub const MAX_TOOL_NAME: usize = 64;
/// Bytes of a tool's description.
pub const MAX_DESCRIPTION: usize = 4096;
/// Bytes of one `parameters` schema, written compactly.
pub const MAX_SCHEMA: usize = 8 * 1024;
/// Objects and arrays inside one another in a schema.
pub const MAX_SCHEMA_DEPTH: usize = 8;
/// Bytes of all names, descriptions and schemas together.
pub const MAX_TOOLS_BYTES: usize = 32 * 1024;
/// Calls of one assistant message, asked or answered.
pub const MAX_CALLS: usize = 16;
/// Bytes of a call's id.
pub const MAX_CALL_ID: usize = 128;
/// Bytes of the arguments of one call in a message.
pub const MAX_ARGUMENTS: usize = 64 * 1024;

/// A function the client offers.
#[derive(Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    /// Empty if none was given.
    pub description: String,
    /// The JSON schema, an object; `None` if the function takes nothing.
    pub parameters: Option<Value>,
}

impl Tool {
    /// `{"name":…,"description":…,"parameters":…}`, the object that the
    /// templates list a tool as. A tool without parameters gets an empty
    /// object schema.
    pub fn write_json(&self, out: &mut String) {
        out.push_str("{\"name\":");
        json::quote(out, &self.name);
        out.push_str(",\"description\":");
        json::quote(out, &self.description);
        out.push_str(",\"parameters\":");
        match &self.parameters {
            Some(schema) => json::write(out, schema),
            None => out.push_str("{\"type\":\"object\",\"properties\":{}}"),
        }
        out.push('}');
    }
}

impl core::fmt::Debug for Tool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Tool")
    }
}

/// `tool_choice`.
#[derive(Clone, Default, PartialEq, Eq)]
pub enum Choice {
    None,
    /// Also when it is left out.
    #[default]
    Auto,
    Required,
    /// The name of one of the tools.
    Named(String),
}

impl core::fmt::Debug for Choice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::None => "None",
            Self::Auto => "Auto",
            Self::Required => "Required",
            Self::Named(_) => "Named",
        })
    }
}

/// A call in an earlier assistant message.
#[derive(Clone, PartialEq)]
pub struct PastCall {
    pub id: String,
    pub name: String,
    /// An object.
    pub arguments: Value,
}

impl core::fmt::Debug for PastCall {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("PastCall")
    }
}

/// All that a chat request has to do with tools. The messages themselves are
/// in [`ChatRequest::messages`]; what belongs to one of them is here by its
/// index.
#[derive(Clone, PartialEq)]
pub struct ToolUse {
    pub tools: Vec<Tool>,
    pub choice: Choice,
    /// `parallel_tool_calls`.
    pub parallel: bool,
    /// Assistant messages that called: index and calls.
    pub calls: Vec<(usize, Vec<PastCall>)>,
    /// Messages of role `tool`: index and `tool_call_id`.
    pub results: Vec<(usize, String)>,
}

impl Default for ToolUse {
    fn default() -> Self {
        Self {
            tools: Vec::new(),
            choice: Choice::Auto,
            parallel: true,
            calls: Vec::new(),
            results: Vec::new(),
        }
    }
}

impl core::fmt::Debug for ToolUse {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "ToolUse({} tools, {:?}, {} results)",
            self.tools.len(),
            self.choice,
            self.results.len()
        )
    }
}

impl ToolUse {
    /// Whether the model is told of tools and its reply is read for calls.
    pub fn offered(&self) -> bool {
        !self.tools.is_empty() && self.choice != Choice::None
    }

    /// Whether a platform that knows nothing of tools can answer as if the
    /// request had none.
    pub fn plain(&self) -> bool {
        !self.offered() && self.calls.is_empty() && self.results.is_empty()
    }

    /// The calls of message `index`.
    pub fn calls_of(&self, index: usize) -> &[PastCall] {
        self.calls
            .iter()
            .find(|(i, _)| *i == index)
            .map_or(&[], |(_, c)| c)
    }

    /// The `tool_call_id` of message `index`.
    pub fn answers(&self, index: usize) -> Option<&str> {
        self.results
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, id)| id.as_str())
    }
}

/// How one model is told of tools. Given by the platform.
pub trait Tooling {
    /// The text that lists `tools` for the system message.
    fn describe(&self, tools: &[Tool]) -> String;

    /// An earlier call, as the model wrote it.
    fn call(&self, name: &str, arguments: &Value) -> String;

    /// A result, as the model is given it.
    fn result(&self, content: &str) -> String;

    /// The system message: the tools' text and the client's own.
    fn system(&self, own: Option<&str>, tools: String) -> String {
        match own {
            Some(own) => alloc::format!("{tools}\n\n{own}"),
            None => tools,
        }
    }

    /// Whether this platform can make the model call: `required` and a named
    /// function are refused unless it can.
    fn can_force(&self) -> bool {
        false
    }
}

/// One call the model made.
#[derive(Clone, PartialEq)]
pub struct MadeCall {
    pub name: String,
    /// An object. Texts are turned into what the tool's schema asks for.
    pub arguments: Value,
}

impl core::fmt::Debug for MadeCall {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("MadeCall")
    }
}

/// What a finished reply is.
#[derive(Clone, PartialEq)]
pub enum Read {
    /// The whole text of the answer, with what `push` gave at its start.
    Answer(String),
    Calls(Vec<MadeCall>),
    /// A call was tried and cannot be read.
    Faulty,
}

impl core::fmt::Debug for Read {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Answer(_) => "Answer",
            Self::Calls(_) => "Calls",
            Self::Faulty => "Faulty",
        })
    }
}

/// Reads one reply while the model writes it. Given by the platform, a new one
/// for every reply.
pub trait ReplyReader {
    /// Takes the next bytes; gives the answer text that may be sent now. What
    /// may be the start of a call is held back.
    fn push(&mut self, piece: &[u8]) -> String;

    /// Whether nothing more is needed of the model.
    fn enough(&self) -> bool;

    /// The reply ends here.
    fn finish(&mut self) -> Read;
}

impl<T: ReplyReader + ?Sized> ReplyReader for Box<T> {
    fn push(&mut self, piece: &[u8]) -> String {
        (**self).push(piece)
    }

    fn enough(&self) -> bool {
        (**self).enough()
    }

    fn finish(&mut self) -> Read {
        (**self).finish()
    }
}

/// A chat with tools as a session with one reply to give can take it: a result
/// is a turn of the user, a call is a part of the assistant's.
#[derive(Clone, PartialEq, Eq)]
pub struct ToolTurns {
    pub system: Option<String>,
    pub history: Vec<(String, String)>,
    pub last: String,
}

impl core::fmt::Debug for ToolTurns {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ToolTurns({} exchanges)", self.history.len())
    }
}

fn join(all: &mut String, more: &str, between: &str) {
    if !all.is_empty() {
        all.push_str(between);
    }
    all.push_str(more);
}

impl ChatRequest {
    /// [`Self::turns`] for a platform that can use tools. For a request that
    /// has nothing to do with them the turns are the same.
    pub fn turns_with(&self, tooling: &dyn Tooling) -> Result<ToolTurns, ApiError> {
        const SHAPE: ApiError = ApiError::invalid(
            "User and assistant messages must take turns and end with the user.",
            Some("messages"),
        );
        let used = &self.tool_use;
        if matches!(used.choice, Choice::Required | Choice::Named(_)) && !tooling.can_force() {
            return Err(ApiError::invalid(
                "This server cannot make the model call a tool: use \"auto\" or \"none\".",
                Some("tool_choice"),
            ));
        }
        let mut system: Option<String> = None;
        let mut history = Vec::new();
        // The user's side of the turn, and whether results are in it.
        let mut asked: Option<(String, bool)> = None;
        for (i, m) in self.messages.iter().enumerate() {
            match m.role {
                Role::System => join(system.get_or_insert_with(String::new), &m.content, "\n\n"),
                Role::User => match &mut asked {
                    None => asked = Some((m.content.clone(), false)),
                    Some((text, true)) => join(text, &m.content, "\n"),
                    Some(_) => return Err(SHAPE),
                },
                Role::Tool => {
                    let result = tooling.result(&m.content);
                    match &mut asked {
                        None => asked = Some((result, true)),
                        Some((text, true)) => join(text, &result, "\n"),
                        Some(_) => return Err(SHAPE),
                    }
                }
                Role::Assistant => {
                    let (user, _) = asked.take().ok_or(SHAPE)?;
                    let mut said = m.content.clone();
                    for call in used.calls_of(i) {
                        join(&mut said, &tooling.call(&call.name, &call.arguments), "\n");
                    }
                    history.push((user, said));
                }
            }
        }
        let (last, _) = asked.ok_or(SHAPE)?;
        if used.offered() {
            let tools = tooling.describe(&used.tools);
            system = Some(tooling.system(system.as_deref(), tools));
        }
        Ok(ToolTurns {
            system,
            history,
            last,
        })
    }
}

const BAD_TOOL: ApiError = ApiError::invalid(
    "A tool is {\"type\":\"function\",\"function\":{name, description, parameters}}.",
    Some("tools"),
);

/// Whether objects and arrays lie at most `left` deep.
fn shallow(value: &Value, left: usize) -> bool {
    match value {
        Value::Array(a) => left > 0 && a.iter().all(|v| shallow(v, left - 1)),
        Value::Object(o) => left > 0 && o.iter().all(|(_, v)| shallow(v, left - 1)),
        _ => true,
    }
}

fn is_name(name: &str) -> bool {
    (1..=MAX_TOOL_NAME).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

fn schema(value: Value) -> Result<(Value, usize), ApiError> {
    const BAD: ApiError = ApiError::invalid(
        "parameters is a JSON schema of an object, at most 8 KiB and 8 deep.",
        Some("tools"),
    );
    if !matches!(value, Value::Object(_)) || !shallow(&value, MAX_SCHEMA_DEPTH) {
        return Err(BAD);
    }
    let object = value.get("type").is_none_or(|t| t.text() == Some("object"));
    let properties = value.get("properties").is_none_or(|p| match p {
        Value::Object(o) => o.iter().all(|(_, v)| matches!(v, Value::Object(_))),
        _ => false,
    });
    let required = value.get("required").is_none_or(|r| match r {
        Value::Array(a) => a.iter().all(|v| v.text().is_some()),
        _ => false,
    });
    let mut written = String::new();
    json::write(&mut written, &value);
    match object && properties && required && written.len() <= MAX_SCHEMA {
        true => Ok((value, written.len())),
        false => Err(BAD),
    }
}

/// One entry of `tools` and its bytes.
fn tool(value: Value) -> Result<(Tool, usize), ApiError> {
    let Value::Object(fields) = value else {
        return Err(BAD_TOOL);
    };
    let (mut kind, mut function) = (false, None);
    for (name, value) in fields {
        match name.as_str() {
            "type" if value.text() == Some("function") => kind = true,
            "type" => {
                return Err(ApiError::invalid(
                    "Only tools of type function are supported.",
                    Some("tools"),
                ))
            }
            "function" => function = Some(value),
            _ => return Err(BAD_TOOL),
        }
    }
    let (true, Some(Value::Object(fields))) = (kind, function) else {
        return Err(BAD_TOOL);
    };
    let mut out = Tool {
        name: String::new(),
        description: String::new(),
        parameters: None,
    };
    let mut size = 0;
    for (name, value) in fields {
        match (name.as_str(), value) {
            (_, Value::Null) => {}
            ("name", Value::Text(t)) if is_name(&t) => out.name = t,
            ("name", _) => {
                return Err(ApiError::invalid(
                    "A function's name is 1 to 64 of A-Z a-z 0-9 _ . -",
                    Some("tools"),
                ))
            }
            ("description", Value::Text(t)) if t.len() <= MAX_DESCRIPTION => out.description = t,
            ("parameters", value) => {
                let (value, bytes) = schema(value)?;
                size += bytes;
                out.parameters = Some(value);
            }
            ("strict", Value::Bool(false)) => {}
            ("strict", _) => {
                return Err(ApiError::invalid(
                    "strict schemas are not supported.",
                    Some("tools"),
                ))
            }
            _ => return Err(BAD_TOOL),
        }
    }
    if out.name.is_empty() {
        return Err(BAD_TOOL);
    }
    size += out.name.len() + out.description.len();
    Ok((out, size))
}

/// `tools`.
pub(crate) fn tools(value: Value) -> Result<Vec<Tool>, ApiError> {
    const MANY: ApiError = ApiError::invalid(
        "tools is an array of at most 32 functions, 32 KiB in all.",
        Some("tools"),
    );
    let list = match value {
        Value::Null => return Ok(Vec::new()),
        Value::Array(list) if list.len() <= MAX_TOOLS => list,
        _ => return Err(MANY),
    };
    let mut out: Vec<Tool> = Vec::new();
    let mut size = 0;
    for value in list {
        let (tool, bytes) = tool(value)?;
        size += bytes;
        if size > MAX_TOOLS_BYTES {
            return Err(MANY);
        }
        if out.iter().any(|t| t.name == tool.name) {
            return Err(ApiError::invalid(
                "Two tools have the same name.",
                Some("tools"),
            ));
        }
        out.push(tool);
    }
    Ok(out)
}

/// `tool_choice`, against the tools that were given.
pub(crate) fn choice(value: &Value, tools: &[Tool]) -> Result<Choice, ApiError> {
    const BAD: ApiError = ApiError::invalid(
        "tool_choice is \"none\", \"auto\", \"required\" or a function of tools.",
        Some("tool_choice"),
    );
    let choice = match value {
        Value::Null => return Ok(Choice::Auto),
        Value::Text(t) if t == "none" => return Ok(Choice::None),
        Value::Text(t) if t == "auto" => Choice::Auto,
        Value::Text(t) if t == "required" => Choice::Required,
        Value::Object(members) => {
            let function = value.get("function");
            let name = function.and_then(|f| f.get("name")).and_then(Value::text);
            let extra = matches!(function, Some(Value::Object(f)) if f.len() != 1);
            if value.get("type").and_then(Value::text) != Some("function")
                || members.len() != 2
                || extra
            {
                return Err(BAD);
            }
            let name = name.ok_or(BAD)?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(BAD);
            }
            Choice::Named(name.into())
        }
        _ => return Err(BAD),
    };
    match tools.is_empty() {
        true => Err(ApiError::invalid(
            "tool_choice needs tools.",
            Some("tool_choice"),
        )),
        false => Ok(choice),
    }
}

const BAD_CALL: ApiError = ApiError::invalid(
    "A tool call has an id, type \"function\" and a function with a name and arguments that are a JSON object.",
    Some("messages"),
);

fn past_call(value: Value) -> Result<PastCall, ApiError> {
    let Value::Object(fields) = value else {
        return Err(BAD_CALL);
    };
    let (mut id, mut kind, mut function) = (None, false, None);
    for (name, value) in fields {
        match (name.as_str(), value) {
            ("id", Value::Text(t)) if (1..=MAX_CALL_ID).contains(&t.len()) => id = Some(t),
            ("type", Value::Text(t)) if t == "function" => kind = true,
            ("function", value) => function = Some(value),
            // What an SDK keeps from a stream.
            ("index", _) => {}
            _ => return Err(BAD_CALL),
        }
    }
    let (Some(id), true, Some(Value::Object(fields))) = (id, kind, function) else {
        return Err(BAD_CALL);
    };
    let (mut called, mut arguments) = (None, None);
    for (name, value) in fields {
        match (name.as_str(), value) {
            ("name", Value::Text(t)) if is_name(&t) => called = Some(t),
            ("arguments", Value::Text(t)) if t.len() <= MAX_ARGUMENTS => {
                arguments = json::parse(t.as_bytes())
                    .ok()
                    .filter(|v| matches!(v, Value::Object(_)));
            }
            // Added by an SDK's own parsing.
            ("parsed_arguments", _) => {}
            _ => return Err(BAD_CALL),
        }
    }
    Ok(PastCall {
        id,
        name: called.ok_or(BAD_CALL)?,
        arguments: arguments.ok_or(BAD_CALL)?,
    })
}

/// `tool_calls` of an assistant message.
pub(crate) fn past_calls(value: Value) -> Result<Vec<PastCall>, ApiError> {
    let list = match value {
        Value::Null => return Ok(Vec::new()),
        Value::Array(list) if list.len() <= MAX_CALLS => list,
        _ => return Err(BAD_CALL),
    };
    let mut out: Vec<PastCall> = Vec::new();
    for value in list {
        let call = past_call(value)?;
        if out.iter().any(|c| c.id == call.id) {
            return Err(BAD_CALL);
        }
        out.push(call);
    }
    Ok(out)
}

/// Every call is answered, once, before the chat goes on.
pub(crate) fn answered(used: &ToolUse, roles: &[Role]) -> Result<(), ApiError> {
    const BAD: ApiError = ApiError::invalid(
        "Each tool call needs one tool message with its tool_call_id right after it.",
        Some("messages"),
    );
    let mut open: Vec<&str> = Vec::new();
    for (i, role) in roles.iter().enumerate() {
        if *role == Role::Tool {
            let id = used.answers(i).ok_or(BAD)?;
            let at = open.iter().position(|o| *o == id).ok_or(BAD)?;
            open.swap_remove(at);
            continue;
        }
        if !open.is_empty() {
            return Err(BAD);
        }
        open.extend(used.calls_of(i).iter().map(|c| c.id.as_str()));
    }
    match open.is_empty() {
        true => Ok(()),
        false => Err(BAD),
    }
}

/// Whether the schema of a property asks for something that is no text.
fn types<'a>(property: &'a Value, out: &mut Vec<&'a str>) {
    let mut take = |of: &'a Value| match of.get("type") {
        Some(Value::Text(t)) => out.push(t),
        Some(Value::Array(a)) => out.extend(a.iter().filter_map(Value::text)),
        _ => {}
    };
    take(property);
    for name in ["anyOf", "oneOf"] {
        if let Some(Value::Array(a)) = property.get(name) {
            a.iter().for_each(&mut take);
        }
    }
}

fn fits(value: &Value, kind: &str) -> bool {
    matches!(
        (kind, value),
        ("integer", Value::Int(_))
            | ("number", Value::Int(_) | Value::Float(_))
            | ("boolean", Value::Bool(_))
            | ("object", Value::Object(_))
            | ("array", Value::Array(_))
            | ("null", Value::Null)
    )
}

/// The XML form of a call has texts only: each becomes what its property's
/// schema asks for, if the schema takes no text there and the text spells it.
fn typed(arguments: &mut Value, schema: Option<&Value>) {
    let (Value::Object(members), Some(properties)) =
        (arguments, schema.and_then(|s| s.get("properties")))
    else {
        return;
    };
    for (name, value) in members {
        let (Value::Text(text), Some(property)) = (&*value, properties.get(name)) else {
            continue;
        };
        let mut kinds = Vec::new();
        types(property, &mut kinds);
        if kinds.contains(&"string") {
            continue;
        }
        if let Ok(parsed) = json::parse(text.trim().as_bytes()) {
            if kinds.iter().any(|k| fits(&parsed, k)) {
                *value = parsed;
            }
        }
    }
}

/// The calls that may go to the client; `None`: the reply is faulty.
pub(crate) fn accept(
    mut calls: Vec<MadeCall>,
    tools: &[Tool],
    choice: &Choice,
    parallel: bool,
) -> Option<Vec<MadeCall>> {
    if calls.is_empty() || calls.len() > MAX_CALLS {
        return None;
    }
    if !parallel {
        calls.truncate(1);
    }
    for call in &mut calls {
        let tool = tools.iter().find(|t| t.name == call.name)?;
        let other = matches!(choice, Choice::Named(n) if *n != call.name);
        if other || !matches!(call.arguments, Value::Object(_)) {
            return None;
        }
        typed(&mut call.arguments, tool.parameters.as_ref());
    }
    Some(calls)
}

/// `"id":…,"type":"function","function":{"name":…,"arguments":` and the text
/// of the arguments as a JSON string.
pub(crate) fn write_call(out: &mut String, number: u64, index: usize, name: &str, arguments: &str) {
    let _ = write!(
        out,
        "\"id\":\"call_{number}_{index}\",\"type\":\"function\",\"function\":{{\"name\":"
    );
    json::quote(out, name);
    out.push_str(",\"arguments\":");
    json::quote(out, arguments);
    out.push('}');
}
