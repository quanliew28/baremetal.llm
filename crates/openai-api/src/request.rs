//! The two requests that are answered by the model.

use alloc::string::String;
use alloc::vec::Vec;

use crate::error::ApiError;
use crate::json::{self, JsonError, Value};
use crate::tools::{self, PastCall, ToolUse};

/// The largest body of a request.
pub const MAX_BODY: usize = 256 * 1024;
pub const MAX_MESSAGES: usize = 128;
/// Text parts of one message.
pub const MAX_PARTS: usize = 64;
pub const MAX_STOPS: usize = 4;
/// Bytes of one stop sequence.
pub const MAX_STOP: usize = 64;
/// Bytes of a model's name.
pub const MAX_MODEL: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Also `developer`.
    System,
    User,
    Assistant,
    /// The result of a call; see [`ToolUse::answers`].
    Tool,
}

impl Role {
    pub const fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl core::fmt::Debug for Message {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Message({:?}, {} bytes)", self.role, self.content.len())
    }
}

/// What is asked about the reply. `None`: the phone's own setting.
#[derive(Clone, Default, PartialEq)]
pub struct Params {
    /// 0 to 2.
    pub temperature: Option<f32>,
    /// 0 to 1.
    pub top_p: Option<f32>,
    /// 0: no limit. Not OpenAI's, but most servers take it.
    pub top_k: Option<u32>,
    /// At least 1. The caller lowers it to what the model can.
    pub max_tokens: Option<u32>,
    pub stream: bool,
    pub include_usage: bool,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
}

impl core::fmt::Debug for Params {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Params")
            .field("temperature", &self.temperature)
            .field("top_p", &self.top_p)
            .field("top_k", &self.top_k)
            .field("max_tokens", &self.max_tokens)
            .field("stream", &self.stream)
            .field("include_usage", &self.include_usage)
            .field("stops", &self.stop.len())
            .field("seed", &self.seed)
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub params: Params,
    /// Its default if the request has nothing to do with tools.
    pub tool_use: ToolUse,
}

#[derive(Clone, PartialEq)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: String,
    pub params: Params,
}

impl core::fmt::Debug for CompletionRequest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CompletionRequest")
            .field("prompt_bytes", &self.prompt.len())
            .field("params", &self.params)
            .finish_non_exhaustive()
    }
}

/// A chat as a session with one reply to give can take it.
#[derive(Clone, PartialEq, Eq)]
pub struct Turns<'a> {
    /// All system messages, a blank line between them.
    pub system: Option<String>,
    /// Finished exchanges: what the user said, what was answered.
    pub history: Vec<(&'a str, &'a str)>,
    /// The message to answer.
    pub last: &'a str,
}

impl core::fmt::Debug for Turns<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Turns({} exchanges)", self.history.len())
    }
}

impl ChatRequest {
    /// Refused unless user and assistant take turns and the user has the last
    /// word: the templates have no other shape.
    ///
    /// For a platform without tools: a request that needs them is refused.
    /// One with tools uses [`Self::turns_with`].
    pub fn turns(&self) -> Result<Turns<'_>, ApiError> {
        const SHAPE: ApiError = ApiError::invalid(
            "User and assistant messages must take turns and end with the user.",
            Some("messages"),
        );
        if !self.tool_use.plain() {
            return Err(ApiError::unsupported("tools"));
        }
        let mut system: Option<String> = None;
        let mut history = Vec::new();
        let mut asked: Option<&str> = None;
        for m in &self.messages {
            match (m.role, asked) {
                (Role::System, _) => {
                    let all = system.get_or_insert_with(String::new);
                    if !all.is_empty() {
                        all.push_str("\n\n");
                    }
                    all.push_str(&m.content);
                }
                (Role::User, None) => asked = Some(&m.content),
                (Role::Assistant, Some(user)) => {
                    history.push((user, m.content.as_str()));
                    asked = None;
                }
                _ => return Err(SHAPE),
            }
        }
        let last = asked.ok_or(SHAPE)?;
        Ok(Turns {
            system,
            history,
            last,
        })
    }
}

/// Fields that do not change what is asked: notes for the sender's records,
/// ways to be faster, and wishes about effort that this model cannot follow.
const IGNORED: [&str; 14] = [
    "moderation",
    "prediction",
    "prompt_cache_options",
    "prompt_cache_retention",
    "reasoning",
    "reasoning_effort",
    "verbosity",
    "user",
    "metadata",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "parallel_tool_calls",
];

/// Fields that would change the answer and are taken only at the value that
/// changes nothing, or `null`.
fn harmless(name: &str, value: &Value) -> bool {
    if *value == Value::Null {
        return true;
    }
    match name {
        "n" | "best_of" => *value == Value::Int(1),
        "frequency_penalty" | "presence_penalty" => value.number() == Some(0.0),
        "logprobs" | "echo" => *value == Value::Bool(false),
        "top_logprobs" => *value == Value::Int(0),
        "tools" | "functions" => matches!(value, Value::Array(a) if a.is_empty()),
        "tool_choice" | "function_call" => value.text() == Some("none"),
        "logit_bias" => matches!(value, Value::Object(o) if o.is_empty()),
        "response_format" => value.get("type").and_then(Value::text) == Some("text"),
        "modalities" => {
            matches!(value, Value::Array(a) if a.len() == 1 && a[0].text() == Some("text"))
        }
        _ => false,
    }
}

/// Names an error may give back.
const REFUSED: [&str; 20] = [
    "n",
    "best_of",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "echo",
    "top_logprobs",
    "tools",
    "functions",
    "tool_choice",
    "function_call",
    "logit_bias",
    "response_format",
    "modalities",
    "audio",
    "web_search_options",
    "suffix",
    "min_p",
    "repeat_penalty",
    "repetition_penalty",
];

fn other_field(name: &str, value: &Value) -> Result<(), ApiError> {
    if IGNORED.contains(&name) || harmless(name, value) {
        return Ok(());
    }
    Err(match REFUSED.iter().find(|n| **n == name) {
        Some(known) => ApiError::unsupported(known),
        None => ApiError::invalid("Unknown parameter.", None),
    })
}

fn members(body: &[u8]) -> Result<Vec<(String, Value)>, ApiError> {
    if body.len() > MAX_BODY {
        return Err(ApiError::TOO_LARGE);
    }
    let why = match json::parse(body) {
        Ok(Value::Object(members)) => return Ok(members),
        Ok(_) => "The body must be a JSON object.",
        Err(JsonError::NotUtf8) => "The body is not UTF-8.",
        Err(JsonError::Syntax) => "The body is not valid JSON.",
        Err(JsonError::DuplicateName) => "The body gives a name twice.",
        Err(JsonError::TooMuch) => "The body has too many or too deeply nested values.",
    };
    Err(ApiError::invalid(why, None))
}

fn text(value: Value, param: &'static str) -> Result<String, ApiError> {
    match value {
        Value::Text(t) => Ok(t),
        _ => Err(ApiError::invalid("A string is needed.", Some(param))),
    }
}

fn flag(value: &Value, param: &'static str) -> Result<bool, ApiError> {
    match value {
        Value::Null => Ok(false),
        Value::Bool(b) => Ok(*b),
        _ => Err(ApiError::invalid("true or false is needed.", Some(param))),
    }
}

fn within(value: &Value, max: f64, param: &'static str) -> Result<Option<f32>, ApiError> {
    if *value == Value::Null {
        return Ok(None);
    }
    match value.number() {
        Some(n) if (0.0..=max).contains(&n) => Ok(Some(n as f32)),
        _ => Err(ApiError::invalid(
            "The number is out of range.",
            Some(param),
        )),
    }
}

fn count(value: &Value, param: &'static str) -> Result<Option<u32>, ApiError> {
    match *value {
        Value::Null => Ok(None),
        Value::Int(n) if n >= 1 => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
        _ => Err(ApiError::invalid(
            "A whole number above 0 is needed.",
            Some(param),
        )),
    }
}

fn stops(value: Value) -> Result<Vec<String>, ApiError> {
    const BAD: ApiError = ApiError::invalid(
        "stop is a string or up to 4 strings of 1 to 64 bytes.",
        Some("stop"),
    );
    let list = match value {
        Value::Null => Vec::new(),
        Value::Text(t) => alloc::vec![Value::Text(t)],
        Value::Array(a) if a.len() <= MAX_STOPS => a,
        _ => return Err(BAD),
    };
    let one = |v| match v {
        Value::Text(t) if (1..=MAX_STOP).contains(&t.len()) => Ok(t),
        _ => Err(BAD),
    };
    list.into_iter().map(one).collect()
}

/// Takes the fields both requests have. `false`: not one of them.
fn common(params: &mut Params, name: &str, value: &mut Value) -> Result<bool, ApiError> {
    match name {
        "temperature" => params.temperature = within(value, 2.0, "temperature")?,
        "top_p" => params.top_p = within(value, 1.0, "top_p")?,
        "top_k" => {
            params.top_k = match *value {
                Value::Null => None,
                // -1 is how some programs say "no limit".
                Value::Int(-1) => Some(0),
                Value::Int(n) if n >= 0 => Some(u32::try_from(n).unwrap_or(0)),
                _ => {
                    return Err(ApiError::invalid(
                        "A whole number is needed.",
                        Some("top_k"),
                    ))
                }
            }
        }
        "stream" => params.stream = flag(value, "stream")?,
        "stop" => params.stop = stops(core::mem::replace(value, Value::Null))?,
        "seed" => {
            params.seed = match *value {
                Value::Null => None,
                // A negative seed is as good as any other.
                Value::Int(n) if i64::try_from(n).is_ok() || u64::try_from(n).is_ok() => {
                    Some(n as u64)
                }
                _ => return Err(ApiError::invalid("A whole number is needed.", Some("seed"))),
            }
        }
        "stream_options" => params.include_usage = stream_options(value)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn stream_options(value: &Value) -> Result<bool, ApiError> {
    const BAD: ApiError =
        ApiError::invalid("Only include_usage is supported.", Some("stream_options"));
    match value {
        Value::Null => Ok(false),
        Value::Object(members) => {
            let mut include = false;
            for (name, v) in members {
                match name.as_str() {
                    "include_usage" => include = flag(v, "stream_options")?,
                    // Random padding against traffic analysis: not text.
                    "include_obfuscation" => {}
                    _ => return Err(BAD),
                }
            }
            Ok(include)
        }
        _ => Err(BAD),
    }
}

fn set_limit(params: &mut Params, value: &Value, param: &'static str) -> Result<(), ApiError> {
    let Some(n) = count(value, param)? else {
        return Ok(());
    };
    if params.max_tokens.is_some_and(|m| m != n) {
        return Err(ApiError::invalid(
            "max_tokens and max_completion_tokens differ.",
            Some(param),
        ));
    }
    params.max_tokens = Some(n);
    Ok(())
}

fn model_name(model: Option<String>) -> Result<String, ApiError> {
    match model {
        Some(m) if (1..=MAX_MODEL).contains(&m.len()) => Ok(m),
        _ => Err(ApiError::invalid("A model is needed.", Some("model"))),
    }
}

/// The text of a `content`: a string, or text parts put together.
fn content(value: Value) -> Result<String, ApiError> {
    const BAD: ApiError = ApiError::invalid(
        "content is a string or an array of text parts.",
        Some("messages"),
    );
    let parts = match value {
        Value::Text(t) => return Ok(t),
        Value::Array(parts) if parts.len() <= MAX_PARTS => parts,
        _ => return Err(BAD),
    };
    let mut out = String::new();
    for part in &parts {
        match part.get("type").and_then(Value::text) {
            Some("text") => out.push_str(part.get("text").and_then(Value::text).ok_or(BAD)?),
            Some(_) => {
                return Err(ApiError::invalid(
                    "Only text parts are supported: no pictures, sounds or files.",
                    Some("messages"),
                ))
            }
            None => return Err(BAD),
        }
    }
    Ok(out)
}

/// A message, its calls and the call it answers.
type Parsed = (Message, Vec<PastCall>, Option<String>);

fn message(value: Value) -> Result<Parsed, ApiError> {
    const BAD: ApiError = ApiError::invalid("A message has a role and content.", Some("messages"));
    const FIELD: ApiError =
        ApiError::invalid("A message field is not supported.", Some("messages"));
    let Value::Object(fields) = value else {
        return Err(BAD);
    };
    let (mut role, mut text, mut calls, mut id) = (None, None, Vec::new(), None);
    for (name, value) in fields {
        match name.as_str() {
            "role" => {
                role = Some(match value.text() {
                    Some("system" | "developer") => Role::System,
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    Some("tool") => Role::Tool,
                    _ => return Err(ApiError::invalid("Unsupported role.", Some("messages"))),
                })
            }
            "content" if value == Value::Null => {}
            "content" => text = Some(content(value)?),
            "name" => {}
            // What an SDK sends back with an earlier reply.
            _ if value == Value::Null => {}
            "annotations" if matches!(&value, Value::Array(a) if a.is_empty()) => {}
            "tool_calls" => calls = tools::past_calls(value)?,
            "tool_call_id" => match value {
                Value::Text(t) if (1..=tools::MAX_CALL_ID).contains(&t.len()) => id = Some(t),
                _ => return Err(FIELD),
            },
            _ => return Err(FIELD),
        }
    }
    let role = role.ok_or(BAD)?;
    if (!calls.is_empty() && role != Role::Assistant) || id.is_some() != (role == Role::Tool) {
        return Err(FIELD);
    }
    // Only a message that calls may say nothing.
    let content = match text {
        Some(text) => text,
        None if !calls.is_empty() => String::new(),
        None => return Err(BAD),
    };
    Ok((Message { role, content }, calls, id))
}

/// Puts messages of one speaker in a row together, a blank line between them:
/// the templates let user and assistant take turns.
fn join(messages: &mut Vec<Message>) {
    messages.dedup_by(|next, before| {
        let same = next.role == before.role && next.role != Role::System;
        if same {
            before.content.push_str("\n\n");
            before.content.push_str(&next.content);
        }
        same
    });
}

/// The body of `POST /v1/chat/completions`.
pub fn chat(body: &[u8]) -> Result<ChatRequest, ApiError> {
    let (mut model, mut messages) = (None, Vec::new());
    let mut params = Params::default();
    let mut used = ToolUse::default();
    // Read when the tools are known.
    let (mut choice, mut parallel) = (Value::Null, Value::Null);
    for (name, mut value) in members(body)? {
        if common(&mut params, &name, &mut value)? {
            continue;
        }
        match name.as_str() {
            "model" => model = Some(text(value, "model")?),
            "max_tokens" => set_limit(&mut params, &value, "max_tokens")?,
            "max_completion_tokens" => set_limit(&mut params, &value, "max_completion_tokens")?,
            "tools" => used.tools = tools::tools(value)?,
            "tool_choice" => choice = value,
            "parallel_tool_calls" => parallel = value,
            "messages" => match value {
                Value::Array(list) if list.len() <= MAX_MESSAGES => {
                    for (i, value) in list.into_iter().enumerate() {
                        let (parsed, calls, id) = message(value)?;
                        if !calls.is_empty() {
                            used.calls.push((i, calls));
                        }
                        if let Some(id) = id {
                            used.results.push((i, id));
                        }
                        messages.push(parsed);
                    }
                }
                _ => {
                    return Err(ApiError::invalid(
                        "messages is an array of at most 128.",
                        Some("messages"),
                    ))
                }
            },
            _ => other_field(&name, &value)?,
        }
    }
    if messages.is_empty() {
        return Err(ApiError::invalid("Messages are needed.", Some("messages")));
    }
    if used.plain() {
        join(&mut messages);
    }
    used.choice = tools::choice(&choice, &used.tools)?;
    // Without tools it changes nothing, whatever it is.
    if !used.tools.is_empty() && parallel != Value::Null {
        used.parallel = flag(&parallel, "parallel_tool_calls")?;
    }
    let roles: Vec<Role> = messages.iter().map(|m| m.role).collect();
    tools::answered(&used, &roles)?;
    Ok(ChatRequest {
        model: model_name(model)?,
        messages,
        params,
        tool_use: used,
    })
}

/// The body of `POST /v1/completions`.
pub fn completion(body: &[u8]) -> Result<CompletionRequest, ApiError> {
    let (mut model, mut prompt) = (None, None);
    let mut params = Params::default();
    for (name, mut value) in members(body)? {
        if common(&mut params, &name, &mut value)? {
            continue;
        }
        match name.as_str() {
            "model" => model = Some(text(value, "model")?),
            "max_tokens" => set_limit(&mut params, &value, "max_tokens")?,
            "prompt" => prompt = Some(text(value, "prompt")?),
            _ => other_field(&name, &value)?,
        }
    }
    match prompt {
        Some(prompt) if !prompt.is_empty() => Ok(CompletionRequest {
            model: model_name(model)?,
            prompt,
            params,
        }),
        _ => Err(ApiError::invalid("A prompt is needed.", Some("prompt"))),
    }
}
