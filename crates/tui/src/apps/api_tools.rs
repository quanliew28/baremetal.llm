//! A client's tools on the OpenAI-compatible server: how the model is told of
//! them and how its calls are read. The calls are the client's to run; nothing
//! here runs one, and no tool of the device is offered.
//!
//! Every text of a request that offers tools, or holds calls or results, is
//! passed through [`defuse`], so that it spells none of the model's special
//! tokens. See `docs/self-evolution/TOOLS.md`, "Over HTTP".

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::call::{self, Dialect, MAX_NAME, MAX_PARAMS};
use agent::grammar::{Grammar, Rule, DEFAULT_MAX};
use agent::{stream::Stream, Value};
use inference_core::constraint::ByteConstraint;
use openai_api::error::ApiError;
use openai_api::json;
use openai_api::reply::Reply;
use openai_api::request::ChatRequest;
use openai_api::tools::{Choice, MadeCall, Read, ReplyReader, Tool, ToolTurns, Tooling};

use crate::engine::{Engine, EngineError};

/// Bytes of one argument of a call the model is made to write.
const MAX_VALUE: usize = 2048;

/// How a tag begins that some model has a token for, after `<` or `</`.
/// Names that begin with `<|` are caught without being listed.
const TAGS: [&str; 14] = [
    "think",
    "image",
    "tools",
    "tool_call",
    "tool_response",
    "function",
    "parameter",
    "additional_tools",
    "tts_",
    "s>",
    "unk>",
    "pad>",
    "bos>",
    "eos>",
];

/// `text` with a backslash after the `<` of everything that could be read as a
/// special token. Doing it twice changes nothing more.
pub fn defuse(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, part) in text.split('<').enumerate() {
        if i > 0 {
            out.push('<');
            let name = part.strip_prefix('/').unwrap_or(part);
            if part.starts_with('|') || TAGS.iter().any(|t| name.starts_with(t)) {
                out.push('\\');
            }
        }
        out.push_str(part);
    }
    out
}

fn defused(value: &Value, depth: usize) -> Value {
    match value {
        Value::Text(t) => Value::Text(defuse(t)),
        Value::Array(a) if depth < json::MAX_DEPTH => {
            Value::Array(a.iter().map(|v| defused(v, depth + 1)).collect())
        }
        Value::Object(o) if depth < json::MAX_DEPTH => Value::Object(
            o.iter()
                .map(|(n, v)| (defuse(n), defused(v, depth + 1)))
                .collect(),
        ),
        Value::Array(_) | Value::Object(_) => Value::Null,
        other => other.clone(),
    }
}

/// The models that were taught tools write the XML form; others are asked for
/// JSON.
fn dialect(template: &str) -> Dialect {
    match template {
        "lfm3" | "chatml" => Dialect::XmlShort,
        _ => Dialect::Json,
    }
}

struct Offered(Dialect);

impl Tooling for Offered {
    fn describe(&self, tools: &[Tool]) -> String {
        let listed: Vec<String> = tools
            .iter()
            .map(|tool| {
                let mut out = String::new();
                tool.write_json(&mut out);
                defuse(&out)
            })
            .collect();
        call::describe_json(&listed, self.0)
    }

    fn call(&self, name: &str, arguments: &Value) -> String {
        let input = defused(arguments, 0);
        if self.0 == Dialect::Json {
            let mut out = String::from("{\"tool\": ");
            json::quote(&mut out, name);
            out.push_str(", \"arguments\": ");
            json::write(&mut out, &input);
            out.push('}');
            return out;
        }
        call::render(&call::Call {
            name: name.to_string(),
            input,
        })
    }

    fn result(&self, content: &str) -> String {
        call::response(&defuse(content))
    }

    fn system(&self, own: Option<&str>, tools: String) -> String {
        match own {
            Some(own) => format!("{tools}\n\n{}", defuse(own)),
            None => tools,
        }
    }

    fn can_force(&self) -> bool {
        self.0 != Dialect::Json
    }
}

/// The request as a model with the chat template `template` is given it.
pub fn turns(request: &ChatRequest, template: &str) -> Result<ToolTurns, ApiError> {
    let mut safe = request.clone();
    for message in &mut safe.messages {
        message.content = defuse(&message.content);
    }
    let offered = Offered(dialect(template));
    let mut turns = safe.turns_with(&offered)?;
    // Without tools to list, [`Tooling::system`] has not seen the client's.
    if !safe.tool_use.offered() {
        turns.system = turns.system.map(|s| defuse(&s));
    }
    Ok(turns)
}

/// Whether the request can be put to the model at all.
pub(crate) fn check(request: &ChatRequest, template: &str) -> Result<(), ApiError> {
    turns(request, template).map(drop)
}

const CANNOT_FORCE: ApiError = ApiError::invalid(
    "This server cannot make the model call these tools: use \"auto\" or \"none\".",
    Some("tool_choice"),
);

/// One call of `tool` in the XML form, its parameters in the schema's order,
/// those that are required not to be left out.
fn call_rule(tool: &Tool) -> Rule {
    let mut rules = Vec::new();
    rules.push(Rule::literal(&format!(
        "<tool_call>\n<function={}>\n",
        tool.name
    )));
    let schema = tool.parameters.as_ref();
    let required = |name: &str| match schema.and_then(|s| s.get("required")) {
        Some(Value::Array(a)) => a.iter().any(|v| v.text() == Some(name)),
        _ => false,
    };
    if let Some(Value::Object(properties)) = schema.and_then(|s| s.get("properties")) {
        // Only names the reader takes, and no more of them than it takes.
        let readable = |n: &str| {
            !n.is_empty()
                && n.len() <= MAX_NAME
                && n.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        };
        let mut optional = MAX_PARAMS.saturating_sub(
            properties
                .iter()
                .filter(|(n, _)| readable(n) && required(n))
                .count(),
        );
        let mut count = 0;
        for (name, _) in properties.iter().filter(|(n, _)| readable(n)) {
            let needed = required(name);
            if count >= MAX_PARAMS || (!needed && optional == 0) {
                continue;
            }
            let one = Rule::Sequence(alloc::vec![
                Rule::literal(&format!("<parameter={name}>\n")),
                Rule::until("\n</parameter>\n", MAX_VALUE),
            ]);
            count += 1;
            if needed {
                rules.push(one);
            } else {
                optional -= 1;
                rules.push(Rule::optional(one));
            }
        }
    }
    rules.push(Rule::literal("</function>\n</tool_call>"));
    Rule::Sequence(rules)
}

struct Held(Grammar);

impl ByteConstraint for Held {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.0.allows(bytes)
    }
    fn accept(&mut self, bytes: &[u8]) {
        self.0.accept(bytes);
    }
    fn may_end(&self) -> bool {
        self.0.may_end()
    }
    fn must_end(&self) -> bool {
        self.0.must_end()
    }
}

/// What the reply is held to for `required` and a named function: one call.
fn forced(request: &ChatRequest) -> Result<Option<Grammar>, ApiError> {
    let used = &request.tool_use;
    let named = match &used.choice {
        Choice::Required => None,
        Choice::Named(name) => Some(name),
        Choice::None | Choice::Auto => return Ok(None),
    };
    let calls = used
        .tools
        .iter()
        .filter(|t| named.is_none_or(|n| *n == t.name))
        .map(call_rule)
        .collect();
    Grammar::from_rule(&Rule::Alternative(calls), DEFAULT_MAX)
        .map(Some)
        .map_err(|_| CANNOT_FORCE)
}

/// [`Engine::start_messages`] for a request that has to do with tools.
pub(crate) fn start(
    engine: &mut dyn Engine,
    request: &ChatRequest,
    now_ns: u64,
) -> Result<Result<(), EngineError>, ApiError> {
    let turns = turns(request, engine.chat_template())?;
    if let Some(grammar) = forced(request)? {
        if !engine.constrain(Some(Box::new(Held(grammar)))) {
            return Err(CANNOT_FORCE);
        }
    }
    let history: Vec<(&str, &str)> = turns
        .history
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    Ok(engine.start_messages(turns.system.as_deref(), &history, &turns.last, now_ns))
}

struct Reader {
    stream: Stream,
    parallel: bool,
}

impl ReplyReader for Reader {
    fn push(&mut self, piece: &[u8]) -> String {
        self.stream.push(piece)
    }

    fn enough(&self) -> bool {
        self.stream.done() || (!self.parallel && self.stream.call_complete())
    }

    fn finish(&mut self) -> Read {
        match self.stream.finish() {
            call::Reply::Answer(text) => Read::Answer(text),
            call::Reply::Faulty(_) => Read::Faulty,
            call::Reply::Calls(calls) => Read::Calls(
                calls
                    .into_iter()
                    .map(|c| MadeCall {
                        name: c.name,
                        arguments: c.input,
                    })
                    .collect(),
            ),
        }
    }
}

/// Has `reply` read for calls, if the request offers tools.
pub(crate) fn read(reply: &mut Reply, request: &ChatRequest) {
    if request.tool_use.offered() {
        let reader = Reader {
            stream: Stream::new(),
            parallel: request.tool_use.parallel,
        };
        reply.read_calls(&request.tool_use, Box::new(reader));
    }
}
