//! The answer: whole, or as server-sent events while the model writes.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use crate::error::ApiError;
use crate::json::{self, quote};
use crate::request::Params;
use crate::tools::{self, Choice, MadeCall, Read, ReplyReader, Tool, ToolUse};

/// Bytes of text in one answer; the reply ends there with `length`.
pub const MAX_ANSWER: usize = 256 * 1024;

pub const JSON: &str = "application/json";
pub const EVENTS: &str = "text/event-stream";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// The model ended, or a stop sequence came.
    Stop,
    /// The token limit, or the context was full while writing.
    Length,
}

impl Finish {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

/// Tokens of one job.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub prompt: u64,
    pub completion: u64,
}

impl Usage {
    fn write(self, out: &mut String) {
        let total = self.prompt.saturating_add(self.completion);
        let _ = write!(
            out,
            "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{total}}}",
            self.prompt, self.completion
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Chat,
    Text,
}

/// Cuts a stream of bytes into text that may be sent: whole characters, and
/// nothing that is or may become a stop sequence.
struct Filter {
    stops: Vec<String>,
    /// Of a character that is not whole yet.
    bytes: Vec<u8>,
    /// May be the beginning of a stop sequence.
    held: String,
    stopped: bool,
}

impl Filter {
    /// The text that `piece` sets free, onto `out`.
    fn push(&mut self, piece: &[u8], out: &mut String) {
        if self.stopped {
            return;
        }
        self.bytes.extend_from_slice(piece);
        let mut used = 0;
        for chunk in self.bytes.utf8_chunks() {
            self.held.push_str(chunk.valid());
            used += chunk.valid().len();
            let bad = chunk.invalid();
            if bad.is_empty() {
                continue;
            }
            // Only the end may be unfinished; the rest is just wrong.
            let at_end = used + bad.len() == self.bytes.len();
            if at_end && core::str::from_utf8(bad).is_err_and(|e| e.error_len().is_none()) {
                break;
            }
            self.held.push('\u{fffd}');
            used += bad.len();
        }
        self.bytes.drain(..used);
        self.cut(out);
    }

    fn cut(&mut self, out: &mut String) {
        // The stop that is complete first; of two, the longer one. So the
        // result does not depend on how the text was cut into pieces.
        let found = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()).map(|at| (at + s.len(), at)))
            .min();
        if let Some((_, at)) = found {
            out.push_str(&self.held[..at]);
            self.held.clear();
            self.bytes.clear();
            self.stopped = true;
            return;
        }
        let keep = self.held.char_indices().map(|(at, _)| at).find(|&at| {
            let tail = &self.held[at..];
            self.stops.iter().any(|s| s.starts_with(tail))
        });
        let free = keep.unwrap_or(self.held.len());
        out.push_str(&self.held[..free]);
        self.held.drain(..free);
    }

    /// At the end of the reply nothing can become a stop sequence.
    fn flush(&mut self, out: &mut String) {
        out.push_str(&self.held);
        self.held.clear();
        if !self.bytes.is_empty() {
            out.push('\u{fffd}');
            self.bytes.clear();
        }
    }
}

/// What a reply that may call tools keeps.
struct Calling {
    reader: Box<dyn ReplyReader>,
    tools: Vec<Tool>,
    choice: Choice,
    parallel: bool,
    /// All that the model wrote, up to [`MAX_ANSWER`].
    raw: String,
    /// What of it was given out.
    sent: String,
}

/// One answer being made. Call [`Reply::start`], [`Reply::push`] for every
/// piece the model writes, then [`Reply::finish`] or [`Reply::fail`].
pub struct Reply {
    kind: Kind,
    number: u64,
    created: u64,
    model: String,
    stream: bool,
    include_usage: bool,
    filter: Filter,
    /// Bytes of text let through.
    length: usize,
    /// The text of a whole answer.
    whole: String,
    full: bool,
    calling: Option<Calling>,
}

impl core::fmt::Debug for Reply {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Reply({} bytes)", self.length)
    }
}

impl Reply {
    /// `number` makes the id; `created` is unix seconds, 0 if not known.
    pub fn new(kind: Kind, number: u64, created: u64, model: &str, params: &Params) -> Self {
        Self {
            kind,
            number,
            created,
            model: model.into(),
            stream: params.stream,
            include_usage: params.stream && params.include_usage,
            filter: Filter {
                stops: params.stop.clone(),
                bytes: Vec::new(),
                held: String::new(),
                stopped: false,
            },
            length: 0,
            whole: String::new(),
            full: false,
            calling: None,
        }
    }

    /// Reads the reply for tool calls, if `used` offers tools. Only for a
    /// chat, before the first [`Self::push`].
    pub fn read_calls(&mut self, used: &ToolUse, reader: Box<dyn ReplyReader>) {
        if self.kind == Kind::Chat && used.offered() {
            self.calling = Some(Calling {
                reader,
                tools: used.tools.clone(),
                choice: used.choice.clone(),
                parallel: used.parallel,
                raw: String::new(),
                sent: String::new(),
            });
        }
    }

    /// Text of the model, past the stop sequences.
    fn take(&mut self, text: &str, out: &mut Vec<u8>) {
        let Some(calling) = &mut self.calling else {
            return self.send(text, out);
        };
        let mut end = text.len().min(MAX_ANSWER - calling.raw.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        self.full |= end < text.len();
        calling.raw.push_str(&text[..end]);
        let free = calling.reader.push(&text.as_bytes()[..end]);
        calling.sent.push_str(&free);
        self.send(&free, out);
    }

    pub fn content_type(&self) -> &'static str {
        match self.stream {
            true => EVENTS,
            false => JSON,
        }
    }

    /// The first event of a chat stream: who speaks.
    pub fn start(&mut self, out: &mut Vec<u8>) {
        if self.stream && self.kind == Kind::Chat {
            let delta = "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}";
            self.event(out, delta, None);
        }
    }

    /// A piece the model wrote (one token), which may end inside a character.
    /// `false`: the answer is complete, stop the model and [`Reply::finish`].
    pub fn push(&mut self, piece: &[u8], out: &mut Vec<u8>) -> bool {
        if self.full || self.filter.stopped {
            return false;
        }
        let mut text = String::new();
        self.filter.push(piece, &mut text);
        self.take(&text, out);
        let enough = self.calling.as_ref().is_some_and(|c| c.reader.enough());
        !self.full && !self.filter.stopped && !enough
    }

    fn send(&mut self, text: &str, out: &mut Vec<u8>) {
        let mut end = text.len().min(MAX_ANSWER - self.length);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        self.full |= end < text.len();
        let text = &text[..end];
        if text.is_empty() {
            return;
        }
        self.length += text.len();
        if !self.stream {
            self.whole.push_str(text);
            return;
        }
        let mut body = String::new();
        match self.kind {
            Kind::Chat => {
                body.push_str("\"delta\":{\"content\":");
                quote(&mut body, text);
                body.push('}');
            }
            Kind::Text => {
                body.push_str("\"text\":");
                quote(&mut body, text);
            }
        }
        self.event(out, &body, None);
    }

    /// Everything before `choices`.
    fn head(&self) -> String {
        let (prefix, object) = match (self.kind, self.stream) {
            (Kind::Chat, false) => ("chatcmpl", "chat.completion"),
            (Kind::Chat, true) => ("chatcmpl", "chat.completion.chunk"),
            (Kind::Text, _) => ("cmpl", "text_completion"),
        };
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"id\":\"{prefix}-{}\",\"object\":\"{object}\",\"created\":{},\"model\":",
            self.number, self.created
        );
        quote(&mut out, &self.model);
        out
    }

    fn event(&self, out: &mut Vec<u8>, body: &str, finish: Option<&str>) {
        let mut json = self.head();
        let _ = write!(
            json,
            ",\"choices\":[{{\"index\":0,{body},\"logprobs\":null,\"finish_reason\":"
        );
        match finish {
            Some(f) => quote(&mut json, f),
            None => json.push_str("null"),
        }
        json.push_str("}]");
        if self.include_usage {
            json.push_str(",\"usage\":null");
        }
        json.push('}');
        data(out, &json);
    }

    /// The end. `finish` is what the model says; a stop sequence or a full
    /// answer overrules it. Writes the last events, or the whole body.
    pub fn finish(mut self, finish: Finish, usage: Usage, out: &mut Vec<u8>) {
        if !self.full && !self.filter.stopped {
            let mut text = String::new();
            self.filter.flush(&mut text);
            self.take(&text, out);
        }
        let calls = self.close(out);
        let finish = match (self.filter.stopped, self.full) {
            (true, _) => Finish::Stop,
            (_, true) => Finish::Length,
            _ => finish,
        };
        let finish = match calls.is_empty() {
            true => finish.name(),
            false => "tool_calls",
        };
        if !self.stream {
            return self.write_whole(&calls, finish, usage, out);
        }
        for (i, call) in calls.iter().enumerate() {
            self.call_events(i, call, out);
        }
        let body = match self.kind {
            Kind::Chat => "\"delta\":{}",
            Kind::Text => "\"text\":\"\"",
        };
        self.event(out, body, Some(finish));
        if self.include_usage {
            let mut json = self.head();
            json.push_str(",\"choices\":[],\"usage\":");
            usage.write(&mut json);
            json.push('}');
            data(out, &json);
        }
        data(out, "[DONE]");
    }

    /// The calls of the reply. If it has none, or faulty ones, the text that
    /// was held back is sent instead.
    fn close(&mut self, out: &mut Vec<u8>) -> Vec<MadeCall> {
        let Some(mut c) = self.calling.take() else {
            return Vec::new();
        };
        let text = match c.reader.finish() {
            Read::Calls(calls) => match tools::accept(calls, &c.tools, &c.choice, c.parallel) {
                Some(calls) => return calls,
                None => c.raw,
            },
            Read::Answer(text) => text,
            Read::Faulty => c.raw,
        };
        let rest = text.strip_prefix(c.sent.as_str()).unwrap_or(&text);
        self.send(rest, out);
        Vec::new()
    }

    /// The two deltas of a call: what it is, then its arguments.
    fn call_events(&self, index: usize, call: &MadeCall, out: &mut Vec<u8>) {
        let mut body = String::new();
        let _ = write!(body, "\"delta\":{{\"tool_calls\":[{{\"index\":{index},");
        tools::write_call(&mut body, self.number, index, &call.name, "");
        body.push_str("}]}");
        self.event(out, &body, None);
        let mut arguments = String::new();
        json::write(&mut arguments, &call.arguments);
        body.clear();
        let _ = write!(
            body,
            "\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":"
        );
        quote(&mut body, &arguments);
        body.push_str("}}]}");
        self.event(out, &body, None);
    }

    fn write_whole(&self, calls: &[MadeCall], finish: &str, usage: Usage, out: &mut Vec<u8>) {
        let mut json = self.head();
        json.push_str(",\"choices\":[{\"index\":0,");
        match self.kind {
            Kind::Chat => {
                json.push_str("\"message\":{\"role\":\"assistant\",\"content\":");
                match !calls.is_empty() && self.whole.trim().is_empty() {
                    true => json.push_str("null"),
                    false => quote(&mut json, &self.whole),
                }
                for (i, call) in calls.iter().enumerate() {
                    json.push_str(match i {
                        0 => ",\"tool_calls\":[{",
                        _ => ",{",
                    });
                    let mut arguments = String::new();
                    json::write(&mut arguments, &call.arguments);
                    tools::write_call(&mut json, self.number, i, &call.name, &arguments);
                    json.push('}');
                }
                if !calls.is_empty() {
                    json.push(']');
                }
                json.push('}');
            }
            Kind::Text => {
                json.push_str("\"text\":");
                quote(&mut json, &self.whole);
            }
        }
        let _ = write!(
            json,
            ",\"logprobs\":null,\"finish_reason\":\"{finish}\"}}],\"usage\":"
        );
        usage.write(&mut json);
        json.push('}');
        out.extend_from_slice(json.as_bytes());
    }

    /// The reply failed after it began. A stream gets the error as an event
    /// and no `[DONE]`; a whole answer is the error's body, with its status.
    pub fn fail(self, error: ApiError, out: &mut Vec<u8>) {
        match self.stream {
            true => data(out, &error.to_json()),
            false => out.extend_from_slice(error.to_json().as_bytes()),
        }
    }
}

fn data(out: &mut Vec<u8>, json: &str) {
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(json.as_bytes());
    out.extend_from_slice(b"\n\n");
}

/// The body of `GET /health`.
pub fn health(model_loaded: bool, busy: bool) -> String {
    let mut out = String::new();
    let _ = write!(
        out,
        "{{\"status\":\"ok\",\"model_loaded\":{model_loaded},\"busy\":{busy}}}"
    );
    out
}

fn model_into(out: &mut String, id: &str) {
    out.push_str("{\"id\":");
    quote(out, id);
    out.push_str(",\"object\":\"model\",\"created\":0,\"owned_by\":\"device\"}");
}

/// The body of `GET /v1/models`: the models that can be asked for now.
pub fn models(ids: &[&str]) -> String {
    let mut out = String::from("{\"object\":\"list\",\"data\":[");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        model_into(&mut out, id);
    }
    out.push_str("]}");
    out
}

/// The body of `GET /v1/models/{id}`.
pub fn model(ids: &[&str], wanted: &str) -> Result<String, ApiError> {
    if !ids.contains(&wanted) {
        return Err(ApiError::NO_SUCH_MODEL);
    }
    let mut out = String::new();
    model_into(&mut out, wanted);
    Ok(out)
}
