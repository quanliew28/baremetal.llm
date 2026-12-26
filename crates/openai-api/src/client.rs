//! Asking a server the user configured. Off unless turned on. It builds the
//! request and reads the body of the answer; HTTP and TLS are the caller's.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use core::net::Ipv4Addr;

use crate::json::{self, quote, Value};
use crate::reply::{Finish, Usage};
use crate::request::{Message, Params, MAX_BODY};

/// Bytes of one endpoint URL.
pub const MAX_URL: usize = 512;
/// Bytes of the user's key for the server.
pub const MAX_REMOTE_KEY: usize = 512;
/// Bytes of a whole (not streamed) answer.
pub const MAX_RESPONSE: usize = 1024 * 1024;
/// Bytes of one event of a stream.
pub const MAX_EVENT: usize = 64 * 1024;
/// Bytes of text taken from one answer.
pub const MAX_TEXT: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientError {
    /// Remote inference is off, or no server is set.
    Off,
    BadEndpoint,
    /// Plain `http` goes to a private address only.
    NotPrivate,
    BadKey,
    TooLarge,
    /// The answer is not what an OpenAI-compatible server sends.
    BadAnswer,
    /// The stream ended before its end.
    Truncated,
    /// Redirects are not followed: they would send the chat somewhere else.
    Redirect,
    Unauthorized,
    NotFound,
    Busy,
    ContextTooLong,
    Refused(u16),
    Server(u16),
}

impl ClientError {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Off => "Remote inference is off.",
            Self::BadEndpoint => "The server's address is not valid.",
            Self::NotPrivate => "Without https the server must be on a private address.",
            Self::BadKey => "The server's key is not valid.",
            Self::TooLarge => "Too large.",
            Self::BadAnswer => "The server's answer was not understood.",
            Self::Truncated => "The server's answer was cut off.",
            Self::Redirect => "The server sent a redirect, which is not followed.",
            Self::Unauthorized => "The server did not accept the key.",
            Self::NotFound => "The server has no such model or address.",
            Self::Busy => "The server is busy.",
            Self::ContextTooLong => "The chat is too long for the server's model.",
            Self::Refused(_) => "The server refused the request.",
            Self::Server(_) => "The server failed.",
        }
    }
}

/// One server, from `http(s)://host[:port][/base]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    tls: bool,
    host: String,
    port: u16,
    /// Without a `/` at the end.
    base: String,
}

fn private(host: &str) -> bool {
    host.parse::<Ipv4Addr>()
        .is_ok_and(|a| a.is_private() || a.is_loopback() || a.is_link_local())
}

impl Endpoint {
    /// The base is the part before `/chat/completions`, mostly `/v1`.
    pub fn parse(url: &str) -> Result<Self, ClientError> {
        let bad = ClientError::BadEndpoint;
        let plain = |c: char| c.is_ascii_graphic() && !"@?#\\".contains(c);
        if url.len() > MAX_URL || !url.chars().all(plain) {
            return Err(bad);
        }
        let (scheme, rest) = url.split_once("://").ok_or(bad)?;
        let tls = match scheme {
            "https" => true,
            "http" => false,
            _ => return Err(bad),
        };
        let at = rest.find('/').unwrap_or(rest.len());
        let (authority, base) = rest.split_at(at);
        let (host, port) = match authority.split_once(':') {
            Some((host, port)) => (host, port.parse().ok().filter(|&p| p > 0).ok_or(bad)?),
            None => (authority, if tls { 443 } else { 80 }),
        };
        let name = |c: char| c.is_ascii_alphanumeric() || c == '.' || c == '-';
        if host.is_empty() || !host.chars().all(name) {
            return Err(bad);
        }
        // A name could point anywhere tomorrow, so it must be an address.
        if !tls && !private(host) {
            return Err(ClientError::NotPrivate);
        }
        Ok(Self {
            tls,
            host: host.into(),
            port,
            base: base.trim_end_matches('/').into(),
        })
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn tls(&self) -> bool {
        self.tls
    }
}

/// What to send with `POST`. It holds the key and the chat: never log it.
pub struct RemoteRequest {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
    /// All but `Host` and `Content-Length`.
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
}

impl core::fmt::Debug for RemoteRequest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "RemoteRequest({} bytes)", self.body.len())
    }
}

/// Off, and no server, until the user says otherwise.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RemotePolicy {
    enabled: bool,
    endpoint: Option<Endpoint>,
}

impl RemotePolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Another server is not the one the user agreed to: this turns it off.
    pub fn set_endpoint(&mut self, endpoint: Option<Endpoint>) {
        self.enabled = false;
        self.endpoint = endpoint;
    }

    /// The user's choice. Stays off without a server.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on && self.endpoint.is_some();
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn endpoint(&self) -> Option<&Endpoint> {
        self.endpoint.as_ref()
    }

    /// What the screen shows while it is on.
    pub fn label(&self) -> Option<&'static str> {
        match (self.enabled, &self.endpoint) {
            (true, Some(e)) if e.tls => Some("REMOTE"),
            (true, Some(_)) => Some("REMOTE, NOT ENCRYPTED"),
            _ => None,
        }
    }

    /// A chat request. Only what is passed here is sent.
    pub fn chat(
        &self,
        model: &str,
        messages: &[Message],
        params: &Params,
        key: Option<&str>,
    ) -> Result<RemoteRequest, ClientError> {
        let endpoint = match &self.endpoint {
            Some(e) if self.enabled => e,
            _ => return Err(ClientError::Off),
        };
        let mut headers = Vec::new();
        headers.push(("Content-Type", String::from("application/json")));
        if let Some(key) = key {
            let visible = key.bytes().all(|b| b.is_ascii_graphic());
            if key.is_empty() || key.len() > MAX_REMOTE_KEY || !visible {
                return Err(ClientError::BadKey);
            }
            headers.push(("Authorization", format!("Bearer {key}")));
        }
        let size: usize = messages.iter().map(|m| m.content.len()).sum();
        if size > MAX_BODY {
            return Err(ClientError::TooLarge);
        }
        Ok(RemoteRequest {
            tls: endpoint.tls,
            host: endpoint.host.clone(),
            port: endpoint.port,
            path: format!("{}/chat/completions", endpoint.base),
            headers,
            body: chat_body(model, messages, params)?,
        })
    }
}

fn chat_body(model: &str, messages: &[Message], params: &Params) -> Result<Vec<u8>, ClientError> {
    let mut out = String::from("{\"model\":");
    quote(&mut out, model);
    out.push_str(",\"messages\":[");
    for (i, m) in messages.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"role\":\"{}\",\"content\":", m.role.name());
        quote(&mut out, &m.content);
        out.push('}');
        // Escapes make text longer.
        if out.len() > MAX_BODY {
            return Err(ClientError::TooLarge);
        }
    }
    let _ = write!(out, "],\"stream\":{}", params.stream);
    if params.stream && params.include_usage {
        out.push_str(",\"stream_options\":{\"include_usage\":true}");
    }
    let numbers = [("temperature", params.temperature), ("top_p", params.top_p)];
    for (name, value) in numbers {
        if let Some(v) = value.filter(|v| v.is_finite()) {
            let _ = write!(out, ",\"{name}\":{v}");
        }
    }
    if let Some(n) = params.max_tokens {
        let _ = write!(out, ",\"max_tokens\":{n}");
    }
    if let Some(seed) = params.seed {
        let _ = write!(out, ",\"seed\":{seed}");
    }
    if !params.stop.is_empty() {
        out.push_str(",\"stop\":[");
        for (i, s) in params.stop.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            quote(&mut out, s);
        }
        out.push(']');
    }
    out.push('}');
    match out.len() <= MAX_BODY {
        true => Ok(out.into_bytes()),
        false => Err(ClientError::TooLarge),
    }
}

/// What came from the server.
#[derive(Clone, PartialEq, Eq)]
pub enum Received {
    Text(String),
    Usage(Usage),
    /// The answer is whole. Nothing comes after it.
    Done(Finish),
}

impl core::fmt::Debug for Received {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Text(t) => write!(f, "Text({} bytes)", t.len()),
            Self::Usage(u) => write!(f, "{u:?}"),
            Self::Done(r) => write!(f, "Done({r:?})"),
        }
    }
}

/// Reads the body of an answer, fed in any pieces.
pub struct ResponseReader {
    status: u16,
    stream: bool,
    /// A whole body, or the line being read.
    buffer: Vec<u8>,
    /// The data lines of the event being read.
    event: Vec<u8>,
    /// The last byte was `\r`, which a `\n` may follow.
    cr: bool,
    text: usize,
    finish: Option<Finish>,
    done: bool,
    failed: Option<ClientError>,
}

impl core::fmt::Debug for ResponseReader {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ResponseReader({})", self.status)
    }
}

/// What a failed status says. Of the server's words only the code is used.
fn status_error(status: u16, body: &[u8]) -> ClientError {
    let code = json::parse(body).ok();
    let code = code.as_ref().and_then(|v| v.get("error")?.get("code"));
    if code.and_then(Value::text) == Some("context_length_exceeded") {
        return ClientError::ContextTooLong;
    }
    match status {
        300..=399 => ClientError::Redirect,
        401 | 403 => ClientError::Unauthorized,
        404 => ClientError::NotFound,
        409 | 429 | 503 => ClientError::Busy,
        413 => ClientError::TooLarge,
        400..=499 => ClientError::Refused(status),
        _ => ClientError::Server(status),
    }
}

fn finish_of(choice: &Value) -> Option<Finish> {
    match choice.get("finish_reason")?.text()? {
        "length" => Some(Finish::Length),
        _ => Some(Finish::Stop),
    }
}

fn usage_of(value: &Value) -> Option<Usage> {
    let count = |name| match value.get("usage")?.get(name)? {
        Value::Int(n) => u64::try_from(*n).ok(),
        _ => None,
    };
    Some(Usage {
        prompt: count("prompt_tokens")?,
        completion: count("completion_tokens")?,
    })
}

fn first_choice(value: &Value) -> Option<&Value> {
    match value.get("choices")? {
        Value::Array(a) => a.first(),
        _ => None,
    }
}

impl ResponseReader {
    /// `stream` as it was asked for.
    pub fn new(status: u16, stream: bool) -> Self {
        Self {
            status,
            stream: stream && status == 200,
            buffer: Vec::new(),
            event: Vec::new(),
            cr: false,
            text: 0,
            finish: None,
            done: false,
            failed: None,
        }
    }

    /// More of the body. After an error there is nothing more to do.
    pub fn push(&mut self, bytes: &[u8], out: &mut Vec<Received>) -> Result<(), ClientError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        let result = match self.stream {
            true => self.lines(bytes, out),
            false => self.keep(bytes),
        };
        result.inspect_err(|&e| self.failed = Some(e))
    }

    fn keep(&mut self, bytes: &[u8]) -> Result<(), ClientError> {
        if bytes.len() > MAX_RESPONSE - self.buffer.len() {
            return Err(ClientError::TooLarge);
        }
        self.buffer
            .try_reserve(bytes.len())
            .map_err(|_| ClientError::TooLarge)?;
        self.buffer.extend_from_slice(bytes);
        Ok(())
    }

    fn lines(&mut self, bytes: &[u8], out: &mut Vec<Received>) -> Result<(), ClientError> {
        for &b in bytes {
            if self.done {
                break;
            }
            let after_cr = core::mem::replace(&mut self.cr, b == b'\r');
            match b {
                b'\n' if after_cr => {}
                b'\r' | b'\n' => self.line(out)?,
                _ if self.buffer.len() + self.event.len() >= MAX_EVENT => {
                    return Err(ClientError::TooLarge)
                }
                _ => self.buffer.push(b),
            }
        }
        Ok(())
    }

    fn line(&mut self, out: &mut Vec<Received>) -> Result<(), ClientError> {
        let line = core::mem::take(&mut self.buffer);
        if line.is_empty() {
            let event = core::mem::take(&mut self.event);
            return match event.strip_suffix(b"\n") {
                Some(data) => self.dispatch(data, out),
                None => Ok(()),
            };
        }
        if let Some(data) = line.strip_prefix(b"data:") {
            self.event
                .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
            self.event.push(b'\n');
        }
        Ok(())
    }

    fn dispatch(&mut self, data: &[u8], out: &mut Vec<Received>) -> Result<(), ClientError> {
        if data == b"[DONE]" {
            self.done = true;
            out.push(Received::Done(self.finish.unwrap_or(Finish::Stop)));
            return Ok(());
        }
        let value = json::parse(data).map_err(|_| ClientError::BadAnswer)?;
        if value.get("error").is_some() {
            return Err(status_error(500, data));
        }
        if let Some(usage) = usage_of(&value) {
            out.push(Received::Usage(usage));
        }
        if let Some(choice) = first_choice(&value) {
            let delta = choice.get("delta").and_then(|d| d.get("content"));
            if let Some(text) = delta.and_then(Value::text) {
                self.take(text, out)?;
            }
            self.finish = finish_of(choice).or(self.finish);
        }
        Ok(())
    }

    fn take(&mut self, text: &str, out: &mut Vec<Received>) -> Result<(), ClientError> {
        if text.len() > MAX_TEXT - self.text {
            return Err(ClientError::TooLarge);
        }
        self.text += text.len();
        if !text.is_empty() {
            out.push(Received::Text(text.into()));
        }
        Ok(())
    }

    /// The body is over.
    pub fn end(&mut self, out: &mut Vec<Received>) -> Result<(), ClientError> {
        if let Some(error) = self.failed {
            return Err(error);
        }
        if self.status != 200 {
            return Err(status_error(self.status, &self.buffer));
        }
        if self.stream {
            // Some servers close without `[DONE]` after the finish reason.
            return match (self.done, self.finish) {
                (true, _) => Ok(()),
                (false, Some(finish)) => {
                    self.done = true;
                    out.push(Received::Done(finish));
                    Ok(())
                }
                (false, None) => Err(ClientError::Truncated),
            };
        }
        let body = core::mem::take(&mut self.buffer);
        let value = json::parse(&body).map_err(|_| ClientError::BadAnswer)?;
        let choice = first_choice(&value).ok_or(ClientError::BadAnswer)?;
        let content = choice.get("message").and_then(|m| m.get("content"));
        self.take(content.and_then(Value::text).unwrap_or_default(), out)?;
        if let Some(usage) = usage_of(&value) {
            out.push(Received::Usage(usage));
        }
        out.push(Received::Done(finish_of(choice).unwrap_or(Finish::Stop)));
        Ok(())
    }
}
