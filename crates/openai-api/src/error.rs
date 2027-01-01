//! What is refused, as OpenAI says it. All text is fixed: nothing a client
//! sent comes back in an error.

use alloc::string::String;
use core::fmt::Write;

use crate::json::quote;

/// Seconds a busy client is told to wait.
pub const RETRY_AFTER_S: u32 = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub message: &'static str,
    pub param: Option<&'static str>,
    pub code: Option<&'static str>,
    /// For a `Retry-After` header, in seconds.
    pub retry_after: Option<u32>,
}

impl ApiError {
    const fn new(status: u16, kind: &'static str, message: &'static str) -> Self {
        Self {
            status,
            kind,
            message,
            param: None,
            code: None,
            retry_after: None,
        }
    }

    /// 400.
    pub const fn invalid(message: &'static str, param: Option<&'static str>) -> Self {
        let mut e = Self::new(400, "invalid_request_error", message);
        e.param = param;
        e
    }

    const fn coded(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    const fn later(mut self) -> Self {
        self.retry_after = Some(RETRY_AFTER_S);
        self
    }

    pub const fn unsupported(param: &'static str) -> Self {
        Self::invalid("This parameter is not supported here.", Some(param))
            .coded("unsupported_parameter")
    }

    pub const UNAUTHORIZED: Self =
        Self::new(401, "invalid_request_error", "Missing or wrong API key.")
            .coded("invalid_api_key");

    /// After several wrong keys in a row, for a while.
    pub const WRONG_KEYS: Self =
        Self::new(429, "invalid_request_error", "Too many wrong API keys.")
            .coded("invalid_api_key")
            .later();

    pub const FORBIDDEN: Self = Self::new(
        403,
        "invalid_request_error",
        "This API key may not do that.",
    )
    .coded("insufficient_permissions");

    pub const NO_ROUTE: Self = Self::new(404, "invalid_request_error", "Unknown URL.");

    pub const METHOD: Self = Self::new(405, "invalid_request_error", "Wrong method for this URL.");

    pub const NO_SUCH_MODEL: Self = {
        let mut e = Self::new(404, "invalid_request_error", "The model does not exist.")
            .coded("model_not_found");
        e.param = Some("model");
        e
    };

    /// The person at the phone has the model.
    pub const IN_USE: Self = Self::new(409, "server_error", "The phone's user is using the model.")
        .coded("model_in_use")
        .later();

    pub const QUEUE_FULL: Self =
        Self::new(429, "rate_limit_error", "Too many requests are waiting.")
            .coded("rate_limit_exceeded")
            .later();

    pub const TOO_LARGE: Self =
        Self::new(413, "invalid_request_error", "The request is too large.");

    pub const CONTEXT: Self = {
        let mut e = Self::invalid(
            "The messages do not fit the model's context.",
            Some("messages"),
        );
        e.code = Some("context_length_exceeded");
        e
    };

    pub const NO_MODEL: Self = Self::new(503, "server_error", "No model is loaded.")
        .coded("model_not_loaded")
        .later();

    pub const QUEUE_TIMEOUT: Self = Self::new(503, "server_error", "The request waited too long.")
        .coded("queue_timeout")
        .later();

    /// Too warm to go on, or to begin.
    pub const COOLING: Self = Self::new(
        503,
        "server_error",
        "The phone is too warm and stopped to cool down.",
    )
    .coded("cooling_down")
    .later();

    pub const INTERNAL: Self = Self::new(500, "server_error", "The model failed.");

    /// The body, and the data of an event in a stream.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"error\":{\"message\":");
        quote(&mut out, self.message);
        out.push_str(",\"type\":");
        quote(&mut out, self.kind);
        for (name, value) in [("param", self.param), ("code", self.code)] {
            let _ = write!(out, ",\"{name}\":");
            match value {
                Some(v) => quote(&mut out, v),
                None => out.push_str("null"),
            }
        }
        out.push_str("}}");
        out
    }
}
