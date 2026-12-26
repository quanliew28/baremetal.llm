//! Which URL is which.

use alloc::string::String;
use alloc::vec::Vec;

use crate::error::ApiError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    /// The only one without a key.
    Health,
    Models,
    Model(String),
    Chat,
    Completions,
}

impl Route {
    pub fn needs_key(&self) -> bool {
        *self != Self::Health
    }
}

/// `%xx` undone. `None`: broken, or not UTF-8.
fn decode(text: &str) -> Option<String> {
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    while let Some(b) = bytes.next() {
        if b != b'%' {
            out.push(b);
            continue;
        }
        let mut hex = || char::from(bytes.next()?).to_digit(16);
        out.push((hex()? * 16 + hex()?) as u8);
    }
    String::from_utf8(out).ok()
}

/// `target` is the request's, query and all.
pub fn route(method: &str, target: &str) -> Result<Route, ApiError> {
    let path = target.split('?').next().unwrap_or_default();
    let (route, wanted) = match path {
        "/health" => (Route::Health, "GET"),
        "/v1/models" => (Route::Models, "GET"),
        "/v1/chat/completions" => (Route::Chat, "POST"),
        "/v1/completions" => (Route::Completions, "POST"),
        _ => {
            let id = path.strip_prefix("/v1/models/").and_then(decode);
            match id.filter(|id| !id.is_empty()) {
                Some(id) => (Route::Model(id), "GET"),
                None => return Err(ApiError::NO_ROUTE),
            }
        }
    };
    match method == wanted {
        true => Ok(route),
        false => Err(ApiError::METHOD),
    }
}
