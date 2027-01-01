//! The OpenAI-compatible API on the page's port: `/health` and `/v1/*`, with
//! its own key. The wire format is [`openai_api`]'s and the model's side is
//! [`Model`]'s; here are the key, and what a connection keeps.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

pub use openai_api::error::ApiError;
use openai_api::key::{ApiKey, Keys, Scopes, KEY_BYTES};
pub use openai_api::part::{ApiHead, ApiPart};
pub use openai_api::route::Route;
pub use openai_api::schedule::JobId;

use crate::http;

/// Who has the model. On the phone these are the App's four calls.
pub trait Model {
    /// `/health` and the lists of models.
    fn get(&mut self, route: &Route) -> Result<String, ApiError>;
    /// A request for the model; its answer comes from [`Self::take`].
    fn post(&mut self, route: &Route, body: &[u8]) -> Result<JobId, ApiError>;
    /// What is new of an answer. `None`: there is no such job.
    fn take(&mut self, id: JobId) -> Option<ApiPart>;
    /// The client is gone.
    fn cancel(&mut self, id: JobId);
}

/// Fills all of it from a real random source, or says that it cannot.
pub type Random = fn(&mut [u8]) -> bool;

/// Whether the API is allowed at all, and the key. Kept in memory only.
#[derive(Default)]
pub(crate) struct Gate {
    random: Option<Random>,
    on: bool,
    keys: Keys,
    made: Option<usize>,
    /// Jobs whose client went, to be told to the model.
    pub gone: Vec<JobId>,
}

impl Gate {
    /// The API can be switched on; `random` makes its keys.
    pub fn offer(&mut self, random: Random) {
        self.random = Some(random);
    }

    /// The key stays when it is off, and lets nobody in.
    pub fn turn(&mut self, on: bool) {
        self.on = on;
    }

    /// Lets in who has the key with this SHA-256, in the place of any before.
    pub fn keep(&mut self, digest: [u8; 32]) {
        self.revoke();
        let key = ApiKey::from_stored(digest, Scopes::INFERENCE);
        self.made = self.keys.add(key);
    }

    pub fn allowed(&self) -> bool {
        self.on && self.random.is_some()
    }

    /// A new key in the place of any before. It is shown once, here.
    pub fn make(&mut self) -> Result<String, &'static str> {
        let random = self.random.ok_or("There is no API.")?;
        let mut bytes = [0; KEY_BYTES];
        if !random(&mut bytes) {
            return Err("There are no random numbers, so no key is made.");
        }
        self.revoke();
        let (secret, key) = ApiKey::new(bytes, Scopes::INFERENCE);
        let mut print = String::new();
        for b in key.stored().0 {
            print.push_str(&format!("{b:02x}"));
        }
        self.made = self.keys.add(key);
        Ok(format!(
            "{{\"key\":\"{}\",\"sha256\":\"{print}\"}}",
            secret.reveal()
        ))
    }

    pub fn revoke(&mut self) {
        if let Some(slot) = self.made.take() {
            self.keys.revoke(slot);
        }
    }

    pub fn has_key(&self) -> bool {
        self.made.is_some()
    }

    /// Which request this is, if its key lets it in.
    pub fn admit(
        &self,
        method: &str,
        path: &str,
        authorization: Option<&str>,
    ) -> Result<Route, ApiError> {
        let route = openai_api::route::route(method, path)?;
        if route.needs_key() {
            self.keys.check(authorization, Scopes::INFERENCE)?;
        }
        Ok(route)
    }
}

/// Whether `path` is the API's.
pub(crate) fn owns(path: &str) -> bool {
    path == "/health" || path.starts_with("/v1/")
}

/// The longest body that a request to `path` may have.
pub(crate) fn body_limit(path: &str) -> usize {
    match path {
        "/v1/chat/completions" | "/v1/completions" => openai_api::request::MAX_BODY,
        _ => http::MAX_BODY,
    }
}

/// A request that waits for the model.
pub(crate) struct Call {
    pub route: Route,
    pub body: Vec<u8>,
}

/// An answer on its way.
pub(crate) struct Stream {
    pub id: JobId,
    pub out: Vec<u8>,
    pub at: usize,
    /// The model has given all of it.
    pub ended: bool,
}

impl Stream {
    pub fn new(id: JobId) -> Self {
        Self {
            id,
            out: Vec::new(),
            at: 0,
            ended: false,
        }
    }

    /// Put the next part in the place of what was sent. An answer that came
    /// whole says how long it is; a stream ends with its connection.
    pub fn fill(&mut self, part: ApiPart) {
        self.at = 0;
        self.ended = part.end;
        self.out = match part.head {
            None => part.body,
            Some(head) => {
                let length = part.end.then_some(part.body.len() as u64);
                let mut out = head_of(head, length);
                out.extend_from_slice(&part.body);
                out
            }
        };
    }
}

/// A web page from elsewhere may read the answers: without the key it gets
/// none, and a browser adds no key by itself.
const ANY_ORIGIN: &str =
    "Access-Control-Allow-Origin: *\r\nAccess-Control-Expose-Headers: Retry-After\r\n";

/// The answer to a browser that asks whether a page from elsewhere may send a
/// request with a key.
pub(crate) fn preflight() -> Vec<u8> {
    let extra = format!(
        "{ANY_ORIGIN}Access-Control-Allow-Methods: GET, POST\r\n\
         Access-Control-Allow-Headers: *, Authorization\r\n\
         Access-Control-Allow-Private-Network: true\r\n\
         Access-Control-Max-Age: 600\r\n"
    );
    http::response_head(204, "text/plain", 0, &extra)
}

fn head_of(head: ApiHead, length: Option<u64>) -> Vec<u8> {
    let extra = head
        .retry_after
        .map_or(String::new(), |s| format!("Retry-After: {s}\r\n"));
    let extra = extra + ANY_ORIGIN;
    match length {
        Some(n) => http::response_head(head.status, head.content_type, n, &extra),
        None => http::stream_head(head.status, head.content_type, &extra),
    }
}

pub(crate) fn json(status: u16, body: &str, retry_after: Option<u32>) -> Vec<u8> {
    let head = ApiHead {
        status,
        content_type: openai_api::reply::JSON,
        retry_after,
    };
    let mut out = head_of(head, Some(body.len() as u64));
    out.extend_from_slice(body.as_bytes());
    out
}

/// For the phone's own page alone.
pub(crate) fn own(status: u16, body: &str) -> Vec<u8> {
    let mut out = http::response_head(status, openai_api::reply::JSON, body.len() as u64, "");
    out.extend_from_slice(body.as_bytes());
    out
}

pub(crate) fn refused(error: ApiError) -> Vec<u8> {
    json(error.status, &error.to_json(), error.retry_after)
}
