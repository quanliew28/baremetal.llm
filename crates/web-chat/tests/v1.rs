//! The OpenAI-compatible API's routes, key and streams, over the simulated
//! wire, with a model that says what it is told. HOST TESTED.

mod common;

use std::collections::VecDeque;

use common::*;
use smoltcp::socket::tcp;
use web_chat::v1::{ApiError, ApiHead, ApiPart, JobId, Model, Route};

/// Parts to be given, per job; what was asked and cancelled.
#[derive(Default)]
struct Fake {
    posted: Vec<(Route, Vec<u8>)>,
    parts: VecDeque<ApiPart>,
    refuse: Option<ApiError>,
    cancelled: Vec<JobId>,
    open: Vec<JobId>,
}

impl Model for Fake {
    fn get(&mut self, route: &Route) -> Result<String, ApiError> {
        Ok(format!("{route:?}"))
    }
    fn post(&mut self, route: &Route, body: &[u8]) -> Result<JobId, ApiError> {
        if let Some(e) = self.refuse {
            return Err(e);
        }
        self.posted.push((route.clone(), body.to_vec()));
        let id = JobId(self.posted.len() as u64);
        self.open.push(id);
        Ok(id)
    }
    fn take(&mut self, id: JobId) -> Option<ApiPart> {
        self.open.contains(&id).then_some(())?;
        let part = self.parts.pop_front().unwrap_or_default();
        if part.end {
            self.open.retain(|i| *i != id);
        }
        Some(part)
    }
    fn cancel(&mut self, id: JobId) {
        self.cancelled.push(id);
        self.open.retain(|i| *i != id);
    }
}

fn counting(out: &mut [u8]) -> bool {
    out.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
    true
}

struct Api {
    pair: Pair,
    model: Fake,
    key: String,
}

const HOST: &str = "Host: 192.168.77.1\r\n";

impl Api {
    /// Allowed, and with a key made on the page.
    fn new() -> Self {
        let mut api = Self::allowed(counting);
        let (status, body) = api.ask(&post("/api/key", "new"));
        assert_eq!(status, 200, "{body}");
        api.key = body
            .strip_prefix("{\"key\":\"")
            .and_then(|b| b.split_once('"'))
            .unwrap()
            .0
            .into();
        api
    }

    fn allowed(random: fn(&mut [u8]) -> bool) -> Self {
        let mut pair = Pair::new(0);
        pair.server.allow_api(random);
        Self {
            pair,
            model: Fake::default(),
            key: String::new(),
        }
    }

    fn step(&mut self) {
        self.pair.step();
        self.pair.server.serve_api(&mut self.model, self.pair.now);
    }

    fn pass(&mut self, ms: u64) {
        for _ in 0..ms / 10 {
            self.step();
        }
    }

    fn send(&mut self, request: &str) -> smoltcp::iface::SocketHandle {
        let h = self.pair.open();
        let bytes = request.as_bytes();
        let mut at = 0;
        for _ in 0..100_000 {
            let s = self.pair.sockets.get_mut::<tcp::Socket>(h);
            if s.can_send() {
                at += s.send_slice(&bytes[at..]).unwrap();
            }
            if at == bytes.len() || !s.may_send() {
                return h;
            }
            self.step();
        }
        panic!("stuck after {at}");
    }

    /// Until the server closes: status, head and body.
    fn end(&mut self, h: smoltcp::iface::SocketHandle) -> (u16, String, String) {
        let mut got = Vec::new();
        for _ in 0..20_000 {
            self.step();
            got.extend(self.pair.read(h));
            if !self.pair.sockets.get_mut::<tcp::Socket>(h).may_recv() {
                self.pair.sockets.get_mut::<tcp::Socket>(h).close();
                self.pass(200);
                self.pair.sockets.remove(h);
                let (status, head, body) = split(&got).expect("an answer");
                return (status, head, String::from_utf8(body).unwrap());
            }
        }
        panic!("no end");
    }

    fn ask(&mut self, request: &str) -> (u16, String) {
        let h = self.send(request);
        let (status, _, body) = self.end(h);
        (status, body)
    }

    fn request(&self, method: &str, path: &str, extra: &str, body: &str) -> String {
        let length = match method {
            "POST" => format!("Content-Length: {}\r\n", body.len()),
            _ => String::new(),
        };
        format!(
            "{method} {path} HTTP/1.1\r\n{HOST}Authorization: Bearer {}\r\n{length}{extra}\r\n{body}",
            self.key
        )
    }

    fn chat(&mut self, body: &str) -> smoltcp::iface::SocketHandle {
        let request = self.request("POST", "/v1/chat/completions", "", body);
        self.send(&request)
    }
}

fn head(content_type: &'static str) -> Option<ApiHead> {
    Some(ApiHead {
        status: 200,
        content_type,
        retry_after: None,
    })
}

fn part(head: Option<ApiHead>, body: &str, end: bool) -> ApiPart {
    ApiPart {
        head,
        body: body.into(),
        end,
    }
}

#[test]
fn off_unless_allowed() {
    let mut p = Pair::new(0);
    for path in ["/health", "/v1/models"] {
        let (status, _) = p.ask(&format!("GET {path} HTTP/1.1\r\n{HOST}\r\n"));
        assert_eq!(status, 404, "{path}");
    }
    let (status, body) = p.ask(&get("/api/key", CODE));
    assert_eq!(
        (status, body.as_str()),
        (200, r#"{"allowed":false,"made":false,"wifi":null}"#)
    );
    assert_eq!(p.ask(&post("/api/key", "new")).0, 409);
}

#[test]
fn a_key_is_made_on_the_page_with_the_code_and_can_be_revoked() {
    let mut api = Api::allowed(counting);
    let health = format!("GET /health HTTP/1.1\r\n{HOST}\r\n");
    assert_eq!(api.ask(&health), (200, "Health".into()));
    let models = api.request("GET", "/v1/models", "", "");
    assert_eq!(api.ask(&models).0, 401);
    // Not without the code, and not for a page from elsewhere.
    let bare = format!("POST /api/key HTTP/1.1\r\n{HOST}Content-Length: 3\r\n\r\nnew");
    assert_eq!(api.ask(&bare).0, 401);
    let foreign = post("/api/key", "new").replace(
        "Content-Length",
        "Origin: http://evil.test\r\nContent-Length",
    );
    assert_eq!(api.ask(&foreign).0, 403);

    let mut api = Api::new();
    assert!(
        api.key.starts_with("bml-") && api.key.len() == 52,
        "{}",
        api.key
    );
    let models = api.request("GET", "/v1/models", "", "");
    assert_eq!(api.ask(&models), (200, "Models".into()));
    let one = api.request("GET", "/v1/models/m%201", "", "");
    assert_eq!(api.ask(&one), (200, "Model(\"m 1\")".into()));
    // The code is no key, and the key is no code.
    let coded = format!("GET /v1/models HTTP/1.1\r\n{HOST}X-Code: {CODE}\r\n\r\n");
    assert_eq!(api.ask(&coded).0, 401);
    let keyed = format!(
        "GET /api/chats HTTP/1.1\r\n{HOST}Authorization: Bearer {}\r\n\r\n",
        api.key
    );
    assert_eq!(api.ask(&keyed).0, 401);
    // Wrong keys do not lock the page.
    for _ in 0..8 {
        let wrong = models.replace("Bearer bml-", "Bearer bmx-");
        let (status, body) = api.ask(&wrong);
        assert_eq!(status, 401);
        assert!(
            body.contains("invalid_api_key") && !body.contains("bmx"),
            "{body}"
        );
    }
    let (status, body) = api.ask(&get("/api/key", CODE));
    assert_eq!(
        (status, body.as_str()),
        (200, r#"{"allowed":true,"made":true,"wifi":null}"#)
    );
    assert_eq!(api.ask(&post("/api/key", "revoke")).0, 200);
    assert_eq!(api.ask(&models).0, 401);
}

/// The switch, and a key that outlives a restart by its hash.
#[test]
fn off_and_on_again_with_the_same_key() {
    let mut api = Api::allowed(counting);
    let (_, made) = api.ask(&post("/api/key", "new"));
    let field = |name: &str| {
        let (_, rest) = made.split_once(&format!("\"{name}\":\"")).unwrap();
        rest.split_once('"').unwrap().0.to_string()
    };
    let print = field("sha256");
    assert_eq!(print.len(), 64);
    api.key = field("key");
    let models = api.request("GET", "/v1/models", "", "");
    assert_eq!(api.ask(&models).0, 200);
    // Off ends what the model still does for a program.
    api.chat("{}");
    api.pass(50);
    assert_eq!(api.model.open.len(), 1);
    api.pair.server.turn_api(false);
    assert_eq!(api.ask(&models).0, 404);
    assert_eq!(api.model.cancelled.len(), 1);
    assert_eq!(api.ask(&post("/api/key", "new")).0, 409);
    api.pair.server.turn_api(true);
    assert_eq!(api.ask(&models).0, 200);

    // Another start, told the hash alone.
    let key = api.key.clone();
    let mut api = Api::allowed(|out| {
        out.fill(9);
        true
    });
    api.key = key;
    assert_eq!(api.ask(&models).0, 401);
    let mut sha256 = [0; 32];
    for (i, b) in sha256.iter_mut().enumerate() {
        *b = u8::from_str_radix(&print[i * 2..i * 2 + 2], 16).unwrap();
    }
    api.pair.server.keep_api_key(sha256);
    assert_eq!(api.ask(&models).0, 200);
    // A new key takes its place.
    assert_eq!(api.ask(&post("/api/key", "new")).0, 200);
    assert_eq!(api.ask(&models).0, 401);
}

#[test]
fn without_random_numbers_there_is_no_key() {
    let mut api = Api::allowed(|_| false);
    let (status, body) = api.ask(&post("/api/key", "new"));
    assert_eq!(status, 409);
    assert!(!body.contains("bml-"), "{body}");
    assert!(api.ask(&get("/api/key", CODE)).1.contains("\"made\":false"));
}

#[test]
fn host_origin_method_and_size_are_checked() {
    let mut api = Api::new();
    let ask = api.request("GET", "/v1/models", "", "");
    assert_eq!(api.ask(&ask.replace("192.168.77.1", "evil.test")).0, 421);
    // A page from elsewhere may ask, with the key only, and may read it.
    let from = "Origin: http://evil.test\r\n";
    let ask = api.request("GET", "/v1/models", from, "");
    let h = api.send(&ask);
    let (status, top, _) = api.end(h);
    assert_eq!(status, 200);
    assert!(top.contains("Access-Control-Allow-Origin: *"), "{top}");
    let bare = |method, path| format!("{method} {path} HTTP/1.1\r\n{HOST}{from}\r\n");
    assert_eq!(api.ask(&bare("GET", "/v1/models")).0, 401);
    let h = api.send(&bare("OPTIONS", "/v1/chat/completions"));
    let (status, top, body) = api.end(h);
    assert_eq!((status, body.as_str()), (204, ""));
    assert!(top.contains("Access-Control-Allow-Headers: *, Authorization"));
    // Nothing else is for it.
    assert_eq!(api.ask(&bare("GET", "/health")).0, 403);
    assert_eq!(api.ask(&bare("OPTIONS", "/api/key")).0, 405);
    let h = api.send(&post("/api/key", "revoked?"));
    assert!(!api.end(h).1.contains("Access-Control"));
    let own = api.request("GET", "/v1/models", "Origin: http://192.168.77.1\r\n", "");
    assert_eq!(api.ask(&own).0, 200);
    let wrong = api.request("GET", "/v1/chat/completions", "", "");
    assert_eq!(api.ask(&wrong).0, 405);
    let unknown = api.request("GET", "/v1/files", "", "");
    assert_eq!(api.ask(&unknown).0, 404);
    // The model's two requests may be longer than the page's.
    let long = "x".repeat(100 * 1024);
    api.model
        .parts
        .push_back(part(head("application/json"), "{}", true));
    let h = api.chat(&long);
    assert_eq!(api.end(h).0, 200);
    assert_eq!(api.model.posted[0].1.len(), long.len());
    for (path, length) in [
        ("/v1/chat/completions", 257 << 10),
        ("/v1/models", 65 << 10),
    ] {
        let head = format!("POST {path} HTTP/1.1\r\n{HOST}Content-Length: {length}\r\n\r\n");
        assert_eq!(api.ask(&head).0, 413, "{path}");
    }
}

#[test]
fn a_whole_answer_and_a_stream() {
    let mut api = Api::new();
    let h = api.chat("one");
    api.pass(12_000);
    // However long the model takes to start.
    api.model
        .parts
        .push_back(part(head("application/json"), "{\"a\":1}", true));
    let (status, head_of, body) = api.end(h);
    assert_eq!((status, body.as_str()), (200, "{\"a\":1}"));
    assert!(head_of.contains("Content-Length: 7\r\n"), "{head_of}");
    assert_eq!(api.model.posted[0], (Route::Chat, b"one".to_vec()));

    let h = api.chat("two");
    api.model
        .parts
        .push_back(part(head("text/event-stream"), "data: 1\n\n", false));
    api.pass(200);
    let early = api.pair.read(h);
    let early = String::from_utf8(early).unwrap();
    assert!(
        early.ends_with("data: 1\n\n") && !early.contains("Content-Length"),
        "{early}"
    );
    assert!(early.contains("Cache-Control: no-store\r\n"), "{early}");
    // Silence from the model is not the client's fault.
    api.pass(15_000);
    api.model.parts.push_back(part(None, "data: 2\n\n", false));
    api.model
        .parts
        .push_back(part(None, "data: [DONE]\n\n", true));
    let mut rest = Vec::new();
    for _ in 0..500 {
        api.step();
        rest.extend(api.pair.read(h));
    }
    assert_eq!(rest, b"data: 2\n\ndata: [DONE]\n\n");
    assert!(!api.pair.sockets.get_mut::<tcp::Socket>(h).may_recv());
    assert!(api.model.cancelled.is_empty());
}

#[test]
fn refusals_carry_their_status_and_retry_after() {
    let mut api = Api::new();
    api.model.refuse = Some(ApiError::IN_USE);
    let h = api.chat("x");
    let (status, head, body) = api.end(h);
    assert_eq!(status, 409);
    assert!(head.contains("Retry-After: 10\r\n"), "{head}");
    assert!(body.contains("model_in_use"), "{body}");
}

#[test]
fn a_client_that_leaves_ends_its_job() {
    let mut api = Api::new();
    // While it waits for the first word, and in the middle of a stream.
    for streaming in [false, true] {
        let h = api.chat("x");
        if streaming {
            api.model
                .parts
                .push_back(part(head("text/event-stream"), "data: 1\n\n", false));
        }
        api.pass(300);
        let before = api.model.cancelled.len();
        api.pair.sockets.get_mut::<tcp::Socket>(h).close();
        api.pass(300);
        assert_eq!(api.model.cancelled.len(), before + 1, "{streaming}");
        api.pair.sockets.get_mut::<tcp::Socket>(h).abort();
        api.pass(100);
        api.pair.sockets.remove(h);
    }
    assert!(api.model.open.is_empty());
}

#[test]
fn a_client_that_stops_reading_ends_its_job() {
    let mut api = Api::new();
    let h = api.chat("x");
    api.model
        .parts
        .push_back(part(head("text/event-stream"), "data: 1\n\n", false));
    let piece = "y".repeat(8 << 10);
    for _ in 0..64 {
        api.model.parts.push_back(part(None, &piece, false));
    }
    // It never reads: the client's buffer and the server's fill, then nothing
    // moves.
    api.pass(3000);
    assert!(api.model.cancelled.is_empty());
    // What the server holds is bounded: the rest stays with the model.
    assert!(api.model.parts.len() > 40, "{}", api.model.parts.len());
    api.pass(12_000);
    assert_eq!(api.model.cancelled, [JobId(1)]);
    api.pair.sockets.remove(h);
}

#[test]
fn revoking_ends_what_the_key_let_in() {
    let mut api = Api::new();
    let h = api.chat("x");
    api.model
        .parts
        .push_back(part(head("text/event-stream"), "data: 1\n\n", false));
    api.pass(200);
    assert_eq!(api.ask(&post("/api/key", "revoke")).0, 200);
    api.pass(200);
    assert_eq!(api.model.cancelled, [JobId(1)]);
    api.pair.sockets.remove(h);
}

#[test]
fn a_request_still_coming_ends_with_its_key_and_in_time() {
    for revoke in [true, false] {
        let mut api = Api::new();
        let body = "x".repeat(200);
        let whole = api.request("POST", "/v1/chat/completions", "", &body);
        // All but the last 100 bytes, then one at a time, never silent for long.
        let (start, rest) = whole.split_at(whole.len() - 100);
        let h = api.send(start);
        api.pass(100);
        if revoke {
            assert_eq!(api.ask(&post("/api/key", "revoke")).0, 200);
        }
        for b in rest.as_bytes() {
            let s = api.pair.sockets.get_mut::<tcp::Socket>(h);
            if !s.may_send() {
                break;
            }
            let _ = s.send_slice(&[*b]);
            api.pass(2_000);
        }
        assert!(api.model.posted.is_empty(), "revoked {revoke}");
        let s = api.pair.sockets.get_mut::<tcp::Socket>(h);
        assert!(!s.may_send(), "revoked {revoke}");
    }
}
