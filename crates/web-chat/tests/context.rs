//! The context object in the status, and changes where the host takes them.

mod common;

use common::*;
use compute::kv::KvCodec;
use context_memory::caps::HostFacts;
use context_memory::config::{ArchKind, ContextConfig, ModelGeometry};
use context_memory::panel_json::{read_choice, Panel};
use web_chat::Context;

fn panel(shown: &ContextConfig) -> String {
    let geometry = ModelGeometry {
        arch: ArchKind::Llama,
        attn_layers: 4,
        heads: 8,
        kv_heads: 2,
        head_dim: 64,
        rope_dims: 64,
        native_context: 4096,
        recurrent_bytes: 0,
        sliding_window: None,
        weights_bytes: 1 << 20,
        paged_weights: false,
    };
    let host = HostFacts {
        free_ram: 1 << 30,
        ..HostFacts::default()
    };
    Panel {
        model: "m \"x\"",
        shown,
        active: shown,
        geometry: &geometry,
        host: &host,
        native: KvCodec::F32,
        logical_tokens: 7,
        metrics: None,
        resident_bytes: 0,
        decode_tok_s: None,
        platform_refusals: &[],
        sessions_unavailable: "no",
        auto_reason: None,
        switch: None,
    }
    .json()
}

/// Shows the panel and leaves changes as the trait does.
struct ReadOnly;

impl Context for ReadOnly {
    fn status(&mut self) -> String {
        let mut c = ContextConfig::default();
        c.params.requested_tokens = 512;
        panel(&c)
    }
}

struct Writable(ContextConfig);

impl Context for Writable {
    fn status(&mut self) -> String {
        panel(&self.0)
    }
    fn change(&mut self, choice: &str) -> Result<(), String> {
        self.0 = read_choice(&self.0, choice)?;
        Ok(())
    }
}

/// Whether `text` is nested as JSON, without reading the values.
fn balanced(text: &str) -> bool {
    let (mut depth, mut quoted, mut escaped) = (0i32, false, false);
    for c in text.chars() {
        match c {
            _ if escaped => escaped = false,
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            '{' | '[' if !quoted => depth += 1,
            '}' | ']' if !quoted => depth -= 1,
            _ => {}
        }
    }
    depth == 0 && !quoted
}

fn ask(p: &mut Pair, request: String, host: Option<&mut dyn Context>) -> (u16, String) {
    let h = p.send(request.as_bytes());
    if let Some(host) = host {
        // The request has to arrive before the host takes it.
        for _ in 0..50 {
            p.step();
        }
        p.server.serve_context(host, p.now);
    }
    p.finish(h).expect("an answer")
}

#[test]
fn a_host_that_serves_none_has_no_context_and_takes_no_change() {
    let mut p = Pair::new(0);
    p.server.set_health("{\"up_ms\":5}".into());
    let (status, body) = ask(&mut p, get("/api/health", CODE), None);
    assert_eq!((status, body.as_str()), (200, "{\"up_ms\":5}"));
    let (status, _) = ask(&mut p, post("/api/context", "preset=sliding"), None);
    assert_eq!(status, 501);
}

#[test]
fn the_status_carries_the_panel_and_a_read_only_host_refuses_changes() {
    let mut p = Pair::new(0);
    p.server.set_health("{\"up_ms\":5}".into());
    p.server.serve_context(&mut ReadOnly, 0);
    let (status, body) = ask(&mut p, get("/api/health", CODE), None);
    assert_eq!(status, 200);
    assert!(
        body.starts_with("{\"up_ms\":5,\"context\":{\"version\":1"),
        "{body}"
    );
    assert!(body.contains("\"native_context\":4096,\"requested_tokens\":512,\"logical_tokens\":7"));
    assert!(balanced(&body), "{body}");
    let (status, body) = ask(
        &mut p,
        post("/api/context", "preset=sliding"),
        Some(&mut ReadOnly),
    );
    assert_eq!(status, 409);
    assert!(body.contains("not supported"), "{body}");
}

#[test]
fn a_change_needs_the_code_and_the_same_origin() {
    let mut p = Pair::new(0);
    let mut host = Writable(ContextConfig::default());
    p.server.serve_context(&mut host, 0);
    let unsigned = post("/api/context", "preset=sliding").replace(CODE, "000000");
    assert_eq!(ask(&mut p, unsigned, Some(&mut host)).0, 401);
    let foreign = post("/api/context", "preset=sliding")
        .replace("\r\nX-Code", "\r\nOrigin: http://example.com\r\nX-Code");
    assert_eq!(ask(&mut p, foreign, Some(&mut host)).0, 403);
    assert_eq!(host.0, ContextConfig::default());

    let (status, body) = ask(
        &mut p,
        post("/api/context", "preset=sliding"),
        Some(&mut host),
    );
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"technology\":\"sliding\""), "{body}");
    let (status, _) = ask(&mut p, post("/api/context", "preset=no"), Some(&mut host));
    assert_eq!(status, 409);
}
