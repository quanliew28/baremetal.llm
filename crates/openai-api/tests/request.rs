mod common;

use common::Random;
use openai_api::error::ApiError;
use openai_api::json::{self, JsonError, Value};
use openai_api::request::{self, Role, MAX_BODY, MAX_MESSAGES};
use openai_api::route::{route, Route};

fn chat(extra: &str) -> Result<request::ChatRequest, ApiError> {
    let body = format!(r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
    request::chat(body.as_bytes())
}

#[test]
fn json_values_and_escapes() {
    let v = json::parse(br#" {"a":[1,-2.5,1e2,true,false,null,"x"],"b":{}} "#).unwrap();
    assert_eq!(
        v.get("a"),
        Some(&Value::Array(vec![
            Value::Int(1),
            Value::Float(-2.5),
            Value::Float(100.0),
            Value::Bool(true),
            Value::Bool(false),
            Value::Null,
            Value::Text("x".into()),
        ]))
    );
    let v = json::parse(r#""\u4f60\u597D \ud83d\ude00 \"\\\/\b\f\n\r\t é""#.as_bytes()).unwrap();
    assert_eq!(v.text(), Some("你好 😀 \"\\/\u{8}\u{c}\n\r\t é"));
    let mut out = String::new();
    json::quote(&mut out, "a\"\\\n\r\t\u{1}\u{1f}你😀");
    assert_eq!(out, "\"a\\\"\\\\\\n\\r\\t\\u0001\\u001f你😀\"");
    assert_eq!(
        json::parse(out.as_bytes()).unwrap().text(),
        Some("a\"\\\n\r\t\u{1}\u{1f}你😀")
    );
}

#[test]
fn json_refuses() {
    let bad: [&[u8]; 24] = [
        b"",
        b"{",
        b"[1,]",
        b"{\"a\":1,}",
        b"{'a':1}",
        b"01",
        b"-",
        b"1.",
        b".5",
        b"+1",
        b"1e",
        b"1e999",
        b"NaN",
        b"Infinity",
        b"tru",
        b"\"a",
        b"\"\x01\"",
        b"\"\\x\"",
        b"\"\\u12\"",
        br#""\ud800""#,
        br#""\ud800a""#,
        br#""\udc00""#,
        br#""\ud800\u0041""#,
        b"1 2",
    ];
    for text in bad {
        assert_eq!(json::parse(text), Err(JsonError::Syntax), "{text:?}");
    }
    assert_eq!(json::parse(b"\"\xff\""), Err(JsonError::NotUtf8));
    assert_eq!(json::parse(b"\"\xed\xa0\x80\""), Err(JsonError::NotUtf8));
    assert_eq!(
        json::parse(br#"{"a":1,"\u0061":2}"#),
        Err(JsonError::DuplicateName)
    );
}

#[test]
fn json_limits() {
    let deep = |n: usize| "[".repeat(n) + &"]".repeat(n);
    assert!(json::parse(deep(json::MAX_DEPTH).as_bytes()).is_ok());
    assert_eq!(
        json::parse(deep(json::MAX_DEPTH + 1).as_bytes()),
        Err(JsonError::TooMuch)
    );
    assert_eq!(
        json::parse("[".repeat(1_000_000).as_bytes()),
        Err(JsonError::TooMuch)
    );
    let many = |n: usize| format!("[{}0]", "0,".repeat(n - 1));
    // The array is one value too.
    assert!(json::parse(many(json::MAX_VALUES - 1).as_bytes()).is_ok());
    assert_eq!(
        json::parse(many(json::MAX_VALUES).as_bytes()),
        Err(JsonError::TooMuch)
    );
    let members: Vec<String> = (0..=json::MAX_MEMBERS)
        .map(|i| format!("\"{i}\":0"))
        .collect();
    let object = format!("{{{}}}", members.join(","));
    assert_eq!(json::parse(object.as_bytes()), Err(JsonError::TooMuch));
}

#[test]
fn a_whole_chat_request() {
    let r = request::chat(
        r#"{"model":"qwen","messages":[
            {"role":"system","content":"Be short."},
            {"role":"developer","content":[{"type":"text","text":"In "},{"type":"text","text":"Malay."}]},
            {"role":"user","content":"Apa khabar?","name":"a"},
            {"role":"assistant","content":"Baik.","refusal":null,"tool_calls":[]},
            {"role":"user","content":"你好 😀"}],
          "temperature":0.5,"top_p":1,"max_completion_tokens":64,"stream":true,
          "stream_options":{"include_usage":true},"stop":["\n\n","END"],"seed":-1,"n":1,
          "user":"u","metadata":{"a":"b"},"store":false}"#
            .as_bytes(),
    )
    .unwrap();
    assert_eq!(r.model, "qwen");
    assert_eq!(r.messages.len(), 5);
    assert_eq!(r.messages[1].role, Role::System);
    assert_eq!(r.params.temperature, Some(0.5));
    assert_eq!(r.params.top_p, Some(1.0));
    assert_eq!(r.params.max_tokens, Some(64));
    assert!(r.params.stream && r.params.include_usage);
    assert_eq!(r.params.stop, ["\n\n", "END"]);
    assert_eq!(r.params.seed, Some(u64::MAX));
    let turns = r.turns().unwrap();
    assert_eq!(turns.system.as_deref(), Some("Be short.\n\nIn Malay."));
    assert_eq!(turns.history, [("Apa khabar?", "Baik.")]);
    assert_eq!(turns.last, "你好 😀");
    let shown = format!("{r:?} {turns:?}");
    assert!(!shown.contains("khabar") && !shown.contains("Be short"));
}

#[test]
fn harmless_values_pass() {
    for ok in [
        r#","tools":[]"#,
        r#","tools":null"#,
        r#","tool_choice":"none""#,
        r#","n":null"#,
        r#","presence_penalty":0,"frequency_penalty":0.0"#,
        r#","logprobs":false,"top_logprobs":0"#,
        r#","response_format":{"type":"text"}"#,
        r#","modalities":["text"]"#,
        r#","logit_bias":{}"#,
        r#","service_tier":"auto""#,
        r#","something_new":null"#,
        r#","reasoning_effort":"low","verbosity":"low","moderation":"auto""#,
        r#","prediction":{"type":"content","content":"x"}"#,
        r#","prompt_cache_retention":"24h""#,
        r#","stop":"x","max_tokens":5,"max_completion_tokens":5"#,
    ] {
        assert!(chat(ok).is_ok(), "{ok}");
    }
}

#[test]
fn what_is_refused_names_the_parameter() {
    for (extra, param) in [
        (r#","tools":[{"type":"function"}]"#, "tools"),
        (r#","tool_choice":"auto""#, "tool_choice"),
        (
            r#","response_format":{"type":"json_object"}"#,
            "response_format",
        ),
        (r#","logprobs":true"#, "logprobs"),
        (r#","n":2"#, "n"),
        (r#","audio":{"voice":"a"}"#, "audio"),
        (r#","modalities":["text","audio"]"#, "modalities"),
        (r#","presence_penalty":0.1"#, "presence_penalty"),
        (r#","frequency_penalty":-1"#, "frequency_penalty"),
        (r#","top_k":-2"#, "top_k"),
        (r#","min_p":0.1"#, "min_p"),
        (r#","repeat_penalty":1.1"#, "repeat_penalty"),
        (r#","temperature":2.1"#, "temperature"),
        (r#","temperature":"1""#, "temperature"),
        (r#","top_p":-0.1"#, "top_p"),
        (r#","max_tokens":0"#, "max_tokens"),
        (r#","max_tokens":1.5"#, "max_tokens"),
        (
            r#","max_tokens":3,"max_completion_tokens":4"#,
            "max_completion_tokens",
        ),
        (r#","stream":1"#, "stream"),
        (r#","stop":["a","b","c","d","e"]"#, "stop"),
        (r#","stop":"""#, "stop"),
        (r#","stop":[1]"#, "stop"),
        (r#","seed":1.5"#, "seed"),
        (r#","stream_options":{"other":1}"#, "stream_options"),
    ] {
        let e = chat(extra).unwrap_err();
        assert_eq!((e.status, e.param), (400, Some(param)), "{extra}");
    }
    let e = chat(r#","my password is 1234":1"#).unwrap_err();
    assert_eq!((e.status, e.param), (400, None));
    assert!(!format!("{e:?}{}", e.to_json()).contains("1234"));
}

#[test]
fn bad_messages() {
    let go = |messages: &str| {
        request::chat(format!(r#"{{"model":"m","messages":{messages}}}"#).as_bytes())
    };
    for bad in [
        "[]",
        "{}",
        "[1]",
        r#"[{"role":"tool","content":"x"}]"#,
        r#"[{"role":"user"}]"#,
        r#"[{"content":"x"}]"#,
        r#"[{"role":"user","content":null}]"#,
        r#"[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]"#,
        r#"[{"role":"user","content":[{"type":"input_audio"}]}]"#,
        r#"[{"role":"assistant","content":"x","tool_calls":[{}]}]"#,
    ] {
        assert_eq!(go(bad).unwrap_err().param, Some("messages"), "{bad}");
    }
    let one = r#"{"role":"user","content":"x"}"#;
    let many = |n| format!("[{}]", vec![one; n].join(","));
    assert!(go(&many(MAX_MESSAGES)).is_ok());
    assert!(go(&many(MAX_MESSAGES + 1)).is_err());
    let r = go(r#"[{"role":"assistant","content":"x"}]"#).unwrap();
    assert!(r.turns().is_err());
    // Two in a row of one speaker are one message.
    let r = go(&many(2)).unwrap();
    assert_eq!(r.turns().unwrap().last, "x\n\nx");
}

#[test]
fn top_k_is_taken() {
    let k = |extra: &str| chat(extra).unwrap().params.top_k;
    assert_eq!(k(""), None);
    assert_eq!(k(r#","top_k":40"#), Some(40));
    assert_eq!(k(r#","top_k":0"#), Some(0));
    assert_eq!(k(r#","top_k":-1"#), Some(0));
}

#[test]
fn body_limits_and_completions() {
    let big = vec![b' '; MAX_BODY + 1];
    assert_eq!(request::chat(&big), Err(ApiError::TOO_LARGE));
    assert_eq!(request::chat(b"[]").unwrap_err().status, 400);
    assert_eq!(request::chat(b"\xff").unwrap_err().status, 400);
    let r = request::completion(
        br#"{"model":"m","prompt":"Once","max_tokens":3,"echo":false,"suffix":null,"best_of":1}"#,
    )
    .unwrap();
    assert_eq!((r.prompt.as_str(), r.params.max_tokens), ("Once", Some(3)));
    for bad in [
        r#"{"model":"m"}"#,
        r#"{"model":"m","prompt":["a"]}"#,
        r#"{"model":"m","prompt":""}"#,
        r#"{"prompt":"a"}"#,
        r#"{"model":"m","prompt":"a","echo":true}"#,
        r#"{"model":"m","prompt":"a","suffix":"z"}"#,
    ] {
        assert_eq!(request::completion(bad.as_bytes()).unwrap_err().status, 400);
    }
}

#[test]
fn routes() {
    assert_eq!(route("GET", "/health"), Ok(Route::Health));
    assert!(!Route::Health.needs_key() && Route::Models.needs_key());
    assert_eq!(route("GET", "/v1/models?x=1"), Ok(Route::Models));
    assert_eq!(
        route("GET", "/v1/models/a%20b%2Fc"),
        Ok(Route::Model("a b/c".into()))
    );
    assert_eq!(route("POST", "/v1/chat/completions"), Ok(Route::Chat));
    assert_eq!(route("POST", "/v1/completions"), Ok(Route::Completions));
    assert_eq!(route("GET", "/v1/chat/completions"), Err(ApiError::METHOD));
    for bad in [
        "/v1/embeddings",
        "/v1/models/",
        "/v1/models/%",
        "/v1/models/%ff",
        "/",
    ] {
        assert_eq!(route("GET", bad), Err(ApiError::NO_ROUTE), "{bad}");
    }
}

#[test]
fn random_bytes_never_panic() {
    let parts: [&[u8]; 20] = [
        b"{",
        b"}",
        b"[",
        b"]",
        b",",
        b":",
        b"\"",
        b"\\",
        b"\\u",
        b"d800",
        b"1",
        b"-",
        b"e",
        b".",
        b"true",
        b"\"model\"",
        b"\"messages\"",
        b"\"role\"",
        b"\"user\"",
        "é".as_bytes(),
    ];
    let mut random = Random(1);
    for _ in 0..100_000 {
        let body = random.bytes(&parts, 60);
        let _ = json::parse(&body);
        let _ = request::chat(&body);
        let _ = request::completion(&body);
        let text = String::from_utf8_lossy(&body);
        let _ = route("GET", &format!("/v1/models/{text}"));
    }
    // Damage to a good request.
    let good =
        br#"{"model":"m","messages":[{"role":"user","content":"\ud83d\ude00"}],"stop":["a"]}"#;
    for at in 0..good.len() {
        let _ = request::chat(&good[..at]);
        for byte in 0..=255 {
            let mut body = good.to_vec();
            body[at] = byte;
            let _ = request::chat(&body);
        }
    }
}
