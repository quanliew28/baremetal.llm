mod common;

use common::Random;
use openai_api::error::ApiError;
use openai_api::json;
use openai_api::reply::{self, Finish, Kind, Reply, Usage, MAX_ANSWER};
use openai_api::request::Params;

const USAGE: Usage = Usage {
    prompt: 7,
    completion: 3,
};

fn params(stream: bool, usage: bool, stops: &[&str]) -> Params {
    Params {
        stream,
        include_usage: usage,
        stop: stops.iter().map(|s| (*s).into()).collect(),
        ..Params::default()
    }
}

fn run(kind: Kind, params: &Params, pieces: &[&[u8]]) -> String {
    let mut r = Reply::new(kind, 1, 1000, "m", params);
    let mut out = Vec::new();
    r.start(&mut out);
    for piece in pieces {
        if !r.push(piece, &mut out) {
            break;
        }
    }
    r.finish(Finish::Length, USAGE, &mut out);
    String::from_utf8(out).unwrap()
}

/// The text of a whole answer.
fn whole(stops: &[&str], pieces: &[&[u8]]) -> (String, String) {
    let body = run(Kind::Chat, &params(false, false, stops), pieces);
    let v = json::parse(body.as_bytes()).unwrap();
    let json::Value::Array(choices) = v.get("choices").unwrap() else {
        panic!()
    };
    let text = choices[0].get("message").unwrap().get("content").unwrap();
    let finish = choices[0].get("finish_reason").unwrap().text().unwrap();
    (text.text().unwrap().into(), finish.into())
}

#[test]
fn exact_bytes_of_a_whole_answer() {
    assert_eq!(
        run(Kind::Chat, &params(false, true, &[]), &[b"Hi ", b"\"you\""]),
        concat!(
            r#"{"id":"chatcmpl-1","object":"chat.completion","created":1000,"model":"m","#,
            r#""choices":[{"index":0,"message":{"role":"assistant","content":"Hi \"you\""},"#,
            r#""logprobs":null,"finish_reason":"length"}],"#,
            r#""usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#
        )
    );
    assert_eq!(
        run(Kind::Text, &params(false, false, &[]), &[b"a"]),
        concat!(
            r#"{"id":"cmpl-1","object":"text_completion","created":1000,"model":"m","#,
            r#""choices":[{"index":0,"text":"a","logprobs":null,"finish_reason":"length"}],"#,
            r#""usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#
        )
    );
}

#[test]
fn exact_bytes_of_a_stream() {
    let head = r#"data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1000,"model":"m","choices":["#;
    let end = "}\n\n";
    let choice = |delta: &str, finish: &str| {
        format!(r#"{{"index":0,"delta":{delta},"logprobs":null,"finish_reason":{finish}}}]"#)
    };
    let expected = [
        format!(
            "{head}{}{end}",
            choice(r#"{"role":"assistant","content":""}"#, "null")
        ),
        format!("{head}{}{end}", choice(r#"{"content":"Hi"}"#, "null")),
        format!("{head}{}{end}", choice("{}", r#""length""#)),
        "data: [DONE]\n\n".into(),
    ];
    assert_eq!(
        run(Kind::Chat, &params(true, false, &[]), &[b"Hi"]),
        expected.concat()
    );
    let with_usage = [
        format!(
            "{head}{},\"usage\":null{end}",
            choice(r#"{"role":"assistant","content":""}"#, "null")
        ),
        format!("{head}{},\"usage\":null{end}", choice("{}", r#""length""#)),
        format!(
            "{head}],\"usage\":{{\"prompt_tokens\":7,\"completion_tokens\":3,\"total_tokens\":10}}{end}"
        ),
        "data: [DONE]\n\n".into(),
    ];
    assert_eq!(
        run(Kind::Chat, &params(true, true, &[]), &[]),
        with_usage.concat()
    );
    let text = r#"data: {"id":"cmpl-1","object":"text_completion","created":1000,"model":"m","choices":[{"index":0,"#;
    assert_eq!(
        run(Kind::Text, &params(true, false, &[]), &[b"x"]),
        format!(
            "{text}\"text\":\"x\",\"logprobs\":null,\"finish_reason\":null}}]}}\n\n\
             {text}\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"length\"}}]}}\n\n\
             data: [DONE]\n\n"
        )
    );
}

/// Chinese, Malay and emoji, cut before every byte and into single bytes.
#[test]
fn characters_split_at_every_byte() {
    let text = "你好，世界。Selamat pagi, apa khabar? 😀👨‍👩‍👧 é";
    let bytes = text.as_bytes();
    let ones: Vec<&[u8]> = bytes.chunks(1).collect();
    assert_eq!(whole(&[], &ones).0, text);
    for at in 0..=bytes.len() {
        let (a, b) = bytes.split_at(at);
        assert_eq!(whole(&[], &[a, b]).0, text, "split at {at}");
        // Every event is whole text by itself.
        let stream = run(Kind::Chat, &params(true, false, &[]), &[a, b]);
        assert!(!stream.contains('\u{fffd}'), "split at {at}");
    }
}

#[test]
fn bytes_that_are_no_text() {
    assert_eq!(whole(&[], &[b"a\xffb"]).0, "a\u{fffd}b");
    assert_eq!(whole(&[], &[b"a\xe4", b"b"]).0, "a\u{fffd}b");
    assert_eq!(whole(&[], &[b"a\xe4\xbd"]).0, "a\u{fffd}");
}

#[test]
fn stop_sequences_across_pieces() {
    let go = |stops: &[&str], pieces: &[&[u8]]| whole(stops, pieces);
    let stop = |t: &str| (t.to_string(), "stop".to_string());
    let length = |t: &str| (t.to_string(), "length".to_string());
    assert_eq!(go(&["END"], &[b"one E", b"N", b"D two"]), stop("one "));
    assert_eq!(go(&["END"], &[b"one EN", b"T"]), length("one ENT"));
    assert_eq!(go(&["END"], &[b"one EN"]), length("one EN"));
    assert_eq!(
        go(&["。"], &["好".as_bytes(), "。再".as_bytes()]),
        stop("好")
    );
    // The one that is complete first; of two that end together, the longer.
    assert_eq!(go(&["abcd", "bc"], &[b"abcd"]), stop("a"));
    assert_eq!(go(&["bc", "abc"], &[b"xabc"]), stop("x"));
    assert_eq!(go(&["aab"], &[b"a", b"a", b"a", b"b"]), stop("a"));
    // Every split, against the whole text at once.
    let text = "aababc 世界 😀END".as_bytes();
    for stops in [
        &["abc", "END"][..],
        &["界 😀"],
        &["b"],
        &["😀E", "ab"],
        &["zz"],
    ] {
        let expected = go(stops, &[text]);
        for a in 0..=text.len() {
            for b in a..=text.len() {
                let pieces = [&text[..a], &text[a..b], &text[b..]];
                assert_eq!(go(stops, &pieces), expected, "{stops:?} {a} {b}");
            }
        }
    }
}

#[test]
fn the_stop_sequence_is_never_sent() {
    let p = params(true, false, &["STOP"]);
    let mut r = Reply::new(Kind::Chat, 1, 0, "m", &p);
    let mut out = Vec::new();
    for b in b"a STO" {
        assert!(r.push(&[*b], &mut out));
    }
    assert!(!String::from_utf8_lossy(&out).contains("STO"));
    assert!(!r.push(b"P b", &mut out));
    assert!(!r.push(b"more", &mut out));
    r.finish(Finish::Length, USAGE, &mut out);
    let out = String::from_utf8(out).unwrap();
    assert!(!out.contains("STO") && !out.contains("more"));
    assert!(out.contains(r#""finish_reason":"stop""#));
}

#[test]
fn an_answer_has_a_limit() {
    let piece = vec![b'a'; MAX_ANSWER - 1];
    let (text, finish) = whole(&[], &[&piece, "é".as_bytes(), b"b"]);
    assert_eq!((text.len(), finish.as_str()), (MAX_ANSWER - 1, "length"));
    let (text, finish) = whole(&[], &[&piece, b"b"]);
    assert_eq!((text.len(), finish.as_str()), (MAX_ANSWER, "length"));
}

#[test]
fn errors_and_their_status() {
    let all = [
        (ApiError::invalid("x", None), 400),
        (ApiError::CONTEXT, 400),
        (ApiError::UNAUTHORIZED, 401),
        (ApiError::FORBIDDEN, 403),
        (ApiError::NO_SUCH_MODEL, 404),
        (ApiError::NO_ROUTE, 404),
        (ApiError::METHOD, 405),
        (ApiError::IN_USE, 409),
        (ApiError::TOO_LARGE, 413),
        (ApiError::QUEUE_FULL, 429),
        (ApiError::INTERNAL, 500),
        (ApiError::NO_MODEL, 503),
        (ApiError::QUEUE_TIMEOUT, 503),
    ];
    for (e, status) in all {
        assert_eq!(e.status, status);
        let later = matches!(status, 409 | 429 | 503);
        assert_eq!(e.retry_after.is_some(), later);
        assert!(json::parse(e.to_json().as_bytes()).is_ok());
    }
    assert_eq!(
        ApiError::CONTEXT.to_json(),
        r#"{"error":{"message":"The messages do not fit the model's context.","type":"invalid_request_error","param":"messages","code":"context_length_exceeded"}}"#
    );
}

#[test]
fn a_reply_that_fails() {
    let mut r = Reply::new(Kind::Chat, 1, 0, "m", &params(true, false, &[]));
    let mut out = Vec::new();
    r.start(&mut out);
    r.push(b"a", &mut out);
    assert_eq!(r.content_type(), reply::EVENTS);
    r.fail(ApiError::IN_USE, &mut out);
    let out = String::from_utf8(out).unwrap();
    assert!(out.ends_with(&format!("data: {}\n\n", ApiError::IN_USE.to_json())));
    assert!(!out.contains("[DONE]"));
    let r = Reply::new(Kind::Chat, 1, 0, "m", &params(false, false, &[]));
    assert_eq!(r.content_type(), reply::JSON);
    let mut out = Vec::new();
    r.fail(ApiError::INTERNAL, &mut out);
    assert_eq!(out, ApiError::INTERNAL.to_json().as_bytes());
}

#[test]
fn lists() {
    assert_eq!(
        reply::health(true, false),
        r#"{"status":"ok","model_loaded":true,"busy":false}"#
    );
    assert_eq!(reply::models(&[]), r#"{"object":"list","data":[]}"#);
    let one = r#"{"id":"a","object":"model","created":0,"owned_by":"device"}"#;
    assert_eq!(
        reply::models(&["a"]),
        format!(r#"{{"object":"list","data":[{one}]}}"#)
    );
    assert_eq!(reply::model(&["a"], "a").unwrap(), one);
    assert_eq!(reply::model(&["a"], "b"), Err(ApiError::NO_SUCH_MODEL));
}

#[test]
fn random_pieces_never_panic() {
    let parts: [&[u8]; 8] = [
        b"a",
        b"b",
        b"ab",
        b"\xe4",
        b"\xbd\xa0",
        b"\xf0\x9f",
        b"\x98\x80",
        b"\n",
    ];
    let mut random = Random(2);
    for _ in 0..20_000 {
        let mut pieces = Vec::new();
        for _ in 0..random.below(8) {
            pieces.push(random.bytes(&parts, 6));
        }
        let pieces: Vec<&[u8]> = pieces.iter().map(Vec::as_slice).collect();
        let all = pieces.concat();
        let stops = ["ab\n", "ba", "\u{fffd}a", "你"];
        // How the text was cut must not change it.
        assert_eq!(whole(&stops, &pieces), whole(&stops, &[&all]));
        run(Kind::Text, &params(true, true, &stops), &pieces);
    }
}
