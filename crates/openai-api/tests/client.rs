mod common;

use common::Random;
use openai_api::client::*;
use openai_api::reply::{Finish, Kind, Reply, Usage};
use openai_api::request::{self, Message, Params, Role, MAX_BODY};

fn policy(url: &str) -> RemotePolicy {
    let mut p = RemotePolicy::new();
    p.set_endpoint(Some(Endpoint::parse(url).unwrap()));
    p.set_enabled(true);
    p
}

fn hello() -> [Message; 1] {
    [Message {
        role: Role::User,
        content: "hi 你 \"x\"".into(),
    }]
}

#[test]
fn off_unless_turned_on() {
    let go = |p: &RemotePolicy| p.chat("m", &hello(), &Params::default(), None).map(|_| ());
    let mut p = RemotePolicy::new();
    assert_eq!(go(&p), Err(ClientError::Off));
    p.set_enabled(true);
    assert!(!p.enabled() && p.label().is_none());
    p.set_endpoint(Some(Endpoint::parse("https://example.org/v1").unwrap()));
    assert_eq!(go(&p), Err(ClientError::Off));
    p.set_enabled(true);
    assert_eq!((go(&p), p.label()), (Ok(()), Some("REMOTE")));
    p.set_endpoint(Some(Endpoint::parse("http://192.168.1.2:8080").unwrap()));
    assert_eq!(go(&p), Err(ClientError::Off));
    p.set_enabled(true);
    assert_eq!(p.label(), Some("REMOTE, NOT ENCRYPTED"));
}

#[test]
fn endpoints() {
    for url in [
        "http://10.0.0.1/v1",
        "http://172.16.0.1",
        "http://192.168.77.2:11434/v1/",
        "http://127.0.0.1:1",
        "http://169.254.1.1",
        "https://8.8.8.8/v1",
        "https://api.example.org/openai/v1",
    ] {
        assert!(Endpoint::parse(url).is_ok(), "{url}");
    }
    for url in [
        "http://8.8.8.8",
        "http://172.32.0.1",
        "http://example.org",
        "http://localhost",
    ] {
        assert_eq!(Endpoint::parse(url), Err(ClientError::NotPrivate), "{url}");
    }
    let long = format!("https://a/{}", "a".repeat(MAX_URL));
    for url in [
        "",
        "ftp://a",
        "https://",
        "https://a:0",
        "https://a:65536",
        "https://u:p@a",
        "https://a/v1?k=1",
        "https://a#x",
        "https://[::1]",
        "https://a b",
        "https://a\r\n",
        "http://10.0.0.1\\@b",
        long.as_str(),
    ] {
        assert_eq!(Endpoint::parse(url), Err(ClientError::BadEndpoint), "{url}");
    }
    let e = Endpoint::parse("https://a.example/v1/").unwrap();
    assert_eq!((e.host(), e.port(), e.tls()), ("a.example", 443, true));
}

#[test]
fn the_request() {
    let params = Params {
        temperature: Some(0.5),
        max_tokens: Some(9),
        stream: true,
        include_usage: true,
        stop: vec!["\n".into()],
        seed: Some(4),
        ..Params::default()
    };
    let r = policy("http://10.0.0.1:8080/v1/")
        .chat("m", &hello(), &params, Some("sk-test"))
        .unwrap();
    assert_eq!((r.host.as_str(), r.port, r.tls), ("10.0.0.1", 8080, false));
    assert_eq!(r.path, "/v1/chat/completions");
    assert_eq!(r.headers[1], ("Authorization", "Bearer sk-test".into()));
    assert_eq!(
        String::from_utf8(r.body.clone()).unwrap(),
        concat!(
            r#"{"model":"m","messages":[{"role":"user","content":"hi 你 \"x\""}],"stream":true,"#,
            r#""stream_options":{"include_usage":true},"temperature":0.5,"max_tokens":9,"#,
            r#""seed":4,"stop":["\n"]}"#
        )
    );
    assert!(!format!("{r:?}").contains("sk-test"));
    // Our own server takes it.
    let read = request::chat(&r.body).unwrap();
    assert_eq!((read.params, read.messages), (params, hello().to_vec()));
}

#[test]
fn bad_keys_and_large_chats() {
    let p = policy("https://a");
    for key in ["", "a b", "a\r\nX: y", &"k".repeat(MAX_REMOTE_KEY + 1)] {
        let got = p.chat("m", &hello(), &Params::default(), Some(key));
        assert_eq!(got.err(), Some(ClientError::BadKey), "{key:?}");
    }
    for content in ["a".repeat(MAX_BODY + 1), "\u{1}".repeat(MAX_BODY / 2)] {
        let messages = [Message {
            role: Role::User,
            content,
        }];
        let got = p.chat("m", &messages, &Params::default(), None);
        assert_eq!(got.err(), Some(ClientError::TooLarge));
    }
}

/// An answer as our server writes it.
fn answer(stream: bool) -> Vec<u8> {
    let params = Params {
        stream,
        include_usage: stream,
        ..Params::default()
    };
    let mut reply = Reply::new(Kind::Chat, 1, 0, "m", &params);
    let mut out = Vec::new();
    reply.start(&mut out);
    reply.push("Selamat 你好 ".as_bytes(), &mut out);
    reply.push("😀\n".as_bytes(), &mut out);
    reply.finish(
        Finish::Length,
        Usage {
            prompt: 2,
            completion: 5,
        },
        &mut out,
    );
    out
}

fn read(status: u16, stream: bool, pieces: &[&[u8]]) -> (Vec<Received>, Result<(), ClientError>) {
    let mut reader = ResponseReader::new(status, stream);
    let mut out = Vec::new();
    for piece in pieces {
        if let Err(e) = reader.push(piece, &mut out) {
            return (out, Err(e));
        }
    }
    let end = reader.end(&mut out);
    (out, end)
}

fn text(events: &[Received]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            Received::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn every_split_of_an_answer() {
    for stream in [true, false] {
        let body = answer(stream);
        let (all, end) = read(200, stream, &[&body]);
        assert_eq!(end, Ok(()));
        assert_eq!(text(&all), "Selamat 你好 😀\n");
        assert_eq!(all.last(), Some(&Received::Done(Finish::Length)));
        assert!(all.contains(&Received::Usage(Usage {
            prompt: 2,
            completion: 5
        })));
        for at in 0..=body.len() {
            let (a, b) = body.split_at(at);
            assert_eq!(read(200, stream, &[a, b]), (all.clone(), Ok(())), "{at}");
        }
        let ones: Vec<&[u8]> = body.chunks(1).collect();
        assert_eq!(read(200, stream, &ones), (all, Ok(())));
    }
}

#[test]
fn other_servers_ways() {
    let body = concat!(
        ": ping\r\n\r\n",
        "event: x\r\ndata:{\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":\r\ndata: {\"content\":\"a\"}}]}\r\n\r\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"timings\":{\"x\":1.5}}\r\r",
    );
    let (got, end) = read(200, true, &[body.as_bytes()]);
    assert_eq!(end, Ok(()));
    assert_eq!(
        got,
        [Received::Text("a".into()), Received::Done(Finish::Stop)]
    );
}

#[test]
fn what_goes_wrong() {
    let end = |status, stream, body: &str| read(status, stream, &[body.as_bytes()]).1;
    let cut = "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n";
    assert_eq!(end(200, true, cut), Err(ClientError::Truncated));
    assert_eq!(end(200, true, "data: x\n\n"), Err(ClientError::BadAnswer));
    assert_eq!(end(200, false, "<html>"), Err(ClientError::BadAnswer));
    assert_eq!(end(200, false, "{}"), Err(ClientError::BadAnswer));
    assert_eq!(
        end(200, true, "data: {\"error\":{\"message\":\"m\"}}\n\n"),
        Err(ClientError::Server(500))
    );
    for (status, error) in [
        (302, ClientError::Redirect),
        (400, ClientError::Refused(400)),
        (401, ClientError::Unauthorized),
        (404, ClientError::NotFound),
        (413, ClientError::TooLarge),
        (429, ClientError::Busy),
        (500, ClientError::Server(500)),
    ] {
        assert_eq!(end(status, true, "whatever"), Err(error));
    }
    let context = r#"{"error":{"message":"the secret chat","code":"context_length_exceeded"}}"#;
    let got = end(400, true, context);
    assert_eq!(got, Err(ClientError::ContextTooLong));
    assert!(!format!("{got:?}").contains("secret"));
}

#[test]
fn answers_have_limits() {
    let long = vec![b'a'; MAX_EVENT + 1];
    assert_eq!(read(200, true, &[&long]).1, Err(ClientError::TooLarge));
    let lines = b"data: a\n".repeat(MAX_EVENT);
    assert_eq!(read(200, true, &[&lines]).1, Err(ClientError::TooLarge));
    let body = vec![b' '; MAX_RESPONSE + 1];
    assert_eq!(read(200, false, &[&body]).1, Err(ClientError::TooLarge));
    let piece = "a".repeat(MAX_EVENT / 2);
    let event = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{piece}\"}}}}]}}\n\n");
    let events = event.repeat(MAX_TEXT / piece.len() + 1);
    let (got, end) = read(200, true, &[events.as_bytes()]);
    assert_eq!(end, Err(ClientError::TooLarge));
    assert_eq!(text(&got).len(), MAX_TEXT);
}

#[test]
fn random_bytes_never_panic() {
    let parts: [&[u8]; 10] = [
        b"data: ",
        b"\n",
        b"\r",
        b"{\"choices\":[",
        b"{\"delta\":{\"content\":\"a\"}}",
        b"]}",
        b"[DONE]",
        b"}",
        b"\"",
        b"\xe4",
    ];
    let mut random = Random(3);
    for _ in 0..50_000 {
        let body = random.bytes(&parts, 30);
        let status = [200, 400][random.below(2)];
        let stream = random.below(2) == 0;
        let at = random.below(body.len() + 1);
        let (a, b) = body.split_at(at);
        assert_eq!(
            read(status, stream, &[a, b]),
            read(status, stream, &[&body])
        );
    }
}
