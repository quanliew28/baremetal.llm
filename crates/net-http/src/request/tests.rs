use super::*;
use alloc::format;

fn url(text: &str) -> Url {
    Url::parse(text).unwrap()
}

fn text(request: &Request) -> String {
    String::from_utf8(request.head_bytes().unwrap()).unwrap()
}

#[test]
fn writes_the_head() {
    let mut r = Request::get(url("http://a.com:81/p?q=1"));
    r.range(5, None).unwrap();
    r.if_range("\"v\"").unwrap();
    r.if_none_match("\"w\"").unwrap();
    assert_eq!(
        text(&r),
        "GET /p?q=1 HTTP/1.1\r\nHost: a.com:81\r\nConnection: close\r\n\
         Accept-Encoding: identity\r\nRange: bytes=5-\r\nIf-Range: \"v\"\r\n\
         If-None-Match: \"w\"\r\n\r\n"
    );
    let mut r = Request::new(Method::Post, url("https://a.com/"));
    assert!(text(&r).contains("Content-Length: 0\r\n"));
    r.body(Body::Streamed(1 << 40)).unwrap();
    assert!(text(&r).contains("Content-Length: 1099511627776\r\n"));
    let mut r = Request::get(url("http://a/"));
    r.accept_compressed();
    assert!(!text(&r).contains("Accept-Encoding"));
    r.range(1, Some(1)).unwrap();
    assert!(text(&r).contains("bytes=1-1\r\n"));
    assert_eq!(r.range(2, Some(1)), Err(Error::BadRequest));
}

#[test]
fn refuses_injection() {
    let mut r = Request::get(url("http://a/"));
    for (name, value) in [
        ("X", "a\r\nY: 1"),
        ("X", "a\n"),
        ("X", "a\0"),
        ("X\r\n", "a"),
        ("X:", "a"),
        ("X Y", "a"),
        ("", "a"),
        ("Host", "b"),
        ("content-LENGTH", "1"),
        ("Transfer-Encoding", "chunked"),
        ("Connection", "keep-alive"),
    ] {
        assert_eq!(r.header(name, value), Err(Error::BadRequest), "{name:?}");
        assert_eq!(r.secret(name, value), Err(Error::BadRequest), "{name:?}");
    }
    assert_eq!(r.if_range("x\ry"), Err(Error::BadRequest));
    assert_eq!(
        r.header("X", &"a".repeat(MAX_HEADER_VALUE + 1)),
        Err(Error::BadRequest)
    );
}

#[test]
fn limits() {
    let mut r = Request::get(url("http://a/"));
    for _ in 0..MAX_HEADERS {
        r.header("X", "y").unwrap();
    }
    assert_eq!(r.header("X", "y"), Err(Error::BadRequest));
    let mut r = Request::get(url("http://a/"));
    for _ in 0..3 {
        r.header("X", &"a".repeat(MAX_HEADER_VALUE)).unwrap();
    }
    assert_eq!(r.head_bytes(), Err(Error::BadRequest));
    let mut r = Request::get(url("http://a/"));
    let big = Body::Whole(alloc::vec![0; MAX_WHOLE_BODY + 1]);
    assert_eq!(r.body(big), Err(Error::BadRequest));
}

#[test]
fn debug_hides_secrets() {
    let mut r = Request::get(url("http://a/?sig=QUERYSECRET"));
    r.header("authorization", "Bearer AAA").unwrap();
    r.header("Cookie", "BBB").unwrap();
    r.secret("X-Key", "CCC").unwrap();
    r.header("X-Plain", "shown").unwrap();
    r.body(Body::Whole(b"BODYSECRET".to_vec())).unwrap();
    let shown = format!("{r:?}");
    for secret in ["AAA", "BBB", "CCC", "QUERYSECRET", "BODYSECRET"] {
        assert!(!shown.contains(secret), "{shown}");
    }
    assert!(shown.contains("shown"));
}
