use super::*;
use crate::chunked::{MAX_CHUNK_LINE, MAX_TRAILERS};
use crate::Url;
use alloc::format;
use alloc::string::String;

fn request(method: Method) -> Request {
    Request::new(method, Url::parse("http://a/").unwrap())
}

#[derive(Debug, Default, PartialEq)]
struct Got {
    status: u16,
    body: Vec<u8>,
    ended: bool,
    used: usize,
}

/// Feeds `pieces`; `close`: then the connection ends.
fn run(method: Method, pieces: &[&[u8]], close: bool) -> Result<Got, Error> {
    let mut x = Exchange::new(&request(method)).unwrap();
    let mut got = Got::default();
    for piece in pieces {
        let mut rest = *piece;
        loop {
            let (used, event) = x.feed(rest)?;
            rest = &rest[used..];
            got.used += used;
            match event {
                Some(Event::Head) => got.status = x.head().unwrap().status,
                Some(Event::Body(b)) => got.body.extend_from_slice(b),
                Some(Event::End) => got.ended = true,
                None if used == 0 => break,
                None => {}
            }
        }
    }
    if close && x.closed()?.is_some() {
        got.ended = true;
    }
    Ok(got)
}

fn get(response: &str) -> Result<Got, Error> {
    run(Method::Get, &[response.as_bytes()], false)
}

fn err(protocol: Protocol) -> Result<Got, Error> {
    Err(Error::Protocol(protocol))
}

const SIZED: &str = "HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello";
const CHUNKS: &str = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
    3;name=v\r\nhel\r\nA\r\nlo, world!\r\n0\r\nX-T: 1\r\nY: 2\r\n\r\n";
const INTERIM: &str = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 206 P\r\nContent-Length: 2\r\n\r\nok";

#[test]
fn every_split() {
    for (response, body) in [(SIZED, "hello"), (CHUNKS, "hello, world!"), (INTERIM, "ok")] {
        let bytes = response.as_bytes();
        let whole = get(response).unwrap();
        assert_eq!(whole.body, body.as_bytes());
        assert!(whole.ended && whole.used == bytes.len());
        for a in 0..=bytes.len() {
            for b in [a, (a + 1).min(bytes.len()), (a + 7).min(bytes.len())] {
                let pieces = [&bytes[..a], &bytes[a..b], &bytes[b..]];
                assert_eq!(run(Method::Get, &pieces, false).unwrap(), whole, "{a} {b}");
            }
        }
        let single: Vec<&[u8]> = bytes.chunks(1).collect();
        assert_eq!(run(Method::Get, &single, false).unwrap(), whole);
        // Cut anywhere, the end is missed and said.
        for cut in 0..bytes.len() {
            assert_eq!(
                run(Method::Get, &[&bytes[..cut]], true),
                Err(Error::Interrupted),
                "{cut}"
            );
        }
    }
}

#[test]
fn endings() {
    let close = "HTTP/1.0 200 OK\r\n\r\nall of it";
    let got = run(Method::Get, &[close.as_bytes()], true).unwrap();
    assert!(got.ended && got.body == b"all of it");
    assert!(!get(close).unwrap().ended);
    // No body, whatever the length says; what follows is not taken.
    for (method, head) in [
        (Method::Head, "HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n"),
        (Method::Get, "HTTP/1.1 204 N\r\n\r\n"),
        (Method::Get, "HTTP/1.1 304 N\r\nContent-Length: 9\r\n\r\n"),
        (Method::Get, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"),
    ] {
        let response = format!("{head}extra");
        let got = run(method, &[response.as_bytes()], false).unwrap();
        assert!(
            got.ended && got.body.is_empty() && got.used == head.len(),
            "{head}"
        );
    }
    let got = get(&format!("{SIZED}more")).unwrap();
    assert_eq!(got.used, SIZED.len());
}

#[test]
fn refused_framing() {
    let head = |lines: &str| get(&format!("HTTP/1.1 200 OK\r\n{lines}\r\n"));
    assert_eq!(
        head("Content-Length: 1\r\nTransfer-Encoding: chunked\r\n"),
        err(Protocol::Framing)
    );
    assert_eq!(
        head("Content-Length: 1\r\nContent-Length: 2\r\n"),
        err(Protocol::Framing)
    );
    for coding in ["gzip", "gzip, chunked", "chunked, chunked", "identity", ""] {
        let lines = format!("Transfer-Encoding: {coding}\r\n");
        assert_eq!(head(&lines), err(Protocol::Coding), "{coding}");
    }
    assert_eq!(
        head("Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n"),
        err(Protocol::Coding)
    );
    assert_eq!(
        get("HTTP/1.0 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"),
        err(Protocol::Coding)
    );
    assert_eq!(
        head("Content-Encoding: gzip\r\n"),
        err(Protocol::Compressed)
    );
    assert!(head("Content-Encoding: identity\r\n").is_ok());
    let mut r = request(Method::Get);
    r.accept_compressed();
    let mut x = Exchange::new(&r).unwrap();
    let response = b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n\r\n";
    assert_eq!(x.feed(response), Ok((response.len(), Some(Event::Head))));
}

#[test]
fn bare_cr_and_lf() {
    for bad in [
        "HTTP/1.1 200 OK\n\n",
        "HTTP/1.1 200 OK\r\nA: 1\nB: 2\r\n\r\n",
        "HTTP/1.1 200 OK\r\nA: 1\rB: 2\r\n\r\n",
        "HTTP/1.1 200 OK\r\r\n\r\n",
        "HTTP/1.1 200 OK\r\nA: \0\r\n\r\n",
    ] {
        assert_eq!(get(bad), err(Protocol::BadHead), "{bad:?}");
    }
    assert_eq!(get("HTTP/1.1 101 S\r\n\r\n"), err(Protocol::Upgrade));
    let many = "HTTP/1.1 102 P\r\n\r\n".repeat(usize::from(MAX_INTERIM) + 1);
    assert_eq!(get(&many), err(Protocol::TooManyInterim));
    let long = format!("HTTP/1.1 200 OK\r\nA: {}\r\n\r\n", "x".repeat(MAX_HEAD));
    assert_eq!(get(&long), err(Protocol::HeadTooLong));
}

#[test]
fn refused_chunks() {
    let chunks = |body: &str| {
        get(&format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{body}"
        ))
    };
    for bad in [
        "g\r\n",
        "\r\n",
        ";x\r\n",
        "1\nx",
        "1 \r\nx",
        "-1\r\n",
        "10000000000000000\r\n",
        "1\r\nxy\r\n",
        "1\r\nx\n",
        "0\r\nA: 1\n\r\n",
        "0\r\n\rx",
    ] {
        assert_eq!(chunks(bad), err(Protocol::BadChunk), "{bad:?}");
    }
    let extension = format!("1;{}\r\n", "e".repeat(MAX_CHUNK_LINE as usize));
    assert_eq!(chunks(&extension), err(Protocol::BadChunk));
    let digits = format!("{}1\r\n", "0".repeat(MAX_CHUNK_LINE as usize));
    assert_eq!(chunks(&digits), err(Protocol::BadChunk));
    let trailers = format!("0\r\n{}\r\n", "a: b\r\n".repeat(MAX_TRAILERS as usize / 4));
    assert_eq!(chunks(&trailers), err(Protocol::BadChunk));
}

#[test]
fn a_length_past_32_bits() {
    let head = "HTTP/1.1 200 OK\r\nContent-Length: 6442450944\r\n\r\n";
    let mut x = Exchange::new(&request(Method::Get)).unwrap();
    assert_eq!(x.feed(head.as_bytes()).unwrap().1, Some(Event::Head));
    assert_eq!(x.head().unwrap().length(), Ok(Some(6 << 30)));
    let piece = alloc::vec![7u8; 1 << 20];
    let mut total = 0u64;
    for _ in 0..6 << 10 {
        let (used, event) = x.feed(&piece).unwrap();
        assert!(matches!(event, Some(Event::Body(b)) if b.len() == used));
        total += used as u64;
    }
    assert_eq!(total, 6 << 30);
    assert_eq!(x.feed(&piece), Ok((0, Some(Event::End))));
}

#[test]
fn sends_in_pieces() {
    let mut r = request(Method::Post);
    r.body(Body::Whole(b"abc".to_vec())).unwrap();
    let mut x = Exchange::new(&r).unwrap();
    let mut sent = Vec::new();
    while !x.to_send().is_empty() {
        sent.push(x.to_send()[0]);
        x.sent(1);
    }
    assert!(String::from_utf8(sent).unwrap().ends_with("\r\n\r\nabc"));

    let len = MAX_SEND_PIECE * 2 + 5;
    r.body(Body::Streamed(len as u64)).unwrap();
    let mut x = Exchange::new(&r).unwrap();
    x.sent(x.to_send().len());
    let data = alloc::vec![1u8; len + 100];
    let mut done = 0;
    while x.wanted() > 0 {
        let took = x.supply(&data[done..]).unwrap();
        assert_eq!(x.supply(&data), Ok(0));
        done += took;
        x.sent(x.to_send().len());
    }
    assert_eq!(done, len);
    assert!(x.to_send().is_empty());

    // An early refusal stops the body.
    let mut x = Exchange::new(&r).unwrap();
    x.sent(x.to_send().len());
    x.supply(&data).unwrap();
    x.feed(b"HTTP/1.1 413 Big\r\nContent-Length: 0\r\n\r\n")
        .unwrap();
    assert!(x.to_send().is_empty());
}

/// A generator with a fixed seed.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn random_bytes_never_panic_or_grow() {
    let mut random = Random(0x5eed);
    let starts: [&[u8]; 4] = [
        b"",
        b"HTTP/1.1 200 OK\r\n",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n",
        SIZED.as_bytes(),
    ];
    let alphabet = b"\r\n\r\n0123456789abcdef;: \0HTP/.-xyz";
    for round in 0..20_000 {
        let mut x = Exchange::new(&request(Method::Get)).unwrap();
        let mut input = starts[round % starts.len()].to_vec();
        for _ in 0..random.next() % 200 {
            let pick = random.next();
            input.push(match pick % 4 {
                0 => (pick >> 8) as u8,
                _ => alphabet[(pick >> 8) as usize % alphabet.len()],
            });
        }
        let mut rest = &input[..];
        while let Ok((used, event)) = x.feed(&rest[..rest.len().min(13)]) {
            rest = &rest[used..];
            assert!(x.raw.capacity() <= 2 * MAX_HEAD);
            if used == 0 && event.is_none() {
                break;
            }
        }
        let _ = x.closed();
    }
    // Endless heads and chunk lines stop at their limits.
    let mut x = Exchange::new(&request(Method::Get)).unwrap();
    let endless = [b'a'; 1024];
    let failed = (0..100).find_map(|_| x.feed(&endless).err());
    assert_eq!(failed, Some(Error::Protocol(Protocol::HeadTooLong)));
    assert!(x.raw.capacity() <= 2 * MAX_HEAD);
    assert_eq!(x.feed(b""), Err(failed.unwrap()));
}
