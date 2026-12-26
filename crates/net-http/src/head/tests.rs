use super::*;

fn head(lines: &str) -> Result<Head, Error> {
    Head::parse(alloc::format!("HTTP/1.1 200 OK\r\n{lines}\r\n").as_bytes())
}

#[test]
fn headers() {
    let h = head("A: 1\r\nb:  two words \r\nA: 3\r\n").unwrap();
    assert_eq!(h.status, 200);
    assert_eq!(h.header("a"), Some("1"));
    assert_eq!(h.header("B"), Some("two words"));
    assert_eq!(h.all("a").count(), 2);
    assert!(!alloc::format!("{h:?}").contains("two words"));
    for bad in [
        "A : 1\r\n",
        " folded\r\n",
        "novalue\r\n",
        ": x\r\n",
        "A(: 1\r\n",
    ] {
        assert_eq!(head(bad).err(), Some(BAD), "{bad:?}");
    }
    let many = "a: b\r\n".repeat(MAX_RESPONSE_HEADERS + 1);
    assert_eq!(
        head(&many).err(),
        Some(Error::Protocol(Protocol::HeadTooLong))
    );
}

#[test]
fn status_lines() {
    let parse = |s: &str| Head::parse(alloc::format!("{s}\r\n\r\n").as_bytes()).map(|h| h.status);
    assert_eq!(parse("HTTP/1.0 404"), Ok(404));
    assert_eq!(parse("HTTP/1.1 204 "), Ok(204));
    assert_eq!(
        parse("HTTP/2 200 OK"),
        Err(Error::Protocol(Protocol::Version))
    );
    for bad in [
        "HTTP/1.2 200 OK",
        "HTTP/1.1 20 OK",
        "HTTP/1.1 2000",
        "HTTP/1.1 099",
    ] {
        assert_eq!(parse(bad), Err(BAD), "{bad}");
    }
}

#[test]
fn lengths_and_ranges() {
    let length = |s: &str| head(s).unwrap().length();
    assert_eq!(length(""), Ok(None));
    assert_eq!(
        length("Content-Length: 7\r\ncontent-length: 7\r\n"),
        Ok(Some(7))
    );
    assert_eq!(
        length("Content-Length: 7\r\nContent-Length: 8\r\n"),
        Err(Error::Protocol(Protocol::Framing))
    );
    for bad in ["-1", "+1", "1,1", "0x1", "", "18446744073709551616"] {
        let lines = alloc::format!("Content-Length: {bad}\r\n");
        assert_eq!(
            length(&lines),
            Err(Error::Protocol(Protocol::BadLength)),
            "{bad}"
        );
    }
    let range = |s: &str| {
        head(&alloc::format!("Content-Range: {s}\r\n"))
            .unwrap()
            .content_range()
    };
    let full = range("bytes 5-9/10").unwrap();
    assert_eq!((full.start, full.end, full.total), (5, 9, Some(10)));
    assert_eq!(range("bytes 0-0/*").unwrap().total, None);
    for bad in [
        "bytes */10",
        "bytes 9-5/10",
        "bytes 5-10/10",
        "items 0-0/1",
        "bytes 0-0/x",
    ] {
        assert_eq!(range(bad), None, "{bad}");
    }
}

#[test]
fn etags_and_retry_after() {
    let h = head("ETag: \"abc\"\r\n").unwrap();
    assert_eq!(h.strong_etag(), Some("\"abc\""));
    for weak in ["W/\"abc\"", "abc", "\""] {
        let h = head(&alloc::format!("ETag: {weak}\r\n")).unwrap();
        assert_eq!(h.strong_etag(), None, "{weak}");
    }
    let after = |v: &str, now| {
        head(&alloc::format!("Retry-After: {v}\r\n"))
            .unwrap()
            .retry_after_ms(now)
    };
    assert_eq!(after("7", None), Some(7000));
    assert_eq!(after("Sun, 06 Nov 1994 08:49:37 GMT", None), None);
    assert_eq!(
        after("Sun, 06 Nov 1994 08:49:37 GMT", Some(784_111_700)),
        Some(77_000)
    );
    assert_eq!(
        after("Thu, 01 Mar 2024 00:00:00 GMT", Some(1_709_251_190)),
        Some(10_000)
    );
    assert_eq!(after("Thu, 01 Jan 1970 00:00:00 GMT", Some(9)), Some(0));
    assert_eq!(after("soon", Some(0)), None);
}
