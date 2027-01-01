//! Just enough of HTTP/1.1 for one page and its requests: one request per
//! connection, the head read whole and the body piece by piece, and a limit on
//! everything that is held in memory.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// The longest request line and headers.
pub const MAX_HEAD: usize = 4096;
/// The longest body that is taken whole: a prompt, or a piece of a picture.
/// Uploads of files are streamed and have no limit here.
pub const MAX_BODY: usize = 64 * 1024;
const MAX_HEADERS: usize = 48;
/// The longest size line and all the trailers of a chunked body.
const MAX_LINE: usize = 256;
const MAX_TRAILERS: usize = 1024;

/// Headers that two readers must not see differently: one of each.
const SINGLE: [&str; 13] = [
    "authorization",
    "content-length",
    "depth",
    "destination",
    "expect",
    "host",
    "if-range",
    "origin",
    "overwrite",
    "range",
    "transfer-encoding",
    "x-code",
    "content-range",
];

/// The request line and headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Head {
    pub method: String,
    /// Without the query, and still percent-encoded.
    pub path: String,
    pub query: String,
    /// Names in lower case.
    pub headers: Vec<(String, String)>,
    /// `Content-Length`.
    pub length: Option<u64>,
    /// The body comes in chunks. Only for `PUT`.
    pub chunked: bool,
    /// The sender waits for `100 Continue` before the body.
    pub expects: bool,
}

impl Head {
    /// The value of a header; `name` in lower case.
    pub fn header(&self, name: &str) -> Option<&str> {
        let found = self.headers.iter().find(|(n, _)| n == name);
        found.map(|(_, v)| v.as_str())
    }

    pub fn is_dav(&self) -> bool {
        is_dav(&self.path)
    }

    /// Whether it may change something.
    pub fn changes(&self) -> bool {
        !matches!(
            self.method.as_str(),
            "GET" | "HEAD" | "OPTIONS" | "PROPFIND"
        )
    }
}

fn is_dav(path: &str) -> bool {
    path == "/dav" || path.starts_with("/dav/")
}

/// A request that is refused, by its status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused(pub u16);

/// The head at the start of `bytes`, and its length, if all of it has come.
pub fn parse_head(bytes: &[u8]) -> Result<Option<(Head, usize)>, Refused> {
    let end = bytes.windows(4).position(|w| w == b"\r\n\r\n");
    let Some(end) = end.filter(|&e| e <= MAX_HEAD) else {
        return match bytes.len() >= MAX_HEAD + 4 {
            true => Err(Refused(431)),
            false => Ok(None),
        };
    };
    let text = core::str::from_utf8(&bytes[..end]).map_err(|_| Refused(400))?;
    // A bare line end is a line end to some readers and not to others.
    let bare = |line: &str| line.contains(['\r', '\n', '\0']);
    let mut lines = text.split("\r\n");
    let first_line = lines.next().unwrap_or("");
    if bare(first_line) {
        return Err(Refused(400));
    }
    let mut first = first_line.split(' ');
    let (method, target, version, rest) = (first.next(), first.next(), first.next(), first.next());
    if rest.is_some() || !matches!(version, Some("HTTP/1.1" | "HTTP/1.0")) {
        return Err(Refused(400));
    }
    let raw_path = target.map_or("", |t| t.split('?').next().unwrap_or(""));
    let method = method.unwrap_or("");
    let allowed = match method {
        "GET" | "HEAD" | "POST" => true,
        "PUT" => is_dav(raw_path) || raw_path == "/api/files/upload/chunk",
        "DELETE" => is_dav(raw_path) || raw_path == "/api/files",
        "OPTIONS" => is_dav(raw_path) || raw_path.starts_with("/v1/"),
        // For the WebDAV module to answer.
        "PROPFIND" | "PROPPATCH" | "MKCOL" | "COPY" | "MOVE" | "LOCK" | "UNLOCK" => {
            is_dav(raw_path)
        }
        _ => false,
    };
    if !allowed {
        return Err(Refused(405));
    }
    let target = target.filter(|t| t.starts_with('/')).ok_or(Refused(400))?;
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let mut headers: Vec<(String, String)> = Vec::new();
    for (n, line) in lines.enumerate() {
        let (name, value) = line.split_once(':').ok_or(Refused(400))?;
        // No space before the colon and no folded line: both have been used to
        // make two readers see different requests.
        if n >= MAX_HEADERS || name.is_empty() || name.contains([' ', '\t']) || bare(line) {
            return Err(Refused(400));
        }
        let name = name.to_ascii_lowercase();
        if SINGLE.contains(&name.as_str()) && headers.iter().any(|(h, _)| *h == name) {
            return Err(Refused(400));
        }
        headers.push((name, value.trim_matches([' ', '\t']).into()));
    }
    let mut head = Head {
        method: method.into(),
        path: path.into(),
        query: query.into(),
        headers,
        length: None,
        chunked: false,
        expects: false,
    };
    head.length = match head.header("content-length") {
        None => None,
        Some(v) if v.is_empty() || v.len() > 19 || !v.bytes().all(|b| b.is_ascii_digit()) => {
            return Err(Refused(400))
        }
        Some(v) => Some(v.parse().map_err(|_| Refused(400))?),
    };
    let new = version == Some("HTTP/1.1");
    if let Some(coding) = head.header("transfer-encoding") {
        if method != "PUT" {
            return Err(Refused(411));
        }
        // With a length as well, or from an old sender, it is not clear where
        // the body ends.
        if !new || head.length.is_some() || !coding.eq_ignore_ascii_case("chunked") {
            return Err(Refused(400));
        }
        head.chunked = true;
    }
    if head.length.is_none() && !head.chunked && matches!(method, "POST" | "PUT") {
        return Err(Refused(411));
    }
    let limit = crate::v1::body_limit(&head.path) as u64;
    if method != "PUT" && head.length.is_some_and(|l| l > limit) {
        return Err(Refused(413));
    }
    if let Some(expect) = head.header("expect") {
        if !expect.eq_ignore_ascii_case("100-continue") {
            return Err(Refused(417));
        }
        head.expects = new;
    }
    Ok(Some((head, end + 4)))
}

/// Where a chunked body is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// In the size line: the size so far, its digits, its bytes, and whether
    /// an extension has begun.
    Size {
        size: u64,
        digits: u8,
        line: usize,
        extension: bool,
    },
    SizeEnd(u64),
    Data(u64),
    DataCr,
    DataLf,
    /// At the start of a trailer line, or of the empty one that ends it all.
    Trailer(usize),
    TrailerText(usize),
    TrailerEnd(usize),
    LastLf,
    Done,
}

const SIZE: Part = Part::Size {
    size: 0,
    digits: 0,
    line: 0,
    extension: false,
};

/// The reader of a chunked body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunked(Part);

impl Default for Chunked {
    fn default() -> Self {
        Self(SIZE)
    }
}

impl Chunked {
    pub fn done(&self) -> bool {
        self.0 == Part::Done
    }

    /// Read some of `input`: how many bytes were used, and which of them are
    /// content. Call again with the rest. Nothing is used once it is done.
    pub fn step<'a>(&mut self, input: &'a [u8]) -> Result<(usize, &'a [u8]), Refused> {
        let bad = Err(Refused(400));
        let mut used = 0;
        while used < input.len() {
            if let Part::Data(left) = self.0 {
                let n = usize::try_from(left)
                    .unwrap_or(usize::MAX)
                    .min(input.len() - used);
                self.0 = match left - n as u64 {
                    0 => Part::DataCr,
                    more => Part::Data(more),
                };
                return Ok((used + n, &input[used..used + n]));
            }
            if self.0 == Part::Done {
                break;
            }
            let b = input[used];
            used += 1;
            self.0 = match self.0 {
                Part::Size {
                    size,
                    digits,
                    line,
                    extension,
                } => {
                    let digit = (b as char).to_digit(16).filter(|_| !extension);
                    match (digit, b) {
                        // Sixteen digits fill a u64.
                        (Some(d), _) if digits < 16 => Part::Size {
                            size: (size << 4) | u64::from(d),
                            digits: digits + 1,
                            line: line + 1,
                            extension,
                        },
                        (None, b'\r') if digits > 0 => Part::SizeEnd(size),
                        (None, b';') if digits > 0 && line < MAX_LINE => Part::Size {
                            size,
                            digits,
                            line: line + 1,
                            extension: true,
                        },
                        (None, _) if extension && b != b'\n' && line < MAX_LINE => Part::Size {
                            size,
                            digits,
                            line: line + 1,
                            extension,
                        },
                        _ => return bad,
                    }
                }
                Part::SizeEnd(0) if b == b'\n' => Part::Trailer(0),
                Part::SizeEnd(size) if b == b'\n' => Part::Data(size),
                Part::DataCr if b == b'\r' => Part::DataLf,
                Part::DataLf if b == b'\n' => SIZE,
                Part::Trailer(_) if b == b'\r' => Part::LastLf,
                Part::Trailer(n) | Part::TrailerText(n) if b != b'\r' && b != b'\n' => {
                    match n < MAX_TRAILERS {
                        true => Part::TrailerText(n + 1),
                        false => return bad,
                    }
                }
                Part::TrailerText(n) if b == b'\r' => Part::TrailerEnd(n),
                Part::TrailerEnd(n) if b == b'\n' => Part::Trailer(n),
                Part::LastLf if b == b'\n' => Part::Done,
                _ => return bad,
            };
        }
        Ok((used, &[]))
    }
}

/// What `Range` asks of a file of `size` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Range {
    /// All of it: there is no range, or one that may be ignored.
    All,
    /// `from..end`, not empty.
    Part(u64, u64),
    /// Nothing of the file: 416.
    Outside,
}

pub fn range(value: Option<&str>, size: u64) -> Range {
    let Some(spec) = value.and_then(|v| v.strip_prefix("bytes=")) else {
        return Range::All;
    };
    // Several ranges would need another kind of answer.
    let Some((a, b)) = spec.split_once('-') else {
        return Range::All;
    };
    let digits = |s: &str| {
        let good = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        // Too large for a u64 is past the end of any file.
        good.then(|| s.parse::<u64>().unwrap_or(u64::MAX))
    };
    match (digits(a), digits(b)) {
        (Some(from), None) if b.is_empty() => match from < size {
            true => Range::Part(from, size),
            false => Range::Outside,
        },
        (Some(from), Some(last)) if from <= last => match from < size {
            true => Range::Part(from, last.saturating_add(1).min(size)),
            false => Range::Outside,
        },
        (None, Some(n)) if a.is_empty() => match n > 0 && size > 0 {
            true => Range::Part(size - n.min(size), size),
            false => Range::Outside,
        },
        _ => Range::All,
    }
}

/// Percent decoding, once. `None` for a bad `%`, a byte that may not stand in a
/// URL, or a result that is not UTF-8.
pub fn decode(text: &str) -> Option<String> {
    let mut out = Vec::with_capacity(text.len());
    let mut bytes = text.bytes();
    let hex = |b: Option<u8>| (b? as char).to_digit(16);
    while let Some(b) = bytes.next() {
        out.push(match b {
            b'%' => (hex(bytes.next())? * 16 + hex(bytes.next())?) as u8,
            0x21..=0x7e => b,
            _ => return None,
        });
    }
    String::from_utf8(out).ok()
}

/// All but letters, digits and `-._~` as `%XX`.
pub fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            out += &format!("%{b:02X}");
        }
    }
    out
}

/// The decoded value of `name` in a query. A bad encoding or a second value is
/// an error.
pub fn parameter(query: &str, name: &str) -> Result<Option<String>, Refused> {
    let mut found = None;
    for pair in query.split('&') {
        let (n, v) = pair.split_once('=').unwrap_or((pair, ""));
        if n == name && found.replace(decode(v).ok_or(Refused(400))?).is_some() {
            return Err(Refused(400));
        }
    }
    Ok(found)
}

/// The number `name` has in a query.
pub fn number(query: &str, name: &str) -> Option<u64> {
    query
        .split('&')
        .filter_map(|p| p.split_once('='))
        .find(|(n, _)| *n == name)
        .and_then(|(_, v)| v.parse().ok())
}

/// The `Authorization` that a WebDAV client sends for `usb` and `code`.
pub fn basic(code: &str) -> String {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::from("Basic ");
    for chunk in format!("usb:{code}").as_bytes().chunks(3) {
        let mut v = 0u32;
        for i in 0..3 {
            v = (v << 8) | u32::from(*chunk.get(i).unwrap_or(&0));
        }
        for i in 0..4 {
            s.push(if i > chunk.len() {
                '='
            } else {
                alphabet[((v >> (18 - 6 * i)) & 63) as usize] as char
            });
        }
    }
    s
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        206 => "Partial Content",
        207 => "Multi-Status",
        304 => "Not Modified",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        411 => "Length Required",
        412 => "Precondition Failed",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        416 => "Range Not Satisfiable",
        417 => "Expectation Failed",
        421 => "Misdirected Request",
        422 => "Unprocessable Content",
        423 => "Locked",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "Bad Request",
    }
}

/// The page is one file: nothing else may run in it, or show it in a frame.
pub const POLICY: &str = "default-src 'none'; style-src 'unsafe-inline'; media-src blob:; \
     script-src 'unsafe-inline'; connect-src 'self'; img-src blob: data:; \
     base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The head of an answer. `extra` is whole header lines. The connection ends
/// after the answer.
pub fn response_head(status: u16, kind: &str, length: u64, extra: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: {kind}\r\n\
         Content-Length: {length}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         {extra}\
         Connection: close\r\n\r\n",
        reason(status)
    )
    .into_bytes()
}

/// [`response_head`] for an answer whose length is not known: it ends with the
/// connection.
pub fn stream_head(status: u16, kind: &str, extra: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} {}\r\n\
         Content-Type: {kind}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n\
         {extra}\
         Connection: close\r\n\r\n",
        reason(status)
    )
    .into_bytes()
}

/// A whole answer of text.
pub fn answer(status: u16, kind: &str, body: &[u8]) -> Vec<u8> {
    let kind = format!("{kind}; charset=utf-8");
    let policy = format!("Content-Security-Policy: {POLICY}\r\n");
    let mut out = response_head(status, &kind, body.len() as u64, &policy);
    out.extend_from_slice(body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &[u8] = b"POST /api/send?a=1&n=42 HTTP/1.1\r\nHost: 192.168.77.1\r\n\
        x-code:  123456 \r\nContent-Length: 5\r\n\r\nhello, and more";

    #[test]
    fn a_head_is_read_once_it_is_whole() {
        let body = GOOD.windows(5).position(|w| w == b"hello").unwrap();
        for n in 0..body {
            assert_eq!(parse_head(&GOOD[..n]), Ok(None), "{n} bytes");
        }
        let (r, used) = parse_head(GOOD).unwrap().unwrap();
        assert_eq!(used, body);
        assert_eq!((r.method.as_str(), r.path.as_str()), ("POST", "/api/send"));
        assert_eq!(
            (r.header("host"), r.header("x-code"), r.length),
            (Some("192.168.77.1"), Some("123456"), Some(5))
        );
        assert_eq!(
            (number(&r.query, "n"), number(&r.query, "x")),
            (Some(42), None)
        );
        let (r, _) = parse_head(b"GET / HTTP/1.1\r\n\r\n").unwrap().unwrap();
        assert_eq!(
            (r.method.as_str(), r.path.as_str(), r.length),
            ("GET", "/", None)
        );
    }

    #[test]
    fn bad_requests_are_refused_by_status() {
        let with = |head: &str| {
            parse_head(format!("{head}\r\n\r\n").as_bytes())
                .unwrap_err()
                .0
        };
        for (head, status) in [
            ("PUT / HTTP/1.1", 405),
            ("DELETE /api/send HTTP/1.1", 405),
            ("OPTIONS /api/send HTTP/1.1", 405),
            ("TRACE /dav/ HTTP/1.1", 405),
            ("GET / HTTP/2", 400),
            ("GET  / HTTP/1.1", 400),
            ("GET / HTTP/1.1 x", 400),
            ("GET http://other/ HTTP/1.1", 400),
            ("", 400),
            ("POST / HTTP/1.1", 411),
            ("POST / HTTP/1.1\r\nTransfer-Encoding: chunked", 411),
            ("PUT /dav/a HTTP/1.1", 411),
            ("PUT /dav/a HTTP/1.1\r\nTransfer-Encoding: gzip", 400),
            ("PUT /dav/a HTTP/1.0\r\nTransfer-Encoding: chunked", 400),
            (
                "PUT /dav/a HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 1",
                400,
            ),
            (
                "PUT /dav/a HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
                400,
            ),
            ("POST / HTTP/1.1\r\nContent-Length: 65537", 413),
            ("GET / HTTP/1.1\r\nContent-Length: 65537", 413),
            (
                "POST / HTTP/1.1\r\nContent-Length: 99999999999999999999",
                400,
            ),
            ("POST / HTTP/1.1\r\nContent-Length: +5", 400),
            ("POST / HTTP/1.1\r\nContent-Length: -1", 400),
            (
                "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2",
                400,
            ),
            ("GET / HTTP/1.1\r\nHost: a\r\nhost: b", 400),
            ("GET / HTTP/1.1\r\nX-Code: a\r\nX-Code: a", 400),
            ("GET / HTTP/1.1\r\nRange: bytes=0-\r\nRange: bytes=1-", 400),
            ("GET / HTTP/1.1\r\nHost : a", 400),
            ("GET / HTTP/1.1\r\n folded: a", 400),
            ("GET / HTTP/1.1\r\nnothing", 400),
            ("GET / HTTP/1.1\r\na: b\nContent-Length: 4", 400),
            ("GET / HTTP/1.1\r\nExpect: something", 417),
        ] {
            assert_eq!(with(head), status, "{head:?}");
        }
        assert_eq!(parse_head(b"GET /\xff HTTP/1.1\r\n\r\n"), Err(Refused(400)));
        assert_eq!(parse_head(&[b'a'; MAX_HEAD + 4]), Err(Refused(431)));
        let many = format!("GET / HTTP/1.1{}", "\r\na: b".repeat(MAX_HEADERS + 1));
        assert_eq!(with(&many), 400);
    }

    #[test]
    fn lengths_are_64_bit_and_continue_is_asked_for() {
        let head = |text: &str| parse_head(text.as_bytes()).unwrap().unwrap().0;
        let r = head(
            "PUT /dav/a HTTP/1.1\r\nContent-Length: 8589934592\r\nExpect: 100-Continue\r\n\r\n",
        );
        assert_eq!(
            (r.length, r.expects, r.chunked),
            (Some(1 << 33), true, false)
        );
        let r = head("PUT /dav/a HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n");
        assert_eq!((r.length, r.chunked), (None, true));
    }

    /// The content of a chunked body given in pieces of `step` bytes.
    fn unchunk(body: &[u8], step: usize) -> Result<(Vec<u8>, bool, usize), Refused> {
        let (mut c, mut out, mut used) = (Chunked::default(), Vec::new(), 0);
        for piece in body.chunks(step) {
            let mut rest = piece;
            while !rest.is_empty() && !c.done() {
                let (n, data) = c.step(rest)?;
                out.extend_from_slice(data);
                rest = &rest[n..];
                used += n;
            }
        }
        Ok((out, c.done(), used))
    }

    #[test]
    fn chunks_are_read_however_they_are_cut() {
        let body = b"5\r\nhello\r\nA;name=x\r\n, chunked!\r\n0\r\nX-Sum: 1\r\n\r\nrest";
        for step in 1..body.len() {
            let got = unchunk(body, step).unwrap();
            assert_eq!(
                got,
                (b"hello, chunked!".to_vec(), true, body.len() - 4),
                "{step}"
            );
        }
        for bad in [
            "x\r\n",
            "\r\n",
            " 1\r\na\r\n",
            "1\na\r\n",
            "1\r\nab\r\n",
            "1\r\na\n",
            "11111111111111111\r\n",
            "0\r\n\n",
        ] {
            assert!(unchunk(bad.as_bytes(), 3).is_err(), "{bad:?}");
        }
        let long = format!("1;{}\r\n", "a".repeat(MAX_LINE));
        assert!(unchunk(long.as_bytes(), 7).is_err());
        let trailers = format!("0\r\n{}", "a: b\r\n".repeat(MAX_TRAILERS));
        assert!(unchunk(trailers.as_bytes(), 7).is_err());
    }

    #[test]
    fn ranges_at_the_edges() {
        use Range::{All, Outside, Part};
        for (value, size, want) in [
            ("bytes=0-0", 10, Part(0, 1)),
            ("bytes=9-9", 10, Part(9, 10)),
            ("bytes=9-100", 10, Part(9, 10)),
            ("bytes=10-", 10, Outside),
            ("bytes=0-", 0, Outside),
            ("bytes=-1", 10, Part(9, 10)),
            ("bytes=-100", 10, Part(0, 10)),
            ("bytes=-0", 10, Outside),
            ("bytes=-5", 0, Outside),
            ("bytes=99999999999999999999-", 10, Outside),
            ("bytes=0-99999999999999999999", 10, Part(0, 10)),
            ("bytes=5-4", 10, All),
            ("bytes=0-1,3-4", 10, All),
            ("bytes=a-", 10, All),
            ("items=0-1", 10, All),
            ("bytes=4294967296-", 1 << 40, Part(1 << 32, 1 << 40)),
        ] {
            assert_eq!(range(Some(value), size), want, "{value} of {size}");
        }
        assert_eq!(range(None, 10), All);
    }

    #[test]
    fn percent_signs_are_decoded_once_and_strictly() {
        assert_eq!(decode("a%2Fb%20%e6%a8%a1+").as_deref(), Some("a/b 模+"),);
        assert_eq!(decode("%252e").as_deref(), Some("%2e"));
        for bad in ["%", "%1", "%zz", "%+1", "%ff", "a b", "é"] {
            assert_eq!(decode(bad), None, "{bad}");
        }
        assert_eq!(
            decode(&encode("模型 1/%?&.gguf")).unwrap(),
            "模型 1/%?&.gguf"
        );
        assert_eq!(parameter("path=a&x", "path"), Ok(Some("a".into())));
        assert_eq!(parameter("x=1", "path"), Ok(None));
        assert_eq!(parameter("path=a&path=b", "path"), Err(Refused(400)));
        assert_eq!(parameter("path=%", "path"), Err(Refused(400)));
    }

    #[test]
    fn the_password_of_a_dav_client() {
        assert_eq!(basic("123456"), "Basic dXNiOjEyMzQ1Ng==");
    }

    #[test]
    fn no_bytes_make_a_parser_panic() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let chunked: &[u8] = b"5;a\r\nhello\r\n0\r\nt: 1\r\n\r\n";
        for i in 0..200_000 {
            let mut b = [GOOD, chunked][i % 2].to_vec();
            for _ in 0..=next() % 6 {
                let at = next() as usize % b.len();
                match next() % 3 {
                    0 => b[at] = next() as u8,
                    1 => b.truncate(at.max(1)),
                    _ => b.insert(at, b"\r\n: 0\0f;%"[next() as usize % 9]),
                }
            }
            if i % 2 == 0 {
                let _ = parse_head(&b);
                let text = String::from_utf8_lossy(&b);
                let _ = (decode(&text), parameter(&text, "a"), range(Some(&text), 9));
            } else {
                let _ = unchunk(&b, 1 + next() as usize % 8);
            }
        }
    }
}
