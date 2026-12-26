//! WebDAV (RFC 4918, classes 1 and 2) on a [`Volume`], under `/dav/`. The
//! server has checked host, code and origin; it calls [`serve`], and keeps a
//! [`State`] for the locks. `docs/usb-files/WEBDAV.md` says what is done and
//! what is not.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use file_share::{Entry, FileError, Volume, WriteId};

use crate::exchange::{FileBody, Next, Response, Sink, Whole};
use crate::http::{self, Head, Range};

mod copy;
mod lock;
mod locking;
mod props;
mod xml;

pub(crate) use copy::relocate;

pub use lock::State;
use lock::{Change, Term};

const METHODS: &str = "OPTIONS, GET, HEAD, PUT, DELETE, PROPFIND, PROPPATCH, MKCOL, COPY, MOVE, \
                       LOCK, UNLOCK";

/// Whether this `Authorization` is Basic with `code` as the password. Any user
/// name will do: Windows sends its own, and only the code is a secret.
pub fn password_is(authorization: &str, code: &str) -> bool {
    let value = match authorization.split_once(' ') {
        Some((scheme, value)) if scheme.eq_ignore_ascii_case("basic") => value.trim(),
        _ => return false,
    };
    let mut plain = Vec::new();
    let (mut bits, mut held) = (0u32, 0);
    for b in value.trim_end_matches('=').bytes() {
        let six = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return false,
        };
        bits = (bits << 6 | u32::from(six)) & 0xffff;
        held += 6;
        if held >= 8 {
            held -= 8;
            plain.push((bits >> held) as u8);
        }
    }
    let mut parts = plain.splitn(2, |&b| b == b':');
    let _user = parts.next();
    parts.next() == Some(code.as_bytes())
}

/// An answer as a WebDAV client wants it, with `extra` header lines.
fn answer(status: u16, kind: &str, body: &[u8], extra: &str) -> Vec<u8> {
    let mut all =
        format!("DAV: 1, 2\r\nAllow: {METHODS}\r\nContent-Security-Policy: sandbox\r\n{extra}");
    if status == 401 {
        all += "WWW-Authenticate: Basic realm=\"USB\"\r\n";
    }
    let mut out = http::response_head(status, kind, body.len() as u64, &all);
    out.extend_from_slice(body);
    out
}

/// [`answer`] for the server, which asks for the code this way.
pub fn reply(status: u16, kind: &str, body: &[u8], head: bool) -> Vec<u8> {
    let mut out = answer(status, kind, body, "");
    if head {
        out.truncate(out.len() - body.len());
    }
    out
}

fn empty(status: u16) -> Response {
    answer(status, "text/plain", b"", "").into()
}

fn xml_answer(status: u16, body: &str, extra: &str) -> Response {
    answer(
        status,
        "application/xml; charset=utf-8",
        body.as_bytes(),
        extra,
    )
    .into()
}

fn status_of(error: FileError) -> u16 {
    match error {
        FileError::BadPath | FileError::BadOffset => 400,
        FileError::NotFound => 404,
        FileError::Full => 507,
        FileError::TooLarge => 413,
        FileError::ReadOnly => 403,
        FileError::Busy => 423,
        FileError::Io | FileError::Corrupt => 500,
        _ => 409,
    }
}

fn failed(error: FileError) -> Response {
    empty(status_of(error))
}

/// 423, saying which lock is in the way.
fn locked(path: &str, condition: &str) -> Response {
    let body = format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:error xmlns:D=\"DAV:\"><D:{condition}>\
         <D:href>{}</D:href></D:{condition}></D:error>",
        href(path, false)
    );
    xml_answer(423, &body, "")
}

/// The volume's path of a URL's path under `/dav`. Each part is decoded by
/// itself, so that an encoded `/` cannot make two of one.
fn target(url: &str) -> Option<String> {
    let rest = url.strip_prefix("/dav")?;
    if !rest.is_empty() && !rest.starts_with('/') {
        return None;
    }
    let rest = rest.strip_prefix('/').unwrap_or("");
    if rest.is_empty() {
        return Some(String::new());
    }
    let rest = rest.strip_suffix('/').unwrap_or(rest);
    let mut path = String::new();
    for part in rest.split('/') {
        let part = http::decode(part)?;
        if part.is_empty() || part.contains('/') {
            return None;
        }
        if !path.is_empty() {
            path.push('/');
        }
        path += &part;
    }
    file_share::check_path(&path).ok()?;
    Some(path)
}

/// The URL's path of a volume's path; a folder's ends in a slash.
fn href(path: &str, folder: bool) -> String {
    let mut out = String::from("/dav");
    for part in path.split('/').filter(|p| !p.is_empty()) {
        out.push('/');
        out += &http::encode(part);
    }
    if folder || path.is_empty() {
        out.push('/');
    }
    out
}

/// The path of a URL that a header names: a path, or a whole URL of the host
/// this request was sent to. `Err` is the status for it.
fn resolve(head: &Head, url: &str) -> Result<String, u16> {
    let path = match url.split_once("://") {
        Some((scheme, rest)) => {
            let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            let bare = |h: &str| String::from(h.strip_suffix(":80").unwrap_or(h));
            let ours = head.header("host").unwrap_or("");
            if !scheme.eq_ignore_ascii_case("http") || bare(host) != bare(ours) {
                return Err(502);
            }
            path
        }
        None => url,
    };
    let path = path.split(['?', '#']).next().unwrap_or("");
    if !(path == "/dav" || path.starts_with("/dav/")) {
        return Err(403);
    }
    target(path).ok_or(400)
}

fn join(folder: &str, name: &str) -> String {
    match (folder, name) {
        ("", _) => name.into(),
        (_, "") => folder.into(),
        _ => format!("{folder}/{name}"),
    }
}

fn parent(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |p| p.0)
}

fn etag(state: &State, e: &Entry) -> String {
    format!("\"{:08x}-{:x}-{:x}\"", state.salt, e.version, e.size)
}

/// The lock tokens a request shows.
fn tokens(head: &Head) -> Vec<&str> {
    let lists = head.header("if").and_then(lock::parse_if);
    lists
        .into_iter()
        .flatten()
        .flat_map(|l| l.terms)
        .filter_map(|(not, term)| match term {
            Term::Token(t) if !not => Some(t),
            _ => None,
        })
        .collect()
}

/// 423 if a lock forbids one of `changes`.
fn guard(head: &Head, state: &State, changes: &[Change<'_>]) -> Result<(), Response> {
    let shown = tokens(head);
    changes.iter().try_for_each(|c| {
        state
            .allows(c, &shown)
            .map_err(|at| locked(&at, "lock-token-submitted"))
    })
}

/// `If-Match`, `If-None-Match` and `If`, for the resource at `path`.
fn conditions(head: &Head, volume: &dyn Volume, state: &State, path: &str) -> Result<(), Response> {
    let tag_of = |p: &str| volume.stat(p).ok().map(|e| etag(state, &e));
    let tag = tag_of(path);
    let listed = |value: &str, weak: bool| {
        value.split(',').map(str::trim).any(|t| {
            let t = if weak {
                t.strip_prefix("W/").unwrap_or(t)
            } else {
                t
            };
            t == "*" && tag.is_some() || Some(t) == tag.as_deref()
        })
    };
    if head.header("if-match").is_some_and(|v| !listed(v, false)) {
        return Err(empty(412));
    }
    if head
        .header("if-none-match")
        .is_some_and(|v| listed(v, true))
    {
        let read = matches!(head.method.as_str(), "GET" | "HEAD");
        return Err(match &tag {
            Some(tag) if read => answer(304, "text/plain", b"", &format!("ETag: {tag}\r\n")).into(),
            _ => empty(412),
        });
    }
    let Some(value) = head.header("if") else {
        return Ok(());
    };
    let lists = lock::parse_if(value).ok_or_else(|| empty(400))?;
    let holds = lists.iter().any(|list| {
        // A resource that is not ours has no locks and no tags.
        let resource = match list.resource {
            Some(url) => resolve(head, url).ok(),
            None => Some(path.into()),
        };
        list.terms.iter().all(|(not, term)| {
            let resource = resource.as_deref();
            let is = match term {
                Term::Token(t) => resource.is_some_and(|r| {
                    let held = |l: &lock::Lock| l.token == *t && l.covers(r);
                    state.locks.iter().any(held)
                }),
                Term::Tag(t) => resource.and_then(tag_of).as_deref() == Some(*t),
            };
            is != *not
        })
    });
    match holds {
        true => Ok(()),
        false => Err(empty(412)),
    }
}

/// A request that has been checked: what to do with it.
pub fn serve(head: &Head, volume: &mut dyn Volume, state: &mut State) -> Next {
    let Some(path) = target(&head.path) else {
        return Next::Reply(empty(400));
    };
    // Two of one of these could be read two ways.
    let twice = ["if", "if-match", "if-none-match", "lock-token", "timeout"];
    if twice
        .iter()
        .any(|n| head.headers.iter().filter(|(h, _)| h == n).count() > 1)
    {
        return Next::Reply(empty(400));
    }
    state.prune(volume);
    let out = match head.method.as_str() {
        "OPTIONS" => Ok(answer(200, "text/plain", b"", "MS-Author-Via: DAV\r\n").into()),
        "GET" | "HEAD" => return get(head, volume, state, path),
        "PUT" => return put(head, volume, state, path),
        "DELETE" => delete(head, volume, state, &path),
        "MKCOL" => mkcol(head, volume, state, &path),
        "COPY" | "MOVE" => return copy::serve(head, volume, state, path),
        "PROPFIND" => return props::find(head, path),
        "PROPPATCH" => return props::patch(head, volume, state, path),
        "LOCK" => return locking::lock(head, path),
        "UNLOCK" => locking::unlock(head, state, &path),
        _ => Ok(empty(405)),
    };
    Next::Reply(out.unwrap_or_else(|refused| refused))
}

/// A body that is read whole, then acted on with the locks at hand.
pub(crate) struct Ask<F>(Whole<Keep>, Option<F>);

type Keep = fn(&mut dyn Volume, &[u8]) -> Response;

impl<F: FnOnce(&mut dyn Volume, &mut State, &[u8]) -> Next> Ask<F> {
    pub(crate) fn next(then: F) -> Next
    where
        F: 'static,
    {
        // The whole-body taker gives back what it kept as an answer.
        let keep: Keep = |_, bytes| bytes.to_vec().into();
        Next::Body(Box::new(Ask(Whole::new(keep), Some(then))))
    }
}

impl<F: FnOnce(&mut dyn Volume, &mut State, &[u8]) -> Next> Sink for Ask<F> {
    fn data(&mut self, volume: &mut dyn Volume, piece: &[u8]) -> Result<(), Response> {
        self.0.data(volume, piece)
    }

    fn end(&mut self, _: &mut dyn Volume) -> Response {
        empty(500)
    }

    fn finish(&mut self, volume: &mut dyn Volume, state: &mut State) -> Next {
        let body = self.0.end(volume).bytes;
        match self.1.take() {
            Some(then) => {
                state.prune(volume);
                then(volume, state, &body)
            }
            None => Next::Reply(empty(500)),
        }
    }
}

fn get(head: &Head, volume: &mut dyn Volume, state: &State, path: String) -> Next {
    let e = match volume.stat(&path) {
        Ok(e) => e,
        Err(e) => return Next::Reply(failed(e)),
    };
    if let Err(refused) = conditions(head, volume, state, &path) {
        return Next::Reply(refused);
    }
    let read = head.method == "GET";
    if e.directory {
        return match read {
            true => Next::Job(props::names(path)),
            false => Next::Reply(empty(200)),
        };
    }
    let tag = etag(state, &e);
    // A range of another content would be a broken file: then all of it.
    let same = head.header("if-range").is_none_or(|v| v == tag);
    let asked = head.header("range").filter(|_| same && read);
    let mut extra = format!(
        "DAV: 1, 2\r\nAccept-Ranges: bytes\r\nETag: {tag}\r\nLast-Modified: {}\r\n\
         Content-Security-Policy: sandbox\r\n\
         Content-Disposition: attachment; filename*=UTF-8''{}\r\n",
        props::http_date(e.version),
        http::encode(&e.name)
    );
    let (status, at, end) = match http::range(asked, e.size) {
        Range::All => (200, 0, e.size),
        Range::Part(from, end) => {
            extra += &format!("Content-Range: bytes {from}-{}/{}\r\n", end - 1, e.size);
            (206, from, end)
        }
        Range::Outside => {
            extra += &format!("Content-Range: bytes */{}\r\n", e.size);
            let bytes = http::response_head(416, "application/octet-stream", 0, &extra);
            return Next::Reply(bytes.into());
        }
    };
    let bytes = http::response_head(status, "application/octet-stream", end - at, &extra);
    let file = (read && at < end).then_some(FileBody {
        path,
        version: e.version,
        at,
        end,
    });
    Next::Reply(Response { bytes, file })
}

/// A file on its way in. It takes the old one's place only when it is whole.
struct Put {
    head: Head,
    path: String,
    id: WriteId,
    at: u64,
    /// How long the client said it is.
    expected: Option<u64>,
}

impl Sink for Put {
    fn data(&mut self, volume: &mut dyn Volume, piece: &[u8]) -> Result<(), Response> {
        volume.write_at(self.id, self.at, piece).map_err(failed)?;
        self.at += piece.len() as u64;
        Ok(())
    }

    fn end(&mut self, _: &mut dyn Volume) -> Response {
        empty(500)
    }

    fn finish(&mut self, volume: &mut dyn Volume, state: &mut State) -> Next {
        state.prune(volume);
        let old = volume.stat(&self.path).is_ok();
        // Others went on while it came: a lock or a new content may be there.
        let allowed = conditions(&self.head, volume, state, &self.path).and_then(|()| {
            let change = Change {
                path: &self.path,
                member: !old,
                tree: false,
            };
            guard(&self.head, state, &[change])
        });
        // A volume may take a file that is shorter than was said: it must not.
        let whole = match self.expected {
            Some(n) if n != self.at => Err(empty(400)),
            _ => Ok(()),
        };
        let done = whole
            .and(allowed)
            .and_then(|()| volume.commit(self.id, None).map_err(failed));
        Next::Reply(match done {
            Ok(e) => {
                let extra = format!("ETag: {}\r\n", etag(state, &e));
                let status = if old { 204 } else { 201 };
                answer(status, "text/plain", b"", &extra).into()
            }
            Err(refused) => {
                volume.abort(self.id);
                refused
            }
        })
    }

    fn unfinished(&self) -> Option<WriteId> {
        Some(self.id)
    }

    fn transfer(&self) -> bool {
        true
    }
}

fn put(head: &Head, volume: &mut dyn Volume, state: &State, path: String) -> Next {
    let mut begin = || -> Result<(WriteId, Option<u64>), Response> {
        let old = volume.stat(&path);
        if path.is_empty() || old.as_ref().is_ok_and(|e| e.directory) {
            return Err(empty(405));
        }
        // A part of a file in place of all of it would ruin it.
        if head.header("content-range").is_some() {
            return Err(empty(400));
        }
        conditions(head, volume, state, &path)?;
        let change = Change {
            path: &path,
            member: old.is_err(),
            tree: false,
        };
        guard(head, state, &[change])?;
        // macOS sends chunks and says the length here: a file that will not
        // fit is refused before its first byte, and a short one is not kept.
        let expected = head.header("x-expected-entity-length");
        let size = head.length.or(expected.and_then(|v| v.parse().ok()));
        let id = volume.create(&path, size, true).map_err(failed)?;
        Ok((id, size))
    };
    match begin() {
        Ok((id, expected)) => Next::Body(Box::new(Put {
            head: head.clone(),
            path,
            id,
            at: 0,
            expected,
        })),
        Err(refused) => Next::Reply(refused),
    }
}

fn delete(
    head: &Head,
    volume: &mut dyn Volume,
    state: &mut State,
    path: &str,
) -> Result<Response, Response> {
    if path.is_empty() {
        return Err(empty(403));
    }
    let e = volume.stat(path).map_err(failed)?;
    let depth = head.header("depth");
    if e.directory && depth.is_some_and(|d| !d.eq_ignore_ascii_case("infinity")) {
        return Err(empty(400));
    }
    conditions(head, volume, state, path)?;
    let change = Change {
        path,
        member: true,
        tree: true,
    };
    guard(head, state, &[change])?;
    volume.remove(path, true).map_err(failed)?;
    state.prune(volume);
    Ok(empty(204))
}

fn mkcol(
    head: &Head,
    volume: &mut dyn Volume,
    state: &State,
    path: &str,
) -> Result<Response, Response> {
    // RFC 4918 has no body for it.
    if head.chunked || head.length.is_some_and(|l| l > 0) {
        return Err(empty(415));
    }
    if path.is_empty() || volume.stat(path).is_ok() {
        return Err(empty(405));
    }
    conditions(head, volume, state, path)?;
    let change = Change {
        path,
        member: true,
        tree: false,
    };
    guard(head, state, &[change])?;
    volume.mkdir(path).map_err(failed)?;
    Ok(empty(201))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_user_with_the_code() {
        // usb:314159, ADMIN\me:314159, :314159
        for good in [
            "Basic dXNiOjMxNDE1OQ==",
            "basic QURNSU5cbWU6MzE0MTU5",
            "Basic OjMxNDE1OQ==",
        ] {
            assert!(password_is(good, "314159"), "{good}");
        }
        // usb:314158, 314159, usb:314159x, not base64, another scheme
        for bad in [
            "Basic dXNiOjMxNDE1OA==",
            "Basic MzE0MTU5",
            "Basic dXNiOjMxNDE1OXg=",
            "Basic !!",
            "Bearer dXNiOjMxNDE1OQ==",
            "Basic",
        ] {
            assert!(!password_is(bad, "314159"), "{bad}");
        }
    }

    #[test]
    fn paths_and_hrefs() {
        for (url, path) in [
            ("/dav", ""),
            ("/dav/", ""),
            ("/dav/a/", "a"),
            ("/dav/a%20b/%26%3C%25", "a b/&<%"),
            ("/dav/%F0%9F%98%80", "\u{1f600}"),
        ] {
            assert_eq!(target(url).as_deref(), Some(path), "{url}");
        }
        for url in [
            "/davx",
            "/dav//",
            "/dav//a",
            "/dav/..",
            "/dav/%2e%2e",
            "/dav/a%2Fb",
            "/dav/%00",
            "/dav/%ff",
            "/dav/a%3Ab",
        ] {
            assert_eq!(target(url), None, "{url}");
        }
        assert_eq!(href("", false), "/dav/");
        assert_eq!(href("a b/&", true), "/dav/a%20b/%26/");
    }
}
