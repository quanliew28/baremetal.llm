//! The file API behind `/api/`: see `docs/usb-files/HTTP-API.md`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use file_share::{check_path, Entry, FileError, Ownership, Progress, Volume, WriteId};

use crate::dav;
use crate::exchange::{FileBody, Next, Response, Sink, Whole};
use crate::http::{self, Head, Range};
use crate::json::{self, Value};

/// Entries in one answer of `GET /api/files`.
const PAGE_LEN: usize = 200;

/// Whether `path` is one of this module's.
pub fn owns(path: &str) -> bool {
    path == "/api/storage"
        || path == "/api/transfers"
        || path == "/api/files"
        || path.starts_with("/api/files/")
}

/// The status, the word and the sentence of each error.
fn table(error: FileError) -> (u16, &'static str, &'static str) {
    match error {
        FileError::BadPath => (400, "bad_path", "That name or path is not allowed."),
        FileError::NotFound => (404, "not_found", "It is not there."),
        FileError::Exists => (409, "exists", "Something with that name is already there."),
        FileError::NoParent => (409, "no_parent", "The folder to put it in does not exist."),
        FileError::WrongKind => (409, "wrong_kind", "A file and a folder were mixed up."),
        FileError::OtherVolume => (
            409,
            "other_volume",
            "A rename cannot take it from the memory to the USB disk or back.",
        ),
        FileError::NotEmpty => (409, "not_empty", "The folder is not empty."),
        FileError::Full => (507, "full", "There is not enough room."),
        FileError::TooLarge => (
            413,
            "too_large",
            "The USB disk is FAT32, which cannot hold a file of 4 GiB or more.",
        ),
        FileError::ReadOnly => (403, "read_only", "The storage is read-only."),
        FileError::Busy => (423, "busy", "It is in use now."),
        FileError::BadOffset => (
            409,
            "bad_offset",
            "That piece does not follow the last one.",
        ),
        FileError::Digest => (
            422,
            "digest",
            "What arrived differs from the file that was sent.",
        ),
        FileError::Corrupt => (500, "corrupt", "The storage is damaged."),
        FileError::Io => (500, "io", "The storage failed."),
    }
}

fn reply(status: u16, body: &str) -> Response {
    http::answer(status, "application/json", body.as_bytes()).into()
}

/// An error that the page can show and act on.
pub fn failure(status: u16, word: &str, sentence: &str) -> Response {
    let body = format!(
        "{{\"error\":{},\"code\":\"{word}\"}}",
        json::string(sentence)
    );
    reply(status, &body)
}

pub fn failed(error: FileError) -> Response {
    let (status, word, sentence) = table(error);
    failure(status, word, sentence)
}

/// Why the volume cannot be used now, if it cannot.
pub fn away(volume: &dyn Volume) -> Option<Response> {
    let why = match volume.info().ownership {
        Ownership::LocalReadWrite | Ownership::LocalReadOnly | Ownership::RecoveryRequired => {
            return None
        }
        Ownership::Offline => "The storage is offline.",
        Ownership::ExportPreparing => "The storage is being handed to the computer.",
        Ownership::HostOwned => "The computer has the USB disk. Eject it there first.",
        Ownership::ImportValidating => "The phone is checking the disk it got back.",
    };
    Some(failure(423, "away", why))
}

fn done(result: Result<Response, FileError>) -> Response {
    result.unwrap_or_else(failed)
}

fn entry(e: &Entry) -> String {
    // A version may be larger than a browser counts exactly: a string.
    format!(
        "{{\"name\":{},\"directory\":{},\"size\":{},\"version\":\"{}\",\"busy\":{}}}",
        json::string(&e.name),
        e.directory,
        e.size,
        e.version,
        e.busy
    )
}

fn progress(p: &Progress) -> String {
    let size = p.size.map_or("null".into(), |s| s.to_string());
    format!(
        "{{\"id\":{},\"path\":{},\"written\":{},\"size\":{size}}}",
        p.id.0,
        json::string(&p.path),
        p.written
    )
}

/// The decoded, checked path in a query; the root if there is none.
pub fn path_in(query: &str) -> Result<String, FileError> {
    let path = http::parameter(query, "path").map_err(|_| FileError::BadPath)?;
    let path = path.unwrap_or_default();
    check_path(&path)?;
    Ok(path)
}

fn number_in(query: &str, name: &str) -> Option<u64> {
    let text = http::parameter(query, name).ok()??;
    let digits = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    text.parse().ok().filter(|_| digits)
}

/// A request of this module, other than the ticket for a download.
pub fn serve(head: &Head, volume: &mut dyn Volume) -> Next {
    let get = matches!(head.method.as_str(), "GET" | "HEAD");
    let post = head.method == "POST";
    let query = head.query.as_str();
    let out = match head.path.as_str() {
        "/api/storage" if get => storage(query, volume),
        "/api/files" if get => list(query, volume),
        "/api/files" if head.method == "DELETE" => remove(query, volume),
        "/api/files/stat" if get => path_in(query)
            .and_then(|p| volume.stat(&p))
            .map(|e| reply(200, &entry(&e))),
        "/api/files/download" if get => download(head, volume),
        "/api/transfers" if get => {
            let all: Vec<String> = volume.writes().iter().map(progress).collect();
            Ok(reply(
                200,
                &format!("{{\"transfers\":[{}]}}", all.join(",")),
            ))
        }
        "/api/files/upload/chunk" if head.method == "PUT" => return chunk(head, volume),
        "/api/files/upload/init" if post => return asked(init),
        "/api/files/upload/commit" if post => return asked(commit),
        "/api/files/upload/cancel" if post => return asked(cancel),
        "/api/files/mkdir" if post => return asked(mkdir),
        "/api/files/rename" if post => return asked(rename),
        "/api/files/move" if post => return move_asked(),
        _ => Ok(failure(404, "unknown", "There is no such request.")),
    };
    Next::Reply(done(out))
}

/// The room and state of the storage that the folder `path` is on.
fn storage(query: &str, volume: &mut dyn Volume) -> Result<Response, FileError> {
    let info = volume.info_at(&path_in(query)?);
    let state = match info.ownership {
        Ownership::LocalReadWrite => "read_write",
        Ownership::LocalReadOnly => "read_only",
        Ownership::RecoveryRequired => "recovery",
        // The disk, while the computer has it; the whole is refused by `away`.
        _ => "away",
    };
    let body = format!(
        "{{\"label\":{},\"total\":{},\"free\":{},\"state\":\"{state}\"}}",
        json::string(&info.label),
        info.total,
        info.free
    );
    Ok(reply(200, &body))
}

fn list(query: &str, volume: &mut dyn Volume) -> Result<Response, FileError> {
    let path = path_in(query)?;
    let after = http::parameter(query, "after").map_err(|_| FileError::BadPath)?;
    // One more tells whether there is another page.
    let mut entries = volume.list(&path, after.as_deref(), PAGE_LEN + 1)?;
    let more = entries.len() > PAGE_LEN;
    entries.truncate(PAGE_LEN);
    let next = match entries.last() {
        Some(last) if more => json::string(&last.name),
        _ => "null".into(),
    };
    let all: Vec<String> = entries.iter().map(entry).collect();
    let body = format!(
        "{{\"path\":{},\"entries\":[{}],\"next\":{next}}}",
        json::string(&path),
        all.join(",")
    );
    Ok(reply(200, &body))
}

fn remove(query: &str, volume: &mut dyn Volume) -> Result<Response, FileError> {
    let path = path_in(query)?;
    if path.is_empty() {
        return Err(FileError::BadPath);
    }
    let recursive = http::parameter(query, "recursive").map_err(|_| FileError::BadPath)?;
    volume.remove(&path, recursive.as_deref() == Some("1"))?;
    Ok(reply(200, "{}"))
}

pub fn etag(e: &Entry) -> String {
    format!("\"{:x}-{:x}\"", e.version, e.size)
}

/// `GET` and `HEAD` of a file's content, with one range of it.
pub fn download(head: &Head, volume: &mut dyn Volume) -> Result<Response, FileError> {
    let path = path_in(&head.query)?;
    content(head, volume, path)
}

/// The content of the file at `path`, as `head` asks for it.
pub fn content(head: &Head, volume: &mut dyn Volume, path: String) -> Result<Response, FileError> {
    let e = volume.stat(&path)?;
    if e.directory {
        return Err(FileError::WrongKind);
    }
    let tag = etag(&e);
    // A range of another content would be a broken file: then all of it.
    let same = head.header("if-range").is_none_or(|v| v == tag);
    let asked = head
        .header("range")
        .filter(|_| same && head.method == "GET");
    let mut extra = format!(
        "Accept-Ranges: bytes\r\nETag: {tag}\r\nContent-Security-Policy: sandbox\r\n\
         Content-Disposition: attachment; filename=\"{}\"; filename*=UTF-8''{}\r\n",
        plain_name(&e.name),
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
            return Ok(bytes.into());
        }
    };
    let bytes = http::response_head(status, "application/octet-stream", end - at, &extra);
    let file = (head.method != "HEAD" && at < end).then_some(FileBody {
        path,
        version: e.version,
        at,
        end,
    });
    Ok(Response { bytes, file })
}

/// The name for a client that does not read `filename*`.
fn plain_name(name: &str) -> String {
    let plain = |c: char| (' '..='~').contains(&c) && !matches!(c, '"' | '\\' | '%');
    name.chars()
        .map(|c| if plain(c) { c } else { '_' })
        .collect()
}

struct Chunk {
    id: WriteId,
    at: u64,
}

impl Sink for Chunk {
    fn data(&mut self, volume: &mut dyn Volume, piece: &[u8]) -> Result<(), Response> {
        volume.write_at(self.id, self.at, piece).map_err(failed)?;
        self.at += piece.len() as u64;
        Ok(())
    }

    fn end(&mut self, _: &mut dyn Volume) -> Response {
        reply(200, &format!("{{\"written\":{}}}", self.at))
    }

    fn transfer(&self) -> bool {
        true
    }
}

/// `PUT /api/files/upload/chunk`. What cannot fit is refused by the head, so
/// that nothing of it is written and `100 Continue` is not sent.
fn chunk(head: &Head, volume: &mut dyn Volume) -> Next {
    let (Some(id), Some(at)) = (number_in(&head.query, "id"), number_in(&head.query, "at")) else {
        return Next::Reply(failure(400, "bad_request", "`id` and `at` are needed."));
    };
    let Ok(id) = u32::try_from(id) else {
        return Next::Reply(failed(FileError::NotFound));
    };
    let id = WriteId(id);
    let checked = volume.progress(id).and_then(|p| {
        let room = p.size.map_or(u64::MAX, |s| s.saturating_sub(at));
        let fits = head.length.is_none_or(|l| l <= room);
        match at == p.written && fits {
            true => Ok(()),
            false => Err(FileError::BadOffset),
        }
    });
    match checked {
        Ok(()) => Next::Body(Box::new(Chunk { id, at })),
        Err(e) => Next::Reply(failed(e)),
    }
}

/// The members of a request's JSON.
struct Body(Vec<(String, Value)>);

impl Body {
    fn get(&self, name: &str) -> Option<&Value> {
        self.0.iter().find(|(n, _)| n == name).map(|(_, v)| v)
    }

    fn text(&self, name: &str) -> Result<&str, Response> {
        match self.get(name) {
            Some(Value::Text(t)) => Ok(t),
            _ => Err(malformed()),
        }
    }

    fn number(&self, name: &str) -> Result<u64, Response> {
        match self.get(name) {
            Some(Value::Number(n)) => Ok(*n),
            _ => Err(malformed()),
        }
    }

    /// A member that may be left out.
    fn flag(&self, name: &str) -> Result<bool, Response> {
        match self.get(name) {
            None => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            _ => Err(malformed()),
        }
    }

    /// A path that is not the root.
    fn path(&self, name: &str) -> Result<&str, Response> {
        let path = self.text(name)?;
        match !path.is_empty() && check_path(path).is_ok() {
            true => Ok(path),
            false => Err(failed(FileError::BadPath)),
        }
    }

    fn id(&self) -> Result<WriteId, Response> {
        let id = u32::try_from(self.number("id")?);
        id.map(WriteId).map_err(|_| failed(FileError::NotFound))
    }
}

fn malformed() -> Response {
    failure(400, "bad_request", "The request is not as it should be.")
}

type Action = fn(&mut dyn Volume, Body) -> Result<Response, Response>;

fn asked(action: Action) -> Next {
    Next::Body(Box::new(Whole::new(move |volume, bytes| {
        let body = json::object(bytes).map(Body).ok_or_else(malformed);
        body.and_then(|b| action(volume, b))
            .unwrap_or_else(|refused| refused)
    })))
}

fn init(volume: &mut dyn Volume, body: Body) -> Result<Response, Response> {
    let path = body.path("path")?;
    let (size, replace) = (body.number("size")?, body.flag("replace")?);
    let id = volume.create(path, Some(size), replace).map_err(failed)?;
    Ok(reply(200, &format!("{{\"id\":{},\"written\":0}}", id.0)))
}

fn commit(volume: &mut dyn Volume, body: Body) -> Result<Response, Response> {
    let id = body.id()?;
    let digest = match body.get("sha256") {
        None | Some(Value::Null) => None,
        _ => Some(sha256(body.text("sha256")?).ok_or_else(malformed)?),
    };
    // Not yet all of it: the sender asks how far it is and goes on.
    let p = volume.progress(id).map_err(failed)?;
    if p.size.is_some_and(|size| size != p.written) {
        return Err(failed(FileError::BadOffset));
    }
    let e = volume.commit(id, digest.as_ref()).map_err(failed)?;
    Ok(reply(200, &entry(&e)))
}

fn sha256(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

fn cancel(volume: &mut dyn Volume, body: Body) -> Result<Response, Response> {
    volume.abort(body.id()?);
    Ok(reply(200, "{}"))
}

fn mkdir(volume: &mut dyn Volume, body: Body) -> Result<Response, Response> {
    volume.mkdir(body.path("path")?).map_err(failed)?;
    Ok(reply(200, "{}"))
}

/// A new name in the same folder.
fn rename(volume: &mut dyn Volume, body: Body) -> Result<Response, Response> {
    let path = body.path("path")?;
    let name = body.text("name")?;
    if name.contains('/') {
        return Err(failed(FileError::BadPath));
    }
    let to = match path.rsplit_once('/') {
        Some((folder, _)) => format!("{folder}/{name}"),
        None => name.into(),
    };
    check_path(&to).map_err(failed)?;
    if to.is_empty() {
        return Err(failed(FileError::BadPath));
    }
    let replace = body.flag("replace")?;
    volume.rename(path, &to, replace).map_err(failed)?;
    Ok(reply(200, "{}"))
}

/// A move may be a long one, across to the USB disk: then it is a job.
fn move_asked() -> Next {
    dav::Ask::next(|volume, _, bytes| {
        let body = json::object(bytes).map(Body).ok_or_else(malformed);
        Next::Reply(match body.and_then(|b| relocate(volume, b)) {
            Ok(next) => return next,
            Err(refused) => refused,
        })
    })
}

fn relocate(volume: &mut dyn Volume, body: Body) -> Result<Next, Response> {
    let (path, to) = (body.path("path")?, body.path("to")?);
    let replace = body.flag("replace")?;
    match volume.rename(path, to, replace) {
        Ok(()) => Ok(Next::Reply(reply(200, "{}"))),
        // Across the memory and the disk: a copy, then a removal.
        Err(FileError::OtherVolume) => dav::relocate(volume, path, to, replace).map_err(failed),
        Err(e) => Err(failed(e)),
    }
}
