//! `LOCK` and `UNLOCK`.

use alloc::format;
use alloc::string::String;

use file_share::{Volume, WriteId};

use super::lock::{Change, Lock, State, DEFAULT_SECS, MAX_LOCKS, MAX_SECS};
use super::xml::{self, Element};
use super::{answer, empty, failed, guard, href, locked, tokens, xml_answer, Ask};
use crate::exchange::{Next, Response};
use crate::http::Head;

/// The longest `owner` that is kept and given back.
const MAX_OWNER: usize = 1024;

/// The `activelock` of one lock.
pub fn active(lock: &Lock, now_ms: u64, out: &mut String) {
    let scope = if lock.exclusive {
        "exclusive"
    } else {
        "shared"
    };
    let depth = if lock.infinite { "infinity" } else { "0" };
    let left = lock.until_ms.saturating_sub(now_ms).div_ceil(1000);
    *out += &format!(
        "<D:activelock><D:locktype><D:write/></D:locktype><D:lockscope><D:{scope}/></D:lockscope>\
         <D:depth>{depth}</D:depth>{}<D:timeout>Second-{left}</D:timeout>\
         <D:locktoken><D:href>{}</D:href></D:locktoken>\
         <D:lockroot><D:href>{}</D:href></D:lockroot></D:activelock>",
        lock.owner,
        lock.token,
        href(&lock.path, false)
    );
}

/// `Timeout`: the first that is understood, within the limit.
fn seconds(head: &Head) -> u64 {
    let asked = head.header("timeout").and_then(|value| {
        value.split(',').map(str::trim).find_map(|t| {
            if t.eq_ignore_ascii_case("infinite") {
                return Some(MAX_SECS);
            }
            t.strip_prefix("Second-")?.parse().ok()
        })
    });
    asked.unwrap_or(DEFAULT_SECS).clamp(1, MAX_SECS)
}

fn granted(status: u16, lock: &Lock, now_ms: u64) -> Response {
    let mut body = String::from(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:prop xmlns:D=\"DAV:\"><D:lockdiscovery>",
    );
    active(lock, now_ms, &mut body);
    body += "</D:lockdiscovery></D:prop>";
    let extra = format!("Lock-Token: <{}>\r\n", lock.token);
    xml_answer(status, &body, &extra)
}

/// Exclusive or shared, and the owner.
fn lockinfo(body: &[u8]) -> Option<(bool, String)> {
    let root = xml::parse(body).ok().filter(|r| r.is("DAV:", "lockinfo"))?;
    let scope = root.child("DAV:", "lockscope")?;
    let exclusive = match (
        scope.child("DAV:", "exclusive"),
        scope.child("DAV:", "shared"),
    ) {
        (Some(_), None) => true,
        (None, Some(_)) => false,
        _ => return None,
    };
    root.child("DAV:", "locktype")?.child("DAV:", "write")?;
    let owner = root.child("DAV:", "owner").map(owner).unwrap_or_default();
    (owner.len() <= MAX_OWNER).then_some((exclusive, owner))
}

fn owner(element: &Element) -> String {
    let mut out = String::from("<D:owner>");
    xml::escape(&element.text, &mut out);
    element.children.iter().for_each(|c| c.write(&mut out));
    out + "</D:owner>"
}

/// An empty file at a name that had none: what a lock on it needs.
fn make(volume: &mut dyn Volume, path: &str) -> Result<(), Response> {
    let id: WriteId = volume.create(path, Some(0), false).map_err(failed)?;
    volume.commit(id, None).map(|_| ()).map_err(|e| {
        volume.abort(id);
        failed(e)
    })
}

fn refresh(head: &Head, state: &mut State, path: &str) -> Result<Response, Response> {
    let shown = tokens(head);
    if shown.is_empty() {
        return Err(empty(400));
    }
    let now = state.now_ms();
    let held = |l: &&mut Lock| l.covers(path) && shown.contains(&l.token.as_str());
    let lock = state.locks.iter_mut().find(held);
    let lock = lock.ok_or_else(|| empty(412))?;
    lock.until_ms = now + seconds(head) * 1000;
    Ok(granted(200, lock, now))
}

fn take(
    head: &Head,
    volume: &mut dyn Volume,
    state: &mut State,
    path: String,
    body: &[u8],
) -> Result<Response, Response> {
    if body.is_empty() {
        return refresh(head, state, &path);
    }
    let infinite = match head.header("depth") {
        None => true,
        Some(d) if d.eq_ignore_ascii_case("infinity") => true,
        Some("0") => false,
        Some(_) => return Err(empty(400)),
    };
    let (exclusive, owner) = lockinfo(body).ok_or_else(|| empty(400))?;
    if let Some(other) = state.clash(&path, exclusive, infinite) {
        return Err(locked(other, "no-conflicting-lock"));
    }
    if state.locks.len() >= MAX_LOCKS {
        return Err(empty(503));
    }
    let new = match volume.stat(&path) {
        Ok(_) => false,
        Err(file_share::FileError::NotFound) => true,
        Err(e) => return Err(failed(e)),
    };
    if new {
        let change = Change {
            path: &path,
            member: true,
            tree: false,
        };
        guard(head, state, &[change])?;
        make(volume, &path)?;
    }
    let now = state.now_ms();
    let lock = Lock {
        path,
        token: state.token(),
        exclusive,
        infinite,
        owner,
        until_ms: now + seconds(head) * 1000,
    };
    let response = granted(if new { 201 } else { 200 }, &lock, now);
    state.locks.push(lock);
    Ok(response)
}

pub fn lock(head: &Head, path: String) -> Next {
    let head = head.clone();
    Ask::next(move |volume, state, body| {
        Next::Reply(take(&head, volume, state, path, body).unwrap_or_else(|refused| refused))
    })
}

pub fn unlock(head: &Head, state: &mut State, path: &str) -> Result<Response, Response> {
    let token = head.header("lock-token");
    let token = token.and_then(|t| t.strip_prefix('<')?.strip_suffix('>'));
    let token = token.ok_or_else(|| empty(400))?;
    let at = state
        .locks
        .iter()
        .position(|l| l.token == token && l.covers(path));
    match at {
        Some(at) => {
            state.locks.remove(at);
            Ok(answer(204, "text/plain", b"", "").into())
        }
        // RFC 4918: the token is not of this resource.
        None => Err(empty(409)),
    }
}
