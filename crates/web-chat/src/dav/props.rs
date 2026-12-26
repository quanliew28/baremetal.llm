//! `PROPFIND`, `PROPPATCH` and the plain listing of a folder. A listing is made
//! a few entries at a time, so that its length costs no memory.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use file_share::{Entry, Volume};

use super::lock::{Change, State};
use super::xml::{self, Element};
use super::{answer, conditions, empty, etag, failed, guard, href, join, locking, xml_answer, Ask};
use crate::exchange::{Job, Next, Response};
use crate::http::Head;

/// The phone has no clock. A file's time is this day, 2026-01-01, and a second
/// for each version: it moves on with every change, which is what a client's
/// cache looks at.
const EPOCH: u64 = 1_767_225_600;
/// Versions start anywhere in a `u64` at each boot: only their last bits are
/// seconds, some half a year.
const SPAN: u64 = 1 << 24;
/// Entries asked of the volume at once, and at most in one piece of an answer.
const BATCH: usize = 16;

const OPEN: &str = "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:multistatus xmlns:D=\"DAV:\">";
const CLOSE: &str = "</D:multistatus>";

/// Year, month, day of the days since 1970.
fn date(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    (year_of_era + era * 400 + u64::from(month <= 2), month, day)
}

/// The time of a version, as HTTP writes it.
pub fn http_date(version: u64) -> String {
    let t = EPOCH + version % SPAN;
    let (days, secs) = (t / 86_400, t % 86_400);
    let (year, month, day) = date(days);
    let week = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][(days % 7) as usize];
    let name = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ][(month - 1) as usize];
    format!(
        "{week}, {day:02} {name} {year} {:02}:{:02}:{:02} GMT",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

fn iso_date(version: u64) -> String {
    let t = EPOCH + version % SPAN;
    let (year, month, day) = date(t / 86_400);
    let secs = t % 86_400;
    format!(
        "{year}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

fn content_type(name: &str) -> &'static str {
    let ext = name.rsplit_once('.').map_or("", |p| p.1);
    let known = [
        ("txt", "text/plain"),
        ("md", "text/markdown"),
        ("json", "application/json"),
        ("pdf", "application/pdf"),
        ("png", "image/png"),
        ("jpg", "image/jpeg"),
        ("jpeg", "image/jpeg"),
        ("wav", "audio/wav"),
    ];
    let found = known.iter().find(|(e, _)| ext.eq_ignore_ascii_case(e));
    found.map_or("application/octet-stream", |k| k.1)
}

/// The properties this server has; the first two of quota only when named.
const LIVE: [&str; 11] = [
    "resourcetype",
    "getcontentlength",
    "getcontenttype",
    "getetag",
    "getlastmodified",
    "creationdate",
    "displayname",
    "supportedlock",
    "lockdiscovery",
    "quota-available-bytes",
    "quota-used-bytes",
];

enum What {
    All,
    Names,
    /// Namespace and name of each that was asked for.
    These(Vec<(String, String)>),
    /// The same, without the free space, for [`hangs_on_quota`].
    NoQuota(Vec<(String, String)>),
}

/// The Mac's own client. Told how much space is free, its mount stops for 90 s
/// before the first listing (macOS 26.6); not told, it mounts at once.
fn hangs_on_quota(head: &Head) -> bool {
    head.header("user-agent")
        .is_some_and(|agent| agent.starts_with("WebDAVFS/"))
}

/// The content of the property `name` of an entry; `None`: it has none.
fn value(name: &str, path: &str, e: &Entry, volume: &dyn Volume, state: &State) -> Option<String> {
    let file = !e.directory;
    Some(match name {
        "resourcetype" if e.directory => "<D:collection/>".into(),
        "resourcetype" => String::new(),
        "getcontentlength" if file => format!("{}", e.size),
        "getcontenttype" if file => content_type(&e.name).into(),
        "getetag" => etag(state, e),
        "getlastmodified" => http_date(e.version),
        "creationdate" => iso_date(e.version),
        "displayname" => {
            let mut out = String::new();
            xml::escape(if path.is_empty() { "dav" } else { &e.name }, &mut out);
            out
        }
        "supportedlock" => ["exclusive", "shared"]
            .iter()
            .map(|s| {
                format!(
                    "<D:lockentry><D:lockscope><D:{s}/></D:lockscope>\
                     <D:locktype><D:write/></D:locktype></D:lockentry>"
                )
            })
            .collect(),
        "lockdiscovery" => {
            let mut out = String::new();
            for lock in state.locks.iter().filter(|l| l.covers(path)) {
                locking::active(lock, state.now_ms(), &mut out);
            }
            out
        }
        "quota-available-bytes" if e.directory => format!("{}", volume.info_at(path).free),
        "quota-used-bytes" if e.directory => {
            let info = volume.info_at(path);
            format!("{}", info.total.saturating_sub(info.free))
        }
        _ => return None,
    })
}

/// An empty element of a property that may be of any namespace.
fn named(ns: &str, name: &str, out: &mut String) {
    if ns == "DAV:" {
        *out += &format!("<D:{name}/>");
        return;
    }
    *out += &format!("<{name} xmlns=\"");
    xml::escape(ns, out);
    *out += "\"/>";
}

fn propstat(props: &str, status: &str, out: &mut String) {
    if !props.is_empty() {
        *out += &format!(
            "<D:propstat><D:prop>{props}</D:prop><D:status>HTTP/1.1 {status}</D:status></D:propstat>"
        );
    }
}

fn response(
    what: &What,
    path: &str,
    e: &Entry,
    volume: &dyn Volume,
    state: &State,
    out: &mut String,
) {
    let (mut found, mut missing) = (String::new(), String::new());
    let element = |name: &str, content: &str| match content.is_empty() {
        true => format!("<D:{name}/>"),
        false => format!("<D:{name}>{content}</D:{name}>"),
    };
    match what {
        What::All => {
            for name in LIVE.iter().filter(|n| !n.starts_with("quota")) {
                if let Some(content) = value(name, path, e, volume, state) {
                    found += &element(name, &content);
                }
            }
        }
        What::Names => {
            for name in LIVE {
                if value(name, path, e, volume, state).is_some() {
                    found += &element(name, "");
                }
            }
        }
        What::These(asked) | What::NoQuota(asked) => {
            let quota = matches!(what, What::These(_));
            for (ns, name) in asked {
                let content = (ns == "DAV:" && (quota || !name.starts_with("quota")))
                    .then(|| value(name, path, e, volume, state))
                    .flatten();
                match content {
                    Some(content) => found += &element(name, &content),
                    None => named(ns, name, &mut missing),
                }
            }
        }
    }
    *out += &format!("<D:response><D:href>{}</D:href>", href(path, e.directory));
    if found.is_empty() && missing.is_empty() {
        propstat("<D:resourcetype/>", "200 OK", out);
    }
    propstat(&found, "200 OK", out);
    propstat(&missing, "404 Not Found", out);
    *out += "</D:response>";
}

/// A folder whose entries are still to come.
struct Frame {
    path: String,
    after: Option<String>,
    /// How far below the one asked for its entries are.
    level: usize,
}

struct Listing {
    /// `None`: names and sizes as text, for `GET`.
    what: Option<What>,
    root: String,
    depth: usize,
    /// The folders left, the current one last. Empty before the first step
    /// and after the last entry.
    frames: Vec<Frame>,
    started: bool,
    /// The head has gone, and the body comes in chunks.
    chunked: bool,
}

impl Listing {
    fn new(what: Option<What>, root: String, depth: usize) -> Box<Self> {
        Box::new(Self {
            what,
            root,
            depth,
            frames: Vec::new(),
            started: false,
            chunked: false,
        })
    }

    /// Some more entries of the body; true: there are no more.
    fn more(&mut self, volume: &dyn Volume, state: &State, body: &mut String) -> bool {
        let Some(frame) = self.frames.last_mut() else {
            return true;
        };
        // A folder that went meanwhile is just left out.
        let entries = volume
            .list(&frame.path, frame.after.as_deref(), BATCH)
            .unwrap_or_default();
        let (folder, level) = (frame.path.clone(), frame.level);
        match entries.last() {
            Some(last) if entries.len() == BATCH => frame.after = Some(last.name.clone()),
            _ => {
                self.frames.pop();
            }
        }
        for e in &entries {
            let path = join(&folder, &e.name);
            match &self.what {
                Some(what) => response(what, &path, e, volume, state, body),
                None => {
                    let slash = if e.directory { "/" } else { "" };
                    *body += &format!("{}{slash} {}\n", e.name, e.size);
                }
            }
            if e.directory && level < self.depth {
                self.frames.push(Frame {
                    path,
                    after: None,
                    level: level + 1,
                });
            }
        }
        self.frames.is_empty()
    }
}

fn chunk(piece: &str, out: &mut Vec<u8>) {
    if !piece.is_empty() {
        out.extend_from_slice(format!("{:x}\r\n{piece}\r\n", piece.len()).as_bytes());
    }
}

impl Job for Listing {
    fn step(&mut self, volume: &mut dyn Volume, state: &mut State, out: &mut Vec<u8>) -> bool {
        let mut body = String::new();
        let first = !core::mem::replace(&mut self.started, true);
        let mut done = false;
        if first {
            let e = match volume.stat(&self.root) {
                Ok(e) => e,
                Err(e) => {
                    *out = failed(e).bytes;
                    return true;
                }
            };
            if let Some(what) = &self.what {
                body += OPEN;
                response(what, &self.root, &e, volume, state, &mut body);
            }
            if e.directory && self.depth > 0 {
                self.frames.push(Frame {
                    path: self.root.clone(),
                    after: None,
                    level: 1,
                });
            } else {
                done = true;
            }
        }
        if !done {
            done = self.more(volume, state, &mut body);
        }
        if done && self.what.is_some() {
            body += CLOSE;
        }
        let (status, kind) = match self.what {
            Some(_) => (207, "application/xml; charset=utf-8"),
            None => (200, "text/plain; charset=utf-8"),
        };
        if first && done {
            // Short: its length is known, which every client likes best.
            *out = answer(status, kind, body.as_bytes(), "");
            return true;
        }
        if first {
            let mut head = answer(status, kind, b"", "Transfer-Encoding: chunked\r\n");
            strip_length(&mut head);
            *out = head;
            self.chunked = true;
        }
        chunk(&body, out);
        if done {
            out.extend_from_slice(b"0\r\n\r\n");
        }
        done
    }
}

/// An answer in chunks must not give a length.
fn strip_length(head: &mut Vec<u8>) {
    const LINE: &[u8] = b"Content-Length: 0\r\n";
    if let Some(at) = head.windows(LINE.len()).position(|w| w == LINE) {
        head.drain(at..at + LINE.len());
    }
}

/// The names and sizes in a folder, as text.
pub fn names(path: String) -> Box<dyn Job> {
    Listing::new(None, path, 1)
}

/// What a `propfind` body asks for. No body asks for all.
fn asked(body: &[u8]) -> Option<What> {
    if body.is_empty() {
        return Some(What::All);
    }
    let root = xml::parse(body).ok().filter(|r| r.is("DAV:", "propfind"))?;
    if let Some(prop) = root.child("DAV:", "prop") {
        let pair = |e: &Element| (e.ns.clone(), e.name.clone());
        return Some(What::These(prop.children.iter().map(pair).collect()));
    }
    if root.child("DAV:", "propname").is_some() {
        return Some(What::Names);
    }
    root.child("DAV:", "allprop").map(|_| What::All)
}

pub fn find(head: &Head, path: String) -> Next {
    let depth = match head.header("depth") {
        Some("0") => 0,
        Some("1") => 1,
        None => file_share::MAX_DEPTH,
        Some(d) if d.eq_ignore_ascii_case("infinity") => file_share::MAX_DEPTH,
        Some(_) => return Next::Reply(empty(400)),
    };
    let no_quota = hangs_on_quota(head);
    Ask::next(move |volume, _, body| {
        let what = match asked(body) {
            Some(What::These(names)) if no_quota => What::NoQuota(names),
            Some(what) => what,
            None => return Next::Reply(empty(400)),
        };
        match volume.stat(&path) {
            Ok(_) => Next::Job(Listing::new(Some(what), path, depth)),
            Err(e) => Next::Reply(failed(e)),
        }
    })
}

/// Each property of a `propertyupdate`, and whether it is set or removed.
fn changes(body: &[u8]) -> Option<Vec<(bool, Element)>> {
    let root = xml::parse(body)
        .ok()
        .filter(|r| r.is("DAV:", "propertyupdate"))?;
    let mut all = Vec::new();
    for action in root.children {
        let set = match () {
            () if action.is("DAV:", "set") => true,
            () if action.is("DAV:", "remove") => false,
            () => continue,
        };
        for prop in action.children {
            if prop.is("DAV:", "prop") {
                all.extend(prop.children.into_iter().map(|p| (set, p)));
            }
        }
    }
    (!all.is_empty()).then_some(all)
}

/// Nothing can be set: no property of a file is kept but what the volume has.
/// Each is answered by itself, and none is done unless all can be.
fn refuse_all(path: &str, folder: bool, changes: &[(bool, Element)]) -> Response {
    let (mut refused, mut protected, mut others) = (String::new(), String::new(), String::new());
    for (set, p) in changes {
        let live = p.ns == "DAV:" && LIVE.contains(&p.name.as_str());
        let list = match (live, *set) {
            (true, _) => &mut protected,
            (false, true) => &mut refused,
            // To remove what is not there is no error.
            (false, false) => &mut others,
        };
        named(&p.ns, &p.name, list);
    }
    let mut body = format!("{OPEN}<D:response><D:href>{}</D:href>", href(path, folder));
    let failing = !refused.is_empty() || !protected.is_empty();
    propstat(&refused, "403 Forbidden", &mut body);
    propstat(&protected, "403 Forbidden", &mut body);
    let rest = if failing {
        "424 Failed Dependency"
    } else {
        "200 OK"
    };
    propstat(&others, rest, &mut body);
    body += "</D:response>";
    body += CLOSE;
    xml_answer(207, &body, "")
}

pub fn patch(head: &Head, volume: &mut dyn Volume, state: &State, path: String) -> Next {
    let checked = |volume: &dyn Volume, state: &State| -> Result<bool, Response> {
        let e = volume.stat(&path).map_err(failed)?;
        conditions(head, volume, state, &path)?;
        let change = Change {
            path: &path,
            member: false,
            tree: false,
        };
        guard(head, state, &[change])?;
        Ok(e.directory)
    };
    match checked(volume, state) {
        Err(refused) => Next::Reply(refused),
        Ok(folder) => Ask::next(move |_, _, body| {
            Next::Reply(match changes(body) {
                Some(all) => refuse_all(&path, folder, &all),
                None => answer(400, "text/plain", b"", "").into(),
            })
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(http_date(0), "Thu, 01 Jan 2026 00:00:00 GMT");
        assert_eq!(http_date(90_061), "Fri, 02 Jan 2026 01:01:01 GMT");
        assert_eq!(iso_date(59 * 86_400), "2026-03-01T00:00:00Z");
        assert_eq!(date(19_782), (2024, 2, 29));
        // A boot's versions start high: the time must still move with them.
        let high = 0x9e37_79b9_7f00_0000;
        assert_ne!(http_date(high), http_date(high + 1));
        assert!(http_date(high).contains(" 2026 "));
        let _ = (http_date(u64::MAX), iso_date(u64::MAX));
    }
}
