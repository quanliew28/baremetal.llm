//! A server and a volume in memory; the connection can be cut after any byte.

use super::*;
use alloc::collections::BTreeMap;
use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use file_share::ram::{Limits, RamVolume};
use file_share::{Entry, Ownership, Progress as Written, Volume, VolumeInfo};

const URL: &str = "https://hub.test/m/resolve/main/m.gguf?key=SECRET";
const TARGET: &str = "m.gguf";

fn sha(data: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(data);
    hash.finish()
}

fn file(len: usize) -> Vec<u8> {
    let mut data = b"GGUF\x03\0\0\0".to_vec();
    data.extend((8..len).map(|i| (i * 31 % 251) as u8));
    data
}

struct Open {
    path: String,
    size: u64,
    data: Vec<u8>,
    written: u64,
    hash: Sha256,
    holder: Option<u64>,
}

/// Keeps open writes over a "restart", which the real volumes do not.
#[derive(Default)]
struct Sim {
    files: BTreeMap<String, Vec<u8>>,
    open: BTreeMap<u32, Open>,
    next: u32,
    free: Option<u64>,
    /// Bytes of this path are hashed and thrown away.
    discard: Option<&'static str>,
    unreadable: bool,
    committed: Vec<(String, u64, [u8; 32])>,
}

impl Volume for Sim {
    fn info(&self) -> VolumeInfo {
        VolumeInfo {
            label: "sim".to_string(),
            total: u64::MAX,
            free: self.free.unwrap_or(u64::MAX),
            ownership: Ownership::LocalReadWrite,
        }
    }
    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        let data = self.files.get(path).ok_or(FileError::NotFound)?;
        Ok(Entry {
            name: path.to_string(),
            directory: false,
            size: data.len() as u64,
            version: 0,
            busy: false,
        })
    }
    fn list(&self, _: &str, _: Option<&str>, _: usize) -> Result<Vec<Entry>, FileError> {
        Ok(Vec::new())
    }
    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        let data = self.files.get(path).ok_or(FileError::NotFound)?;
        let rest = &data[(offset as usize).min(data.len())..];
        let n = rest.len().min(buf.len());
        buf[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }
    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        if !replace && self.files.contains_key(path) {
            return Err(FileError::Exists);
        }
        if self.open.values().any(|w| w.path == path) {
            return Err(FileError::Busy);
        }
        self.next += 1;
        let open = Open {
            path: path.to_string(),
            size: size.unwrap(),
            data: Vec::new(),
            written: 0,
            hash: Sha256::new(),
            holder: None,
        };
        self.open.insert(self.next, open);
        Ok(WriteId(self.next))
    }
    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        let free = self.free;
        let w = self.open.get_mut(&id.0).ok_or(FileError::NotFound)?;
        if offset != w.written || offset + data.len() as u64 > w.size {
            return Err(FileError::BadOffset);
        }
        if free.is_some_and(|free| offset + data.len() as u64 > free) {
            return Err(FileError::Full);
        }
        if self.discard != Some(w.path.as_str()) {
            w.data.extend_from_slice(data);
        }
        w.written += data.len() as u64;
        w.hash.update(data);
        Ok(())
    }
    fn progress(&self, id: WriteId) -> Result<Written, FileError> {
        let w = self.open.get(&id.0).ok_or(FileError::NotFound)?;
        Ok(Written {
            id,
            path: w.path.clone(),
            written: w.written,
            size: Some(w.size),
        })
    }
    fn writes(&self) -> Vec<Written> {
        self.open
            .keys()
            .map(|&id| self.progress(WriteId(id)).unwrap())
            .collect()
    }
    fn hold(&mut self, id: WriteId, holder: u64) -> Result<(), FileError> {
        let w = self.open.get_mut(&id.0).ok_or(FileError::NotFound)?;
        if w.holder.is_some_and(|h| h != holder) {
            return Err(FileError::Busy);
        }
        w.holder = Some(holder);
        Ok(())
    }
    fn holds(&self, id: WriteId, holder: u64) -> bool {
        self.open
            .get(&id.0)
            .is_some_and(|w| w.holder == Some(holder))
    }
    fn read_staged(
        &mut self,
        id: WriteId,
        _: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        if self.unreadable {
            return Err(FileError::ReadOnly);
        }
        let data = &self.open.get(&id.0).ok_or(FileError::NotFound)?.data;
        let rest = data.get(offset as usize..).ok_or(FileError::BadOffset)?;
        let n = rest.len().min(buf.len()).min(97);
        buf[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }
    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let w = self.open.remove(&id.0).ok_or(FileError::NotFound)?;
        assert_eq!(w.written, w.size, "an incomplete file got its name");
        let digest = w.hash.finish();
        if sha256.is_some_and(|s| *s != digest) {
            return Err(FileError::Digest);
        }
        if !w.path.ends_with(RECORD_SUFFIX) {
            self.committed.push((w.path.clone(), w.written, digest));
        }
        self.files.insert(w.path.clone(), w.data);
        self.stat(&w.path)
    }
    fn abort(&mut self, id: WriteId) {
        self.open.remove(&id.0);
    }
    fn mkdir(&mut self, _: &str) -> Result<(), FileError> {
        Err(FileError::ReadOnly)
    }
    fn rename(&mut self, _: &str, _: &str, _: bool) -> Result<(), FileError> {
        Err(FileError::ReadOnly)
    }
    fn remove(&mut self, path: &str, _: bool) -> Result<(), FileError> {
        self.files
            .remove(path)
            .map(|_| ())
            .ok_or(FileError::NotFound)
    }
    fn sync(&mut self) -> Result<(), FileError> {
        Ok(())
    }
}

/// A Hugging Face like server: `resolve` redirects to a signed address.
struct Server {
    data: Vec<u8>,
    etag: String,
    ranges: bool,
    linked: Option<[u8; 32]>,
    /// The next answers at the signed address, instead of the file.
    faults: Vec<u16>,
    /// The first address answers this.
    front: Option<u16>,
    /// No more than this in one 206.
    part: usize,
    seen: Vec<String>,
}

impl Server {
    fn new(data: Vec<u8>) -> Self {
        Self {
            linked: Some(sha(&data)),
            data,
            etag: "\"one\"".to_string(),
            ranges: true,
            faults: Vec::new(),
            front: None,
            part: usize::MAX,
            seen: Vec::new(),
        }
    }

    fn answer(&mut self, host: &str, request: &str) -> Vec<u8> {
        self.seen.push(request.to_string());
        let field = |name: &str| {
            request
                .lines()
                .find_map(|l| l.strip_prefix(name)?.strip_prefix(": "))
        };
        if host == "hub.test" {
            if let Some(status) = self.front {
                return format!("HTTP/1.1 {status} No\r\nContent-Length: 0\r\n\r\n").into_bytes();
            }
            assert!(field("Authorization").is_some_and(|v| v == "Bearer TOKEN"));
            let linked = self.linked.map_or(String::new(), |d| {
                let len = self.data.len();
                format!(
                    "X-Linked-Size: {len}\r\nX-Linked-Etag: \"{}\"\r\n",
                    crate::record::hex(&d)
                )
            });
            return format!(
                "HTTP/1.1 302 Found\r\nLocation: https://cdn.test/blob?sig=S\r\n\
                 {linked}Content-Length: 0\r\n\r\n"
            )
            .into_bytes();
        }
        assert!(
            field("Authorization").is_none(),
            "the token left its origin"
        );
        if !self.faults.is_empty() {
            let status = self.faults.remove(0);
            return format!("HTTP/1.1 {status} No\r\nContent-Length: 0\r\n\r\n").into_bytes();
        }
        let range = field("Range")
            .filter(|_| self.ranges)
            .filter(|_| field("If-Range").is_none_or(|v| v == self.etag));
        let len = self.data.len();
        let (head, body) = match range {
            Some(range) => {
                let (from, to) = range
                    .strip_prefix("bytes=")
                    .unwrap()
                    .split_once('-')
                    .unwrap();
                let from: usize = from.parse().unwrap();
                if from >= len {
                    return b"HTTP/1.1 416 No\r\nContent-Length: 0\r\n\r\n".to_vec();
                }
                let to = to.parse().unwrap_or(len - 1).min(len - 1);
                let to = to.min(from.saturating_add(self.part - 1));
                let head =
                    format!("HTTP/1.1 206 Part\r\nContent-Range: bytes {from}-{to}/{len}\r\n");
                (head, &self.data[from..=to])
            }
            None => ("HTTP/1.1 200 OK\r\n".to_string(), &self.data[..]),
        };
        let mut out = format!(
            "{head}ETag: {}\r\nContent-Length: {}\r\n\r\n",
            self.etag,
            body.len()
        )
        .into_bytes();
        out.extend_from_slice(body);
        out
    }
}

/// Moves bytes between the two. `cut`: bytes of answers until the link drops.
struct Net {
    now: u64,
    cut: Option<usize>,
    id: u32,
    answer: Vec<u8>,
    at: usize,
    piece: usize,
}

impl Net {
    fn new() -> Self {
        Self {
            now: 0,
            cut: None,
            id: 0,
            answer: Vec::new(),
            at: 0,
            piece: 50,
        }
    }

    /// One step; `true` if the link dropped in it.
    fn step(&mut self, d: &mut Download, v: &mut Sim, s: &mut Server) -> bool {
        self.now += 100;
        let Some(want) = d.wants() else {
            d.tick(v, self.now);
            return false;
        };
        if want.id != self.id {
            self.id = want.id;
            let request = send(d, want.id, self.now);
            self.answer = s.answer(&want.host, &request);
            self.at = 0;
        }
        if self.at == self.answer.len() {
            d.closed(v, want.id, self.now);
            d.tick(v, self.now);
            return false;
        }
        let mut n = self.piece.min(self.answer.len() - self.at);
        if let Some(cut) = self.cut {
            n = n.min(cut);
        }
        let used = d.feed(v, want.id, &self.answer[self.at..self.at + n], self.now);
        assert!(used == n || d.wants().map(|w| w.id) != Some(self.id));
        self.at += n;
        if let Some(cut) = &mut self.cut {
            *cut -= n;
            if *cut == 0 {
                self.cut = None;
                d.closed(v, want.id, self.now);
                return true;
            }
        }
        false
    }

    fn run(&mut self, d: &mut Download, v: &mut Sim, s: &mut Server) -> State {
        for _ in 0..1_000_000 {
            match d.state() {
                State::Ready => d.go(v, self.now),
                State::Done | State::Failed(_) | State::Paused | State::Idle => return d.state(),
                _ => {
                    self.step(d, v, s);
                }
            }
        }
        panic!("stuck in {:?}", d.state());
    }

    /// Until `n` bytes of the file are there.
    fn until(&mut self, d: &mut Download, v: &mut Sim, s: &mut Server, n: u64) {
        while d.progress(self.now).bytes < n {
            if d.state() == State::Ready {
                d.go(v, self.now);
            }
            assert!(!matches!(d.state(), State::Done | State::Failed(_)));
            self.step(d, v, s);
        }
    }
}

/// Opens connection `id` and takes the request from it.
fn send(d: &mut Download, id: u32, now: u64) -> String {
    d.connected(id, now);
    let request = String::from_utf8(d.to_send(id).to_vec()).unwrap();
    d.sent(id, request.len(), now);
    request
}

/// The connection wanted now drops.
fn drop_link(d: &mut Download, v: &mut dyn Volume, now: u64) {
    let id = d.wants().unwrap().id;
    d.closed(v, id, now);
}

fn job() -> Job {
    Job {
        url: URL.to_string(),
        target: TARGET.to_string(),
        token: Some("TOKEN".to_string()),
        ..Job::default()
    }
}

fn start(v: &mut Sim, job: Job) -> Download {
    let mut d = Download::default();
    d.start(job, v, 0).unwrap();
    d
}

/// The whole of one job against a server.
fn fetch(v: &mut Sim, s: &mut Server, job: Job) -> (Download, State) {
    let mut d = start(v, job);
    let state = Net::new().run(&mut d, v, s);
    (d, state)
}

fn done(v: &Sim, data: &[u8]) {
    assert_eq!(v.files.get(TARGET).map(Vec::as_slice), Some(data));
    assert_eq!(v.files.len(), 1, "the record is left");
    assert!(v.open.is_empty());
}

fn nothing(v: &Sim) {
    assert!(v.files.is_empty() && v.open.is_empty());
}

#[test]
fn loads_checks_and_names() {
    let data = file(700);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    while d.state() == State::Asking {
        net.step(&mut d, &mut v, &mut s);
    }
    assert_eq!(d.state(), State::Ready);
    assert_eq!(d.size(), Some(700));
    assert_eq!(d.wanted_from(), Some(Origin::SameServer));
    assert!(v.open.is_empty(), "nothing is made before `go`");
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    done(&v, &data);
    let report = d.report().unwrap();
    assert_eq!(report.sha256, sha(&data));
    assert_eq!(report.matched, Some(Origin::SameServer));
    assert_eq!(d.progress(net.now).bytes, 700);
    assert_eq!(d.notice(), None);
    assert!(!format!("{d:?}").contains("SECRET"));
    assert!(!format!("{:?}", job()).contains("TOKEN"));
}

#[test]
fn a_digest_of_the_persons() {
    let data = file(100);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    s.linked = None;
    let mut right = job();
    right.wanted = Some((sha(&data), Origin::User));
    let (d, state) = fetch(&mut v, &mut s, right.clone());
    assert_eq!(state, State::Done);
    assert_eq!(d.report().unwrap().matched, Some(Origin::User));

    // Wrong: nothing is left.
    let mut v = Sim::default();
    let mut wrong = right.clone();
    wrong.wanted = Some(([1; 32], Origin::Catalogue));
    let (_, state) = fetch(&mut v, &mut s, wrong.clone());
    assert_eq!(state, State::Failed(Reason::Http(net_http::Error::Digest)));
    nothing(&v);
    // The server says beforehand that it has something else.
    s.linked = Some(sha(&data));
    s.seen.clear();
    let (_, state) = fetch(&mut v, &mut s, wrong);
    assert_eq!(state, State::Failed(Reason::Conflict));
    assert_eq!(s.seen.len(), 2);
    // Without any: said so.
    s.linked = None;
    let (d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Done);
    assert_eq!(d.report().unwrap().matched, None);
}

/// The link drops after every number of bytes; the same download goes on.
#[test]
fn cut_after_every_byte() {
    let data = file(300);
    let total = {
        let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
        let mut d = start(&mut v, job());
        let mut net = Net::new();
        net.cut = Some(usize::MAX);
        net.run(&mut d, &mut v, &mut s);
        usize::MAX - net.cut.unwrap()
    };
    assert!(total > 300);
    for cut in 1..=total {
        for piece in [1, 50] {
            let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
            let mut d = start(&mut v, job());
            let mut net = Net::new();
            net.piece = piece;
            net.cut = Some(cut);
            assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done, "{cut}");
            done(&v, &data);
        }
    }
}

/// The device restarts after every number of bytes; a new download goes on.
#[test]
fn restart_after_every_byte() {
    let data = file(300);
    for cut in 1..700 {
        let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
        let mut d = start(&mut v, job());
        let mut net = Net::new();
        net.piece = 13;
        net.cut = Some(cut);
        while !matches!(d.state(), State::Done | State::Failed(_)) {
            if d.state() == State::Ready {
                d.go(&mut v, net.now);
            }
            if net.step(&mut d, &mut v, &mut s) {
                break;
            }
        }
        if d.state() != State::Done {
            let (again, state) = fetch(&mut v, &mut s, job());
            assert_eq!(state, State::Done, "{cut}");
            assert_eq!(again.report().unwrap().sha256, sha(&data));
        }
        done(&v, &data);
    }
}

/// A download interrupted at 200 bytes, then dropped as by a restart.
fn interrupted(v: &mut Sim, s: &mut Server) -> u64 {
    let mut d = start(v, job());
    let mut net = Net::new();
    net.until(&mut d, v, s, 200);
    d.pause(v);
    assert_eq!(d.state(), State::Paused);
    s.seen.clear();
    d.progress(net.now).bytes
}

fn sent_ranges(s: &Server) -> Vec<String> {
    s.seen
        .iter()
        .filter(|r| r.starts_with("GET /blob"))
        .filter_map(|r| r.lines().find(|l| l.starts_with("Range")))
        .map(ToString::to_string)
        .collect()
}

#[test]
fn what_was_there_is_hashed_again() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    let had = interrupted(&mut v, &mut s);
    let record = String::from_utf8(v.files["m.gguf.download"].clone()).unwrap();
    assert!(!record.contains("SECRET") && !record.contains("TOKEN") && !record.contains("sig="));
    let (d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Done);
    assert_eq!(d.notice(), None);
    let rest = format!("Range: bytes={had}-");
    assert_eq!(sent_ranges(&s), ["Range: bytes=0-0", rest.as_str()]);
    done(&v, &data);

    // Changed on the disk, or not readable: from the start, and said.
    for (damage, unreadable) in [(true, false), (false, true)] {
        let mut v = Sim::default();
        interrupted(&mut v, &mut s);
        v.unreadable = unreadable;
        if damage {
            v.open.values_mut().next().unwrap().data[100] ^= 1;
        }
        let (d, state) = fetch(&mut v, &mut s, job());
        assert_eq!(state, State::Done);
        assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Unverified)));
        done(&v, &data);
    }
}

#[test]
fn a_partial_file_that_is_gone_or_stale() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    // A real restart: the volume forgot the open write.
    interrupted(&mut v, &mut s);
    v.open.clear();
    let (d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Done);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Lost)));
    done(&v, &data);

    // Another file on the server: identity, then size.
    for longer in [false, true] {
        let mut v = Sim::default();
        let mut s = Server::new(data.clone());
        interrupted(&mut v, &mut s);
        let mut other = file(if longer { 601 } else { 600 });
        other[300] ^= 1;
        let mut s = Server::new(other.clone());
        if !longer {
            s.etag = "\"two\"".to_string();
        }
        let (d, state) = fetch(&mut v, &mut s, job());
        assert_eq!(state, State::Done);
        assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Changed)));
        done(&v, &other);
    }
}

/// The server changes between the question and the rest.
#[test]
fn changed_in_the_middle() {
    let data = file(600);
    let other: Vec<u8> = file(600)
        .iter()
        .enumerate()
        .map(|(i, &b)| if i > 8 { b ^ 1 } else { b })
        .collect();
    let (mut v, mut s) = (Sim::default(), Server::new(data));
    s.part = 100;
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 250);
    drop_link(&mut d, &mut v, net.now);
    s.data = other.clone();
    s.linked = Some(sha(&other));
    s.etag = "\"two\"".to_string();
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Changed)));
    done(&v, &other);
}

#[test]
fn a_server_without_ranges_starts_from_zero() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    s.ranges = false;
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 200);
    drop_link(&mut d, &mut v, net.now);
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::NoRange)));
    done(&v, &data);

    // Ranges stop working: the 200 is taken from its first byte, not appended.
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 200);
    s.ranges = false;
    drop_link(&mut d, &mut v, net.now);
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::NoRange)));
    done(&v, &data);
}

#[test]
fn a_part_at_a_time() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    s.part = 64;
    assert_eq!(fetch(&mut v, &mut s, job()).1, State::Done);
    done(&v, &data);
}

#[test]
fn statuses() {
    let data = file(100);
    let failed = |front, faults: &[u16]| {
        let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
        s.front = front;
        s.faults = faults.to_vec();
        let state = fetch(&mut v, &mut s, job()).1;
        if state != State::Done {
            nothing(&v);
        }
        (state, s.seen.len())
    };
    let status = |n| State::Failed(Reason::Http(net_http::Error::Status(n)));
    assert_eq!(
        failed(Some(401), &[]),
        (State::Failed(Reason::Gated(401)), 1)
    );
    assert_eq!(
        failed(Some(403), &[]),
        (State::Failed(Reason::Gated(403)), 1)
    );
    assert_eq!(failed(Some(404), &[]), (status(404), 1));
    assert_eq!(failed(None, &[404]), (status(404), 2));
    // Retried: busy, broken, and a signed link that ran out.
    for n in [429, 500, 503, 403] {
        assert_eq!(failed(None, &[n, n]).0, State::Done, "{n}");
        assert_eq!(failed(None, &[n; 9]), (status(n), 12), "{n}");
    }
    // 416 to the question itself.
    assert_eq!(failed(None, &[416]).0, status(416));
}

#[test]
fn retry_after_is_obeyed_and_416_starts_over() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    s.part = 100;
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 100);
    drop_link(&mut d, &mut v, net.now);
    s.faults = vec![416];
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Changed)));
    done(&v, &data);

    let mut d = Download::default();
    let mut v = Sim::default();
    d.start(job(), &mut v, 0).unwrap();
    let id = d.wants().unwrap().id;
    send(&mut d, id, 0);
    d.feed(
        &mut v,
        id,
        b"HTTP/1.1 429 Slow\r\nRetry-After: 7\r\nContent-Length: 0\r\n\r\n",
        0,
    );
    assert_eq!(d.wants(), None);
    d.tick(&mut v, 6999);
    assert_eq!(d.wants(), None);
    d.tick(&mut v, 7000);
    assert!(d.wants().is_some());
}

#[test]
fn timeouts_then_gives_up() {
    let mut v = Sim::default();
    let mut d = start(&mut v, job());
    let mut now = 0;
    while d.state() == State::Asking {
        now += 1000;
        d.tick(&mut v, now);
        assert!(now < 1_000_000);
    }
    let timeout = net_http::Error::Timeout(net_http::Phase::Connect);
    assert_eq!(d.state(), State::Failed(Reason::Http(timeout)));
    // TLS and the like are not retried.
    let tls = net_http::Error::Tls(net_http::TlsFault::Expired);
    d.retry(now);
    let id = d.wants().unwrap().id;
    d.lost(&mut v, id - 1, tls, now);
    assert_eq!(d.state(), State::Asking);
    d.lost(&mut v, id, tls, now);
    assert_eq!(d.state(), State::Failed(Reason::Http(tls)));
}

#[test]
fn space() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    v.free = Some(599);
    let full = State::Failed(Reason::File(FileError::Full));
    assert_eq!(fetch(&mut v, &mut s, job()).1, full);
    nothing(&v);
    // Runs out underway; the part stays and is gone on with.
    v.free = None;
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 100);
    v.free = Some(300);
    assert_eq!(net.run(&mut d, &mut v, &mut s), full);
    assert_eq!(v.open.len(), 1);
    assert!(v.files.contains_key("m.gguf.download"));
    v.free = None;
    s.seen.clear();
    d.retry(net.now);
    assert_eq!(net.run(&mut d, &mut v, &mut s), State::Done);
    assert_eq!(d.notice(), None);
    assert_ne!(sent_ranges(&s)[1], "Range: bytes=0-");
    done(&v, &data);
}

#[test]
fn pause_resume_cancel_and_one_at_a_time() {
    let data = file(600);
    let (mut v, mut s) = (Sim::default(), Server::new(data.clone()));
    let mut d = start(&mut v, job());
    assert_eq!(d.start(job(), &mut v, 0), Err(Reason::Busy));
    d.pause(&mut v);
    assert_eq!(d.wants(), None);
    d.resume(&mut v, 0);
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 100);
    d.pause(&mut v);
    assert_eq!(d.wants(), None);
    assert_eq!(d.feed(&mut v, net.id, b"late", net.now), 0);
    d.tick(&mut v, net.now + 1_000_000);
    assert_eq!(d.state(), State::Paused);
    d.resume(&mut v, net.now);
    net.until(&mut d, &mut v, &mut s, 300);
    d.cancel(&mut v);
    assert_eq!(d.state(), State::Idle);
    nothing(&v);
}

#[test]
fn what_is_refused_at_the_start() {
    let mut v = Sim::default();
    let mut d = Download::default();
    let mut with = |change: fn(&mut Job), v: &mut Sim| {
        let mut j = job();
        change(&mut j);
        d.start(j, v, 0)
    };
    let http = |e| Err(Reason::Http(e));
    let path = Err(Reason::File(FileError::BadPath));
    assert_eq!(
        with(|j| j.url = "ftp://x".into(), &mut v),
        http(net_http::Error::BadUrl)
    );
    assert_eq!(with(|j| j.target = "../x".into(), &mut v), path);
    assert_eq!(with(|j| j.target = "".into(), &mut v), path);
    assert_eq!(with(|j| j.target = "x".repeat(250), &mut v), path);
    assert_eq!(
        with(|j| j.token = Some("a\r\nX: y".into()), &mut v),
        http(net_http::Error::BadRequest)
    );
    v.files.insert(TARGET.into(), vec![1]);
    assert_eq!(with(|_| (), &mut v), Err(Reason::Exists));
    // Replaced only when told, and in one step.
    let data = file(100);
    let mut s = Server::new(data.clone());
    let mut replace = job();
    replace.replace = true;
    assert_eq!(fetch(&mut v, &mut s, replace).1, State::Done);
    done(&v, &data);
}

#[test]
fn somebody_elses_write_is_left_alone() {
    let (mut v, mut s) = (Sim::default(), Server::new(file(100)));
    let other = v.create(TARGET, Some(5), false).unwrap();
    v.write_at(other, 0, b"mine").unwrap();
    let (mut d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Failed(Reason::Busy));
    d.cancel(&mut v);
    assert_eq!(v.progress(other).unwrap().written, 4);
}

#[test]
fn gguf_is_looked_at() {
    for bad in [&b"HTML page here"[..], b"GGUF\x04\0\0\0rest", b"GGUF"] {
        let (mut v, mut s) = (Sim::default(), Server::new(bad.to_vec()));
        assert_eq!(
            fetch(&mut v, &mut s, job()).1,
            State::Failed(Reason::NotGguf)
        );
        nothing(&v);
    }
    let (mut v, mut s) = (Sim::default(), Server::new(b"text".to_vec()));
    let mut plain = job();
    plain.target = "notes.txt".into();
    assert_eq!(fetch(&mut v, &mut s, plain).1, State::Done);
}

#[test]
fn rate_and_time_left() {
    let (mut v, mut s) = (Sim::default(), Server::new(file(5000)));
    let mut d = start(&mut v, job());
    let mut net = Net::new();
    net.until(&mut d, &mut v, &mut s, 100);
    assert_eq!(d.progress(net.now).seconds_left, None);
    net.until(&mut d, &mut v, &mut s, 2000);
    let p = d.progress(net.now);
    // 50 bytes in every step of 100 ms.
    // The steps that carry heads bring the mean down a little.
    let rate = p.rate.unwrap();
    assert!((400..=500).contains(&rate), "{rate}");
    assert_eq!(p.seconds_left, Some((5000 - p.bytes).div_ceil(rate)));
}

/// The real RAM volume: it cannot read a write back, and does not need to
/// while the download lives.
#[test]
fn on_the_ram_volume() {
    let data = file(3000);
    let mut s = Server::new(data.clone());
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let mut d = Download::default();
    d.start(job(), &mut v, 0).unwrap();
    let mut now = 0;
    let mut id = 0;
    let mut cuts = 3;
    while d.state() != State::Done {
        now += 100;
        assert!(now < 10_000_000, "{:?}", d.state());
        if d.state() == State::Ready {
            d.go(&mut v, now);
        }
        match d.wants() {
            Some(want) if want.id != id => {
                id = want.id;
                let request = send(&mut d, id, now);
                let mut answer = s.answer(&want.host, &request);
                if cuts > 0 && want.host == "cdn.test" && answer.len() > 900 {
                    cuts -= 1;
                    answer.truncate(900);
                }
                d.feed(&mut v, id, &answer, now);
                d.closed(&mut v, id, now);
            }
            _ => d.tick(&mut v, now),
        }
    }
    let mut got = vec![0; 3001];
    assert_eq!(v.read_at(TARGET, 0, &mut got), Ok(3000));
    assert_eq!(&got[..3000], &data[..]);
    assert!(v.writes().is_empty());
    assert_eq!(v.stat("m.gguf.download"), Err(FileError::NotFound));
}

/// 6 GiB, counted and hashed but not kept. Slow without optimisation.
#[test]
#[cfg_attr(debug_assertions, ignore = "run with --release")]
fn six_gibibytes() {
    const SIZE: u64 = 6 << 30;
    let mut v = Sim {
        discard: Some("big.bin"),
        ..Sim::default()
    };
    let mut j = job();
    j.target = "big.bin".into();
    let mut d = start(&mut v, j);
    let id = d.wants().unwrap().id;
    send(&mut d, id, 0);
    let head = format!(
        "HTTP/1.1 206 P\r\nContent-Range: bytes 0-0/{SIZE}\r\nETag: \"b\"\r\n\
         Content-Length: 1\r\n\r\nx"
    );
    d.feed(&mut v, id, head.as_bytes(), 0);
    assert_eq!(d.state(), State::Ready);
    assert_eq!(d.size(), Some(SIZE));
    d.go(&mut v, 0);
    let id = d.wants().unwrap().id;
    send(&mut d, id, 0);
    let mut now = 0;
    let mut feed = |d: &mut Download, v: &mut Sim, bytes: &[u8]| {
        now += 1;
        assert_eq!(d.feed(v, id, bytes, now), bytes.len());
    };
    let head = format!("HTTP/1.1 200 OK\r\nETag: \"b\"\r\nContent-Length: {SIZE}\r\n\r\n");
    feed(&mut d, &mut v, head.as_bytes());
    let piece = vec![5u8; 1 << 20];
    let mut hash = Sha256::new();
    for _ in 0..(SIZE >> 20) - 1 {
        feed(&mut d, &mut v, &piece);
        hash.update(&piece);
    }
    assert_eq!(d.progress(0).bytes, SIZE - (1 << 20));
    assert!(v.committed.is_empty());
    // Cut after 4 GiB and more: the rest is asked for by its true offset.
    d.closed(&mut v, id, 10_000_000);
    d.tick(&mut v, 20_000_000);
    let id = d.wants().unwrap().id;
    let request = send(&mut d, id, 20_000_000);
    let from = SIZE - (1 << 20);
    assert!(request.contains(&format!("Range: bytes={from}-\r\n")));
    let head = format!(
        "HTTP/1.1 206 P\r\nContent-Range: bytes {from}-{}/{SIZE}\r\n\
         Content-Length: {}\r\n\r\n",
        SIZE - 1,
        1 << 20
    );
    d.feed(&mut v, id, head.as_bytes(), 20_000_000);
    d.feed(&mut v, id, &piece, 20_000_001);
    hash.update(&piece);
    assert_eq!(d.state(), State::Done);
    let digest = hash.finish();
    assert_eq!(d.report().unwrap().sha256, digest);
    assert_eq!(v.committed, [("big.bin".to_string(), SIZE, digest)]);
}

#[test]
fn random_answers_never_panic() {
    let mut seed = 0x5eedu64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut server = Server::new(file(200));
    for _ in 0..3000 {
        let mut v = Sim::default();
        let mut d = start(&mut v, job());
        let mut now = 0;
        for _ in 0..40 {
            now += 500;
            if d.state() == State::Ready {
                d.go(&mut v, now);
            }
            let Some(want) = d.wants() else {
                d.tick(&mut v, now + 200_000);
                continue;
            };
            let request = send(&mut d, want.id, now);
            let mut answer = if request.is_empty() {
                Vec::new()
            } else {
                server.answer(&want.host, &request)
            };
            for _ in 0..random() % 4 {
                if !answer.is_empty() {
                    let at = random() as usize % answer.len();
                    answer[at] = b"\r\n0123456789- :/x"[random() as usize % 17];
                }
            }
            d.feed(&mut v, want.id, &answer, now);
            d.closed(&mut v, want.id, now);
        }
        // Whatever got its name is the whole and right file.
        if let Some(got) = v.files.get(TARGET) {
            assert_eq!(sha(got), d.report().unwrap().sha256);
        }
    }
}

/// A paused download renews its partial file; without that it is abandoned,
/// and the next one says so.
#[test]
fn expiry_and_the_owner() {
    const IDLE: u64 = 1000;
    let data = file(600);
    let mut s = Server::new(data.clone());
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let paused = |v: &mut RamVolume, s: &mut Server| {
        let mut d = Download::default();
        d.start(job(), v, 0).unwrap();
        let mut now = 0;
        while d.progress(0).bytes < 100 {
            now += 1;
            if d.state() == State::Ready {
                d.go(v, now);
            }
            let want = d.wants().unwrap();
            let request = send(&mut d, want.id, now);
            let mut answer = s.answer(&want.host, &request);
            answer.truncate(if want.host == "cdn.test" && d.state() == State::Loading {
                300
            } else {
                answer.len()
            });
            d.feed(v, want.id, &answer, now);
        }
        d.pause(v);
        d
    };
    let finish = |d: &mut Download, v: &mut RamVolume, s: &mut Server| {
        let mut now = 100_000;
        while !matches!(d.state(), State::Done | State::Failed(_)) {
            now += 1;
            match d.wants() {
                Some(want) => {
                    let request = send(d, want.id, now);
                    let answer = s.answer(&want.host, &request);
                    d.feed(v, want.id, &answer, now);
                    d.closed(v, want.id, now);
                }
                None => d.tick(v, now),
            }
        }
        assert_eq!(d.state(), State::Done);
    };

    // Renewed: still there long after.
    let mut d = paused(&mut v, &mut s);
    for step in 0..20 {
        d.tick(&mut v, step * 500);
        assert_eq!(v.expire(step * 500, IDLE), 0, "{step}");
    }
    // A download with another job's holder number is refused.
    let write = v.writes()[0].id;
    assert_eq!(v.hold(write, 1), Err(FileError::Busy));
    assert_eq!(
        v.read_staged(write, 1, 0, &mut [0; 8]),
        Err(FileError::Busy)
    );
    d.resume(&mut v, 100_000);
    finish(&mut d, &mut v, &mut s);
    assert_eq!(d.notice(), None);

    // Silent: it ends, and the download starts over.
    v.remove(TARGET, false).unwrap();
    let mut d = paused(&mut v, &mut s);
    assert_eq!(v.expire(0, IDLE), 0);
    assert_eq!(v.expire(IDLE, IDLE), 1);
    d.resume(&mut v, 100_000);
    finish(&mut d, &mut v, &mut s);
    assert_eq!(d.notice(), Some(Notice::StartedOver(Why::Lost)));

    // Dropped and begun again: the write is read back from memory and kept.
    v.remove(TARGET, false).unwrap();
    drop(paused(&mut v, &mut s));
    s.seen.clear();
    let mut d = Download::default();
    d.start(job(), &mut v, 100_000).unwrap();
    while d.state() != State::Ready {
        let want = d.wants().unwrap();
        let request = send(&mut d, want.id, 100_000);
        let answer = s.answer(&want.host, &request);
        d.feed(&mut v, want.id, &answer, 100_000);
    }
    d.go(&mut v, 100_000);
    finish(&mut d, &mut v, &mut s);
    assert_eq!(d.notice(), None);
    assert!(!sent_ranges(&s).contains(&"Range: bytes=0-".to_string()));
    assert_eq!(sent_ranges(&s).len(), 2);
}

/// A record left behind does not make another's upload ours.
#[test]
fn a_stale_record_and_an_upload() {
    let (mut v, mut s) = (Sim::default(), Server::new(file(600)));
    interrupted(&mut v, &mut s);
    v.open.clear();
    let other = v.create(TARGET, Some(5), false).unwrap();
    let (mut d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Failed(Reason::Busy));
    d.cancel(&mut v);
    assert!(v.progress(other).is_ok());
}

/// A real disk volume: a dropped download's partial file is read back from the
/// clusters and gone on with.
#[test]
fn on_the_disk_volume() {
    use file_share::disk::{format, DiskVolume, RamDisk};
    let data = file(100_000);
    let mut s = Server::new(data.clone());
    let mut disk = RamDisk::new(64 << 20).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut v = DiskVolume::mount(alloc::boxed::Box::new(disk), false)
        .map_err(|e| e.0)
        .unwrap();
    let answer = |d: &mut Download, v: &mut DiskVolume, s: &mut Server, keep: usize| {
        let want = d.wants().unwrap();
        let request = send(d, want.id, 0);
        let mut bytes = s.answer(&want.host, &request);
        bytes.truncate(keep);
        d.feed(v, want.id, &bytes, 0);
    };
    let mut d = Download::default();
    d.start(job(), &mut v, 0).unwrap();
    while d.state() != State::Ready {
        answer(&mut d, &mut v, &mut s, usize::MAX);
    }
    d.go(&mut v, 0);
    while d.progress(0).bytes == 0 {
        answer(&mut d, &mut v, &mut s, 70_000);
    }
    d.pause(&mut v);
    let had = d.progress(0).bytes;
    drop(d);

    s.seen.clear();
    let mut d = Download::default();
    d.start(job(), &mut v, 0).unwrap();
    let mut now = 0;
    while d.state() != State::Done {
        now += 1;
        assert!(now < 10_000, "{:?}", d.state());
        match d.state() {
            State::Ready => d.go(&mut v, now),
            _ if d.wants().is_some() => answer(&mut d, &mut v, &mut s, usize::MAX),
            _ => d.tick(&mut v, now),
        }
    }
    assert_eq!(d.notice(), None);
    assert_eq!(sent_ranges(&s)[1], format!("Range: bytes={had}-"));
    let mut got = vec![0; data.len() + 1];
    assert_eq!(v.read_at(TARGET, 0, &mut got), Ok(data.len()));
    assert_eq!(&got[..data.len()], &data[..]);
}

/// After a restart the numbers of writes begin again: a record left on a disk
/// must not claim the upload that now has its number.
#[test]
fn a_record_from_another_boot_claims_nothing() {
    let (mut v, mut s) = (Sim::default(), Server::new(file(600)));
    interrupted(&mut v, &mut s);
    v.open.clear();
    v.next = 0;
    let upload = v.create(TARGET, Some(5), false).unwrap();
    v.write_at(upload, 0, b"mine").unwrap();
    let (mut d, state) = fetch(&mut v, &mut s, job());
    assert_eq!(state, State::Failed(Reason::Busy));
    assert_eq!(v.progress(upload).map(|p| p.written), Ok(4));
    d.cancel(&mut v);
    assert_eq!(v.progress(upload).map(|p| p.written), Ok(4));
}

/// Half a file, then no network until the tries are used up.
fn failed_half_way(v: &mut RamVolume, s: &mut Server) -> (Download, u64) {
    let mut d = Download::default();
    d.start(job(), v, 0).unwrap();
    let mut now = 0;
    loop {
        now += 1;
        if d.state() == State::Ready {
            d.go(v, now);
        }
        let want = d.wants().unwrap();
        let loading = d.state() == State::Loading && want.host == "cdn.test";
        let request = send(&mut d, want.id, now);
        let mut answer = s.answer(&want.host, &request);
        if loading {
            answer.truncate(answer.len() - 300);
        }
        d.feed(v, want.id, &answer, now);
        if loading {
            break;
        }
    }
    while !matches!(d.state(), State::Failed(_)) {
        now += 100_000;
        d.tick(v, now);
        if let Some(want) = d.wants() {
            d.lost(v, want.id, net_http::Error::NoNetwork, now);
        }
    }
    let had = d.progress(now).bytes;
    assert!(had > 0 && had < 600);
    (d, had)
}

#[test]
fn a_failed_download_keeps_its_partial_file_until_cancelled() {
    const IDLE: u64 = 1000;
    let data = file(600);
    let mut s = Server::new(data.clone());
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let (mut d, had) = failed_half_way(&mut v, &mut s);
    let failed = State::Failed(Reason::Http(net_http::Error::NoNetwork));
    assert_eq!(d.state(), failed);
    // Far longer than the idle time.
    for step in 0..100 {
        d.tick(&mut v, step * 500);
        assert_eq!(v.expire(step * 500, IDLE), 0, "{step}");
    }
    s.seen.clear();
    d.retry(100_000);
    let mut now = 100_000;
    while d.state() != State::Done {
        now += 1;
        match d.wants() {
            Some(want) => {
                let request = send(&mut d, want.id, now);
                let answer = s.answer(&want.host, &request);
                d.feed(&mut v, want.id, &answer, now);
            }
            None => d.tick(&mut v, now),
        }
        assert!(now < 101_000, "{:?}", d.state());
    }
    assert_eq!(d.notice(), None);
    assert!(sent_ranges(&s).contains(&format!("Range: bytes={had}-")));

    // Cancel removes it at once, record and all.
    v.remove(TARGET, false).unwrap();
    let (mut d, _) = failed_half_way(&mut v, &mut s);
    d.cancel(&mut v);
    assert!(v.writes().is_empty());
    assert_eq!(v.stat("m.gguf.download"), Err(FileError::NotFound));

    // Also a failure of a new download that found an earlier one's part.
    let (old, _) = failed_half_way(&mut v, &mut s);
    drop(old);
    let mut d = Download::default();
    d.start(job(), &mut v, 0).unwrap();
    let id = d.wants().unwrap().id;
    d.lost(
        &mut v,
        id,
        net_http::Error::Tls(net_http::TlsFault::NoClock),
        0,
    );
    for step in 0..10 {
        d.tick(&mut v, step * 500);
        assert_eq!(v.expire(step * 500, IDLE), 0, "{step}");
    }
    assert_eq!(v.writes().len(), 1);
    d.cancel(&mut v);
    assert!(v.writes().is_empty());
}

/// What no retry can mend is left to end by itself.
#[test]
fn a_hopeless_failure_holds_nothing() {
    const IDLE: u64 = 1000;
    let data = file(600);
    let mut s = Server::new(data.clone());
    let mut v = RamVolume::new(Limits::new(1 << 20));
    let (old, _) = failed_half_way(&mut v, &mut s);
    drop(old);
    // The server now says it has another file than the one wanted.
    let mut wanted = job();
    wanted.wanted = Some(([9; 32], Origin::User));
    let mut d = Download::default();
    d.start(wanted, &mut v, 0).unwrap();
    while !matches!(d.state(), State::Failed(_)) {
        let want = d.wants().unwrap();
        let request = send(&mut d, want.id, 0);
        let answer = s.answer(&want.host, &request);
        d.feed(&mut v, want.id, &answer, 0);
    }
    assert_eq!(d.state(), State::Failed(Reason::Conflict));
    d.tick(&mut v, 0);
    assert_eq!(v.expire(0, IDLE), 0);
    d.tick(&mut v, IDLE);
    assert_eq!(v.expire(IDLE, IDLE), 1);
}

/// A name that does not exist is told at once; a lookup that failed is tried
/// again.
#[test]
fn no_such_name_is_not_retried() {
    let mut v = Sim::default();
    let lost = |v: &mut Sim, error| {
        let mut d = start(v, job());
        let id = d.wants().unwrap().id;
        d.lost(v, id, error, 0);
        d.state()
    };
    let none = net_http::Error::NoSuchName;
    assert_eq!(lost(&mut v, none), State::Failed(Reason::Http(none)));
    assert_eq!(lost(&mut v, net_http::Error::Name), State::Asking);
}
