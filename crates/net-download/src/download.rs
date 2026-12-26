//! The state machine of one download.
//!
//! Each request starts again from the job's address, so an expired signed link
//! is replaced by a fresh one.

mod finish;
mod partial;
mod response;

use crate::rate::Rate;
use crate::record::{Record, RECORD_SUFFIX};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::fmt;
use file_share::sha256::Sha256;
use file_share::{check_path, FileError, Volume, WriteId, MAX_NAME};
use net_http::{Event, Exchange, Redirects, Request, Retry, Scheme, Timeouts, Url, Watch};

/// The record is renewed after this many new bytes.
pub const RECORD_STEP: u64 = 32 << 20;
/// What one [`Download::tick`] hashes of a partial file.
pub const REHASH_PIECE: usize = 64 * 1024;
/// Times a download may start over before it gives up.
const MAX_RESTARTS: u8 = 3;

/// Where a wanted SHA-256 came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The person gave it.
    User,
    /// A list that was pinned beforehand.
    Catalogue,
    /// The server that sent the file: shows that it arrived as sent, not that
    /// it is the right file.
    SameServer,
}

#[derive(Clone, Default)]
pub struct Job {
    pub url: String,
    /// Path on the volume; its last part is the file's name.
    pub target: String,
    /// An existing file may be replaced.
    pub replace: bool,
    pub wanted: Option<([u8; 32], Origin)>,
    /// Sent as `Authorization: Bearer`, to the address's own origin only.
    pub token: Option<String>,
}

impl fmt::Debug for Job {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let url = Url::parse(&self.url).ok();
        write!(f, "Job({url:?} to {})", self.target)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Network, server or protocol.
    Http(net_http::Error),
    /// The volume.
    File(FileError),
    /// 401 or 403: a token or an accepted licence is needed.
    Gated(u16),
    /// The target exists and may not be replaced.
    Exists,
    /// Another download, or another writer of the target.
    Busy,
    /// The server does not say how long the file is.
    NoSize,
    NotGguf,
    WrongSize,
    /// The server offers another file than the wanted SHA-256.
    Conflict,
    /// It had to start over too often.
    Unstable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    Asking,
    /// Size and space are known; [`Download::go`] starts.
    Ready,
    Loading,
    Paused,
    /// Reading a partial file again, before it is trusted.
    Checking,
    Done,
    Failed(Reason),
}

/// Why the bytes already there were thrown away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// The file on the server is another one now.
    Changed,
    /// The server sent all of it instead of the rest.
    NoRange,
    /// The partial file is gone, as after a restart of the device.
    Lost,
    /// It could not be read again, or is not what the record says.
    Unverified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    StartedOver(Why),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub bytes: u64,
    pub total: Option<u64>,
    /// Bytes a second over the last seconds.
    pub rate: Option<u64>,
    pub seconds_left: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub size: u64,
    pub sha256: [u8; 32],
    /// The SHA-256 matched one from here; `None`: there was none to match.
    pub matched: Option<Origin>,
}

/// The connection to open. A new `id` means: drop the old one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub id: u32,
    pub scheme: Scheme,
    pub host: String,
    pub port: u16,
}

enum Kind {
    Probe,
    /// From `from`; `end` is the byte after the last expected one.
    Body {
        from: u64,
        end: u64,
    },
}

struct Link {
    id: u32,
    request: Request,
    exchange: Exchange,
    redirects: Redirects,
    watch: Option<Watch>,
    kind: Kind,
}

/// The open write and what was hashed of it.
struct Partial {
    write: WriteId,
    hash: Sha256,
    hashed: u64,
    /// The first bytes, for the GGUF look.
    start: [u8; 8],
}

/// Reading a partial file again.
struct Check {
    partial: Partial,
    end: u64,
    committed: u64,
    prefix: [u8; 32],
}

/// The server's word on the file.
#[derive(Clone, Default)]
struct Offer {
    size: Option<u64>,
    sha256: Option<[u8; 32]>,
}

pub struct Download {
    state: State,
    job: Job,
    url: Option<Url>,
    size: Option<u64>,
    identity: String,
    ranges: bool,
    wanted: Option<([u8; 32], Origin)>,
    offer: Offer,
    record: Option<Record>,
    recorded: u64,
    partial: Option<Partial>,
    check: Option<Box<Check>>,
    link: Option<Box<Link>>,
    /// A pause before the next try ends then.
    wait: Option<u64>,
    /// Go on from `Ready` without being told.
    auto: bool,
    /// The state to take up again after a pause.
    paused: State,
    restarts: u8,
    next_id: u32,
    rate: Rate,
    retry: Retry,
    timeouts: Timeouts,
    notice: Option<Notice>,
    report: Option<Report>,
}

impl fmt::Debug for Download {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Download({:?} {:?})", self.state, self.job)
    }
}

impl Default for Download {
    fn default() -> Self {
        Self::new(Timeouts::default(), Retry::default())
    }
}

impl Download {
    pub fn new(timeouts: Timeouts, retry: Retry) -> Self {
        Self {
            state: State::Idle,
            job: Job::default(),
            url: None,
            size: None,
            identity: String::new(),
            ranges: false,
            wanted: None,
            offer: Offer::default(),
            record: None,
            recorded: 0,
            partial: None,
            check: None,
            link: None,
            wait: None,
            auto: false,
            paused: State::Idle,
            restarts: 0,
            next_id: 0,
            rate: Rate::default(),
            retry,
            timeouts,
            notice: None,
            report: None,
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    /// The last thing to tell about starting over.
    pub fn notice(&self) -> Option<Notice> {
        self.notice
    }

    pub fn report(&self) -> Option<Report> {
        self.report
    }

    pub fn size(&self) -> Option<u64> {
        self.size
    }

    /// Whether a wanted SHA-256 is there, and from where.
    pub fn wanted_from(&self) -> Option<Origin> {
        self.wanted.map(|(_, origin)| origin)
    }

    fn active(&self) -> bool {
        !matches!(self.state, State::Idle | State::Done | State::Failed(_))
    }

    fn bytes(&self) -> u64 {
        match (&self.check, &self.partial) {
            (Some(check), _) => check.partial.hashed,
            (None, Some(partial)) => partial.hashed,
            (None, None) => self.report.map_or(0, |r| r.size),
        }
    }

    /// The partial file's open write, while there is one. It changes when the
    /// download starts over.
    pub fn part(&self) -> Option<WriteId> {
        self.partial.as_ref().map(|p| p.write)
    }

    /// Bytes of the partial file, of the [`Progress::bytes`] there are. For a
    /// caller that wants to look at a file before it is whole.
    pub fn read_part(
        &self,
        volume: &mut dyn Volume,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, FileError> {
        let write = self.part().ok_or(FileError::NotFound)?;
        volume.read_staged(write, self.holder(), offset, buf)
    }

    pub fn progress(&self, now: u64) -> Progress {
        let bytes = self.bytes();
        let rate = match self.state {
            State::Loading => self.rate.per_second(now, bytes),
            _ => None,
        };
        let left = self.size.map(|size| size.saturating_sub(bytes));
        let seconds_left = match (left, rate) {
            (Some(left), Some(rate)) if rate > 0 => Some(left.div_ceil(rate)),
            _ => None,
        };
        Progress {
            bytes,
            total: self.size,
            rate,
            seconds_left,
        }
    }

    /// Takes a new job; asks the server first. One at a time.
    pub fn start(&mut self, job: Job, volume: &mut dyn Volume, now: u64) -> Result<(), Reason> {
        if self.active() {
            return Err(Reason::Busy);
        }
        let url = Url::parse(&job.url).map_err(Reason::Http)?;
        check_path(&job.target).map_err(Reason::File)?;
        let name = job.target.rsplit('/').next().unwrap_or("");
        if name.is_empty() || name.len() + RECORD_SUFFIX.len() > MAX_NAME {
            return Err(Reason::File(FileError::BadPath));
        }
        if !job.replace && volume.stat(&job.target).is_ok() {
            return Err(Reason::Exists);
        }
        // A token that cannot be a header is refused here.
        request(&url, job.token.as_deref()).map_err(Reason::Http)?;
        // What was hashed for another file or address is not for this one.
        let place = |u: &Url| u.without_query();
        if self.job.target != job.target || self.url.as_ref().map(place) != Some(place(&url)) {
            self.partial = None;
        }
        self.job = job;
        self.url = Some(url);
        (self.report, self.notice, self.auto) = (None, None, false);
        self.restarts = 0;
        self.ask(now);
        Ok(())
    }

    fn record_path(&self) -> String {
        format!("{}{RECORD_SUFFIX}", self.job.target)
    }

    /// Begins with the question of size and identity.
    fn ask(&mut self, now: u64) {
        self.state = State::Asking;
        self.size = None;
        self.identity.clear();
        self.offer = Offer::default();
        // A digest the server gave last time may be of an older file.
        self.wanted = self.job.wanted;
        self.check = None;
        self.wait = None;
        self.retry.reset();
        self.connect(now, None);
    }

    /// The first request of an exchange; `from`: of the body, else a question.
    fn connect(&mut self, now: u64, from: Option<u64>) {
        let built = self.build(from);
        match built {
            Ok((request, exchange, kind)) => {
                self.next_id = self.next_id.wrapping_add(1);
                self.link = Some(Box::new(Link {
                    id: self.next_id,
                    request,
                    exchange,
                    redirects: Redirects::default(),
                    watch: Some(Watch::new(self.timeouts, now)),
                    kind,
                }));
            }
            Err(error) => self.fail(Reason::Http(error)),
        }
    }

    fn build(&self, from: Option<u64>) -> Result<(Request, Exchange, Kind), net_http::Error> {
        let url = self.url.as_ref().ok_or(net_http::Error::BadUrl)?;
        let mut request = request(url, self.job.token.as_deref())?;
        let kind = match from {
            None => {
                request.range(0, Some(0))?;
                Kind::Probe
            }
            Some(from) => {
                if from > 0 {
                    request.range(from, None)?;
                    request.if_range(&self.identity)?;
                }
                let end = self.size.unwrap_or(0);
                Kind::Body { from, end }
            }
        };
        let exchange = Exchange::new(&request)?;
        Ok((request, exchange, kind))
    }

    /// The connection that is needed now, if one is.
    pub fn wants(&self) -> Option<Want> {
        let link = self.link.as_ref()?;
        if self.wait.is_some() {
            return None;
        }
        let url = &link.request.url;
        Some(Want {
            id: link.id,
            scheme: url.scheme,
            host: format!("{}", url.host),
            port: url.port,
        })
    }

    /// The link, if `id` is still the connection that is wanted.
    fn current(&mut self, id: u32) -> Option<&mut Link> {
        let waiting = self.wait.is_some();
        self.link.as_deref_mut().filter(|l| l.id == id && !waiting)
    }

    /// Connection `id` is open, TLS included. A call with the `id` of an
    /// older connection does nothing, here and below.
    pub fn connected(&mut self, id: u32, now: u64) {
        if let Some(watch) = self.current(id).and_then(|l| l.watch.as_mut()) {
            watch.connected(now);
        }
    }

    /// What to give connection `id` next.
    pub fn to_send(&self, id: u32) -> &[u8] {
        match &self.link {
            Some(link) if link.id == id && self.wait.is_none() => link.exchange.to_send(),
            _ => &[],
        }
    }

    pub fn sent(&mut self, id: u32, n: usize, now: u64) {
        if let Some(link) = self.current(id) {
            link.exchange.sent(n);
            if let Some(watch) = link.watch.as_mut() {
                watch.sent(now);
            }
        }
    }

    /// Bytes from connection `id`. All are taken unless [`Self::wants`] has
    /// changed; then the rest belong to nobody.
    pub fn feed(&mut self, volume: &mut dyn Volume, id: u32, input: &[u8], now: u64) -> usize {
        let mut used = 0;
        if let Some(watch) = self.current(id).and_then(|l| l.watch.as_mut()) {
            if !input.is_empty() {
                watch.received(now);
            }
        }
        while let Some(link) = self.current(id) {
            let (n, event) = match link.exchange.feed(&input[used..]) {
                Ok(step) => step,
                Err(error) => {
                    self.broke(volume, error, now);
                    break;
                }
            };
            used += n;
            match event {
                Some(Event::Head) => self.head(volume, now),
                Some(Event::Body(piece)) => self.body(volume, piece, now),
                Some(Event::End) => self.end(volume, now),
                None if n == 0 => break,
                None => {}
            }
        }
        used
    }

    /// Connection `id` ended.
    pub fn closed(&mut self, volume: &mut dyn Volume, id: u32, now: u64) {
        let Some(link) = self.current(id) else {
            return;
        };
        match link.exchange.closed() {
            Ok(Some(_)) => self.end(volume, now),
            Ok(None) => {}
            Err(error) => self.broke(volume, error, now),
        }
    }

    /// Connection `id` failed or could not be made: name, refusal, TLS, ….
    pub fn lost(&mut self, volume: &mut dyn Volume, id: u32, error: net_http::Error, now: u64) {
        if self.current(id).is_some() {
            self.broke(volume, error, now);
        }
    }

    /// The exchange now running failed: again after a pause, if it may.
    fn broke(&mut self, volume: &mut dyn Volume, error: net_http::Error, now: u64) {
        self.lost_after(volume, error, None, now);
    }

    fn lost_after(
        &mut self,
        volume: &mut dyn Volume,
        error: net_http::Error,
        after_ms: Option<u64>,
        now: u64,
    ) {
        let Some(link) = self.link.as_ref() else {
            return;
        };
        let method = link.request.method;
        let loading = matches!(link.kind, Kind::Body { .. });
        self.save(volume);
        // A signed link that ran out: the next try gets a new one. The first
        // address answering 403 has been told apart before.
        let counted = match error {
            net_http::Error::Status(403) => net_http::Error::Interrupted,
            other => other,
        };
        let Some(pause) = self.retry.next(method, &counted, after_ms) else {
            return self.fail(Reason::Http(error));
        };
        // Without ranges or an identity there is no going on: from the start.
        let kept = self.partial.as_ref().map_or(0, |p| p.hashed);
        if loading && kept > 0 && !self.can_resume() {
            self.start_over(volume, Why::NoRange);
        }
        if loading && (!self.active() || !self.ensure_write(volume)) {
            return;
        }
        let from = loading.then(|| self.partial.as_ref().map_or(0, |p| p.hashed));
        self.connect(now, from);
        self.wait = Some(now.saturating_add(pause));
        self.rate.clear();
    }

    fn can_resume(&self) -> bool {
        self.ranges && !self.identity.is_empty()
    }

    fn fail(&mut self, reason: Reason) {
        self.state = State::Failed(reason);
        self.link = None;
        self.wait = None;
        self.check = None;
    }

    /// Whose the writes to the target are.
    fn holder(&self) -> u64 {
        let mut hash = Sha256::new();
        hash.update(b"net-download\0");
        hash.update(self.job.target.as_bytes());
        let digest = hash.finish();
        let mut first = [0; 8];
        first.copy_from_slice(&digest[..8]);
        u64::from_le_bytes(first)
    }

    /// The open write of the target that a download of it has held, also one
    /// from before this `Download`.
    fn left(&self, volume: &dyn Volume) -> Option<WriteId> {
        let holder = self.holder();
        let writes = volume.writes();
        let ours =
            |w: &file_share::Progress| w.path == self.job.target && volume.holds(w.id, holder);
        writes.into_iter().find(ours).map(|w| w.id)
    }

    /// Tells the volume that the partial file is still wanted: while going on,
    /// and after a failure that [`Self::retry`] can help with.
    fn keep(&self, volume: &mut dyn Volume) {
        let wanted = match self.state {
            State::Idle | State::Done => false,
            State::Failed(reason) => mendable(reason),
            _ => true,
        };
        if !wanted {
            return;
        }
        let checking = self.check.as_ref().map(|c| c.partial.write);
        let open = self.partial.as_ref().map(|p| p.write);
        if let Some(write) = checking.or(open).or_else(|| self.left(volume)) {
            // A volume that keeps no owners expires as it always did.
            let _ = volume.hold(write, self.holder());
        }
    }

    /// Timeouts, the end of a pause, and a piece of checking. Call it often,
    /// also while paused: it renews the partial file.
    pub fn tick(&mut self, volume: &mut dyn Volume, now: u64) {
        self.keep(volume);
        if let Some(until) = self.wait {
            if now >= until {
                self.wait = None;
                if let Some(link) = self.link.as_mut() {
                    link.watch = Some(Watch::new(self.timeouts, now));
                }
            }
            return;
        }
        if self.state == State::Checking {
            return self.check_piece(volume, now);
        }
        let late = self
            .link
            .as_ref()
            .and_then(|l| l.watch.as_ref())
            .and_then(|w| w.check(now).err());
        if let Some(error) = late {
            self.broke(volume, error, now);
        }
        if self.state == State::Loading {
            let bytes = self.bytes();
            self.rate.note(now, bytes);
        }
    }

    /// From `Ready`: load.
    pub fn go(&mut self, volume: &mut dyn Volume, now: u64) {
        if self.state == State::Ready {
            self.begin(volume, now);
        }
    }

    pub fn pause(&mut self, volume: &mut dyn Volume) {
        if !matches!(self.state, State::Asking | State::Loading | State::Checking) {
            return;
        }
        self.save(volume);
        self.paused = self.state;
        self.state = State::Paused;
        self.link = None;
        self.wait = None;
        self.rate.clear();
    }

    pub fn resume(&mut self, volume: &mut dyn Volume, now: u64) {
        if self.state != State::Paused {
            return;
        }
        match self.paused {
            State::Checking => self.state = State::Checking,
            State::Loading => self.begin(volume, now),
            _ => self.ask(now),
        }
    }

    /// After a failure: ask again and go on with what is there.
    pub fn retry(&mut self, now: u64) {
        if matches!(self.state, State::Failed(_)) {
            self.auto = true;
            self.restarts = 0;
            self.ask(now);
        }
    }

    /// Stops and removes the partial file.
    pub fn cancel(&mut self, volume: &mut dyn Volume) {
        if self.state == State::Done {
            self.state = State::Idle;
        }
        if self.state == State::Idle {
            return;
        }
        self.discard(volume);
        self.state = State::Idle;
        self.link = None;
        self.wait = None;
    }

    /// Everything of the partial file, the record included.
    fn discard(&mut self, volume: &mut dyn Volume) {
        let checking = self.check.take().map(|c| c.partial.write);
        let open = self.partial.take().map(|p| p.write);
        // Also one left from before.
        let left = self.left(volume);
        for id in [checking, open, left].into_iter().flatten() {
            volume.abort(id);
        }
        let _ = volume.remove(&self.record_path(), false);
        self.record = None;
        self.recorded = 0;
    }
}

/// Whether the same job could succeed later: the network, the server, a login,
/// room or a file in the way. Not an address, a file that is not the wanted
/// one, or another writer of the target.
fn mendable(reason: Reason) -> bool {
    use net_http::Error as Http;
    !matches!(
        reason,
        Reason::NotGguf
            | Reason::Conflict
            | Reason::Busy
            | Reason::Http(Http::Digest | Http::BadUrl | Http::BadRequest)
    )
}

/// The part of `piece`, at `at` in the file, that is among the first bytes.
fn keep_start(start: &mut [u8; 8], at: u64, piece: &[u8]) {
    if let Some(room) = usize::try_from(at).ok().and_then(|at| start.get_mut(at..)) {
        let n = room.len().min(piece.len());
        room[..n].copy_from_slice(&piece[..n]);
    }
}

fn request(url: &Url, token: Option<&str>) -> Result<Request, net_http::Error> {
    let mut request = Request::get(url.clone());
    if let Some(token) = token {
        request.secret("Authorization", &format!("Bearer {token}"))?;
    }
    Ok(request)
}

#[cfg(test)]
mod tests;
