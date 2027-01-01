//! The phone's end of the network: one page, and requests for the chat.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use file_share::{Volume, WriteId};
use smoltcp::iface::SocketHandle;
use smoltcp::socket::tcp;
use smoltcp::time::Duration;
use smoltcp::wire::Ipv4Address;

use crate::exchange::{FileBody, Job, Next, Response, Sink};
use crate::http::{self, number, Chunked, Head};
use crate::net::{Net, Role};
use crate::{api, context, dav, v1, Context};

pub use crate::net::{Link, HOST_IP, PHONE_IP};

const CONNECTIONS: usize = 10;
/// More of them over Wi-Fi, while something is served there.
const AIR_CONNECTIONS: usize = 4;
/// The most a change of the settings takes.
const SETTINGS_BODY: u64 = 4096;
/// Files on their way at one time. The other connections are for the chat.
const TRANSFERS: usize = 4;
/// A connection moves at most this in one poll, each way: what bounds the time
/// of a poll while files move.
const RECEIVE: usize = 32 * 1024;
const SEND: usize = 32 * 1024;
/// The longest without a byte of progress; and for a head to be whole.
const SLOW_MS: u64 = 10_000;
/// The most time the body of an API request may take.
const API_BODY_MS: u64 = 60_000;
/// Download tickets kept, and how long one lasts after its last use.
const TICKETS: usize = 16;
const TICKET_MS: u64 = 60 * 60 * 1000;
/// How long a page waits for news before it asks again.
const WAIT_MS: u64 = 20_000;
/// Wrong codes in a row, and the pause after them.
const WRONG_CODES: u32 = 5;
const PAUSE_MS: u64 = 60_000;
/// The longest between two pieces of a picture or sound; then it is dropped.
const UPLOAD_MS: u64 = 60_000;

const PAGE: &str = include_str!("page.html");
/// Where the page is told that it is for the settings only.
const PAGE_ROOT: &str = "<html lang=\"en\">";

/// Which connection an [`Ask`] came from. It is good for one answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    slot: usize,
    serial: u32,
}

/// What a page asks of the chat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ask {
    Send(String, Option<Media>),
    New,
    Models,
    Model(String),
    Chats,
    Open(u32),
    /// A new name for a saved chat; empty: its own title again.
    Rename(u32, String),
    /// A saved chat as text, to be answered with [`Server::answer_text_file`].
    Export(u32),
    /// Say the last reply, and the sound of it: a WAV file.
    Speak,
    Said,
    Disk(Disk),
    /// How the download is; or what to do with it.
    Download(Option<Order>),
    /// The time of day: seconds since 1970.
    Time(u64),
    /// The phone's settings as JSON; or first these changes, lines of
    /// `id=value`. The only one that also comes over Wi-Fi.
    Settings(Option<String>),
    /// Restart the phone. Its person has confirmed it.
    Reboot,
}

/// What to do with a download, in the words of `net_fetch::Fetcher::command`.
/// It may hold a person's token, so it does not show itself.
#[derive(Clone, PartialEq, Eq)]
pub struct Order(pub String);

impl core::fmt::Debug for Order {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Order(…)")
    }
}

/// What a person asks about the USB disk. All but `State` change who has it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disk {
    State,
    /// To the computer.
    Give,
    /// Back to the phone, between two commands of the computer.
    Take,
    /// Back at once, also in the middle of a command.
    Force,
    /// Use a disk that failed its check, to read what can be read.
    Accept,
    /// A disk that failed its check to the computer, to be repaired there.
    Repair,
    /// Empty it.
    Reformat,
}

impl Disk {
    fn named(word: &str) -> Option<Self> {
        Some(match word {
            "give" => Self::Give,
            "take" => Self::Take,
            "force" => Self::Force,
            "accept" => Self::Accept,
            "repair" => Self::Repair,
            "reformat" => Self::Reformat,
            _ => return None,
        })
    }
}

/// Pixels as red, green and blue bytes, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// What goes with a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Media {
    Picture(Picture),
    /// 16 kHz mono.
    Sound(Vec<i16>),
}

/// The longest sound: a minute.
pub const MAX_SAMPLES: usize = 60 * 16_000;

/// What a page is sending in pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Picture { width: usize, height: usize },
    Sound { samples: usize },
}

impl Kind {
    /// Bytes of all of it. `None`: too much, or nothing.
    fn len(self) -> Option<usize> {
        let (count, max, size) = match self {
            Self::Picture { width, height } => (width.checked_mul(height)?, MAX_PIXELS, 3),
            Self::Sound { samples } => (samples, MAX_SAMPLES, 2),
        };
        (1..=max).contains(&count).then(|| count * size)
    }
}

/// The largest picture; a page makes larger ones smaller.
pub const MAX_PIXELS: usize = 2 * 1024 * 1024;

/// Where the body of a request goes.
enum Taker {
    /// Kept whole, for the chat.
    Chat(Vec<u8>),
    /// Kept whole, for the API.
    Api(v1::Call),
    /// To a file module, piece by piece.
    Files(Box<dyn Sink>),
}

/// Where a body ends.
enum Framing {
    Length(u64),
    Chunked(Chunked),
}

impl Framing {
    fn done(&self) -> bool {
        match self {
            Self::Length(left) => *left == 0,
            Self::Chunked(c) => c.done(),
        }
    }
}

struct Incoming {
    head: Head,
    framing: Framing,
    into: Taker,
    begun: u64,
}

enum State {
    /// The head is still coming.
    Head(Vec<u8>),
    /// A request about files, until a poll brings the volume.
    Held(Box<Head>),
    Body(Box<Incoming>),
    /// The chat has it.
    Asked,
    /// An API request for [`Server::serve_api`].
    Call(v1::Call),
    /// The model's answer to one, as it comes.
    Answer(v1::Stream),
    /// For the chat to be other than `version`; the page has `have` lines,
    /// whose hash is `keep`.
    Waiting {
        version: u64,
        have: usize,
        keep: u64,
        until: u64,
    },
    Writing {
        out: Vec<u8>,
        at: usize,
        file: Option<FileBody>,
        /// Makes more of the answer when `out` has gone.
        job: Option<Box<dyn Job>>,
        /// Whether a byte of it has been sent.
        begun: bool,
    },
}

/// What a poll may do with files.
enum Access<'a> {
    /// Nothing now; they wait.
    Later,
    /// There is no storage.
    Gone,
    Volume(&'a mut dyn Volume),
}

struct Connection {
    /// It is one of the Wi-Fi network, for the settings alone.
    air: bool,
    socket: SocketHandle,
    serial: u32,
    /// When the state began, or a byte last moved.
    since: u64,
    /// Bytes that waited to be sent at the last poll.
    queued: usize,
    /// The request is `HEAD`: its answer has no body.
    head_only: bool,
    state: State,
}

impl Connection {
    fn new(air: bool, socket: SocketHandle, serial: u32) -> Self {
        Connection {
            air,
            socket,
            serial,
            since: 0,
            queued: 0,
            head_only: false,
            state: State::Head(Vec::new()),
        }
    }
}

/// The right to read one file without the code in a header, which a browser's
/// own download cannot send.
struct Pass {
    token: u64,
    path: String,
    until: u64,
}

/// Codes that were not right.
#[derive(Default)]
struct Guesses {
    wrong: u32,
    paused_until: u64,
}

impl Guesses {
    fn wrong(&mut self, now_ms: u64) {
        self.wrong += 1;
        if self.wrong >= WRONG_CODES {
            self.wrong = 0;
            self.paused_until = now_ms + PAUSE_MS;
        }
    }
}

/// What is served over Wi-Fi: the settings page, the API or both. The page's
/// code is its own: one that was read from the air opens nothing on the cable,
/// and guesses there stop nobody here.
struct Air {
    /// None: the page is not served.
    code: Option<String>,
    guesses: Guesses,
    /// Of the API's key. They slow down only who has it wrong.
    key_guesses: Guesses,
    /// [`Net::epoch`] of its sockets.
    epoch: u32,
}

#[allow(missing_debug_implementations)]
pub struct Server<L: Link> {
    net: Net<L>,
    /// [`Net::epoch`] of the listening sockets.
    epoch: u32,
    connections: Vec<Connection>,
    asks: Vec<(Ticket, Ask)>,
    stop: bool,
    health: String,
    /// Complete when it has all its bytes; with when its last piece came.
    upload: Option<(Kind, Vec<u8>, u64)>,
    /// The panel of [`Self::serve_context`]; none until a host serves it.
    context: Option<String>,
    /// Changes of the context the host has not taken yet.
    changes: Vec<(Ticket, String)>,
    code: String,
    seed: u64,
    passes: Vec<Pass>,
    passed: u64,
    /// Writes of uploads that were cut off and cannot go on.
    orphans: Vec<WriteId>,
    /// What WebDAV keeps between requests: the locks.
    dav: dav::State,
    /// Jobs whose connection ended, to be taken back with the volume.
    abandoned: Vec<Box<dyn Job>>,
    /// A file's bytes on their way to a socket.
    piece: Vec<u8>,
    /// The connection that the next poll serves first.
    first: usize,
    guesses: Guesses,
    air: Option<Air>,
    /// Connections made for the air so far, so that none has an old serial.
    air_made: u32,
    /// The one address that is answered; none: everyone who gets here.
    only: Option<Ipv4Address>,
    /// Everyone is answered, on any network.
    for_all: bool,
    served: u64,
    gate: v1::Gate,
    /// The API over Wi-Fi: its own switch and its own key.
    air_gate: v1::Gate,
}

impl<L: Link> Server<L> {
    /// `code` is what the page must know; `seed` should differ each boot.
    pub fn new(link: L, code: String, seed: u64) -> Self {
        Self::with_role(link, code, seed, Role::Standalone)
    }

    /// [`Self::new`] for another part on the network than the standalone one.
    pub fn with_role(link: L, code: String, seed: u64, role: Role) -> Self {
        let mut net = Net::new(link, seed, role);
        let connections = (0..CONNECTIONS)
            .map(|_| Connection::new(false, net.add_tcp(listener(RECEIVE, SEND)), 0))
            .collect();
        Server {
            epoch: net.epoch(),
            net,
            connections,
            asks: Vec::new(),
            stop: false,
            health: String::from("{}"),
            upload: None,
            context: None,
            changes: Vec::new(),
            code,
            seed,
            passes: Vec::new(),
            passed: 0,
            orphans: Vec::new(),
            dav: dav::State::new(seed),
            abandoned: Vec::new(),
            piece: vec![0; 16 * 1024],
            first: 0,
            guesses: Guesses::default(),
            air: None,
            air_made: 0,
            only: None,
            for_all: false,
            served: 0,
            gate: v1::Gate::default(),
            air_gate: v1::Gate::default(),
        }
    }

    pub fn link(&mut self) -> &mut L {
        self.net.link()
    }

    /// On a network that is not the phone's own (client or static role) only
    /// its gateway is answered: with a shared cable that is the computer at
    /// the other end. This answers everyone there. The page is not encrypted.
    pub fn answer_all(&mut self) {
        self.for_all = true;
    }

    /// Serve the settings page to the Wi-Fi network that the phone has joined;
    /// `None`: no more. The page is not encrypted there. False: there is no
    /// Wi-Fi.
    pub fn serve_air(&mut self, code: Option<String>) -> bool {
        self.end(true, false);
        self.open_air(code, self.air_gate.allowed())
    }

    /// Serve the API to that network, or no more. It lets in who has the key
    /// for Wi-Fi, which is made on the page over the cable. False: there is no
    /// Wi-Fi.
    pub fn turn_air_api(&mut self, on: bool) -> bool {
        if on == self.air_gate.allowed() {
            return true;
        }
        self.end(true, true);
        let code = self.air.as_mut().and_then(|a| a.code.take());
        let done = self.open_air(code, on);
        self.air_gate.turn(on && done);
        done
    }

    /// Has connections for what is to be served over Wi-Fi, and else none.
    fn open_air(&mut self, code: Option<String>, api: bool) -> bool {
        let wanted = code.is_some() || api;
        if let (Some(air), true) = (&mut self.air, wanted) {
            air.code = code;
            air.guesses = Guesses::default();
            return true;
        }
        for slot in CONNECTIONS..self.connections.len() {
            self.drop_state(slot);
        }
        let old: Vec<_> = self.connections.drain(CONNECTIONS..).collect();
        let Some(wifi) = self.net.wifi_mut() else {
            return false;
        };
        // Who is connected is told, and does not wait for an answer.
        for c in &old {
            wifi.tcp(false, c.socket).abort();
        }
        wifi.flush();
        old.iter().for_each(|c| wifi.remove_tcp(c.socket));
        self.air = wanted.then(|| Air {
            code,
            guesses: Guesses::default(),
            key_guesses: Guesses::default(),
            epoch: wifi.epoch(),
        });
        if wanted {
            for _ in 0..AIR_CONNECTIONS {
                // Far apart: each use of a connection counts one on.
                self.air_made = self.air_made.wrapping_add(1 << 16);
                let socket = wifi.add_tcp(air_listener());
                let new = Connection::new(true, socket, self.air_made);
                self.connections.push(new);
            }
        }
        self.first = 0;
        true
    }

    /// Allow the API. It still lets nobody in until a person has made a key
    /// on the page. `random` makes it, so it must be a real source.
    pub fn allow_api(&mut self, random: v1::Random) {
        self.offer_api(random);
        self.gate.turn(true);
    }

    /// The API can be switched on later, with [`Self::turn_api`].
    pub fn offer_api(&mut self, random: v1::Random) {
        self.gate.offer(random);
        self.air_gate.offer(random);
    }

    /// Switches the API over the cable on or off. Off cuts off who uses it; the key stays for
    /// the next time.
    pub fn turn_api(&mut self, on: bool) {
        if on != self.gate.allowed() {
            self.gate.turn(on);
            if !on {
                self.end(false, true);
            }
        }
    }

    /// Lets in who has the key with this SHA-256: one made on the page before
    /// the phone was started again.
    pub fn keep_api_key(&mut self, sha256: [u8; 32]) {
        self.gate.keep(sha256);
    }

    /// The same for the key for Wi-Fi.
    pub fn keep_air_api_key(&mut self, sha256: [u8; 32]) {
        self.air_gate.keep(sha256);
    }

    pub fn has_air_api_key(&self) -> bool {
        self.air_gate.has_key()
    }

    /// Give the model its API requests and take what it has made. Cheap when
    /// there are none. True: there is something to send.
    pub fn serve_api(&mut self, model: &mut dyn v1::Model, now_ms: u64) -> bool {
        // Also when it is off: that ended some.
        self.gate.gone.drain(..).for_each(|id| model.cancel(id));
        let mut more = false;
        for slot in 0..self.connections.len() {
            if matches!(self.connections[slot].state, State::Call(_)) {
                self.call(slot, model, now_ms);
            }
            let c = &mut self.connections[slot];
            let State::Answer(answer) = &mut c.state else {
                continue;
            };
            if answer.at < answer.out.len() || answer.ended {
                more = true;
                continue;
            }
            match model.take(answer.id) {
                Some(part) => {
                    // The wait for the model is not the client's slowness.
                    if !part.body.is_empty() || part.head.is_some() {
                        self.served += u64::from(part.head.is_some());
                        answer.fill(part);
                        c.since = now_ms;
                        more = true;
                    } else {
                        answer.ended = part.end;
                    }
                }
                None => {
                    self.net.tcp(c.air, c.socket).abort();
                }
            }
        }
        more
    }

    fn call(&mut self, slot: usize, model: &mut dyn v1::Model, now_ms: u64) {
        let c = &mut self.connections[slot];
        let State::Call(call) = core::mem::replace(&mut c.state, State::Head(Vec::new())) else {
            return;
        };
        c.since = now_ms;
        let out = match call.route {
            v1::Route::Chat | v1::Route::Completions => match model.post(&call.route, &call.body) {
                Ok(id) => {
                    c.state = State::Answer(v1::Stream::new(id));
                    return;
                }
                Err(error) => v1::refused(error),
            },
            route => match model.get(&route) {
                Ok(body) => v1::json(200, &body, None),
                Err(error) => v1::refused(error),
            },
        };
        self.write(slot, out, now_ms);
    }

    /// End what goes on over Wi-Fi (`air`) or the cable: all that the API's key
    /// let in (`api`), or all the rest.
    fn end(&mut self, air: bool, api: bool) {
        for c in self.connections.iter().filter(|c| c.air == air) {
            let theirs = match &c.state {
                State::Call(_) | State::Answer(_) => true,
                State::Body(b) => matches!(b.into, Taker::Api(_)),
                _ => false,
            };
            if theirs == api {
                self.net.tcp(c.air, c.socket).abort();
            }
        }
    }

    /// The network under the page: addresses, names and connections out.
    pub fn net(&mut self) -> &mut Net<L> {
        &mut self.net
    }

    /// Requests answered so far.
    pub fn served(&self) -> u64 {
        self.served
    }

    /// Move frames and requests on. Never waits. Requests about files wait for
    /// [`Self::poll_files`]: for where the volume cannot be had, as in the
    /// middle of an engine step.
    pub fn poll(&mut self, now_ms: u64) {
        self.step(now_ms, &mut Access::Later);
    }

    /// [`Self::poll`] that also moves files. `None`: there is no storage, and
    /// requests about files are told so.
    ///
    /// The volume is lent for one poll and not kept, because its owner must be
    /// able to give the disk to the computer between any two.
    pub fn poll_files(&mut self, now_ms: u64, volume: Option<&mut dyn Volume>) {
        let mut access = match volume {
            Some(v) => Access::Volume(v),
            None => Access::Gone,
        };
        self.step(now_ms, &mut access);
    }

    /// Whether a file is on its way: the caller may then poll more often.
    pub fn transferring(&self) -> bool {
        self.transfers() > 0
    }

    fn transfers(&self) -> usize {
        let moves = |c: &&Connection| match &c.state {
            State::Body(b) => matches!(&b.into, Taker::Files(s) if s.transfer()),
            State::Writing { file, job, .. } => {
                file.is_some() || job.as_ref().is_some_and(|j| j.transfer())
            }
            _ => false,
        };
        self.connections.iter().filter(moves).count()
    }

    fn step(&mut self, now_ms: u64, access: &mut Access<'_>) {
        self.net.poll(now_ms);
        self.only = match self.net.role() {
            Role::Standalone => None,
            _ if self.for_all => None,
            // `static` without a gateway is a cable with one computer on it.
            Role::Static { gateway: None, .. } => None,
            // A lease without a router names nobody: nobody is answered.
            _ => self.net.gateway().or(Some(Ipv4Address::UNSPECIFIED)),
        };
        // Connections to an address that is no longer the phone's are over.
        if self.epoch != self.net.epoch() {
            self.epoch = self.net.epoch();
            for c in self.connections.iter_mut().filter(|c| !c.air) {
                c.socket = self.net.replace_tcp(c.socket, listener(RECEIVE, SEND));
            }
        }
        if let (Some(air), Some(wifi)) = (&mut self.air, self.net.wifi_mut()) {
            if air.epoch != wifi.epoch() {
                air.epoch = wifi.epoch();
                for c in self.connections.iter_mut().filter(|c| c.air) {
                    c.socket = wifi.replace_tcp(c.socket, air_listener());
                }
            }
        }
        self.dav.clock(now_ms);
        // A page that was lost must not leave its pieces in the heap.
        self.upload
            .take_if(|(_, _, at)| now_ms.saturating_sub(*at) > UPLOAD_MS);
        match access {
            Access::Volume(v) => {
                self.orphans.drain(..).for_each(|id| v.abort(id));
                // A lock does not outlive the volume it was on.
                if api::away(*v).is_some() {
                    self.dav.forget();
                } else {
                    let v = &mut **v;
                    self.dav.disk_away(v);
                    self.abandoned.retain_mut(|j| !j.abandon(v));
                }
            }
            // With the volume went its writes; the numbers may come again.
            Access::Gone => {
                self.orphans.clear();
                self.abandoned.clear();
                self.dav.forget();
            }
            Access::Later => {}
        }
        let count = self.connections.len();
        for n in 0..count {
            self.connection((self.first + n) % count, now_ms, access);
        }
        // Each is first in turn: the first gets the volume's time first.
        self.first = (self.first + 1) % count;
        self.net.flush();
    }

    /// The page asked to stop the reply; also seen in the middle of a step.
    pub fn stop_asked(&self) -> bool {
        self.stop
    }

    /// What `GET /api/health` answers: numbers about the phone, as JSON.
    pub fn set_health(&mut self, json: String) {
        self.health = json;
    }

    /// Publishes the context panel in `/api/health` and gives the host the
    /// changes a page asked for. A host that never calls this has neither, and
    /// a change is answered with 501. Allocates.
    pub fn serve_context(&mut self, host: &mut dyn Context, now_ms: u64) {
        for (ticket, choice) in core::mem::take(&mut self.changes) {
            match host.change(&choice) {
                Ok(()) => {
                    let panel = host.status();
                    self.answer(ticket, 200, &format!("{{\"context\":{panel}}}"), now_ms);
                }
                Err(why) => self.answer(ticket, 409, &context::error(&why), now_ms),
            }
        }
        self.context = Some(host.status());
    }

    pub fn take_stop(&mut self) -> bool {
        core::mem::take(&mut self.stop)
    }

    /// The oldest request the chat has to answer.
    pub fn take(&mut self) -> Option<(Ticket, Ask)> {
        (!self.asks.is_empty()).then(|| self.asks.remove(0))
    }

    /// Answer `ticket` with JSON. Nothing happens if its page has gone.
    pub fn answer(&mut self, ticket: Ticket, status: u16, json: &str, now_ms: u64) {
        let known = self.connections.get(ticket.slot);
        if known.is_some_and(|c| c.serial == ticket.serial && matches!(c.state, State::Asked)) {
            let out = http::answer(status, "application/json", json.as_bytes());
            self.write(ticket.slot, out, now_ms);
        }
    }

    /// [`Self::answer`] with a sound.
    pub fn answer_wav(&mut self, ticket: Ticket, wav: &[u8], now_ms: u64) {
        let known = self.connections.get(ticket.slot);
        if known.is_some_and(|c| c.serial == ticket.serial && matches!(c.state, State::Asked)) {
            self.write(ticket.slot, http::answer(200, "audio/wav", wav), now_ms);
        }
    }

    /// [`Self::answer`] with a text file to be saved under `name`; `id` names it
    /// for a client that does not read `filename*`.
    pub fn answer_text_file(
        &mut self,
        ticket: Ticket,
        id: u32,
        name: &str,
        text: &[u8],
        now_ms: u64,
    ) {
        let known = self.connections.get(ticket.slot);
        if known.is_some_and(|c| c.serial == ticket.serial && matches!(c.state, State::Asked)) {
            let extra = format!(
                "Content-Security-Policy: sandbox\r\n\
                 Content-Disposition: attachment; filename=\"chat-{id}.txt\"; filename*=UTF-8''{}.txt\r\n",
                http::encode(name)
            );
            let mut out =
                http::response_head(200, "text/plain; charset=utf-8", text.len() as u64, &extra);
            out.extend_from_slice(text);
            self.write(ticket.slot, out, now_ms);
        }
    }

    /// Whether a page waits for news.
    pub fn waiting(&self) -> bool {
        let waits = |c: &Connection| matches!(c.state, State::Waiting { .. });
        self.connections.iter().any(waits)
    }

    /// The chat is at `version`: tell the pages that wait for another. `make`
    /// gives the JSON for a page that has so many lines with such a hash.
    pub fn news(&mut self, version: u64, now_ms: u64, mut make: impl FnMut(usize, u64) -> String) {
        for slot in 0..self.connections.len() {
            let State::Waiting {
                version: seen,
                have,
                keep,
                until,
            } = self.connections[slot].state
            else {
                continue;
            };
            if seen != version || now_ms >= until {
                let out = http::answer(200, "application/json", make(have, keep).as_bytes());
                self.write(slot, out, now_ms);
            }
        }
    }

    fn write(&mut self, slot: usize, response: impl Into<Response>, now_ms: u64) {
        self.served += 1;
        let mut response = response.into();
        let c = &mut self.connections[slot];
        if c.head_only {
            let end = response.bytes.windows(4).position(|w| w == b"\r\n\r\n");
            response.bytes.truncate(end.map_or(0, |e| e + 4));
            response.file = None;
        }
        c.state = State::Writing {
            out: response.bytes,
            at: 0,
            file: response.file,
            job: None,
            begun: false,
        };
        c.since = now_ms;
    }

    /// Let a job make the answer, from the next poll on.
    fn work(&mut self, slot: usize, job: Box<dyn Job>, now_ms: u64) {
        // A move shows only now whether it is a transfer. The job has not had
        // a step, so there is nothing to take back.
        if job.transfer() && self.transfers() >= TRANSFERS {
            return self.write(slot, too_many(), now_ms);
        }
        self.write(slot, Vec::new(), now_ms);
        if let State::Writing { job: empty, .. } = &mut self.connections[slot].state {
            *empty = Some(job);
        }
    }

    /// End what a connection was doing without an answer to it.
    fn drop_state(&mut self, slot: usize) {
        let state = &mut self.connections[slot].state;
        match core::mem::replace(state, State::Head(Vec::new())) {
            State::Body(b) => {
                if let Taker::Files(sink) = b.into {
                    self.orphans.extend(sink.unfinished());
                }
            }
            State::Writing { job, .. } => self.abandoned.extend(job),
            State::Answer(a) => self.gate.gone.push(a.id),
            _ => {}
        }
    }

    fn connection(&mut self, slot: usize, now_ms: u64, access: &mut Access<'_>) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        if !socket.is_open() {
            // Whoever had it is gone: an answer on the way finds a new serial.
            c.serial = c.serial.wrapping_add(1);
            c.since = now_ms;
            c.head_only = false;
            let _ = socket.listen(80);
            self.drop_state(slot);
            return;
        }
        // Not a closed connection, though nothing can be received yet.
        if matches!(socket.state(), tcp::State::Listen | tcp::State::SynReceived) {
            c.since = now_ms;
            return;
        }
        // On a network that is not the phone's own, the page is for the
        // computer at the other end of the cable alone.
        if let (Some(only), Some(from), false) = (self.only, socket.remote_endpoint(), c.air) {
            if from.addr != only.into() {
                socket.abort();
                return;
            }
        }
        if matches!(c.state, State::Head(_)) {
            self.head(slot, now_ms);
        }
        if matches!(self.connections[slot].state, State::Held(_)) {
            self.held(slot, now_ms, access);
        }
        if matches!(self.connections[slot].state, State::Body(_)) {
            self.body(slot, now_ms, access);
        }
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        let waits = matches!(
            c.state,
            State::Waiting { .. } | State::Asked | State::Call(_) | State::Answer(_)
        );
        if waits && !socket.may_recv() {
            // The page or the client left; a new connection must find room.
            socket.abort();
        }
        if matches!(c.state, State::Answer(_)) {
            self.stream(slot, now_ms);
        }
        if matches!(self.connections[slot].state, State::Writing { .. }) {
            self.send(slot, now_ms, access);
        }
    }

    /// Read the head, and not a byte of what follows it.
    fn head(&mut self, slot: usize, now_ms: u64) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        let State::Head(got) = &mut c.state else {
            return;
        };
        let mut parsed = Ok(None);
        while socket.can_recv() && matches!(parsed, Ok(None)) {
            let _ = socket.recv(|bytes| {
                let before = got.len();
                let take = bytes.len().min(http::MAX_HEAD + 4 - before);
                got.extend_from_slice(&bytes[..take]);
                parsed = http::parse_head(got);
                match &parsed {
                    Ok(Some((_, used))) => (used - before, ()),
                    _ => (take, ()),
                }
            });
        }
        match parsed {
            Ok(Some((head, _))) => self.request(slot, head, now_ms),
            Err(http::Refused(status)) => {
                let out = http::answer(status, "text/plain", b"refused");
                self.write(slot, out, now_ms);
            }
            // Slow, or closed in the middle.
            Ok(None) if now_ms.saturating_sub(c.since) > SLOW_MS || !socket.may_recv() => {
                socket.abort()
            }
            Ok(None) => {}
        }
    }

    /// For the page: which keys there are, and where they are for.
    fn keys(&self) -> String {
        let (on, made) = (self.gate.allowed(), self.gate.has_key());
        let wifi = match self.net.wifi() {
            Some(wifi) => {
                let address = wifi.address().map(|a| format!("\"{a}\""));
                format!(
                    "{{\"allowed\":{},\"made\":{},\"address\":{}}}",
                    self.air_gate.allowed(),
                    self.air_gate.has_key(),
                    address.as_deref().unwrap_or("null")
                )
            }
            None => String::from("null"),
        };
        format!("{{\"allowed\":{on},\"made\":{made},\"wifi\":{wifi}}}")
    }

    /// Whether `host` names this server: the phone's address, with or without
    /// the port. Another name that a web page made to point here is refused.
    fn ours(&self, host: &str) -> bool {
        named(self.net.address(), host)
    }

    /// Whether the request may come in; then what it is.
    fn request(&mut self, slot: usize, r: Head, now_ms: u64) {
        self.connections[slot].head_only = r.method == "HEAD";
        if self.connections[slot].air {
            return self.request_air(slot, r, now_ms);
        }
        let done = |status| http::answer(status, "application/json", b"{}");
        if !self.ours(r.header("host").unwrap_or("")) {
            return self.write(slot, done(421), now_ms);
        }
        let get = matches!(r.method.as_str(), "GET" | "HEAD");
        if get && r.path == "/" {
            return self.write(
                slot,
                http::answer(200, "text/html", PAGE.as_bytes()),
                now_ms,
            );
        }
        // A browser says which page sends a request. A client that is no
        // browser says nothing, and needs the code or the key like any.
        let foreign = r
            .header("origin")
            .is_some_and(|o| !o.strip_prefix("http://").is_some_and(|h| self.ours(h)));
        if self.gate.allowed() && v1::owns(&r.path) {
            return self.request_api(slot, r, foreign, now_ms);
        }
        let dav = r.is_dav();
        if !dav && !r.path.starts_with("/api/") {
            return self.write(slot, done(404), now_ms);
        }
        if now_ms < self.guesses.paused_until {
            return self.write(slot, done(429), now_ms);
        }
        if r.changes() && foreign {
            return self.write(slot, done(403), now_ms);
        }
        if get && r.path == "/api/files/download" && self.passed_for(&r, now_ms) {
            return self.hold(slot, r, now_ms);
        }
        // A web page elsewhere can make a browser send a request here, but not
        // with this header.
        let denied = || {
            if dav {
                dav::reply(401, "text/plain", b"", false)
            } else {
                done(401)
            }
        };
        let right = r.header("x-code").map(|c| c == self.code).or_else(|| {
            let given = r.header("authorization").filter(|_| dav);
            given.map(|a| dav::password_is(a, &self.code))
        });
        match right {
            Some(true) => self.guesses.wrong = 0,
            Some(false) => {
                self.guesses.wrong(now_ms);
                return self.write(slot, denied(), now_ms);
            }
            None => return self.write(slot, denied(), now_ms),
        }
        if dav || api::owns(&r.path) {
            return self.hold(slot, r, now_ms);
        }
        if r.method == "HEAD" || r.method == "DELETE" || r.method == "PUT" {
            return self.write(slot, done(405), now_ms);
        }
        self.begin(slot, r, Taker::Chat(Vec::new()), now_ms);
    }

    /// The API over Wi-Fi. A wrong key is slowed down; the right one never is,
    /// so that nobody there can lock its owner out.
    fn request_air_api(&mut self, slot: usize, r: Head, now_ms: u64) {
        if r.method == "OPTIONS" {
            return self.write(slot, v1::preflight(), now_ms);
        }
        let key = r.header("authorization");
        let error = match self.air_gate.admit(&r.method, &r.path, key) {
            Ok(route) => return self.let_in(slot, r, route, now_ms),
            Err(error) => error,
        };
        let error = match &mut self.air {
            Some(air) if error == v1::ApiError::UNAUTHORIZED && key.is_some() => {
                if now_ms < air.key_guesses.paused_until {
                    v1::ApiError::WRONG_KEYS
                } else {
                    air.key_guesses.wrong(now_ms);
                    error
                }
            }
            _ => error,
        };
        self.write(slot, v1::refused(error), now_ms);
    }

    /// All that is answered over Wi-Fi: the API, the page in its settings form,
    /// and the settings to who has the code for them. Each only if it is on.
    fn request_air(&mut self, slot: usize, r: Head, now_ms: u64) {
        let done = |status| http::answer(status, "application/json", b"{}");
        let address = self.net.wifi().and_then(|w| w.address());
        let here = named(address, r.header("host").unwrap_or(""));
        if here && self.air_gate.allowed() && r.path.starts_with("/v1/") {
            return self.request_air_api(slot, r, now_ms);
        }
        let Some(air) = &mut self.air else {
            return self.write(slot, done(404), now_ms);
        };
        let foreign = r.header("origin").is_some_and(|o| {
            let host = o.strip_prefix("http://");
            !host.is_some_and(|h| named(address, h))
        });
        let out = match (r.method.as_str(), r.path.as_str()) {
            _ if !here => done(421),
            _ if air.code.is_none() => done(404),
            ("GET" | "HEAD", "/") => {
                let page = PAGE.replacen(PAGE_ROOT, "<html lang=\"en\" data-only=\"settings\">", 1);
                http::answer(200, "text/html", page.as_bytes())
            }
            ("GET" | "POST", "/api/settings") => {
                if now_ms < air.guesses.paused_until {
                    done(429)
                } else if foreign {
                    done(403)
                } else {
                    match r.header("x-code") {
                        Some(code) if Some(code) == air.code.as_deref() => {
                            air.guesses.wrong = 0;
                            if !r.chunked && r.length.unwrap_or(0) <= SETTINGS_BODY {
                                return self.begin(slot, r, Taker::Chat(Vec::new()), now_ms);
                            }
                            done(413)
                        }
                        Some(_) => {
                            air.guesses.wrong(now_ms);
                            done(401)
                        }
                        None => done(401),
                    }
                }
            }
            _ => done(404),
        };
        self.write(slot, out, now_ms);
    }

    /// The API has its own key and no pause: a key cannot be guessed.
    fn request_api(&mut self, slot: usize, r: Head, foreign: bool, now_ms: u64) {
        if r.method == "OPTIONS" {
            return self.write(slot, v1::preflight(), now_ms);
        }
        // Only what needs the key is for pages from elsewhere.
        if foreign && !r.path.starts_with("/v1/") {
            return self.write(slot, v1::refused(v1::ApiError::FORBIDDEN), now_ms);
        }
        let route = match self
            .gate
            .admit(&r.method, &r.path, r.header("authorization"))
        {
            Ok(route) => route,
            Err(error) => return self.write(slot, v1::refused(error), now_ms),
        };
        self.let_in(slot, r, route, now_ms);
    }

    /// An API request whose key was right.
    fn let_in(&mut self, slot: usize, r: Head, route: v1::Route, now_ms: u64) {
        if r.method != "POST" {
            let c = &mut self.connections[slot];
            c.since = now_ms;
            c.state = State::Call(v1::Call {
                route,
                body: Vec::new(),
            });
            return;
        }
        let mut body = Vec::new();
        let length = usize::try_from(r.length.unwrap_or(0)).unwrap_or(usize::MAX);
        if body.try_reserve_exact(length).is_err() {
            return self.write(slot, v1::refused(v1::ApiError::TOO_LARGE), now_ms);
        }
        self.begin(slot, r, Taker::Api(v1::Call { route, body }), now_ms);
    }

    fn hold(&mut self, slot: usize, r: Head, now_ms: u64) {
        let c = &mut self.connections[slot];
        c.since = now_ms;
        c.state = State::Held(Box::new(r));
    }

    /// Give a request about files to its module.
    fn held(&mut self, slot: usize, now_ms: u64, access: &mut Access<'_>) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        // A body may have ended the sending side already.
        if !socket.may_recv() && !socket.can_recv() && !socket.may_send() {
            return socket.abort();
        }
        let volume = match access {
            Access::Later => {
                c.since = now_ms;
                return;
            }
            Access::Gone => return self.write(slot, no_storage(), now_ms),
            Access::Volume(v) => &mut **v,
        };
        let State::Held(head) = core::mem::replace(&mut c.state, State::Head(Vec::new())) else {
            return;
        };
        let head = *head;
        if let Some(refused) = api::away(volume) {
            return self.write(slot, refused, now_ms);
        }
        // Before the module is asked: it may reserve room for what comes.
        let moves = matches!(head.method.as_str(), "PUT" | "COPY")
            || (head.method == "GET"
                && (head.path == "/api/files/download"
                    || (head.is_dav() && head.path.len() > "/dav/".len())));
        if moves && self.transfers() >= TRANSFERS {
            return self.write(slot, too_many(), now_ms);
        }
        if head.path == "/api/files/ticket" && head.method == "POST" {
            let out = self.ticket(&head, volume, now_ms);
            return self.write(slot, out, now_ms);
        }
        let next = match head.is_dav() {
            true => dav::serve(&head, volume, &mut self.dav),
            false => api::serve(&head, volume),
        };
        match next {
            Next::Reply(response) => self.write(slot, response, now_ms),
            Next::Body(sink) => self.begin(slot, head, Taker::Files(sink), now_ms),
            Next::Job(job) => self.work(slot, job, now_ms),
        }
    }

    /// Start to take the body.
    fn begin(&mut self, slot: usize, head: Head, into: Taker, now_ms: u64) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        if head.expects && !socket.can_recv() {
            // Nothing was sent yet, so there is room.
            let _ = socket.send_slice(b"HTTP/1.1 100 Continue\r\n\r\n");
        }
        let framing = match head.chunked {
            true => Framing::Chunked(Chunked::default()),
            false => Framing::Length(head.length.unwrap_or(0)),
        };
        c.since = now_ms;
        c.state = State::Body(Box::new(Incoming {
            head,
            framing,
            into,
            begun: now_ms,
        }));
    }

    /// Move what has come of a body to its taker; at its end, answer.
    fn body(&mut self, slot: usize, now_ms: u64, access: &mut Access<'_>) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        let State::Body(incoming) = &mut c.state else {
            return;
        };
        let Incoming {
            framing,
            into,
            begun,
            ..
        } = &mut **incoming;
        let late = matches!(into, Taker::Api(_)) && now_ms.saturating_sub(*begun) > API_BODY_MS;
        // The volume, if the body is for files.
        let mut volume = None;
        if matches!(into, Taker::Files(_)) {
            let refused = match access {
                // Nothing moves, and no time is judged: the next poll with
                // the volume finds out whether bytes came meanwhile.
                Access::Later => {
                    if !socket.may_recv() && !socket.can_recv() {
                        socket.abort();
                    }
                    return;
                }
                Access::Gone => Some(no_storage()),
                Access::Volume(v) => {
                    let v = &mut **v;
                    let refused = api::away(v);
                    volume = Some(v);
                    refused
                }
            };
            if let Some(refused) = refused {
                return self.refuse(slot, refused, now_ms);
            }
        }
        let mut budget = RECEIVE;
        let mut failed = None;
        while budget > 0 && !framing.done() && failed.is_none() && socket.can_recv() {
            let moved = socket.recv(|bytes| {
                let bytes = &bytes[..bytes.len().min(budget)];
                let (used, data) = match framing {
                    Framing::Length(left) => {
                        let n = usize::try_from(*left)
                            .unwrap_or(usize::MAX)
                            .min(bytes.len());
                        *left -= n as u64;
                        (n, &bytes[..n])
                    }
                    Framing::Chunked(chunked) => match chunked.step(bytes) {
                        Ok(step) => step,
                        Err(http::Refused(status)) => {
                            failed = Some(http::answer(status, "text/plain", b"refused").into());
                            (bytes.len(), &bytes[..0])
                        }
                    },
                };
                if !data.is_empty() {
                    let taken = match into {
                        Taker::Chat(whole) => {
                            // The head said how much, and no more than fits.
                            whole.extend_from_slice(data);
                            Ok(())
                        }
                        // Reserved when it began.
                        Taker::Api(call) => {
                            call.body.extend_from_slice(data);
                            Ok(())
                        }
                        Taker::Files(sink) => match volume.as_deref_mut() {
                            Some(v) => sink.data(v, data),
                            None => Err(no_storage()),
                        },
                    };
                    failed = failed.take().or(taken.err());
                }
                (used, used)
            });
            match moved {
                Ok(n) if n > 0 => {
                    budget -= n;
                    c.since = now_ms;
                }
                _ => break,
            }
        }
        if let Some(response) = failed {
            return self.refuse(slot, response, now_ms);
        }
        if !framing.done() {
            // Slow, or closed in the middle.
            let ended = !socket.may_recv() && !socket.can_recv();
            if ended || late || now_ms.saturating_sub(c.since) > SLOW_MS {
                socket.abort();
            }
            return;
        }
        let State::Body(incoming) = core::mem::replace(&mut c.state, State::Head(Vec::new()))
        else {
            return;
        };
        let Incoming { head, into, .. } = *incoming;
        match into {
            Taker::Chat(body) => self.chat(slot, head, body, now_ms),
            Taker::Api(call) => {
                let c = &mut self.connections[slot];
                c.since = now_ms;
                c.state = State::Call(call);
            }
            Taker::Files(mut sink) => match volume {
                Some(v) => match sink.finish(v, &mut self.dav) {
                    Next::Reply(response) => self.write(slot, response, now_ms),
                    Next::Job(job) => self.work(slot, job, now_ms),
                    Next::Body(_) => self.write(slot, no_storage(), now_ms),
                },
                None => self.write(slot, no_storage(), now_ms),
            },
        }
    }

    /// Answer in the middle of a body; the rest is thrown away.
    fn refuse(&mut self, slot: usize, response: Response, now_ms: u64) {
        self.drop_state(slot);
        self.write(slot, response, now_ms);
    }

    /// Send what the socket has room for; then close.
    fn send(&mut self, slot: usize, now_ms: u64, access: &mut Access<'_>) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        let State::Writing {
            out,
            at,
            file,
            job,
            begun,
        } = &mut c.state
        else {
            return;
        };
        // What still comes of a request that was answered early is thrown
        // away, or the sender could not get on and read the answer.
        if socket.can_recv() {
            let _ = socket.recv(|bytes| (bytes.len(), ()));
        }
        let mut judge = true;
        // The other side takes bytes: that is progress too.
        if socket.send_queue() < c.queued {
            c.since = now_ms;
        }
        let mut budget = SEND;
        if *at == out.len() {
            if let Some(work) = job {
                let refused = match access {
                    Access::Later => {
                        judge = false;
                        None
                    }
                    Access::Gone => Some(no_storage()),
                    Access::Volume(v) => api::away(*v),
                };
                match (refused, &mut *access) {
                    (Some(answer), _) => {
                        // Half an answer can only be cut.
                        if *begun {
                            return socket.abort();
                        }
                        self.abandoned.extend(job.take());
                        (*out, *at) = (answer.bytes, 0);
                    }
                    (None, Access::Volume(v)) => {
                        out.clear();
                        *at = 0;
                        if work.step(&mut **v, &mut self.dav, out) {
                            let done = job.take();
                            self.abandoned.extend(done.filter(|j| j.leftover()));
                        }
                        c.since = now_ms;
                    }
                    (None, _) => {}
                }
            }
        }
        if *at < out.len() {
            if let Ok(n) = socket.send_slice(&out[*at..]) {
                *at += n;
                *begun |= n > 0;
                budget -= n.min(budget);
                if n > 0 {
                    c.since = now_ms;
                }
            }
        }
        if *at == out.len() {
            if let Some(body) = file {
                match access {
                    // As for a body.
                    Access::Later => judge = false,
                    Access::Gone => return socket.abort(),
                    Access::Volume(v) => {
                        let v = &mut **v;
                        match pump(v, body, socket, &mut self.piece, budget) {
                            Ok(0) => {}
                            Ok(_) => c.since = now_ms,
                            // The length was told: a cut is the only way to say
                            // that the rest will not come.
                            Err(()) => return socket.abort(),
                        }
                        if body.at == body.end {
                            *file = None;
                        }
                    }
                }
            }
            if file.is_none() && job.is_none() {
                socket.close();
            }
        }
        c.queued = socket.send_queue();
        if judge && now_ms.saturating_sub(c.since) > SLOW_MS {
            socket.abort();
        }
    }

    /// Send what has come of an API answer. A client that stops taking it is
    /// cut off, which ends its job.
    fn stream(&mut self, slot: usize, now_ms: u64) {
        let c = &mut self.connections[slot];
        let socket = self.net.tcp(c.air, c.socket);
        let State::Answer(answer) = &mut c.state else {
            return;
        };
        if socket.can_recv() {
            let _ = socket.recv(|bytes| (bytes.len(), ()));
        }
        if socket.send_queue() < c.queued {
            c.since = now_ms;
        }
        if answer.at < answer.out.len() {
            if let Ok(n) = socket.send_slice(&answer.out[answer.at..]) {
                answer.at += n;
                if n > 0 {
                    c.since = now_ms;
                }
            }
        }
        let sent = answer.at == answer.out.len();
        c.queued = socket.send_queue();
        if sent && answer.ended {
            // What is queued goes out as any answer does.
            c.state = State::Writing {
                out: Vec::new(),
                at: 0,
                file: None,
                job: None,
                begun: true,
            };
        } else if sent && c.queued == 0 {
            c.since = now_ms;
        } else if now_ms.saturating_sub(c.since) > SLOW_MS {
            socket.abort();
        }
    }

    /// `POST /api/files/ticket`: a pass to download one file.
    fn ticket(&mut self, head: &Head, volume: &mut dyn Volume, now_ms: u64) -> Response {
        let path = match api::path_in(&head.query) {
            Ok(path) => path,
            Err(e) => return api::failed(e),
        };
        match volume.stat(&path) {
            Ok(e) if !e.directory => {}
            Ok(_) => return api::failed(file_share::FileError::WrongKind),
            Err(e) => return api::failed(e),
        }
        self.passed += 1;
        // Not a secret against a good attacker, like the code; only hard to
        // hit by chance.
        let mut x = self
            .seed
            .wrapping_add(self.passed.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ now_ms.rotate_left(32);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let token = x ^ (x >> 31);
        if self.passes.len() >= TICKETS {
            self.passes.remove(0);
        }
        self.passes.push(Pass {
            token,
            path,
            until: now_ms + TICKET_MS,
        });
        let body = format!("{{\"ticket\":\"{token:016x}\"}}");
        http::answer(200, "application/json", body.as_bytes()).into()
    }

    /// Whether a download carries a pass for its path.
    fn passed_for(&mut self, r: &Head, now_ms: u64) -> bool {
        let Ok(Some(ticket)) = http::parameter(&r.query, "ticket") else {
            return false;
        };
        let Ok(path) = api::path_in(&r.query) else {
            return false;
        };
        let pass = self
            .passes
            .iter_mut()
            .find(|p| format!("{:016x}", p.token) == ticket && p.path == path && now_ms < p.until);
        pass.map(|p| p.until = now_ms + TICKET_MS).is_some()
    }

    /// The bytes from `at` on of a picture of `w` by `h` or of `n` samples. The
    /// first piece replaces what there was.
    fn piece(&mut self, r: &Head, body: &[u8], now_ms: u64) -> u16 {
        let size = |name| number(&r.query, name).and_then(|v| usize::try_from(v).ok());
        let kind = match (r.path.as_str(), size("w"), size("h"), size("n")) {
            ("/api/picture", Some(width), Some(height), _) => Kind::Picture { width, height },
            ("/api/sound", _, _, Some(samples)) => Kind::Sound { samples },
            _ => return 400,
        };
        let Some(at) = size("at") else { return 400 };
        let Some(len) = kind.len() else { return 413 };
        if at == 0 {
            self.upload = None;
            let mut bytes = Vec::new();
            if bytes.try_reserve_exact(len).is_err() {
                return 413;
            }
            self.upload = Some((kind, bytes, now_ms));
        }
        match &mut self.upload {
            Some((k, bytes, last)) if (*k, bytes.len()) == (kind, at) && body.len() <= len - at => {
                *last = now_ms;
                bytes.extend_from_slice(body);
                200
            }
            _ => 409,
        }
    }

    /// What was sent, if all of it is there.
    fn whole(&mut self) -> Option<Media> {
        let (kind, bytes, _) = self.upload.take()?;
        if kind.len() != Some(bytes.len()) {
            return None;
        }
        Some(match kind {
            Kind::Picture { width, height } => Media::Picture(Picture {
                width,
                height,
                rgb: bytes,
            }),
            Kind::Sound { samples } => {
                let mut sound = Vec::new();
                sound.try_reserve_exact(samples).ok()?;
                let pairs = bytes.chunks_exact(2);
                sound.extend(pairs.map(|b| i16::from_le_bytes([b[0], b[1]])));
                Media::Sound(sound)
            }
        })
    }

    /// A request for the chat, with all of its body.
    fn chat(&mut self, slot: usize, r: Head, body: Vec<u8>, now_ms: u64) {
        let done = |status| http::answer(status, "application/json", b"{}");
        let post = r.method == "POST";
        if post && matches!(r.path.as_str(), "/api/picture" | "/api/sound") {
            let status = self.piece(&r, &body, now_ms);
            return self.write(slot, done(status), now_ms);
        }
        let text = String::from_utf8(body);
        let ask = match (post, r.path.as_str(), text) {
            (_, _, Err(_)) => return self.write(slot, done(400), now_ms),
            (false, "/api/key", _) => {
                let out = v1::own(200, &self.keys());
                return self.write(slot, out, now_ms);
            }
            (true, "/api/key", Ok(t)) => {
                let (what, air) = match t.strip_suffix(" wifi") {
                    Some(what) => (what, true),
                    None => (t.as_str(), false),
                };
                let gate = match air {
                    true => &mut self.air_gate,
                    false => &mut self.gate,
                };
                let made = match what {
                    // The one for Wi-Fi may be made before it is on there.
                    "new" if !air && !gate.allowed() => Err("The API is off."),
                    "new" => gate.make().map(Some),
                    "revoke" => {
                        gate.revoke();
                        Ok(None)
                    }
                    _ => return self.write(slot, done(400), now_ms),
                };
                let out = match made {
                    Ok(json) => {
                        // The key is gone: so is everything that it let in.
                        self.end(air, true);
                        v1::own(200, &json.unwrap_or_else(|| self.keys()))
                    }
                    Err(why) => v1::own(409, &format!("{{\"error\":\"{why}\"}}")),
                };
                return self.write(slot, out, now_ms);
            }
            (false, "/api/chat", _) => {
                let c = &mut self.connections[slot];
                c.since = now_ms;
                c.state = State::Waiting {
                    version: number(&r.query, "v").unwrap_or(u64::MAX),
                    have: number(&r.query, "n").unwrap_or(0) as usize,
                    keep: number(&r.query, "h").unwrap_or(0),
                    until: now_ms + WAIT_MS,
                };
                return;
            }
            (true, "/api/stop", _) => {
                self.stop = true;
                return self.write(slot, done(200), now_ms);
            }
            (true, "/api/send", Ok(t)) if !t.trim().is_empty() => {
                let media = match number(&r.query, "with") {
                    Some(1) => match self.whole() {
                        None => return self.write(slot, done(400), now_ms),
                        media => media,
                    },
                    _ => None,
                };
                Ask::Send(t, media)
            }
            (false, "/api/settings", _) => Ask::Settings(None),
            (true, "/api/settings", Ok(t)) => Ask::Settings(Some(t)),
            (true, "/api/reboot", _) => Ask::Reboot,
            (true, "/api/new", _) => Ask::New,
            (true, "/api/speak", _) => Ask::Speak,
            (false, "/api/said", _) => Ask::Said,
            (false, "/api/health", _) => {
                let body = context::in_health(&self.health, self.context.as_deref());
                let out = http::answer(200, "application/json", body.as_bytes());
                return self.write(slot, out, now_ms);
            }
            (true, "/api/context", Ok(t)) => {
                if self.context.is_none() {
                    let body = context::error("The context cannot be changed here.");
                    let out = http::answer(501, "application/json", body.as_bytes());
                    return self.write(slot, out, now_ms);
                }
                let c = &mut self.connections[slot];
                c.state = State::Asked;
                c.since = now_ms;
                let serial = c.serial;
                self.changes.push((Ticket { slot, serial }, t));
                return;
            }
            (false, "/api/network", _) => {
                let body = self.net.diagnostics().json();
                let out = http::answer(200, "application/json", body.as_bytes());
                return self.write(slot, out, now_ms);
            }
            (false, "/api/models", _) => Ask::Models,
            (true, "/api/model", Ok(t)) => Ask::Model(t),
            (false, "/api/chats", _) => Ask::Chats,
            (false, "/api/disk", _) => Ask::Disk(Disk::State),
            (true, "/api/disk", Ok(t)) => match Disk::named(&t) {
                Some(wish) => Ask::Disk(wish),
                None => return self.write(slot, done(400), now_ms),
            },
            (false, "/api/download", _) => Ask::Download(None),
            (true, "/api/download", Ok(t)) => Ask::Download(Some(Order(t))),
            (true, "/api/time", Ok(t)) => match t.trim().parse() {
                Ok(time) => Ask::Time(time),
                Err(_) => return self.write(slot, done(400), now_ms),
            },
            (true, "/api/open", Ok(t)) => match t.trim().parse() {
                Ok(id) => Ask::Open(id),
                Err(_) => return self.write(slot, done(400), now_ms),
            },
            (true, "/api/rename", Ok(t)) => match chat_id(&r.query) {
                Some(id) => Ask::Rename(id, t),
                None => return self.write(slot, done(400), now_ms),
            },
            (false, "/api/export", _) => match chat_id(&r.query) {
                Some(id) => Ask::Export(id),
                None => return self.write(slot, done(400), now_ms),
            },
            (true, "/api/send", _) => return self.write(slot, done(400), now_ms),
            _ => return self.write(slot, done(404), now_ms),
        };
        let c = &mut self.connections[slot];
        c.state = State::Asked;
        c.since = now_ms;
        let ticket = Ticket {
            slot,
            serial: c.serial,
        };
        self.asks.push((ticket, ask));
    }
}

/// Whether `host` is `address`, with or without the port.
fn named(address: Option<Ipv4Address>, host: &str) -> bool {
    let host = host.strip_suffix(":80").unwrap_or(host);
    address.is_some_and(|a| host == format!("{a}"))
}

fn air_listener() -> tcp::Socket<'static> {
    listener(4 * 1024, 16 * 1024)
}

/// The socket of one connection to the page.
fn listener(receive: usize, send: usize) -> tcp::Socket<'static> {
    let mut socket = tcp::Socket::new(
        tcp::SocketBuffer::new(vec![0; receive]),
        tcp::SocketBuffer::new(vec![0; send]),
    );
    // A computer that is gone frees its connections.
    socket.set_timeout(Some(Duration::from_secs(15)));
    socket.set_keep_alive(Some(Duration::from_secs(5)));
    socket.set_nagle_enabled(false);
    socket
}

fn chat_id(query: &str) -> Option<u32> {
    number(query, "id").and_then(|id| u32::try_from(id).ok())
}

fn too_many() -> Response {
    api::failure(503, "too_many", "Too many files are moving. Try again.")
}

fn no_storage() -> Response {
    api::failure(409, "no_storage", "There is no file storage now.")
}

/// Read what the socket has room for, at most `budget`, and send it. The bytes
/// moved; an error if the file cannot be read on as it was.
fn pump(
    volume: &mut dyn Volume,
    body: &mut FileBody,
    socket: &mut tcp::Socket<'_>,
    piece: &mut [u8],
    mut budget: usize,
) -> Result<usize, ()> {
    if api::away(volume).is_some() {
        return Err(());
    }
    let same = volume
        .stat(&body.path)
        .is_ok_and(|e| e.version == body.version);
    if !same {
        return Err(());
    }
    let mut moved = 0;
    while budget > 0 && body.at < body.end && socket.can_send() {
        let room = socket.send_capacity() - socket.send_queue();
        let left = usize::try_from(body.end - body.at).unwrap_or(usize::MAX);
        let n = piece.len().min(room).min(budget).min(left);
        if n == 0 {
            break;
        }
        let got = volume
            .read_at(&body.path, body.at, &mut piece[..n])
            .map_err(|_| ())?;
        if got == 0 || got > n {
            return Err(());
        }
        // There is room for all of it.
        if socket.send_slice(&piece[..got]) != Ok(got) {
            return Err(());
        }
        body.at += got as u64;
        budget -= got;
        moved += got;
    }
    Ok(moved)
}
