//! Carries a [`Download`] over a network: looks the name up, connects, does
//! TLS and moves the bytes. The download decides what is asked for; this only
//! opens the connection that [`Download::wants`] names.
//!
//! [`Carrier::turn`] is called from the main loop. It never waits, and moves at
//! most [`TURN_BYTES`] a call so that a model can write and the screen answer.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod manager;
mod wire;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::net::Ipv4Addr;
use core::task::Poll;

use file_share::Volume;
use net_download::{Download, Want};
use net_http::{Error, Scheme, TlsFault};
use net_tls::{Random, Received, Roots, TlsClient};

pub use manager::{address, sentence, Clock, Fetcher};
pub use wire::{Wire, WireState};

/// Bytes read from the network in one turn, about.
pub const TURN_BYTES: usize = 128 * 1024;
const PIECE: usize = 16 * 1024;

/// What TLS needs from outside.
pub struct Trust<'a> {
    pub roots: &'a Roots,
    /// Seconds since 1970; without it https is refused.
    pub unix_time: Option<u64>,
    pub random: &'a mut dyn Random,
}

enum Stage<C> {
    Name,
    /// The address being tried, and those after it.
    Connecting(C, vec::IntoIter<Ipv4Addr>),
    Open(C, Option<Box<TlsClient>>),
    /// Nothing more to do for this id: the download has been told.
    Over,
}

struct Job<C> {
    want: Want,
    stage: Stage<C>,
    /// The download knows that the connection is up.
    told: bool,
    /// Bytes from the network that TLS had no room for.
    held: Vec<u8>,
    /// Bytes from TLS that the network had no room for.
    unsent: Vec<u8>,
}

/// One connection at a time, for one download.
pub struct Carrier<W: Wire> {
    job: Option<Job<W::Conn>>,
    buffer: Vec<u8>,
}

impl fmt::Debug for Trust<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Trust(time {:?})", self.unix_time)
    }
}

impl<W: Wire> fmt::Debug for Carrier<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let want = self.job.as_ref().map(|job| &job.want);
        write!(f, "Carrier({want:?})")
    }
}

impl<W: Wire> Default for Carrier<W> {
    fn default() -> Self {
        Self {
            job: None,
            buffer: Vec::new(),
        }
    }
}

fn tls_error(why: net_tls::Error) -> Error {
    use net_tls::Error as Tls;
    Error::Tls(match why {
        Tls::NoTime => TlsFault::NoClock,
        Tls::Expired => TlsFault::Expired,
        Tls::NotYetValid => TlsFault::NotYetValid,
        Tls::UnknownIssuer => TlsFault::UnknownIssuer,
        Tls::WrongName => TlsFault::WrongName,
        Tls::Protocol | Tls::BadSignature | Tls::BadCertificate => TlsFault::Handshake,
        Tls::NoMemory => return Error::Memory,
        // The stream was cut or damaged on its way: another try may do.
        Tls::Truncated | Tls::BadRecord => return Error::Interrupted,
        _ => TlsFault::Other,
    })
}

/// What a step came to.
enum Step {
    /// Nothing more can move now.
    Idle,
    Moved(usize),
    /// The stream ended in order.
    End,
    Lost(Error),
}

impl<W: Wire> Carrier<W> {
    /// Moves the download on. Call it every turn of the main loop.
    pub fn turn(
        &mut self,
        wire: &mut W,
        trust: &mut Trust<'_>,
        download: &mut Download,
        store: &mut dyn Volume,
        now: u64,
    ) {
        download.tick(store, now);
        let mut left = TURN_BYTES;
        // Each round is one connection's step; a redirect goes on at once.
        for _ in 0..64 {
            let wanted = download.wants();
            if self.job.as_ref().map(|j| j.want.id) != wanted.as_ref().map(|w| w.id) {
                self.drop_job(wire);
                self.job = wanted.map(|want| Job {
                    want,
                    stage: Stage::Name,
                    told: false,
                    held: Vec::new(),
                    unsent: Vec::new(),
                });
            }
            let Some(job) = &mut self.job else {
                return;
            };
            let id = job.want.id;
            match job.step(wire, trust, download, store, &mut self.buffer, now) {
                Step::Idle => return,
                Step::Moved(n) => {
                    left = left.saturating_sub(n);
                    if left == 0 {
                        return;
                    }
                }
                Step::End => {
                    job.end(wire);
                    download.closed(store, id, now);
                }
                Step::Lost(error) => {
                    job.end(wire);
                    download.lost(store, id, error, now);
                }
            }
        }
    }

    /// Lets go of the connection, as when the network is switched off.
    pub fn drop_job(&mut self, wire: &mut W) {
        if let Some(mut job) = self.job.take() {
            job.end(wire);
        }
        self.buffer = Vec::new();
    }
}

impl<C: Copy> Job<C> {
    fn end<W: Wire<Conn = C>>(&mut self, wire: &mut W) {
        match core::mem::replace(&mut self.stage, Stage::Over) {
            Stage::Name => wire.cancel_resolve(&self.want.host),
            Stage::Connecting(conn, _) | Stage::Open(conn, _) => wire.abort(conn),
            Stage::Over => {}
        }
        (self.held, self.unsent) = (Vec::new(), Vec::new());
    }

    fn step<W: Wire<Conn = C>>(
        &mut self,
        wire: &mut W,
        trust: &mut Trust<'_>,
        download: &mut Download,
        store: &mut dyn Volume,
        buffer: &mut Vec<u8>,
        now: u64,
    ) -> Step {
        match &mut self.stage {
            Stage::Over => Step::Idle,
            Stage::Name => {
                let found = match self.want.host.parse::<Ipv4Addr>() {
                    Ok(ip) => vec![ip],
                    Err(_) => match wire.resolve(&self.want.host) {
                        Poll::Pending => return Step::Idle,
                        Poll::Ready(Err(why)) => return Step::Lost(why),
                        Poll::Ready(Ok(found)) => found,
                    },
                };
                self.next_address(wire, found.into_iter(), Error::Name)
            }
            Stage::Connecting(conn, rest) => match wire.state(*conn) {
                WireState::Connecting => Step::Idle,
                WireState::Failed(why) => {
                    wire.abort(*conn);
                    let rest = core::mem::take(rest);
                    self.next_address(wire, rest, why)
                }
                WireState::Open | WireState::PeerClosed => {
                    let conn = *conn;
                    let tls = match self.want.scheme {
                        Scheme::Http => None,
                        Scheme::Https => {
                            let made = TlsClient::new(
                                &self.want.host,
                                trust.roots,
                                trust.unix_time,
                                trust.random,
                            );
                            match made {
                                Ok(tls) => Some(Box::new(tls)),
                                Err(why) => return Step::Lost(tls_error(why)),
                            }
                        }
                    };
                    self.stage = Stage::Open(conn, tls);
                    Step::Moved(0)
                }
            },
            Stage::Open(conn, tls) => {
                let mut open = Open {
                    id: self.want.id,
                    conn: *conn,
                    tls: tls.as_deref_mut(),
                    told: &mut self.told,
                    held: &mut self.held,
                    unsent: &mut self.unsent,
                };
                if buffer.is_empty() {
                    if buffer.try_reserve_exact(PIECE).is_err() {
                        return Step::Lost(Error::Memory);
                    }
                    buffer.resize(PIECE, 0);
                }
                match open.pump(wire, download, store, buffer, now) {
                    Ok(step) => step,
                    Err(why) => Step::Lost(why),
                }
            }
        }
    }

    /// Tries addresses until one can be begun with; `why` if none is left.
    fn next_address<W: Wire<Conn = C>>(
        &mut self,
        wire: &mut W,
        mut rest: vec::IntoIter<Ipv4Addr>,
        mut why: Error,
    ) -> Step {
        while let Some(ip) = rest.next() {
            match wire.connect(ip, self.want.port) {
                Ok(conn) => {
                    self.stage = Stage::Connecting(conn, rest);
                    return Step::Idle;
                }
                Err(error) => why = error,
            }
        }
        self.stage = Stage::Over;
        Step::Lost(why)
    }
}

struct Open<'a, C> {
    id: u32,
    conn: C,
    tls: Option<&'a mut TlsClient>,
    told: &'a mut bool,
    held: &'a mut Vec<u8>,
    unsent: &'a mut Vec<u8>,
}

impl<C: Copy> Open<'_, C> {
    fn pump<W: Wire<Conn = C>>(
        &mut self,
        wire: &mut W,
        download: &mut Download,
        store: &mut dyn Volume,
        buffer: &mut [u8],
        now: u64,
    ) -> Result<Step, Error> {
        let up = self.tls.as_ref().is_none_or(|t| t.is_connected());
        if up && !*self.told {
            *self.told = true;
            if self.tls.is_some() {
                wire.verified(self.conn);
            }
            download.connected(self.id, now);
        }
        let out = self.send(wire, download, buffer, now)?;

        // What the state was before reading: bytes that came later are read in
        // the next step, never lost to an end seen too early.
        let state = wire.state(self.conn);
        let mut got = 0;
        if self.held.is_empty() {
            got = wire.receive(self.conn, buffer);
        }
        let Some(tls) = self.tls.as_deref_mut() else {
            if got > 0 {
                download.feed(store, self.id, &buffer[..got], now);
                wire.flush();
                return Ok(Step::Moved(got));
            }
            return Ok(ended(state, out)?.unwrap_or(Step::End));
        };

        let taken = if self.held.is_empty() {
            let taken = tls.feed_cipher(&buffer[..got]);
            if let Ok(taken) = taken {
                self.held.extend_from_slice(&buffer[taken..got]);
            }
            taken
        } else {
            let taken = tls.feed_cipher(self.held);
            if let Ok(taken) = taken {
                self.held.drain(..taken);
            }
            taken
        };
        let mut plain = 0;
        loop {
            match tls.receive_plain(buffer) {
                Ok(Received::Data(n)) => {
                    plain += n;
                    download.feed(store, self.id, &buffer[..n], now);
                }
                Ok(Received::Nothing) => break,
                Ok(Received::End) => return Ok(Step::End),
                Err(why) => {
                    // The alert that says why; the answer is not awaited.
                    let n = tls.take_cipher(buffer);
                    wire.send(self.conn, &buffer[..n]);
                    wire.flush();
                    return Err(tls_error(why));
                }
            }
        }
        let moved = got.max(plain).max(taken.unwrap_or(0));
        if moved > 0 || (tls.is_connected() && !*self.told) {
            wire.flush();
            return Ok(Step::Moved(moved));
        }
        match ended(state, out)? {
            Some(step) => Ok(step),
            None => {
                tls.transport_ended();
                Err(tls_error(tls.error().unwrap_or(net_tls::Error::Truncated)))
            }
        }
    }

    /// Gives the network what the download, or TLS for itself, has to send.
    fn send<W: Wire<Conn = C>>(
        &mut self,
        wire: &mut W,
        download: &mut Download,
        buffer: &mut [u8],
        now: u64,
    ) -> Result<bool, Error> {
        let mut any = false;
        if *self.told {
            let waiting = download.to_send(self.id);
            let n = match self.tls.as_deref_mut() {
                None => wire.send(self.conn, waiting),
                Some(_) if waiting.is_empty() => 0,
                Some(tls) => tls.send_plain(waiting).map_err(tls_error)?,
            };
            if n > 0 {
                any = true;
                download.sent(self.id, n, now);
            }
        }
        if let Some(tls) = self.tls.as_deref_mut() {
            any |= move_cipher(wire, self.conn, tls, self.unsent, buffer) > 0;
        }
        if any {
            wire.flush();
        }
        Ok(any)
    }
}

/// TLS bytes to the network, in order; what it does not take waits in `unsent`.
fn move_cipher<W: Wire>(
    wire: &mut W,
    conn: W::Conn,
    tls: &mut TlsClient,
    unsent: &mut Vec<u8>,
    buffer: &mut [u8],
) -> usize {
    let mut sent = 0;
    loop {
        if unsent.is_empty() {
            let n = tls.take_cipher(buffer);
            unsent.extend_from_slice(&buffer[..n]);
        }
        let n = wire.send(conn, unsent);
        if n == 0 {
            return sent;
        }
        unsent.drain(..n);
        sent += n;
    }
}

/// With nothing left to read: go on, wait, or `None` at the stream's end.
fn ended(state: WireState, moved: bool) -> Result<Option<Step>, Error> {
    match state {
        WireState::Failed(why) => Err(why),
        WireState::PeerClosed => Ok(None),
        _ if moved => Ok(Some(Step::Moved(0))),
        _ => Ok(Some(Step::Idle)),
    }
}
