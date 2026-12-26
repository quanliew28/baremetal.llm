//! Names to addresses: a few lookups at once, the servers in turn, and a small
//! cache.

use alloc::vec;
use alloc::vec::Vec;
use core::task::Poll;

use smoltcp::iface::{SocketHandle, SocketSet};
use smoltcp::socket::udp;
use smoltcp::wire::{IpAddress, Ipv4Address};

use super::dns::{self, Answer, DnsError};
use super::random::Random;

/// Lookups on their way or not yet asked about again.
pub const LOOKUPS: usize = 4;
/// Names remembered.
pub const CACHE: usize = 32;
/// How long one server is waited for, and how often one is asked in all.
pub const TRY_MS: u64 = 2000;
pub const TRIES: u32 = 4;
/// The longest an answer is remembered, and how long a "there is none" is.
pub const MAX_TTL_S: u32 = 3600;
pub const NEGATIVE_MS: u64 = 10_000;
/// How long a result waits to be asked about.
const KEEP_MS: u64 = 30_000;
/// Room for one datagram each way; a server without EDNS sends at most 512.
const DATAGRAM: usize = 1500;
const PORT: u16 = 53;

pub type Found = Result<Vec<Ipv4Address>, DnsError>;

struct Asking {
    socket: SocketHandle,
    id: u16,
    tries: u32,
    /// When the last question went; `None`: the next is due.
    sent_ms: Option<u64>,
    /// What the last server that answered had to say.
    failed: DnsError,
}

enum Progress {
    Asking(Asking),
    Done(Found, u64),
}

struct Lookup {
    /// As on the wire.
    name: Vec<u8>,
    progress: Progress,
}

struct Cached {
    name: Vec<u8>,
    found: Found,
    until_ms: u64,
}

pub(super) struct Resolver {
    lookups: Vec<Lookup>,
    cache: Vec<Cached>,
}

impl Resolver {
    pub fn new() -> Self {
        Resolver {
            lookups: Vec::new(),
            cache: Vec::new(),
        }
    }

    pub fn resolve(
        &mut self,
        name: &str,
        servers: &[Ipv4Address],
        sockets: &mut SocketSet<'static>,
        random: &mut Random,
        now_ms: u64,
    ) -> Poll<Found> {
        if let Ok(literal) = name.parse::<Ipv4Address>() {
            return Poll::Ready(Ok(vec![literal]));
        }
        let name = match dns::encode(name) {
            Ok(name) => name,
            Err(e) => return Poll::Ready(Err(e)),
        };
        if let Some(at) = self.lookups.iter().position(|l| l.name == name) {
            if matches!(self.lookups[at].progress, Progress::Asking(_)) {
                return Poll::Pending;
            }
            if let Progress::Done(found, _) = self.lookups.remove(at).progress {
                return Poll::Ready(found);
            }
        }
        let cached = |c: &&Cached| c.name == name && now_ms < c.until_ms;
        if let Some(hit) = self.cache.iter().find(cached) {
            return Poll::Ready(hit.found.clone());
        }
        if servers.is_empty() {
            return Poll::Ready(Err(DnsError::NoServer));
        }
        // A result that nobody has come for gives way.
        if self.lookups.len() >= LOOKUPS {
            let done = |l: &Lookup| matches!(l.progress, Progress::Done(..));
            if let Some(at) = self.lookups.iter().position(done) {
                self.lookups.remove(at);
            }
        }
        if self.lookups.len() >= LOOKUPS {
            return Poll::Ready(Err(DnsError::Busy));
        }
        let Some(socket) = self.open(sockets, random) else {
            return Poll::Ready(Err(DnsError::Busy));
        };
        let progress = Progress::Asking(Asking {
            socket,
            id: random.next() as u16,
            tries: 0,
            sent_ms: None,
            failed: DnsError::TimedOut,
        });
        self.lookups.push(Lookup { name, progress });
        Poll::Pending
    }

    /// A socket for one lookup, on a port of its own.
    fn open(&self, sockets: &mut SocketSet<'static>, random: &mut Random) -> Option<SocketHandle> {
        let buffer = || {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(DATAGRAM).ok()?;
            bytes.resize(DATAGRAM, 0);
            let packets = vec![udp::PacketMetadata::EMPTY; 2];
            Some(udp::PacketBuffer::new(packets, bytes))
        };
        let mut socket = udp::Socket::new(buffer()?, buffer()?);
        let mut port = random.port();
        // Two lookups on one port would take each other's answers.
        while self.lookups.iter().any(|l| match &l.progress {
            Progress::Asking(a) => sockets.get::<udp::Socket<'_>>(a.socket).endpoint().port == port,
            Progress::Done(..) => false,
        }) {
            port = random.port();
        }
        socket.bind(port).ok()?;
        Some(sockets.add(socket))
    }

    pub fn cancel(&mut self, name: &str, sockets: &mut SocketSet<'static>) {
        let Ok(name) = dns::encode(name) else { return };
        if let Some(at) = self.lookups.iter().position(|l| l.name == name) {
            if let Progress::Asking(a) = self.lookups.remove(at).progress {
                sockets.remove(a.socket);
            }
        }
    }

    /// Forget every lookup and every answer.
    pub fn clear(&mut self, sockets: &mut SocketSet<'static>) {
        for lookup in self.lookups.drain(..) {
            if let Progress::Asking(a) = lookup.progress {
                sockets.remove(a.socket);
            }
        }
        self.cache.clear();
    }

    pub fn poll(&mut self, servers: &[Ipv4Address], sockets: &mut SocketSet<'static>, now_ms: u64) {
        self.cache.retain(|c| now_ms < c.until_ms);
        self.lookups.retain(
            |l| !matches!(l.progress, Progress::Done(_, at) if now_ms.saturating_sub(at) > KEEP_MS),
        );
        for at in 0..self.lookups.len() {
            let lookup = &mut self.lookups[at];
            let Progress::Asking(asking) = &mut lookup.progress else {
                continue;
            };
            let socket = sockets.get_mut::<udp::Socket<'_>>(asking.socket);
            let Some((found, ttl_ms)) = step(asking, &lookup.name, socket, servers, now_ms) else {
                continue;
            };
            sockets.remove(asking.socket);
            let name = lookup.name.clone();
            lookup.progress = Progress::Done(found.clone(), now_ms);
            self.remember(name, found, now_ms.saturating_add(ttl_ms), now_ms);
        }
    }

    fn remember(&mut self, name: Vec<u8>, found: Found, until_ms: u64, now_ms: u64) {
        if until_ms <= now_ms {
            return;
        }
        self.cache.retain(|c| c.name != name);
        if self.cache.len() >= CACHE {
            let soonest = self
                .cache
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.until_ms);
            if let Some((at, _)) = soonest {
                self.cache.swap_remove(at);
            }
        }
        self.cache.push(Cached {
            name,
            found,
            until_ms,
        });
    }

    pub fn cached(&self) -> usize {
        self.cache.len()
    }
}

/// Read what has come and ask again if it is time. The result, if there is one,
/// and how long it may be remembered.
fn step(
    asking: &mut Asking,
    name: &[u8],
    socket: &mut udp::Socket<'_>,
    servers: &[Ipv4Address],
    now_ms: u64,
) -> Option<(Found, u64)> {
    if servers.is_empty() {
        return Some((Err(DnsError::NoServer), 0));
    }
    let server = |tries: u32| servers[tries as usize % servers.len()];
    while let Ok((packet, from)) = socket.recv() {
        // Only the server that was asked last.
        let asked = IpAddress::Ipv4(server(asking.tries));
        let ours = from.endpoint.addr == asked && from.endpoint.port == PORT;
        if asking.sent_ms.is_none() || !ours {
            continue;
        }
        match dns::answer(packet, asking.id, name) {
            None => {}
            Some(Answer::Found { addresses, ttl }) => {
                let ttl_ms = u64::from(ttl.min(MAX_TTL_S)) * 1000;
                return Some((Ok(addresses), ttl_ms));
            }
            Some(Answer::Failed(e @ (DnsError::NotFound | DnsError::NoAddress))) => {
                return Some((Err(e), NEGATIVE_MS));
            }
            // Another server may do better.
            Some(Answer::Failed(e)) => {
                asking.failed = e;
                asking.tries += 1;
                asking.sent_ms = None;
            }
        }
    }
    if let Some(sent) = asking.sent_ms {
        if now_ms.saturating_sub(sent) < TRY_MS {
            return None;
        }
        asking.tries += 1;
        asking.sent_ms = None;
    }
    if asking.tries >= TRIES {
        return Some((Err(asking.failed), 0));
    }
    let to = (server(asking.tries), PORT);
    if socket
        .send_slice(&dns::question(asking.id, name), to)
        .is_ok()
    {
        asking.sent_ms = Some(now_ms);
    }
    None
}
