//! Connections the phone makes: a few, with fixed buffers and time limits.

use alloc::vec::Vec;

use smoltcp::iface::{Context, SocketHandle, SocketSet};
use smoltcp::socket::tcp;
use smoltcp::wire::Ipv4Address;

/// Connections out at one time.
pub const CONNECTIONS_OUT: usize = 4;
/// Bytes of each connection's two buffers; over Wi-Fi the one for receiving is
/// larger.
pub const BUFFER: usize = 16 * 1024;
/// How long an answer to the opening is waited for.
pub const CONNECT_MS: u64 = 10_000;
/// The longest without a byte either way.
pub const IDLE_MS: u64 = 60_000;
/// How long a closed connection may take to send what is left.
pub const CLOSE_MS: u64 = 10_000;

/// The name of a connection, until [`super::Net::close`] or
/// [`super::Net::abort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conn {
    slot: usize,
    serial: u32,
    /// Over the Wi-Fi interface, whose slots and serials are its own.
    pub(super) over_air: bool,
}

impl Conn {
    pub(super) fn on_air(mut self) -> Conn {
        self.over_air = true;
        self
    }

    pub(super) fn on_cable(mut self) -> Conn {
        self.over_air = false;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnState {
    Connecting,
    Open,
    /// The other side has sent all it will; what came can still be read, and
    /// bytes can still be sent.
    PeerClosed,
    Failed(ConnError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnError {
    /// All [`CONNECTIONS_OUT`] are in use.
    Full,
    NoMemory,
    /// Not an address and port that can be connected to.
    BadEndpoint,
    /// No network, or no route to the address.
    Unreachable,
    Refused,
    /// No answer to the opening, or nothing moved for [`IDLE_MS`].
    TimedOut,
    Reset,
    LinkLost,
    /// The addresses of the phone, its gateway or name servers changed.
    NetworkChanged,
    /// The handle was closed or never given.
    Stale,
}

struct Slot {
    serial: u32,
    /// `None`: taken away with the network.
    socket: Option<SocketHandle>,
    failed: Option<ConnError>,
    opened: bool,
    peer_closed: bool,
    /// The owner is done with it.
    released: bool,
    /// When a byte last moved, or the state began.
    since_ms: u64,
    /// Bytes in the two buffers at the last poll.
    queued: (usize, usize),
}

impl Slot {
    fn fail(&mut self, socket: &mut tcp::Socket<'_>, why: ConnError) {
        socket.abort();
        self.failed = Some(why);
    }

    /// Whether it is over and can be taken away.
    fn poll(&mut self, socket: &mut tcp::Socket<'_>, now_ms: u64) -> bool {
        use tcp::State as S;
        let idle = now_ms.saturating_sub(self.since_ms);
        if self.released {
            if socket.can_recv() {
                let _ = socket.recv(|b| (b.len(), ()));
            }
            if idle > CLOSE_MS {
                socket.abort();
            }
            return matches!(socket.state(), S::Closed | S::TimeWait);
        }
        if self.failed.is_some() {
            return false;
        }
        match socket.state() {
            S::SynSent | S::SynReceived => {
                if idle >= CONNECT_MS {
                    self.fail(socket, ConnError::TimedOut);
                }
                return false;
            }
            // Only a reset closes it without the owner.
            S::Closed => {
                let why = match self.opened {
                    true => ConnError::Reset,
                    false => ConnError::Refused,
                };
                if !self.peer_closed {
                    self.failed = Some(why);
                }
                return false;
            }
            S::CloseWait | S::Closing | S::LastAck | S::TimeWait => self.peer_closed = true,
            _ => {}
        }
        let queued = (socket.recv_queue(), socket.send_queue());
        if !self.opened || queued != self.queued {
            (self.opened, self.queued, self.since_ms) = (true, queued, now_ms);
        } else if idle >= IDLE_MS && !self.peer_closed {
            self.fail(socket, ConnError::TimedOut);
        }
        false
    }
}

pub(super) struct Outbound {
    slots: [Option<Slot>; CONNECTIONS_OUT],
    serial: u32,
}

fn buffer(size: usize) -> Option<tcp::SocketBuffer<'static>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).ok()?;
    bytes.resize(size, 0);
    Some(tcp::SocketBuffer::new(bytes))
}

impl Outbound {
    pub fn new() -> Self {
        Outbound {
            slots: [const { None }; CONNECTIONS_OUT],
            serial: 0,
        }
    }

    /// Start a connection from `port`, which `ports` has found free, with a
    /// buffer of `receive` bytes.
    pub fn connect(
        &mut self,
        sockets: &mut SocketSet<'static>,
        context: &mut Context,
        to: (Ipv4Address, u16),
        port: u16,
        receive: usize,
        now_ms: u64,
    ) -> Result<Conn, ConnError> {
        let empty = self.slots.iter().position(Option::is_none);
        // One that is only saying goodbye gives way.
        let over = |s: &Option<Slot>| {
            s.as_ref().is_some_and(|s| {
                s.released
                    && s.socket.is_none_or(|h| {
                        let state = sockets.get::<tcp::Socket<'_>>(h).state();
                        matches!(state, tcp::State::Closed | tcp::State::TimeWait)
                    })
            })
        };
        let slot = empty
            .or_else(|| self.slots.iter().position(over))
            .ok_or(ConnError::Full)?;
        let (Some(rx), Some(tx)) = (buffer(receive), buffer(BUFFER)) else {
            return Err(ConnError::NoMemory);
        };
        let mut socket = tcp::Socket::new(rx, tx);
        socket
            .connect(context, to, port)
            .map_err(|_| ConnError::Unreachable)?;
        self.remove(sockets, slot);
        self.serial = self.serial.wrapping_add(1).max(1);
        self.slots[slot] = Some(Slot {
            serial: self.serial,
            socket: Some(sockets.add(socket)),
            failed: None,
            opened: false,
            peer_closed: false,
            released: false,
            since_ms: now_ms,
            queued: (0, 0),
        });
        Ok(Conn {
            slot,
            serial: self.serial,
            over_air: false,
        })
    }

    fn remove(&mut self, sockets: &mut SocketSet<'static>, slot: usize) {
        if let Some(handle) = self.slots[slot].take().and_then(|s| s.socket) {
            sockets.remove(handle);
        }
    }

    /// The connection `conn` names, if its owner still has it.
    fn slot(&mut self, conn: Conn) -> Option<&mut Slot> {
        let slot = self.slots.get_mut(conn.slot)?.as_mut()?;
        (slot.serial == conn.serial && !slot.released).then_some(slot)
    }

    pub fn state(&self, sockets: &SocketSet<'static>, conn: Conn) -> ConnState {
        let slot = self.slots.get(conn.slot).and_then(Option::as_ref);
        let Some(slot) = slot.filter(|s| s.serial == conn.serial && !s.released) else {
            return ConnState::Failed(ConnError::Stale);
        };
        if let Some(why) = slot.failed {
            return ConnState::Failed(why);
        }
        if slot.peer_closed {
            return ConnState::PeerClosed;
        }
        let state = slot
            .socket
            .map(|h| sockets.get::<tcp::Socket<'_>>(h).state());
        match state {
            Some(tcp::State::SynSent | tcp::State::SynReceived) => ConnState::Connecting,
            _ => ConnState::Open,
        }
    }

    fn socket<'s>(
        &mut self,
        sockets: &'s mut SocketSet<'static>,
        conn: Conn,
    ) -> Option<&'s mut tcp::Socket<'static>> {
        let handle = self.slot(conn)?.socket?;
        Some(sockets.get_mut::<tcp::Socket<'static>>(handle))
    }

    /// How many of `bytes` were taken.
    pub fn send(
        &mut self,
        sockets: &mut SocketSet<'static>,
        conn: Conn,
        bytes: &[u8],
        now_ms: u64,
    ) -> usize {
        let socket = self.socket(sockets, conn);
        let n = socket.map_or(0, |s| s.send_slice(bytes).unwrap_or(0));
        self.moved(conn, n, now_ms)
    }

    pub fn receive(
        &mut self,
        sockets: &mut SocketSet<'static>,
        conn: Conn,
        into: &mut [u8],
        now_ms: u64,
    ) -> usize {
        let socket = self.socket(sockets, conn);
        let n = socket.map_or(0, |s| s.recv_slice(into).unwrap_or(0));
        self.moved(conn, n, now_ms)
    }

    /// The owner's bytes are progress too: a steady stream may leave the
    /// buffers as full at every poll.
    fn moved(&mut self, conn: Conn, n: usize, now_ms: u64) -> usize {
        if let Some(slot) = self.slot(conn).filter(|_| n > 0) {
            slot.since_ms = now_ms;
        }
        n
    }

    /// Send what was taken, then end. The handle is over at once.
    pub fn close(&mut self, sockets: &mut SocketSet<'static>, conn: Conn, now_ms: u64) {
        if let Some(socket) = self.socket(sockets, conn) {
            socket.close();
        }
        self.release(conn, now_ms);
    }

    /// End with a reset. The handle is over at once.
    pub fn abort(&mut self, sockets: &mut SocketSet<'static>, conn: Conn, now_ms: u64) {
        if let Some(socket) = self.socket(sockets, conn) {
            socket.abort();
        }
        self.release(conn, now_ms);
    }

    fn release(&mut self, conn: Conn, now_ms: u64) {
        if let Some(slot) = self.slot(conn) {
            slot.released = true;
            slot.since_ms = now_ms;
            if slot.socket.is_none() {
                self.slots[conn.slot] = None;
            }
        }
    }

    pub fn poll(&mut self, sockets: &mut SocketSet<'static>, now_ms: u64) {
        for at in 0..CONNECTIONS_OUT {
            let Some(slot) = &mut self.slots[at] else {
                continue;
            };
            let Some(handle) = slot.socket else { continue };
            if slot.poll(sockets.get_mut::<tcp::Socket<'_>>(handle), now_ms) {
                self.remove(sockets, at);
            }
        }
    }

    /// The network they ran over is gone: take their sockets away without a
    /// word, and tell the owners why.
    pub fn lose(&mut self, sockets: &mut SocketSet<'static>, why: ConnError) {
        for at in 0..CONNECTIONS_OUT {
            let Some(slot) = &mut self.slots[at] else {
                continue;
            };
            if let Some(handle) = slot.socket.take() {
                sockets.remove(handle);
            }
            slot.failed.get_or_insert(why);
            if slot.released {
                self.slots[at] = None;
            }
        }
    }

    /// Whether a connection of ours is on this port.
    pub fn uses(&self, sockets: &SocketSet<'static>, port: u16) -> bool {
        self.slots.iter().flatten().any(|s| {
            let end = s
                .socket
                .and_then(|h| sockets.get::<tcp::Socket<'_>>(h).local_endpoint());
            end.is_some_and(|e| e.port == port)
        })
    }
}
