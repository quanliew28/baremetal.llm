//! The connections, as the carrier sees them.

use alloc::vec::Vec;
use core::net::Ipv4Addr;
use core::task::Poll;

use net_http::Error;
use web_chat::net::{ConnError, ConnState, Net};
use web_chat::{DnsError, Link};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireState {
    Connecting,
    Open,
    /// The other side has sent all it will; the rest can still be read.
    PeerClosed,
    Failed(Error),
}

/// Names and TCP. Nothing here waits.
pub trait Wire {
    type Conn: Copy;
    fn resolve(&mut self, name: &str) -> Poll<Result<Vec<Ipv4Addr>, Error>>;
    fn cancel_resolve(&mut self, name: &str);
    fn connect(&mut self, ip: Ipv4Addr, port: u16) -> Result<Self::Conn, Error>;
    fn state(&self, conn: Self::Conn) -> WireState;
    fn send(&mut self, conn: Self::Conn, bytes: &[u8]) -> usize;
    fn receive(&mut self, conn: Self::Conn, into: &mut [u8]) -> usize;
    /// Moves what waits, so that a full buffer can empty within one turn.
    fn flush(&mut self);
    fn close(&mut self, conn: Self::Conn);
    fn abort(&mut self, conn: Self::Conn);
    /// A server's certificate was accepted: there is internet.
    fn verified(&mut self, conn: Self::Conn);
}

fn failure(why: ConnError) -> Error {
    use net_http::Phase;
    match why {
        ConnError::Refused => Error::Refused,
        ConnError::TimedOut => Error::Timeout(Phase::Connect),
        ConnError::Full | ConnError::NoMemory => Error::Memory,
        ConnError::BadEndpoint => Error::BadUrl,
        ConnError::Unreachable | ConnError::LinkLost | ConnError::NetworkChanged => {
            Error::NoNetwork
        }
        ConnError::Reset | ConnError::Stale => Error::Interrupted,
    }
}

impl<L: Link> Wire for Net<L> {
    type Conn = web_chat::net::Conn;

    fn resolve(&mut self, name: &str) -> Poll<Result<Vec<Ipv4Addr>, Error>> {
        Net::resolve(self, name).map_err(|why| match why {
            DnsError::NoServer => Error::NoNetwork,
            DnsError::BadName | DnsError::NotFound | DnsError::NoAddress => Error::NoSuchName,
            _ => Error::Name,
        })
    }
    fn cancel_resolve(&mut self, name: &str) {
        Net::cancel_resolve(self, name);
    }
    fn connect(&mut self, ip: Ipv4Addr, port: u16) -> Result<Self::Conn, Error> {
        Net::connect(self, ip, port).map_err(failure)
    }
    fn state(&self, conn: Self::Conn) -> WireState {
        match Net::state(self, conn) {
            ConnState::Connecting => WireState::Connecting,
            ConnState::Open => WireState::Open,
            ConnState::PeerClosed => WireState::PeerClosed,
            ConnState::Failed(why) => WireState::Failed(failure(why)),
        }
    }
    fn send(&mut self, conn: Self::Conn, bytes: &[u8]) -> usize {
        Net::send(self, conn, bytes)
    }
    fn receive(&mut self, conn: Self::Conn, into: &mut [u8]) -> usize {
        Net::receive(self, conn, into)
    }
    fn flush(&mut self) {
        Net::flush(self);
    }
    fn close(&mut self, conn: Self::Conn) {
        Net::close(self, conn);
    }
    fn abort(&mut self, conn: Self::Conn) {
        Net::abort(self, conn);
    }
    fn verified(&mut self, conn: Self::Conn) {
        self.mark_verified_on(conn);
    }
}
