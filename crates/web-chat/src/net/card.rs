//! The network card, as the caller gives it and as smoltcp wants it.

use alloc::vec;
use alloc::vec::Vec;

use smoltcp::iface::SocketSet;
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::time::Instant;

const FRAME: usize = 1514;

/// The network card: whole Ethernet frames.
pub trait Link {
    /// The most frames the other side may send before it hears back; `None`:
    /// as many as the buffers hold. The cable takes a few at a time.
    const BURST: Option<usize> = Some(4);
    /// Bytes of the receive buffer of a connection out.
    const RECEIVE: usize = super::BUFFER;
    /// The next frame, copied to `frame`, and its length.
    fn receive(&mut self, frame: &mut [u8]) -> Option<usize>;
    /// Whether [`Link::send`] has room for a frame.
    fn room(&mut self) -> bool;
    fn send(&mut self, frame: &[u8]);
    /// Told before the stack reads: the sockets that are waiting for something.
    fn expect(&mut self, _: &SocketSet<'static>) {}
}

/// [`Link`] as smoltcp wants it.
pub(super) struct Card<L> {
    pub link: L,
    /// Whether frames move.
    pub up: bool,
    /// Bytes of the frames that came and went.
    pub received: u64,
    pub sent: u64,
    rx: Vec<u8>,
    tx: Vec<u8>,
}

impl<L> Card<L> {
    pub fn new(link: L) -> Self {
        Card {
            link,
            up: true,
            received: 0,
            sent: 0,
            rx: vec![0; FRAME],
            tx: vec![0; FRAME],
        }
    }
}

pub(super) struct Received<'a>(&'a [u8]);
pub(super) struct Sender<'a, L>(&'a mut L, &'a mut [u8], &'a mut u64);

impl<L: Link> Device for Card<L> {
    type RxToken<'a>
        = Received<'a>
    where
        L: 'a;
    type TxToken<'a>
        = Sender<'a, L>
    where
        L: 'a;

    fn receive(&mut self, _: Instant) -> Option<(Received<'_>, Sender<'_, L>)> {
        // An answer may be needed at once: a frame waits until it has room.
        if !self.up || !self.link.room() {
            return None;
        }
        let n = self.link.receive(&mut self.rx)?;
        let frame = self.rx.get(..n)?;
        self.received = self.received.saturating_add(n as u64);
        let sender = Sender(&mut self.link, &mut self.tx, &mut self.sent);
        Some((Received(frame), sender))
    }

    fn transmit(&mut self, _: Instant) -> Option<Sender<'_, L>> {
        (self.up && self.link.room()).then(|| Sender(&mut self.link, &mut self.tx, &mut self.sent))
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = FRAME;
        c.max_burst_size = L::BURST;
        c
    }
}

impl RxToken for Received<'_> {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(self.0)
    }
}

impl<L: Link> TxToken for Sender<'_, L> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let frame = &mut self.1[..len];
        let r = f(frame);
        self.0.send(frame);
        *self.2 = self.2.saturating_add(len as u64);
        r
    }
}
