//! The second interface: the phone as a station of a Wi-Fi network. A DHCP
//! client and connections out. What nobody here asked for is dropped before
//! the stack sees it. The one exception is the settings page, while a person
//! has turned it on at the phone ([`crate::Server::serve_air`]): then devices
//! of the same network can open it. Nothing passes between it and the cable.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;

use smoltcp::iface::SocketSet;
use smoltcp::socket::Socket;
use smoltcp::wire::{EthernetAddress, IpAddress, Ipv4Address};
use wlan::radio::{Radio, Seen, Status};
use wlan::rsn::Security;
use wlan::{Mac, Password, Ssid};

use super::{config, Link, Net, Role, State};

/// Frames dropped by one [`Link::receive`] before it gives up for this turn.
const DROPPED_A_TURN: usize = 8;
const DHCP_CLIENT: u16 = 68;
const PAGE_PORT: u16 = 80;

/// One radio with two users: the screen and the network. A use inside a use
/// does nothing.
#[derive(Clone)]
pub struct SharedRadio(Rc<RefCell<Box<dyn Radio>>>);

impl core::fmt::Debug for SharedRadio {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("SharedRadio")
    }
}

impl SharedRadio {
    pub fn new(radio: Box<dyn Radio>) -> Self {
        SharedRadio(Rc::new(RefCell::new(radio)))
    }

    fn with<T>(&self, or: T, f: impl FnOnce(&mut dyn Radio) -> T) -> T {
        match self.0.try_borrow_mut() {
            Ok(mut radio) => f(&mut **radio),
            Err(_) => or,
        }
    }
}

impl Radio for SharedRadio {
    fn status(&self) -> Status {
        self.with(Status::Off, |r| r.status())
    }
    fn mac(&self) -> Option<Mac> {
        self.with(None, |r| r.mac())
    }
    fn turn_on(&mut self, country: [u8; 2]) {
        self.with((), |r| r.turn_on(country));
    }
    fn turn_off(&mut self) {
        self.with((), |r| r.turn_off());
    }
    fn scan(&mut self) {
        self.with((), |r| r.scan());
    }
    fn seen(&self) -> Vec<Seen> {
        self.with(Vec::new(), |r| r.seen())
    }
    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security) {
        self.with((), |r| r.join(ssid, password, shown));
    }
    fn leave(&mut self) {
        self.with((), |r| r.leave());
    }
    fn poll(&mut self, now_ms: u64) {
        self.with((), |r| r.poll(now_ms));
    }
    fn send(&mut self, ethernet: &[u8]) -> bool {
        self.with(false, |r| r.send(ethernet))
    }
    fn receive(&mut self) -> Option<Vec<u8>> {
        self.with(None, |r| r.receive())
    }
}

/// The radio as the stack's network card.
#[derive(Debug)]
pub struct RadioLink {
    radio: SharedRadio,
    /// The ports our sockets wait on.
    udp: Vec<u16>,
    /// Our connections: our port, and the other side.
    tcp: Vec<(u16, IpAddress, u16)>,
    /// A socket waits for someone to open the settings page.
    listens: bool,
    /// Our address and subnet, for who may open it.
    near: Option<(Ipv4Address, u8)>,
    greeting: Greeting,
    /// A frame the radio had no room for: it goes before any other.
    waiting: Option<Vec<u8>>,
}

/// Between two neighbours greeted, and from one round to the next.
const GREET_MS: u64 = 20;
const GREET_AGAIN_MS: u64 = 60_000;

/// While the settings page is served, asks each neighbour in turn for its
/// address. Whoever is asked learns ours from the question (RFC 826), and
/// needs no broadcast to reach us to find the page: on the phone the radio
/// was seen to lose every one of them.
#[derive(Debug, Default)]
struct Greeting {
    /// The last byte of the next neighbour's address.
    next: u8,
    at_ms: u64,
}

impl Greeting {
    /// The question to send now, if any. At most the 254 addresses that share
    /// our first three bytes, however large the subnet.
    fn turn(
        &mut self,
        now_ms: u64,
        mac: [u8; 6],
        (ours, prefix): (Ipv4Address, u8),
    ) -> Option<Vec<u8>> {
        if now_ms < self.at_ms {
            return None;
        }
        let [a, b, c, own] = ours.octets();
        while self.next < 254 {
            self.next += 1;
            let theirs = Ipv4Address::new(a, b, c, self.next);
            if self.next == own
                || config::edge(theirs, prefix)
                || !config::same_subnet(theirs, ours, prefix)
            {
                continue;
            }
            self.at_ms = now_ms + GREET_MS;
            let mut frame = Vec::with_capacity(42);
            frame.extend([0xff; 6]);
            frame.extend(mac);
            // ARP, Ethernet and IPv4, a request.
            frame.extend([8, 6, 0, 1, 8, 0, 6, 4, 0, 1]);
            frame.extend(mac);
            frame.extend(ours.octets());
            frame.extend([0; 6]);
            frame.extend(theirs.octets());
            return Some(frame);
        }
        *self = Greeting {
            next: 0,
            at_ms: now_ms + GREET_AGAIN_MS,
        };
        None
    }
}

impl RadioLink {
    /// Whether a frame from the air may reach the stack: address resolution,
    /// segments of a connection of ours other than an attempt to open one, and
    /// answers of name and DHCP servers to a port that waits for them. So
    /// nothing unasked is answered, not even with a refusal. While the
    /// settings page is served, also attempts of neighbours to open it.
    fn wanted(&self, frame: &[u8]) -> bool {
        match frame.get(12..14) {
            Some([0x08, 0x06]) => return true,
            Some([0x08, 0x00]) => {}
            _ => return false,
        }
        let Some(ip) = frame.get(14..) else {
            return false;
        };
        let header = usize::from(ip.first().map_or(0, |b| b & 0x0f)) * 4;
        // A later fragment has no ports to judge it by.
        let later = ip.get(6..8).is_none_or(|f| f[0] & 0x1f != 0 || f[1] != 0);
        let Some(inner) = ip.get(header..).filter(|_| header >= 20 && !later) else {
            return false;
        };
        let port = |at: usize| {
            let bytes = inner.get(at..at + 2)?;
            Some(u16::from_be_bytes([bytes[0], bytes[1]]))
        };
        let (Some(from), Some(to), Some(source)) = (port(0), port(2), ip.get(12..16)) else {
            return false;
        };
        let source = Ipv4Address::new(source[0], source[1], source[2], source[3]);
        match ip.get(9) {
            // A SYN without ACK opens a connection.
            Some(6) => match inner.get(13) {
                Some(flags) if flags & 0x12 == 0x02 => {
                    let near = |(ours, prefix): (Ipv4Address, u8)| {
                        ip.get(16..20) == Some(&ours.octets()[..])
                            && source != ours
                            && config::same_subnet(source, ours, prefix)
                    };
                    self.listens && to == PAGE_PORT && self.near.is_some_and(near)
                }
                Some(_) => self.tcp.contains(&(to, source.into(), from)),
                None => false,
            },
            Some(17) => matches!(from, 53 | 67) && self.udp.contains(&to),
            _ => false,
        }
    }
}

impl Link for RadioLink {
    // The chip has buffers for 512 frames, and what is not taken yet waits
    // there. With four frames at a time a download from a server 12 ms away
    // got 0.5 MB/s.
    const BURST: Option<usize> = None;
    const RECEIVE: usize = 256 * 1024;

    fn receive(&mut self, frame: &mut [u8]) -> Option<usize> {
        for _ in 0..DROPPED_A_TURN {
            let got = self.radio.receive()?;
            if let Some(to) = frame.get_mut(..got.len()).filter(|_| self.wanted(&got)) {
                to.copy_from_slice(&got);
                return Some(got.len());
            }
        }
        None
    }

    fn room(&mut self) -> bool {
        if self.radio.status() != Status::Up {
            self.waiting = None;
            return false;
        }
        if let Some(frame) = self.waiting.take() {
            if !self.radio.send(&frame) {
                self.waiting = Some(frame);
                return false;
            }
        }
        true
    }

    fn send(&mut self, frame: &[u8]) {
        // TCP would send a lost one again, but only after a second.
        if self.waiting.is_none() && !self.radio.send(frame) {
            self.waiting = Some(frame.to_vec());
        }
    }

    fn expect(&mut self, sockets: &SocketSet<'static>) {
        self.udp.clear();
        self.tcp.clear();
        self.listens = false;
        for (_, socket) in sockets.iter() {
            match socket {
                Socket::Udp(s) => self.udp.push(s.endpoint().port),
                Socket::Dhcpv4(_) => self.udp.push(DHCP_CLIENT),
                Socket::Tcp(s) => {
                    self.listens |= s.is_listening();
                    if let (Some(ours), Some(theirs)) = (s.local_endpoint(), s.remote_endpoint()) {
                        self.tcp.push((ours.port, theirs.addr, theirs.port));
                    }
                }
                #[allow(unreachable_patterns)]
                _ => {}
            }
        }
    }
}

/// The Wi-Fi interface for `radio`: down until the radio is up.
pub fn interface(radio: SharedRadio, seed: u64) -> Box<Net<RadioLink>> {
    let mut net = Box::new(Net::new(
        RadioLink {
            radio,
            udp: Vec::new(),
            tcp: Vec::new(),
            listens: false,
            near: None,
            greeting: Greeting::default(),
            waiting: None,
        },
        seed,
        Role::Client,
    ));
    net.set_link(false);
    net
}

impl Net<RadioLink> {
    /// Gives the radio its turn, follows its state and moves the frames.
    pub fn poll_radio(&mut self, now_ms: u64) {
        let radio = &mut self.card.link.radio;
        radio.poll(now_ms);
        let up = radio.status() == Status::Up;
        if let Some(mac) = radio.mac().filter(|_| up) {
            let mac = EthernetAddress(mac.0).into();
            if self.iface.hardware_addr() != mac {
                self.iface.set_hardware_addr(mac);
            }
        }
        self.set_link(up);
        let link = &mut self.card.link;
        link.near = self.addresses.as_ref().map(|a| (a.address, a.prefix));
        match (link.near, link.radio.mac()) {
            (Some(near), Some(mac)) if up && link.listens => {
                if let Some(frame) = link.greeting.turn(now_ms, mac.0, near) {
                    let _ = link.radio.send(&frame);
                }
            }
            _ => link.greeting = Greeting::default(),
        }
        self.poll(now_ms);
    }
}

impl<L: Link> Net<L> {
    /// Lends the stack a second interface for its connections out.
    pub fn attach_wifi(&mut self, wifi: Box<Net<RadioLink>>) {
        self.wifi = Some(wifi);
    }

    pub(crate) fn wifi_mut(&mut self) -> Option<&mut Net<RadioLink>> {
        self.wifi.as_deref_mut()
    }

    pub fn wifi(&self) -> Option<&Net<RadioLink>> {
        self.wifi.as_deref()
    }

    /// Whether a connection to `ip` (or a lookup) goes over Wi-Fi: it is up
    /// with a lease, and `ip` is not a neighbour on the cable alone.
    pub(super) fn over_air(&self, ip: Option<Ipv4Address>) -> bool {
        let Some(wifi) = &self.wifi else {
            return false;
        };
        let Some(air) = wifi.addresses.as_ref().filter(|_| wifi.card.up) else {
            return false;
        };
        let cable = self.addresses.as_ref().filter(|_| self.card.up);
        !ip.zip(cable).is_some_and(|(ip, cable)| {
            config::same_subnet(ip, cable.address, cable.prefix)
                && !config::same_subnet(ip, air.address, air.prefix)
        })
    }

    /// The interface that connections out use now.
    pub fn outbound_interface(&self) -> &'static str {
        match self.over_air(None) {
            true => "wifi",
            false => "cable",
        }
    }

    /// [`Net::status`] of the interface that connections out use now.
    pub fn outbound_status(&self) -> State {
        match self.wifi.as_ref().filter(|_| self.over_air(None)) {
            Some(wifi) => wifi.status(),
            None => self.status(),
        }
    }
}
