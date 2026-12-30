//! The phone's network: the interface, its addresses, route and sockets.

mod card;
mod config;
pub mod dhcp;
mod diagnostics;
pub mod dns;
mod outbound;
mod random;
mod resolver;
mod state;
mod wifi;

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::task::Poll;

use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::socket::{dhcpv4, tcp, udp};
use smoltcp::time::Instant;
use smoltcp::wire::{DhcpRepr, EthernetAddress, IpCidr, Ipv4Address, Ipv4Cidr};

use card::Card;
pub use card::Link;
pub use config::{Role, RoleError, MAX_DNS};
pub use diagnostics::Diagnostics;
pub use dns::{DnsError, MAX_ADDRESSES};
use outbound::Outbound;
pub use outbound::{
    Conn, ConnError, ConnState, BUFFER, CLOSE_MS, CONNECTIONS_OUT, CONNECT_MS, IDLE_MS,
};
use random::Random;
use resolver::Resolver;
pub use resolver::{Found, CACHE, LOOKUPS, MAX_TTL_S, NEGATIVE_MS, TRIES, TRY_MS};
pub use state::{Fault, State, DHCP_WAIT_MS};
pub use wifi::{interface as wifi_interface, RadioLink, SharedRadio};

pub const PHONE_IP: Ipv4Address = Ipv4Address::new(192, 168, 77, 1);
/// What the computer is given.
pub const HOST_IP: Ipv4Address = Ipv4Address::new(192, 168, 77, 2);
const PHONE_MAC: EthernetAddress = EthernetAddress([0x02, 0x42, 0x4d, 0x4c, 0x4c, 0x02]);
/// The lease of a server that names none.
const DEFAULT_LEASE_S: u32 = 120;
/// Room for the last DHCP answer: more than a frame carries.
const ANSWER: usize = 1500;

/// The addresses in use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Addresses {
    pub address: Ipv4Address,
    pub prefix: u8,
    pub gateway: Option<Ipv4Address>,
    pub dns: Vec<Ipv4Address>,
}

/// How long the addresses are lent, and since when.
#[derive(Clone, Copy, Debug)]
struct Lease {
    seconds: u32,
    since_ms: u64,
}

#[derive(Clone, Copy)]
enum Dhcp {
    Server(SocketHandle),
    Client(SocketHandle),
    Off,
}

#[allow(missing_debug_implementations)]
pub struct Net<L: Link> {
    card: Card<L>,
    iface: Interface,
    pub(crate) sockets: SocketSet<'static>,
    role: Role,
    dhcp: Dhcp,
    addresses: Option<Addresses>,
    lease: Option<Lease>,
    /// Changes with the phone's address.
    epoch: u32,
    now_ms: u64,
    enabled: bool,
    link_up: bool,
    /// When the wait for a DHCP server began; set by the next poll.
    asked_ms: Option<u64>,
    /// The last DHCP answer could not be used.
    refused: Option<Fault>,
    fault: Option<Fault>,
    /// An HTTPS answer was verified since the last change.
    verified: bool,
    random: Random,
    resolver: Resolver,
    outbound: Outbound,
    /// Connections out use it when it has a lease.
    wifi: Option<Box<Net<RadioLink>>>,
    /// The subnet another interface has: a lease that overlaps it is refused.
    taken: Option<(Ipv4Address, u8)>,
}

impl<L: Link> Net<L> {
    /// `seed` should differ each boot. A role that fails [`Role::check`] leaves
    /// the phone without an address.
    pub fn new(link: L, seed: u64, role: Role) -> Self {
        let mut card = Card::new(link);
        let mut config = Config::new(PHONE_MAC.into());
        config.random_seed = seed;
        let iface = Interface::new(config, &mut card, Instant::ZERO);
        let mut sockets = SocketSet::new(Vec::new());
        let dhcp = match role {
            Role::Standalone | Role::Helper => Dhcp::Server(sockets.add(server())),
            Role::Client => Dhcp::Client(sockets.add(client())),
            Role::Static { .. } => Dhcp::Off,
        };
        let mut net = Net {
            card,
            iface,
            sockets,
            role,
            dhcp,
            addresses: None,
            lease: None,
            epoch: 0,
            now_ms: 0,
            enabled: true,
            link_up: true,
            asked_ms: None,
            refused: None,
            fault: None,
            verified: false,
            random: Random::new(seed),
            resolver: Resolver::new(),
            outbound: Outbound::new(),
            wifi: None,
            taken: None,
        };
        net.begin();
        net
    }

    /// Start anew, as at boot or when the link comes back.
    fn begin(&mut self) {
        self.asked_ms = None;
        self.refused = None;
        if let Dhcp::Client(handle) = self.dhcp {
            self.sockets.get_mut::<dhcpv4::Socket<'_>>(handle).reset();
        }
        let fixed = self.fixed();
        if fixed.is_none() && matches!(self.role, Role::Static { .. }) {
            self.refused = Some(Fault::BadAddress);
            self.fault = self.refused;
        }
        self.apply(fixed);
    }

    /// Tell whether the cable or the air carries frames. Up until told.
    pub fn set_link(&mut self, up: bool) {
        if up != self.link_up {
            self.link_up = up;
            self.switched();
        }
    }

    /// Turn the whole network off or on. On until told.
    pub fn set_enabled(&mut self, enabled: bool) {
        if enabled != self.enabled {
            self.enabled = enabled;
            self.switched();
        }
    }

    fn switched(&mut self) {
        let up = self.link_up && self.enabled;
        if up == self.card.up {
            return;
        }
        self.card.up = up;
        self.forget(ConnError::LinkLost);
        if up {
            return self.begin();
        }
        self.fault = Some(Fault::LinkLost);
        // The standalone address is the phone's own: nothing of it is stale.
        if !self.role.own_network() {
            self.lease = None;
            self.apply(None);
        }
    }

    /// Drop what belonged to the network as it was.
    fn forget(&mut self, why: ConnError) {
        self.verified = false;
        self.resolver.clear(&mut self.sockets);
        self.outbound.lose(&mut self.sockets, why);
    }

    /// How far the network has come.
    pub fn status(&self) -> State {
        if !self.enabled {
            return State::Disabled;
        }
        if !self.link_up {
            return State::LinkDown;
        }
        let Some(a) = &self.addresses else {
            return match self.refused {
                Some(_) => State::Failed,
                None => State::Configuring,
            };
        };
        match (a.gateway, a.dns.is_empty()) {
            _ if self.fault == Some(Fault::BadGateway) => State::Degraded,
            (Some(_), false) => State::Routed,
            (None, true) => State::LocalReady,
            _ => State::Degraded,
        }
    }

    /// What was last wrong, if anything was since the addresses were had.
    pub fn fault(&self) -> Option<Fault> {
        self.fault
    }

    /// For the HTTPS part: an answer from outside was verified. Ignored unless
    /// [`State::Routed`]; forgotten at any change.
    pub fn mark_verified(&mut self) {
        let air = self.over_air(None);
        self.verify(air);
    }

    /// [`Self::mark_verified`] for the interface `conn` runs over.
    pub fn mark_verified_on(&mut self, conn: Conn) {
        self.verify(conn.over_air);
    }

    fn verify(&mut self, air: bool) {
        match &mut self.wifi {
            Some(wifi) if air => wifi.mark_verified(),
            _ => self.verified = self.status() == State::Routed,
        }
    }

    /// The brief's `INTERNET_READY`.
    pub fn internet_ready(&self) -> bool {
        match self.wifi.as_ref().filter(|_| self.over_air(None)) {
            Some(wifi) => wifi.internet_ready(),
            None => self.verified && self.status() == State::Routed,
        }
    }

    /// Bytes of the frames received and sent.
    pub fn traffic(&self) -> (u64, u64) {
        (self.card.received, self.card.sent)
    }

    /// The addresses that need no server.
    fn fixed(&self) -> Option<Addresses> {
        match &self.role {
            Role::Standalone => Some(Addresses {
                address: PHONE_IP,
                prefix: 24,
                gateway: None,
                dns: Vec::new(),
            }),
            Role::Helper => Some(Addresses {
                address: PHONE_IP,
                prefix: 24,
                gateway: Some(HOST_IP),
                dns: vec![HOST_IP],
            }),
            Role::Client => None,
            Role::Static {
                address,
                prefix,
                gateway,
                dns,
            } => self.role.check().is_ok().then(|| Addresses {
                address: *address,
                prefix: *prefix,
                gateway: *gateway,
                dns: dns.clone(),
            }),
        }
    }

    pub fn link(&mut self) -> &mut L {
        &mut self.card.link
    }

    pub fn role(&self) -> &Role {
        &self.role
    }

    /// The phone's address now.
    pub fn address(&self) -> Option<Ipv4Address> {
        self.addresses.as_ref().map(|a| a.address)
    }

    pub fn gateway(&self) -> Option<Ipv4Address> {
        self.addresses.as_ref().and_then(|a| a.gateway)
    }

    pub fn name_servers(&self) -> &[Ipv4Address] {
        self.addresses.as_ref().map_or(&[], |a| &a.dns)
    }

    /// The length of the DHCP lease, and what is left of it, in seconds.
    pub fn lease(&self) -> Option<(u32, u32)> {
        let lease = self.lease?;
        let used = self.now_ms.saturating_sub(lease.since_ms) / 1000;
        let used = u32::try_from(used).unwrap_or(u32::MAX);
        Some((lease.seconds, lease.seconds.saturating_sub(used)))
    }

    pub(crate) fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Take the frames that have come and send what waits. Never waits.
    pub fn poll(&mut self, now_ms: u64) {
        self.now_ms = now_ms.min(i64::MAX as u64);
        if let Some(wifi) = &mut self.wifi {
            wifi.taken = self.addresses.as_ref().map(|a| (a.address, a.prefix));
            wifi.poll_radio(now_ms);
        }
        self.flush();
        if !self.card.up {
            return;
        }
        match self.dhcp {
            Dhcp::Server(handle) => self.serve_addresses(handle),
            Dhcp::Client(handle) => self.ask_addresses(handle),
            Dhcp::Off => {}
        }
        // The other interface may get its address after our lease.
        if self.addresses.as_ref().is_some_and(|a| self.overlaps(a)) {
            self.refused = Some(Fault::CableSubnet);
            self.fault = self.refused;
            self.lease = None;
            self.apply(None);
        }
        self.give_up_waiting();
        let servers = self.addresses.as_ref().map_or(&[][..], |a| &a.dns);
        self.resolver.poll(servers, &mut self.sockets, self.now_ms);
        self.outbound.poll(&mut self.sockets, self.now_ms);
    }

    /// Start a connection to `ip`. See [`Self::state`] for how it goes.
    pub fn connect(&mut self, ip: Ipv4Address, port: u16) -> Result<Conn, ConnError> {
        let air = self.over_air(Some(ip));
        if let Some(wifi) = self.wifi.as_mut().filter(|_| air) {
            return wifi.connect(ip, port).map(Conn::on_air);
        }
        let a = self.addresses.as_ref().filter(|_| self.card.up);
        let a = a.ok_or(ConnError::Unreachable)?;
        let on_link = config::same_subnet(ip, a.address, a.prefix);
        let own_or_all = ip == a.address || (on_link && config::edge(ip, a.prefix));
        if port == 0 || !config::unicast(ip) || own_or_all {
            return Err(ConnError::BadEndpoint);
        }
        if !on_link && a.gateway.is_none() {
            return Err(ConnError::Unreachable);
        }
        let mut from = self.random.port();
        while self.outbound.uses(&self.sockets, from) {
            from = self.random.port();
        }
        let context = self.iface.context();
        let to = (ip, port);
        self.outbound.connect(
            &mut self.sockets,
            context,
            to,
            from,
            L::RECEIVE,
            self.now_ms,
        )
    }

    /// How a connection is. After [`Self::close`] or [`Self::abort`]:
    /// [`ConnError::Stale`].
    pub fn state(&self, conn: Conn) -> ConnState {
        if conn.over_air {
            return match &self.wifi {
                Some(wifi) => wifi.state(conn.on_cable()),
                None => ConnState::Failed(ConnError::Stale),
            };
        }
        self.outbound.state(&self.sockets, conn)
    }

    /// Take bytes to be sent; how many, which may be none.
    pub fn send(&mut self, conn: Conn, bytes: &[u8]) -> usize {
        if conn.over_air {
            let conn = conn.on_cable();
            return self.wifi.as_mut().map_or(0, |w| w.send(conn, bytes));
        }
        self.outbound
            .send(&mut self.sockets, conn, bytes, self.now_ms)
    }

    /// Give bytes that have come; how many, which may be none.
    pub fn receive(&mut self, conn: Conn, into: &mut [u8]) -> usize {
        if conn.over_air {
            let conn = conn.on_cable();
            return self.wifi.as_mut().map_or(0, |w| w.receive(conn, into));
        }
        self.outbound
            .receive(&mut self.sockets, conn, into, self.now_ms)
    }

    /// Send what was taken and end the connection and its handle.
    pub fn close(&mut self, conn: Conn) {
        if conn.over_air {
            return self.wifi.iter_mut().for_each(|w| w.close(conn.on_cable()));
        }
        self.outbound.close(&mut self.sockets, conn, self.now_ms);
    }

    /// Reset the connection and end its handle.
    pub fn abort(&mut self, conn: Conn) {
        if conn.over_air {
            return self.wifi.iter_mut().for_each(|w| w.abort(conn.on_cable()));
        }
        self.outbound.abort(&mut self.sockets, conn, self.now_ms);
    }

    /// The IPv4 addresses of `name`. Ask again after each [`Self::poll`] until
    /// it is ready.
    pub fn resolve(&mut self, name: &str) -> Poll<Found> {
        // An address needs no lookup, and is no sign of which way to go.
        let air = self.over_air(None);
        if let Some(wifi) = self.wifi.as_mut().filter(|_| air) {
            return wifi.resolve(name);
        }
        let servers = match &self.addresses {
            Some(a) if self.card.up => &a.dns[..],
            _ => &[],
        };
        self.resolver.resolve(
            name,
            servers,
            &mut self.sockets,
            &mut self.random,
            self.now_ms,
        )
    }

    /// The lookup of `name` is not wanted any more.
    pub fn cancel_resolve(&mut self, name: &str) {
        if let Some(wifi) = &mut self.wifi {
            wifi.cancel_resolve(name);
        }
        self.resolver.cancel(name, &mut self.sockets);
    }

    /// Names whose answers are remembered.
    pub fn cached_names(&self) -> usize {
        self.resolver.cached()
    }

    fn overlaps(&self, a: &Addresses) -> bool {
        self.taken
            .is_some_and(|(of, prefix)| config::same_subnet(a.address, of, prefix.min(a.prefix)))
    }

    /// Say that no DHCP server has answered; the client goes on asking.
    fn give_up_waiting(&mut self) {
        let waiting = matches!(self.dhcp, Dhcp::Client(_)) && self.addresses.is_none();
        if !waiting || self.refused.is_some() {
            return;
        }
        // Not from the construction: the clock is only known at a poll.
        let since = *self.asked_ms.get_or_insert(self.now_ms);
        if self.now_ms.saturating_sub(since) >= DHCP_WAIT_MS {
            self.refused = Some(Fault::NoDhcpServer);
            self.fault = self.refused;
        }
    }

    /// Send what was queued since [`Self::poll`].
    pub fn flush(&mut self) {
        if let Some(wifi) = &mut self.wifi {
            wifi.flush();
        }
        let now = Instant::from_millis(self.now_ms as i64);
        self.card.link.expect(&self.sockets);
        self.iface.poll(now, &mut self.card, &mut self.sockets);
    }

    /// A new listening socket with these buffers.
    pub(crate) fn add_tcp(&mut self, socket: tcp::Socket<'static>) -> SocketHandle {
        self.sockets.add(socket)
    }

    pub(crate) fn remove_tcp(&mut self, old: SocketHandle) {
        self.sockets.remove(old);
    }

    /// A socket of this interface or, with `air`, of the Wi-Fi one.
    pub(crate) fn tcp(&mut self, air: bool, handle: SocketHandle) -> &mut tcp::Socket<'static> {
        match &mut self.wifi {
            Some(wifi) if air => wifi.sockets.get_mut(handle),
            _ => self.sockets.get_mut(handle),
        }
    }

    /// Put `socket` where `old` was: what the old one had is gone without a word.
    pub(crate) fn replace_tcp(
        &mut self,
        old: SocketHandle,
        socket: tcp::Socket<'static>,
    ) -> SocketHandle {
        self.sockets.remove(old);
        self.sockets.add(socket)
    }

    /// Use these addresses from now on.
    fn apply(&mut self, new: Option<Addresses>) {
        if new == self.addresses {
            return;
        }
        self.forget(ConnError::NetworkChanged);
        let old = self.addresses.as_ref().map(|a| (a.address, a.prefix));
        let cidr = new.as_ref().map(|a| (a.address, a.prefix));
        if cidr != old {
            self.epoch = self.epoch.wrapping_add(1);
            self.iface.update_ip_addrs(|list| {
                list.clear();
                if let Some((address, prefix)) = cidr {
                    // There is room for one.
                    let _ = list.push(IpCidr::Ipv4(Ipv4Cidr::new(address, prefix)));
                }
            });
        }
        let routes = self.iface.routes_mut();
        routes.remove_default_ipv4_route();
        if let Some(gateway) = new.as_ref().and_then(|a| a.gateway) {
            // There is room for one.
            let _ = routes.add_default_ipv4_route(gateway);
        }
        self.addresses = new;
    }

    fn serve_addresses(&mut self, handle: SocketHandle) {
        let socket = self.sockets.get_mut::<udp::Socket<'_>>(handle);
        while let Ok((packet, _)) = socket.recv() {
            if let Some(reply) = dhcp::answer(packet) {
                // The client has no address yet.
                let _ = socket.send_slice(&reply, (Ipv4Address::BROADCAST, 68));
            }
        }
    }

    fn ask_addresses(&mut self, handle: SocketHandle) {
        let socket = self.sockets.get_mut::<dhcpv4::Socket<'_>>(handle);
        let Some(event) = socket.poll() else {
            return;
        };
        let dhcpv4::Event::Configured(got) = event else {
            // The client also says this before it has had anything.
            if self.addresses.is_some() {
                self.fault = Some(Fault::LeaseLost);
                self.asked_ms = None;
                self.lease = None;
                self.apply(None);
            }
            return;
        };
        let seconds = got
            .packet
            .as_ref()
            .and_then(|p| DhcpRepr::parse(p).ok()?.lease_duration)
            .unwrap_or(DEFAULT_LEASE_S);
        let (address, prefix) = (got.address.address(), got.address.prefix_len());
        let router = got.router;
        let gateway = router.filter(|&g| config::check_gateway(g, address, prefix).is_ok());
        let dns = got
            .dns_servers
            .iter()
            .copied()
            .filter(|&d| config::unicast(d))
            .take(MAX_DNS)
            .collect();
        let mut new = config::check_address(address, prefix)
            .is_ok()
            .then_some(Addresses {
                address,
                prefix,
                gateway,
                dns,
            });
        self.refused = new.is_none().then_some(Fault::BadAddress);
        if new.as_ref().is_some_and(|a| self.overlaps(a)) {
            new = None;
            self.refused = Some(Fault::CableSubnet);
        }
        self.fault = match new.is_some() && router.is_some() && gateway.is_none() {
            true => Some(Fault::BadGateway),
            false => self.refused,
        };
        self.lease = new.is_some().then_some(Lease {
            seconds,
            since_ms: self.now_ms,
        });
        self.apply(new);
    }
}

/// The socket of the DHCP server that gives the computer its address.
fn server() -> udp::Socket<'static> {
    let packets =
        |bytes| udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 4], vec![0; bytes]);
    let mut socket = udp::Socket::new(packets(4096), packets(2048));
    let _ = socket.bind(67);
    socket
}

fn client() -> dhcpv4::Socket<'static> {
    let mut socket = dhcpv4::Socket::new();
    // Made once for each `Net`, which lives as long as the system: the answer
    // is where the lease's length is read.
    socket.set_receive_packet_buffer(vec![0; ANSWER].leak());
    socket
}
