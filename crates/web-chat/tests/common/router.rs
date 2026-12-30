//! The other end of the cable as a router: a DHCP server, two name servers, and
//! TCP ports that echo, refuse, say nothing or reset.

use std::collections::VecDeque;
use std::rc::Rc;
use std::task::Poll;

use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::Medium;
use smoltcp::socket::{tcp, udp};
use smoltcp::time::Instant;
use smoltcp::wire::{
    DhcpMessageType, DhcpPacket, DhcpRepr, EthernetAddress, IpCidr, IpEndpoint, Ipv4Address,
};
use web_chat::net::{Conn, ConnState, Found};
use web_chat::{Net, Role, Server, State};

use super::{End, Frames, CODE};

pub const ECHO: u16 = 7;
/// Nothing listens: the router answers with a reset.
pub const REFUSED: u16 = 9;
/// Frames to this port are lost.
pub const SILENT: u16 = 81;
/// Accepts, and resets at the first byte.
pub const RESET: u16 = 82;
/// Accepts and then says nothing at all.
pub const QUIET: u16 = 83;

/// A host beyond the router.
pub const FAR: Ipv4Address = Ipv4Address::new(93, 184, 216, 34);

pub fn ip(a: u8, b: u8, c: u8, d: u8) -> Ipv4Address {
    Ipv4Address::new(a, b, c, d)
}

/// What the DHCP server does.
#[derive(Clone)]
pub struct Plan {
    pub address: Ipv4Address,
    pub prefix: u8,
    pub router: Option<Ipv4Address>,
    pub dns: Vec<Ipv4Address>,
    pub lease_s: u32,
    pub silent: bool,
    /// Refuse every request.
    pub nak: bool,
}

impl Plan {
    /// A subnet `10.0.n.0/24` with the router at `.1` and `.2`.
    pub fn subnet(n: u8) -> Plan {
        Plan {
            address: ip(10, 0, n, 50),
            prefix: 24,
            router: Some(ip(10, 0, n, 1)),
            dns: vec![ip(10, 0, n, 1), ip(10, 0, n, 2)],
            lease_s: 3600,
            silent: false,
            nak: false,
        }
    }
}

pub struct Lan {
    pub server: Server<End>,
    pub wire: End,
    pub iface: Interface,
    pub sockets: SocketSet<'static>,
    pub now: u64,
    pub plan: Plan,
    /// Names asked for, with the server asked.
    pub asked: Vec<(String, Ipv4Address)>,
    /// DHCP requests of either kind that came.
    pub dhcp_seen: u32,
    dhcp: SocketHandle,
    dns: SocketHandle,
    tcp: Vec<(u16, SocketHandle)>,
    pub port: u16,
    /// The router alone: no phone at the other end of its wire.
    pub detached: bool,
}

impl Lan {
    pub fn new(role: Role) -> Lan {
        let (a, b): (Frames, Frames) = (Rc::default(), Rc::default());
        let end = |input: &Frames, output: &Frames| End {
            input: input.clone(),
            output: output.clone(),
            lose: 0,
            sent: 0,
        };
        let mut wire = end(&b, &a);
        let mac = EthernetAddress([2, 0x42, 0x4d, 0x4c, 0x4c, 1]);
        let iface = Interface::new(Config::new(mac.into()), &mut wire, Instant::ZERO);
        assert_eq!(
            smoltcp::phy::Device::capabilities(&wire).medium,
            Medium::Ethernet
        );
        let mut sockets = SocketSet::new(vec![]);
        let udp = |port| {
            let buffer =
                || udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 16], vec![0; 16 << 10]);
            let mut s = udp::Socket::new(buffer(), buffer());
            s.bind(port).unwrap();
            s
        };
        let dhcp = sockets.add(udp(67));
        let dns = sockets.add(udp(53));
        let mut tcp = Vec::new();
        for (port, count) in [(ECHO, 5), (RESET, 2), (QUIET, 6)] {
            for _ in 0..count {
                let buffer = || tcp::SocketBuffer::new(vec![0; 32 << 10]);
                let mut s = tcp::Socket::new(buffer(), buffer());
                s.listen(port).unwrap();
                tcp.push((port, sockets.add(s)));
            }
        }
        let mut lan = Lan {
            server: Server::with_role(end(&a, &b), CODE.into(), 7, role),
            wire,
            iface,
            sockets,
            now: 1000,
            plan: Plan::subnet(0),
            asked: Vec::new(),
            dhcp_seen: 0,
            dhcp,
            dns,
            tcp,
            port: 50_000,
            detached: false,
        };
        lan.renumber(Plan::subnet(0));
        lan
    }

    /// The router moves to the subnet of `plan`.
    pub fn renumber(&mut self, plan: Plan) {
        let [a, b, c, _] = plan.address.octets();
        self.iface.update_ip_addrs(|x| {
            x.clear();
            x.push(IpCidr::new(ip(a, b, c, 1).into(), 24)).unwrap();
            x.push(IpCidr::new(ip(a, b, c, 2).into(), 24)).unwrap();
        });
        let routes = self.iface.routes_mut();
        routes.add_default_ipv4_route(ip(a, b, c, 1)).unwrap();
        // Takes what is meant for hosts beyond it.
        self.iface.set_any_ip(true);
        self.plan = plan;
    }

    pub fn net(&mut self) -> &mut Net<End> {
        self.server.net()
    }

    /// Let `ms` pass at once, then move everything on.
    pub fn step_by(&mut self, ms: u64) {
        self.now += ms;
        let t = Instant::from_millis(self.now as i64);
        self.wire
            .input
            .borrow_mut()
            .retain(|f| !is_tcp_to(f, SILENT));
        self.iface.poll(t, &mut self.wire, &mut self.sockets);
        self.serve_dhcp();
        self.serve_dns();
        self.serve_tcp();
        self.iface.poll(t, &mut self.wire, &mut self.sockets);
        if !self.detached {
            self.server.poll_files(self.now, None);
        }
    }

    pub fn step(&mut self) {
        self.step_by(10);
    }

    pub fn pass(&mut self, ms: u64) {
        for _ in 0..ms / 10 {
            self.step();
        }
    }

    /// Time in coarse steps, for leases.
    pub fn wait(&mut self, seconds: u64) {
        for _ in 0..seconds * 2 {
            self.step_by(500);
            for _ in 0..4 {
                self.step_by(0);
            }
        }
    }

    /// Step until `done`, at most a simulated minute and a half.
    pub fn until(&mut self, done: impl Fn(&mut Lan) -> bool) {
        for _ in 0..9000 {
            if done(self) {
                return;
            }
            self.step();
        }
        panic!("never: {:?}", self.server.net().diagnostics());
    }

    pub fn routed() -> Lan {
        let mut lan = Lan::new(Role::Client);
        lan.until(|l| l.net().status() == State::Routed);
        lan
    }

    pub fn resolve(&mut self, name: &str) -> Found {
        for _ in 0..9000 {
            if let Poll::Ready(found) = self.net().resolve(name) {
                return found;
            }
            self.step();
        }
        panic!("no result for {name}");
    }

    /// Connect and wait until it is not connecting any more.
    pub fn connect(&mut self, to: Ipv4Address, port: u16) -> Conn {
        let conn = self.net().connect(to, port).unwrap();
        self.until(|l| l.net().state(conn) != ConnState::Connecting);
        conn
    }

    /// Send all of `data` to an echo and read it back.
    pub fn echo(&mut self, conn: Conn, data: &[u8]) -> Vec<u8> {
        let (mut sent, mut got) = (0, Vec::new());
        let mut piece = [0; 4096];
        for _ in 0..100_000 {
            sent += self.net().send(conn, &data[sent..]);
            self.step();
            loop {
                let n = self.net().receive(conn, &mut piece);
                if n == 0 {
                    break;
                }
                got.extend_from_slice(&piece[..n]);
            }
            if got.len() == data.len() {
                return got;
            }
        }
        panic!("stuck: {sent} sent, {} back", got.len());
    }

    /// The router asks the phone's web server, as a browser on the subnet does.
    pub fn open_page(&mut self, to: Ipv4Address, request: &str) -> SocketHandle {
        let buffer = || tcp::SocketBuffer::new(vec![0; 64 << 10]);
        let mut s = tcp::Socket::new(buffer(), buffer());
        self.port += 1;
        s.connect(self.iface.context(), (to, 80), self.port)
            .unwrap();
        let handle = self.sockets.add(s);
        self.until(|l| l.sockets.get_mut::<tcp::Socket>(handle).can_send());
        let s = self.sockets.get_mut::<tcp::Socket>(handle);
        s.send_slice(request.as_bytes()).unwrap();
        handle
    }

    /// The status and the whole text of the answer on `handle`.
    pub fn answer(&mut self, handle: SocketHandle) -> (u16, String) {
        let mut got: VecDeque<u8> = VecDeque::new();
        for _ in 0..3000 {
            self.step();
            let s = self.sockets.get_mut::<tcp::Socket>(handle);
            while s.can_recv() {
                s.recv(|b| (b.len(), got.extend(b.iter().copied())))
                    .unwrap();
            }
            if !s.may_recv() && !got.is_empty() {
                s.close();
                self.pass(100);
                self.sockets.remove(handle);
                let text = String::from_utf8_lossy(got.make_contiguous()).into_owned();
                return (text[9..12].parse().unwrap(), text);
            }
        }
        panic!("no answer");
    }

    pub fn get(&mut self, host: &str, path: &str, extra: &str) -> (u16, String) {
        self.request("GET", host, path, extra, "")
    }

    pub fn request(
        &mut self,
        method: &str,
        host: &str,
        path: &str,
        extra: &str,
        body: &str,
    ) -> (u16, String) {
        let to = self.net().address().unwrap();
        let request = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\n{extra}\r\n{body}");
        let h = self.open_page(to, &request);
        self.answer(h)
    }

    fn serve_dhcp(&mut self) {
        let socket = self.sockets.get_mut::<udp::Socket>(self.dhcp);
        while let Ok((packet, _)) = socket.recv() {
            let packet = DhcpPacket::new_checked(packet).unwrap();
            let ask = DhcpRepr::parse(&packet).unwrap();
            self.dhcp_seen += 1;
            let plan = &self.plan;
            if plan.silent {
                continue;
            }
            let [a, b, c, _] = plan.address.octets();
            let me = ip(a, b, c, 1);
            let kind = match ask.message_type {
                DhcpMessageType::Discover => DhcpMessageType::Offer,
                _ if plan.nak => DhcpMessageType::Nak,
                _ => DhcpMessageType::Ack,
            };
            let mask = u32::MAX << (32 - u32::from(plan.prefix));
            let reply = DhcpRepr {
                message_type: kind,
                transaction_id: ask.transaction_id,
                secs: 0,
                client_hardware_address: ask.client_hardware_address,
                client_ip: Ipv4Address::UNSPECIFIED,
                your_ip: plan.address,
                server_ip: me,
                router: plan.router,
                subnet_mask: Some(Ipv4Address::from_bits(mask)),
                relay_agent_ip: Ipv4Address::UNSPECIFIED,
                broadcast: true,
                requested_ip: None,
                client_identifier: None,
                server_identifier: Some(me),
                parameter_request_list: None,
                dns_servers: Some(plan.dns.iter().copied().collect()),
                max_size: None,
                lease_duration: Some(plan.lease_s),
                renew_duration: None,
                rebind_duration: None,
                additional_options: &[],
            };
            let mut out = vec![0; reply.buffer_len()];
            reply
                .emit(&mut DhcpPacket::new_unchecked(&mut out[..]))
                .unwrap();
            let to = IpEndpoint::new(Ipv4Address::BROADCAST.into(), 68);
            let to: udp::UdpMetadata = to.into();
            let meta = udp::UdpMetadata {
                local_address: Some(me.into()),
                ..to
            };
            socket.send_slice(&out, meta).unwrap();
        }
    }

    fn serve_dns(&mut self) {
        let socket = self.sockets.get_mut::<udp::Socket>(self.dns);
        while let Ok((packet, from)) = socket.recv() {
            let question = packet.to_vec();
            let name = name_of(&question);
            let to = from.local_address.unwrap();
            let smoltcp::wire::IpAddress::Ipv4(server) = to;
            self.asked.push((name.clone(), server));
            let first = server.octets()[3] == 1;
            for reply in replies(&name, &question, first) {
                let mut meta = udp::UdpMetadata::from(from.endpoint);
                meta.local_address = Some(to);
                socket.send_slice(&reply, meta).unwrap();
            }
        }
    }

    fn serve_tcp(&mut self) {
        for &(port, handle) in &self.tcp {
            let s = self.sockets.get_mut::<tcp::Socket>(handle);
            match port {
                ECHO => {
                    while s.can_recv() && s.can_send() {
                        let mut piece = [0; 4096];
                        let room = s.send_capacity() - s.send_queue();
                        let n = s.recv_slice(&mut piece[..room.min(4096)]).unwrap();
                        s.send_slice(&piece[..n]).unwrap();
                    }
                }
                RESET if s.can_recv() => {
                    s.abort();
                    // Listen again only once the reset has gone.
                    continue;
                }
                _ => {}
            }
            // The other side ended: end too, and listen again.
            if s.state() == tcp::State::CloseWait && s.send_queue() == 0 {
                s.close();
            }
            if matches!(s.state(), tcp::State::Closed | tcp::State::TimeWait) {
                s.abort();
                s.listen(port).unwrap();
            }
        }
    }
}

/// Whether an Ethernet frame carries TCP to `port`.
fn is_tcp_to(f: &[u8], port: u16) -> bool {
    f.len() > 38 && f[12..14] == [8, 0] && f[23] == 6 && f[36..38] == port.to_be_bytes()
}

fn name_of(question: &[u8]) -> String {
    let mut at = 12;
    let mut labels = Vec::new();
    while question[at] != 0 {
        let n = usize::from(question[at]);
        labels.push(String::from_utf8_lossy(&question[at + 1..at + 1 + n]).into_owned());
        at += 1 + n;
    }
    labels.join(".")
}

/// An answer with `records` records after the question.
fn answer(question: &[u8], flags: u16, records: u16, body: &[u8]) -> Vec<u8> {
    let mut m = question.to_vec();
    m[2..4].copy_from_slice(&flags.to_be_bytes());
    m[6..8].copy_from_slice(&records.to_be_bytes());
    m.extend_from_slice(body);
    m
}

fn record(owner: &[u8], kind: u16, ttl: u32, data: &[u8]) -> Vec<u8> {
    let mut r = owner.to_vec();
    r.extend(kind.to_be_bytes());
    r.extend(1u16.to_be_bytes());
    r.extend(ttl.to_be_bytes());
    r.extend((data.len() as u16).to_be_bytes());
    r.extend_from_slice(data);
    r
}

/// The datagrams that answer a question, by the first label of the name.
fn replies(name: &str, q: &[u8], first: bool) -> Vec<Vec<u8>> {
    const OK: u16 = 0x8180;
    let same: &[u8] = &[0xc0, 12];
    let a = |ttl| record(same, 1, ttl, &FAR.octets());
    let good = answer(q, OK, 1, &a(60));
    let label = name.split('.').next().unwrap();
    match label {
        "alias" => {
            let target = b"\x04real\x04test\x00";
            let mut body = record(same, 5, 300, target);
            body.extend(record(target, 1, 300, &FAR.octets()));
            vec![answer(q, OK, 2, &body)]
        }
        "none" => vec![answer(q, 0x8183, 0, &[])],
        "zero" => vec![answer(q, OK, 1, &a(0))],
        "forever" => vec![answer(q, OK, 1, &a(1_000_000))],
        "malformed" => vec![answer(q, OK, 3, &a(60))],
        "short" => vec![good[..good.len() - 3].to_vec()],
        "truncated" => vec![answer(q, 0x8380, 0, &[])],
        "loop" => {
            let here = [0xc0, q.len() as u8];
            vec![answer(q, OK, 1, &record(&here, 1, 60, &FAR.octets()))]
        }
        "wrongid" => {
            let mut wrong = good.clone();
            wrong[0] ^= 0xff;
            vec![wrong]
        }
        "forged" => {
            let mut wrong = answer(q, OK, 1, &record(same, 1, 60, &[6, 6, 6, 6]));
            wrong[1] ^= 1;
            vec![wrong, good]
        }
        "silent" => vec![],
        "second" if first => vec![],
        "servfail" if first => vec![answer(q, 0x8182, 0, &[])],
        _ => vec![good],
    }
}
