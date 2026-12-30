//! The second interface, over a radio that is an Ethernet network with a DHCP
//! server, name servers, echo ports and a web server. The phone meanwhile
//! serves a computer at the other end of its cable, as usual.

mod common;
#[path = "../../model-store/tests/support/mod.rs"]
mod support;

use std::cell::RefCell;
use std::rc::Rc;
use std::task::Poll;

use common::router::{Lan, Plan, ECHO, FAR};
use common::{Frames, CODE};
use file_share::ram::{Limits, RamVolume};
use net_download::State as Download;
use net_fetch::Fetcher;
use net_tls::{NoRandom, Random};
use smoltcp::phy::ChecksumCapabilities;
use smoltcp::socket::{tcp, udp};
use smoltcp::wire::{
    EthernetAddress, EthernetFrame, EthernetProtocol, IpCidr, IpProtocol, Ipv4Address, Ipv4Packet,
    Ipv4Repr, TcpControl, TcpPacket, TcpRepr, TcpSeqNumber, UdpPacket, UdpRepr,
};
use web_chat::net::{wifi_interface, Conn, ConnError, ConnState, Fault, SharedRadio, PHONE_IP};
use web_chat::{v1, Role, State};
use wlan::radio::{Radio, Seen, Status};
use wlan::rsn::Security;
use wlan::{Mac, Password, Ssid};

const MAC: Mac = Mac([2, 9, 9, 9, 9, 9]);
const HOME: Ipv4Address = Ipv4Address::new(10, 0, 1, 1);
const AIR: Ipv4Address = Ipv4Address::new(10, 0, 1, 50);

#[derive(Default)]
struct Air {
    up: bool,
    /// No broadcast reaches the phone, as on the real one.
    deaf: bool,
    /// Every third frame finds the radio full, once.
    crowded: bool,
    offered: usize,
    to_phone: Frames,
    from_phone: Frames,
    /// Every frame the phone ever sent.
    sent: Vec<Vec<u8>>,
}

struct Fake(Rc<RefCell<Air>>);

impl Radio for Fake {
    fn status(&self) -> Status {
        match self.0.borrow().up {
            true => Status::Up,
            false => Status::Idle,
        }
    }
    fn mac(&self) -> Option<Mac> {
        Some(MAC)
    }
    fn turn_on(&mut self, _: [u8; 2]) {}
    fn turn_off(&mut self) {}
    fn scan(&mut self) {}
    fn seen(&self) -> Vec<Seen> {
        Vec::new()
    }
    fn join(&mut self, _: Ssid, _: Option<Password>, _: Security) {}
    fn leave(&mut self) {}
    fn poll(&mut self, _: u64) {}
    fn send(&mut self, frame: &[u8]) -> bool {
        let mut air = self.0.borrow_mut();
        air.offered += 1;
        if air.crowded && air.offered.is_multiple_of(3) {
            return false;
        }
        air.sent.push(frame.to_vec());
        air.from_phone.borrow_mut().push_back(frame.to_vec());
        true
    }
    fn receive(&mut self) -> Option<Vec<u8>> {
        let air = self.0.borrow();
        let mut frames = air.to_phone.borrow_mut();
        loop {
            let frame = frames.pop_front()?;
            if !(air.deaf && frame.starts_with(&[0xff; 6])) {
                return Some(frame);
            }
        }
    }
}

struct Both {
    /// The phone, and the computer on its cable.
    phone: Lan,
    /// The home network behind the radio.
    home: Lan,
    air: Rc<RefCell<Air>>,
}

impl Both {
    fn new() -> Both {
        let mut phone = Lan::new(Role::Standalone);
        let mut home = Lan::new(Role::Standalone);
        phone.iface.update_ip_addrs(|a| {
            a.clear();
            let computer = common::router::ip(192, 168, 77, 2);
            a.push(IpCidr::new(computer.into(), 24)).unwrap();
        });
        home.detached = true;
        home.renumber(Plan::subnet(1));
        let air = Rc::new(RefCell::new(Air {
            to_phone: home.wire.output.clone(),
            from_phone: home.wire.input.clone(),
            ..Air::default()
        }));
        let radio = SharedRadio::new(Box::new(Fake(air.clone())));
        phone.net().attach_wifi(wifi_interface(radio, 11));
        Both { phone, home, air }
    }

    fn step(&mut self) {
        self.home.step();
        self.phone.step();
    }

    fn pass(&mut self, ms: u64) {
        for _ in 0..ms / 10 {
            self.step();
        }
    }

    fn until(&mut self, done: impl Fn(&mut Both) -> bool) {
        for _ in 0..9000 {
            if done(self) {
                return;
            }
            self.step();
        }
        panic!("never: {:?}", self.phone.net().diagnostics());
    }

    fn join(&mut self) {
        self.air.borrow_mut().up = true;
        self.until(|b| b.phone.net().outbound_status() == State::Routed);
    }

    fn joined() -> Both {
        let mut both = Both::new();
        both.join();
        both
    }

    fn connect(&mut self, to: Ipv4Address, port: u16) -> Conn {
        let conn = self.phone.net().connect(to, port).unwrap();
        self.until(|b| b.phone.net().state(conn) != ConnState::Connecting);
        conn
    }

    fn echo(&mut self, conn: Conn, data: &[u8]) -> Vec<u8> {
        let (mut sent, mut got) = (0, Vec::new());
        let mut piece = [0; 4096];
        for _ in 0..20_000 {
            sent += self.phone.net().send(conn, &data[sent..]);
            self.step();
            loop {
                let n = self.phone.net().receive(conn, &mut piece);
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
}

#[test]
fn nothing_uses_it_before_it_has_a_lease() {
    let mut b = Both::new();
    b.pass(500);
    assert_eq!(b.phone.net().outbound_interface(), "cable");
    assert_eq!(
        b.phone.net().connect(FAR, ECHO),
        Err(ConnError::Unreachable)
    );
    assert!(b.air.borrow().sent.is_empty());
}

#[test]
fn a_lease_gives_the_way_out_and_is_named() {
    let mut b = Both::joined();
    assert_eq!(b.home.dhcp_seen, 2);
    assert_eq!(b.phone.net().wifi().unwrap().address(), Some(AIR));
    // The cable's addresses stay what the page is served at.
    assert_eq!(b.phone.net().address(), Some(PHONE_IP));
    let d = b.phone.net().diagnostics();
    assert_eq!((d.interface, d.state), ("wifi", State::LocalReady));
    assert!(d
        .json()
        .contains(r#""interface":"wifi","wifi_state":"routed","wifi_address":"10.0.1.50""#));

    let conn = b.connect(FAR, ECHO);
    let data: Vec<u8> = (0..40_000u32).map(|i| i as u8).collect();
    assert_eq!(b.echo(conn, &data), data);
    // The hardware address is the radio's.
    assert!(b.air.borrow().sent.iter().all(|f| f[6..12] == MAC.0));

    let found = loop {
        match b.phone.net().resolve("a.test") {
            Poll::Ready(found) => break found,
            Poll::Pending => b.step(),
        }
    };
    assert_eq!(found, Ok(vec![FAR]));
    assert!(b.phone.asked.is_empty() && !b.home.asked.is_empty());

    assert!(!b.phone.net().internet_ready());
    b.phone.net().mark_verified_on(conn);
    assert!(b.phone.net().internet_ready());
}

#[test]
fn a_neighbour_on_the_cable_stays_on_the_cable() {
    let mut b = Both::joined();
    let before = b.air.borrow().sent.len();
    let conn = b.connect(common::router::ip(192, 168, 77, 2), ECHO);
    // Whatever becomes of it, it did not go by air.
    b.pass(200);
    b.phone.net().abort(conn);
    let air = b.air.borrow();
    assert!(air.sent[before..].iter().all(|f| f[12..14] != [8, 0]));
}

/// An IPv4 frame to the phone's radio.
fn ipv4(from: Ipv4Address, to: Ipv4Address, protocol: u8, inner: &[u8]) -> Vec<u8> {
    let mut f = MAC.0.to_vec();
    f.extend_from_slice(&[2, 1, 1, 1, 1, 1, 8, 0]);
    let length = (20 + inner.len()) as u16;
    f.extend_from_slice(&[0x45, 0]);
    f.extend_from_slice(&length.to_be_bytes());
    f.extend_from_slice(&[0, 0, 0, 0, 64, protocol, 0, 0]);
    f.extend_from_slice(&from.octets());
    f.extend_from_slice(&to.octets());
    f.extend_from_slice(inner);
    let sum: u32 = f[14..34]
        .chunks(2)
        .map(|w| u32::from(u16::from_be_bytes([w[0], w[1]])))
        .sum();
    let sum = !((sum & 0xffff) + (sum >> 16)) as u16;
    f[24..26].copy_from_slice(&sum.to_be_bytes());
    f
}

/// What the phone sent by air since `from` other than address resolution and
/// its own DHCP client's.
fn answers(air: &Air, from: usize) -> Vec<&Vec<u8>> {
    air.sent[from..]
        .iter()
        .filter(|f| f[12..14] == [8, 0])
        .filter(|f| !(f[23] == 17 && f[34..36] == [0, 68]))
        .collect()
}

#[test]
fn nothing_served_over_the_cable_answers_over_wifi() {
    let mut b = Both::joined();
    let sent = b.air.borrow().sent.len();
    let mut probes = Vec::new();
    // The page, files, WebDAV and the API are all port 80; the others are what
    // a scan would try. Both of the phone's addresses, from the home network.
    for (i, to) in [AIR, PHONE_IP].into_iter().enumerate() {
        for (j, port) in [80, 8080, 443, 445, 22, 67].into_iter().enumerate() {
            let buffer = || tcp::SocketBuffer::new(vec![0; 1024]);
            let mut s = tcp::Socket::new(buffer(), buffer());
            let from = 40_000 + (10 * i + j) as u16;
            s.connect(b.home.iface.context(), (to, port), from).unwrap();
            probes.push(b.home.sockets.add(s));
        }
    }
    // A DHCP question, a name question, a stray datagram and a ping.
    let buffer = || udp::PacketBuffer::new(vec![udp::PacketMetadata::EMPTY; 8], vec![0; 4096]);
    let mut s = udp::Socket::new(buffer(), buffer());
    s.bind(68).unwrap();
    for to in [AIR, Ipv4Address::BROADCAST] {
        for port in [67, 53, 80, 5353] {
            s.send_slice(&[1; 300], (to, port)).unwrap();
        }
    }
    b.home.sockets.add(s);
    // A ping, as the router would hand it over.
    let mut echo = [8, 0, 0, 0, 0, 7, 0, 1];
    let sum = !(0x0800u16 + 7 + 1);
    echo[2..4].copy_from_slice(&sum.to_be_bytes());
    let ping = ipv4(HOME, AIR, 1, &echo);
    b.air.borrow().to_phone.borrow_mut().push_back(ping);

    b.pass(5_000);
    for probe in probes {
        let s = b.home.sockets.get::<tcp::Socket>(probe);
        assert_eq!(s.state(), tcp::State::SynSent, "{:?}", s.remote_endpoint());
    }
    let air = b.air.borrow();
    assert!(answers(&air, sent).is_empty(), "{:?}", answers(&air, sent));
}

#[test]
fn a_frame_of_one_side_never_comes_out_of_the_other() {
    let mut b = Both::joined();
    // A datagram for a third party, handed to the phone to pass on. From a
    // name server's port, so that it is let in as far as routing.
    let udp = [0, 53, 0x30, 0x39, 0, 12, 0, 0, 0xde, 0xad, 0xbe, 0xef];
    let third = common::router::ip(10, 9, 9, 9);
    let computer = common::router::ip(192, 168, 77, 2);
    let marked = |f: &Vec<u8>| f.windows(4).any(|w| w == [0xde, 0xad, 0xbe, 0xef]);
    let inward = ipv4(third, computer, 17, &udp);
    b.air.borrow().to_phone.borrow_mut().push_back(inward);
    let mut outward = ipv4(computer, HOME, 17, &udp);
    outward[..6].copy_from_slice(&[2, 0x42, 0x4d, 0x4c, 0x4c, 2]);
    b.phone.wire.output.borrow_mut().push_back(outward);
    let cable = b.phone.wire.input.clone();
    for _ in 0..100 {
        b.phone.step_by(10);
        assert!(!cable.borrow().iter().any(marked));
        cable.borrow_mut().clear();
    }
    assert!(!b.air.borrow().sent.iter().any(marked));
}

#[test]
fn losing_the_radio_ends_its_connections_and_it_comes_back() {
    let mut b = Both::joined();
    let conn = b.connect(FAR, ECHO);
    b.phone.net().mark_verified_on(conn);
    b.air.borrow_mut().up = false;
    b.pass(100);
    let lost = ConnState::Failed(ConnError::LinkLost);
    assert_eq!(b.phone.net().state(conn), lost);
    assert_eq!(b.phone.net().outbound_interface(), "cable");
    assert!(!b.phone.net().internet_ready());
    assert_eq!(b.phone.net().wifi().unwrap().address(), None);
    b.join();
    assert!(!b.phone.net().internet_ready());
    let conn2 = b.connect(FAR, ECHO);
    assert_eq!(b.echo(conn2, b"again"), b"again");
    assert_eq!(b.phone.net().state(conn), lost);
    b.phone.net().abort(conn);
}

struct NoEntropy;
impl Random for NoEntropy {
    fn fill(&mut self, _: &mut [u8]) -> Result<(), NoRandom> {
        Err(NoRandom)
    }
}

/// A file at `/m.gguf` on the home router, with ranges. Answers one request on
/// each connection.
fn serve(b: &mut Both, socket: smoltcp::iface::SocketHandle, file: &[u8], out: &mut Vec<u8>) {
    let s = b.home.sockets.get_mut::<tcp::Socket>(socket);
    if s.can_recv() && out.is_empty() {
        let head = s.recv(|d| (d.len(), String::from_utf8_lossy(d).to_lowercase()));
        let head = head.unwrap();
        let range = head.lines().find_map(|l| l.strip_prefix("range: bytes="));
        let (from, to) = match range.and_then(|r| r.trim().split_once('-')) {
            Some((a, b)) => (
                a.parse().unwrap(),
                b.parse().map_or(file.len(), |b: usize| b + 1),
            ),
            None => (0, file.len()),
        };
        let status = match range {
            Some(_) => format!(
                "206 Part\r\nContent-Range: bytes {from}-{}/{}",
                to - 1,
                file.len()
            ),
            None => "200 OK".into(),
        };
        out.extend_from_slice(
            format!(
                "HTTP/1.1 {status}\r\nETag: \"v1\"\r\nAccept-Ranges: bytes\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                to - from
            )
            .as_bytes(),
        );
        out.extend_from_slice(&file[from..to]);
    }
    if !out.is_empty() && s.can_send() {
        let n = s.send_slice(out).unwrap();
        out.drain(..n);
        if out.is_empty() {
            s.close();
        }
    }
    if matches!(s.state(), tcp::State::Closed | tcp::State::TimeWait) {
        out.clear();
        s.abort();
        s.listen(80).unwrap();
    }
}

#[test]
fn a_download_over_wifi_goes_on_after_the_radio_was_lost() {
    let mut b = Both::joined();
    let mut file = support::synthetic_model();
    file.resize(600_000, 0);
    let buffer = |n| tcp::SocketBuffer::new(vec![0; n]);
    let mut s = tcp::Socket::new(buffer(4096), buffer(8192));
    s.listen(80).unwrap();
    let socket = b.home.sockets.add(s);
    let mut out = Vec::new();
    let mut volume = RamVolume::new(Limits::new(64 << 20));
    let mut fetcher = Fetcher::default();
    let start = format!("start\nhttp://{HOME}/m.gguf\n\n");
    fetcher.command(&start, &mut volume, b.phone.now).unwrap();
    let mut lost = false;
    for _ in 0..60_000 {
        serve(&mut b, socket, &file, &mut out);
        b.step();
        let now = b.phone.now;
        fetcher.turn(b.phone.net(), &mut NoEntropy, &mut volume, now);
        if fetcher.state() == Download::Ready {
            fetcher.command("go", &mut volume, now).unwrap();
        }
        let json = fetcher.json("", now);
        if !lost && json.contains("\"bytes\":") && !json.contains("\"bytes\":0,") {
            lost = true;
            b.air.borrow_mut().up = false;
            for _ in 0..50 {
                b.step();
                let now = b.phone.now;
                fetcher.turn(b.phone.net(), &mut NoEntropy, &mut volume, now);
            }
            assert_ne!(fetcher.state(), Download::Done);
            b.air.borrow_mut().up = true;
            // The server gives up the dead connection: the phone resets
            // nothing it no longer knows, and this server has one socket.
            b.home.sockets.get_mut::<tcp::Socket<'_>>(socket).abort();
        }
        if fetcher.state() == Download::Done {
            assert!(lost);
            return;
        }
    }
    let now = b.phone.now;
    panic!("never done: {} lost={lost}", fetcher.json("", now));
}

#[test]
fn the_page_is_still_served_on_the_cable_with_wifi_up() {
    let mut b = Both::joined();
    let request =
        format!("GET /api/network HTTP/1.1\r\nHost: {PHONE_IP}\r\nX-Code: {CODE}\r\n\r\n");
    b.phone.wire.output.borrow_mut().clear();
    let handle = b.phone.open_page(PHONE_IP, &request);
    let (status, text) = b.phone.answer(handle);
    assert_eq!(status, 200, "{text}");
    assert!(text.contains(r#""interface":"wifi""#), "{text}");
}

/// An IPv4 frame to the phone from the home router, checksums and all.
fn unasked(next_header: IpProtocol, segment: &[u8]) -> Vec<u8> {
    let checks = ChecksumCapabilities::default();
    let ip = Ipv4Repr {
        src_addr: HOME,
        dst_addr: AIR,
        next_header,
        payload_len: segment.len(),
        hop_limit: 64,
    };
    let mut frame = vec![0; 14 + ip.buffer_len() + segment.len()];
    let mut eth = EthernetFrame::new_unchecked(&mut frame[..]);
    eth.set_dst_addr(EthernetAddress(MAC.0));
    eth.set_src_addr(EthernetAddress([2, 1, 1, 1, 1, 1]));
    eth.set_ethertype(EthernetProtocol::Ipv4);
    let mut packet = Ipv4Packet::new_unchecked(eth.payload_mut());
    ip.emit(&mut packet, &checks);
    packet.payload_mut().copy_from_slice(segment);
    frame
}

/// Sends it, and returns the IP packets the phone answered with.
fn probe(frame: &[u8]) -> Vec<Vec<u8>> {
    let mut b = Both::joined();
    b.pass(2000);
    let before = b.air.borrow().sent.len();
    // Twice: the first may only make the stack ask for the router's address.
    for _ in 0..2 {
        b.air
            .borrow()
            .to_phone
            .borrow_mut()
            .push_back(frame.to_vec());
        b.pass(100);
    }
    let sent = b.air.borrow().sent[before..].to_vec();
    sent.into_iter()
        .filter(|f| f.get(12..14) == Some(&[8, 0]))
        .collect()
}

#[test]
fn a_datagram_from_port_53_or_67_to_a_closed_port_is_not_answered() {
    for from in [53, 67] {
        let udp = UdpRepr {
            src_port: from,
            dst_port: 4444,
        };
        let mut segment = vec![0; udp.header_len() + 1];
        udp.emit(
            &mut UdpPacket::new_unchecked(&mut segment[..]),
            &HOME.into(),
            &AIR.into(),
            1,
            |b| b[0] = 0,
            &ChecksumCapabilities::default(),
        );
        assert!(probe(&unasked(IpProtocol::Udp, &segment)).is_empty());
    }
}

#[test]
fn a_segment_of_no_connection_of_ours_gets_no_reset() {
    let tcp = TcpRepr {
        src_port: 80,
        dst_port: 4444,
        control: TcpControl::None,
        seq_number: TcpSeqNumber(1),
        ack_number: Some(TcpSeqNumber(1)),
        window_len: 100,
        window_scale: None,
        max_seg_size: None,
        sack_permitted: false,
        sack_ranges: [None; 3],
        timestamp: None,
        payload: &[],
    };
    let mut segment = vec![0; tcp.buffer_len()];
    tcp.emit(
        &mut TcpPacket::new_unchecked(&mut segment[..]),
        &HOME.into(),
        &AIR.into(),
        &ChecksumCapabilities::default(),
    );
    assert!(probe(&unasked(IpProtocol::Tcp, &segment)).is_empty());
}

#[test]
fn a_lease_on_the_cables_subnet_is_refused() {
    let mut b = Both::new();
    b.home.renumber(Plan {
        address: Ipv4Address::new(192, 168, 77, 50),
        router: Some(Ipv4Address::new(192, 168, 77, 9)),
        dns: vec![Ipv4Address::new(192, 168, 77, 9)],
        ..Plan::subnet(0)
    });
    b.air.borrow_mut().up = true;
    b.until(|b| b.phone.net().wifi().unwrap().fault() == Some(Fault::CableSubnet));
    assert_eq!(b.phone.net().wifi().unwrap().address(), None);
    assert_eq!(b.phone.net().outbound_interface(), "cable");
    let before = b.air.borrow().sent.len();
    let _ = b.phone.net().connect(Ipv4Address::new(192, 168, 77, 2), 80);
    b.pass(100);
    assert_eq!(b.air.borrow().sent.len(), before);
}

/// A model that says what it was asked.
struct Echo;

impl v1::Model for Echo {
    fn get(&mut self, route: &v1::Route) -> Result<String, v1::ApiError> {
        Ok(format!("{route:?}"))
    }
    fn post(&mut self, _: &v1::Route, body: &[u8]) -> Result<v1::JobId, v1::ApiError> {
        Ok(v1::JobId(body.len() as u64))
    }
    fn take(&mut self, id: v1::JobId) -> Option<v1::ApiPart> {
        Some(v1::ApiPart {
            head: Some(v1::ApiHead {
                status: 200,
                content_type: "application/json",
                retry_after: None,
            }),
            body: format!("asked {}", id.0).into(),
            end: true,
        })
    }
    fn cancel(&mut self, _: v1::JobId) {}
}

/// The code of the page over Wi-Fi; the cable's is [`CODE`].
const AIR_CODE: &str = "271828";

impl Both {
    /// What a device of the home network gets for `request`.
    fn home_gets(&mut self, request: &str) -> (u16, String) {
        let h = self.dial(AIR, 80);
        self.until(|b| b.home.sockets.get::<tcp::Socket>(h).can_send());
        let s = self.home.sockets.get_mut::<tcp::Socket>(h);
        s.send_slice(request.as_bytes()).unwrap();
        self.read_home(h)
    }

    fn dial(&mut self, to: Ipv4Address, port: u16) -> smoltcp::iface::SocketHandle {
        let buffer = || tcp::SocketBuffer::new(vec![0; 64 << 10]);
        let mut s = tcp::Socket::new(buffer(), buffer());
        self.home.port += 1;
        s.connect(self.home.iface.context(), (to, port), self.home.port)
            .unwrap();
        self.home.sockets.add(s)
    }

    fn read_home(&mut self, h: smoltcp::iface::SocketHandle) -> (u16, String) {
        let mut got = Vec::new();
        for _ in 0..3000 {
            self.step();
            self.phone.server.serve_api(&mut Echo, self.phone.now);
            // The phone's person changes nothing here: it is only shown.
            if let Some((ticket, ask)) = self.phone.server.take() {
                let now = self.phone.now;
                let said = format!("{ask:?}");
                self.phone.server.answer(ticket, 200, &said, now);
            }
            let s = self.home.sockets.get_mut::<tcp::Socket>(h);
            while s.can_recv() {
                s.recv(|b| (b.len(), got.extend_from_slice(b))).unwrap();
            }
            if !s.may_recv() && !got.is_empty() {
                s.close();
                self.pass(100);
                let text = String::from_utf8(got).unwrap();
                return (text[9..12].parse().unwrap(), text);
            }
        }
        panic!("no answer");
    }

    fn serving() -> Both {
        let mut b = Both::joined();
        assert!(b.phone.server.serve_air(Some(AIR_CODE.into())));
        b.pass(50);
        b
    }
}

fn air(method: &str, path: &str, extra: &str, body: &str) -> String {
    let length = body.len();
    format!(
        "{method} {path} HTTP/1.1\r\nHost: {AIR}\r\n{extra}Content-Length: {length}\r\n\r\n{body}"
    )
}

#[test]
fn wifi_gets_the_settings_and_nothing_else() {
    let mut b = Both::serving();
    let code = format!("X-Code: {AIR_CODE}\r\n");
    let (status, page) = b.home_gets(&air("GET", "/", "", ""));
    assert_eq!(status, 200);
    assert!(page.contains("<html lang=\"en\" data-only=\"settings\">"));
    let (status, got) = b.home_gets(&air("GET", "/api/settings", &code, ""));
    assert!(status == 200 && got.ends_with("Settings(None)"), "{got}");
    let (status, got) = b.home_gets(&air("POST", "/api/settings", &code, "top_k=5"));
    assert!(
        status == 200 && got.ends_with("Settings(Some(\"top_k=5\"))"),
        "{got}"
    );
    // With the right code too, there is no more.
    for (method, path) in [
        ("GET", "/api/chat"),
        ("GET", "/api/chats"),
        ("GET", "/api/health"),
        ("GET", "/api/network"),
        ("GET", "/api/key"),
        ("POST", "/api/key"),
        ("POST", "/api/send"),
        ("POST", "/api/reboot"),
        ("POST", "/api/context"),
        ("POST", "/api/stop"),
        ("GET", "/api/files"),
        ("GET", "/api/files/download?path=a&ticket=0000000000000000"),
        ("PUT", "/api/files/upload?path=a"),
        ("PROPFIND", "/dav/"),
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
        ("PUT", "/api/settings"),
    ] {
        let extra = format!("{code}Authorization: Bearer {AIR_CODE}\r\n");
        let (status, _) = b.home_gets(&air(method, path, &extra, ""));
        // Some are no request that this server knows at all.
        assert!(matches!(status, 404 | 405), "{method} {path}: {status}");
    }
    assert!(!b.phone.server.take_stop());
}

#[test]
fn wifi_has_a_code_and_guesses_of_its_own() {
    let mut b = Both::serving();
    let with = |code: &str| air("GET", "/api/settings", &format!("X-Code: {code}\r\n"), "");
    assert_eq!(b.home_gets(&air("GET", "/api/settings", "", "")).0, 401);
    // The cable's code is worth nothing here, nor this one there.
    for _ in 0..5 {
        assert_eq!(b.home_gets(&with(CODE)).0, 401);
    }
    assert_eq!(b.home_gets(&with(AIR_CODE)).0, 429);
    let host = PHONE_IP.to_string();
    let cable = |code: &str| format!("X-Code: {code}\r\n");
    assert_eq!(b.phone.get(&host, "/api/network", &cable(CODE)).0, 200);
    assert_eq!(b.phone.get(&host, "/api/network", &cable(AIR_CODE)).0, 401);
    b.pass(60_000);
    assert_eq!(b.home_gets(&with(AIR_CODE)).0, 200);

    let code = format!("X-Code: {AIR_CODE}\r\n");
    let foreign = format!("{code}Origin: http://evil.example\r\n");
    assert_eq!(
        b.home_gets(&air("POST", "/api/settings", &foreign, "")).0,
        403
    );
    let other = with(AIR_CODE).replace(&AIR.to_string(), "evil.example");
    assert_eq!(b.home_gets(&other).0, 421);
    let long = "a".repeat(5000);
    assert_eq!(
        b.home_gets(&air("POST", "/api/settings", &code, &long)).0,
        413
    );
}

#[test]
fn only_neighbours_reach_the_page_and_only_its_port() {
    let mut b = Both::serving();
    let sent = b.air.borrow().sent.len();
    // Opens of a connection as frames: from beyond the router, from the
    // phone's own address, to everyone, and to another port.
    let open = |from, to, port: u16| {
        let tcp = TcpRepr {
            src_port: 45_000,
            dst_port: port,
            control: TcpControl::Syn,
            seq_number: TcpSeqNumber(1),
            ack_number: None,
            window_len: 1000,
            window_scale: None,
            max_seg_size: Some(1000),
            sack_permitted: false,
            sack_ranges: [None; 3],
            timestamp: None,
            payload: &[],
        };
        let mut bytes = vec![0; tcp.buffer_len()];
        let mut packet = TcpPacket::new_unchecked(&mut bytes);
        let sums = ChecksumCapabilities::default();
        tcp.emit(
            &mut packet,
            &Ipv4Address::into(from),
            &Ipv4Address::into(to),
            &sums,
        );
        ipv4(from, to, 6, &bytes)
    };
    let everyone = common::router::ip(10, 0, 1, 255);
    for frame in [
        open(FAR, AIR, 80),
        open(AIR, AIR, 80),
        open(HOME, everyone, 80),
        open(HOME, PHONE_IP, 80),
        open(HOME, AIR, 443),
        open(HOME, AIR, 67),
    ] {
        b.air.borrow().to_phone.borrow_mut().push_back(frame);
    }
    b.pass(2_000);
    assert!(answers(&b.air.borrow(), sent).is_empty());
    // The same frame from a neighbour is answered: the test can see one.
    let near = open(common::router::ip(10, 0, 1, 7), AIR, 80);
    b.air.borrow().to_phone.borrow_mut().push_back(near);
    b.pass(100);
    b.pass(100);
    let arp = |f: &Vec<u8>| f[12..14] == [8, 6];
    let air = b.air.borrow();
    assert!(!answers(&air, sent).is_empty() || air.sent[sent..].iter().any(arp));
}

#[test]
fn the_page_is_gone_from_wifi_when_it_is_turned_off() {
    let mut b = Both::serving();
    let waiting = b.dial(AIR, 80);
    b.until(|b| b.home.sockets.get::<tcp::Socket>(waiting).can_send());
    assert!(b.phone.server.serve_air(None));
    let sent = b.air.borrow().sent.len();
    let late = b.dial(AIR, 80);
    b.pass(3_000);
    let state = b.home.sockets.get::<tcp::Socket>(late).state();
    assert_eq!(state, tcp::State::SynSent);
    assert!(answers(&b.air.borrow(), sent).is_empty());
    // On again, with another code; the old one is over. The cable never saw it.
    b.phone.server.serve_air(Some("314159".into()));
    let old = air(
        "GET",
        "/api/settings",
        &format!("X-Code: {AIR_CODE}\r\n"),
        "",
    );
    assert_eq!(b.home_gets(&old).0, 401);
    assert_eq!(b.home_gets(&old.replace(AIR_CODE, "314159")).0, 200);
    let host = PHONE_IP.to_string();
    assert_eq!(b.phone.get(&host, "/", "").0, 200);
}

#[test]
fn the_page_comes_back_with_the_radio() {
    let mut b = Both::serving();
    b.air.borrow_mut().up = false;
    b.pass(100);
    b.join();
    assert_eq!(b.home_gets(&air("GET", "/", "", "")).0, 200);
    let mut none = Lan::new(Role::Standalone);
    assert!(!none.server.serve_air(Some(AIR_CODE.into())));
}

/// The frames of `sent` that ask for a neighbour's address.
fn greetings(sent: &[Vec<u8>]) -> Vec<Ipv4Address> {
    let arp = |f: &&Vec<u8>| f.starts_with(&[0xff; 6]) && f[12..14] == [8, 6];
    let asked = |f: &Vec<u8>| Ipv4Address::new(f[38], f[39], f[40], f[41]);
    sent.iter().filter(arp).map(asked).collect()
}

#[test]
fn a_neighbour_finds_the_page_though_no_broadcast_arrives() {
    let mut b = Both::joined();
    b.air.borrow_mut().deaf = true;
    // Longer than anyone remembers an address.
    b.pass(130_000);
    let lost = b.dial(AIR, 80);
    b.pass(3_000);
    let state = b.home.sockets.get::<tcp::Socket>(lost).state();
    assert_eq!(state, tcp::State::SynSent);
    b.home.sockets.remove(lost);
    assert!(b.phone.server.serve_air(Some(AIR_CODE.into())));
    b.pass(6_000);
    assert_eq!(b.home_gets(&air("GET", "/", "", "")).0, 200);
}

#[test]
fn each_neighbour_is_greeted_once_a_minute_and_only_while_the_page_is_on() {
    let mut b = Both::joined();
    b.pass(130_000);
    let before = b.air.borrow().sent.len();
    b.pass(5_000);
    assert!(greetings(&b.air.borrow().sent[before..]).is_empty());
    b.phone.server.serve_air(Some(AIR_CODE.into()));
    b.pass(20_000);
    let mut asked = greetings(&b.air.borrow().sent[before..]);
    asked.sort();
    asked.dedup();
    assert_eq!(asked.len(), 253, "all of the subnet but ourselves");
    assert!(!asked.contains(&AIR));
    let quiet = b.air.borrow().sent.len();
    b.pass(30_000);
    assert!(greetings(&b.air.borrow().sent[quiet..]).is_empty());
    b.pass(30_000);
    assert_eq!(greetings(&b.air.borrow().sent[quiet..]).len(), 253);
    b.phone.server.serve_air(None);
    b.pass(50);
    let off = b.air.borrow().sent.len();
    b.pass(130_000);
    assert!(greetings(&b.air.borrow().sent[off..]).is_empty());
}

#[test]
fn a_full_radio_loses_no_frame_and_costs_no_second() {
    let mut b = Both::serving();
    b.air.borrow_mut().crowded = true;
    let from = b.phone.now;
    let (status, page) = b.home_gets(&air("GET", "/", "", ""));
    assert_eq!(status, 200);
    assert!(page.ends_with("</html>\n") || page.ends_with("</html>"));
    let took = b.phone.now - from;
    assert!(
        took < 900,
        "a lost frame is sent again after a second: {took} ms"
    );
}

/// The home router answers a step later, 10 ms, about as far as a server on
/// the internet: what the phone lets it send at once sets the speed.
#[test]
fn a_far_server_may_send_much_before_it_hears_back() {
    let mut b = Both::joined();
    let buffer = |n| tcp::SocketBuffer::new(vec![0; n]);
    let mut s = tcp::Socket::new(buffer(4096), buffer(1 << 20));
    s.listen(80).unwrap();
    let socket = b.home.sockets.add(s);
    let conn = b.connect(HOME, 80);
    let file: Vec<u8> = (0..4_000_000u32).map(|i| (i % 251) as u8).collect();
    let (mut sent, mut got, mut steps) = (0, Vec::new(), 0);
    let mut piece = [0; 16 << 10];
    while got.len() < file.len() {
        let s = b.home.sockets.get_mut::<tcp::Socket<'_>>(socket);
        sent += s.send_slice(&file[sent..]).unwrap_or(0);
        b.step();
        loop {
            let n = b.phone.net().receive(conn, &mut piece);
            if n == 0 {
                break;
            }
            got.extend_from_slice(&piece[..n]);
        }
        steps += 1;
        assert!(steps < 5000, "stuck at {}", got.len());
    }
    assert!(got == file);
    assert!(steps < 60, "{steps} steps of 10 ms for 4 MB");
}

#[test]
fn the_api_over_wifi_has_its_own_key_and_switch() {
    let mut b = Both::joined();
    b.phone.server.offer_api(|out| {
        out.fill(7);
        true
    });
    let host = PHONE_IP.to_string();
    let coded = format!("X-Code: {CODE}\r\n");
    let new = |b: &mut Both, what: &str| {
        let length = what.len();
        let extra = format!("{coded}Content-Length: {length}\r\n");
        let (status, body) = b.phone.request("POST", &host, "/api/key", &extra, what);
        assert_eq!(status, 200, "{body}");
        let (_, rest) = body.split_once("\"key\":\"").unwrap();
        rest.split_once('"').unwrap().0.to_string()
    };
    // Made over the cable, before it is on.
    let key = new(&mut b, "new wifi");
    assert!(b.phone.server.has_air_api_key());
    assert!(b.phone.server.turn_air_api(true));
    b.pass(50);
    let bearer = |key: &str| format!("Authorization: Bearer {key}\r\n");
    let models = air("GET", "/v1/models", &bearer(&key), "");
    let chat = air("POST", "/v1/chat/completions", &bearer(&key), "hello");
    assert_eq!(b.home_gets(&models).0, 200);
    let (status, said) = b.home_gets(&chat);
    assert!(status == 200 && said.ends_with("asked 5"), "{said}");
    // Nothing else, whoever asks: no page, no settings, no files, no keys.
    for path in [
        "/",
        "/api/settings",
        "/api/chats",
        "/api/key",
        "/dav/",
        "/health",
    ] {
        let ask = air("GET", path, &format!("{}{coded}", bearer(&key)), "");
        assert_eq!(b.home_gets(&ask).0, 404, "{path}");
    }
    // Another name for this address is a trick of a web page.
    let named = models.replace(&format!("Host: {AIR}"), "Host: evil.test");
    assert_eq!(b.home_gets(&named).0, 421);
    // It is no key on the cable, where the API is off.
    let cable = b
        .phone
        .request("GET", &host, "/v1/models", &bearer(&key), "");
    assert_eq!(cable.0, 404);
    b.phone.server.turn_api(true);
    let cable = b
        .phone
        .request("GET", &host, "/v1/models", &bearer(&key), "");
    assert_eq!(cable.0, 401);
    // Wrong keys are slowed down, and stop nobody who has the right one.
    let wrong = air("GET", "/v1/models", &bearer("bml-00"), "");
    let got: Vec<u16> = (0..7).map(|_| b.home_gets(&wrong).0).collect();
    assert_eq!(got, [401, 401, 401, 401, 401, 429, 429]);
    assert_eq!(b.home_gets(&models).0, 200);
    // The settings page comes and goes beside it.
    assert!(b.phone.server.serve_air(Some(AIR_CODE.into())));
    assert_eq!(b.home_gets(&air("GET", "/", "", "")).0, 200);
    assert_eq!(b.home_gets(&models).0, 200);
    assert!(b.phone.server.serve_air(None));
    b.pass(50);
    assert_eq!(b.home_gets(&air("GET", "/", "", "")).0, 404);
    assert_eq!(b.home_gets(&models).0, 200);
    // A new key ends the old one; off is off, also for a request on its way.
    let waiting = b.dial(AIR, 80);
    b.until(|b| b.home.sockets.get::<tcp::Socket>(waiting).can_send());
    assert!(b.phone.server.turn_air_api(false));
    b.pass(200);
    let state = b.home.sockets.get::<tcp::Socket>(waiting).state();
    assert_ne!(state, tcp::State::Established);
    let late = b.dial(AIR, 80);
    b.pass(3_000);
    let state = b.home.sockets.get::<tcp::Socket>(late).state();
    assert_eq!(state, tcp::State::SynSent);
}
