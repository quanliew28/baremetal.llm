//! A client stack and a wire for the server, and a small volume.
#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use file_share::Volume;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::tcp;
use smoltcp::time::{Duration, Instant};
use smoltcp::wire::{EthernetAddress, IpCidr};
use web_chat::{Link, Server, HOST_IP, PHONE_IP};

mod volume;
pub use volume::Mem;

pub type Frames = Rc<RefCell<VecDeque<Vec<u8>>>>;

/// One end of the wire. Every `lose`-th frame it sends is lost (0: none).
#[derive(Clone, Default)]
pub struct End {
    pub input: Frames,
    pub output: Frames,
    lose: usize,
    sent: usize,
}

impl Link for End {
    fn receive(&mut self, frame: &mut [u8]) -> Option<usize> {
        let f = self.input.borrow_mut().pop_front()?;
        frame[..f.len()].copy_from_slice(&f);
        Some(f.len())
    }
    fn room(&mut self) -> bool {
        self.output.borrow().len() < 16
    }
    fn send(&mut self, frame: &[u8]) {
        self.sent += 1;
        if self.lose == 0 || !self.sent.is_multiple_of(self.lose) {
            self.output.borrow_mut().push_back(frame.to_vec());
        }
    }
}

pub struct Rx(Vec<u8>);
impl RxToken for Rx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}
pub struct Tx<'a>(&'a mut End);
impl TxToken for Tx<'_> {
    fn consume<R, F: FnOnce(&mut [u8]) -> R>(self, len: usize, f: F) -> R {
        let mut b = vec![0; len];
        let r = f(&mut b);
        self.0.send(&b);
        r
    }
}
impl Device for End {
    type RxToken<'a> = Rx;
    type TxToken<'a> = Tx<'a>;
    fn receive(&mut self, _: Instant) -> Option<(Rx, Tx<'_>)> {
        let f = self.input.borrow_mut().pop_front()?;
        Some((Rx(f), Tx(self)))
    }
    fn transmit(&mut self, _: Instant) -> Option<Tx<'_>> {
        Some(Tx(self))
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = 1514;
        c
    }
}

pub const CODE: &str = "314159";

/// What the server is lent at each poll.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Lend {
    Volume,
    Gone,
    Later,
}

pub struct Pair<V: Volume = Mem> {
    pub server: Server<End>,
    pub wire: End,
    pub iface: Interface,
    pub sockets: SocketSet<'static>,
    pub now: u64,
    port: u16,
    pub volume: V,
    pub lend: Lend,
}

impl Pair {
    pub fn new(lose: usize) -> Pair {
        Pair::with(lose, Mem::new(16 << 20))
    }
}

impl<V: Volume> Pair<V> {
    pub fn with(lose: usize, volume: V) -> Pair<V> {
        let (a, b) = (Frames::default(), Frames::default());
        let end = |input: &Frames, output: &Frames| End {
            input: input.clone(),
            output: output.clone(),
            lose,
            sent: 0,
        };
        let mut wire = end(&b, &a);
        let mac = EthernetAddress([2, 0x42, 0x4d, 0x4c, 0x4c, 1]);
        let mut iface = Interface::new(Config::new(mac.into()), &mut wire, Instant::ZERO);
        iface.update_ip_addrs(|x| x.push(IpCidr::new(HOST_IP.into(), 24)).unwrap());
        Pair {
            server: Server::new(end(&a, &b), CODE.into(), 7),
            wire,
            iface,
            sockets: SocketSet::new(vec![]),
            now: 1000,
            port: 50_000,
            volume,
            lend: Lend::Volume,
        }
    }

    pub fn step(&mut self) {
        self.now += 10;
        let t = Instant::from_millis(self.now as i64);
        self.iface.poll(t, &mut self.wire, &mut self.sockets);
        match self.lend {
            Lend::Volume => self.server.poll_files(self.now, Some(&mut self.volume)),
            Lend::Gone => self.server.poll_files(self.now, None),
            Lend::Later => self.server.poll(self.now),
        }
    }

    /// Open a connection.
    pub fn open(&mut self) -> SocketHandle {
        let buffer = |n| tcp::SocketBuffer::new(vec![0; n]);
        let mut s = tcp::Socket::new(buffer(64 << 10), buffer(64 << 10));
        s.set_timeout(Some(Duration::from_secs(60)));
        self.port += 1;
        s.connect(self.iface.context(), (PHONE_IP, 80), self.port)
            .unwrap();
        let h = self.sockets.add(s);
        for _ in 0..3000 {
            if self.sockets.get_mut::<tcp::Socket>(h).can_send() {
                break;
            }
            self.step();
        }
        h
    }

    /// Open a connection and send `bytes` on it.
    pub fn send(&mut self, bytes: &[u8]) -> SocketHandle {
        let h = self.open();
        self.push(h, bytes);
        h
    }

    /// Send all of `bytes`, however long it takes; less only if the server
    /// ended the connection.
    pub fn push(&mut self, h: SocketHandle, bytes: &[u8]) {
        let mut at = 0;
        for _ in 0..200_000 {
            let s = self.sockets.get_mut::<tcp::Socket>(h);
            if !s.may_send() {
                return;
            }
            if s.can_send() {
                at += s.send_slice(&bytes[at..]).unwrap();
            }
            if at == bytes.len() {
                return;
            }
            self.step();
        }
        panic!("stuck after {at} bytes");
    }

    /// What has come so far, taken from the socket.
    pub fn read(&mut self, h: SocketHandle) -> Vec<u8> {
        let mut got = Vec::new();
        let s = self.sockets.get_mut::<tcp::Socket>(h);
        while s.can_recv() {
            s.recv(|b| (b.len(), got.extend_from_slice(b))).unwrap();
        }
        got
    }

    /// All that comes until the server closes the connection.
    pub fn drain(&mut self, h: SocketHandle) -> Vec<u8> {
        let mut got = Vec::new();
        for _ in 0..20_000 {
            self.step();
            got.extend(self.read(h));
            if !self.sockets.get_mut::<tcp::Socket>(h).may_recv() {
                self.sockets.get_mut::<tcp::Socket>(h).close();
                for _ in 0..20 {
                    self.step();
                }
                self.sockets.remove(h);
                return got;
            }
        }
        panic!("no end");
    }

    /// The whole answer: status, head and body.
    pub fn whole(&mut self, h: SocketHandle) -> (u16, String, Vec<u8>) {
        split(&self.drain(h)).expect("an answer")
    }

    /// The status and text of an answer, whose length must be right.
    pub fn finish(&mut self, h: SocketHandle) -> Option<(u16, String)> {
        let (status, head, body) = split(&self.drain(h))?;
        assert!(head.contains(&format!("Content-Length: {}\r\n", body.len())));
        Some((status, String::from_utf8(body).ok()?))
    }

    pub fn ask(&mut self, bytes: &str) -> (u16, String) {
        let h = self.send(bytes.as_bytes());
        self.finish(h).expect("an answer")
    }

    /// A request of the file API, with the code.
    pub fn call(&mut self, method: &str, path: &str, body: &[u8]) -> (u16, String) {
        let h = self.send(&request(method, path, "", body));
        self.finish(h).expect("an answer")
    }
}

pub fn split(got: &[u8]) -> Option<(u16, String, Vec<u8>)> {
    let end = got.windows(4).position(|w| w == b"\r\n\r\n")?;
    let head = String::from_utf8(got[..end + 2].to_vec()).ok()?;
    let status = head.get(9..12)?.parse().ok()?;
    Some((status, head, got[end + 4..].to_vec()))
}

/// A request with the code; `extra` is whole header lines.
pub fn request(method: &str, path: &str, extra: &str, body: &[u8]) -> Vec<u8> {
    let length = match method {
        "GET" | "HEAD" | "DELETE" if body.is_empty() => String::new(),
        _ => format!("Content-Length: {}\r\n", body.len()),
    };
    let mut out = format!(
        "{method} {path} HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\n{length}{extra}\r\n"
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

pub fn get(path: &str, code: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {code}\r\n\r\n")
}

pub fn post(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

impl<V: Volume> Pair<V> {
    /// The computer is gone without a word, as when its lid closes: nothing it
    /// had in flight arrives, and it answers nothing. It comes back at another
    /// address.
    pub fn vanish(&mut self, h: SocketHandle, host: u8) {
        self.sockets.remove(h);
        self.wire.input.borrow_mut().clear();
        self.wire.output.borrow_mut().clear();
        self.iface.update_ip_addrs(|a| {
            a[0] = IpCidr::new(smoltcp::wire::IpAddress::v4(192, 168, 77, host), 24);
        });
    }

    /// Let `ms` pass, in steps of the usual size.
    pub fn pass(&mut self, ms: u64) {
        for _ in 0..ms / 10 {
            self.step();
        }
    }
}

pub mod router;
