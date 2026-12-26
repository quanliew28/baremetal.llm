//! A small HTTPS server on this computer, and `std` sockets as the network.
#![allow(dead_code, missing_debug_implementations)]

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::net::{Ipv4Addr, Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::{SystemTime, UNIX_EPOCH};

use net_fetch::{Wire, WireState};
use net_http::Error;
use net_tls::{NoRandom, Random, Roots};
use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, IsCa, KeyPair, KeyUsagePurpose};
use rustls::pki_types::{PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::{ServerConfig, ServerConnection, StreamOwned};

pub fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// The system's generator.
pub struct System(std::fs::File);
impl System {
    pub fn new() -> Self {
        Self(std::fs::File::open("/dev/urandom").unwrap())
    }
}
impl Random for System {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom> {
        self.0.read_exact(out).map_err(|_| NoRandom)
    }
}

/// Non-blocking sockets. `ports` sends a name's port to the test's server.
#[derive(Default)]
pub struct Std {
    streams: Vec<Option<TcpStream>>,
    pub names: HashMap<String, Vec<Ipv4Addr>>,
    pub refuse: Option<Ipv4Addr>,
    pub refusals: usize,
    pub opened: usize,
    pub verified: usize,
    /// The most bytes one call may move, to make every split happen.
    pub most: Option<usize>,
}

impl Std {
    pub fn open_now(&self) -> usize {
        self.streams.iter().flatten().count()
    }
}

impl Wire for Std {
    type Conn = usize;
    fn resolve(&mut self, name: &str) -> Poll<Result<Vec<Ipv4Addr>, Error>> {
        if let Some(found) = self.names.get(name) {
            return Poll::Ready(Ok(found.clone()));
        }
        if name.ends_with(".test") {
            return Poll::Ready(Err(Error::Name));
        }
        let found = (name, 443).to_socket_addrs().map_err(|_| Error::Name);
        Poll::Ready(found.map(|all| {
            all.filter_map(|a| match a.ip() {
                std::net::IpAddr::V4(ip) => Some(ip),
                _ => None,
            })
            .collect()
        }))
    }
    fn cancel_resolve(&mut self, _: &str) {}
    fn connect(&mut self, ip: Ipv4Addr, port: u16) -> Result<usize, Error> {
        if self.refuse == Some(ip) {
            self.refusals += 1;
            return Err(Error::Refused);
        }
        let stream = TcpStream::connect((ip, port)).map_err(|_| Error::Refused)?;
        stream.set_nonblocking(true).unwrap();
        self.streams.push(Some(stream));
        self.opened += 1;
        Ok(self.streams.len() - 1)
    }
    fn state(&self, conn: usize) -> WireState {
        let Some(stream) = &self.streams[conn] else {
            return WireState::Failed(Error::Interrupted);
        };
        match stream.peek(&mut [0]) {
            Ok(0) => WireState::PeerClosed,
            Ok(_) => WireState::Open,
            Err(e) if e.kind() == ErrorKind::WouldBlock => WireState::Open,
            Err(_) => WireState::Failed(Error::Interrupted),
        }
    }
    fn send(&mut self, conn: usize, bytes: &[u8]) -> usize {
        let n = bytes.len().min(self.most.unwrap_or(usize::MAX));
        let stream = self.streams[conn].as_mut();
        stream.map_or(0, |s| s.write(&bytes[..n]).unwrap_or(0))
    }
    fn receive(&mut self, conn: usize, into: &mut [u8]) -> usize {
        let n = into.len().min(self.most.unwrap_or(usize::MAX));
        let stream = self.streams[conn].as_mut();
        stream.map_or(0, |s| s.read(&mut into[..n]).unwrap_or(0))
    }
    fn flush(&mut self) {}
    fn close(&mut self, conn: usize) {
        self.streams[conn] = None;
    }
    fn abort(&mut self, conn: usize) {
        self.streams[conn] = None;
    }
    fn verified(&mut self, _: usize) {
        self.verified += 1;
    }
}

/// What the server does with the next body.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Trick {
    None,
    /// Cut the connection after so many bytes, once.
    CutAt(usize),
}

pub struct Server {
    pub port: u16,
    pub roots: Roots,
    pub requests: Arc<Mutex<Vec<String>>>,
    pub trick: Arc<Mutex<Trick>>,
    pub served: Arc<AtomicU32>,
}

/// Serves `file` at `/file` with ranges, and redirects `/moved` there.
/// `name` is in its certificate, which is valid from `years.0` to `years.1`.
pub fn server(file: Vec<u8>, name: &str, years: (i32, i32)) -> Server {
    let mut ca = CertificateParams::new(Vec::new()).unwrap();
    ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign];
    // Told apart by name, or a stranger's looks like a forged one of ours.
    let title = format!("authority of {name}");
    ca.distinguished_name.push(rcgen::DnType::CommonName, title);
    let ca = CertifiedIssuer::self_signed(ca, KeyPair::generate().unwrap()).unwrap();
    let mut leaf = CertificateParams::new(vec![name.into()]).unwrap();
    leaf.not_before = rcgen::date_time_ymd(years.0, 1, 1);
    leaf.not_after = rcgen::date_time_ymd(years.1, 1, 1);
    let key = KeyPair::generate().unwrap();
    let cert = leaf.signed_by(&key, &ca).unwrap();
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            PrivateKeyDer::from(PrivatePkcs8KeyDer::from(key.serialize_der())),
        )
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = Server {
        port: listener.local_addr().unwrap().port(),
        roots: Roots::from_der(&[ca.der()]).unwrap(),
        requests: Arc::default(),
        trick: Arc::new(Mutex::new(Trick::None)),
        served: Arc::default(),
    };
    let (requests, trick, served) = (
        server.requests.clone(),
        server.trick.clone(),
        server.served.clone(),
    );
    let (config, file) = (Arc::new(config), Arc::new(file));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let (config, file) = (config.clone(), file.clone());
            let (requests, trick, served) = (requests.clone(), trick.clone(), served.clone());
            std::thread::spawn(move || {
                let tls = ServerConnection::new(config).unwrap();
                let mut tls = StreamOwned::new(tls, stream);
                let _ = serve(&mut tls, &file, &requests, &trick);
                served.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    server
}

fn serve(
    tls: &mut StreamOwned<ServerConnection, TcpStream>,
    file: &[u8],
    requests: &Mutex<Vec<String>>,
    trick: &Mutex<Trick>,
) -> std::io::Result<()> {
    let mut head = Vec::new();
    while !head.ends_with(b"\r\n\r\n") {
        let mut byte = [0];
        tls.read_exact(&mut byte)?;
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).unwrap();
    requests.lock().unwrap().push(head.clone());
    let path = head.split(' ').nth(1).unwrap_or("");
    if path == "/moved" {
        tls.write_all(
            b"HTTP/1.1 302 Found\r\nLocation: /file\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        )?;
    } else {
        let range = head.lines().find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("range: bytes=")
                .map(String::from)
        });
        let (from, to) = match &range {
            None => (0, file.len()),
            Some(range) => {
                let (from, to) = range.trim().split_once('-').unwrap();
                let from: usize = from.parse().unwrap();
                (from, to.parse::<usize>().map_or(file.len(), |t| t + 1))
            }
        };
        let status = match range {
            None => "200 OK".into(),
            Some(_) => format!(
                "206 Partial Content\r\nContent-Range: bytes {from}-{}/{}",
                to - 1,
                file.len()
            ),
        };
        write!(
            tls,
            "HTTP/1.1 {status}\r\nETag: \"v1\"\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            to - from
        )?;
        let body = &file[from..to];
        // The question for one byte does not use the trick up.
        let cut = match to - from {
            0 | 1 => Trick::None,
            _ => std::mem::replace(&mut *trick.lock().unwrap(), Trick::None),
        };
        if let Trick::CutAt(n) = cut {
            tls.write_all(&body[..n.min(body.len())])?;
            tls.flush()?;
            return tls.sock.shutdown(Shutdown::Both);
        }
        tls.write_all(body)?;
    }
    tls.conn.send_close_notify();
    tls.flush()?;
    // Read until the client has gone, so that no reset overtakes the end.
    let _ = tls.sock.shutdown(Shutdown::Write);
    let _ = tls.sock.read(&mut [0; 64]);
    Ok(())
}
