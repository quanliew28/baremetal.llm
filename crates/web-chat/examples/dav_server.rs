//! The phone's server on a port of this computer, to try real clients on it:
//! `cargo run --release -p web-chat --example dav_server [port]`, then
//! `http://127.0.0.1:8017/dav/`, any user name, password 314159.
//!
//! A test tool. Each TCP connection is carried to the real server over the
//! tests' wire. The one change on the way: in a request's head, this port's
//! name becomes the phone's, which is the only one the server answers to.

#[path = "../tests/common/mod.rs"]
mod common;

use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::time::{Duration, Instant};

use common::{Pair, CODE};
use file_share::both::Both;
use file_share::disk::{format, RamDisk};
use file_share::ram::{Limits, RamVolume};
use file_share::Owner;
use smoltcp::iface::SocketHandle;
use smoltcp::socket::tcp;
use web_chat::PHONE_IP;

/// The server takes ten; some must be free to close.
const AT_ONCE: usize = 8;
const BUFFER: usize = 64 << 10;

struct Bridge {
    tcp: TcpStream,
    socket: SocketHandle,
    /// From the client, not yet given to the server.
    up: Vec<u8>,
    /// From the server, not yet written to the client.
    down: Vec<u8>,
    head_done: bool,
    client_done: bool,
}

/// The head with `names` of this port replaced.
fn rename_host(head: &[u8], names: &[String]) -> Vec<u8> {
    let mut text = head.to_vec();
    for name in names {
        while let Some(at) = text.windows(name.len()).position(|w| w == name.as_bytes()) {
            text.splice(at..at + name.len(), *b"192.168.77.1");
        }
    }
    text
}

fn connect(p: &mut Pair<Both>, port: u16) -> SocketHandle {
    let buffer = || tcp::SocketBuffer::new(vec![0; BUFFER]);
    let mut s = tcp::Socket::new(buffer(), buffer());
    s.connect(p.iface.context(), (PHONE_IP, 80), port).unwrap();
    p.sockets.add(s)
}

/// Move what can move; true if something did.
fn pump(p: &mut Pair<Both>, b: &mut Bridge, names: &[String]) -> bool {
    let mut moved = false;
    let mut chunk = [0; 16 << 10];
    if !b.client_done && b.up.len() < BUFFER {
        match b.tcp.read(&mut chunk) {
            Ok(0) => b.client_done = true,
            Ok(n) => {
                b.up.extend_from_slice(&chunk[..n]);
                moved = true;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {}
            Err(_) => b.client_done = true,
        }
    }
    if !b.head_done {
        if let Some(end) = b.up.windows(4).position(|w| w == b"\r\n\r\n") {
            let mut head = rename_host(&b.up[..end + 4], names);
            head.extend_from_slice(&b.up[end + 4..]);
            b.up = head;
            b.head_done = true;
        } else if !b.client_done {
            return moved;
        }
    }
    let s = p.sockets.get_mut::<tcp::Socket>(b.socket);
    if s.can_send() && !b.up.is_empty() {
        let n = s.send_slice(&b.up).unwrap_or(0);
        b.up.drain(..n);
        moved |= n > 0;
    }
    if b.client_done && b.up.is_empty() && s.may_send() {
        s.close();
    }
    while s.can_recv() && b.down.len() < BUFFER {
        let n = s.recv_slice(&mut chunk).unwrap_or(0);
        b.down.extend_from_slice(&chunk[..n]);
        moved |= n > 0;
    }
    if !b.down.is_empty() {
        match b.tcp.write(&b.down) {
            Ok(n) => {
                b.down.drain(..n);
                moved |= n > 0;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {}
            Err(_) => {
                b.down.clear();
                s.abort();
                b.client_done = true;
            }
        }
    }
    moved
}

/// Whether the server has said all, and the client has it.
fn over(p: &mut Pair<Both>, b: &Bridge) -> bool {
    let s = p.sockets.get_mut::<tcp::Socket>(b.socket);
    let connecting = matches!(s.state(), tcp::State::SynSent | tcp::State::SynReceived);
    !connecting && !s.may_recv() && !s.can_recv() && b.down.is_empty()
}

fn main() {
    let port: u16 = std::env::args().nth(1).map_or(8017, |a| a.parse().unwrap());
    // The last is what a container calls this computer.
    let names = ["127.0.0.1", "localhost", "host.docker.internal"].map(|n| format!("{n}:{port}"));
    let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut disk = RamDisk::new(128 << 20).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    let volume = Both {
        memory: RamVolume::new(Limits::new(1 << 30)),
        disk: Some(owner),
    };
    let mut p = Pair::with(0, volume);
    println!("http://127.0.0.1:{port}/dav/  password {CODE}");
    let start = Instant::now();
    let mut bridges: Vec<Bridge> = Vec::new();
    let mut next_port = 10_000u16;
    loop {
        let mut moved = false;
        if bridges.len() < AT_ONCE {
            if let Ok((tcp, _)) = listener.accept() {
                tcp.set_nonblocking(true).unwrap();
                next_port = next_port.checked_add(1).unwrap_or(10_000);
                bridges.push(Bridge {
                    tcp,
                    socket: connect(&mut p, next_port),
                    up: Vec::new(),
                    down: Vec::new(),
                    head_done: false,
                    client_done: false,
                });
                moved = true;
            }
        }
        let now = 1000 + start.elapsed().as_millis() as u64;
        let time = smoltcp::time::Instant::from_millis(now as i64);
        p.iface.poll(time, &mut p.wire, &mut p.sockets);
        p.server.poll_files(now, Some(&mut p.volume));
        let mut i = 0;
        while i < bridges.len() {
            moved |= pump(&mut p, &mut bridges[i], &names);
            if over(&mut p, &bridges[i]) {
                let b = bridges.swap_remove(i);
                let _ = b.tcp.shutdown(Shutdown::Write);
                p.sockets.get_mut::<tcp::Socket>(b.socket).abort();
                p.iface.poll(time, &mut p.wire, &mut p.sockets);
                p.sockets.remove(b.socket);
                moved = true;
            } else {
                i += 1;
            }
        }
        let busy = moved || !p.wire.input.borrow().is_empty() || !p.wire.output.borrow().is_empty();
        if !busy {
            let idle = if bridges.is_empty() { 2000 } else { 100 };
            std::thread::sleep(Duration::from_micros(idle));
        }
    }
}
