//! The phone's web page and API on this computer: the same server, App and
//! wiring as on the phone, over a network in memory, behind a port of
//! 127.0.0.1. For testing with real clients; not a product.
//!
//! `cargo run --release -p platform-hosted --example api_server -- MODEL.gguf [PORT]`
//!
//! Requests with `tools` are answered only when built with `--features apps`;
//! without it they are refused. A reply has at most 128 tokens.
//!
//! The server sees the phone's address; the bridge writes it into `Host` and
//! `Origin` where they name this port, and into nothing else.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::rc::Rc;
use std::time::Instant;

use backend_aarch64::Aarch64;
use compute::Backend;
use inference_core::{KvType, Model, SamplerConfig, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{BootEnvironment, CpuFeatures, InlinePool, PlatformInfo};
use platform_hosted::HostClock;
use smoltcp::iface::{Config, Interface, SocketHandle, SocketSet};
use smoltcp::phy::{Device, DeviceCapabilities, Medium, RxToken, TxToken};
use smoltcp::socket::tcp;
use smoltcp::wire::{EthernetAddress, IpCidr};
use tokenizer::Tokenizer;
use tui::app::{App, AppConfig};
use tui::engine::{CoreEngine, NullBenchRunner};
use web_chat::v1::{self, ApiError, ApiPart, JobId, Route};
use web_chat::{Ask, Link, Server, Ticket, HOST_IP, PHONE_IP};

const CODE: &str = "314159";
const CONTEXT: usize = 2048;
const REPLY: usize = 128;

static INLINE: InlinePool = InlinePool;

type Frames = Rc<RefCell<VecDeque<Vec<u8>>>>;

/// One end of the wire.
struct End {
    input: Frames,
    output: Frames,
}

impl Link for End {
    fn receive(&mut self, frame: &mut [u8]) -> Option<usize> {
        let f = self.input.borrow_mut().pop_front()?;
        frame[..f.len()].copy_from_slice(&f);
        Some(f.len())
    }
    fn room(&mut self) -> bool {
        self.output.borrow().len() < 64
    }
    fn send(&mut self, frame: &[u8]) {
        self.output.borrow_mut().push_back(frame.to_vec());
    }
}

struct Rx(Vec<u8>);
impl RxToken for Rx {
    fn consume<R, F: FnOnce(&[u8]) -> R>(self, f: F) -> R {
        f(&self.0)
    }
}
struct Tx<'a>(&'a mut End);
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
    fn receive(&mut self, _: smoltcp::time::Instant) -> Option<(Rx, Tx<'_>)> {
        let f = self.input.borrow_mut().pop_front()?;
        Some((Rx(f), Tx(self)))
    }
    fn transmit(&mut self, _: smoltcp::time::Instant) -> Option<Tx<'_>> {
        Some(Tx(self))
    }
    fn capabilities(&self) -> DeviceCapabilities {
        let mut c = DeviceCapabilities::default();
        c.medium = Medium::Ethernet;
        c.max_transmission_unit = 1514;
        c
    }
}

/// The App's four calls, as in the kernel.
struct Phone<'a>(&'a mut App);

impl v1::Model for Phone<'_> {
    fn get(&mut self, route: &Route) -> Result<String, ApiError> {
        self.0.api_get(route)
    }
    fn post(&mut self, route: &Route, body: &[u8]) -> Result<JobId, ApiError> {
        self.0.api_post(route, body)
    }
    fn take(&mut self, id: JobId) -> Option<ApiPart> {
        self.0.api_take(id)
    }
    fn cancel(&mut self, id: JobId) {
        self.0.api_cancel(id);
    }
}

impl web_chat::Context for Phone<'_> {
    fn status(&mut self) -> String {
        self.0.web_context().unwrap_or_else(|| "null".into())
    }
    fn change(&mut self, choice: &str) -> Result<(), String> {
        self.0.web_context_change(choice)
    }
}

fn random(out: &mut [u8]) -> bool {
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(out))
        .is_ok()
}

fn app(path: &str) -> App {
    // The engine borrows the model for good.
    let bytes: &'static [u8] = Box::leak(std::fs::read(path).expect("model").into_boxed_slice());
    let limits = Limits::default();
    let gguf: &'static Gguf<'static> = Box::leak(Box::new(Gguf::parse(bytes, &limits).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(gguf).unwrap()));
    let neon = cfg!(target_arch = "aarch64");
    let backend: &'static Aarch64 = Box::leak(Box::new(Aarch64::new(CpuFeatures {
        neon,
        fp16: neon,
        dotprod: neon,
        i8mm: false,
        sve: false,
    })));
    let backends: [&'static dyn Backend; 1] = [backend];
    let template = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s),
        _ => None,
    };
    let engine = CoreEngine::new(
        model,
        Tokenizer::from_gguf(gguf).unwrap(),
        &backends,
        0,
        &INLINE,
        SessionOptions {
            kv_type: KvType::F16,
            context_len: CONTEXT,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        template,
        REPLY,
        HostClock::new(),
    )
    .unwrap();
    let platform = PlatformInfo {
        device: "host",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: None,
    };
    let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NullBenchRunner));
    let name = std::path::Path::new(path).file_stem();
    config.model_name = name.and_then(|n| n.to_str()).unwrap_or("model").into();
    config.store_host = Some(Box::new(tui::storage::RamHost::new()));
    App::new(config)
}

/// What the page asks, as far as a test of the API needs it.
fn answer(app: &mut App, server: &mut Server<End>, ticket: Ticket, ask: Ask, now_ms: u64) {
    let done = match ask {
        Ask::Models => Ok(app.web_models()),
        Ask::Chats => Ok(app.web_chats()),
        Ask::Send(text, None) => app.web_send(&text, None).map(|()| "{}".into()),
        Ask::New => app.web_new().map(|()| "{}".into()),
        Ask::Open(id) => app.web_open(id).map(|()| "{}".into()),
        Ask::Settings(None) => Ok(app.web_settings()),
        Ask::Settings(Some(sent)) => match app.web_settings_change(&sent) {
            Ok(json) => Ok(json),
            Err(json) => return server.answer(ticket, 409, &json, now_ms),
        },
        Ask::Reboot => app.web_reboot().map(|()| "{}".into()),
        _ => Err("Not on this test server."),
    };
    match done {
        Ok(json) => server.answer(ticket, 200, &json, now_ms),
        Err(why) => server.answer(ticket, 409, &format!("{{\"error\":\"{why}\"}}"), now_ms),
    }
}

/// One connection of this computer, carried to the server.
struct Carried {
    stream: TcpStream,
    handle: SocketHandle,
    /// From the client, not yet in the socket.
    up: Vec<u8>,
    /// From the socket, not yet with the client.
    down: Vec<u8>,
    /// The head has been rewritten.
    named: bool,
    client_done: bool,
}

/// Put the phone's address where the head names this port.
fn rename(head: &str, here: &str) -> String {
    let lines = head.split("\r\n").map(|line| {
        let Some((name, value)) = line.split_once(": ") else {
            return line.to_string();
        };
        match name.to_ascii_lowercase().as_str() {
            "host" if value == here => format!("{name}: {PHONE_IP}"),
            "origin" if value == format!("http://{here}") => format!("{name}: http://{PHONE_IP}"),
            _ => line.to_string(),
        }
    });
    lines.collect::<Vec<_>>().join("\r\n")
}

impl Carried {
    /// False: it is over.
    fn carry(&mut self, sockets: &mut SocketSet<'_>, here: &str) -> bool {
        let socket = sockets.get_mut::<tcp::Socket>(self.handle);
        let mut piece = [0; 4096];
        if !self.client_done && self.up.len() < 64 * 1024 {
            match self.stream.read(&mut piece) {
                Ok(0) => self.client_done = true,
                Ok(n) => self.up.extend_from_slice(&piece[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(_) => self.client_done = true,
            }
        }
        if !self.named {
            if let Some(end) = self.up.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = rename(&String::from_utf8_lossy(&self.up[..end]), here);
                self.up.splice(..end, head.into_bytes());
                self.named = true;
            }
        }
        if self.named && socket.can_send() {
            if let Ok(n) = socket.send_slice(&self.up) {
                self.up.drain(..n);
            }
        }
        if self.client_done && self.up.is_empty() && socket.may_send() {
            socket.close();
        }
        if self.down.is_empty() && socket.can_recv() {
            let _ = socket.recv(|bytes| {
                self.down.extend_from_slice(bytes);
                (bytes.len(), ())
            });
        }
        if !self.down.is_empty() {
            match self.stream.write(&self.down) {
                Ok(n) => drop(self.down.drain(..n)),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {}
                Err(_) => {
                    socket.abort();
                    return false;
                }
            }
        }
        let over = !socket.may_recv() && !socket.can_recv() && self.down.is_empty();
        if over && socket.state() != tcp::State::SynSent {
            let _ = self.stream.shutdown(Shutdown::Write);
            socket.close();
            return false;
        }
        true
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().expect("usage: api_server MODEL.gguf [PORT]");
    let port: u16 = args.next().map_or(8077, |p| p.parse().expect("a port"));
    let here = format!("127.0.0.1:{port}");
    let mut app = app(&model);

    let (a, b) = (Frames::default(), Frames::default());
    let phone = End {
        input: a.clone(),
        output: b.clone(),
    };
    let mut wire = End {
        input: b,
        output: a,
    };
    let mut server = Server::new(phone, CODE.into(), 7);
    server.offer_api(random);
    app.offer_api(true);
    let mac = EthernetAddress([2, 0x42, 0x4d, 0x4c, 0x4c, 1]);
    let zero = smoltcp::time::Instant::ZERO;
    let mut iface = Interface::new(Config::new(mac.into()), &mut wire, zero);
    iface.update_ip_addrs(|x| x.push(IpCidr::new(HOST_IP.into(), 24)).unwrap());
    let mut sockets = SocketSet::new(vec![]);

    let listener = TcpListener::bind(&here).expect("the port");
    listener.set_nonblocking(true).unwrap();
    println!("page and API: http://{here}  code: {CODE}  model: {model}");
    let start = Instant::now();
    let mut carried: Vec<Carried> = Vec::new();
    // Handles of connections that are over, removed when fully closed.
    let mut closing: Vec<SocketHandle> = Vec::new();
    let mut local_port = 40_000u16;
    let mut next_news = 0;
    let mut next_context = 0;
    loop {
        let now_ns = start.elapsed().as_nanos() as u64 + 1;
        let now_ms = now_ns / 1_000_000;
        // The computer has a few connections at a time, as the phone does.
        while carried.len() < 8 {
            let Ok((stream, _)) = listener.accept() else {
                break;
            };
            stream.set_nonblocking(true).unwrap();
            let buffer = || tcp::SocketBuffer::new(vec![0; 16 * 1024]);
            let mut socket = tcp::Socket::new(buffer(), buffer());
            local_port = if local_port > 60_000 {
                40_000
            } else {
                local_port + 1
            };
            socket
                .connect(iface.context(), (PHONE_IP, 80), local_port)
                .unwrap();
            carried.push(Carried {
                stream,
                handle: sockets.add(socket),
                up: Vec::new(),
                down: Vec::new(),
                named: false,
                client_done: false,
            });
        }
        iface.poll(
            smoltcp::time::Instant::from_millis(now_ms as i64),
            &mut wire,
            &mut sockets,
        );
        carried.retain_mut(|c| {
            let keep = c.carry(&mut sockets, &here);
            if !keep {
                closing.push(c.handle);
            }
            keep
        });
        closing.retain(|&h| {
            let open = sockets.get_mut::<tcp::Socket>(h).is_open();
            if !open {
                sockets.remove(h);
            }
            open
        });

        server.poll(now_ms);
        if server.take_stop() {
            app.on_action(tui::input::UiAction::Cancel);
        }
        while let Some((ticket, ask)) = server.take() {
            answer(&mut app, &mut server, ticket, ask, now_ms);
        }
        app.tick(now_ns);
        server.turn_api(app.api_on());
        if server.serve_api(&mut Phone(&mut app), now_ms) {
            server.poll(now_ms);
        }
        // Once a second is enough to show, and a change waits no longer.
        if now_ms >= next_context {
            next_context = now_ms + 1000;
            server.serve_context(&mut Phone(&mut app), now_ms);
        }
        if now_ms >= next_news && server.waiting() {
            next_news = now_ms + 50;
            let version = app.web_version();
            server.news(version, now_ms, |have, keep| {
                app.web_chat(version, have, keep)
            });
        }
        if !app.is_generating() {
            std::thread::sleep(std::time::Duration::from_micros(300));
        }
    }
}
