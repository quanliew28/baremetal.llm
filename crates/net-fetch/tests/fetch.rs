//! Downloads over TLS from a real server, into the volume the phone uses.

mod common;

use std::net::Ipv4Addr;
use std::time::{Duration, Instant};

use common::{now_s, server, Server, Std, System, Trick};
use file_share::ram::{Limits, RamVolume};
use file_share::sha256::Sha256;
use file_share::Volume;
use net_download::{Download, Job, Origin, Reason, State};
use net_fetch::{Carrier, Trust};
use net_http::{Error, TlsFault};
use net_tls::{NoRandom, Random, Roots};

const NAME: &str = "files.test";

fn file(len: usize) -> Vec<u8> {
    let mut x = 7u64;
    let mut out = b"GGUF\x03\0\0\0".to_vec();
    while out.len() < len {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.truncate(len);
    out
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finish()
}

struct Broken;
impl Random for Broken {
    fn fill(&mut self, _: &mut [u8]) -> Result<(), NoRandom> {
        Err(NoRandom)
    }
}

struct Run {
    wire: Std,
    volume: RamVolume,
    download: Download,
    carrier: Carrier<Std>,
}

impl Run {
    fn new() -> Self {
        let mut wire = Std::default();
        wire.names
            .insert(NAME.into(), vec![Ipv4Addr::new(127, 0, 0, 1)]);
        Self {
            wire,
            volume: RamVolume::new(Limits::new(64 << 20)),
            download: Download::default(),
            carrier: Carrier::default(),
        }
    }

    fn start(&mut self, url: String, wanted: Option<[u8; 32]>) {
        let job = Job {
            url,
            target: "model.gguf".into(),
            wanted: wanted.map(|w| (w, Origin::User)),
            ..Job::default()
        };
        self.download.start(job, &mut self.volume, 0).unwrap();
    }

    /// Runs until the download rests. Waits between tries pass at once.
    fn finish(&mut self, trust: &mut Trust<'_>) -> State {
        let (begin, mut skipped) = (Instant::now(), 0);
        loop {
            assert!(begin.elapsed() < Duration::from_secs(40), "stuck");
            let now = begin.elapsed().as_millis() as u64 + skipped;
            self.carrier.turn(
                &mut self.wire,
                trust,
                &mut self.download,
                &mut self.volume,
                now,
            );
            match self.download.state() {
                State::Ready => self.download.go(&mut self.volume, now),
                state @ (State::Done | State::Failed(_)) => {
                    self.carrier.drop_job(&mut self.wire);
                    assert_eq!(self.wire.open_now(), 0, "a connection was left open");
                    return state;
                }
                _ if self.download.wants().is_none() => skipped += 1000,
                _ => std::thread::sleep(Duration::from_micros(50)),
            }
        }
    }

    fn saved(&mut self) -> Vec<u8> {
        let size = self.volume.stat("model.gguf").unwrap().size;
        let mut out = vec![0; size as usize];
        let mut at = 0;
        while at < out.len() {
            let n = self.volume.read_at("model.gguf", at as u64, &mut out[at..]);
            at += n.unwrap();
        }
        out
    }
}

fn get(run: &mut Run, server: &Server, path: &str, wanted: Option<[u8; 32]>) -> State {
    run.start(format!("https://{NAME}:{}{path}", server.port), wanted);
    run.finish(&mut Trust {
        roots: &server.roots,
        unix_time: Some(now_s()),
        random: &mut System::new(),
    })
}

#[test]
fn a_file_comes_whole_and_is_checked() {
    let bytes = file(5_000_011);
    let server = server(bytes.clone(), NAME, (2020, 2090));
    let mut run = Run::new();
    assert_eq!(
        get(&mut run, &server, "/moved", Some(digest(&bytes))),
        State::Done
    );
    assert!(run.saved() == bytes);
    assert_eq!(run.download.report().unwrap().matched, Some(Origin::User));
    assert!(run.wire.verified >= 2);
}

#[test]
fn any_split_of_the_bytes_gives_the_same_file() {
    let bytes = file(70_000);
    let server = server(bytes.clone(), NAME, (2020, 2090));
    for most in [1, 7, 100, 1000, 16_400] {
        let mut run = Run::new();
        run.wire.most = Some(most);
        assert_eq!(get(&mut run, &server, "/file", None), State::Done, "{most}");
        assert!(run.saved() == bytes, "{most}");
    }
}

#[test]
fn a_cut_connection_goes_on_where_it_was() {
    let bytes = file(3_000_000);
    let server = server(bytes.clone(), NAME, (2020, 2090));
    *server.trick.lock().unwrap() = Trick::CutAt(1_234_567);
    let mut run = Run::new();
    let state = get(&mut run, &server, "/file", Some(digest(&bytes)));
    assert_eq!(state, State::Done);
    assert!(run.saved() == bytes);
    let requests = server.requests.lock().unwrap();
    let last = requests.last().unwrap().to_ascii_lowercase();
    let from = last.split("range: bytes=").nth(1).expect("no range");
    let from: usize = from.split('-').next().unwrap().parse().unwrap();
    assert!(from > 1_000_000, "started over at {from}");
}

#[test]
fn a_server_that_is_not_who_it_says_gets_nothing() {
    let bytes = file(1000);
    let trusted = server(bytes.clone(), NAME, (2020, 2090));
    let other_name = server(bytes.clone(), "other.test", (2020, 2090));
    let old = server(bytes.clone(), NAME, (2020, 2021));
    let future = server(bytes.clone(), NAME, (2080, 2090));
    let time = Some(now_s());
    let cases: [(&Server, &Roots, Option<u64>, TlsFault); 5] = [
        (&trusted, &other_name.roots, time, TlsFault::UnknownIssuer),
        (&other_name, &other_name.roots, time, TlsFault::WrongName),
        (&old, &old.roots, time, TlsFault::Expired),
        (&future, &future.roots, time, TlsFault::NotYetValid),
        (&trusted, &trusted.roots, None, TlsFault::NoClock),
    ];
    for (server, roots, unix_time, fault) in cases {
        let mut run = Run::new();
        run.start(format!("https://{NAME}:{}/file", server.port), None);
        let state = run.finish(&mut Trust {
            roots,
            unix_time,
            random: &mut System::new(),
        });
        assert_eq!(state, State::Failed(Reason::Http(Error::Tls(fault))));
        assert_eq!(run.wire.verified, 0);
        assert!(run.volume.stat("model.gguf").is_err());
        assert!(server.requests.lock().unwrap().is_empty(), "{fault:?}");
    }
    let mut run = Run::new();
    run.start(format!("https://{NAME}:{}/file", trusted.port), None);
    let state = run.finish(&mut Trust {
        roots: &trusted.roots,
        unix_time: time,
        random: &mut Broken,
    });
    assert!(matches!(state, State::Failed(Reason::Http(Error::Tls(_)))));
}

#[test]
fn a_wrong_digest_leaves_no_file() {
    let server = server(file(100_000), NAME, (2020, 2090));
    let mut run = Run::new();
    let state = get(&mut run, &server, "/file", Some([9; 32]));
    assert!(matches!(state, State::Failed(_)), "{state:?}");
    assert!(run.volume.stat("model.gguf").is_err());
}

#[test]
fn an_address_that_refuses_gives_way_to_the_next() {
    let bytes = file(1000);
    let server = server(bytes.clone(), NAME, (2020, 2090));
    let mut run = Run::new();
    // Inject the refusal. A real connect to an unrouted address can
    // block longer than the entire test on Linux.
    let first = Ipv4Addr::new(127, 0, 0, 2);
    run.wire.refuse = Some(first);
    run.wire
        .names
        .insert(NAME.into(), vec![first, Ipv4Addr::LOCALHOST]);
    assert_eq!(get(&mut run, &server, "/file", None), State::Done);
    assert!(run.wire.refusals > 0);
    let mut run = Run::new();
    run.start("https://nobody.test/file".into(), None);
    let state = run.finish(&mut Trust {
        roots: &server.roots,
        unix_time: Some(now_s()),
        random: &mut System::new(),
    });
    assert_eq!(state, State::Failed(Reason::Http(Error::Name)));
}

/// The real thing, from this computer: `cargo test -p net-fetch -- --ignored`.
#[test]
#[ignore = "needs the internet"]
fn a_small_public_model_from_hugging_face() {
    let url = net_download::resolve_url("ggml-org/tiny-llamas", "main", "stories260K.gguf");
    let mut run = Run::new();
    run.start(url.unwrap(), None);
    let state = run.finish(&mut Trust {
        roots: &Roots::mozilla(),
        unix_time: Some(now_s()),
        random: &mut System::new(),
    });
    eprintln!("{state:?} {:?}", run.download.report());
    assert_eq!(state, State::Done);
    assert!(run.saved().starts_with(b"GGUF"));
}
