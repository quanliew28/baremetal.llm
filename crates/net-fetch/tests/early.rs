//! A file the phone cannot run is stopped while it loads.

#![allow(missing_debug_implementations)]

mod common;
#[path = "../../model-store/tests/support/mod.rs"]
mod support;

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{Std, System};
use file_share::ram::{Limits, RamVolume};
use file_share::Volume;
use net_download::State;
use net_fetch::Fetcher;
use support::synthetic_model;

const SIZE: usize = 4 << 20;

fn model(runs: bool) -> Vec<u8> {
    let mut file = synthetic_model();
    if !runs {
        let name = b"blk.1.ffn_down.weight";
        let at = file.windows(name.len()).position(|w| w == name).unwrap();
        let ty = at + name.len() + 4 + 16;
        file[ty..ty + 4].copy_from_slice(&6u32.to_le_bytes()); // Q5_0
    }
    file.resize(SIZE, 0);
    file
}

/// What the server does.
const WELL: u8 = 0;
/// Answers 404.
const GONE: u8 = 1;
/// Sends 500 bytes of the next body, then answers 404.
const CUT: u8 = 2;

#[derive(Clone, Default)]
struct Switch {
    mode: Arc<AtomicU8>,
    no_ranges: Arc<AtomicBool>,
}

/// Plain HTTP on this computer, one connection per request.
fn serve(file: Vec<u8>) -> (u16, Switch) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let switch = Switch::default();
    let theirs = switch.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let first = lines.next().and_then(Result::ok).unwrap_or_default();
            let mut range = None;
            for line in lines.by_ref().map_while(Result::ok) {
                if line.is_empty() {
                    break;
                }
                let line = line.to_ascii_lowercase();
                if let Some(value) = line.strip_prefix("range: bytes=") {
                    let (from, to) = value.split_once('-').unwrap();
                    range = Some((from.parse::<usize>().unwrap(), to.parse::<usize>().ok()));
                }
            }
            let mode = theirs.mode.load(Ordering::SeqCst);
            if mode == GONE {
                let _ = stream.write_all(b"HTTP/1.1 404 No\r\nContent-Length: 0\r\n\r\n");
                continue;
            }
            let range = range.filter(|_| !theirs.no_ranges.load(Ordering::SeqCst));
            let (status, from, to) = match range {
                Some((from, to)) => ("206 Part", from, to.map_or(file.len(), |to| to + 1)),
                None => ("200 OK", 0, file.len()),
            };
            let mut head = format!(
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: \"one\"\r\nConnection: close\r\n",
                to - from
            );
            if range.is_some() {
                head += &format!("Content-Range: bytes {from}-{}/{}\r\n", to - 1, file.len());
            }
            let _ = stream.write_all((head + "\r\n").as_bytes());
            if first.starts_with("HEAD") {
                continue;
            }
            let mut body = &file[from..to];
            if mode == CUT && body.len() > 500 {
                body = &body[..500];
                theirs.mode.store(GONE, Ordering::SeqCst);
            }
            let _ = stream.write_all(body);
        }
    });
    (port, switch)
}

struct Run {
    wire: Std,
    volume: RamVolume,
    fetcher: Fetcher<Std>,
    begin: Instant,
    skipped: u64,
}

impl Run {
    fn start(port: u16, name: &str) -> Self {
        let mut run = Self {
            wire: Std::default(),
            volume: RamVolume::new(Limits::new(64 << 20)),
            fetcher: Fetcher::default(),
            begin: Instant::now(),
            skipped: 0,
        };
        run.say(&format!("start\nhttp://127.0.0.1:{port}/{name}"));
        run
    }

    fn now(&self) -> u64 {
        self.begin.elapsed().as_millis() as u64 + self.skipped
    }

    fn say(&mut self, what: &str) {
        let now = self.now();
        self.fetcher.command(what, &mut self.volume, now).unwrap();
    }

    fn json(&self) -> String {
        self.fetcher.json("ready", self.now())
    }

    fn bytes(&self) -> usize {
        let json = self.json();
        let rest = json.split("\"bytes\":").nth(1).unwrap();
        rest.split(',').next().unwrap().parse().unwrap()
    }

    /// Runs until the download waits for a person or has ended.
    fn rest(&mut self) -> State {
        let started = Instant::now();
        loop {
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "{}",
                self.json()
            );
            let now = self.now();
            self.fetcher
                .turn(&mut self.wire, &mut System::new(), &mut self.volume, now);
            match self.fetcher.state() {
                State::Ready => self.say("go"),
                state @ (State::Paused | State::Done | State::Failed(_)) => return state,
                _ if !self.fetcher.busy() => self.skipped += 1000,
                _ => std::thread::sleep(Duration::from_micros(50)),
            }
        }
    }
}

#[test]
fn a_file_that_cannot_run_is_stopped_early_and_taken_on_request() {
    let (port, switch) = serve(model(false));
    let mut run = Run::start(port, "m.gguf");
    assert_eq!(run.rest(), State::Paused);
    assert!(
        run.json()
            .contains("\"cannot_run\":\"This phone cannot run"),
        "{}",
        run.json()
    );
    let fetched = run.bytes();
    assert!(fetched < 512 << 10, "{fetched} of {SIZE}");
    // It stays so, and keeps what is there.
    for _ in 0..1000 {
        run.skipped += 60_000;
        assert_eq!(run.rest(), State::Paused);
        let now = run.now();
        assert_eq!(run.volume.expire(now, 600_000), 0);
    }
    // Load it anyway: not asked again, not even after a failure and a retry.
    switch.mode.store(GONE, Ordering::SeqCst);
    run.say("resume");
    assert!(!run.json().contains("cannot_run"));
    assert!(matches!(run.rest(), State::Failed(_)));
    switch.mode.store(WELL, Ordering::SeqCst);
    run.say("retry");
    assert_eq!(run.rest(), State::Done);
    assert_eq!(run.volume.stat("m.gguf").unwrap().size, SIZE as u64);
}

#[test]
fn it_can_be_thrown_away_and_is_asked_again_next_time() {
    let (port, _) = serve(model(false));
    let mut run = Run::start(port, "m.gguf");
    assert_eq!(run.rest(), State::Paused);
    run.say("cancel");
    assert!(run.volume.writes().is_empty());
    run.say(&format!("start\nhttp://127.0.0.1:{port}/m.gguf"));
    assert_eq!(run.rest(), State::Paused);
    assert!(run.json().contains("cannot_run"));
}

#[test]
fn a_server_without_ranges_does_not_ask_in_a_circle() {
    let (port, switch) = serve(model(false));
    switch.no_ranges.store(true, Ordering::SeqCst);
    let mut run = Run::start(port, "m.gguf");
    assert_eq!(run.rest(), State::Paused);
    run.say("resume");
    assert_eq!(run.rest(), State::Done);
}

#[test]
fn a_failure_before_the_header_was_seen_is_judged_after_the_retry() {
    let (port, switch) = serve(model(false));
    let mut run = Run::start(port, "m.gguf");
    // The question of size is answered; the body is what gets cut.
    while run.fetcher.state() != State::Ready {
        let now = run.now();
        run.fetcher
            .turn(&mut run.wire, &mut System::new(), &mut run.volume, now);
    }
    switch.mode.store(CUT, Ordering::SeqCst);
    assert!(matches!(run.rest(), State::Failed(_)));
    assert!(!run.json().contains("cannot_run"));
    switch.mode.store(WELL, Ordering::SeqCst);
    run.say("retry");
    assert_eq!(run.rest(), State::Paused);
    assert!(run.json().contains("cannot_run"));
}

#[test]
fn a_good_model_and_an_unjudged_file_go_through_unbroken() {
    for file in [
        model(true),
        [b"GGUF\x03\0\0\0".as_slice(), &[0xff; 3 << 20]].concat(),
    ] {
        let (port, _) = serve(file);
        let mut run = Run::start(port, "m.gguf");
        assert_eq!(run.rest(), State::Done, "{}", run.json());
        assert!(!run.json().contains("cannot_run"));
    }
}

#[test]
fn a_part_of_a_model_is_said_to_be_one() {
    let (port, _) = serve(model(true));
    let mut run = Run::start(port, "m-00001-of-00003.gguf");
    while run.fetcher.state() != State::Ready {
        let now = run.now();
        run.fetcher
            .turn(&mut run.wire, &mut System::new(), &mut run.volume, now);
    }
    assert!(
        run.json().contains("\"note\":\"This is part 1 of 3"),
        "{}",
        run.json()
    );
    run.say("go");
    assert_eq!(run.rest(), State::Done);
    assert!(run.json().contains("\"note\""));
}
