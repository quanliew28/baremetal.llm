//! One download as a person sees it: started by an address, looked at, let go
//! on, paused, stopped. The page's `/api/download` speaks to this.

use alloc::format;
use alloc::string::{String, ToString};
use core::fmt::{self, Write as _};
use core::net::Ipv4Addr;

use file_share::{FileError, Volume, WriteId};
use model_store::early::{self, Early};
use net_download::{parse_sha256, resolve_url, Download, Job, Notice, Origin, Reason, State, Why};
use net_http::{Error, Scheme, Url};
use net_tls::{Random, Roots};

use crate::{Carrier, Trust, Wire};

/// The earliest time taken for true: 2025-01-01. The phone starts in 1970.
const EARLIEST: u64 = 1_735_689_600;
/// 2100-01-01.
const LATEST: u64 = 4_102_444_800;

/// The time of day, as a person's computer told it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clock {
    /// Seconds since 1970 at the phone's own time 0.
    base: Option<u64>,
}

impl Clock {
    /// `unix_s` is now, at `now_ms` of the phone's own clock. Not taken if it
    /// cannot be true.
    pub fn set(&mut self, unix_s: u64, now_ms: u64) -> bool {
        let fits = (EARLIEST..LATEST).contains(&unix_s);
        if fits {
            self.base = Some(unix_s.saturating_sub(now_ms / 1000));
        }
        fits
    }

    pub fn now(&self, now_ms: u64) -> Option<u64> {
        self.base.map(|base| base + now_ms / 1000)
    }
}

/// The first look at a file's header; each next one at half again as much.
const FIRST_LOOK: u64 = 64 << 10;

/// What the header of the file on its way said.
#[derive(Default)]
struct Look {
    /// The partial file looked at, and how much of it must be there for the
    /// next look; no next look once the header was read.
    part: Option<WriteId>,
    next: Option<u64>,
    /// Why the phone cannot run it, and whether a person wants it all the same.
    cannot_run: Option<String>,
    anyway: bool,
}

pub struct Fetcher<W: Wire> {
    download: Download,
    carrier: Carrier<W>,
    /// Read from the image when the first https download starts.
    roots: Option<Roots>,
    pub clock: Clock,
    name: String,
    host: String,
    look: Look,
}

impl<W: Wire> Default for Fetcher<W> {
    fn default() -> Self {
        Self {
            download: Download::default(),
            carrier: Carrier::default(),
            roots: None,
            clock: Clock::default(),
            name: String::new(),
            host: String::new(),
            look: Look::default(),
        }
    }
}

impl<W: Wire> fmt::Debug for Fetcher<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fetcher({:?})", self.download)
    }
}

/// What was typed: a web address, a Hugging Face page of a file, or
/// `owner/repository/file.gguf` there. The address to ask, and the file's name.
pub fn address(text: &str) -> Result<(Url, String), &'static str> {
    const WHAT: &str = "Give the address of a .gguf file, or owner/repository/file.gguf.";
    let text = text.trim();
    let full = if text.starts_with("https://huggingface.co/") {
        text.replacen("/blob/", "/resolve/", 1)
    } else if text.contains("://") {
        text.into()
    } else {
        let mut parts = text.splitn(3, '/');
        let (Some(owner), Some(repo), Some(file)) = (parts.next(), parts.next(), parts.next())
        else {
            return Err(WHAT);
        };
        resolve_url(&format!("{owner}/{repo}"), "main", file).map_err(|_| WHAT)?
    };
    let url = Url::parse(&full).map_err(|_| WHAT)?;
    // Without TLS nobody vouches for the bytes: only at home.
    let home = |ip: Ipv4Addr| ip.is_private() || ip.is_link_local() || ip.is_loopback();
    let host = format!("{}", url.host);
    if url.scheme == Scheme::Http && !host.parse().is_ok_and(home) {
        return Err("Only https addresses are taken, but for a computer on your own network.");
    }
    let place = url.without_query();
    let last = place.rsplit('/').next().unwrap_or("");
    let name = plain(last).ok_or(WHAT)?;
    if !name.to_ascii_lowercase().ends_with(".gguf") {
        return Err(WHAT);
    }
    Ok((url, name))
}

/// A path's last part with its `%xx` undone; none if that is no file name.
fn plain(part: &str) -> Option<String> {
    let mut bytes = part.bytes();
    let mut out = alloc::vec::Vec::new();
    while let Some(b) = bytes.next() {
        out.push(match b {
            b'%' => {
                let hex = [bytes.next()?, bytes.next()?];
                let hex = core::str::from_utf8(&hex).ok()?;
                u8::from_str_radix(hex, 16).ok()?
            }
            b => b,
        });
    }
    let name = String::from_utf8(out).ok()?;
    file_share::check_path(&name).ok()?;
    (!name.contains('/')).then_some(name)
}

/// The reason as a sentence. No address, header or token is in it.
pub fn sentence(reason: Reason) -> String {
    match reason {
        Reason::Http(Error::Tls(net_http::TlsFault::NoClock)) => {
            "The phone does not know the date, and needs it to check who the server is.".into()
        }
        Reason::Http(why) => {
            let why = why.to_string();
            let mut letters = why.chars();
            let first = letters.next().map(|c| c.to_ascii_uppercase());
            first.into_iter().chain(letters).chain(['.']).collect()
        }
        Reason::File(FileError::Full) => "There is not enough room on the phone.".into(),
        Reason::File(_) => "The file could not be written.".into(),
        Reason::Gated(_) => {
            "The server wants a login: accept the model's licence on its page, and give a token."
                .into()
        }
        Reason::Exists => "A file of that name is there already.".into(),
        Reason::Busy => "Another download is running.".into(),
        Reason::NoSize => "The server does not say how large the file is.".into(),
        Reason::NotGguf => "This is not a GGUF model file.".into(),
        Reason::WrongSize => "The file has another size than the server said.".into(),
        Reason::Conflict => "The server offers another file than the SHA-256 given.".into(),
        Reason::Unstable => "The file changed on the server again and again.".into(),
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Text in a JSON string.
fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl<W: Wire> Fetcher<W> {
    /// Whether anything is going on that wants the network.
    pub fn busy(&self) -> bool {
        self.download.wants().is_some() || self.download.state() == State::Checking
    }

    pub fn state(&self) -> State {
        self.download.state()
    }

    /// `start`, then lines: the address, a SHA-256 or nothing, a token or
    /// nothing; or one of `go`, `pause`,
    /// `resume`, `retry`, `cancel`.
    pub fn command(&mut self, text: &str, store: &mut dyn Volume, now: u64) -> Result<(), String> {
        let mut lines = text.lines().map(str::trim);
        match lines.next() {
            Some("start") => {
                let (url, name) = address(lines.next().unwrap_or(""))?;
                let wanted = match lines.next().filter(|l| !l.is_empty()) {
                    None => None,
                    Some(text) => {
                        let sum = parse_sha256(text).ok_or("A SHA-256 has 64 hex digits.")?;
                        Some((sum, Origin::User))
                    }
                };
                let token = lines.next().filter(|l| !l.is_empty()).map(String::from);
                if token.is_some() && url.scheme == Scheme::Http {
                    return Err("A token is only sent over https.".into());
                }
                let job = Job {
                    url: url.text(),
                    target: name.clone(),
                    replace: false,
                    wanted,
                    token,
                };
                self.download.start(job, store, now).map_err(sentence)?;
                (self.name, self.host) = (name, format!("{}", url.host));
                self.look = Look::default();
            }
            Some("go") => self.download.go(store, now),
            Some("pause") => self.download.pause(store),
            // Also "load it anyway", after the header said it cannot run.
            Some("resume") => {
                self.look.anyway |= self.look.cannot_run.take().is_some();
                self.download.resume(store, now);
            }
            Some("retry") => self.download.retry(now),
            Some("cancel") => self.download.cancel(store),
            _ => return Err("Not a thing to do with a download.".into()),
        }
        Ok(())
    }

    /// Moves it on; call it every turn of the main loop.
    pub fn turn(
        &mut self,
        wire: &mut W,
        random: &mut dyn Random,
        store: &mut dyn Volume,
        now: u64,
    ) {
        // Also between two tries and while paused, or the partial file is
        // taken for one that nobody wants. The root certificates are only
        // read when a connection is.
        if self.download.wants().is_none() {
            self.carrier.drop_job(wire);
            self.download.tick(store, now);
        } else {
            self.carry(wire, random, store, now);
        }
        self.look_at_header(store, now);
    }

    fn carry(&mut self, wire: &mut W, random: &mut dyn Random, store: &mut dyn Volume, now: u64) {
        let roots = self.roots.get_or_insert_with(Roots::mozilla);
        let mut trust = Trust {
            roots,
            unix_time: self.clock.now(now),
            random,
        };
        self.carrier
            .turn(wire, &mut trust, &mut self.download, store, now);
    }

    /// Pauses a download whose file the phone could not run, as soon as the
    /// bytes that are there say so. A header that cannot be judged stops
    /// nothing.
    fn look_at_header(&mut self, store: &mut dyn Volume, now: u64) {
        if self.download.state() != State::Loading || self.look.anyway {
            return;
        }
        let (Some(part), Some(total)) = (self.download.part(), self.download.size()) else {
            return;
        };
        if self.look.part != Some(part) {
            self.look = Look {
                part: Some(part),
                next: Some(FIRST_LOOK.min(total)),
                ..Look::default()
            };
        }
        let have = self.download.progress(now).bytes;
        if self.look.next.is_none_or(|next| have < next) {
            return;
        }
        let download = &self.download;
        let mut read = |offset, buf: &mut [u8]| download.read_part(store, offset, buf).unwrap_or(0);
        let said = early::judge(&self.name, total, have, &mut read);
        self.look.next = None;
        match said {
            Early::More if have < total => {
                self.look.next = Some(total.min(have + (have / 2).max(FIRST_LOOK)));
            }
            Early::Cannot(why) => {
                self.look.cannot_run = Some(why);
                self.download.pause(store);
            }
            Early::More | Early::Runs | Early::Unknown => {}
        }
    }

    /// For the page. `network`: how the network is, one word.
    pub fn json(&self, network: &str, now: u64) -> String {
        let state = self.download.state();
        let (word, why) = match state {
            State::Idle => ("idle", None),
            State::Asking => ("asking", None),
            State::Ready => ("ready", None),
            State::Loading => ("loading", None),
            State::Paused => ("paused", None),
            State::Checking => ("checking", None),
            State::Done => ("done", None),
            State::Failed(reason) => ("failed", Some(sentence(reason))),
        };
        let mut out = format!(
            "{{\"state\":\"{word}\",\"network\":{},\"clock\":{}",
            quote(network),
            self.clock.now(now).is_some()
        );
        if state != State::Idle {
            let number = |n: Option<u64>| n.map_or("null".into(), |n| n.to_string());
            let p = self.download.progress(now);
            let _ = write!(
                out,
                ",\"name\":{},\"host\":{},\"bytes\":{},\"total\":{},\"rate\":{},\"left_s\":{}",
                quote(&self.name),
                quote(&self.host),
                p.bytes,
                number(p.total.or(self.download.size())),
                number(p.rate),
                number(p.seconds_left)
            );
        }
        if let Some(why) = why {
            let _ = write!(out, ",\"why\":{}", quote(&why));
        }
        if let (State::Paused, Some(why)) = (state, &self.look.cannot_run) {
            let _ = write!(out, ",\"cannot_run\":{}", quote(why));
        }
        if let (false, Some((part, parts))) = (state == State::Idle, early::part_of(&self.name)) {
            let note = format!(
                "This is part {part} of {parts} of one model. Each part is downloaded by itself; \
                 the model can be loaded when all {parts} are on the phone."
            );
            let _ = write!(out, ",\"note\":{}", quote(&note));
        }
        if let Some(Notice::StartedOver(why)) = self.download.notice() {
            let why = match why {
                Why::Changed => "the file on the server changed",
                Why::NoRange => "the server cannot go on in the middle",
                Why::Lost => "what had come before was gone",
                Why::Unverified => "what had come before could not be checked",
            };
            let _ = write!(out, ",\"started_over\":{}", quote(why));
        }
        if let Some(report) = self.download.report() {
            let matched = match report.matched {
                Some(Origin::User) => "\"user\"",
                Some(Origin::Catalogue) => "\"catalogue\"",
                Some(Origin::SameServer) => "\"server\"",
                None => "null",
            };
            let sum = hex(&report.sha256);
            let _ = write!(out, ",\"sha256\":\"{sum}\",\"matched\":{matched}");
        }
        out.push('}');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_person_types_becomes_an_address() {
        let hf = "https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories260K.gguf";
        for text in [
            "ggml-org/tiny-llamas/stories260K.gguf",
            hf,
            " https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories260K.gguf\n",
        ] {
            let (url, name) = address(text).unwrap();
            assert_eq!(url.text(), hf);
            assert_eq!(name, "stories260K.gguf");
        }
        let (_, name) = address("https://a.example/x/my%20model.gguf?download=true").unwrap();
        assert_eq!(name, "my model.gguf");
        assert!(address("http://192.168.2.1:8000/m.gguf").is_ok());
        for bad in [
            "",
            "model.gguf",
            "http://a.example/m.gguf",
            "http://8.8.8.8/m.gguf",
            "ftp://a.example/m.gguf",
            "https://a.example/m.exe",
            "https://a.example/..%2Fm.gguf",
            "https://a.example/%zz.gguf",
            "https://user:pw@a.example/m.gguf",
        ] {
            assert!(address(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_clock_takes_only_what_can_be_true() {
        let mut clock = Clock::default();
        assert!(!clock.set(5, 0) && !clock.set(u64::MAX, 0));
        assert_eq!(clock.now(1), None);
        assert!(clock.set(1_800_000_000, 60_000));
        assert_eq!(clock.now(90_000), Some(1_800_000_030));
    }
}
