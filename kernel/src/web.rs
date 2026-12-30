//! The chat's web page over the USB cable (`bmllm.net=usb`): the frames of the
//! phone's network card go to `web_chat`, and its requests to the App.
//!
//! [`Web::poll`] only moves frames and files, and may run in the middle of an
//! engine step; [`Web::serve`] also answers for the App, between steps.

use alloc::format;
use alloc::string::String;

use file_share::{FileError, Ownership};
use net_fetch::Fetcher;
use net_tls::{NoRandom, Random};
use tui::app::App;
use tui::engine::Picture;
use tui::input::UiAction;
use web_chat::net::{Net, RadioLink, Role};
use web_chat::v1;
use web_chat::{Ask, Disk, Link, Server, Ticket};

use crate::board::usb;
use crate::files::Shared;

/// Between two looks at whether the chat changed, for pages that wait.
const NEWS_NS: u64 = 50_000_000;
/// For an answer to leave before the App loads a model and nothing else runs.
const FLUSH_NS: u64 = 100_000_000;
/// Between two publications of the context panel. A change the page asks for
/// waits as long.
const CONTEXT_NS: u64 = 1_000_000_000;

struct Card;

impl Link for Card {
    fn receive(&mut self, frame: &mut [u8]) -> Option<usize> {
        usb::net_receive(|got| {
            let n = got.len().min(frame.len());
            frame[..n].copy_from_slice(&got[..n]);
            n
        })
    }
    fn room(&mut self) -> bool {
        usb::net_room()
    }
    fn send(&mut self, frame: &[u8]) {
        // TCP sends a dropped one again.
        let _ = usb::net_send(frame.len(), |to| to.copy_from_slice(frame));
    }
}

/// The phone's generator, for TLS.
struct Hardware;

impl Random for Hardware {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom> {
        crate::random::fill(out).map_err(|_| NoRandom)
    }
}

/// The App's four calls, for the API's requests.
struct Phone<'a>(&'a mut App);

impl v1::Model for Phone<'_> {
    fn get(&mut self, route: &v1::Route) -> Result<String, v1::ApiError> {
        self.0.api_get(route)
    }
    fn post(&mut self, route: &v1::Route, body: &[u8]) -> Result<v1::JobId, v1::ApiError> {
        self.0.api_post(route, body)
    }
    fn take(&mut self, id: v1::JobId) -> Option<v1::ApiPart> {
        self.0.api_take(id)
    }
    fn cancel(&mut self, id: v1::JobId) {
        self.0.api_cancel(id);
    }
}

/// The panel is the App's, so the page and the phone's screen show one thing.
impl web_chat::Context for Phone<'_> {
    fn status(&mut self) -> String {
        self.0.web_context().unwrap_or_else(|| "null".into())
    }
    fn change(&mut self, choice: &str) -> Result<(), String> {
        self.0.web_context_change(choice)
    }
}

pub struct Web {
    server: Server<Card>,
    fetcher: Fetcher<Net<Card>>,
    next_news_ns: u64,
    next_context_ns: u64,
    up: bool,
    /// The phone's address now; none until a network gives one.
    address: Option<core::net::Ipv4Addr>,
    code: String,
    files: Option<Shared>,
}

/// Six digits and a seed, from the hardware generator.
fn secrets() -> Result<(String, u64), &'static str> {
    let mut bytes = [0u8; 16];
    crate::random::fill(&mut bytes)?;
    Ok(from_bytes(&bytes))
}

/// The same from the counter, which runs at 19.2 MHz since the phone was
/// switched on: enough for a code that allows five guesses a minute, on a
/// cable. That is no key, and no key is ever made so.
fn weak_secrets() -> (String, u64) {
    println!("BMLLM: RNG FAIL: the access code comes from the counter");
    let mut hash = benchmark::sha256::Sha256::new();
    for _ in 0..64 {
        hash.update(&crate::board::timer::now_ns().to_le_bytes());
        core::hint::spin_loop();
    }
    let digest = hash.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    from_bytes(&bytes)
}

fn from_bytes(bytes: &[u8; 16]) -> (String, u64) {
    let number = u128::from_le_bytes(*bytes);
    let (low, high) = (number as u64, (number >> 64) as u64);
    (format!("{:06}", low % 1_000_000), high)
}

fn from_hex(text: &str) -> Option<[u8; 32]> {
    let mut out = [0; 32];
    if text.len() != 64 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(text.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(out)
}

fn words(bootargs: Option<&str>) -> impl Iterator<Item = &str> {
    bootargs.unwrap_or("").split_ascii_whitespace()
}

impl Web {
    /// The server, if this boot asked for it.
    pub fn new(bootargs: Option<&str>, app: &mut App, files: Option<Shared>) -> Option<Web> {
        if !usb::net_requested(bootargs) || !usb::is_active() {
            return None;
        }
        // No fallback: a phone that was meant to join a network must not start
        // handing out addresses on it.
        let role = match Role::from_bootargs(bootargs.unwrap_or("")) {
            Ok(role) => role,
            Err(why) => {
                println!("BMLLM: WEB off, network role refused: {:?}", why);
                app.set_web_line(Some(format!("network off, role refused: {why:?}")));
                return None;
            }
        };
        let own = role.own_network();
        let (code, seed) = match secrets() {
            Ok(secrets) => secrets,
            // Good enough on a cable of one's own, and nowhere else.
            Err(_) if own => weak_secrets(),
            Err(why) => {
                println!("BMLLM: WEB off, no random numbers: {}", why);
                app.set_web_line(Some("network off: no random numbers".into()));
                return None;
            }
        };
        let mut web = Web {
            server: Server::with_role(Card, code.clone(), seed, role),
            fetcher: Fetcher::default(),
            next_news_ns: 0,
            next_context_ns: 0,
            up: false,
            address: None,
            code,
            files,
        };
        if words(bootargs).any(|w| w == "bmllm.net_page=all") {
            web.server.answer_all();
        }
        // Nobody gets in before a person switches it on and makes a key on the
        // page, or gave this start the hash of one made before.
        web.server
            .offer_api(|out| crate::random::fill(out).is_ok());
        let kept = words(bootargs).find_map(|w| w.strip_prefix("bmllm.api_key="));
        let kept = kept.map(from_hex);
        match kept {
            Some(Some(sha256)) => web.server.keep_api_key(sha256),
            Some(None) => println!("BMLLM: WEB bmllm.api_key refused: 64 hex digits are needed"),
            None => {}
        }
        let air = words(bootargs).find_map(|w| w.strip_prefix("bmllm.api_wifi_key="));
        match air.map(from_hex) {
            Some(Some(sha256)) => web.server.keep_air_api_key(sha256),
            Some(None) => {
                println!("BMLLM: WEB bmllm.api_wifi_key refused: 64 hex digits are needed");
            }
            None => {}
        }
        let on = matches!(kept, Some(Some(_))) || words(bootargs).any(|w| w == "bmllm.api=on");
        app.offer_api(on);
        web.server.turn_api(on);
        println!("BMLLM: WEB api={}", if on { "on" } else { "off" });
        // Until the cable's network is open: a lease is asked for only then.
        web.server.net().set_link(false);
        web.address = web.server.net().address();
        web.print_address();
        app.set_web_line(Some(web.line()));
        Some(web)
    }

    /// For the screen: where the page is, or that there is no address yet.
    fn line(&self) -> String {
        match self.address {
            Some(ip) => format!("web page: http://{ip}  code: {}", self.code),
            None => "web page: waiting for an address from the network".into(),
        }
    }

    pub fn poll(&mut self, now_ns: u64) {
        let now_ms = now_ns / 1_000_000;
        let Some(files) = &self.files else {
            return self.server.poll_files(now_ms, None);
        };
        // Lent in the middle of an engine step too, or a file would move only
        // 32 KiB per token. Files that are in use then wait for the next poll.
        match files.try_borrow_mut() {
            Ok(mut files) => {
                self.server.poll_files(now_ms, Some(&mut files.volume));
                let net = self.server.net();
                self.fetcher
                    .turn(net, &mut Hardware, &mut files.volume, now_ms);
            }
            Err(_) => self.server.poll(now_ms),
        }
    }

    /// Where the page is, for a console that came late.
    pub fn print_address(&self) {
        match self.address {
            Some(ip) => println!(
                "BMLLM: WEB link={} served={} url=http://{} code={}",
                self.up,
                self.server.served(),
                ip,
                self.code
            ),
            None => println!("BMLLM: WEB link={} no address yet", self.up),
        }
    }

    /// The second interface, for connections out.
    pub fn attach_wifi(&mut self, wifi: alloc::boxed::Box<Net<RadioLink>>) {
        self.server.net().attach_wifi(wifi);
    }

    /// Serves the settings page to the Wi-Fi network, or no more. Answers with
    /// its code: new each time, and never one that could be guessed.
    pub fn serve_wifi(&mut self, on: bool) -> Result<Option<String>, &'static str> {
        let code = match on {
            true => Some(secrets()?.0),
            false => None,
        };
        match self.server.serve_air(code.clone()) || !on {
            true => Ok(code),
            false => Err("there is no Wi-Fi interface"),
        }
    }

    /// Serves the API to that network, or no more.
    pub fn serve_wifi_api(&mut self, on: bool) -> bool {
        self.server.turn_air_api(on)
    }

    pub fn has_wifi_key(&self) -> bool {
        self.server.has_air_api_key()
    }

    pub fn wifi(&mut self) -> Option<&Net<RadioLink>> {
        self.server.net().wifi()
    }

    pub fn set_health(&mut self, json: String) {
        self.server.set_health(json);
    }

    /// Whether a file is on its way, either way.
    pub fn transferring(&self) -> bool {
        self.server.transferring() || self.fetcher.busy()
    }

    /// The page asked to stop the reply.
    pub fn stop_asked(&self) -> bool {
        self.server.stop_asked()
    }

    pub fn serve(&mut self, app: &mut App, clock: &dyn Fn() -> u64) {
        self.poll(clock());
        self.server.turn_api(app.api_on());
        if self.server.take_stop() {
            app.on_action(UiAction::Cancel);
        }
        while let Some((ticket, ask)) = self.server.take() {
            self.answer(app, ticket, ask, clock);
            self.next_news_ns = 0;
        }
        if self.server.serve_api(&mut Phone(app), clock() / 1_000_000) {
            self.poll(clock());
        }
        // The loop is between engine steps here; the engine refuses a change
        // while a turn runs.
        if clock() >= self.next_context_ns {
            self.server
                .serve_context(&mut Phone(app), clock() / 1_000_000);
            self.next_context_ns = clock() + CONTEXT_NS;
            self.next_news_ns = 0;
        }
        let now = clock();
        if now >= self.next_news_ns {
            self.next_news_ns = now + NEWS_NS;
            if self.server.waiting() {
                let version = app.web_version();
                self.server.news(version, now / 1_000_000, |have, keep| {
                    app.web_chat(version, have, keep)
                });
            }
            let up = usb::net_up();
            let address = self.server.net().address();
            if up != self.up || address != self.address {
                if up != self.up {
                    self.server.net().set_link(up);
                }
                (self.up, self.address) = (up, address);
                self.print_address();
                app.set_web_line(Some(self.line()));
            }
        }
    }

    fn answer(&mut self, app: &mut App, ticket: Ticket, ask: Ask, clock: &dyn Fn() -> u64) {
        let done = match ask {
            Ask::Models => Ok(app.web_models()),
            Ask::Chats => Ok(app.web_chats()),
            Ask::Send(text, media) => {
                let media = media.map(|media| match media {
                    web_chat::Media::Picture(p) => tui::engine::Media::Picture(Picture {
                        width: p.width,
                        height: p.height,
                        rgb: p.rgb,
                    }),
                    web_chat::Media::Sound(s) => tui::engine::Media::Sound(s),
                });
                app.web_send(&text, media).map(|()| "{}".into())
            }
            Ask::Speak => app.web_speak().map(|()| "{}".into()),
            Ask::Said => match app.web_said() {
                Some(wav) => return self.server.answer_wav(ticket, wav, clock() / 1_000_000),
                None => Err("There is no sound."),
            },
            Ask::New => app.web_new().map(|()| "{}".into()),
            Ask::Disk(wish) => self.disk(wish),
            Ask::Download(order) => match self.download(order, clock() / 1_000_000) {
                Ok(json) => Ok(json),
                Err(why) => return self.reply(ticket, Err(&why), clock()),
            },
            Ask::Time(now) => match self.fetcher.clock.set(now, clock() / 1_000_000) {
                true => Ok("{}".into()),
                false => Err("That is not the time of day."),
            },
            Ask::Settings(None) => Ok(app.web_settings()),
            // Its refusals are JSON already.
            Ask::Settings(Some(sent)) => match app.web_settings_change(&sent) {
                Ok(json) => Ok(json),
                Err(json) => return self.server.answer(ticket, 409, &json, clock() / 1_000_000),
            },
            Ask::Reboot => app.web_reboot().map(|()| "{}".into()),
            Ask::Open(id) => app.web_open(id).map(|()| "{}".into()),
            Ask::Rename(id, name) => app.web_rename(id, &name).map(|()| "{}".into()),
            Ask::Export(id) => match app.web_export(id) {
                Ok((title, text)) => {
                    let now = clock() / 1_000_000;
                    return self
                        .server
                        .answer_text_file(ticket, id, &title, text.as_bytes(), now);
                }
                Err(why) => Err(why),
            },
            Ask::Model(id) => {
                let may = app.web_may_load(&id);
                self.reply(ticket, may.map(|()| "{}".into()), clock());
                if may.is_ok() {
                    let end = clock() + FLUSH_NS;
                    while clock() < end {
                        self.poll(clock());
                    }
                    app.web_model(&id);
                }
                return;
            }
        };
        self.reply(ticket, done, clock());
    }

    /// Do what a person asks of a download, and say how it is then.
    fn download(&mut self, order: Option<web_chat::Order>, now_ms: u64) -> Result<String, String> {
        if let Some(web_chat::Order(text)) = order {
            let Some(files) = &self.files else {
                return Err("This boot keeps no files (bmllm.files=on).".into());
            };
            let mut files = files
                .try_borrow_mut()
                .map_err(|_| "The files are in use now.")?;
            self.fetcher.command(&text, &mut files.volume, now_ms)?;
        }
        let network = self.server.net().outbound_status().word();
        Ok(self.fetcher.json(network, now_ms))
    }

    /// Do what a person asks of the USB disk, and say how it is then.
    fn disk(&mut self, wish: Disk) -> Result<String, &'static str> {
        let Some(files) = &self.files else {
            return Ok("{\"state\":\"none\",\"why\":null}".into());
        };
        let mut files = files
            .try_borrow_mut()
            .map_err(|_| "The files are in use now.")?;
        let done = match wish {
            Disk::State => Ok(()),
            Disk::Give => files.give(),
            Disk::Take => files.take(false).map(|_| ()),
            Disk::Force => files.take(true).map(|_| ()),
            Disk::Accept => files.accept(),
            Disk::Repair => files.give_for_repair(),
            Disk::Reformat => files.reformat(),
        };
        done.map_err(|e| match e {
            FileError::NotFound => "This boot has no USB disk.",
            FileError::Busy => {
                "The USB disk is in use. Wait for its transfers, or eject it on the computer."
            }
            FileError::ReadOnly => "The USB disk is read-only.",
            FileError::Corrupt => "The USB disk cannot be read. It can only be emptied.",
            _ => "The USB disk failed.",
        })?;
        let state = match files.disk_state() {
            None => "none",
            Some(Ownership::LocalReadWrite) => "phone",
            Some(Ownership::LocalReadOnly) => "read_only",
            Some(Ownership::HostOwned) => "computer",
            Some(Ownership::RecoveryRequired) => "recovery",
            Some(_) => "busy",
        };
        // The reasons are plain sentences of `file_share`: no escapes.
        let why = files
            .disk_reason()
            .map_or("null".into(), |w| format!("\"{w}\""));
        Ok(format!("{{\"state\":\"{state}\",\"why\":{why}}}"))
    }

    fn reply(&mut self, ticket: Ticket, done: Result<String, &str>, now_ns: u64) {
        let (status, json) = match done {
            Ok(json) => (200, json),
            // The refusals are plain sentences: nothing in them needs escapes.
            Err(why) => (409, format!("{{\"error\":\"{why}\"}}")),
        };
        self.server
            .answer(ticket, status, &json, now_ns / 1_000_000);
    }
}
