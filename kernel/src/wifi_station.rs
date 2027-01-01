//! `bmllm.wifi=on`: the Wi-Fi page and, when a person turns the radio on
//! there, a second network interface for the phone's own connections. It
//! serves nothing. Without the word there is no page and no radio.
//!
//! The console is told the radio's state and whether there is an address:
//! never a network's name, a password or a hardware address.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use platform_alioth::failsafe::long_step;
use tui::app::App;
use web_chat::net::{wifi_interface, Net, RadioLink, SharedRadio};
use wlan::radio::{Radio, Seen, Status};
use wlan::rsn::Security;
use wlan::{Mac, Password, Ssid};

use crate::web::Web;

/// Between two looks at what the console and the screen are told.
const TELL_MS: u64 = 500;

/// The platform's radio. None without its firmware in the image: the page then
/// says so.
fn platform_radio() -> Option<Box<dyn Radio>> {
    let radio = platform_alioth::wifi::radio(|line| println!("BMLLM: wifi {line}"))?;
    Some(Box::new(radio))
}

/// Starting takes over a second in one step: the watchdog is told.
struct Patient(Box<dyn Radio>);

impl Radio for Patient {
    fn status(&self) -> Status {
        self.0.status()
    }
    fn mac(&self) -> Option<Mac> {
        self.0.mac()
    }
    fn turn_on(&mut self, country: [u8; 2]) {
        let _long = long_step();
        self.0.turn_on(country);
    }
    fn turn_off(&mut self) {
        let _long = long_step();
        self.0.turn_off();
    }
    fn scan(&mut self) {
        self.0.scan();
    }
    fn seen(&self) -> Vec<Seen> {
        self.0.seen()
    }
    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security) {
        // Deriving the key from a password takes a while.
        let _long = long_step();
        self.0.join(ssid, password, shown);
    }
    fn leave(&mut self) {
        self.0.leave();
    }
    fn poll(&mut self, now_ms: u64) {
        self.0.poll(now_ms);
    }
    fn send(&mut self, ethernet: &[u8]) -> bool {
        self.0.send(ethernet)
    }
    fn receive(&mut self) -> Option<Vec<u8>> {
        self.0.receive()
    }
}

pub struct Station {
    radio: SharedRadio,
    /// The interface, while there is no web server to hold it.
    own: Option<Box<Net<RadioLink>>>,
    tell_ms: u64,
    told: (Status, Option<core::net::Ipv4Addr>),
    page: Page,
    /// Whether the API is served; `Err`: it could not be.
    api: Result<bool, ()>,
    api_key: bool,
}

/// The settings page over Wi-Fi.
#[derive(PartialEq)]
enum Page {
    Off,
    /// With its code.
    On(String),
    /// Not tried again until it is turned off.
    Failed(&'static str),
}

impl Station {
    /// Offers the page on the screen, and takes the radio if there is one.
    pub fn new(bootargs: Option<&str>, app: &mut App, web: Option<&mut Web>) -> Option<Station> {
        let words = || bootargs.unwrap_or("").split_ascii_whitespace();
        if !words().any(|w| w == "bmllm.wifi=on") {
            return None;
        }
        let country = words()
            .find_map(|w| w.strip_prefix("bmllm.wifi_country="))
            .and_then(|c| <[u8; 2]>::try_from(c.as_bytes()).ok());
        let Some(radio) = platform_radio() else {
            app.set_wifi(None, country);
            println!("BMLLM: WIFI no radio in this image");
            return None;
        };
        let radio = SharedRadio::new(Box::new(Patient(radio)));
        app.set_wifi(Some(Box::new(radio.clone())), country);
        // Ports and sequence numbers; no key is made from it.
        let mut seed = [0; 8];
        if crate::random::fill(&mut seed).is_err() {
            seed = crate::board::timer::now_ns().to_le_bytes();
        }
        let interface = wifi_interface(radio.clone(), u64::from_le_bytes(seed));
        let own = match web {
            Some(web) => {
                web.attach_wifi(interface);
                app.offer_wifi_page();
                None
            }
            None => Some(interface),
        };
        println!("BMLLM: WIFI offered, off until turned on at the screen");
        Some(Station {
            radio,
            own,
            tell_ms: 0,
            told: (Status::Off, None),
            page: Page::Off,
            api: Ok(false),
            api_key: false,
        })
    }

    /// The radio's turn and its frames', where no web server gives them one.
    /// Bounded, and may run in the middle of an engine step.
    pub fn poll(&mut self, now_ns: u64) {
        if let Some(net) = &mut self.own {
            net.poll_radio(now_ns / 1_000_000);
        }
    }

    /// [`Self::poll`], and tell the screen and the console what changed.
    pub fn turn(&mut self, app: &mut App, mut web: Option<&mut Web>, now_ns: u64) {
        self.poll(now_ns);
        if let Some(web) = web.as_deref_mut() {
            self.serve(app, web);
        }
        let now_ms = now_ns / 1_000_000;
        if now_ms < self.tell_ms {
            return;
        }
        self.tell_ms = now_ms + TELL_MS;
        let net = match &self.own {
            Some(net) => Some(&**net),
            None => web.and_then(|web| web.wifi()),
        };
        let Some(net) = net else { return };
        let (address, gateway) = (net.address(), net.gateway());
        app.set_wifi_page(match (&self.page, address) {
            (Page::Off, _) => None,
            (Page::On(code), Some(ip)) => Some(format!("Open http://{ip}  code: {code}")),
            (Page::On(_), None) => Some("Waiting for an address...".into()),
            (Page::Failed(why), _) => Some(format!("The page is off: {why}.")),
        });
        app.set_wifi_api(match (self.api, address) {
            (Ok(false), _) => None,
            (Ok(true), Some(ip)) if self.api_key => Some(format!("Address http://{ip}/v1")),
            (Ok(true), Some(_)) => {
                Some("No key yet: make one for Wi-Fi on the web page over the cable.".into())
            }
            (Ok(true), None) => Some("Waiting for an address...".into()),
            (Err(()), _) => Some("The API is off: there is no Wi-Fi interface.".into()),
        });
        let line = address.map(|address| {
            let router = gateway.map_or(String::from("none"), |g| format!("{g}"));
            let ready = if net.internet_ready() {
                ", internet verified"
            } else {
                ""
            };
            format!("Address {address}, router {router}{ready}")
        });
        let fault = net.fault().filter(|_| self.radio.status() == Status::Up);
        app.set_wifi_address(line.or_else(|| fault.map(|f| String::from(f.sentence()))));
        let told = (self.radio.status(), address);
        if told != self.told {
            self.told = told;
            println!(
                "BMLLM: WIFI state={:?} address={:?} router={:?} dns={}",
                told.0,
                told.1,
                gateway,
                net.name_servers().len()
            );
        }
    }

    /// Turns the page on or off as the screen has it. At once, not with the
    /// next telling: off is off.
    fn serve(&mut self, app: &App, web: &mut Web) {
        self.api_key = web.has_wifi_key();
        let api = app.wifi_api_wanted();
        if api != (self.api != Ok(false)) {
            self.api = match web.serve_wifi_api(api) {
                true => Ok(api),
                false => Err(()),
            };
            println!(
                "BMLLM: WIFI api {}",
                if self.api == Ok(true) { "on" } else { "off" }
            );
            self.tell_ms = 0;
        }
        let on = app.wifi_page_wanted();
        if on != (self.page == Page::Off) {
            return;
        }
        self.page = match web.serve_wifi(on) {
            Ok(Some(code)) => Page::On(code),
            Ok(None) => Page::Off,
            Err(why) => Page::Failed(why),
        };
        // The code is for the screen alone.
        let word = match self.page {
            Page::Off => "off",
            Page::On(_) => "on",
            Page::Failed(why) => why,
        };
        println!("BMLLM: WIFI settings page {}", word);
        self.tell_ms = 0;
    }

    /// Before a restart.
    pub fn off(&mut self) {
        self.radio.turn_off();
    }
}
