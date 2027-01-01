//! The Wi-Fi page: the radio's switch, the networks heard and the keys for a
//! country and a password. It is there only when the boot asked for it
//! (`bmllm.wifi=on`). The radio gets its turns elsewhere.
//!
//! A password is held in one buffer that is wiped when it goes, is shown only
//! on request, and never reaches the log, the history or the console.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use wlan::radio::{Radio, Seen, Status};
use wlan::rsn::Security;
use wlan::{Password, Ssid};
use zeroize::Zeroizing;

use super::{App, HitAction, Screen, SystemView};
use crate::input::{UiAction, CONFIRM_TIMEOUT_NS};

/// Between two looks at the radio.
const POLL_NS: u64 = 200_000_000;
/// The longest password: the key itself in hex.
const MOST_PASSWORD: usize = 64;

#[derive(Debug)]
pub(crate) enum Entry {
    /// Two letters, asked before the radio is first turned on.
    Country(String),
    /// `typed` never grows past what it was made with, so no copy is left.
    Password {
        ssid: Ssid,
        /// What the list said of it when it was tapped.
        security: Security,
        typed: Zeroizing<Vec<u8>>,
        shown: bool,
    },
}

pub(crate) struct WifiView {
    /// The boot asked for the page.
    pub offered: bool,
    radio: Option<Box<dyn Radio>>,
    country: Option<[u8; 2]>,
    pub status: Status,
    pub seen: Vec<Seen>,
    pub entry: Option<Entry>,
    /// The network last asked for.
    pub wanted: Option<Ssid>,
    /// An open network tapped once, and until when a second tap joins it.
    armed_open: Option<(Ssid, u64)>,
    /// What was last refused.
    pub message: Option<String>,
    /// What the network layer says about the address.
    pub address: Option<String>,
    /// This boot has a web server that could serve the settings page here.
    pub page_offered: bool,
    /// The person turned that page on, for the network joined now.
    pub page_on: bool,
    /// Where it is and its code, or why it is not there.
    pub page_line: Option<String>,
    /// The person turned the API on, for the network joined now.
    pub api_on: bool,
    /// Where it is, or what it still needs.
    pub api_line: Option<String>,
    /// The radio is to be turned on once the page that says so was drawn.
    pub starting: bool,
    pub drawn: bool,
    /// Look for networks as soon as the radio is ready.
    look: bool,
    next_poll_ns: u64,
}

impl Default for WifiView {
    fn default() -> Self {
        WifiView {
            offered: false,
            radio: None,
            country: None,
            status: Status::Off,
            seen: Vec::new(),
            entry: None,
            wanted: None,
            armed_open: None,
            message: None,
            address: None,
            page_offered: false,
            page_on: false,
            page_line: None,
            api_on: false,
            api_line: None,
            starting: false,
            drawn: false,
            look: false,
            next_poll_ns: 0,
        }
    }
}

impl core::fmt::Debug for WifiView {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "WifiView({:?})", self.status)
    }
}

impl WifiView {
    pub fn has_radio(&self) -> bool {
        self.radio.is_some()
    }

    pub fn on(&self) -> bool {
        self.starting || self.status != Status::Off
    }
}

impl App {
    /// Offers the Wi-Fi page. `radio`: none if this image cannot run one.
    /// `country`: preset by `bmllm.wifi_country=`, else asked for.
    pub fn set_wifi(&mut self, radio: Option<Box<dyn Radio>>, country: Option<[u8; 2]>) {
        self.wifi.offered = true;
        self.wifi.radio = radio;
        self.wifi.country = country.filter(|c| c.iter().all(u8::is_ascii_uppercase));
        self.dirty_full = true;
    }

    /// The address line of the Wi-Fi network, once it gave one.
    pub fn set_wifi_address(&mut self, line: Option<String>) {
        if line != self.wifi.address {
            self.wifi.address = line;
            self.dirty_full |= self.on_wifi_page();
        }
    }

    /// Offers the switch for the settings page over Wi-Fi. It is off then, and
    /// after every start.
    pub fn offer_wifi_page(&mut self) {
        self.wifi.page_offered = true;
        self.dirty_full = true;
    }

    /// Whether the page is to be served now: turned on, and a network joined.
    pub fn wifi_page_wanted(&self) -> bool {
        self.wifi.page_on && self.wifi.status == Status::Up
    }

    /// Where the page is served, for the screen; `None`: nowhere.
    pub fn set_wifi_page(&mut self, line: Option<String>) {
        if line != self.wifi.page_line {
            self.wifi.page_line = line;
            self.dirty_full |= self.on_wifi_page();
        }
    }

    /// Whether the API is to be served now, like the page.
    pub fn wifi_api_wanted(&self) -> bool {
        self.wifi.api_on && self.wifi.status == Status::Up
    }

    /// Where the API is served, for the screen; `None`: nowhere.
    pub fn set_wifi_api(&mut self, line: Option<String>) {
        if line != self.wifi.api_line {
            self.wifi.api_line = line;
            self.dirty_full |= self.on_wifi_page();
        }
    }

    fn wifi_api_off(&mut self) {
        if core::mem::take(&mut self.wifi.api_on) {
            self.push_log("wifi: api off");
        }
    }

    /// They were for the network that is left now.
    fn wifi_serves_nothing(&mut self) {
        self.wifi_page_off();
        self.wifi_api_off();
    }

    fn wifi_page_off(&mut self) {
        if core::mem::take(&mut self.wifi.page_on) {
            self.push_log("wifi: settings page off");
        }
    }

    /// Whether what is typed now must not be repeated anywhere.
    pub fn typing_secret(&self) -> bool {
        matches!(self.wifi.entry, Some(Entry::Password { .. }))
    }

    pub(crate) fn on_wifi_page(&self) -> bool {
        self.screen == Screen::System && self.system_view == SystemView::Wifi && self.wifi.offered
    }

    /// The on-screen keyboard is typing into the Wi-Fi page.
    pub(crate) fn wifi_typing(&self) -> bool {
        self.on_wifi_page() && self.wifi.entry.is_some()
    }

    /// Forgets what was half typed.
    pub(crate) fn wifi_left(&mut self) {
        self.wifi.entry = None;
        self.wifi.armed_open = None;
        self.wifi.message = None;
    }

    pub(super) fn tick_wifi(&mut self) {
        if !self.on_wifi_page() && self.wifi.entry.is_some() {
            self.wifi_left();
        }
        if self.wifi.starting && (self.wifi.drawn || !self.on_wifi_page()) {
            self.wifi.starting = false;
            if let (Some(radio), Some(country)) = (&mut self.wifi.radio, self.wifi.country) {
                radio.turn_on(country);
                self.wifi.look = true;
            }
            self.wifi.next_poll_ns = 0;
            self.dirty_full = true;
        }
        if self.now_ns < self.wifi.next_poll_ns {
            return;
        }
        self.wifi.next_poll_ns = self.now_ns.saturating_add(POLL_NS);
        let Some(radio) = &mut self.wifi.radio else {
            return;
        };
        let mut status = radio.status();
        if status == Status::Idle && core::mem::take(&mut self.wifi.look) {
            radio.scan();
            status = radio.status();
        }
        let was = self.wifi.status;
        self.wifi.status = status;
        // The mark at the top is on every screen.
        let mark = (was == Status::Off) != (status == Status::Off);
        let mut changed = was != status;
        if self.on_wifi_page() {
            let seen = self.wifi.radio.as_ref().map_or_else(Vec::new, |r| r.seen());
            let seen: Vec<Seen> = seen.into_iter().filter(|s| !s.ssid.is_hidden()).collect();
            changed |= seen != self.wifi.seen;
            self.wifi.seen = seen;
        }
        if matches!(status, Status::Off | Status::Failed(_))
            && matches!(self.wifi.entry, Some(Entry::Password { .. }))
        {
            self.wifi.entry = None;
            changed = true;
        }
        self.dirty_full |= mark || changed && self.on_wifi_page();
    }

    fn wifi_open_entry(&mut self, entry: Entry) {
        self.wifi.entry = Some(entry);
        self.wifi.message = None;
        self.keyboard_hidden = false;
        if let Some(kb) = self.keyboard.as_mut() {
            kb.set_hidden(false);
        }
    }

    fn wifi_turn_on(&mut self) {
        self.wifi.starting = true;
        self.wifi.drawn = false;
        self.wifi.message = None;
        self.push_log("wifi: turning on");
    }

    fn wifi_turn_off(&mut self) {
        self.wifi_left();
        self.wifi_serves_nothing();
        self.wifi.starting = false;
        self.wifi.look = false;
        self.wifi.wanted = None;
        self.wifi.seen.clear();
        if let Some(radio) = &mut self.wifi.radio {
            radio.turn_off();
        }
        self.wifi.next_poll_ns = 0;
        self.push_log("wifi: off");
    }

    fn wifi_tap_network(&mut self, index: usize) {
        let Some(seen) = self.wifi.seen.get(index).copied() else {
            return;
        };
        let armed = self.wifi.armed_open.take();
        match seen.security {
            Security::Wpa2 | Security::Wpa3 | Security::Wpa2Wpa3 => {
                self.wifi_open_entry(Entry::Password {
                    ssid: seen.ssid,
                    security: seen.security,
                    typed: Zeroizing::new(Vec::with_capacity(MOST_PASSWORD)),
                    shown: false,
                });
            }
            Security::Open => {
                if armed.is_some_and(|(ssid, until)| ssid == seen.ssid && self.now_ns <= until) {
                    self.wifi_join(seen.ssid, None, seen.security);
                } else {
                    let until = self.now_ns.saturating_add(CONFIRM_TIMEOUT_NS);
                    self.wifi.armed_open = Some((seen.ssid, until));
                    self.wifi.message = Some(String::from(
                        "An open network: anyone near can read what is not encrypted. Tap it again to join.",
                    ));
                }
            }
            Security::Enterprise => self.wifi_refuse("A network with user names is not supported."),
            Security::Weak => {
                self.wifi_refuse("Its protection is too old to be trusted: not joined.")
            }
            Security::Unsupported => self.wifi_refuse("Its protection is not supported."),
        }
    }

    fn wifi_refuse(&mut self, why: &str) {
        self.wifi.message = Some(String::from(why));
    }

    fn wifi_join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security) {
        self.wifi.entry = None;
        self.wifi.message = None;
        self.wifi_serves_nothing();
        self.wifi.wanted = Some(ssid);
        if let Some(radio) = &mut self.wifi.radio {
            radio.join(ssid, password, shown);
        }
        self.wifi.next_poll_ns = 0;
        self.push_log("wifi: joining");
    }

    /// Enter, or the page's button for it.
    fn wifi_submit(&mut self) {
        match &self.wifi.entry {
            Some(Entry::Country(typed)) => match <[u8; 2]>::try_from(typed.as_bytes()) {
                Ok(country) => {
                    self.wifi.country = Some(country);
                    self.wifi.entry = None;
                    self.wifi_turn_on();
                }
                Err(_) => self.wifi_refuse("Two letters, as in DE, MY or US."),
            },
            Some(Entry::Password {
                ssid,
                security,
                typed,
                ..
            }) => match Password::new(typed) {
                Ok(password) => {
                    let (ssid, security) = (*ssid, *security);
                    self.wifi_join(ssid, Some(password), security);
                }
                Err(_) => self.wifi_refuse("A password is 8 to 63 characters, or 64 hex digits."),
            },
            None => {}
        }
    }

    /// What the keys do while the page asks for something.
    pub(super) fn wifi_type(&mut self, action: UiAction) {
        match (&mut self.wifi.entry, action) {
            (_, UiAction::Insert('\n' | '\r') | UiAction::Submit) => self.wifi_submit(),
            (_, UiAction::Back | UiAction::Cancel) => self.wifi_left(),
            (Some(Entry::Country(typed)), UiAction::Insert(c)) => {
                if c.is_ascii_alphabetic() && typed.len() < 2 {
                    typed.push(c.to_ascii_uppercase());
                }
            }
            (Some(Entry::Country(typed)), UiAction::Backspace) => {
                typed.pop();
            }
            (Some(Entry::Password { typed, .. }), UiAction::Insert(c)) => {
                if (' '..='~').contains(&c) && typed.len() < MOST_PASSWORD {
                    typed.push(c as u8);
                }
            }
            (Some(Entry::Password { typed, .. }), UiAction::Backspace) => {
                typed.pop();
            }
            _ => {}
        }
        self.dirty_full = true;
    }

    pub(super) fn handle_wifi_hit(&mut self, action: HitAction) {
        if !self.on_wifi_page() {
            return;
        }
        match action {
            HitAction::WifiPower if self.wifi.on() => self.wifi_turn_off(),
            HitAction::WifiPower if self.wifi.country.is_none() => {
                self.wifi_open_entry(Entry::Country(String::new()));
            }
            HitAction::WifiPower => self.wifi_turn_on(),
            HitAction::WifiScan => {
                self.wifi.message = None;
                if let Some(radio) = &mut self.wifi.radio {
                    radio.scan();
                }
            }
            HitAction::WifiPage if self.wifi.page_on => self.wifi_page_off(),
            HitAction::WifiPage if self.wifi.page_offered && self.wifi.status == Status::Up => {
                self.wifi.page_on = true;
                self.push_log("wifi: settings page on");
            }
            HitAction::WifiApi if self.wifi.api_on => self.wifi_api_off(),
            HitAction::WifiApi if self.wifi.page_offered && self.wifi.status == Status::Up => {
                self.wifi.api_on = true;
                self.push_log("wifi: api on");
            }
            HitAction::WifiLeave => {
                self.wifi_serves_nothing();
                self.wifi.wanted = None;
                if let Some(radio) = &mut self.wifi.radio {
                    radio.leave();
                }
                self.push_log("wifi: left");
            }
            HitAction::WifiRow(index) => self.wifi_tap_network(index),
            HitAction::WifiShow => {
                if let Some(Entry::Password { shown, .. }) = &mut self.wifi.entry {
                    *shown = !*shown;
                }
            }
            HitAction::WifiSubmit => self.wifi_submit(),
            HitAction::WifiClose => self.wifi_left(),
            HitAction::WifiKeyboard => self.on_action(UiAction::ToggleKeyboard),
            _ => {}
        }
        self.wifi.next_poll_ns = 0;
        self.dirty_full = true;
    }
}
