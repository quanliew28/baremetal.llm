//! The Wi-Fi page: a radio that only records what it is told.

use super::*;
use crate::input::InputBackend;
use wlan::radio::{Radio, Seen, Status};
use wlan::rsn::Security;
use wlan::{Mac, Password, Ssid};

fn app() -> App {
    make_app_with(FakeEngine::new(&[]), |_| {}).app
}

#[derive(Default)]
struct State {
    status: Option<Status>,
    seen: Vec<Seen>,
    calls: Vec<String>,
    shown: Option<Security>,
}

struct Fake(Rc<RefCell<State>>);

impl Fake {
    fn call(&self, what: String, then: Status) {
        let mut s = self.0.borrow_mut();
        s.calls.push(what);
        s.status = Some(then);
    }
}

impl Radio for Fake {
    fn status(&self) -> Status {
        self.0.borrow().status.unwrap_or(Status::Off)
    }
    fn mac(&self) -> Option<Mac> {
        None
    }
    fn turn_on(&mut self, country: [u8; 2]) {
        let country = String::from_utf8_lossy(&country).into_owned();
        self.call(format!("on {country}"), Status::Idle);
    }
    fn turn_off(&mut self) {
        self.call("off".into(), Status::Off);
    }
    fn scan(&mut self) {
        self.call("scan".into(), Status::Idle);
    }
    fn seen(&self) -> Vec<Seen> {
        self.0.borrow().seen.clone()
    }
    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security) {
        let name = String::from_utf8_lossy(ssid.as_bytes()).into_owned();
        let with = if password.is_some() {
            "password"
        } else {
            "nothing"
        };
        self.0.borrow_mut().shown = Some(shown);
        self.call(format!("join {name} with {with}"), Status::Up);
    }
    fn leave(&mut self) {
        self.call("leave".into(), Status::Idle);
    }
    fn poll(&mut self, _: u64) {
        panic!("the screen does not give the radio its turns");
    }
    fn send(&mut self, _: &[u8]) -> bool {
        false
    }
    fn receive(&mut self) -> Option<Vec<u8>> {
        None
    }
}

fn seen(name: &str, security: Security) -> Seen {
    Seen {
        ssid: Ssid::new(name.as_bytes()).unwrap(),
        security,
        mhz: 2412,
        dbm: -60,
    }
}

struct Page {
    app: App,
    fb: MemFb,
    now: u64,
    radio: Rc<RefCell<State>>,
}

impl Page {
    fn with(country: Option<[u8; 2]>) -> Page {
        let radio = Rc::new(RefCell::new(State::default()));
        radio.borrow_mut().seen = vec![
            seen("home", Security::Wpa2),
            seen("cafe", Security::Open),
            seen("office", Security::Enterprise),
        ];
        let mut app = app();
        app.set_wifi(Some(Box::new(Fake(radio.clone()))), country);
        let mut page = Page {
            app,
            fb: MemFb::new(1080, 2400),
            now: 1_000_000_000,
            radio,
        };
        page.frame();
        page.app.navigate(Screen::System);
        page.frame();
        page.tap(HitAction::SystemTab(SystemView::Wifi));
        page
    }

    fn frame(&mut self) {
        self.now += 300_000_000;
        self.app.tick(self.now);
        self.app.render(&mut self.fb);
    }

    fn shows(&self, action: HitAction) -> bool {
        self.app.hits.iter().any(|h| h.action == action)
    }

    fn tap(&mut self, action: HitAction) {
        assert!(tap_hit(&mut self.app, action), "no {}", action.debug_name());
        self.frame();
        self.frame();
    }

    /// Types on the on-screen keyboard by tapping its keys.
    fn keys(&mut self, text: &str) {
        for c in text.chars() {
            let find = |app: &App| {
                let caps = app.keycaps().iter();
                caps.clone()
                    .find(|k| k.label.len() == 1 && k.label.starts_with(c))
                    .or_else(|| {
                        let letter = c.is_ascii_alphabetic();
                        let layer = if letter { "ABC" } else { "?123" };
                        caps.clone().find(|k| k.label == layer)
                    })
                    .copied()
            };
            for _ in 0..3 {
                let cap = find(&self.app).unwrap_or_else(|| panic!("no key for {c}"));
                self.app.on_gesture(Gesture::Tap {
                    x: cap.rect.x + cap.rect.w / 2,
                    y: cap.rect.y + cap.rect.h / 2,
                });
                self.frame();
                if cap.label.len() == 1 {
                    break;
                }
            }
        }
    }

    fn calls(&self) -> Vec<String> {
        self.radio.borrow().calls.clone()
    }

    /// Everything that could reach the console or a file.
    fn said(&self) -> String {
        let mut said = self.app.debug_hit_lines().join("\n");
        said.extend(self.app.log.iter().map(String::as_str));
        said.push_str(&self.app.chat.prompt.iter().collect::<String>());
        said.push_str(&format!("{:?}", self.app.wifi));
        said
    }
}

#[test]
fn there_is_no_page_unless_the_boot_asked() {
    let mut app = app();
    let mut fb = MemFb::new(1080, 2400);
    app.navigate(Screen::System);
    app.tick(1);
    app.render(&mut fb);
    assert!(!app
        .hits
        .iter()
        .any(|h| h.action == HitAction::SystemTab(SystemView::Wifi)));
}

#[test]
fn an_image_without_a_radio_says_so_and_offers_nothing() {
    let mut app = app();
    app.set_wifi(None, None);
    let mut fb = MemFb::new(1080, 2400);
    app.navigate(Screen::System);
    app.tick(1);
    app.render(&mut fb);
    assert!(tap_hit(&mut app, HitAction::SystemTab(SystemView::Wifi)));
    app.tick(2);
    app.render(&mut fb);
    assert!(!app.hits.iter().any(|h| h.action == HitAction::WifiPower));
}

#[test]
fn the_country_is_asked_once_and_the_screen_comes_before_the_start() {
    let mut p = Page::with(None);
    assert!(p.calls().is_empty(), "off at every start");
    p.tap(HitAction::WifiPower);
    p.keys("d");
    p.tap(HitAction::WifiSubmit);
    assert!(p.calls().is_empty(), "one letter is not a country");
    p.keys("e");
    // The page that says it is starting is drawn before the radio is told.
    assert!(tap_hit(&mut p.app, HitAction::WifiSubmit));
    p.app.tick(p.now + 1);
    assert!(p.calls().is_empty());
    assert!(p.app.wifi.on(), "the mark is up before the radio is");
    p.frame();
    p.frame();
    assert_eq!(p.calls(), ["on DE", "scan"]);
    p.tap(HitAction::WifiPower);
    p.tap(HitAction::WifiPower);
    assert_eq!(p.calls()[2..], ["off", "on DE", "scan"]);
}

#[test]
fn a_preset_country_is_not_asked() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    assert_eq!(p.calls(), ["on MY", "scan"]);
    assert!(p.shows(HitAction::WifiRow(2)));
}

#[test]
fn a_password_is_hidden_typed_on_the_screen_and_told_to_nobody() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.tap(HitAction::WifiRow(0));
    assert!(p.app.typing_secret());
    p.keys("secretk");
    p.tap(HitAction::WifiSubmit);
    assert_eq!(p.calls().len(), 2, "seven characters are too few");
    p.keys("q");
    let hidden = p.fb.buf.clone();
    p.tap(HitAction::WifiShow);
    assert_ne!(hidden, p.fb.buf);
    assert!(!p.said().contains("secretkq"));
    p.tap(HitAction::WifiSubmit);
    assert_eq!(p.calls()[2], "join home with password");
    // What the list said of it goes with the choice.
    assert_eq!(p.radio.borrow().shown, Some(Security::Wpa2));
    assert!(!p.app.typing_secret());
    assert!(!p.said().contains("secretkq"));
    assert!(p.app.chat.prompt.is_empty());
    p.tap(HitAction::WifiLeave);
    assert_eq!(p.calls()[3], "leave");
}

#[test]
fn leaving_the_page_forgets_what_was_typed() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.tap(HitAction::WifiRow(0));
    p.keys("abc");
    p.app.on_action(UiAction::Back);
    p.frame();
    assert!(!p.app.typing_secret());
    assert_eq!(p.app.screen(), Screen::System);
    p.tap(HitAction::WifiRow(0));
    p.tap(HitAction::Navigate(Screen::Chat));
    assert!(!p.app.typing_secret());
    p.keys("z");
    assert_eq!(p.app.chat.prompt, ['z']);
}

#[test]
fn an_open_network_is_asked_about_and_others_refused() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.tap(HitAction::WifiRow(2));
    p.tap(HitAction::WifiRow(1));
    assert_eq!(p.calls().len(), 2);
    p.now += 10_000_000_000;
    p.frame();
    p.tap(HitAction::WifiRow(1));
    assert_eq!(p.calls().len(), 2, "a late second tap asks again");
    p.tap(HitAction::WifiRow(1));
    assert_eq!(p.calls()[2], "join cafe with nothing");
}

#[test]
fn a_failure_is_shown_and_the_mark_stays_until_off() {
    let mut p = Page::with(Some(*b"MY"));
    assert!(!p.app.wifi.on());
    p.tap(HitAction::WifiPower);
    p.radio.borrow_mut().status = Some(Status::Failed("The password was not accepted."));
    p.frame();
    assert!(p.app.wifi.on() && p.shows(HitAction::WifiScan));
    p.tap(HitAction::Navigate(Screen::Chat));
    assert!(p.app.wifi.on());
    p.tap(HitAction::Navigate(Screen::System));
    p.tap(HitAction::WifiPower);
    assert!(!p.app.wifi.on());
}

#[test]
fn a_network_name_cannot_disturb_the_screen() {
    let ssid = Ssid::new("a\n\u{1b}[2J\u{202e}b".as_bytes()).unwrap();
    assert_eq!(crate::screens::wifi::name(&ssid), "a??[2J?b");
}

#[test]
fn a_mistyped_key_line_is_not_repeated_to_the_console() {
    struct Bytes(Vec<u8>);
    impl crate::input::source::ByteSource for Bytes {
        fn read_byte(&mut self) -> Option<u8> {
            (!self.0.is_empty()).then(|| self.0.remove(0))
        }
    }
    let bytes = Bytes("KEY hunter2-\u{e9}secret\n".into());
    let mut serial = SerialInput::new(bytes, 100, 100);
    serial.poll(1, &mut |_| {});
    let (line, _) = serial.take_error().expect("rejected");
    assert_eq!(line, "key <hidden>");
}

#[test]
fn the_settings_page_is_for_the_joined_network_until_it_is_left() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.app.offer_wifi_page();
    p.frame();
    assert!(!p.shows(HitAction::WifiPage), "no network yet");
    let join = |p: &mut Page| {
        p.tap(HitAction::WifiRow(1));
        p.tap(HitAction::WifiRow(1));
        assert!(!p.app.wifi_page_wanted(), "off for a new network");
    };
    join(&mut p);
    p.tap(HitAction::WifiPage);
    assert!(p.app.wifi_page_wanted());
    p.app
        .set_wifi_page(Some("Open the page  code: 271828".into()));
    p.frame();
    assert!(
        !p.said().contains("271828"),
        "the code is only on the screen"
    );
    p.tap(HitAction::WifiPage);
    assert!(!p.app.wifi_page_wanted());
    // Joining, leaving and turning off each end it.
    for end in [None, Some(HitAction::WifiLeave), Some(HitAction::WifiPower)] {
        p.tap(HitAction::WifiPage);
        assert!(p.app.wifi_page_wanted());
        match end {
            None => join(&mut p),
            Some(action) => {
                p.tap(action);
                assert!(!p.app.wifi_page_wanted());
                if action == HitAction::WifiPower {
                    break;
                }
                join(&mut p);
            }
        }
    }
    // A lost radio stops it, and it is there again with the same network.
    p.tap(HitAction::WifiPower);
    join(&mut p);
    p.tap(HitAction::WifiPage);
    p.radio.borrow_mut().status = Some(Status::Joining);
    p.frame();
    assert!(!p.app.wifi_page_wanted());
}

#[test]
fn without_a_web_server_there_is_no_switch_for_the_page() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.tap(HitAction::WifiRow(1));
    p.tap(HitAction::WifiRow(1));
    assert!(p.shows(HitAction::WifiLeave) && !p.shows(HitAction::WifiPage));
}

#[test]
fn the_api_has_its_own_switch_and_ends_with_the_network() {
    let mut p = Page::with(Some(*b"MY"));
    p.tap(HitAction::WifiPower);
    p.app.offer_wifi_page();
    p.tap(HitAction::WifiRow(1));
    p.tap(HitAction::WifiRow(1));
    assert!(!p.app.wifi_api_wanted(), "off for a new network");
    p.tap(HitAction::WifiApi);
    assert!(p.app.wifi_api_wanted() && !p.app.wifi_page_wanted());
    p.tap(HitAction::WifiPage);
    p.tap(HitAction::WifiPage);
    assert!(p.app.wifi_api_wanted(), "the page is another matter");
    p.tap(HitAction::WifiApi);
    assert!(!p.app.wifi_api_wanted());
    p.tap(HitAction::WifiApi);
    p.tap(HitAction::WifiLeave);
    assert!(!p.app.wifi_api_wanted());
    p.tap(HitAction::WifiRow(1));
    p.tap(HitAction::WifiRow(1));
    assert!(!p.app.wifi_api_wanted());
}
