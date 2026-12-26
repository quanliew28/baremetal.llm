//! The page's voice turn through the application, with the real model: the
//! requests the page makes, and what it is told. HOST TESTED; needs the model
//! files; skipped in debug builds.

mod common;

use common::lfm3::{engine, Still};
use platform_api::{BootEnvironment, CpuFeatures, PlatformInfo};
use tui::app::{App, AppConfig, Screen};
use tui::engine::{NullBenchRunner, WAV_HEAD};
use tui::input::UiAction;

const ASK: &str = "Tell me about the Moon in three short sentences.";

/// A number or `true` or `false` of the chat's JSON.
fn field(app: &App, name: &str) -> String {
    let json = app.web_chat(app.web_version(), 0, 0);
    let at = json.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
    json[at..].split([',', '}']).next().unwrap().into()
}

fn number(app: &App, name: &str) -> usize {
    field(app, name).parse().unwrap()
}

fn sound(app: &App) -> usize {
    app.web_said().map_or(0, |w| (w.len() - WAV_HEAD) / 2)
}

struct Phone(App, u64);

impl Phone {
    fn tick(&mut self) {
        self.1 += 20_000_000;
        self.0.tick(self.1);
    }

    fn busy(&self) -> bool {
        field(&self.0, "busy") == "true"
    }

    fn finish(&mut self) {
        while self.busy() {
            self.tick();
        }
    }

    /// Ticks until `n` samples are there.
    fn until_sound(&mut self) {
        while sound(&self.0) == 0 {
            assert!(self.busy());
            self.tick();
        }
    }
}

#[test]
fn a_reply_is_spoken_as_the_page_asks_for_it() {
    let Some(engine) = engine(4, Still) else {
        return;
    };
    let platform = PlatformInfo {
        device: "test",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures::default(),
        cpu_count: 4,
        ram_total_bytes: None,
    };
    let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NullBenchRunner));
    config.model_name = String::from("lfm3");
    let mut app = App::new(config);
    app.navigate(Screen::Chat);
    let mut phone = Phone(app, 0);

    // Send, and at once ask for speech.
    phone.0.web_send(ASK, None).unwrap();
    phone.0.web_speak().unwrap();
    phone.0.web_speak().unwrap();
    assert_eq!(field(&phone.0, "more"), "true");
    assert_eq!(number(&phone.0, "samples"), 0);
    phone.until_sound();
    // A sentence is there while the reply is still written.
    assert!(phone.busy());
    assert_eq!(number(&phone.0, "said"), 0, "not whole yet");
    let (talk, early) = (number(&phone.0, "talk"), sound(&phone.0));
    assert!(talk > 0 && number(&phone.0, "samples") == early);
    phone.finish();
    if field(&phone.0, "more") == "true" {
        phone.0.web_speak().unwrap();
        assert!(phone.busy());
        phone.finish();
    }
    let whole = sound(&phone.0);
    assert!(whole > early);
    assert_eq!(field(&phone.0, "more"), "false");
    assert_eq!(number(&phone.0, "said"), talk);
    assert_eq!(number(&phone.0, "talk"), talk);

    // Stop, while a reply is written and spoken: nothing of it is left.
    phone.0.web_send(ASK, None).unwrap();
    assert_eq!(sound(&phone.0), 0, "nothing of the old reply");
    phone.0.web_speak().unwrap();
    phone.until_sound();
    phone.0.on_action(UiAction::Cancel);
    phone.tick();
    assert!(!phone.busy());
    assert_eq!(sound(&phone.0), 0);
    assert_eq!(field(&phone.0, "more"), "false");
    assert_eq!((number(&phone.0, "said"), number(&phone.0, "talk")), (0, 0));

    // Another question before the rest of a reply was asked for.
    phone.0.web_send(ASK, None).unwrap();
    phone.0.web_speak().unwrap();
    phone.finish();
    phone.0.web_send("Say hello.", None).unwrap();
    assert_eq!(sound(&phone.0), 0);
    phone.finish();
    assert_eq!(field(&phone.0, "more"), "false");

    // Asked for a reply that is whole, as before.
    phone.0.web_speak().unwrap();
    phone.finish();
    assert!(sound(&phone.0) > 0);
    assert_eq!(number(&phone.0, "said"), number(&phone.0, "talk"));
    // Stop, while what is left is being said.
    phone.0.web_speak().unwrap();
    phone.tick();
    phone.0.on_action(UiAction::Cancel);
    assert!(!phone.busy());
    assert_eq!(sound(&phone.0), 0);

    // The pause after a reply: question and speech both wait, then come.
    phone.0.set_thermal_cooldown(100_000_000);
    phone.0.web_send(ASK, None).unwrap();
    phone.0.web_speak().unwrap();
    assert!(phone.0.thermal_prompt_queued() && phone.busy());
    phone.until_sound();
    phone.0.on_action(UiAction::Cancel);
    // A stop in the pause takes the wish back.
    phone.0.set_thermal_cooldown(100_000_000);
    phone.0.web_send(ASK, None).unwrap();
    phone.0.web_speak().unwrap();
    phone.0.on_action(UiAction::Cancel);
    assert!(!phone.busy());
    for _ in 0..20 {
        phone.tick();
    }
    assert!(!phone.busy());
    // As the voice conversation asks: a reply of one sentence is said too.
    phone.0.set_thermal_cooldown(0);
    phone.0.web_send("Say hello.", None).unwrap();
    phone.0.web_speak().unwrap();
    assert_eq!(sound(&phone.0), 0, "the old reply is not the answer");
    phone.finish();
    while phone.0.web_unsaid() {
        phone.0.web_speak().unwrap();
        phone.finish();
    }
    assert!(sound(&phone.0) > 0);
    phone.0.web_forget_said();
    // Nothing is written: the last reply is said once the pause is over.
    phone.0.web_send("Say hello.", None).unwrap();
    phone.finish();
    phone.0.set_thermal_cooldown(100_000_000);
    phone.0.web_speak().unwrap();
    assert!(phone.busy());
    phone.until_sound();
}
