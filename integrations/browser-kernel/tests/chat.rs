//! The chat page against the real `App` with an engine that says which
//! question it answers.

mod common;

use common::{app_with, Rig};
use platform_api::{Key, PixelFormat};
use tui::engine::{Engine, EngineConfig, EngineError, EngineStats, EngineStep};
use tui::engine::{ReconfigError, ReconfigOutcome};

#[derive(Default)]
struct Numbered {
    question: usize,
    left: usize,
}

impl Engine for Numbered {
    fn start(&mut self, _prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        self.question += 1;
        self.left = 4;
        Ok(())
    }
    fn step(&mut self, _now_ns: u64) -> EngineStep {
        if self.left == 0 {
            return EngineStep::Idle;
        }
        self.left -= 1;
        match self.left {
            0 => EngineStep::Done,
            left => EngineStep::Token(format!("answer{}-{left} ", self.question)),
        }
    }
    fn cancel(&mut self) {
        self.left = 0;
    }
    fn reset(&mut self) {
        self.left = 0;
    }
    fn stats(&self) -> EngineStats {
        EngineStats {
            context_limit: 512,
            ..EngineStats::default()
        }
    }
    fn backends(&self) -> &[&'static str] {
        &["test"]
    }
    fn config(&self) -> Option<EngineConfig> {
        None
    }
    fn reconfigure(&mut self, _: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        Err(ReconfigError::Invalid("test"))
    }
}

fn ask(rig: &mut Rig, text: &str) {
    rig.tap_id("prompt");
    rig.settle();
    for c in text.chars() {
        rig.key(Key::Char(c));
    }
    rig.key(Key::Tab);
    rig.key(Key::Enter);
}

fn rig() -> Rig {
    let app = app_with(Box::new(Numbered::default()));
    Rig::open(app, "app:chat", PixelFormat::Xrgb8888)
}

/// Longer than any reply takes to reach the page.
const PAUSE_NS: u64 = 20_000_000_000;

#[test]
fn a_reply_reaches_the_page() {
    let mut rig = rig();
    ask(&mut rig, "one");
    rig.wait(3_000);
    let page = rig.layout();
    for part in ["one", "answer1-3", "answer1-1"] {
        assert!(page.contains(part), "{part} in {page}");
    }
}

#[test]
fn a_question_that_waits_is_not_given_the_reply_before() {
    let mut rig = rig();
    ask(&mut rig, "one");
    rig.wait(3_000);
    let now = rig.context.now_ns;
    rig.app.set_thermal_cooldown_at(now, PAUSE_NS);
    ask(&mut rig, "two");
    rig.wait(2_000);
    assert!(rig.app.web_cooling(), "the question waits");
    assert_eq!(rig.layout().matches("answer1-3").count(), 1);
    rig.wait(PAUSE_NS / 1_000_000 + 3_000);
    let page = rig.layout();
    assert_eq!(page.matches("answer1-3").count(), 1, "{page}");
    for part in ["answer2-3", "answer2-1"] {
        assert!(page.contains(part), "{part} in {page}");
    }
}

#[test]
fn stop_takes_back_a_question_that_waits() {
    let mut rig = rig();
    let now = rig.context.now_ns;
    rig.app.set_thermal_cooldown_at(now, PAUSE_NS);
    ask(&mut rig, "one");
    rig.wait(500);
    assert!(rig.app.web_cooling());
    rig.key(Key::Tab); // from Send to Stop
    rig.key(Key::Enter);
    rig.wait(500);
    assert!(!rig.app.web_cooling());
    rig.wait(PAUSE_NS / 1_000_000 + 3_000);
    assert!(!rig.layout().contains("answer1"), "it was never asked");
}
