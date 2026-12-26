//! Making and changing an app from the launcher, by touch, with an engine
//! that says what it is told to within what is allowed.
#![cfg(feature = "apps")]

use std::cell::RefCell;
use std::rc::Rc;

use app_host::model::{AppId, Origin};
use applang::Value;
use inference_core::constraint::ByteConstraint;
use persist::RamStore;
use platform_api::{
    BootEnvironment, CpuFeatures, Framebuffer, FramebufferInfo, InputEvent, PixelFormat,
    PlatformInfo, Rect, TouchPhase,
};
use tui::app::{App, AppConfig};
use tui::apps::desk::{Desk, Face};
use tui::engine::{
    BenchRequest, BenchRunner, BenchStatus, ChatTokens, Engine, EngineConfig, EngineError,
    EngineStats, EngineStep, FinishReason, ReconfigError, ReconfigOutcome,
};
use tui::guest::{Guest, GuestContext};

#[derive(Default)]
struct Mind {
    /// What it says next.
    replies: Vec<&'static str>,
    heard: Vec<String>,
    /// The chat's tokens: a job must leave them as they were.
    chat: Vec<u32>,
    sampler_was_greedy: bool,
    slow: bool,
    /// Replies need not be held to a form.
    free: bool,
}

struct Scripted {
    mind: Rc<RefCell<Mind>>,
    config: EngineConfig,
    constraint: Option<Box<dyn ByteConstraint>>,
    reply: Option<&'static str>,
}

impl Engine for Scripted {
    fn start(&mut self, prompt: &str, _: u64) -> Result<(), EngineError> {
        self.mind.borrow_mut().heard.push(prompt.into());
        self.reply = Some("hello");
        Ok(())
    }
    fn start_messages(
        &mut self,
        _: Option<&str>,
        _: &[(&str, &str)],
        last: &str,
        _: u64,
    ) -> Result<(), EngineError> {
        let mut mind = self.mind.borrow_mut();
        mind.heard.push(last.into());
        mind.sampler_was_greedy = self.config.sampler.temperature == 0.0;
        if mind.replies.is_empty() {
            return Err(EngineError::StartFailed("nothing to say"));
        }
        let reply = mind.replies.remove(0);
        // The builder's questions are always held to a form; the agent's
        // replies may be free.
        match self.constraint.take() {
            Some(held) => assert!(held.allows(reply.as_bytes()), "{reply:?}: {last}"),
            None => assert!(mind.free, "not held: {last}"),
        }
        self.reply = Some(reply);
        Ok(())
    }
    fn start_tool_result(&mut self, result: &str, now_ns: u64) -> Result<(), EngineError> {
        self.start_messages(None, &[], result, now_ns)
    }
    fn start_plain(&mut self, message: &str, now_ns: u64) -> Result<(), EngineError> {
        self.start_messages(None, &[], message, now_ns)
    }
    fn step(&mut self, _: u64) -> EngineStep {
        match self.reply.take() {
            None => EngineStep::Done,
            // It thinks about this one without end.
            Some("reset") if self.mind.borrow().slow => {
                self.reply = Some("reset");
                EngineStep::Progress
            }
            Some(text) => EngineStep::Token(text.into()),
        }
    }
    fn cancel(&mut self) {
        self.reply = None;
    }
    fn reset(&mut self) {
        self.mind.borrow_mut().chat.clear();
    }
    fn stats(&self) -> EngineStats {
        EngineStats {
            context_limit: 4096,
            generated_tokens: 3,
            ..EngineStats::default()
        }
    }
    fn finish_reason(&self) -> Option<FinishReason> {
        Some(FinishReason::Stop)
    }
    fn chat_tokens(&self) -> Option<ChatTokens> {
        Some(ChatTokens {
            generated: self.mind.borrow().chat.clone(),
            template: Vec::new(),
        })
    }
    fn check_chat(&self, _: &ChatTokens) -> Result<(), EngineError> {
        Ok(())
    }
    fn restore_chat(&mut self, tokens: &ChatTokens) -> Result<(), EngineError> {
        self.mind.borrow_mut().chat = tokens.generated.clone();
        Ok(())
    }
    fn constrain(&mut self, constraint: Option<Box<dyn ByteConstraint>>) -> bool {
        self.constraint = constraint;
        true
    }
    fn config(&self) -> Option<EngineConfig> {
        Some(self.config)
    }
    fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        self.config = *next;
        Ok(ReconfigOutcome::Applied)
    }
}

struct NoBench;
impl BenchRunner for NoBench {
    fn start(&mut self, _: &BenchRequest) -> Result<(), String> {
        Err(String::from("none"))
    }
    fn step(&mut self, _: u64) -> BenchStatus {
        BenchStatus::Idle
    }
    fn cancel(&mut self) {}
}

struct Fb(FramebufferInfo, Vec<u8>);
impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.0
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.1
    }
    fn present(&mut self, _: Rect) {}
}

struct Phone<'a> {
    app: App,
    desk: Desk<'a>,
    fb: Fb,
    now: u64,
    mind: Rc<RefCell<Mind>>,
}

impl<'a> Phone<'a> {
    fn new(files: &'a mut RamStore, replies: &[&'static str]) -> Self {
        let mind = Rc::new(RefCell::new(Mind {
            replies: replies.to_vec(),
            chat: vec![1, 2, 3],
            ..Mind::default()
        }));
        let platform = PlatformInfo {
            device: "test",
            boot_env: BootEnvironment::MacosHosted,
            cpu_features: CpuFeatures::default(),
            cpu_count: 4,
            ram_total_bytes: Some(1 << 31),
        };
        let mut sampler = inference_core::SamplerConfig::GREEDY;
        sampler.temperature = 0.7;
        let engine = Scripted {
            mind: Rc::clone(&mind),
            config: EngineConfig {
                context_len: 4096,
                max_new_tokens: 64,
                workers: 2,
                backend: 0,
                sampler,
            },
            constraint: None,
            reply: None,
        };
        let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NoBench));
        config.model_name = "test.gguf".into();
        let info = FramebufferInfo {
            width: 540,
            height: 1200,
            stride_bytes: 540 * 4,
            format: PixelFormat::Xrgb8888,
        };
        let mut phone = Self {
            app: App::new(config),
            desk: Desk::new(files),
            fb: Fb(info, vec![0; 540 * 1200 * 4]),
            now: 1_000_000_000,
            mind,
        };
        let context = phone.context();
        phone.desk.open("", &mut phone.fb, &context).unwrap();
        phone.settle();
        phone
    }

    fn context(&self) -> GuestContext {
        GuestContext {
            now_ns: self.now,
            temp_mc: Some(40_000),
            ..GuestContext::default()
        }
    }

    /// As the main loop does it: the app, then the guest.
    fn turn(&mut self) {
        self.now += 5_000_000;
        self.app.tick(self.now);
        let context = self.context();
        assert!(self.desk.turn(&mut self.app, &mut self.fb, &context));
    }

    fn settle(&mut self) {
        for _ in 0..400 {
            self.turn();
            if !self.desk.is_busy() {
                return;
            }
        }
    }

    fn press(&mut self, label: &str) {
        let find = |desk: &Desk<'_>| {
            let targets = desk.view().unwrap().targets();
            targets.into_iter().find(|t| t.label == label)
        };
        let id = find(&self.desk)
            .unwrap_or_else(|| panic!("no {label:?} on {:?}", self.desk.face()))
            .id;
        if !self.app.job_holds() {
            self.desk.reveal(id);
            self.settle();
        }
        let r = find(&self.desk).unwrap().visible;
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            self.now += 60_000_000;
            self.desk.input(InputEvent::Touch {
                slot: 0,
                phase,
                x: r.x + r.w / 2,
                y: r.y + r.h / 2,
                t_ns: self.now,
            });
            self.turn();
        }
    }

    fn ask(&mut self, argument: &str) {
        let context = self.context();
        self.desk.open(argument, &mut self.fb, &context).unwrap();
        self.settle();
    }
}

#[test]
fn an_app_is_made_added_used_and_changed_with_its_state_kept() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(
        &mut files,
        &[
            "counter",
            "reset",
            "new-button",
            "\"Double\"",
            "count = count * 2\n",
        ],
    );
    phone.ask("make something to count with, with a reset button");
    assert_eq!(phone.desk.face(), &Face::Made(None));
    assert!(phone.mind.borrow().sampler_was_greedy);
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3], "the chat is back");
    assert!(!phone.app.job_holds());
    phone.press("Add it");
    phone.settle();
    let id = AppId::from_name("Counter");
    assert_eq!(phone.desk.face(), &Face::App(id.clone()));
    for _ in 0..3 {
        phone.press("+");
        phone.settle();
    }
    // Changed by a second request; what it counted stays.
    phone.ask("change counter: add a button that doubles it");
    assert_eq!(phone.desk.face(), &Face::Made(Some(id.clone())));
    phone.press("Use it");
    phone.settle();
    let state = |phone: &Phone<'_>| phone.desk.apps().unwrap().state(&id, "count").cloned();
    assert_eq!(state(&phone), Some(Value::Int(3)));
    phone.press("Double");
    phone.settle();
    assert_eq!(state(&phone), Some(Value::Int(6)));
    let versions = phone.desk.manager().unwrap().versions(&id).unwrap();
    assert_eq!(versions.len(), 2);
    assert!(versions.iter().all(|v| v.origin == Origin::Model));
    assert!(versions[0].note.starts_with("Made from counter."));
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3]);
}

#[test]
fn stopping_and_failing_leave_nothing_behind() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &["counter"]);
    let before = phone.desk.manager().unwrap().list().len();
    // It fails: the engine has nothing more to say.
    phone.ask("make a counter with a reset button");
    assert_eq!(phone.desk.face(), &Face::Ask(None));
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3]);
    // Stopped by the user in the middle.
    phone.mind.borrow_mut().replies = vec!["counter", "reset"];
    phone.mind.borrow_mut().slow = true;
    let context = phone.context();
    phone
        .desk
        .open(
            "make a counter with a reset button",
            &mut phone.fb,
            &context,
        )
        .unwrap();
    for _ in 0..50 {
        phone.turn();
    }
    assert!(phone.app.job_holds());
    phone.press("Stop");
    phone.settle();
    assert!(!phone.app.job_holds());
    assert_eq!(phone.desk.face(), &Face::Launcher);
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3]);
    assert_eq!(phone.desk.manager().unwrap().list().len(), before);
}

#[test]
fn a_task_is_answered_with_tools_and_its_wish_waits_for_the_user() {
    let call = |name: &str, field: &str, value: &str| {
        let text = format!(
            "<tool_call>\n<function={name}>\n<parameter={field}>\n{value}\n</parameter>\n\
             </function>\n</tool_call>"
        );
        &*Box::leak(text.into_boxed_str())
    };
    let replies = [
        call("calculator.evaluate", "expression", "6 * 7"),
        call("apps.create", "request", "a counter"),
        "It is 42. I asked for the counter.",
        "counter",
    ];
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &replies);
    let before = phone.desk.manager().unwrap().list().len();
    phone.mind.borrow_mut().free = true;
    phone.ask("ask what is 6 times 7? and make a counter");
    assert_eq!(phone.desk.face(), &Face::Answer);
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3], "the chat is back");
    let heard = phone.mind.borrow().heard.join("\n");
    assert!(heard.contains("42"), "{heard}");
    assert_eq!(phone.desk.manager().unwrap().list().len(), before);
    let answer = phone.desk.trace().unwrap();
    // The same steps once more, without the model.
    let said = phone.mind.borrow().heard.len();
    phone.press("Save these steps");
    phone.settle();
    assert_eq!(phone.desk.face(), &Face::Flows);
    phone.press("what-is-6-times-7-and-ma");
    phone.settle();
    assert_eq!(phone.desk.face(), &Face::Flow);
    let trace = phone.desk.trace().unwrap();
    assert!(
        trace.contains("42") && trace.contains("Finished"),
        "{trace} {answer}"
    );
    assert_eq!(phone.mind.borrow().heard.len(), said);
    phone.mind.borrow_mut().replies = replies.to_vec();
    phone.ask("ask what is 6 times 7? and make a counter");
    phone.press("Do it");
    phone.settle();
    assert_eq!(phone.desk.face(), &Face::Made(None));
    phone.press("Add it");
    phone.settle();
    assert_eq!(phone.desk.manager().unwrap().list().len(), before + 1);
}

#[test]
fn original_program_waits_for_approval_and_only_a_repair_category_is_learned() {
    use app_host::builder::Repair;
    use app_host::experience::Experience;
    let mut files = RamStore::new(8 << 20);
    let plan = "expect state crates 0\ntap Pack\nexpect state crates 6\nEND";
    let good="app \"Crates\"\nstate crates = 0\nview:\n    text(crates)\n    button(\"Pack\", pack)\non pack():\n    crates += 6\nEND";
    let broken = "app \"Crates\"\nview:\n    text(missing)\nEND";
    let mut phone = Phone::new(&mut files, &[plan, broken, good, plan, good]);
    let before = phone.desk.manager().unwrap().list().len();
    phone.ask("make original: Pack six at a time");
    assert_eq!(phone.desk.face(), &Face::Made(None));
    assert_eq!(phone.desk.manager().unwrap().list().len(), before);
    assert!(Experience::load(phone.desk.manager().unwrap().files())
        .0
        .is_empty());
    phone.press("Add it");
    phone.settle();
    phone.press("Pack");
    phone.settle();
    let id = AppId::from_name("Crates");
    assert_eq!(
        phone.desk.apps().unwrap().state(&id, "crates"),
        Some(&Value::Int(6))
    );
    let (memory, warning) = Experience::load(phone.desk.manager().unwrap().files());
    assert_eq!(warning, None);
    assert_eq!(Repair::previous(&memory), Some(Repair::Compile));
    assert!(memory.entries()[0].task.is_empty());
    phone.ask("make original: A different packer");
    assert!(phone
        .mind
        .borrow()
        .heard
        .last()
        .unwrap()
        .contains("Check indentation"));
    assert_eq!(phone.mind.borrow().chat, [1, 2, 3]);
}
