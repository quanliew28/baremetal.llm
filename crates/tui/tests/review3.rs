//! Independent review 3: the launcher and the model's jobs. A test marked
//! ignored shows a defect that is there today; the others show what held.
#![cfg(feature = "apps")]
#![allow(dead_code, unused_imports)]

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

    fn turn_app(&mut self) {
        self.now += 5_000_000;
        self.app.tick(self.now);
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

fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

fn call(name: &str, field: &str, value: &str) -> &'static str {
    leak(format!(
        "<tool_call>\n<function={name}>\n<parameter={field}>\n{value}\n</parameter>\n\
         </function>\n</tool_call>"
    ))
}

/// Asks `task`, the model calculating once, and keeps the steps.
fn ask_and_keep(phone: &mut Phone<'_>, task: &str, sum: &str) {
    phone.mind.borrow_mut().replies = vec![
        call("calculator.evaluate", "expression", sum),
        "It is done.",
    ];
    phone.ask(&format!("ask {task}"));
    assert_eq!(phone.desk.face(), &Face::Answer);
    phone.press("Save these steps");
    phone.settle();
    assert_eq!(phone.desk.face(), &Face::Flows);
}

fn kept(phone: &mut Phone<'_>) -> Vec<String> {
    app_host::workflow::list(phone.desk.manager().unwrap().files()).unwrap()
}

#[test]
fn steps_of_another_task_do_not_replace_saved_ones() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    phone.mind.borrow_mut().free = true;
    // The names are the first 24 characters of the task.
    ask_and_keep(&mut phone, "work out the total price of apples", "3 * 4");
    ask_and_keep(&mut phone, "work out the total price of pears", "5 * 7");
    assert_eq!(kept(&mut phone).len(), 2, "the first one was written over");
}

#[test]
fn tasks_in_another_script_do_not_share_one_saved_entry() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    phone.mind.borrow_mut().free = true;
    ask_and_keep(&mut phone, "三加四是多少", "3 + 4");
    ask_and_keep(&mut phone, "五乘七是多少", "5 * 7");
    assert_eq!(kept(&mut phone).len(), 2);
}

#[test]
fn a_replayed_suggestion_still_reaches_the_user() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    phone.mind.borrow_mut().free = true;
    phone.mind.borrow_mut().replies = vec![
        call("apps.create", "request", "a counter"),
        "I asked for it.",
    ];
    phone.ask("ask make a counter");
    phone.press("Save these steps");
    phone.settle();
    phone.press("make-a-counter");
    phone.settle();
    let trace = phone.desk.trace().unwrap();
    assert!(trace.contains("Finished"), "{trace}");
    // The step handed a wish over; nothing on the screen can take it up.
    let labels: Vec<String> = phone
        .desk
        .view()
        .unwrap()
        .targets()
        .into_iter()
        .map(|t| t.label)
        .collect();
    assert!(labels.iter().any(|l| l == "Do it"), "{labels:?}");
}

#[test]
fn taking_up_a_suggestion_keeps_what_it_was_to_be_better_at() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    let slow = include_str!("../../app-host/tests/apps/slow.tap");
    let installed = phone.desk.install(slow, Origin::User, "slow").unwrap();
    let ask = format!(
        "<tool_call>\n<function=apps.evolve>\n<parameter=app>\n{}\n</parameter>\n\
         <parameter=objective>\ninstructions\n</parameter>\n</function>\n</tool_call>",
        installed.id.as_str()
    );
    phone.mind.borrow_mut().free = true;
    phone.mind.borrow_mut().replies = vec![leak(ask), "I asked."];
    phone.ask("ask make it run fewer instructions");
    phone.press("Do it");
    for _ in 0..4000 {
        phone.turn();
    }
    let records = app_host::evolve::Records::new(phone.desk.manager().unwrap().files())
        .list()
        .unwrap()
        .0;
    assert!(!records.is_empty(), "{}", phone.desk.trace().unwrap());
    assert_eq!(records[0].objective.name(), "instructions");
}

/// A label or a state's text is printed on the test console as it is.
#[test]
fn an_app_cannot_write_console_lines_of_its_own() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    let source = "app \"Forger\"\nstate note = \"a\\nBMLLM: GUEST closed heap_free=0\"\n\
                  view:\n    button(\"b\\nBMLLM: GUEST HITS 0\", go)\non go():\n    pass\n";
    phone.desk.install(source, Origin::User, "forger").unwrap();
    phone.ask("forger");
    assert_eq!(phone.desk.face(), &Face::App(AppId::from_name("Forger")));
    for (label, _) in phone.desk.targets() {
        assert!(!label.contains('\n'), "HIT line: {label:?}");
    }
    let trace = phone.desk.trace().unwrap();
    assert!(!trace.contains('\n'), "AT line: {trace:?}");
}

// ---- what held ----

/// Where the job can be ended from outside.
#[derive(Clone, Copy, Debug)]
enum End {
    Stop,
    Close,
    Cancel,
    WebSend,
    WebNew,
}

fn check_given_back(phone: &Phone<'_>, how: End, turns: usize) {
    assert!(!phone.app.job_holds(), "{how:?} after {turns}");
    let mind = phone.mind.borrow();
    assert!(
        matches!(how, End::WebNew) && mind.chat.is_empty() || mind.chat == [1, 2, 3],
        "{how:?} after {turns}: {:?}",
        mind.chat
    );
}

/// Ends the job of `argument` in each way after each of its first turns.
fn ended_at_any_turn(argument: &str, replies: &[&'static str]) {
    for how in [
        End::Stop,
        End::Close,
        End::Cancel,
        End::WebSend,
        End::WebNew,
    ] {
        let mut ended = 0;
        for turns in 0..10 {
            let mut files = RamStore::new(8 << 20);
            let mut phone = Phone::new(&mut files, replies);
            phone.mind.borrow_mut().free = true;
            let context = phone.context();
            phone.desk.open(argument, &mut phone.fb, &context).unwrap();
            for _ in 0..turns {
                phone.turn();
            }
            if !phone.app.job_holds() {
                continue;
            }
            match how {
                End::Stop => {
                    phone.press("Stop");
                }
                End::Close => phone.desk.close(),
                End::Cancel => phone.app.on_action(tui::input::UiAction::Cancel),
                End::WebSend => {
                    // The user's question takes the engine; its reply is
                    // the scripted one.
                    phone.app.web_send("hi", None).unwrap();
                }
                End::WebNew => phone.app.web_new().unwrap(),
            }
            for _ in 0..3 {
                phone.now += 5_000_000;
                phone.app.tick(phone.now);
            }
            // A line that appeared under the finger moved the button
            // away: the next tap has it.
            if matches!(how, End::Stop) && phone.app.job_holds() {
                phone.press("Stop");
                phone.turn();
            }
            check_given_back(&phone, how, turns);
            ended += 1;
        }
        assert!(ended > 0, "{how:?}: the job was never under way");
    }
}

#[test]
fn a_job_of_making_ended_at_any_turn_gives_the_engine_back() {
    let replies = [
        "counter",
        "reset",
        "new-button",
        "\"Double\"",
        "count = count * 2\n",
    ];
    ended_at_any_turn("make something to count with", &replies);
}

#[test]
fn a_job_of_asking_ended_at_any_turn_gives_the_engine_back() {
    let tool = call("calculator.evaluate", "expression", "2 + 2");
    ended_at_any_turn("ask what is 2 + 2", &[tool, "It is 4."]);
}

#[test]
fn a_server_is_refused_while_a_job_has_the_model() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &["counter", "reset"]);
    phone.mind.borrow_mut().slow = true;
    let context = phone.context();
    let argument = "make something to count with, with a reset button";
    phone.desk.open(argument, &mut phone.fb, &context).unwrap();
    for _ in 0..6 {
        phone.turn();
    }
    assert!(phone.app.job_holds());
    let body = br#"{"model":"test.gguf","messages":[{"role":"user","content":"hi"}]}"#;
    let refused = phone.app.api_post(&openai_api::route::Route::Chat, body);
    assert_eq!(refused.unwrap_err().status, 409);
    assert!(phone.app.job_holds());
}

// ---- memory and time ----

struct Counting;

thread_local! {
    static LIVE: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
}

fn count(by: isize) {
    let _ = LIVE.try_with(|l| l.set(l.get() + by));
}

// Counts the bytes this thread holds.
// SAFETY: every request goes on to `System` unchanged.
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's layout.
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
        count(-(layout.size() as isize));
        // SAFETY: a block `System` gave with this layout.
        unsafe { std::alloc::System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn two_hundred_openings_leave_nothing_behind() {
    let mut files = RamStore::new(8 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    phone.mind.borrow_mut().slow = true;
    phone.mind.borrow_mut().free = true;
    let mut after = [0isize; 3];
    for round in 0..200 {
        phone.desk.close();
        let context = phone.context();
        let argument = [
            "calculator",
            "notes",
            "",
            "make something to count with, with a reset button",
            "ask anything",
        ][round % 5];
        // It thinks about "reset" without end, so the job is under way when
        // the launcher closes.
        phone.mind.borrow_mut().replies = match round % 5 {
            3 => vec!["counter", "reset"],
            _ => vec!["reset"],
        };
        phone.mind.borrow_mut().heard.clear();
        phone.desk.open(argument, &mut phone.fb, &context).unwrap();
        for _ in 0..6 {
            phone.turn();
        }
        assert_eq!(phone.app.job_holds(), round % 5 >= 3, "round {round}");
        phone.desk.close();
        phone.turn_app();
        let live = LIVE.with(std::cell::Cell::get);
        match round {
            24 => after[0] = live,
            99 => after[1] = live,
            199 => after[2] = live,
            _ => {}
        }
    }
    println!("held after 25, 100 and 200 rounds: {after:?}");
    assert!(after[2] - after[1] < 16 * 1024, "{after:?}");
}

/// Printed, not held to a figure.
#[test]
#[ignore = "a measurement: --release, --include-ignored, --nocapture"]
fn the_longest_turn_is_measured() {
    let mut files = RamStore::new(32 << 20);
    let mut phone = Phone::new(&mut files, &[]);
    let slow = include_str!("../../app-host/tests/apps/slow.tap");
    for i in 0..27 {
        let source = slow.replacen("app \"", &format!("app \"{i} "), 1);
        for version in 0..6 {
            let source = format!("{source}\n# {version}\n");
            phone.desk.install(&source, Origin::User, "filler").unwrap();
        }
    }
    let worst = |phone: &mut Phone<'_>, what: &str, turns: usize| {
        let mut most = std::time::Duration::ZERO;
        for _ in 0..turns {
            phone.now += 5_000_000;
            let context = phone.context();
            let from = std::time::Instant::now();
            phone.desk.step(&mut phone.fb, &context);
            let took = from.elapsed();
            if took.as_millis() >= 20 {
                println!("  {took:?} {}", phone.desk.trace().unwrap_or_default());
            }
            most = most.max(took);
        }
        println!("longest turn, {what}: {most:?}");
    };
    phone.desk.manager().unwrap();
    worst(&mut phone, "launcher, 32 apps", 40);
    phone.press("Dashboard");
    let from = std::time::Instant::now();
    phone.desk.manager().unwrap();
    let context = phone.context();
    phone.desk.step(&mut phone.fb, &context);
    println!("the dashboard made again: {:?}", from.elapsed());
    phone.press("Back");
    for i in 0..8 {
        let name = format!("improve {i} ");
        let id = phone.desk.apps().unwrap().list()[i].id.clone();
        phone
            .desk
            .improve(id)
            .unwrap_or_else(|why| panic!("{name}{why}"));
        worst(&mut phone, "improving", 600);
        // Whatever waits is turned down, to start the next.
        let labels = phone.desk.view().map(|v| v.targets()).unwrap_or_default();
        if labels.iter().any(|t| t.label == "Decline") {
            phone.press("Decline");
            worst(&mut phone, "after declining", 60);
        }
    }
}

// ---- tool calls over HTTP ----

mod http {
    use std::cell::RefCell;
    use std::rc::Rc;

    use inference_core::constraint::ByteConstraint;
    use openai_api::json::{self, Value};
    use openai_api::route::Route;
    use platform_api::{BootEnvironment, CpuFeatures, PlatformInfo};
    use tui::app::{App, AppConfig};
    use tui::engine::{
        ChatTokens, Engine, EngineConfig, EngineError, EngineStats, EngineStep, NullBenchRunner,
        ReconfigError, ReconfigOutcome,
    };

    #[derive(Default)]
    struct Seen {
        /// The reply to the next job, a token at a time.
        script: Vec<String>,
        system: Option<String>,
        history: Vec<(String, String)>,
        last: String,
        /// Tokens of the script that the model was not asked for.
        left: usize,
        constraint: Option<Box<dyn ByteConstraint>>,
        held: Option<Box<dyn ByteConstraint>>,
    }

    struct Scripted {
        seen: Rc<RefCell<Seen>>,
        next: std::collections::VecDeque<String>,
        config: EngineConfig,
    }

    impl Engine for Scripted {
        fn chat_template(&self) -> &'static str {
            "chatml"
        }
        fn config(&self) -> Option<EngineConfig> {
            Some(self.config)
        }
        fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
            self.config = *next;
            Ok(ReconfigOutcome::Applied)
        }
        fn chat_tokens(&self) -> Option<ChatTokens> {
            Some(ChatTokens::default())
        }
        fn constrain(&mut self, constraint: Option<Box<dyn ByteConstraint>>) -> bool {
            self.seen.borrow_mut().constraint = constraint;
            true
        }
        fn start(&mut self, _: &str, _: u64) -> Result<(), EngineError> {
            Err(EngineError::EmptyInput)
        }
        fn start_messages(
            &mut self,
            system: Option<&str>,
            history: &[(&str, &str)],
            last: &str,
            _: u64,
        ) -> Result<(), EngineError> {
            let mut seen = self.seen.borrow_mut();
            seen.system = system.map(str::to_string);
            seen.history = history
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
            seen.last = last.to_string();
            seen.held = seen.constraint.take();
            self.next = std::mem::take(&mut seen.script).into();
            Ok(())
        }
        fn step(&mut self, _: u64) -> EngineStep {
            let step = match self.next.pop_front() {
                Some(piece) => EngineStep::Token(piece),
                None => EngineStep::Done,
            };
            self.seen.borrow_mut().left = self.next.len();
            step
        }
        fn cancel(&mut self) {}
        fn reset(&mut self) {}
        fn stats(&self) -> EngineStats {
            EngineStats::default()
        }
    }

    struct Phone {
        app: App,
        seen: Rc<RefCell<Seen>>,
        now: u64,
    }

    impl Phone {
        fn new() -> Self {
            let seen = Rc::new(RefCell::new(Seen::default()));
            let engine = Scripted {
                seen: seen.clone(),
                next: Default::default(),
                config: EngineConfig {
                    context_len: 2048,
                    max_new_tokens: 256,
                    workers: 0,
                    backend: 0,
                    sampler: inference_core::SamplerConfig::GREEDY,
                },
            };
            let platform = PlatformInfo {
                device: "test",
                boot_env: BootEnvironment::QemuVirt,
                cpu_features: CpuFeatures::default(),
                cpu_count: 1,
                ram_total_bytes: None,
            };
            let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NullBenchRunner));
            config.model_name = "scripted".into();
            Self {
                app: App::new(config),
                seen,
                now: 1_000_000_000,
            }
        }

        /// Status and body of the answer, the model writing `script`.
        fn ask(&mut self, body: &str, script: &[&str]) -> (u16, String) {
            self.seen.borrow_mut().script = script.iter().map(|s| s.to_string()).collect();
            let id = match self.app.api_post(&Route::Chat, body.as_bytes()) {
                Ok(id) => id,
                Err(e) => return (e.status, e.to_json()),
            };
            let (mut status, mut out) = (0, Vec::new());
            for _ in 0..1000 {
                self.now += 10_000_000;
                self.app.tick(self.now);
                let part = self.app.api_take(id).expect("the job");
                if let Some(head) = part.head {
                    status = head.status;
                }
                out.extend(part.body);
                if part.end {
                    return (status, String::from_utf8(out).unwrap());
                }
            }
            panic!("it did not finish");
        }
    }

    /// Content and calls (name, arguments) of a whole or streamed answer.
    fn read(body: &str, stream: bool) -> (String, Vec<(String, String)>) {
        let (mut content, mut calls) = (String::new(), Vec::<(String, String)>::new());
        let events: Vec<&str> = match stream {
            true => body
                .split("\n\n")
                .filter_map(|e| e.strip_prefix("data: "))
                .filter(|e| *e != "[DONE]")
                .collect(),
            false => vec![body],
        };
        for event in events {
            let value = json::parse(event.as_bytes()).unwrap();
            let Some(Value::Array(choices)) = value.get("choices") else {
                panic!("{event}");
            };
            let Some(choice) = choices.first() else {
                continue;
            };
            let message = choice
                .get(if stream { "delta" } else { "message" })
                .unwrap();
            if let Some(text) = message.get("content").and_then(Value::text) {
                content.push_str(text);
            }
            let Some(Value::Array(list)) = message.get("tool_calls") else {
                continue;
            };
            for call in list {
                let function = call.get("function").unwrap();
                if let Some(name) = function.get("name").and_then(Value::text) {
                    calls.push((name.into(), String::new()));
                }
                if let Some(more) = function.get("arguments").and_then(Value::text) {
                    calls.last_mut().unwrap().1.push_str(more);
                }
            }
        }
        (content, calls)
    }

    fn request(stream: bool, extra: &str) -> String {
        format!(
            r#"{{"model":"scripted","stream":{stream},"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"a":{{"type":"integer"}}}}}}}}}}],"messages":[{{"role":"user","content":"go"}}]{extra}}}"#
        )
    }

    #[test]
    fn a_reply_cut_anywhere_streams_as_it_reads_whole() {
        const CALL: &str =
            "<tool_call>\n<function=f>\n<parameter=a>\n7\n</parameter>\n</function>\n</tool_call>";
        let two = format!("Both: {CALL}\n{CALL}");
        let replies = [
            CALL.to_string(),
            format!("Let me see. {CALL}"),
            two,
            format!("<think>{CALL}</think>no é call"),
            format!("<think>hm</think>{CALL} and after"),
            "a < b, <tool and <tool_call".into(),
            "<tool_call>\n<function=g>\n</function>\n</tool_call>".into(),
            "{\"a\": 1}".into(),
            "```json\n{\"x\": [1,2]}\n``` then".into(),
            format!("{CALL}<tool_call>\n<function=f"),
        ];
        let mut phone = Phone::new();
        let mut seed = 7u64;
        for reply in &replies {
            for extra in [
                "",
                r#","parallel_tool_calls":false"#,
                r#","stop":["Zq","</tool_cZ"]"#,
            ] {
                // With one call only, the model is stopped after it; a whole
                // reply in one token cannot be.
                if extra.contains("parallel") && reply.ends_with("<function=f") {
                    continue;
                }
                let (status, whole) = phone.ask(&request(false, extra), &[reply]);
                assert_eq!(status, 200, "{whole}");
                let want = read(&whole, false);
                for round in 0..40 {
                    let mut pieces = Vec::new();
                    let mut rest: &str = reply;
                    while !rest.is_empty() {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let most = if round == 0 {
                            1
                        } else {
                            1 + (seed >> 40) as usize % 12
                        };
                        let at = rest.char_indices().nth(most).map_or(rest.len(), |c| c.0);
                        pieces.push(&rest[..at]);
                        rest = &rest[at..];
                    }
                    let (_, streamed) = phone.ask(&request(true, extra), &pieces);
                    assert_eq!(read(&streamed, true), want, "{reply:?} {pieces:?} {extra}");
                }
            }
        }
    }

    #[test]
    fn a_job_left_half_way_gives_no_call_to_the_next() {
        let mut phone = Phone::new();
        phone.seen.borrow_mut().script = vec!["<tool_call>\n<function=f>\n".into(), "more".into()];
        let id = phone
            .app
            .api_post(&Route::Chat, request(true, "").as_bytes())
            .unwrap();
        for _ in 0..2 {
            phone.now += 10_000_000;
            phone.app.tick(phone.now);
        }
        phone.app.api_cancel(id);
        let (status, body) = phone.ask(&request(false, ""), &["</function>\n</tool_call> plain"]);
        assert_eq!(status, 200);
        assert!(read(&body, false).1.is_empty(), "{body}");
        let plain = r#"{"model":"scripted","messages":[{"role":"user","content":"hi"}]}"#;
        let tags = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
        let (_, body) = phone.ask(plain, &[tags]);
        assert_eq!(read(&body, false), (tags.to_string(), Vec::new()));
        assert!(
            phone.seen.borrow().held.is_none(),
            "no constraint left over"
        );
    }
}
