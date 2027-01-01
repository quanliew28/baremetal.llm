//! API jobs beside a user's chat, on the real engine over a synthetic model.

use super::*;
use crate::engine::{ChatTokens, CoreEngine, FinishReason};
use crate::input::UiAction;
use openai_api::route::Route;

#[path = "../../../tests/common/tiny.rs"]
mod tiny;

const SECOND: u64 = 1_000_000_000;

struct Counting(Cell<u64>);
impl platform_api::Clock for Counting {
    fn now_ns(&self) -> u64 {
        self.0.set(self.0.get() + 1000);
        self.0.get()
    }
}

/// What a test makes go wrong.
#[derive(Default)]
struct Faults {
    /// Steps until one fails.
    fail_in: Cell<Option<usize>>,
    /// The chat cannot be taken back.
    stuck: Cell<bool>,
}

struct Faulty(CoreEngine<Counting>, Rc<Faults>);

impl Engine for Faulty {
    fn chat_tokens(&self) -> Option<ChatTokens> {
        self.0.chat_tokens()
    }
    fn check_chat(&self, tokens: &ChatTokens) -> Result<(), EngineError> {
        if self.1.stuck.get() {
            return Err(EngineError::StartFailed("its picture was not kept"));
        }
        self.0.check_chat(tokens)
    }
    fn restore_chat(&mut self, tokens: &ChatTokens) -> Result<(), EngineError> {
        self.0.restore_chat(tokens)
    }
    fn park_chat(&mut self) {
        self.0.park_chat()
    }
    fn forget_chats(&mut self) {
        self.0.forget_chats()
    }
    fn start(&mut self, prompt: &str, now_ns: u64) -> Result<(), EngineError> {
        self.0.start(prompt, now_ns)
    }
    fn start_messages(
        &mut self,
        system: Option<&str>,
        history: &[(&str, &str)],
        last: &str,
        now_ns: u64,
    ) -> Result<(), EngineError> {
        self.0.start_messages(system, history, last, now_ns)
    }
    fn start_raw(&mut self, prompt: &str, now_ns: u64) -> Result<(), EngineError> {
        self.0.start_raw(prompt, now_ns)
    }
    fn prompt_tokens(&self) -> Option<usize> {
        self.0.prompt_tokens()
    }
    fn finish_reason(&self) -> Option<FinishReason> {
        self.0.finish_reason()
    }
    fn step(&mut self, now_ns: u64) -> EngineStep {
        self.0.step(now_ns)
    }
    fn step_signalled(
        &mut self,
        now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> EngineStep {
        match self.1.fail_in.get() {
            Some(0) => {
                self.1.fail_in.set(None);
                EngineStep::Error(EngineError::StepFailed("made to fail"))
            }
            left => {
                self.1.fail_in.set(left.map(|n| n - 1));
                self.0.step_signalled(now_ns, signal)
            }
        }
    }
    fn cancel(&mut self) {
        self.0.cancel()
    }
    fn reset(&mut self) {
        self.0.reset()
    }
    fn stats(&self) -> EngineStats {
        self.0.stats()
    }
    fn last_cancel_outcome(&self) -> Option<CancelOutcome> {
        self.0.last_cancel_outcome()
    }
    fn config(&self) -> Option<EngineConfig> {
        self.0.config()
    }
    fn set_sampler(&mut self, config: &SamplerConfig) {
        self.0.set_sampler(config)
    }
    fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        self.0.reconfigure(next)
    }
    fn take_history_reset(&mut self) -> bool {
        self.0.take_history_reset()
    }
    fn turn_limit(&self) -> Option<usize> {
        self.0.turn_limit()
    }
}

/// Chats are kept, so that the stored record can be looked at.
#[derive(Default)]
struct Kept(crate::storage::RamHost);

impl StoreHost for Kept {
    fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        self.0.with_store(f)
    }
}

fn engine(faults: Rc<Faults>) -> Faulty {
    let bytes: &'static [u8] = Box::leak(tiny::tiny_gguf_varied(512).into_boxed_slice());
    let limits = model_format::Limits::default();
    let gguf = model_format::Gguf::parse(bytes, &limits).unwrap();
    let tokenizer = tokenizer::Tokenizer::from_gguf(&gguf).unwrap();
    let model = inference_core::Model::load(&gguf).unwrap();
    let model: &'static inference_core::Model<'static> = Box::leak(Box::new(model));
    static SCALAR: backend_scalar::Scalar = backend_scalar::Scalar;
    static INLINE: platform_api::InlinePool = platform_api::InlinePool;
    let core = CoreEngine::new(
        model,
        tokenizer,
        &[&SCALAR],
        0,
        &INLINE,
        inference_core::SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 512,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        Some("<|im_start|>"),
        12,
        Counting(Cell::new(0)),
    )
    .unwrap();
    Faulty(core, faults)
}

struct Phone {
    app: App,
    now: u64,
    faults: Rc<Faults>,
}

/// What one answer was.
#[derive(Debug, Default, PartialEq)]
struct Got {
    status: u16,
    body: String,
    end: bool,
}

/// All that a job must leave as it was.
#[derive(Debug, PartialEq)]
struct State {
    tokens: ChatTokens,
    lines: Vec<(ChatRole, String, bool)>,
    stored: Vec<persist::ConversationRecord>,
    config: EngineConfig,
}

fn body(content: &str, extra: &str) -> Vec<u8> {
    format!(r#"{{"model":"tiny","messages":[{{"role":"user","content":"{content}"}}]{extra}}}"#)
        .into_bytes()
}

impl App {
    fn forget_engine_chats(&mut self) {
        self.cfg.engine_mut().unwrap().forget_chats();
    }
}

impl Phone {
    fn new() -> Self {
        let faults = Rc::new(Faults::default());
        let engine = Box::new(engine(faults.clone()));
        let bench = Box::new(crate::engine::NullBenchRunner);
        let mut config = AppConfig::new(platform(), engine, bench);
        config.model_name = String::from("tiny");
        config.store_host = Some(Box::new(Kept::default()));
        let mut app = App::new(config);
        app.navigate(Screen::Chat);
        // Sampled, so that a reply tells what the model had read.
        for _ in 0..30 {
            app.change_setting(Setting::Temperature, 1, false);
        }
        assert!(
            app.cfg
                .engine()
                .unwrap()
                .config()
                .unwrap()
                .sampler
                .temperature
                > 1.0
        );
        let mut phone = Self {
            app,
            now: SECOND,
            faults,
        };
        // Changing a setting counts as the user: let that pass.
        phone.rest();
        phone
    }

    fn tick(&mut self) {
        self.now += SECOND / 100;
        self.app.tick(self.now);
    }

    fn settle(&mut self) {
        for _ in 0..1000 {
            self.tick();
            if !self.app.is_generating() {
                return;
            }
        }
        panic!("it did not finish");
    }

    fn type_text(&mut self, text: &str) {
        for c in text.chars() {
            self.app.on_action(UiAction::Insert(c));
        }
    }

    /// A turn of the user, and the time after it in which jobs hold back.
    fn say(&mut self, text: &str) {
        self.type_text(text);
        self.app.on_action(UiAction::Submit);
        assert!(self.app.is_generating(), "{text}");
        self.settle();
        self.rest();
    }

    fn rest(&mut self) {
        self.tick();
        self.now += 20 * SECOND;
    }

    fn state(&self) -> State {
        let engine = self.app.cfg.engine().unwrap();
        let lines = &self.app.chat.lines;
        let mut stored = Vec::new();
        if let Some(record) = self.app.current_conversation.as_ref() {
            let mut record = record.clone();
            // The clock's, which jobs take time from.
            record.updated = 0;
            stored.push(record);
        }
        State {
            tokens: engine.chat_tokens().unwrap(),
            lines: lines
                .iter()
                .map(|l| (l.role, l.text.clone(), l.struck))
                .collect(),
            stored,
            config: engine.config().unwrap(),
        }
    }

    /// The open chat as the storage has it.
    fn on_disk(&mut self) -> persist::ConversationRecord {
        let id = self.app.current_conversation_id().unwrap();
        let mut read = None;
        let host = self.app.cfg.store_host.as_mut().unwrap();
        host.with_store(&mut |store| {
            read = crate::storage::load_conversation(store, id).ok();
        });
        read.unwrap()
    }

    fn post(&mut self, body: &[u8]) -> JobId {
        self.app.api_post(&Route::Chat, body).unwrap()
    }

    fn drain(&mut self, id: JobId, got: &mut Got) {
        if got.end {
            return;
        }
        let part = self.app.api_take(id).unwrap();
        if let Some(head) = part.head {
            assert_eq!(got.status, 0, "one head");
            got.status = head.status;
        }
        got.body += core::str::from_utf8(&part.body).unwrap();
        got.end = part.end;
    }

    fn finish(&mut self, id: JobId) -> Got {
        let mut got = Got::default();
        for _ in 0..1000 {
            self.tick();
            self.drain(id, &mut got);
            if got.end {
                return got;
            }
        }
        panic!("the job did not finish: {got:?}");
    }

    fn ask(&mut self, body: &[u8]) -> Got {
        let id = self.post(body);
        self.finish(id)
    }
}

/// Its ids differ from job to job.
fn without_id(body: &str) -> String {
    let at = body.find("\"object\"").unwrap();
    body[at..].into()
}

/// Two turns of the user, with `between` in the middle; then what the next
/// reply was.
fn beside(between: impl FnOnce(&mut Phone)) -> (State, State) {
    let mut phone = Phone::new();
    phone.say("hello there");
    let before = phone.state();
    between(&mut phone);
    phone.rest();
    assert!(!phone.app.is_generating());
    assert_eq!(phone.state(), before);
    phone.say("and again");
    (before, phone.state())
}

const LONG: &str = r#","stream":true,"max_tokens":12"#;

/// Without this the tests below would prove nothing.
#[test]
fn the_next_reply_depends_on_what_the_model_holds() {
    let reply = |first: &str| {
        let mut phone = Phone::new();
        phone.say(first);
        phone.say("and again");
        phone
            .app
            .chat
            .lines
            .iter()
            .rev()
            .find(|l| l.role == ChatRole::Assistant)
            .unwrap()
            .text
            .clone()
    };
    assert_ne!(reply("hello there"), reply("goodbye now"));
}

#[test]
fn a_job_leaves_the_chat_as_it_was() {
    let control = beside(|_| {});
    assert_ne!(control.0.tokens, control.1.tokens);
    let jobs = beside(|phone| {
        let first = phone.ask(&body("something else entirely", LONG));
        assert_eq!(first.status, 200);
        assert!(first.body.ends_with("data: [DONE]\n\n"), "{}", first.body);
        assert!(first.body.contains("\"finish_reason\":\"length\""));
        let whole = phone.ask(&body("a whole one", ""));
        assert!(whole.body.contains("\"object\":\"chat.completion\""));
        let asked = br#"{"model":"tiny","prompt":"plain text","max_tokens":3}"#;
        let id = phone.app.api_post(&Route::Completions, asked).unwrap();
        let text = phone.finish(id);
        assert!(
            text.body.contains("\"completion_tokens\":3"),
            "{}",
            text.body
        );
        let mut on_disk = phone.on_disk();
        on_disk.updated = 0;
        assert_eq!(on_disk, phone.state().stored[0]);
    });
    assert_eq!(jobs, control);
}

#[test]
fn jobs_share_nothing() {
    let extra = r#","temperature":1.5,"seed":7,"max_tokens":8"#;
    let mut alone = Phone::new();
    let want = alone.ask(&body("the second", extra));
    let mut after = Phone::new();
    after.say("a chat of the user");
    let other = after.ask(&body("the first, a much longer one", extra));
    let got = after.ask(&body("the second", extra));
    assert_eq!(without_id(&got.body), without_id(&want.body));
    assert_ne!(without_id(&other.body), without_id(&want.body));
}

/// How many ticks a job of [`LONG`] takes from the one that starts it.
fn job_ticks() -> usize {
    let mut phone = Phone::new();
    phone.say("hello there");
    phone.post(&body("count the ticks", LONG));
    phone.tick();
    let mut ticks = 1;
    while phone.app.is_generating() {
        phone.tick();
        ticks += 1;
    }
    assert!(ticks > 8, "{ticks}");
    ticks
}

#[test]
fn cancelled_at_every_step() {
    let control = beside(|_| {});
    for steps in 0..=job_ticks() {
        for way in 0..3 {
            let got = beside(|phone| {
                let id = phone.post(&body("to be cut off", LONG));
                for _ in 0..steps {
                    phone.tick();
                }
                let mut got = Got::default();
                match way {
                    // The client goes.
                    0 => {
                        phone.app.api_cancel(id);
                        assert!(phone.app.api_take(id).is_none());
                    }
                    // Stop on the phone.
                    1 => phone.app.on_action(UiAction::Cancel),
                    // A step fails.
                    _ => {
                        phone.faults.fail_in.set(Some(0));
                        phone.tick();
                        phone.faults.fail_in.set(None);
                    }
                }
                if way != 0 && steps > 0 {
                    phone.drain(id, &mut got);
                    assert_eq!(got.status, 200);
                    assert!(got.end || way == 2, "{way} {steps} {got:?}");
                }
                phone.app.api_cancel(id);
            });
            assert_eq!(got, control, "way {way} after {steps}");
        }
    }
}

#[test]
fn the_user_sends_in_the_middle() {
    let control = beside(|_| {});
    for steps in 1..=job_ticks() {
        let mut phone = Phone::new();
        phone.say("hello there");
        let id = phone.post(&body("pushed aside", LONG));
        let mut got = Got::default();
        // Typing alone leaves the job be.
        phone.type_text("and ");
        for _ in 0..steps {
            phone.tick();
        }
        let running = phone.app.is_generating();
        phone.type_text("again");
        assert_eq!(phone.app.is_generating(), running);
        phone.app.on_action(UiAction::Submit);
        phone.drain(id, &mut got);
        assert!(got.end);
        if running {
            assert!(got.body.contains("model_in_use"), "{}", got.body);
        }
        // Meanwhile no new one is taken.
        let refused = phone.app.api_post(&Route::Chat, &body("no", ""));
        assert_eq!(refused.map_err(|e| e.status), Err(409));
        phone.settle();
        phone.rest();
        assert_eq!(phone.state(), control.1, "after {steps}");
    }
}

#[test]
fn a_job_that_fails_or_is_refused() {
    let control = beside(|_| {});
    let got = beside(|phone| {
        phone.faults.fail_in.set(Some(0));
        let failed = phone.ask(&body("fails", ""));
        assert_eq!(failed.status, 500);
        // Longer than the context: refused before a byte of an answer.
        let long = "word ".repeat(200);
        let refused = phone.ask(&body(&long, LONG));
        assert_eq!(refused.status, 400);
        assert!(refused.body.contains("context_length_exceeded"));
        // A chat that could not be taken back is not touched.
        phone.faults.stuck.set(true);
        let busy = phone.ask(&body("no", ""));
        assert_eq!(busy.status, 409);
        phone.faults.stuck.set(false);
        for (bad, status) in [
            (
                br#"{"model":"other","messages":[{"role":"user","content":"x"}]}"#.to_vec(),
                404,
            ),
            (
                br#"{"model":"tiny","messages":[{"role":"assistant","content":"x"}]}"#.to_vec(),
                400,
            ),
            (b"{".to_vec(), 400),
        ] {
            let refused = phone.app.api_post(&Route::Chat, &bad);
            assert_eq!(refused.map_err(|e| e.status), Err(status));
        }
    });
    assert_eq!(got, control);
}

#[test]
fn a_reply_that_runs_out_of_context_ends_with_length() {
    let got = beside(|phone| {
        // Room for the prompt and a few tokens only.
        let mut fits = 400;
        loop {
            let asked = body(&"x".repeat(fits), r#","max_tokens":12,"temperature":0"#);
            let answer = phone.ask(&asked);
            if answer.status == 200 {
                assert!(answer.body.contains("\"finish_reason\":\"length\""));
                if !answer.body.contains("\"completion_tokens\":12") {
                    break;
                }
                fits += 1;
            } else {
                assert!(answer.body.contains("context_length_exceeded"));
                panic!("no length between a whole reply and a refusal");
            }
        }
    });
    assert_eq!(got, beside(|_| {}));
}

#[test]
fn a_stop_sequence_ends_the_job() {
    let mut phone = Phone::new();
    let whole = phone.ask(&body("say", r#","max_tokens":8,"temperature":0"#));
    let answer = openai_api::json::parse(whole.body.as_bytes()).unwrap();
    let Some(openai_api::json::Value::Array(choices)) = answer.get("choices") else {
        panic!("{}", whole.body)
    };
    let content = choices[0].get("message").and_then(|m| m.get("content"));
    let first = content
        .and_then(|c| c.text())
        .unwrap()
        .chars()
        .next()
        .unwrap();
    let mut stop = String::new();
    openai_api::json::quote(&mut stop, first.encode_utf8(&mut [0; 4]));
    let stopped = phone.ask(&body(
        "say",
        &format!(r#","max_tokens":8,"temperature":0,"stop":{stop}"#),
    ));
    assert!(
        stopped.body.contains("\"content\":\"\""),
        "{}",
        stopped.body
    );
    assert!(stopped.body.contains("\"finish_reason\":\"stop\""));
    assert!(!phone.app.is_generating());
    assert_eq!(phone.state().tokens, ChatTokens::default());
}

#[test]
fn what_the_user_does_ends_the_job_first() {
    type Act = fn(&mut Phone, u32);
    let acts: [(&str, Act); 6] = [
        ("new", |p, _| p.app.new_conversation()),
        ("clear", |p, _| p.app.clear_conversation()),
        ("bench", |p, _| p.app.start_bench()),
        ("open", |p, id| {
            p.app.new_conversation();
            p.app.open_chat(id);
        }),
        ("setting", |p, _| {
            p.app.change_setting(Setting::MaxNewTokens, -1, false);
        }),
        ("end", |p, _| p.app.prepare_end()),
    ];
    for (name, act) in acts {
        let mut phone = Phone::new();
        phone.say("hello there");
        let chat = phone.app.current_conversation_id().unwrap();
        let record = phone.on_disk();
        let id = phone.post(&body("in the way", LONG));
        phone.tick();
        phone.tick();
        assert!(phone.app.is_generating(), "{name}");
        // A save in the middle of a job reads nothing from it.
        phone.app.persist_current_conversation();
        assert_eq!(phone.on_disk(), record, "{name}");
        act(&mut phone, chat);
        assert!(!phone.app.api_holds(), "{name}");
        let mut got = Got::default();
        phone.drain(id, &mut got);
        assert!(got.body.contains("model_in_use"), "{name} {}", got.body);
        phone.app.on_action(UiAction::Cancel);
        phone.app.new_conversation();
        phone.app.open_chat(chat);
        assert_eq!(
            phone.on_disk().token_history(),
            record.token_history(),
            "{name}"
        );
    }
}

/// The guard is not the person at the phone: its client is told of the heat, and
/// the next job begins as soon as the phone is cool.
#[test]
fn a_thermal_stop_says_so_and_holds_nothing_back() {
    let mut phone = Phone::new();
    phone.tick();
    let id = phone.post(&body("one", ""));
    phone.tick();
    assert!(phone.app.is_generating());
    phone.app.thermal_stop();
    let mut got = Got::default();
    phone.drain(id, &mut got);
    assert!(got.end && got.status == 503, "{}", got.body);
    assert!(got.body.contains("cooling_down"), "{}", got.body);
    let id = phone.post(&body("two", ""));
    phone.tick();
    assert!(phone.app.is_generating());
    phone.app.api_cancel(id);
}

#[test]
fn waiting_jobs_and_the_thermal_guard() {
    let mut phone = Phone::new();
    phone.tick();
    phone.app.set_thermal_cooldown_at(phone.now, 30 * SECOND);
    let id = phone.post(&body("later", ""));
    for _ in 0..50 {
        phone.tick();
    }
    assert!(!phone.app.is_generating());
    phone.now += 30 * SECOND;
    phone.tick();
    assert!(phone.app.is_generating() && phone.app.is_working());
    // The guard's way to stop: the job ends and the engine is free.
    phone.app.on_action(UiAction::Cancel);
    let mut got = Got::default();
    phone.drain(id, &mut got);
    assert!(got.end && got.status == 409 && !phone.app.is_generating());
    // Three wait while the phone cools; the next is turned away, and waiting
    // has an end.
    phone.tick();
    phone.app.set_thermal_cooldown_at(phone.now, 3600 * SECOND);
    let ids: Vec<_> = (0..3).map(|_| phone.post(&body("x", ""))).collect();
    let full = phone.app.api_post(&Route::Chat, &body("x", ""));
    assert_eq!(full.map_err(|e| e.status), Err(429));
    phone.now += 61 * SECOND;
    phone.tick();
    for id in ids {
        let mut got = Got::default();
        phone.drain(id, &mut got);
        assert_eq!(got.status, 503, "{}", got.body);
    }
}

#[test]
fn a_chat_cancelled_or_not_yet_read_is_left_alone() {
    // A reply stopped in the middle, by the user.
    let run = |job: bool| {
        let mut phone = Phone::new();
        phone.say("hello there");
        phone.type_text("stop me");
        phone.app.on_action(UiAction::Submit);
        phone.tick();
        phone.tick();
        phone.app.on_action(UiAction::Cancel);
        phone.rest();
        let before = phone.state();
        if job {
            assert_eq!(phone.ask(&body("in between", "")).status, 200);
            phone.rest();
            assert_eq!(phone.state(), before);
        }
        phone.say("and again");
        phone.state()
    };
    assert_eq!(run(true), run(false));
    // One that was opened; the model reads it with the next message.
    let run = |job: bool| {
        let mut phone = Phone::new();
        phone.say("hello there");
        let id = phone.app.current_conversation_id().unwrap();
        phone.app.new_conversation();
        phone.app.forget_engine_chats();
        phone.app.open_chat(id);
        phone.rest();
        let before = phone.state();
        if job {
            assert_eq!(phone.ask(&body("in between", "")).status, 200);
            phone.rest();
            assert_eq!(phone.state(), before);
        }
        phone.say("and again");
        phone.state()
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn a_message_from_the_web_page_comes_first() {
    let control = beside(|_| {});
    let mut phone = Phone::new();
    phone.say("hello there");
    let id = phone.post(&body("in the way", LONG));
    phone.tick();
    phone.tick();
    assert!(phone.app.is_generating());
    assert_eq!(phone.app.web_send("and again", None), Ok(()));
    let mut got = Got::default();
    phone.drain(id, &mut got);
    assert!(got.body.contains("model_in_use"), "{}", got.body);
    phone.settle();
    phone.rest();
    assert_eq!(phone.state(), control.1);
}

#[test]
fn health_and_models() {
    let phone = Phone::new();
    let health = phone.app.api_get(&Route::Health).unwrap();
    assert_eq!(
        health,
        r#"{"status":"ok","model_loaded":true,"busy":false}"#
    );
    assert!(phone
        .app
        .api_get(&Route::Models)
        .unwrap()
        .contains("\"tiny\""));
    assert!(phone.app.api_get(&Route::Model("tiny".into())).is_ok());
    assert!(phone.app.api_get(&Route::Model("x".into())).is_err());
}

#[test]
fn the_switch_needs_a_server() {
    let mut phone = Phone::new();
    let refused = phone.app.web_settings_change("api=on").unwrap_err();
    assert!(refused.contains("web page over the cable"), "{refused}");
    phone.app.adjust_setting(crate::app::Setting::Api, 1);
    assert!(!phone.app.api_on());
    phone.app.offer_api(false);
    phone.app.web_settings_change("api=on").unwrap();
    assert!(phone.app.api_on());
    phone.app.adjust_setting(crate::app::Setting::Api, 1);
    assert!(!phone.app.api_on());
}
