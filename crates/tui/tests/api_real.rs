//! An API job beside a chat on real models, one of each template, with the
//! model's own template: the user's chat goes on with the tokens it would
//! have had without it. Needs the model files and a release build.

use std::path::PathBuf;

use backend_aarch64::Aarch64;
use compute::Backend;
use inference_core::{KvType, Model, SamplerConfig, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use openai_api::route::Route;
use platform_api::{BootEnvironment, CpuFeatures, InlinePool, PlatformInfo};
use platform_hosted::HostClock;
use tokenizer::Tokenizer;
use tui::app::{App, AppConfig, Screen};
use tui::engine::{CoreEngine, NullBenchRunner};
use tui::input::UiAction;

static INLINE: InlinePool = InlinePool;

struct Phone {
    app: App,
    now: u64,
}

impl Phone {
    fn new(
        model: &'static Model<'static>,
        gguf: &'static Gguf<'static>,
        backend: &'static Aarch64,
    ) -> Self {
        let template = match gguf.get("tokenizer.chat_template") {
            Some(MetaValue::Str(s)) => Some(s),
            _ => None,
        };
        let backends: [&'static dyn Backend; 1] = [backend];
        let engine = CoreEngine::new(
            model,
            Tokenizer::from_gguf(gguf).unwrap(),
            &backends,
            0,
            &INLINE,
            SessionOptions {
                kv_type: KvType::F16,
                context_len: 512,
                max_bytes: u64::MAX,
            },
            SamplerConfig::GREEDY,
            template,
            24,
            HostClock::new(),
        )
        .unwrap();
        let platform = PlatformInfo {
            device: "test",
            boot_env: BootEnvironment::QemuVirt,
            cpu_features: CpuFeatures::default(),
            cpu_count: 1,
            ram_total_bytes: None,
        };
        let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NullBenchRunner));
        config.model_name = String::from("real");
        config.store_host = Some(Box::new(tui::storage::RamHost::new()));
        let mut app = App::new(config);
        app.navigate(Screen::Chat);
        let mut phone = Self {
            app,
            now: 1_000_000_000,
        };
        phone.rest();
        phone
    }

    fn tick(&mut self) {
        self.now += 10_000_000;
        self.app.tick(self.now);
    }

    /// Past the time in which jobs hold back for the user.
    fn rest(&mut self) {
        self.tick();
        self.now += 20_000_000_000;
    }

    fn say(&mut self, text: &str) {
        for c in text.chars() {
            self.app.on_action(UiAction::Insert(c));
        }
        self.app.on_action(UiAction::Submit);
        assert!(self.app.is_generating(), "{text}");
        for _ in 0..5000 {
            self.tick();
            if !self.app.is_generating() {
                return self.rest();
            }
        }
        panic!("the turn did not finish");
    }

    fn ask(&mut self, route: Route, body: &str) -> String {
        let id = self.app.api_post(&route, body.as_bytes()).unwrap();
        let mut answer = Vec::new();
        for _ in 0..5000 {
            self.tick();
            let part = self.app.api_take(id).unwrap();
            answer.extend(part.body);
            if part.end {
                self.rest();
                return String::from_utf8(answer).unwrap();
            }
        }
        panic!("the job did not finish");
    }

    /// The chat on the screen and as it is kept, tokens and all.
    fn chat(&mut self) -> (Vec<String>, Vec<persist::ConversationRecord>) {
        let lines = self.app.debug_chat_lines().map(String::from).collect();
        let mut records = self.app.export_chats().unwrap();
        for record in &mut records {
            record.updated = 0;
        }
        (lines, records)
    }
}

fn check(name: &str) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name);
    if cfg!(debug_assertions) || !path.exists() {
        assert!(
            cfg!(debug_assertions)
                || std::env::var("BMLLM_REQUIRE_MODELS").map_or(true, |v| v != "1"),
            "missing {name}"
        );
        println!("SKIP {name}");
        return;
    }
    // The engine borrows the model for good.
    let bytes: &'static [u8] = Box::leak(std::fs::read(path).unwrap().into_boxed_slice());
    let limits = Limits::default();
    let gguf: &'static Gguf<'static> = Box::leak(Box::new(Gguf::parse(bytes, &limits).unwrap()));
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(gguf).unwrap()));
    let neon = cfg!(target_arch = "aarch64");
    let backend: &'static Aarch64 = Box::leak(Box::new(Aarch64::new(CpuFeatures {
        neon,
        fp16: neon,
        dotprod: neon,
        i8mm: false,
        sve: false,
    })));
    let chat = r#"{"model":"real","messages":[{"role":"system","content":"Answer in one short sentence."},{"role":"user","content":"My cat is called Mochi."},{"role":"assistant","content":"That is a lovely name."},{"role":"user","content":"What is my cat called?"}]}"#;
    let plain =
        r#"{"model":"real","prompt":"The capital of France is","max_tokens":6,"stream":true}"#;
    let run = |jobs: bool| {
        let mut phone = Phone::new(model, gguf, backend);
        phone.say("Name three colours.");
        if jobs {
            let before = phone.chat();
            println!("API {name} chat: {}", phone.ask(Route::Chat, chat));
            let stream = phone.ask(Route::Completions, plain);
            assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");
            assert_eq!(phone.chat(), before, "{name}");
        }
        phone.say("Which of them is warmest?");
        phone.chat()
    };
    let without = run(false);
    assert_eq!(run(true), without, "{name}");
    assert_eq!(without.1[0].messages.len(), 4, "{name}");
}

#[test]
fn chatml() {
    check("smollm2-135m-instruct-q4_0.gguf");
}

#[test]
fn zephyr() {
    check("tinyllama-1.1b-q4_0.gguf");
}

#[test]
fn qwen35() {
    check("qwen3.5-0.8b-q4_0.gguf");
}

#[test]
fn lfm3() {
    check("lfm3/LFM3-Omni-2B-Q4_0.gguf");
}
