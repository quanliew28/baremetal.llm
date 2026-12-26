//! Two hundred API jobs beside a chat hold on to no memory. One test, alone in
//! its binary, so that every allocation counted is its own.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};

use backend_scalar::Scalar;
use inference_core::{KvType, Model, SamplerConfig, SessionOptions};
use model_format::{Gguf, Limits};
use openai_api::route::Route;
use platform_api::{BootEnvironment, CpuFeatures, InlinePool, PlatformInfo};
use platform_hosted::HostClock;
use tokenizer::Tokenizer;
use tui::app::{App, AppConfig, Screen};
use tui::engine::{CoreEngine, NullBenchRunner};
use tui::input::UiAction;

mod common;

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);

// SAFETY: the system's allocator does the work; the count does not touch it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: as the caller promised.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        // SAFETY: as the caller promised.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

static SCALAR: Scalar = Scalar;
static INLINE: InlinePool = InlinePool;

fn app() -> App {
    let bytes: &'static [u8] = Box::leak(common::tiny::tiny_gguf_varied(512).into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    let engine = CoreEngine::new(
        model,
        tokenizer,
        &[&SCALAR],
        0,
        &INLINE,
        SessionOptions {
            kv_type: KvType::F32,
            context_len: 512,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        Some("<|im_start|>"),
        8,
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
    config.model_name = String::from("tiny");
    let mut app = App::new(config);
    app.navigate(Screen::Chat);
    app
}

#[test]
fn two_hundred_jobs_hold_on_to_nothing() {
    let mut app = app();
    let mut now = 1_000_000_000;
    let mut tick = |app: &mut App, ms: u64| {
        now += ms * 1_000_000;
        app.tick(now);
    };
    for c in "hello there".chars() {
        app.on_action(UiAction::Insert(c));
    }
    app.on_action(UiAction::Submit);
    while app.is_generating() {
        tick(&mut app, 10);
    }
    tick(&mut app, 10);
    tick(&mut app, 20_000);

    let chat: Vec<String> = app.debug_chat_lines().map(String::from).collect();
    let body = |stream: bool| {
        format!(
            r#"{{"model":"tiny","stream":{stream},"messages":[{{"role":"system","content":"s"}},{{"role":"user","content":"a"}},{{"role":"assistant","content":"b"}},{{"role":"user","content":"c"}}]}}"#
        )
    };
    // Reserved, or the count would see this list grow.
    let mut after = Vec::with_capacity(200);
    for job in 0..200usize {
        let id = app
            .api_post(&Route::Chat, body(job % 2 == 0).as_bytes())
            .unwrap();
        // Every fifth client goes in the middle.
        if job % 5 == 4 {
            tick(&mut app, 10);
            tick(&mut app, 10);
            app.api_cancel(id);
        } else {
            let mut steps = 0;
            while !app.api_take(id).unwrap().end {
                tick(&mut app, 10);
                steps += 1;
                assert!(steps < 1000);
            }
        }
        assert!(app.api_take(id).is_none() && !app.is_generating());
        after.push(LIVE.load(Ordering::Relaxed));
    }
    assert_eq!(app.debug_chat_lines().collect::<Vec<_>>(), chat);
    // The log fills up first and then stays.
    let early = after[50..100].iter().max().unwrap();
    let late = after[150..].iter().max().unwrap();
    println!("live bytes: jobs 50-99 at most {early}, jobs 150-199 at most {late}");
    assert!(*late <= *early + 64, "{early} {late}");
}
