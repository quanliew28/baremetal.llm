//! Going back to a chat on real models, one of each architecture: the tokens
//! of a chat that was never left, without reading it again. Needs the model
//! files and a release build.

use std::path::PathBuf;

use backend_aarch64::Aarch64;
use compute::Backend;
use inference_core::sampler::SamplerConfig;
use inference_core::{KvType, Model, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};
use platform_hosted::HostClock;
use tokenizer::Tokenizer;
use tui::engine::{ChatTokens, CoreEngine, Engine, EngineStep};

static INLINE: InlinePool = InlinePool;

fn run(engine: &mut CoreEngine<HostClock>, prompt: &str) {
    engine.start(prompt, 0).unwrap();
    for i in 1..5_000u64 {
        match engine.step(i) {
            EngineStep::Done | EngineStep::Idle => return,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
    panic!("the turn did not finish");
}

fn leave(engine: &mut CoreEngine<HostClock>) -> ChatTokens {
    let saved = engine.chat_tokens().unwrap();
    engine.park_chat();
    engine.reset();
    saved
}

fn check(name: &str, kinds: &[KvType]) {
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
    let backends: [&'static dyn Backend; 1] = [backend];
    let first = "Tell me about the sea, the ships on it and the people who sail them. ".repeat(3);
    let next = "And what do they eat?";
    for &kv_type in kinds {
        let new_engine = || {
            CoreEngine::new(
                model,
                Tokenizer::from_gguf(gguf).unwrap(),
                &backends,
                0,
                &INLINE,
                SessionOptions {
                    kv_type,
                    context_len: 256,
                    max_bytes: u64::MAX,
                },
                SamplerConfig::GREEDY,
                None,
                8,
                HostClock::new(),
            )
            .unwrap()
        };
        let mut straight = new_engine();
        run(&mut straight, &first);
        run(&mut straight, next);
        let want = straight.history_tokens().to_vec();
        drop(straight);

        let mut engine = new_engine();
        run(&mut engine, &first);
        let saved = leave(&mut engine);
        run(&mut engine, "Name a colour.");
        leave(&mut engine);
        let before = std::time::Instant::now();
        engine.restore_chat(&saved).unwrap();
        let back = before.elapsed();
        assert_eq!(engine.stats().context_used, saved.generated.len());
        run(&mut engine, next);
        assert_eq!(engine.history_tokens(), want, "{name} {}", kv_type.name());
        let kept = engine.stats().ttft_ms;

        // The same without the copy: the whole chat is read again.
        engine.reset();
        engine.forget_chats();
        engine.restore_chat(&saved).unwrap();
        assert_eq!(engine.stats().context_used, 0);
        run(&mut engine, next);
        println!(
            "PARKED {name} kv={} tokens={} restore_us={} first_token_ms={kept:?} read_again_ms={:?} same={}",
            kv_type.name(),
            saved.generated.len(),
            back.as_micros(),
            engine.stats().ttft_ms,
            engine.history_tokens() == want,
        );
    }
}

#[test]
fn llama() {
    let all = [KvType::F16, KvType::F32, KvType::Q8_0];
    check("smollm2-135m-instruct-q4_0.gguf", &all);
}

#[test]
fn qwen35() {
    check("qwen3.5-0.8b-q4_0.gguf", &[KvType::F16]);
}

#[test]
fn lfm3() {
    check("lfm3/LFM3-Omni-2B-Q4_0.gguf", &[KvType::F16]);
}
