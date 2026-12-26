//! Engine v2 contract tests over a tiny synthetic model: persistent
//! conversation, bounded steps, cancel/reset and transactional reconfigure.

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::Backend;
use core::cell::Cell;
use inference_core::chat::{self, ChatTemplate};
use inference_core::{Model, SamplerConfig, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{Clock, CpuFeatures, InlinePool, WorkerPool};
use tokenizer::Tokenizer;
use tui::engine::{
    CancelOutcome, ChatTokens, CoreEngine, Engine, EngineError, EngineStep, FinishReason,
    ReconfigError, ReconfigOutcome, NO_SUCH_TURN, PREFILL_CHUNK_TOKENS,
};

mod common;
use common::tiny::{tiny_gguf, tiny_gguf_with_context};

struct Fixture {
    model: &'static Model<'static>,
}

fn new_tokenizer() -> Tokenizer {
    let bytes: &'static [u8] = Box::leak(tiny_gguf().into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    Tokenizer::from_gguf(&gguf).unwrap()
}

fn fixture() -> Fixture {
    fixture_with_context(128)
}

fn fixture_with_context(context: u32) -> Fixture {
    let bytes: &'static [u8] = Box::leak(tiny_gguf_with_context(context).into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    drop(gguf);
    let model: &'static Model<'static> = Box::leak(Box::new(model));
    Fixture { model }
}

struct TestClock(Cell<u64>, u64);
impl TestClock {
    fn new() -> Self {
        Self(Cell::new(1_000_000), 25_000)
    }

    /// Every step looks like it took 200 ms: a model as slow as Loyal.
    fn slow() -> Self {
        Self(Cell::new(1_000_000), 200_000_000)
    }
}
impl Clock for TestClock {
    fn now_ns(&self) -> u64 {
        let v = self.0.get();
        self.0.set(v + self.1);
        v
    }
}

struct TestPool {
    workers: usize,
}
impl WorkerPool for TestPool {
    fn workers(&self) -> usize {
        self.workers
    }
    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n_tasks {
            f(i);
        }
    }
}

static SCALAR: Scalar = Scalar;
static AARCH64: Aarch64 = Aarch64::new(CpuFeatures {
    neon: false,
    fp16: false,
    dotprod: false,
    i8mm: false,
    sve: false,
});
static INLINE: InlinePool = InlinePool;
static POOL4: TestPool = TestPool { workers: 4 };

fn backends() -> [&'static dyn Backend; 2] {
    [&SCALAR, &AARCH64]
}

fn engine_with(
    fx: &Fixture,
    pool: &'static dyn WorkerPool,
    context_len: usize,
    max_new_tokens: usize,
    max_bytes: u64,
) -> CoreEngine<TestClock> {
    let backends = backends();
    CoreEngine::new(
        fx.model,
        new_tokenizer(),
        &backends,
        0,
        pool,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes,
        },
        SamplerConfig::GREEDY,
        None,
        max_new_tokens,
        TestClock::new(),
    )
    .unwrap()
}

fn drive_to_done<C: Clock>(engine: &mut CoreEngine<C>) -> usize {
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 10_000, "generation did not finish");
        match engine.step(steps as u64 * 1_000_000) {
            EngineStep::Done | EngineStep::Idle => return steps,
            EngineStep::Error(e) => panic!("unexpected engine error: {e:?}"),
            EngineStep::Progress | EngineStep::Token(_) => {}
        }
    }
}

#[test]
fn reconfigure_validation_rejects_bad_values_without_changes() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 32, 8, u64::MAX);
    let base = engine.config().unwrap();
    assert_eq!(engine.backends(), &["scalar", "aarch64-scalar"]);
    assert_eq!(base.workers, 4);
    assert_eq!(base.backend, 0);
    assert_eq!(base.context_len, 32);
    assert_eq!(base.max_new_tokens, 8);
    assert_eq!(engine.chat_template(), "raw");

    let cases: [(EngineConfigBuilder, ReconfigError); 9] = [
        (
            |c| c.backend = 2,
            ReconfigError::Invalid("unknown backend index"),
        ),
        (
            |c| c.context_len = 0,
            ReconfigError::Invalid("context_len must be > 0"),
        ),
        (
            |c| c.context_len = 129,
            ReconfigError::ExceedsModelLimit("context_len"),
        ),
        (
            |c| c.workers = 0,
            ReconfigError::Invalid("workers must be in 1..=pool workers"),
        ),
        (
            |c| c.workers = 5,
            ReconfigError::Invalid("workers must be in 1..=pool workers"),
        ),
        (
            |c| c.max_new_tokens = 0,
            ReconfigError::Invalid("max_new_tokens must be in 1..=context_len"),
        ),
        (
            |c| c.max_new_tokens = 33,
            ReconfigError::Invalid("max_new_tokens must be in 1..=context_len"),
        ),
        (
            |c| c.sampler.temperature = -1.0,
            ReconfigError::Invalid("temperature must be finite and >= 0"),
        ),
        (
            |c| c.sampler.top_p = 1.5,
            ReconfigError::Invalid("top_p must be in (0, 1]"),
        ),
    ];
    for (edit, want) in cases {
        let mut next = base;
        edit(&mut next);
        assert_eq!(engine.reconfigure(&next), Err(want));
        assert_eq!(engine.config(), Some(base));
    }
    // NaN / zero top_p / infinity sampler values are rejected too.
    for bad in [
        SamplerConfig {
            temperature: f32::NAN,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        },
        SamplerConfig {
            temperature: f32::INFINITY,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
        },
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 0.0,
            seed: 0,
        },
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: f32::NAN,
            seed: 0,
        },
    ] {
        let mut next = base;
        next.sampler = bad;
        assert!(matches!(
            engine.reconfigure(&next),
            Err(ReconfigError::Invalid(_))
        ));
        assert_eq!(engine.config(), Some(base));
    }
}

type EngineConfigBuilder = fn(&mut tui::engine::EngineConfig);

#[test]
fn sampler_and_limit_only_changes_are_applied_without_rebuild() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 32, 8, u64::MAX);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    assert!(boundary > 0);

    let mut next = engine.config().unwrap();
    next.max_new_tokens = 16;
    next.sampler = SamplerConfig {
        temperature: 0.7,
        top_k: 5,
        top_p: 0.9,
        seed: 42,
    };
    assert_eq!(engine.reconfigure(&next), Ok(ReconfigOutcome::Applied));
    assert_eq!(engine.config(), Some(next));
    assert_eq!(engine.stats().context_used, boundary);
    // Next turn still works with persistent context.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > boundary);
}

#[test]
fn reconfigure_rebuilds_session_restores_history_and_switches_backend() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 32, 8, u64::MAX);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    assert!(boundary > 0);
    let baseline = engine.stats();

    // Workers limit change rebuilds the session and replays history.
    let mut next = engine.config().unwrap();
    next.workers = 2;
    assert_eq!(
        engine.reconfigure(&next),
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true
        })
    );
    assert_eq!(engine.config().unwrap().workers, 2);
    assert_eq!(engine.stats().context_used, boundary);
    assert_eq!(engine.stats().kv_cache_bytes, baseline.kv_cache_bytes);
    let mut m = telemetry::InferenceMetrics::default();
    engine.metrics(&mut m);
    assert_eq!(m.active_workers, 2);

    // Backend switch rebuilds with the other backend.
    let mut next = engine.config().unwrap();
    next.backend = 1;
    assert_eq!(
        engine.reconfigure(&next),
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true
        })
    );
    assert_eq!(engine.config().unwrap().backend, 1);
    assert_eq!(engine.stats().context_used, boundary);

    // Context growth rebuilds with larger KV and keeps history.
    let old_kv = engine.stats().kv_cache_bytes;
    let mut next = engine.config().unwrap();
    next.context_len = 64;
    next.max_new_tokens = 12;
    assert_eq!(
        engine.reconfigure(&next),
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true
        })
    );
    assert_eq!(engine.config().unwrap().context_len, 64);
    assert_eq!(engine.stats().context_used, boundary);
    assert!(engine.stats().kv_cache_bytes.unwrap() > old_kv.unwrap());

    // Shrinking to a context that still holds the history works.
    let mut next = engine.config().unwrap();
    next.context_len = (boundary + 8).min(128);
    next.max_new_tokens = 4;
    assert_eq!(
        engine.reconfigure(&next),
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true
        })
    );
    assert_eq!(engine.stats().context_used, boundary);

    // Continued turn after rebuild works from restored history.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > boundary);
}

#[test]
fn reconfigure_rejects_would_discard_history_and_keeps_old_state() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 32, 8, u64::MAX);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    let old_cfg = engine.config().unwrap();
    assert!(boundary > 1);

    let mut next = old_cfg;
    next.context_len = boundary - 1;
    next.max_new_tokens = 1;
    assert_eq!(
        engine.reconfigure(&next),
        Err(ReconfigError::WouldDiscardHistory)
    );
    assert_eq!(engine.config(), Some(old_cfg));
    assert_eq!(engine.stats().context_used, boundary);
}

#[test]
fn reconfigure_out_of_memory_keeps_old_session() {
    let fx = fixture();
    let probe = Session::new(
        fx.model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 4,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    let mem = probe.memory();
    let budget = mem.kv_cache_bytes + mem.scratch_bytes;
    drop(probe);
    let mut engine = engine_with(&fx, &POOL4, 4, 2, budget);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    let old_cfg = engine.config().unwrap();

    let mut next = old_cfg;
    next.context_len = 16;
    next.max_new_tokens = 4;
    // Growing the KV cache past the fixed memory budget must fail cleanly.
    assert_eq!(engine.reconfigure(&next), Err(ReconfigError::OutOfMemory));
    assert_eq!(engine.config(), Some(old_cfg));
    assert_eq!(engine.stats().context_used, boundary);
    assert_eq!(engine.stats().context_limit, 4);
}

#[test]
fn reconfigure_is_busy_during_prefill_and_decode() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &INLINE, 128, 4, u64::MAX);
    // Long prompt crosses the prefill chunk boundary.
    let long = "hello ".repeat(PREFILL_CHUNK_TOKENS + 4);
    engine.start(&long, 0).unwrap();
    let mut next = engine.config().unwrap();
    next.context_len = 96;
    assert_eq!(engine.reconfigure(&next), Err(ReconfigError::Busy));
    // One bounded prefill step still leaves it busy.
    assert_eq!(engine.step(1_000_000), EngineStep::Progress);
    assert_eq!(engine.reconfigure(&next), Err(ReconfigError::Busy));
    // Finish prefill and reach decode; still busy.
    let mut guard = 0usize;
    while engine.stats().generated_tokens == 0 {
        guard += 1;
        assert!(guard < 10_000);
        let _ = engine.step((guard + 2) as u64 * 1_000_000);
    }
    assert_eq!(engine.reconfigure(&next), Err(ReconfigError::Busy));
    engine.cancel();
    assert!(matches!(
        engine.reconfigure(&next),
        Ok(ReconfigOutcome::SessionRebuilt { .. })
    ));
}

#[test]
fn consecutive_turns_preserve_kv_and_report_measured_metrics() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 64, 4, u64::MAX);
    let mut m = telemetry::InferenceMetrics::default();
    engine.metrics(&mut m);
    assert_eq!(m.prefill_tok_s, None);
    assert_eq!(m.decode_tok_s, None);
    assert_eq!(m.ttft_ms, None);
    assert_eq!(m.itl_p50_ms, None);
    assert_eq!(m.itl_p95_ms, None);
    assert_eq!(m.generated_tokens, 0);
    assert_eq!(m.active_workers, 4);

    engine.start("hello", 0).unwrap();
    let mut first_text = String::new();
    let mut tokens = 0usize;
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(steps < 1000);
        match engine.step(0) {
            EngineStep::Token(t) => {
                first_text.push_str(&t);
                tokens += 1;
            }
            EngineStep::Progress => {}
            EngineStep::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(tokens, 4);
    assert_eq!(first_text, "aaaa");
    let first_history = engine.history_tokens().to_vec();
    assert_eq!(first_history.len(), 5); // 1 user token + 4 generated
    let first_used = engine.stats().context_used;
    assert_eq!(first_used, first_history.len());
    assert_eq!(engine.stats().generated_tokens, 4);

    engine.metrics(&mut m);
    assert!(m.prefill_tok_s.unwrap() > 0.0);
    assert!(m.decode_tok_s.unwrap() > 0.0);
    assert!(m.ttft_ms.unwrap() > 0.0);
    assert!(m.itl_p50_ms.unwrap() > 0.0);
    assert!(m.itl_p95_ms.unwrap() >= m.itl_p50_ms.unwrap());
    assert_eq!(m.generated_tokens, 4);
    assert_eq!(m.context_used as usize, first_used);
    assert_eq!(m.context_limit, 64);
    assert_eq!(m.active_workers, 4);

    // Second turn appends to the same conversation; no per-prompt reset.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let second_history = engine.history_tokens().to_vec();
    assert!(second_history.starts_with(&first_history));
    assert!(second_history.len() > first_history.len());
    assert!(engine.stats().context_used > first_used);
    assert_eq!(engine.history_tokens(), second_history.as_slice());
}

#[test]
fn cancel_mid_prefill_rolls_back_and_mid_decode_commits_partial() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &INLINE, 128, 4, u64::MAX);
    let long = "hello ".repeat(PREFILL_CHUNK_TOKENS + 4);
    engine.start(&long, 0).unwrap();
    assert_eq!(engine.step(1), EngineStep::Progress);
    assert_eq!(engine.stats().context_used, PREFILL_CHUNK_TOKENS);
    engine.cancel();
    assert_eq!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::RolledBack)
    );
    assert_eq!(engine.stats().context_used, 0);
    assert!(engine.history_tokens().is_empty());
    // Engine is idle again and usable.
    assert_eq!(engine.step(2), EngineStep::Idle);

    // Complete a first turn to obtain a committed boundary.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    assert!(boundary > 0);
    let committed = engine.history_tokens().to_vec();

    // Cancel during decode keeps the partial assistant turn the user sees.
    engine.start("hello", 0).unwrap();
    let mut guard = 0;
    loop {
        guard += 1;
        assert!(guard < 100);
        match engine.step(0) {
            EngineStep::Token(_) => break,
            EngineStep::Progress => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    assert_eq!(engine.stats().generated_tokens, 1);
    engine.cancel();
    assert_eq!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::CommittedPartial {
            assistant_tokens: 1
        })
    );
    let partial = engine.history_tokens().to_vec();
    // Raw template has no EOT: user token (8) + one generated token (0).
    assert_eq!(partial.len(), boundary + 2);
    assert!(partial.starts_with(&committed));
    assert_eq!(&partial[boundary..], &[8, 0]);
    assert_eq!(engine.stats().context_used, partial.len());

    // Cancelling when idle is a no-op and keeps the partial turn committed.
    engine.cancel();
    assert_eq!(engine.stats().context_used, partial.len());
    assert!(matches!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::CommittedPartial { .. })
    ));
    // A new turn continues from the committed partial history.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > partial.len());
    assert!(engine.history_tokens().starts_with(&partial));
}

#[test]
fn cancel_mid_decode_rolls_back_when_end_token_does_not_fit() {
    let fx = fixture();
    let zephyr = "{{ '<|user|>\n' + c + eos }} {{ '<|assistant|>' }}";
    let probe = new_tokenizer();
    let user_len =
        chat::user_turn_tokens(ChatTemplate::detect(Some(zephyr)), &probe, "hello", true).len();
    let backends = backends();
    // Exactly the user turn plus one assistant slot: the partial assistant
    // token fits but the end-of-turn token cannot.
    let mut engine = CoreEngine::new(
        fx.model,
        new_tokenizer(),
        &backends,
        0,
        &INLINE,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: user_len + 1,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        Some(zephyr),
        1,
        TestClock::new(),
    )
    .unwrap();
    engine.start("hello", 0).unwrap();
    assert!(matches!(engine.step(1), EngineStep::Token(_)));
    assert_eq!(engine.stats().context_used, user_len);
    engine.cancel();
    assert_eq!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::RolledBack)
    );
    assert_eq!(engine.stats().context_used, 0);
    assert!(engine.history_tokens().is_empty());
}

#[test]
fn context_exhaustion_rolls_back_and_reports_error_then_reset_works() {
    let fx = fixture();
    // Exactly one token of context: prefill succeeds, finishing the turn
    // cannot append the last sampled token and must roll back cleanly.
    let mut engine = engine_with(&fx, &INLINE, 1, 1, u64::MAX);
    engine.start("hello", 0).unwrap();
    assert!(matches!(engine.step(1), EngineStep::Token(_)));
    assert_eq!(engine.stats().context_used, 1);
    assert_eq!(
        engine.step(2),
        EngineStep::Error(tui::engine::EngineError::ContextExhausted)
    );
    assert_eq!(engine.stats().context_used, 0);
    assert!(engine.history_tokens().is_empty());
    engine.reset();
    assert_eq!(engine.stats().context_used, 0);
    // Grow the context and continue normally.
    let mut cfg = engine.config().unwrap();
    cfg.context_len = 32;
    cfg.max_new_tokens = 4;
    let _ = engine.reconfigure(&cfg).unwrap();
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > 0);

    // start() pre-check rejects a prompt that does not fit the remaining
    // context without touching the conversation.
    let mut tight = engine_with(&fx, &INLINE, 8, 4, u64::MAX);
    tight.start("hello", 0).unwrap();
    drive_to_done(&mut tight);
    let boundary = tight.stats().context_used;
    let history = tight.history_tokens().to_vec();
    let err = tight.start("hello hello hello hello", 0).unwrap_err();
    assert_eq!(err, tui::engine::EngineError::ContextExhausted);
    assert_eq!(tight.stats().context_used, boundary);
    assert_eq!(tight.history_tokens(), history.as_slice());
    assert!(matches!(tight.step(0), EngineStep::Idle));
}

#[test]
fn reset_clears_conversation_and_next_turn_matches_fresh_engine() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &INLINE, 64, 3, u64::MAX);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let turn1 = engine.history_tokens().to_vec();
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.history_tokens().len() > turn1.len());
    engine.reset();
    assert_eq!(engine.stats().context_used, 0);
    assert!(engine.history_tokens().is_empty());
    assert_eq!(engine.stats().generated_tokens, 0);
    assert_eq!(engine.config().unwrap().context_len, 64);

    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert_eq!(engine.history_tokens(), turn1.as_slice());
}

#[test]
fn sampling_change_between_turns_updates_config_and_applies() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &INLINE, 64, 4, u64::MAX);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    let boundary = engine.stats().context_used;
    let new_cfg = SamplerConfig {
        temperature: 0.8,
        top_k: 3,
        top_p: 0.9,
        seed: 7,
    };
    engine.set_sampler(&new_cfg);
    assert_eq!(engine.config().unwrap().sampler, new_cfg);
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > boundary);
    assert_eq!(engine.config().unwrap().sampler, new_cfg);
    // A subsequent turn still works with the same sampler settings.
    let boundary2 = engine.stats().context_used;
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > boundary2);
}

#[test]
fn new_engine_over_replacement_model_starts_a_new_conversation() {
    let fx1 = fixture();
    let mut engine1 = engine_with(&fx1, &INLINE, 64, 2, u64::MAX);
    engine1.start("hello", 0).unwrap();
    drive_to_done(&mut engine1);
    assert!(engine1.stats().context_used > 0);
    assert!(!engine1.history_tokens().is_empty());

    // Replacing the model means constructing a new engine (new conversation
    // state); it must not inherit the old KV/history.
    let fx2 = fixture();
    let engine2 = engine_with(&fx2, &INLINE, 64, 2, u64::MAX);
    assert_eq!(engine2.stats().context_used, 0);
    assert!(engine2.history_tokens().is_empty());
    assert_eq!(engine2.stats().generated_tokens, 0);
    let mut engine2 = engine2;
    engine2.start("hello", 0).unwrap();
    drive_to_done(&mut engine2);
    assert_eq!(engine2.history_tokens().len(), 3);
}

#[test]
fn template_override_hook_replaces_metadata_default() {
    let fx = fixture();
    let backends = backends();
    let engine = CoreEngine::new(
        fx.model,
        new_tokenizer(),
        &backends,
        0,
        &INLINE,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 128,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        None,
        2,
        TestClock::new(),
    )
    .unwrap();
    assert_eq!(engine.chat_template(), "raw");
    let mut engine = engine.with_template_override(Some(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}",
    ));
    assert_eq!(engine.chat_template(), "chatml");
    // The overridden template is actually used to format turns.
    engine.start("hello", 0).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().generated_tokens == 2);
    // Default metadata Zephyr detection (real TinyLlama shape) is unchanged.
    let fx2 = fixture();
    let zephyr = CoreEngine::new(
        fx2.model,
        new_tokenizer(),
        &backends,
        0,
        &INLINE,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 128,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        Some("{{ '<|user|>\n' + c + eos }} {{ '<|assistant|>' }}"),
        2,
        TestClock::new(),
    )
    .unwrap();
    assert_eq!(zephyr.chat_template(), "zephyr");
}

/// A Stop that lands between two layers of a reply must leave the same
/// conversation as a Stop between two tokens, although the session rolled the
/// turn back and prefills it again with the next one.
#[test]
fn stop_between_layers_keeps_the_partial_reply() {
    let fx = fixture();
    let run = |mid_token: bool| {
        let mut engine = engine_with(&fx, &INLINE, 128, 8, u64::MAX);
        engine.start("hello", 0).unwrap();
        while engine.stats().generated_tokens < 2 {
            let _ = engine.step(1);
        }
        if mid_token {
            let mut asked = 0;
            let step = engine.step_interruptible(2, &mut || {
                asked += 1;
                true
            });
            assert_eq!((step, asked), (EngineStep::Progress, 1));
        }
        engine.cancel();
        assert_eq!(
            engine.last_cancel_outcome(),
            Some(CancelOutcome::CommittedPartial {
                assistant_tokens: 2
            })
        );
        assert_eq!(engine.step(3), EngineStep::Idle);
        engine.start("hello", 4).unwrap();
        drive_to_done(&mut engine);
        (
            engine.history_tokens().to_vec(),
            engine.stats().context_used,
        )
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn stop_between_layers_of_a_prompt_drops_the_turn() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &INLINE, 128, 4, u64::MAX);
    engine.start("hello", 0).unwrap();
    assert_eq!(
        engine.step_interruptible(1, &mut || true),
        EngineStep::Progress
    );
    // Without a cancel from the caller, the next step reports it.
    assert_eq!(
        engine.step(2),
        EngineStep::Error(tui::engine::EngineError::Cancelled)
    );
    assert_eq!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::RolledBack)
    );
    assert_eq!(engine.stats().context_used, 0);
    engine.start("hello", 3).unwrap();
    drive_to_done(&mut engine);
    assert!(engine.stats().context_used > 0);
}

#[test]
fn stopping_a_slow_model_decodes_nothing_and_repeats_only_the_end() {
    let fx = fixture();
    let run = |slow: bool| {
        let backends = backends();
        let mut engine = CoreEngine::new(
            fx.model,
            new_tokenizer(),
            &backends,
            0,
            &INLINE,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: 128,
                max_bytes: u64::MAX,
            },
            SamplerConfig::GREEDY,
            None,
            8,
            if slow {
                TestClock::slow()
            } else {
                TestClock::new()
            },
        )
        .unwrap();
        engine.start("hello", 0).unwrap();
        while engine.stats().generated_tokens < 3 {
            let _ = engine.step(1);
        }
        let before = engine.stats().context_used;
        engine.cancel();
        assert_eq!(
            engine.last_cancel_outcome(),
            Some(CancelOutcome::CommittedPartial {
                assistant_tokens: 3
            })
        );
        let after = engine.stats().context_used;
        engine.start("hello", 4).unwrap();
        drive_to_done(&mut engine);
        (before, after, engine.history_tokens().to_vec())
    };
    let (before, after, slow) = run(true);
    // Nothing went through the model for the Stop, and nothing was lost.
    assert_eq!(after, before);
    let (before, after, fast) = run(false);
    assert!(after > before);
    assert_eq!(slow, fast);
}

#[test]
fn a_slow_models_prompt_steps_are_bounded_by_time_and_scaled_by_the_clock() {
    let fx = fixture();
    let long = "hello ".repeat(2 * PREFILL_CHUNK_TOKENS + 6);
    let backends = backends();
    // Each step is measured as `step_ns`; returns the tokens of the second.
    let run = |step_ns: u64, mhz: [u32; 2]| {
        let mut engine = CoreEngine::new(
            fx.model,
            new_tokenizer(),
            &backends,
            0,
            &INLINE,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: 128,
                max_bytes: u64::MAX,
            },
            SamplerConfig::GREEDY,
            None,
            4,
            TestClock(Cell::new(1_000_000), step_ns),
        )
        .unwrap();
        engine.set_clock_mhz(mhz[0]);
        engine.start(&long, 0).unwrap();
        let (read, total) = engine.prompt_progress().expect("a long prompt");
        assert_eq!(read, 0);
        assert_eq!(engine.step(1), EngineStep::Progress);
        let first = engine.stats().context_used;
        assert_eq!(engine.prompt_progress(), Some((first, total)));
        engine.set_clock_mhz(mhz[1]);
        assert_eq!(engine.step(2), EngineStep::Progress);
        let second = engine.stats().context_used - first;
        drive_to_done(&mut engine);
        (first, second, engine.history_tokens().to_vec())
    };
    let full = PREFILL_CHUNK_TOKENS;
    // 32 tokens in 25 us: a fast model keeps full steps.
    let (first, second, fast) = run(25_000, [0, 0]);
    assert_eq!((first, second), (full, full));
    // 300 ms a token: eight, the floor, though that is past a second.
    let (first, second, slow) = run(300_000_000 * full as u64, [0, 0]);
    assert_eq!((first, second), (full, 8));
    assert_eq!(slow, fast);
    // 100 ms a token at 1000 MHz is 50 ms at 2000, and 400 ms at 250.
    let step = 100_000_000 * full as u64;
    assert_eq!(run(step, [1000, 1000]).1, 8);
    assert_eq!(run(step, [1000, 2000]).1, 16);
    assert_eq!(run(step, [1000, 250]).1, 8);
}

#[test]
fn a_one_token_last_step_is_not_taken_as_a_measurement() {
    let fx = fixture();
    // Every step costs half a second however many tokens it has: 16 ms each
    // over 32 tokens, but half a second for a single one.
    let mut engine = CoreEngine::new(
        fx.model,
        new_tokenizer(),
        &backends(),
        0,
        &INLINE,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 128,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        None,
        4,
        TestClock(Cell::new(1_000_000), 500_000_000),
    )
    .unwrap();
    // A prompt that is one token longer than a full step.
    let prompt = (1..2 * PREFILL_CHUNK_TOKENS)
        .map(|n| "hello ".repeat(n))
        .find(|prompt| {
            let mut probe = engine_with(&fx, &INLINE, 128, 4, u64::MAX);
            probe.start(prompt, 0).is_ok() && probe.step(1) == EngineStep::Progress && {
                let _ = probe.step(2);
                probe.stats().context_used == PREFILL_CHUNK_TOKENS + 1
                    && probe.stats().generated_tokens == 1
            }
        })
        .expect("a prompt of 33 tokens");
    engine.start(&prompt, 0).unwrap();
    drive_to_done(&mut engine);
    let before = engine.stats().context_used;
    engine.start(&prompt, 3).unwrap();
    assert_eq!(engine.step(4), EngineStep::Progress);
    assert_eq!(engine.stats().context_used - before, PREFILL_CHUNK_TOKENS);
}

/// The same comparison on real models (`BMLLM_CHUNK_MODELS`, `:`-separated),
/// which covers recurrent ones whose session cannot simply rewind.
#[test]
fn stop_between_layers_keeps_the_partial_reply_on_real_models() {
    let Ok(paths) = std::env::var("BMLLM_CHUNK_MODELS") else {
        eprintln!("SKIPPED: BMLLM_CHUNK_MODELS is not set");
        return;
    };
    for path in paths.split(':').filter(|p| !p.is_empty()) {
        let bytes: &'static [u8] = Box::leak(std::fs::read(path).unwrap().into_boxed_slice());
        let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
        let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
        let template = match gguf.get("tokenizer.chat_template") {
            Some(model_format::MetaValue::Str(s)) => Some(s),
            _ => None,
        };
        let run = |mid_token: bool, slow: bool| {
            static NEON: Aarch64 = Aarch64::new(CpuFeatures {
                neon: true,
                fp16: true,
                dotprod: true,
                i8mm: false,
                sve: false,
            });
            let backends: [&'static dyn Backend; 1] = [&NEON];
            let mut engine = CoreEngine::new(
                model,
                Tokenizer::from_gguf(&gguf).unwrap(),
                &backends,
                0,
                &INLINE,
                SessionOptions {
                    kv_type: inference_core::KvType::F32,
                    context_len: 128.min(model.config.max_seq_len),
                    max_bytes: u64::MAX,
                },
                SamplerConfig::GREEDY,
                template,
                6,
                if slow {
                    TestClock::slow()
                } else {
                    TestClock::new()
                },
            )
            .unwrap();
            engine.start("Name three colours.", 0).unwrap();
            while engine.stats().generated_tokens < 3 {
                assert!(!matches!(
                    engine.step(1),
                    EngineStep::Error(_) | EngineStep::Done
                ));
            }
            if mid_token {
                // Stop part-way through the layers.
                let mut layers = 0;
                let step = engine.step_interruptible(2, &mut || {
                    layers += 1;
                    layers > 2
                });
                assert_eq!(step, EngineStep::Progress);
            }
            engine.cancel();
            engine.start("And two more.", 3).unwrap();
            let mut text = String::new();
            loop {
                match engine.step(4) {
                    EngineStep::Done => break,
                    EngineStep::Token(piece) => text.push_str(&piece),
                    EngineStep::Progress => {}
                    other => panic!("unexpected {other:?}"),
                }
            }
            (engine.history_tokens().to_vec(), text)
        };
        let reference = run(false, false);
        for (mid_token, slow) in [(true, false), (false, true), (true, true)] {
            assert_eq!(run(mid_token, slow), reference, "{path} {mid_token} {slow}");
        }
        eprintln!("OK {path}");
    }
}

// ------------------------------------------------ Phase 27: validation

use tui::engine::StepSignal;

/// Steps until the turn ends one way or another.
fn drive(engine: &mut CoreEngine<TestClock>) -> Result<(), EngineError> {
    for now in 0..10_000 {
        match engine.step(now) {
            EngineStep::Done | EngineStep::Idle => return Ok(()),
            EngineStep::Error(e) => return Err(e),
            EngineStep::Progress | EngineStep::Token(_) => {}
        }
    }
    panic!("generation did not finish");
}

#[test]
fn a_context_of_2048_fills_to_the_end_and_a_new_conversation_works() {
    let fx = fixture_with_context(2048);
    let mut engine = engine_with(&fx, &POOL4, 2048, 256, u64::MAX);
    let prompt = "hello ".repeat(20);
    let mut turns = 0;
    let end = loop {
        turns += 1;
        assert!(turns < 2048, "the context never filled");
        let started = engine.start(&prompt, 0).and_then(|()| drive(&mut engine));
        assert!(engine.stats().context_used <= 2048);
        if let Err(e) = started {
            break e;
        }
    };
    assert_eq!(end, EngineError::ContextExhausted);
    assert!(engine.history_tokens().len() <= 2048);
    assert!(engine.stats().context_used > 2048 - 300);
    // Refused again the same way, without a panic.
    let again = engine.start(&prompt, 0).and_then(|()| drive(&mut engine));
    assert_eq!(again, Err(EngineError::ContextExhausted));
    engine.reset();
    assert_eq!(engine.stats().context_used, 0);
    engine.start(&prompt, 0).unwrap();
    assert_eq!(drive(&mut engine), Ok(()));
    assert!(engine.stats().context_used > 0);
}

/// The tokens a session of its own gives for `history` then `prompt`.
fn fresh_reply(fx: &Fixture, prompt: &str, max_new: usize) -> Vec<u32> {
    let mut engine = engine_with(fx, &POOL4, 128, max_new, u64::MAX);
    engine.start(prompt, 0).unwrap();
    drive(&mut engine).unwrap();
    engine.history_tokens().to_vec()
}

#[test]
fn a_prompt_after_a_cancel_gives_the_tokens_of_a_fresh_session() {
    let fx = fixture();
    let long = "hello ".repeat(60);
    let want = fresh_reply(&fx, "hello", 6);
    assert!(!want.is_empty());

    // During the prompt, at the first chance and after a whole chunk.
    for steps_first in [0, 1] {
        let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
        engine.start(&long, 0).unwrap();
        for now in 0..steps_first {
            engine.step(now);
        }
        assert!(engine.prompt_progress().is_some(), "still in the prompt");
        engine.step_signalled(9, &mut || StepSignal::Stop);
        assert_eq!(
            engine.step(10),
            EngineStep::Error(EngineError::Cancelled),
            "after {steps_first} steps"
        );
        engine.start("hello", 0).unwrap();
        drive(&mut engine).unwrap();
        assert_eq!(engine.history_tokens(), want, "after {steps_first} steps");
    }

    // Before the first token (the step that would give it), and during a
    // later one: the reply so far is
    // kept, so a new conversation is what has to match a fresh session.
    for tokens_first in [0, 2] {
        let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
        engine.start("hello", 0).unwrap();
        let mut now = 0;
        while engine.stats().generated_tokens < tokens_first {
            now += 1;
            engine.step(now);
        }
        engine.step_signalled(now + 1, &mut || StepSignal::Stop);
        engine.cancel();
        engine.reset();
        engine.start("hello", 0).unwrap();
        drive(&mut engine).unwrap();
        assert_eq!(engine.history_tokens(), want, "after {tokens_first} tokens");
    }
}

/// A chat continued from its saved tokens gives what it would have given
/// without the pause.
#[test]
fn a_restored_chat_replies_like_an_uninterrupted_one() {
    let fx = fixture();
    let mut straight = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    let long = "hello ".repeat(40);
    straight.start(&long, 0).unwrap();
    drive(&mut straight).unwrap();
    // The second reply is stopped, which can leave its end to be read later.
    straight.start("hello hello", 0).unwrap();
    while straight.stats().generated_tokens < 2 {
        straight.step(1);
    }
    straight.step_signalled(2, &mut || StepSignal::Stop);
    straight.cancel();
    let saved = straight.chat_tokens().unwrap();
    assert!(!saved.generated.is_empty() && saved.template.is_empty());
    straight.start("hello", 0).unwrap();
    drive(&mut straight).unwrap();
    let want = straight.history_tokens().to_vec();
    assert!(want.starts_with(&saved.generated));

    let mut other = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    other.start("something else", 0).unwrap();
    drive(&mut other).unwrap();
    other.restore_chat(&saved).unwrap();
    assert_eq!(other.stats().context_used, 0, "read only with a prompt");
    assert_eq!(other.chat_tokens().as_ref(), Some(&saved));
    // Stopped while it reads the old turns: nothing is lost.
    other.start("hello", 0).unwrap();
    assert!(other.prompt_progress().unwrap().1 > saved.generated.len());
    other.step(1);
    other.cancel();
    assert_eq!(other.chat_tokens().as_ref(), Some(&saved));
    other.start("hello", 0).unwrap();
    other.step_signalled(2, &mut || StepSignal::Stop);
    other.cancel();
    assert_eq!(other.chat_tokens().as_ref(), Some(&saved));
    other.start("hello", 0).unwrap();
    drive(&mut other).unwrap();
    assert_eq!(other.history_tokens(), want);
}

/// Leaves the open chat as the app does.
fn leave(engine: &mut CoreEngine<TestClock>) -> ChatTokens {
    let saved = engine.chat_tokens().unwrap();
    engine.park_chat();
    engine.reset();
    saved
}

fn reply(engine: &mut CoreEngine<TestClock>, prompt: &str) {
    engine.start(prompt, 0).unwrap();
    drive(engine).unwrap();
}

/// Going back to a chat reads none of it again and changes no token.
#[test]
fn a_parked_chat_goes_on_as_if_it_was_never_left() {
    let fx = fixture();
    let mut straight = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    reply(&mut straight, "hello hello");
    reply(&mut straight, "hello");
    let want = straight.history_tokens().to_vec();

    let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    reply(&mut engine, "hello hello");
    let plain = engine.stats().engine_memory_bytes.unwrap();
    let first = leave(&mut engine);
    assert!(engine.stats().engine_memory_bytes.unwrap() > plain);
    assert_eq!(engine.stats().context_used, 0);
    reply(&mut engine, "something else");
    let second = leave(&mut engine);
    engine.restore_chat(&first).unwrap();
    assert_eq!(engine.stats().context_used, first.generated.len());
    assert_eq!(engine.chat_tokens().as_ref(), Some(&first));
    // A stopped prompt leaves it where it was.
    engine.start("hello", 0).unwrap();
    engine.step_signalled(2, &mut || StepSignal::Stop);
    engine.cancel();
    assert_eq!(engine.chat_tokens().as_ref(), Some(&first));
    assert_eq!(engine.stats().context_used, first.generated.len());
    reply(&mut engine, "hello");
    assert_eq!(engine.history_tokens(), want);
    // The other one is there too.
    leave(&mut engine);
    engine.restore_chat(&second).unwrap();
    assert_eq!(engine.stats().context_used, second.generated.len());
}

/// A chat never gets the state of one that is not its own beginning.
#[test]
fn a_parked_chat_is_not_given_to_another() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    reply(&mut engine, "hello hello");
    let saved = leave(&mut engine);
    let mut last_differs = saved.clone();
    *last_differs.generated.last_mut().unwrap() ^= 1;
    let mut shorter = saved.clone();
    shorter.generated.pop();
    for other in [&last_differs, &shorter] {
        engine.restore_chat(other).unwrap();
        assert_eq!(engine.stats().context_used, 0);
    }
    // One that goes on from it does.
    let mut longer = saved.clone();
    longer.generated.push(0);
    engine.restore_chat(&longer).unwrap();
    assert_eq!(engine.stats().context_used, saved.generated.len());
    assert_eq!(engine.chat_tokens().as_ref(), Some(&longer));
}

#[test]
fn parked_chats_are_few_and_go_when_told() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    let plain = engine.stats().engine_memory_bytes;
    let mut chats = Vec::new();
    for prompt in ["a", "hello a", "a hello a"] {
        reply(&mut engine, prompt);
        chats.push(leave(&mut engine));
    }
    // The oldest was dropped.
    let held = chats.iter().map(|chat| {
        engine.restore_chat(chat).unwrap();
        engine.stats().context_used
    });
    let held: Vec<usize> = held.collect();
    let all: Vec<usize> = chats.iter().map(|chat| chat.generated.len()).collect();
    assert_eq!(held, [0, all[1], all[2]]);

    // The three ways to drop them; clearing a chat keeps none.
    for way in 0..4 {
        engine.reset();
        reply(&mut engine, "hello");
        let chat = engine.chat_tokens().unwrap();
        if way < 3 {
            engine.park_chat();
        }
        engine.reset();
        match way {
            0 => engine.forget_chats(),
            1 => {
                engine.lend_memory(true);
                engine.lend_memory(false);
            }
            2 => {
                let mut config = engine.config().unwrap();
                config.context_len = 96;
                engine.reconfigure(&config).unwrap();
                config.context_len = 128;
                engine.reconfigure(&config).unwrap();
            }
            _ => {}
        }
        assert_eq!(engine.stats().engine_memory_bytes, plain, "way {way}");
        engine.restore_chat(&chat).unwrap();
        assert_eq!(engine.stats().context_used, 0, "way {way}");
    }

    // Not where memory is short.
    let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX).with_largest_free_block_fn(|| 10);
    reply(&mut engine, "hello");
    let chat = leave(&mut engine);
    engine.restore_chat(&chat).unwrap();
    assert_eq!(engine.stats().context_used, 0);
}

#[test]
fn a_chat_that_does_not_fit_or_is_not_the_models_is_refused_unchanged() {
    let fx = fixture();
    let mut engine = engine_with(&fx, &POOL4, 128, 6, u64::MAX);
    engine.start("hello", 0).unwrap();
    let chat = |generated, template| ChatTokens {
        generated,
        template,
    };
    assert_eq!(
        engine.restore_chat(&chat(vec![1], vec![])),
        Err(EngineError::Busy)
    );
    drive(&mut engine).unwrap();
    let before = engine.chat_tokens();
    assert_eq!(
        engine.restore_chat(&chat(vec![1; 128], vec![])),
        Err(EngineError::ContextExhausted)
    );
    for foreign in [chat(vec![1, u32::MAX], vec![]), chat(vec![1], vec![1])] {
        assert!(matches!(
            engine.restore_chat(&foreign),
            Err(EngineError::StartFailed(_))
        ));
    }
    assert_eq!(engine.chat_tokens(), before);
}

/// Touch mode: the app over the real engine, its context filled to the end.
#[test]
fn the_app_fills_a_context_of_2048_says_so_and_starts_again() {
    use tui::app::{App, AppConfig};
    use tui::input::UiAction;

    let fx = fixture_with_context(2048);
    let engine = engine_with(&fx, &POOL4, 2048, 256, u64::MAX);
    let info = platform_api::PlatformInfo {
        device: "test-host",
        boot_env: platform_api::BootEnvironment::MacosHosted,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: None,
    };
    let mut app = App::new(AppConfig::new(
        info,
        Box::new(engine),
        Box::new(tui::engine::NullBenchRunner),
    ));
    let mut now = 1_000_000_000;
    let mut send = |app: &mut App, text: &str| {
        for ch in text.chars() {
            app.on_action(UiAction::Insert(ch));
        }
        app.on_action(UiAction::Submit);
        for _ in 0..600 {
            now += 1_000_000;
            app.tick(now);
            if !app.is_generating() {
                return;
            }
        }
        panic!("the reply did not end");
    };
    app.navigate(tui::app::Screen::Chat);
    let said = |app: &App, what: &str| app.debug_chat_lines().any(|l| l.contains(what));
    let prompt = "hello ".repeat(20);
    let mut turns = 0;
    while !said(&app, "context is full") {
        turns += 1;
        assert!(turns < 200, "no message after {turns} turns");
        send(&mut app, &prompt);
        assert!(app.stats().context_used <= 2048);
    }
    assert!(said(&app, "/new starts a new chat"));
    send(&mut app, "/new");
    assert!(!said(&app, "context is full"));
    assert_eq!(app.stats().context_used, 0);
    send(&mut app, &prompt);
    assert!(app.stats().context_used > 0);
    assert!(!said(&app, "error"));
}

// ------------------------------------------------ Phase 27: a lost backend

/// The scalar backend, saying its results are lost while `LOST` is set.
struct Losing;
static LOSING: Losing = Losing;
static LOST: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

impl Backend for Losing {
    fn name(&self) -> &'static str {
        "losing"
    }
    fn lost(&self) -> bool {
        LOST.load(core::sync::atomic::Ordering::Relaxed)
    }
    fn matvec(
        &self,
        w: &compute::WeightMatrix<'_>,
        x: &compute::Activation<'_>,
        rows: core::ops::Range<usize>,
        out: &mut [f32],
    ) {
        SCALAR.matvec(w, x, rows, out)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        SCALAR.quantize_row_q8_0(x, out)
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        SCALAR.quantize_row_q8_k(x, out)
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        SCALAR.rmsnorm(out, x, weight, eps)
    }
    fn softmax(&self, x: &mut [f32]) {
        SCALAR.softmax(x)
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        SCALAR.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        SCALAR.axpy(a, x, y)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        SCALAR.silu_mul(gate, up)
    }
}

#[test]
fn a_step_that_loses_the_backend_ends_the_turn_and_the_next_one_works() {
    use core::sync::atomic::Ordering;
    let fx = fixture();
    let engine = || {
        CoreEngine::new(
            fx.model,
            new_tokenizer(),
            &[&LOSING as &'static dyn Backend],
            0,
            &POOL4,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: 128,
                max_bytes: u64::MAX,
            },
            SamplerConfig::GREEDY,
            None,
            6,
            TestClock::new(),
        )
        .unwrap()
    };
    let want = {
        let mut fresh = engine();
        fresh.start("hello", 0).unwrap();
        drive(&mut fresh).unwrap();
        fresh.history_tokens().to_vec()
    };
    // In the prompt, and in a later token.
    for good_steps in [0, 2] {
        let mut engine = engine();
        engine.start("hello", 0).unwrap();
        for now in 0..good_steps {
            engine.step(now);
        }
        LOST.store(true, Ordering::Relaxed);
        let failed = drive(&mut engine);
        LOST.store(false, Ordering::Relaxed);
        assert!(
            matches!(failed, Err(EngineError::StepFailed(_))),
            "after {good_steps} steps: {failed:?}"
        );
        assert_eq!(engine.step(9), EngineStep::Idle);
        // Nothing of the failed turn was kept.
        engine.start("hello", 0).unwrap();
        drive(&mut engine).unwrap();
        assert_eq!(engine.history_tokens(), want, "after {good_steps} steps");
    }
}

#[test]
fn another_programs_chat_and_why_a_reply_ends() {
    let fx = fixture_with_context(512);
    let refused = Err(EngineError::StartFailed(NO_SUCH_TURN));
    // A model without a template takes a message, and no turns.
    let mut raw = engine_with(&fx, &INLINE, 64, 4, u64::MAX);
    assert_eq!(raw.start_messages(Some("s"), &[], "hi", 0), refused);
    assert_eq!(raw.start_messages(None, &[("a", "b")], "hi", 0), refused);
    assert_eq!(raw.prompt_tokens(), None);
    raw.start_messages(None, &[], "hi", 0).unwrap();
    assert_eq!(raw.finish_reason(), None);
    drive_to_done(&mut raw);
    assert_eq!(raw.finish_reason(), Some(FinishReason::Length));
    // Only an empty conversation can be begun.
    assert_eq!(
        raw.start_messages(None, &[], "hi", 0),
        Err(EngineError::Busy)
    );
    assert_eq!(raw.start_raw("hi", 0), Err(EngineError::Busy));
    raw.reset();
    assert_eq!(raw.finish_reason(), None);

    let mut chat =
        engine_with(&fx, &INLINE, 256, 4, u64::MAX).with_template_override(Some("<|im_start|>"));
    let bytes = |text: &str| text.len();
    chat.start_raw("hi", 0).unwrap();
    drive_to_done(&mut chat);
    let plain = chat.prompt_tokens().unwrap();
    chat.reset();
    chat.start_messages(Some("s"), &[("a", "b")], "hi", 0)
        .unwrap();
    drive_to_done(&mut chat);
    let whole = chat.prompt_tokens().unwrap();
    // No markers for plain text; a system turn and an exchange otherwise.
    assert!(plain <= bytes("hi") + 1, "{plain}");
    assert!(
        whole > plain + bytes("system\nuser\nassistant\n"),
        "{whole}"
    );
    chat.reset();
    assert_eq!(
        chat.start_messages(None, &[], &"long ".repeat(80), 0),
        Err(EngineError::ContextExhausted)
    );
    chat.start_messages(None, &[], "hi", 0).unwrap();
    chat.cancel();
    assert_eq!(chat.finish_reason(), None);
}
