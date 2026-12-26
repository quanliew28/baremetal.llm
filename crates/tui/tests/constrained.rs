//! Turns held to a form, on the tiny synthetic model.

mod common;

use inference_core::constraint::ByteConstraint;
use inference_core::conversation::{NO_ALLOWED_TOKEN, REPEATING_REPLY};
use inference_core::sampler::SamplerConfig;
use inference_core::{KvType, Model, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{Clock, InlinePool};
use tokenizer::Tokenizer;
use tui::engine::{
    CancelOutcome, CoreEngine, Engine, EngineError, EngineStep, FinishReason, NO_SUCH_TURN,
};

struct Still;
impl Clock for Still {
    fn now_ns(&self) -> u64 {
        0
    }
}

const CONTEXT: usize = 2048;

fn engine(config: SamplerConfig) -> CoreEngine<Still> {
    let bytes: &'static [u8] = common::tiny::tiny_gguf_varied(CONTEXT as u32).leak();
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    CoreEngine::new(
        model,
        Tokenizer::from_gguf(&gguf).unwrap(),
        &[&backend_scalar::Scalar],
        0,
        &InlinePool,
        SessionOptions {
            kv_type: KvType::F32,
            context_len: CONTEXT,
            max_bytes: 64 << 20,
        },
        config,
        None,
        40,
        Still,
    )
    .unwrap()
}

fn drawn(seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature: 2.0,
        top_k: 0,
        top_p: 1.0,
        seed,
    }
}

/// One of the words, and nothing else.
struct Choice {
    words: &'static [&'static str],
    said: Vec<u8>,
}

impl Choice {
    fn new(words: &'static [&'static str]) -> Box<Self> {
        Box::new(Self {
            words,
            said: Vec::new(),
        })
    }
}

impl ByteConstraint for Choice {
    fn allows(&self, bytes: &[u8]) -> bool {
        let mut next = self.said.clone();
        next.extend_from_slice(bytes);
        self.words.iter().any(|w| w.as_bytes().starts_with(&next))
    }
    fn accept(&mut self, bytes: &[u8]) {
        self.said.extend_from_slice(bytes);
    }
    fn may_end(&self) -> bool {
        self.words.iter().any(|w| w.as_bytes() == self.said)
    }
    fn must_end(&self) -> bool {
        self.may_end()
            && !self
                .words
                .iter()
                .any(|w| w.len() > self.said.len() && w.as_bytes().starts_with(&self.said))
    }
}

/// Bytes of one set, without end unless `ends_at` bytes are there.
struct Only {
    set: &'static [u8],
    len: usize,
    ends_at: Option<usize>,
}

impl Only {
    fn new(set: &'static [u8], ends_at: Option<usize>) -> Box<Self> {
        Box::new(Self {
            set,
            len: 0,
            ends_at,
        })
    }
}

impl ByteConstraint for Only {
    fn allows(&self, bytes: &[u8]) -> bool {
        bytes.iter().all(|b| self.set.contains(b))
            && self.ends_at.is_none_or(|n| self.len + bytes.len() <= n)
    }
    fn accept(&mut self, bytes: &[u8]) {
        self.len += bytes.len();
    }
    fn may_end(&self) -> bool {
        self.ends_at == Some(self.len)
    }
    fn must_end(&self) -> bool {
        self.may_end()
    }
}

fn finish(engine: &mut dyn Engine) -> (String, Result<FinishReason, EngineError>) {
    let mut text = String::new();
    for _ in 0..4000 {
        match engine.step(0) {
            EngineStep::Token(t) => text.push_str(&t),
            EngineStep::Done => return (text, Ok(engine.finish_reason().unwrap())),
            EngineStep::Error(e) => return (text, Err(e)),
            EngineStep::Progress => {}
            EngineStep::Idle => panic!("idle"),
        }
    }
    panic!("no end");
}

fn ask(engine: &mut dyn Engine, constraint: Box<dyn ByteConstraint>) -> (String, FinishReason) {
    assert!(engine.constrain(Some(constraint)));
    engine.start("hello", 0).unwrap();
    let (text, end) = finish(engine);
    (text, end.unwrap())
}

#[test]
fn constrained_replies_are_allowed_text() {
    const WORDS: &[&str] = &["yes", "no", "maybe not"];
    const JSON: &[&str] = &["{\"a\": 1}", "{\"b\": [true]}"];
    for seed in 0..12 {
        let config = if seed == 0 {
            SamplerConfig::GREEDY
        } else {
            drawn(seed)
        };
        let mut engine = engine(config);
        for words in [WORDS, JSON] {
            let (text, end) = ask(&mut engine, Choice::new(words));
            assert!(words.contains(&text.as_str()), "{seed}: {text:?}");
            assert_eq!(end, FinishReason::Stop);
        }
        let (text, end) = ask(&mut engine, Only::new(b"0123456789", Some(9)));
        assert_eq!(text.len(), 9, "{seed}: {text:?}");
        assert!(text.bytes().all(|b| b.is_ascii_digit()), "{text:?}");
        assert_eq!(end, FinishReason::Stop);
    }
}

#[test]
fn drawn_replies_differ_between_seeds() {
    let replies: std::collections::BTreeSet<String> = (1..12)
        .map(|seed| {
            let mut engine = engine(drawn(seed));
            ask(&mut engine, Only::new(b"0123456789", Some(12))).0
        })
        .collect();
    assert!(replies.len() > 3, "{replies:?}");
}

/// Everything is allowed, and the end too.
struct Anything;
impl ByteConstraint for Anything {
    fn allows(&self, _: &[u8]) -> bool {
        true
    }
    fn accept(&mut self, _: &[u8]) {}
    fn may_end(&self) -> bool {
        true
    }
    fn must_end(&self) -> bool {
        false
    }
}

#[test]
fn without_a_constraint_the_tokens_are_the_same() {
    for config in [SamplerConfig::GREEDY, drawn(7)] {
        let run = |prepare: &dyn Fn(&mut CoreEngine<Still>)| {
            let mut engine = engine(config);
            let mut replies = Vec::new();
            for prompt in ["hello", "a he", "hel"] {
                prepare(&mut engine);
                engine.start(prompt, 0).unwrap();
                replies.push(finish(&mut engine));
            }
            (replies, engine.chat_tokens())
        };
        let plain = run(&|_| {});
        let taken_back = run(&|e| {
            e.constrain(Some(Choice::new(&["no"])));
            e.constrain(None);
            e.limit_reply(Some(3));
            e.limit_reply(None);
        });
        assert_eq!(plain, taken_back);
    }
    // A constraint is gone after its turn: the next turn is free again.
    let mut held = engine(SamplerConfig::GREEDY);
    let mut plain = engine(SamplerConfig::GREEDY);
    let (first, _) = ask(&mut held, Box::new(Anything));
    plain.start("hello", 0).unwrap();
    assert_eq!(finish(&mut plain).0, first, "a free form changes nothing");
    for e in [&mut held, &mut plain] {
        e.start("he", 0).unwrap();
    }
    assert_eq!(finish(&mut held), finish(&mut plain));
    assert_eq!(held.chat_tokens(), plain.chat_tokens());
}

#[test]
fn nothing_allowed_fails_and_the_chat_goes_on() {
    let mut engine = engine(SamplerConfig::GREEDY);
    engine.start("hello", 0).unwrap();
    finish(&mut engine).1.unwrap();
    let before = engine.chat_tokens();
    let used = engine.stats().context_used;
    let room = engine.context_room();

    engine.constrain(Some(Only::new(b"", None)));
    engine.start("hel", 0).unwrap();
    let (text, end) = finish(&mut engine);
    assert_eq!(text, "");
    assert_eq!(end, Err(EngineError::StepFailed(NO_ALLOWED_TOKEN)));
    assert_eq!(engine.chat_tokens(), before);
    assert_eq!(engine.stats().context_used, used);
    assert_eq!(engine.context_room(), room);

    let (text, _) = ask(&mut engine, Choice::new(&["yes"]));
    assert_eq!(text, "yes");
    assert!(engine.context_room() < room);
}

#[test]
fn a_reply_that_repeats_itself_ends() {
    for set in [&b" "[..], b"-"] {
        let mut engine = engine(SamplerConfig::GREEDY);
        engine.limit_reply(Some(1500));
        engine.constrain(Some(Only::new(set, None)));
        engine.start("hello", 0).unwrap();
        let (text, end) = finish(&mut engine);
        assert_eq!(end, Err(EngineError::StepFailed(REPEATING_REPLY)));
        assert!((1000..1100).contains(&text.len()), "{}", text.len());
        assert_eq!(engine.stats().context_used, 0);
    }
}

#[test]
fn the_end_comes_only_where_it_may() {
    // Never allowed to end: the reply limit cuts it.
    let mut engine = engine(drawn(3));
    let (text, end) = ask(&mut engine, Only::new(b"0123456789", None));
    assert_eq!((text.len(), end), (40, FinishReason::Length));
    // Complete from the start: an end token at once.
    let (text, end) = ask(&mut engine, Choice::new(&[""]));
    assert_eq!((text.as_str(), end), ("", FinishReason::Stop));
}

#[test]
fn a_reply_limit_is_for_one_turn() {
    let mut engine = engine(drawn(3));
    engine.limit_reply(Some(5));
    let (text, end) = ask(&mut engine, Only::new(b"0123456789", None));
    assert_eq!((text.len(), end), (5, FinishReason::Length));
    assert_eq!(engine.turn_limit(), Some(5));
    let (text, _) = ask(&mut engine, Only::new(b"0123456789", None));
    assert_eq!(text.len(), 40);
    // A start that fails uses it up too.
    engine.limit_reply(Some(5));
    assert_eq!(engine.start("", 0), Err(EngineError::EmptyInput));
    let (text, _) = ask(&mut engine, Only::new(b"0123456789", None));
    assert_eq!(text.len(), 40);
}

#[test]
fn cancel_in_the_middle_keeps_what_was_shown() {
    let mut engine = engine(drawn(5));
    engine.constrain(Some(Only::new(b"0123456789", None)));
    engine.start("hello", 0).unwrap();
    let mut text = String::new();
    while text.len() < 5 {
        if let EngineStep::Token(t) = engine.step(0) {
            text.push_str(&t);
        }
    }
    engine.cancel();
    assert_eq!(
        engine.last_cancel_outcome(),
        Some(CancelOutcome::CommittedPartial {
            assistant_tokens: 5
        })
    );
    // The next turn is not held.
    let mut plain = engine;
    plain.start("he", 0).unwrap();
    let (free, end) = finish(&mut plain);
    end.unwrap();
    assert!(!free.bytes().all(|b| b.is_ascii_digit()), "{free:?}");
}

#[test]
fn a_model_without_tool_turns_refuses_them() {
    let mut engine = engine(SamplerConfig::GREEDY);
    let refused = Err(EngineError::StartFailed(NO_SUCH_TURN));
    assert_eq!(engine.start_tool_result("x", 0), refused);
    assert_eq!(engine.start_plain("x", 0), refused);
}
