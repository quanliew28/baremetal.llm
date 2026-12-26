//! Questions about a drawn picture and spoken ones, through the engine: the same prompt and
//! the same greedy tokens as llama.cpp b12099 (`tools/lfm3/mtmd_oracle.cpp`,
//! which gives them with both of its attention kernels). HOST TESTED. Needs
//! the model files; skipped in debug builds.

use std::path::PathBuf;

use backend_aarch64::Aarch64;
use inference_core::sampler::SamplerConfig;
use inference_core::{repack_q4_0x4, KvType, Model, Q4x4Repacked, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{CpuFeatures, InlinePool};
use platform_hosted::HostClock;
use tokenizer::Tokenizer;
use tui::engine::{
    CoreEngine, Engine, EngineError, EngineStep, Media, MediaFile, Picture, ReconfigError,
    StepSignal,
};

/// Questions, and the whole reply but for the end of the turn.
const ASKED: [(&str, u32); 3] = [
    ("What colour is the circle? Answer with one word.", 15684),
    ("Which shape is on the right? Answer with one word.", 93744),
    ("How many shapes are there? Answer with one word.", 26),
];
/// "The capital of France is Paris."
const SENTENCE: &[u32] = &[597, 5205, 302, 3980, 355, 4741, 22];
/// Sounds, their rows, the text with them, and what the reply has in it. In
/// the first the reference leads by 0.33 only with " past" over "-past", which
/// is left out.
const HEARD: [(&str, usize, &str, &[&[u32]]); 2] = [
    (
        "platform.pcm",
        47,
        "Write down exactly what is said.",
        &[
            &[597, 8341, 310, 278, 24330, 6476, 462, 3810],
            &[10675, 487, 7501, 2258, 22],
        ],
    ),
    ("france.pcm", 21, "Answer what is said.", &[&[41176]]),
];
const PICTURE_ROWS: usize = 228;

struct File(Vec<u8>, Option<Q4x4Repacked>);
impl MediaFile for File {
    fn bytes(&self) -> &[u8] {
        &self.0
    }
    fn repacked(&self) -> Option<&Q4x4Repacked> {
        self.1.as_ref()
    }
}

fn read(name: &str) -> Option<Vec<u8>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/lfm3")
        .join(name);
    if cfg!(debug_assertions) || !path.exists() {
        assert!(
            std::env::var("BMLLM_REQUIRE_MODELS").is_err() || cfg!(debug_assertions),
            "missing {}",
            path.display()
        );
        println!("skipping LFM3 pictures");
        return None;
    }
    Some(std::fs::read(path).unwrap())
}

/// A red disc and a blue square.
fn drawing() -> Picture {
    let (width, height) = (600i32, 400i32);
    let pixel = |x: i32, y: i32| {
        if (x - 160).pow(2) + (y - 200).pow(2) < 110 * 110 {
            [210, 30, 30]
        } else if (360..540).contains(&x) && (110..290).contains(&y) {
            [30, 60, 200]
        } else {
            [245, 245, 240]
        }
    };
    Picture {
        width: width as usize,
        height: height as usize,
        rgb: (0..height)
            .flat_map(|y| (0..width).flat_map(move |x| pixel(x, y)))
            .collect(),
    }
}

fn run(engine: &mut dyn Engine) -> Result<usize, EngineError> {
    for steps in 1..2000 {
        match engine.step(0) {
            EngineStep::Done => return Ok(steps),
            EngineStep::Error(e) => return Err(e),
            _ => {}
        }
    }
    panic!("no end");
}

/// The samples of a WAV file.
fn samples(wav: &[u8]) -> Vec<i16> {
    let pairs = wav[44..].chunks_exact(2);
    pairs.map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
}

#[test]
fn a_picture_is_seen_as_by_the_reference() {
    see_hear_and_speak(KvType::F32);
}

/// The bare-metal default.
#[test]
fn the_same_with_16_bit_kv() {
    see_hear_and_speak(KvType::F16);
}

fn see_hear_and_speak(kv_type: KvType) {
    let (Some(bytes), Some(encoder)) = (
        read("LFM3-Omni-2B-Q4_0.gguf"),
        read("mmproj-LFM3-Omni-2B-Q4_0.gguf"),
    ) else {
        return;
    };
    let bytes: &'static [u8] = bytes.leak();
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    let backend: &'static Aarch64 = Box::leak(Box::new(Aarch64::new(CpuFeatures {
        neon: true,
        dotprod: true,
        ..Default::default()
    })));
    let options = SessionOptions {
        kv_type,
        context_len: 2048,
        max_bytes: 512 << 20,
    };
    let template = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => s,
        _ => panic!("no template"),
    };
    let engine_tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let mut engine = CoreEngine::new(
        model,
        Tokenizer::from_gguf(&gguf).unwrap(),
        &[backend],
        0,
        &InlinePool,
        options,
        SamplerConfig::GREEDY,
        Some(template),
        64,
        HostClock::new(),
    )
    .unwrap();
    let plain = "Tell me about the Moon in two short sentences.";
    engine.start(plain, 0).unwrap();
    run(&mut engine).unwrap();
    let alone = engine.chat_tokens().unwrap().generated;
    engine.reset();
    // No encoder yet: said so, and nothing has begun.
    assert_eq!(engine.sees(), Some(false));
    assert!(engine
        .start_with(Media::Picture(drawing()), ASKED[0].0, 0)
        .is_err());
    // A damaged one is refused.
    assert!(engine
        .give_media_file(Box::new(File(encoder[..5000].to_vec(), None)))
        .is_err());
    // As the kernel gives it.
    let mut encoder = encoder;
    let repacked = repack_q4_0x4(&mut [&mut encoder], &Limits::default(), &mut || true).unwrap();
    let file = File(encoder, Some(repacked));
    engine.give_media_file(Box::new(file)).unwrap();
    assert_eq!(engine.sees(), Some(true));

    // Stopped while the picture is looked at, then asked again.
    engine
        .start_with(Media::Picture(drawing()), ASKED[0].0, 0)
        .unwrap();
    let mut asked = 0;
    let _ = engine.step_signalled(0, &mut || {
        asked += 1;
        if asked < 4 {
            StepSignal::Go
        } else {
            StepSignal::Stop
        }
    });
    engine.cancel();
    assert_eq!(asked, 4);
    assert!(engine.chat_tokens().unwrap().generated.is_empty());

    let id = |text| engine_tokenizer.token_id(text).unwrap();
    let (image, end) = (id("<|image|>"), id("<|im_end|>"));
    for (question, reply) in ASKED {
        engine.reset();
        engine
            .start_with(Media::Picture(drawing()), question, 0)
            .unwrap();
        run(&mut engine).unwrap();
        let chat = engine.chat_tokens().unwrap();
        let rows = chat.generated.iter().filter(|&&t| t == image).count();
        assert_eq!(rows, PICTURE_ROWS);
        let answered = chat.generated.windows(2).any(|w| w == [reply, end]);
        assert!(answered, "{question} {:?}", &chat.generated[PICTURE_ROWS..]);
    }

    // A new chat has nothing of the picture.
    engine.reset();
    engine.start(plain, 0).unwrap();
    run(&mut engine).unwrap();
    assert_eq!(engine.chat_tokens().unwrap().generated, alone);
    engine.reset();
    engine
        .start_with(Media::Picture(drawing()), ASKED[2].0, 0)
        .unwrap();
    run(&mut engine).unwrap();

    // The next question is about the same picture, without sending it again.
    let before = engine.stats().context_used;
    engine.start(ASKED[0].0, 0).unwrap();
    run(&mut engine).unwrap();
    let chat = engine.chat_tokens().unwrap();
    assert!(chat.generated[before..].contains(&ASKED[0].1));
    // A saved chat cannot bring the picture back, and says so.
    assert!(engine.check_chat(&chat).is_err());
    // Nor can other settings, which run the chat again.
    let mut other = engine.config().unwrap();
    other.context_len = 1024;
    assert!(matches!(
        engine.reconfigure(&other),
        Err(ReconfigError::Invalid(_))
    ));

    for (sound, rows, text, reply) in HEARD {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data")
            .join(sound);
        // The clips are not in the public source: docs/provenance.md.
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let samples = bytes
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]));
        engine.reset();
        engine
            .start_with(Media::Sound(samples.collect()), text, 0)
            .unwrap();
        run(&mut engine).unwrap();
        let chat = engine.chat_tokens().unwrap();
        assert_eq!(chat.generated.iter().filter(|&&t| t == image).count(), rows);
        let has = |part: &&[u32]| chat.generated.windows(part.len()).any(|w| w == *part);
        // With 16-bit K/V the reply to "What is the capital of France?" is a
        // sentence instead of the one word: right as well.
        let sentence = kv_type == KvType::F16 && sound == "france.pcm" && has(&SENTENCE);
        assert!(
            sentence || reply.iter().all(has),
            "{sound} {:?}",
            &chat.generated[rows..]
        );
    }
    let long = Media::Sound(vec![0; 60 * 16_000 + 1]);
    engine.reset();
    assert!(engine.start_with(long, "What?", 0).is_err());
    assert!(engine.start_with(Media::Sound(vec![]), "What?", 0).is_err());

    // Said aloud, it is heard as it was written; the chat is as it was.
    let text = "The capital of France is Paris.";
    engine.start(text, 0).unwrap();
    assert_eq!(engine.speak(text), Err(EngineError::Busy));
    run(&mut engine).unwrap();
    let chat = engine.chat_tokens().unwrap().generated;
    engine
        .speak("**The capital** of `France` is Paris.")
        .unwrap();
    assert_eq!(engine.start(text, 0), Err(EngineError::Busy));
    engine.step(0);
    engine.cancel();
    assert!(engine.spoken().is_none());
    engine
        .speak("**The capital** of `France` is Paris.")
        .unwrap();
    run(&mut engine).unwrap();
    assert_eq!(engine.chat_tokens().unwrap().generated, chat);
    let said = samples(engine.spoken().unwrap().wav);
    assert!((36_000..120_000).contains(&said.len()), "{}", said.len());
    // Two of every three samples, each the mean of its place.
    let slower = said
        .chunks_exact(3)
        .flat_map(|s| [s[0], ((i32::from(s[1]) + i32::from(s[2])) / 2) as i16]);
    engine.reset();
    engine
        .start_with(Media::Sound(slower.collect()), HEARD[0].2, 0)
        .unwrap();
    run(&mut engine).unwrap();
    let mut want = Vec::new();
    engine_tokenizer.encode(text, false, 32, &mut want).unwrap();
    let heard = engine.chat_tokens().unwrap().generated;
    assert!(heard.windows(want.len()).any(|w| w == want), "{heard:?}");
    assert!(engine.speak("* *").is_err());
    // A long text is said a sentence at a time.
    engine.speak(&"word ".repeat(500)).unwrap();
    engine.cancel();
}
