//! The real LFM3 files, as the kernel gives them to the engine. For release
//! builds with the files in `models/lfm3`; the tests are skipped otherwise.
#![allow(dead_code)]

use std::path::PathBuf;

use backend_aarch64::Aarch64;
use inference_core::sampler::SamplerConfig;
use inference_core::{repack_q4_0x4, KvType, Model, Q4x4Repacked, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{Clock, CpuFeatures, WorkerPool};
use platform_hosted::ThreadPool;
use tokenizer::Tokenizer;
use tui::engine::{CoreEngine, Engine, MediaFile};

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
        println!("skipping: no LFM3 files, or a debug build");
        return None;
    }
    Some(std::fs::read(path).unwrap())
}

/// A spoken clip of the repository, 16 kHz. They are not in the public source.
pub fn clip(name: &str) -> Option<Vec<i16>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let bytes = std::fs::read(path).ok()?;
    let pairs = bytes.chunks_exact(2);
    Some(pairs.map(|b| i16::from_le_bytes([b[0], b[1]])).collect())
}

/// A clock that stands still: every voice then draws the same, and speech can
/// be compared byte for byte.
pub struct Still;

impl Clock for Still {
    fn now_ns(&self) -> u64 {
        0
    }
}

/// Greedy, with 16-bit K/V as on the phone, the encoders given.
pub fn engine<C: Clock>(threads: usize, clock: C) -> Option<CoreEngine<C>> {
    let bytes = read("LFM3-Omni-2B-Q4_0.gguf")?;
    let mut encoders = read("mmproj-LFM3-Omni-2B-Q4_0.gguf")?;
    let bytes: &'static [u8] = bytes.leak();
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    let backend: &'static Aarch64 = Box::leak(Box::new(Aarch64::new(CpuFeatures {
        neon: true,
        dotprod: true,
        ..Default::default()
    })));
    let pool: &'static dyn WorkerPool = Box::leak(Box::new(ThreadPool::new(threads)));
    let template = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => s,
        _ => panic!("no template"),
    };
    let mut engine = CoreEngine::new(
        model,
        Tokenizer::from_gguf(&gguf).unwrap(),
        &[backend],
        0,
        pool,
        SessionOptions {
            kv_type: KvType::F16,
            context_len: 2048,
            max_bytes: 512 << 20,
        },
        SamplerConfig::GREEDY,
        Some(template),
        128,
        clock,
    )
    .unwrap();
    let repacked = repack_q4_0x4(&mut [&mut encoders], &Limits::default(), &mut || true).unwrap();
    engine
        .give_media_file(Box::new(File(encoders, Some(repacked))))
        .unwrap();
    Some(engine)
}
