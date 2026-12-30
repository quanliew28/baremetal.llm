//! The TUI picks its prompt chunk size from the measured speed, and prefills a
//! stopped reply again. Neither may change what the model computes: every
//! chunk size (and token-by-token decoding) must give bit-identical logits.
//!
//! Set `BMLLM_CHUNK_MODELS` to a `:`-separated list of GGUF files; without it
//! the test does nothing.

use backend_aarch64::Aarch64;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};

/// Longer than one full chunk, so that every size splits it.
const PROMPT: usize = 40;

#[test]
fn prompt_chunk_size_does_not_change_logits() {
    let Ok(paths) = std::env::var("BMLLM_CHUNK_MODELS") else {
        eprintln!("SKIPPED: BMLLM_CHUNK_MODELS is not set");
        return;
    };
    let backend = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    for path in paths.split(':').filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(path).expect("read model");
        let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse");
        let model = Model::load(&gguf).expect("load");
        let vocab = model.config.vocab_size as u32;
        let tokens: Vec<u32> = (0..PROMPT as u32).map(|i| (i * 397 + 11) % vocab).collect();
        for kv_type in [KvType::F32, KvType::F16, KvType::Q8_0] {
            if kv_type == KvType::Q8_0 && !model.config.head_dim.is_multiple_of(32) {
                eprintln!("SKIPPED {path}: heads of this size have no Q8_0 cache");
                continue;
            }
            let options = SessionOptions {
                context_len: 64,
                max_bytes: u64::MAX,
                kv_type,
            };
            let mut reference: Option<Vec<u32>> = None;
            // 0 stands for decoding one token at a time.
            for chunk in [32usize, 0, 1, 3, 8, 17] {
                let mut session = Session::new(&model, options).expect("session");
                if chunk == 0 {
                    for &t in &tokens {
                        session
                            .decode(t, &backend, &InlinePool, &mut NoHook)
                            .expect("decode");
                    }
                } else {
                    for part in tokens.chunks(chunk) {
                        session
                            .prefill(part, &backend, &InlinePool, &mut NoHook)
                            .expect("prefill");
                    }
                }
                let logits: Vec<u32> = session.logits().iter().map(|v| v.to_bits()).collect();
                match &reference {
                    None => reference = Some(logits),
                    Some(want) => {
                        let differ = want.iter().zip(&logits).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            differ, 0,
                            "{path}: {kv_type:?} chunk {chunk} differs in {differ} logits"
                        );
                    }
                }
                eprintln!("OK {path} {kv_type:?} chunk={chunk}");
            }
        }
    }
}
