//! Pooled attention (`inference-core::attention_pooled`) must be bit-identical
//! to the serial attention loop. The pooled path only engages once the cached
//! context is long enough to cross the pool's inline-work threshold, which
//! the short-prompt parity tests never reach, so this test prefills a
//! ~700-token prompt and decodes past it, comparing every logit bit-for-bit
//! between a 1-worker pool (serial attention, inline matvecs) and a 4-worker
//! `ThreadPool` (pooled attention, pooled matvecs).
//! Skipped with a message when the model file is absent.

use backend_aarch64::Aarch64;
use inference_core::{Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::WorkerPool;
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::path::PathBuf;

const PROMPT_LEN: usize = 700;
const DECODE_STEPS: usize = 8;

fn run(
    model: &Model<'_>,
    pool: &dyn WorkerPool,
    backend: &Aarch64,
    kv_type: inference_core::KvType,
) -> Vec<Vec<u32>> {
    let mut session = Session::new(
        model,
        SessionOptions {
            kv_type,
            context_len: 1024,
            max_bytes: u64::MAX,
        },
    )
    .expect("session");
    let vocab = model.config.vocab_size as u32;
    // Deterministic, varied token ids (avoid id 0..=2 control tokens).
    let prompt: Vec<u32> = (0..PROMPT_LEN as u32)
        .map(|i| 3 + (i.wrapping_mul(2654435761) % (vocab - 3)))
        .collect();
    session
        .prefill(&prompt, backend, pool, &mut NoHook)
        .expect("prefill");
    let bits = |s: &Session<'_, '_>| s.logits().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let mut out = vec![bits(&session)];
    for step in 0..DECODE_STEPS {
        let tok = 3 + (step as u32 * 7919) % (vocab - 3);
        session
            .decode(tok, backend, pool, &mut NoHook)
            .expect("decode");
        out.push(bits(&session));
    }
    out
}

#[test]
fn pooled_attention_is_bit_identical_to_serial() {
    pooled_matches_serial(inference_core::KvType::F32);
}

/// The f16 register kernel (off by default) rounds differently from the
/// others, but its bits still do not depend on the number of workers. The
/// switch is global; the f32 test beside this one does not read it.
#[test]
fn register_attention_is_bit_identical_across_workers() {
    backend_aarch64::set_gemm_attention(true);
    pooled_matches_serial(inference_core::KvType::F16);
    backend_aarch64::set_gemm_attention(false);
}

fn pooled_matches_serial(kv_type: inference_core::KvType) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("models/smollm2-135m-q4_0.gguf");
    if !path.exists() {
        if std::env::var("BMLLM_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
            panic!(
                "missing model for pooled attention parity: {} (run tools/models/fetch.sh)",
                path.display()
            );
        }
        println!(
            "skipping: {} not found (run tools/models/fetch.sh)",
            path.display()
        );
        return;
    }
    if cfg!(debug_assertions) {
        println!("skipping in debug build (700-token prefill is slow unoptimised)");
        return;
    }
    let bytes = std::fs::read(&path).expect("read model");
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse gguf");
    let model = Model::load(&gguf).expect("model");
    let backend = Aarch64::new(detect_cpu_features());

    let serial = run(&model, &ThreadPool::new(1), &backend, kv_type);
    for workers in [2usize, 3, 4] {
        let pooled = run(&model, &ThreadPool::new(workers), &backend, kv_type);
        assert_eq!(serial.len(), pooled.len());
        for (step, (a, b)) in serial.iter().zip(&pooled).enumerate() {
            let first = a.iter().zip(b).position(|(x, y)| x != y);
            assert!(
                first.is_none(),
                "workers={workers} step {step}: logit {} differs (serial {:?} vs pooled {:?})",
                first.unwrap(),
                f32::from_bits(a[first.unwrap()]),
                f32::from_bits(b[first.unwrap()]),
            );
        }
    }
}
