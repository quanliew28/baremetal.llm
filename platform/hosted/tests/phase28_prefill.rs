//! Prompts on real models with the hosted pool: however a prompt is cut,
//! however many workers run it, after a cancel and after another model has
//! used the pool, the scores are those of one token at a time on one thread.
//! `run_chunked_bytes` is checked on its own.
//!
//! Models missing from `models/` are skipped (`BMLLM_REQUIRE_MODELS=1` makes
//! that a failure), and so are debug builds.

use backend_aarch64::Aarch64;
use inference_core::{
    InferenceError, KvType, Model, NoHook, Session, SessionOptions, StepHook, MAX_PREFILL_BATCH,
};
use model_format::{Gguf, Limits};
use platform_api::{InlinePool, WorkerPool};
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::path::PathBuf;

const MODELS: [&str; 3] = [
    "qwen3.5-0.8b-q4_k_m.gguf",
    "smollm2-135m-q8_0.gguf",
    "stories15M-q4_0.gguf",
];
/// Longer than one 64-token K-quant tile, with a tail.
const PROMPT: usize = 87;

#[test]
fn run_chunked_bytes_hands_out_each_whole_chunk_once() {
    for workers in [1usize, 2, 3, 4, 7] {
        let pool = ThreadPool::new(workers);
        for len in [0usize, 1, 7, 64, 1023] {
            for chunk in [1usize, 3, 292, 1024, 2000] {
                let mut data = vec![0u8; len];
                for _ in 0..3 {
                    pool.run_chunked_bytes(&mut data, chunk, &|i, part| {
                        assert_eq!(part.len(), chunk);
                        for b in part {
                            *b = b.wrapping_add((i as u8).wrapping_add(1));
                        }
                    });
                }
                for (j, &b) in data.iter().enumerate() {
                    let want = if j < len / chunk * chunk {
                        (j / chunk) as u8
                    } else {
                        u8::MAX // the remainder is left alone
                    };
                    let want = want.wrapping_add(1).wrapping_mul(3);
                    assert_eq!(
                        b, want,
                        "workers={workers} len={len} chunk={chunk} byte {j}"
                    );
                }
            }
        }
    }
}

/// Cancels at the `n`th layer call.
struct StopAt(usize);

impl StepHook for StopAt {
    fn between_layers(&mut self, _layer: usize) -> bool {
        self.0 = self.0.saturating_sub(1);
        self.0 > 0
    }
}

fn bits(session: &Session<'_, '_>) -> Vec<u32> {
    session.logits().iter().map(|v| v.to_bits()).collect()
}

/// The prompt from the session's position in parts of `cut`, the scores asked
/// for only at its end.
fn prefill(
    session: &mut Session<'_, '_>,
    tokens: &[u32],
    cut: usize,
    backend: &Aarch64,
    pool: &dyn WorkerPool,
) -> Vec<u32> {
    let rest = &tokens[session.position()..];
    let parts = rest.len().div_ceil(cut);
    for (i, part) in rest.chunks(cut).enumerate() {
        session
            .prefill_part(part, i + 1 == parts, backend, pool, &mut NoHook)
            .expect("prefill");
    }
    bits(session)
}

fn model_bytes(name: &str) -> Option<Vec<u8>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models")
        .join(name);
    match std::fs::read(&path) {
        Ok(bytes) => Some(bytes),
        Err(e) => {
            assert!(
                std::env::var("BMLLM_REQUIRE_MODELS").map_or(true, |v| v != "1"),
                "missing model {}: {e}",
                path.display()
            );
            eprintln!("SKIPPED: {name} is not in models/");
            None
        }
    }
}

#[test]
fn cuts_workers_cancel_and_model_switches_give_the_same_scores() {
    if cfg!(debug_assertions) {
        eprintln!("SKIPPED: run with --release");
        return;
    }
    let backend = Aarch64::new(detect_cpu_features());
    let files: Vec<(&str, Vec<u8>)> = MODELS
        .iter()
        .filter_map(|&n| Some((n, model_bytes(n)?)))
        .collect();
    let models: Vec<(&str, Model<'_>)> = files
        .iter()
        .map(|(name, bytes)| {
            let gguf = Gguf::parse(bytes, &Limits::default()).expect("parse");
            (*name, Model::load(&gguf).expect("load"))
        })
        .collect();
    let tokens = |model: &Model<'_>| -> Vec<u32> {
        let vocab = model.config.vocab_size as u32;
        (0..PROMPT as u32).map(|i| (i * 397 + 11) % vocab).collect()
    };
    let options = |kv_type| SessionOptions {
        context_len: 128,
        max_bytes: u64::MAX,
        kv_type,
    };
    // The register kernel is a second rounding of f16 K/V: the same promise
    // holds in it. The switch is global; only this test here runs attention.
    for (kv, gemm) in [
        (KvType::F32, false),
        (KvType::F16, false),
        (KvType::F16, true),
    ] {
        backend_aarch64::set_gemm_attention(gemm);
        // One token at a time on one thread.
        let want: Vec<Vec<u32>> = models
            .iter()
            .map(|(_, model)| {
                let mut s = Session::new(model, options(kv)).expect("session");
                for t in tokens(model) {
                    s.decode(t, &backend, &InlinePool, &mut NoHook)
                        .expect("decode");
                }
                bits(&s)
            })
            .collect();
        for workers in [1usize, 2, 3, 4, 7, 8] {
            // One pool for every model, switched between.
            let pool = ThreadPool::new(workers);
            let mut sessions: Vec<Session<'_, '_>> = models
                .iter()
                .map(|(_, model)| {
                    Session::new_with_prefill_batch(model, options(kv), MAX_PREFILL_BATCH)
                        .expect("session")
                })
                .collect();
            for cut in [PROMPT, 64, 33, 17, 5] {
                for (i, (name, model)) in models.iter().enumerate() {
                    let s = &mut sessions[i];
                    s.reset();
                    let prompt = tokens(model);
                    let got = prefill(s, &prompt, cut, &backend, &pool);
                    assert!(
                        got == want[i],
                        "{name} {kv:?} gemm={gemm} workers={workers} cut={cut}"
                    );
                }
            }
            for (i, (name, model)) in models.iter().enumerate() {
                let prompt = tokens(model);
                let s = &mut sessions[i];
                // The layer call that cancels; every model has more layers.
                for stop in [1usize, 2, 5] {
                    s.reset();
                    s.prefill_part(&prompt[..17], false, &backend, &pool, &mut NoHook)
                        .expect("first part");
                    let err = s
                        .prefill(&prompt[17..], &backend, &pool, &mut StopAt(stop))
                        .expect_err("cancelled");
                    assert_eq!(err, InferenceError::Cancelled);
                    // A recurrent model starts over; others keep whole chunks.
                    assert!(s.position() < PROMPT);
                    let got = prefill(s, &prompt, 29, &backend, &pool);
                    assert!(
                        got == want[i],
                        "{name} {kv:?} gemm={gemm} workers={workers} stop={stop}"
                    );
                }
            }
            eprintln!("OK {kv:?} gemm={gemm} workers={workers}");
        }
    }
    backend_aarch64::set_gemm_attention(false);
}
