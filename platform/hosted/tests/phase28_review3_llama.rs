//! Review 3: every pooled Llama step forced on. A pool with no inline
//! threshold makes the joined norm/SiLU rounding, pooled RoPE, residual add,
//! joined Q/K/V and gate/up, and pooled attention run even on tiny models.
//! The scores, and those of the tokens decoded afterwards from the K/V they
//! wrote, must be the bits of one token at a time on one thread.
//!
//! Models missing from `models/` are skipped, and so are debug builds.

use backend_aarch64::Aarch64;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{InlinePool, WorkerPool};
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::path::PathBuf;

/// The hosted pool without its inline threshold.
struct Eager(ThreadPool);

impl WorkerPool for Eager {
    fn workers(&self) -> usize {
        self.0.workers()
    }
    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        self.0.run(n_tasks, f)
    }
    fn run_chunked(&self, data: &mut [f32], len: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
        self.0.run_chunked(data, len, f)
    }
    fn run_chunked_bytes(
        &self,
        data: &mut [u8],
        len: usize,
        f: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) {
        self.0.run_chunked_bytes(data, len, f)
    }
}

const MODELS: [&str; 6] = [
    "stories260K-f32.gguf",
    "stories260K-q8_0.gguf",
    "stories260K-q4_0.gguf",
    "stories15M-q4_0.gguf",
    "smollm2-135m-q4_0.gguf",
    "smollm2-135m-f16.gguf",
];
/// Longest prompt; less for a model with a shorter context.
const PROMPT: usize = 150;
const REPLY: usize = 4;

#[test]
fn pooled_llama_steps_match_one_thread() {
    if cfg!(debug_assertions) {
        eprintln!("SKIPPED: run with --release");
        return;
    }
    let backend = Aarch64::new(detect_cpu_features());
    for name in MODELS {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(name);
        let Ok(bytes) = std::fs::read(path) else {
            eprintln!("SKIPPED: {name}");
            continue;
        };
        let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse");
        let model = Model::load(&gguf).expect("load");
        let vocab = model.config.vocab_size as u32;
        let prompt: Vec<u32> = (0..PROMPT.min(model.config.max_seq_len - 8) as u32)
            .map(|i| (i * 397 + 11) % vocab)
            .collect();
        // f16 K/V once more with the register kernel. The switch is global,
        // and this is the only test here.
        for (kv_type, gemm) in [
            (KvType::F32, false),
            (KvType::F16, false),
            (KvType::F16, true),
            (KvType::Q8_0, false),
        ] {
            backend_aarch64::set_gemm_attention(gemm);
            let options = SessionOptions {
                context_len: 256.min(model.config.max_seq_len),
                max_bytes: u64::MAX,
                kv_type,
            };
            // Q8_0 K/V needs heads of whole blocks; not every model has them.
            let mut one = match Session::new(&model, options) {
                Ok(one) => one,
                Err(e) => {
                    eprintln!("SKIPPED: {name} {kv_type:?}: {e:?}");
                    continue;
                }
            };
            let bits = |s: &Session<'_, '_>| -> Vec<u32> {
                s.logits().iter().map(|v| v.to_bits()).collect()
            };
            for &t in &prompt {
                one.decode(t, &backend, &InlinePool, &mut NoHook)
                    .expect("decode");
            }
            let mut want = vec![bits(&one)];
            for t in 0..REPLY as u32 {
                one.decode(t, &backend, &InlinePool, &mut NoHook)
                    .expect("decode");
                want.push(bits(&one));
            }
            for workers in [2usize, 3, 4, 8] {
                let pool = Eager(ThreadPool::new(workers));
                for batch in [16usize, 64, 128] {
                    let mut s =
                        Session::new_with_prefill_batch(&model, options, batch).expect("session");
                    for (cut, last) in
                        [(&prompt[..1], false), (&prompt[1..prompt.len() - 9], false)]
                    {
                        s.prefill_part(cut, last, &backend, &pool, &mut NoHook)
                            .expect("prefill");
                    }
                    s.prefill(&prompt[prompt.len() - 9..], &backend, &pool, &mut NoHook)
                        .expect("prefill");
                    let mut got = vec![bits(&s)];
                    for t in 0..REPLY as u32 {
                        s.decode(t, &backend, &pool, &mut NoHook).expect("decode");
                        got.push(bits(&s));
                    }
                    assert!(
                        got == want,
                        "{name} {kv_type:?} gemm={gemm} workers={workers} batch={batch}"
                    );
                }
            }
            eprintln!("OK {name} {kv_type:?} gemm={gemm}");
        }
    }
    backend_aarch64::set_gemm_attention(false);
}
