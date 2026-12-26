//! What a reduced-precision attention K/V costs on real models.
//!
//! The first 2,049 tokens of the repository's `LICENSE` are fed one at a time
//! to an F32, an F16 and a Q8_0 K/V session side by side. Each position gives
//! the negative log likelihood of the next token, so perplexity, and the
//! distance of the Q8_0 and F16 logits from each other and from F32.
//!
//! Ignored: needs model files and minutes. Run with
//! `cargo test --release -p platform-hosted --test kv_quality -- --ignored --nocapture`.
//! `KV_QUALITY_MODELS` is a comma-separated list of files under `models/`.

use backend_aarch64::Aarch64;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_hosted::{detect_cpu_features, ThreadPool};
use std::path::PathBuf;
use tokenizer::Tokenizer;

const TOKENS: usize = 2048;
const KINDS: [(&str, KvType); 3] = [
    ("f32", KvType::F32),
    ("f16", KvType::F16),
    ("q8_0", KvType::Q8_0),
];
const MODELS: &str = "smollm2-135m-instruct-q4_0.gguf,qwen3.5-0.8b-q4_0.gguf,\
                      lfm3/LFM3-Omni-2B-Q4_0.gguf";

/// Natural-log probability of `token` under `logits`.
fn log_prob(logits: &[f32], token: u32) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max).exp()).sum();
    f64::from(logits[token as usize] - max) - sum.ln()
}

fn top1(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best
}

/// How far one session's logits are from another's, over all positions.
#[derive(Default)]
struct Distance {
    same_top1: usize,
    mean_abs: f64,
    max_abs: f32,
}

impl Distance {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        self.same_top1 += usize::from(top1(a) == top1(b));
        let mut sum = 0f64;
        for (x, y) in a.iter().zip(b) {
            let d = (x - y).abs();
            sum += f64::from(d);
            self.max_abs = self.max_abs.max(d);
        }
        self.mean_abs += sum / a.len() as f64;
    }
}

#[test]
#[ignore = "needs real models"]
fn reduced_kv_quality_against_f32_and_f16() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = std::fs::read_to_string(root.join("LICENSE")).unwrap();
    let models = std::env::var("KV_QUALITY_MODELS").unwrap_or_else(|_| MODELS.into());
    let backend = Aarch64::new(detect_cpu_features());
    let pool = ThreadPool::new(4);
    for name in models.split(',') {
        let Ok(bytes) = std::fs::read(root.join("models").join(name)) else {
            println!("{name}: not found, skipped");
            continue;
        };
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let model = Model::load(&gguf).unwrap();
        let mut ids = Vec::new();
        tokenizer.encode(&text, true, 1 << 16, &mut ids).unwrap();
        assert!(ids.len() > TOKENS, "the text is {} tokens", ids.len());
        ids.truncate(TOKENS + 1);

        let mut sessions = KINDS.map(|(_, kv_type)| {
            Session::new(
                &model,
                SessionOptions {
                    context_len: TOKENS,
                    max_bytes: 1 << 32,
                    kv_type,
                },
            )
            .unwrap()
        });
        // Negative log likelihood by kind and by quarter of the text.
        let mut nll = [[0f64; 4]; 3];
        // (f16, f32), (q8_0, f32), (q8_0, f16).
        let mut far: [Distance; 3] = Default::default();
        for at in 0..TOKENS {
            for (kind, session) in sessions.iter_mut().enumerate() {
                session
                    .decode(ids[at], &backend, &pool, &mut NoHook)
                    .unwrap();
                nll[kind][at * 4 / TOKENS] -= log_prob(session.logits(), ids[at + 1]);
            }
            let [f32_, f16_, q8] = &sessions;
            far[0].add(f16_.logits(), f32_.logits());
            far[1].add(q8.logits(), f32_.logits());
            far[2].add(q8.logits(), f16_.logits());
        }

        println!("\n{name}: {TOKENS} positions");
        println!("| K/V | perplexity | 0-511 | 512-1023 | 1024-1535 | 1536-2047 |");
        for (kind, (label, _)) in KINDS.iter().enumerate() {
            let all = (nll[kind].iter().sum::<f64>() / TOKENS as f64).exp();
            let q = nll[kind].map(|v| (v / (TOKENS / 4) as f64).exp());
            println!(
                "| {label} | {all:.4} | {:.4} | {:.4} | {:.4} | {:.4} |",
                q[0], q[1], q[2], q[3]
            );
        }
        println!("| logits | same top-1 | mean abs diff | max abs diff |");
        for (label, d) in ["f16 vs f32", "q8_0 vs f32", "q8_0 vs f16"]
            .iter()
            .zip(&far)
        {
            println!(
                "| {label} | {}/{TOKENS} | {:.4} | {:.3} |",
                d.same_top1,
                d.mean_abs / TOKENS as f64,
                d.max_abs
            );
        }
    }
}
