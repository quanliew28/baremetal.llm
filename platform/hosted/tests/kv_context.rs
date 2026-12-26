//! The figures of `docs/phase34/KV-CONTEXT.md`: K/V bytes per token and the
//! longest context that fits, from `Session::plan`.
//!
//! Ignored: needs the model files. Run with
//! `cargo test --release -p platform-hosted --test kv_context -- --ignored --nocapture`.
//! A plan allocates nothing and needs no weights, so only the head of each
//! file is read; the rest of the buffer stays zero.

use inference_core::{KvType, Model, Session, SessionOptions};
use model_format::{Gguf, Limits};
use std::io::Read;
use std::path::PathBuf;

/// Enough for the metadata and every tensor a plan looks at in these files.
const HEAD: usize = 64 << 20;
/// Free heap at boot on the POCO F3 (`BMLLM: alioth heap free=0x1e4942340`).
const PHONE_HEAP: u64 = 0x1_e494_2340;
/// `TUI_INFERENCE_RESERVE` in `kernel/src/tui_mode.rs`.
const RESERVE: u64 = 64 << 20;
/// `max_bytes` of a kernel session.
const SESSION_CAP: u64 = 512 << 20;

const MODELS: [(&str, &str); 4] = [
    ("Qwen3.5 0.8B Q4_0", "qwen3.5-0.8b-q4_0.gguf"),
    ("SmolLM2 135M Q4_0", "smollm2-135m-instruct-q4_0.gguf"),
    ("LFM3 2B Q4_0", "lfm3/LFM3-Omni-2B-Q4_0.gguf"),
    ("Loyal 27B ternary", "loyal/loyal-6gb.gguf"),
];

fn plan_bytes(model: &Model<'_>, context_len: usize, kv_type: KvType) -> (u64, u64) {
    let plan = Session::plan(
        model,
        &SessionOptions {
            context_len,
            max_bytes: u64::MAX,
            kv_type,
        },
    )
    .unwrap();
    (plan.total_bytes(), plan.kv_cache_bytes())
}

/// The longest context whose session is at most `budget` bytes, or 0.
fn longest(model: &Model<'_>, kv_type: KvType, budget: u64) -> usize {
    let (mut lo, mut hi) = (0, model.config.max_seq_len);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if plan_bytes(model, mid, kv_type).0 <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[test]
#[ignore = "needs real models"]
fn bytes_per_token_and_longest_context() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    println!("| Model | file context | K/V | KiB per token | session MiB at 512 | longest under 512 MiB | longest beside the file on the phone |");
    println!("|---|---:|---|---:|---:|---:|---:|");
    for (name, file) in MODELS {
        let Ok(mut f) = std::fs::File::open(models.join(file)) else {
            println!("{name}: not found, skipped");
            continue;
        };
        let len = f.metadata().unwrap().len() as usize;
        let mut bytes = vec![0u8; len];
        f.read_exact(&mut bytes[..len.min(HEAD)]).unwrap();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let beside = PHONE_HEAP - len as u64 - RESERVE;
        for kv in [KvType::F32, KvType::F16, KvType::Q8_0] {
            let (total, kv_at_512) = plan_bytes(&model, 512, kv);
            let kv_at_1024 = plan_bytes(&model, 1024, kv).1;
            // Recurrent and convolution state do not grow with the context.
            let per_token = (kv_at_1024 - kv_at_512) as f64 / 512.0;
            println!(
                "| {name} | {} | {kv:?} | {:.2} | {:.1} | {} | {} |",
                model.config.max_seq_len,
                per_token / 1024.0,
                total as f64 / f64::from(1 << 20),
                longest(&model, kv, SESSION_CAP),
                longest(&model, kv, beside),
            );
        }
    }
}
