//! Prints the top scores for a list of token ids, to set beside
//! `tools/models/ref_ids.cpp`. Without `BMLLM_IDS` the test does nothing.
//!
//! `BMLLM_IDS=file BMLLM_MODEL=m.gguf BMLLM_FROM=32 [BMLLM_KV=f16]
//! [BMLLM_BACKEND=scalar] [BMLLM_LOGITS_OUT=f] cargo test -p inference-core --release
//! --test phase28_logits -- --nocapture`

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::Backend;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};

#[test]
fn print_top_scores() {
    let Ok(ids) = std::env::var("BMLLM_IDS") else {
        eprintln!("SKIPPED: BMLLM_IDS is not set");
        return;
    };
    let ids: Vec<u32> = std::fs::read_to_string(ids)
        .expect("ids file")
        .split_whitespace()
        .map(|t| t.parse().expect("token id"))
        .collect();
    let from: usize = std::env::var("BMLLM_FROM").map_or(ids.len(), |v| v.parse().unwrap());
    let kv_type = match std::env::var("BMLLM_KV").as_deref() {
        Ok("f16") => KvType::F16,
        _ => KvType::F32,
    };
    let neon = Aarch64::new(CpuFeatures {
        neon: true,
        fp16: true,
        dotprod: true,
        i8mm: false,
        sve: false,
    });
    let backend: &dyn Backend = match std::env::var("BMLLM_BACKEND").as_deref() {
        Ok("scalar") => &Scalar,
        _ => &neon,
    };
    let bytes = std::fs::read(std::env::var("BMLLM_MODEL").expect("BMLLM_MODEL")).expect("model");
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse");
    let model = Model::load(&gguf).expect("load");
    let options = SessionOptions {
        context_len: 256,
        max_bytes: u64::MAX,
        kv_type,
    };
    let mut session = Session::new(&model, options).expect("session");
    // Every position's whole score row, raw f32, as `ref_ids --logits` writes it.
    let mut raw = Vec::new();
    for end in from..=ids.len() {
        if end == from {
            session
                .prefill(&ids[..end], backend, &InlinePool, &mut NoHook)
                .expect("prefill");
        } else {
            session
                .decode(ids[end - 1], backend, &InlinePool, &mut NoHook)
                .expect("decode");
        }
        let l = session.logits();
        raw.extend(l.iter().flat_map(|v| v.to_le_bytes()));
        let mut order: Vec<usize> = (0..l.len()).collect();
        order.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
        let next = ids.get(end).map_or(-1, |&t| i64::from(t));
        let mut line = format!("{} {next}", end - 1);
        for &i in &order[..5] {
            line += &format!(" {i}:{:.4}", l[i]);
        }
        println!("{line}");
    }
    if let Ok(path) = std::env::var("BMLLM_LOGITS_OUT") {
        std::fs::write(path, raw).expect("write logits");
    }
}
