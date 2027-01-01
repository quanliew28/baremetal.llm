//! The kernel's `bmllm.kv=` / `bmllm.attn=` parsing, compiled for the host
//! (the kernel crate has no test harness), and the session plan that follows
//! the K/V type.

#[path = "../../../kernel/src/boot_options.rs"]
mod boot_options;

use boot_options::{attention, context_mode, kv_for_head, kv_type, Attention};
use inference_core::{KvType, Model, Session, SessionOptions};
use model_format::{Gguf, Limits};
use std::path::PathBuf;

#[test]
fn kv_values_and_the_default() {
    assert_eq!(kv_type(""), Ok(KvType::F16));
    assert_eq!(kv_type("bmllm.mode=tui quiet"), Ok(KvType::F16));
    for (text, want) in [
        ("f32", KvType::F32),
        ("f16", KvType::F16),
        ("q8_0", KvType::Q8_0),
    ] {
        let args = format!("a=1 bmllm.kv={text} bmllm.mode=chat");
        assert_eq!(kv_type(&args), Ok(want), "{text}");
    }
    for bad in ["", "F16", "q8", "f16,", "int8"] {
        assert_eq!(kv_type(&format!("bmllm.kv={bad}")), Err(bad));
    }
    // The first occurrence wins, as for the other `bmllm.*` options.
    assert_eq!(kv_type("bmllm.kv=f16 bmllm.kv=q8_0"), Ok(KvType::F16));
    assert_eq!(kv_type("xbmllm.kv=f32"), Ok(KvType::F16));
}

#[test]
fn attention_values() {
    assert_eq!(attention("bmllm.kv=f16"), Ok(Attention::Gemm));
    assert_eq!(attention("bmllm.attn=shared"), Ok(Attention::Shared));
    assert_eq!(attention("bmllm.attn=old"), Ok(Attention::Old));
    assert_eq!(attention("bmllm.attn=gemm"), Ok(Attention::Gemm));
    assert_eq!(attention("bmllm.attn=new"), Err("new"));
}

#[test]
fn the_context_mode_is_full_unless_named() {
    assert_eq!(context_mode(""), "full");
    assert_eq!(
        context_mode("bmllm.ctx=64 bmllm.ctxmem=sliding x"),
        "sliding"
    );
    assert_eq!(
        context_mode("bmllm.ctxmem=horizon bmllm.ctxmem=full"),
        "horizon"
    );
}

#[test]
fn q8_needs_whole_blocks() {
    assert_eq!(kv_for_head(KvType::Q8_0, 64), KvType::Q8_0);
    assert_eq!(kv_for_head(KvType::Q8_0, 48), KvType::F32);
    assert_eq!(kv_for_head(KvType::F16, 48), KvType::F16);
    assert_eq!(kv_for_head(KvType::F32, 48), KvType::F32);
}

#[test]
fn the_session_plan_shrinks_with_the_type() {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/smollm2-135m-q4_0.gguf");
    let Ok(bytes) = std::fs::read(&path) else {
        assert!(
            std::env::var("BMLLM_REQUIRE_MODELS").map_or(true, |v| v != "1"),
            "missing model {}",
            path.display()
        );
        eprintln!("SKIPPED: {} not found", path.display());
        return;
    };
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse");
    let model = Model::load(&gguf).expect("load");
    let total = |kv_type| {
        let options = SessionOptions {
            kv_type,
            context_len: 2048,
            max_bytes: u64::MAX,
        };
        let plan = Session::plan(&model, &options).expect("plan");
        plan.buffers().iter().map(|b| b.bytes).sum::<u64>()
    };
    let [f32s, f16s, q8] = [KvType::F32, KvType::F16, KvType::Q8_0].map(total);
    // 30 layers, K and V, 2048 positions, 3 K/V heads of 64.
    let elems = 30 * 2 * 2048 * 3 * 64u64;
    assert_eq!(f32s - f16s, elems * 2);
    assert_eq!(f32s - q8, elems * 4 - elems / 32 * 34);
    println!("plan bytes f32={f32s} f16={f16s} q8_0={q8}");
}
