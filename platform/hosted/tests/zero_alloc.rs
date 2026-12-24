//! Verifies Session::prefill/decode perform zero heap allocations after
//! Session::new (using the shared CountingAlloc wrapper).
//! Skipped when models/stories260K-f32.gguf is absent.

use backend_scalar::Scalar;
use benchmark::alloc_counter::CountingAlloc;
use inference_core::{Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_hosted::ThreadPool;
use std::alloc::System;
use std::path::PathBuf;

#[global_allocator]
static ALLOC: CountingAlloc<System> = CountingAlloc::new(System);

#[test]
fn zero_allocations_per_token() {
    let model_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/stories260K-f32.gguf");
    if !model_path.exists() {
        if std::env::var("BMLLM_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
            panic!(
                "missing model for zero_allocations_per_token: {} (run tools/models/fetch.sh)",
                model_path.display()
            );
        }
        println!(
            "skipping zero_allocations_per_token: {} not found (run tools/models/fetch.sh)",
            model_path.display()
        );
        return;
    }
    let bytes = std::fs::read(&model_path).expect("read model");
    let gguf = Gguf::parse(&bytes, &Limits::default()).expect("parse gguf");
    let model = Model::load(&gguf).expect("model");
    let mut session = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: model.config.max_seq_len,
            max_bytes: u64::MAX,
        },
    )
    .expect("session");
    let backend = Scalar;
    let pool = ThreadPool::new(4);
    let prompt = [1u32, 403, 407, 261, 378];

    // Warm up thread pool condvars and caches.
    session
        .prefill(&prompt, &backend, &pool, &mut NoHook)
        .unwrap();
    session.decode(432, &backend, &pool, &mut NoHook).unwrap();

    // A pool thread frees its start-up data when it is first scheduled, which
    // can be after the warm-up on a busy machine. Wait until the count rests.
    let mut live = ALLOC.live_bytes();
    let mut quiet = 0;
    for _ in 0..500 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        let now = ALLOC.live_bytes();
        quiet = if now == live { quiet + 1 } else { 0 };
        live = now;
        if quiet == 10 {
            break;
        }
    }

    session.reset();
    let live_before = ALLOC.live_bytes();
    let calls_before = ALLOC.alloc_calls();
    session
        .prefill(&prompt, &backend, &pool, &mut NoHook)
        .unwrap();
    let mut tok = 432u32;
    for _ in 0..8 {
        session.decode(tok, &backend, &pool, &mut NoHook).unwrap();
        tok = (tok + 1) % model.config.vocab_size as u32;
    }
    let live_after = ALLOC.live_bytes();
    let calls_after = ALLOC.alloc_calls();
    assert_eq!(
        live_before,
        live_after,
        "prefill/decode allocated {} net bytes",
        live_after as i128 - live_before as i128
    );
    assert_eq!(
        calls_before,
        calls_after,
        "prefill/decode performed {} allocation calls",
        calls_after - calls_before
    );
}
