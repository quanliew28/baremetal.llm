//! Phase 20 B1 / G4: a model repacked in place to `Q4_0x4` or `Q8_0x4`
//! produces bit-identical logits to the same model read as plain GGUF, on the
//! NEON DotProd backend (the one repack targets) for prefill and decode,
//! llama and qwen35 / SmolLM2 Q8_0.

use backend_aarch64::Aarch64;
use inference_core::{
    repack_q4_0r4, repack_q4_0x4, repack_q8_0x4, Model, NoHook, Session, SessionOptions,
};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};
use std::path::PathBuf;

fn model(name: &str) -> Option<Vec<u8>> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let p = [
        root.join("models").join(name),
        root.join("tools/models/.cache/models").join(name),
    ]
    .into_iter()
    .find(|p| p.exists());
    match p {
        Some(p) => Some(std::fs::read(p).unwrap()),
        None => {
            assert!(
                std::env::var_os("BMLLM_REQUIRE_MODELS").is_none(),
                "{name} missing and BMLLM_REQUIRE_MODELS is set"
            );
            println!("skipping: {name} missing");
            None
        }
    }
}

const DOTPROD: CpuFeatures = CpuFeatures {
    neon: true,
    fp16: true,
    dotprod: true,
    i8mm: false,
    sve: false,
};
/// As an Apple A8 has them.
const PLAIN_NEON: CpuFeatures = CpuFeatures {
    fp16: false,
    dotprod: false,
    ..DOTPROD
};

/// Logits after prefilling `prompt` and decoding `steps` greedy tokens.
fn run(model: &Model<'_>, prompt: &[u32], steps: usize) -> Vec<Vec<u32>> {
    run_with(model, prompt, steps, DOTPROD, inference_core::KvType::F32)
}

fn run_with(
    model: &Model<'_>,
    prompt: &[u32],
    steps: usize,
    features: CpuFeatures,
    kv_type: inference_core::KvType,
) -> Vec<Vec<u32>> {
    let backend = Aarch64::new(features);
    let pool = InlinePool;
    let mut s = Session::new(
        model,
        SessionOptions {
            kv_type,
            context_len: 64,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    s.prefill(prompt, &backend, &pool, &mut NoHook).unwrap();
    let mut out = Vec::new();
    for _ in 0..steps {
        let logits = s.logits();
        out.push(logits.iter().map(|f| f.to_bits()).collect::<Vec<_>>());
        let next = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        s.decode(next, &backend, &pool, &mut NoHook).unwrap();
    }
    out
}

fn check(name: &str, steps: usize) {
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let Some(plain) = model(name) else { return };
    let prompt = [1u32, 450, 4996, 17354, 1701, 432, 7, 9];
    let reference = {
        let g = Gguf::parse(&plain, &Limits::default()).unwrap();
        run(&Model::load(&g).unwrap(), &prompt, steps)
    };

    let mut packed = plain.clone();
    let proof = repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
    assert!(proof.tensors() > 0, "{name}: nothing repacked");
    assert_ne!(packed, plain, "{name}: repack changed nothing");
    let g = Gguf::parse(&packed, &Limits::default()).unwrap();
    let mut m = Model::load(&g).unwrap();
    m.adopt_q4_0x4(&proof).unwrap();
    let got = run(&m, &prompt, steps);
    for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
        assert!(a == b, "{name}: logits differ at step {i}");
    }
}

fn check_q8(name: &str, steps: usize) {
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let Some(plain) = model(name) else { return };
    let prompt = [1u32, 450, 4996, 17354, 1701, 432, 7, 9];
    let reference = {
        let g = Gguf::parse(&plain, &Limits::default()).unwrap();
        run(&Model::load(&g).unwrap(), &prompt, steps)
    };

    let mut packed = plain.clone();
    let proof = repack_q8_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
    assert!(proof.tensors() > 0, "{name}: nothing repacked");
    assert_ne!(packed, plain, "{name}: repack changed nothing");
    assert_eq!(packed.len(), plain.len(), "{name}: in-place size changed");
    let g = Gguf::parse(&packed, &Limits::default()).unwrap();
    let mut m = Model::load(&g).unwrap();
    m.adopt_q8_0x4(&proof).unwrap();
    let got = run(&m, &prompt, steps);
    for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
        assert!(a == b, "{name}: logits differ at step {i}");
    }
}

/// A chip without DotProd and half arithmetic, with weights in its own layout,
/// computes the logits of one that has both, with f16 K/V as the kernel has.
fn check_plain_neon(name: &str, steps: usize) {
    if !cfg!(target_arch = "aarch64") {
        return;
    }
    let Some(plain) = model(name) else { return };
    let prompt = [1u32, 450, 4996, 17354, 1701, 432, 7, 9];
    let kv = inference_core::KvType::F16;
    let reference = {
        let g = Gguf::parse(&plain, &Limits::default()).unwrap();
        run_with(&Model::load(&g).unwrap(), &prompt, steps, DOTPROD, kv)
    };
    let mut packed = plain.clone();
    let proof = repack_q4_0r4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
    assert!(proof.tensors() > 0 && packed != plain);
    let g = Gguf::parse(&packed, &Limits::default()).unwrap();
    let mut m = Model::load(&g).unwrap();
    m.adopt_q4_0x4(&proof).unwrap();
    let got = run_with(&m, &prompt, steps, PLAIN_NEON, kv);
    for (i, (a, b)) in reference.iter().zip(&got).enumerate() {
        assert!(a == b, "{name}: logits differ at step {i}");
    }
}

#[test]
fn smollm2_plain_neon_bit_identical() {
    check_plain_neon("smollm2-135m-q4_0.gguf", 4);
}

#[test]
fn qwen35_plain_neon_bit_identical() {
    check_plain_neon("qwen3.5-0.8b-q4_0.gguf", 3);
}

#[test]
fn smollm2_q4_0x4_bit_identical() {
    check("smollm2-135m-q4_0.gguf", 4);
}

#[test]
fn qwen35_q4_0x4_bit_identical() {
    check("qwen3.5-0.8b-q4_0.gguf", 3);
}

#[test]
fn lfm3_q4_0x4_bit_identical() {
    check("lfm3/LFM3-Omni-2B-Q4_0.gguf", 3);
}

#[test]
fn adopt_without_repack_is_refused() {
    let Some(plain) = model("stories260K-q4_0.gguf") else {
        return;
    };
    let g = Gguf::parse(&plain, &Limits::default()).unwrap();
    let mut m = Model::load(&g).unwrap();
    let empty = inference_core::Q4x4Repacked::default();
    assert!(m.adopt_q4_0x4(&empty).is_err());
}

#[test]
fn cancelled_repack_reports_cancelled() {
    let Some(plain) = model("stories260K-q4_0.gguf") else {
        return;
    };
    let mut packed = plain.clone();
    let mut n = 0;
    let r = repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || {
        n += 1;
        n < 3
    });
    assert!(matches!(r, Err(inference_core::InferenceError::Cancelled)));
}

#[test]
fn smollm2_q8_0x4_bit_identical() {
    check_q8("smollm2-135m-q8_0.gguf", 4);
}

#[test]
fn adopt_q8_without_repack_is_refused() {
    let Some(plain) = model("stories260K-q8_0.gguf") else {
        return;
    };
    let g = Gguf::parse(&plain, &Limits::default()).unwrap();
    let mut m = Model::load(&g).unwrap();
    let empty = inference_core::Q8x4Repacked::default();
    assert!(m.adopt_q8_0x4(&empty).is_err());
}

#[test]
fn cancelled_q8_repack_reports_cancelled() {
    let Some(plain) = model("stories260K-q8_0.gguf") else {
        return;
    };
    let mut packed = plain.clone();
    let mut n = 0;
    let r = repack_q8_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || {
        n += 1;
        n < 3
    });
    assert!(matches!(r, Err(inference_core::InferenceError::Cancelled)));
}
