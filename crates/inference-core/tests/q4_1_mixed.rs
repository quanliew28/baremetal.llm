//! GGUF type `Q4_1`, alone and among `Q4_0` tensors as common "Q4_0" files have
//! it: a tiny made-up model through `Model::load` and `Session`, and (ignored)
//! a real file.

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::{f16::f32_to_f16, Backend, GgmlType};
use inference_core::{KvType, Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{CpuFeatures, InlinePool};

const VOCAB: usize = 32;
const DIM: usize = 64;
const HIDDEN: usize = 128;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const CONTEXT: usize = 32;

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    push_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(out, val);
}
fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    push_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    push_str(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
    push_str(out, key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}

/// One weight block's scale and its 32 values of 4 bits.
type Block = (f32, [u8; 32]);

fn blocks(n: usize, seed: u64) -> Vec<Block> {
    let mut x = seed;
    let mut next = move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 33) as u8
    };
    (0..n)
        .map(|_| {
            let scale = [0.0078125, 0.015625, 0.0234375][usize::from(next() % 3)];
            (scale, core::array::from_fn(|_| next() % 16))
        })
        .collect()
}

/// The same numbers in either type: `Q4_0` is `d * (q - 8)`, which `Q4_1`
/// says as `d * q + min` with `min = -8 d`.
fn encode(ty: GgmlType, blocks: &[Block]) -> Vec<u8> {
    let mut out = Vec::new();
    for (d, q) in blocks {
        out.extend_from_slice(&f32_to_f16(*d).to_le_bytes());
        if ty == GgmlType::Q4_1 {
            out.extend_from_slice(&f32_to_f16(-8.0 * d).to_le_bytes());
        }
        out.extend((0..16).map(|j| q[j] | (q[j + 16] << 4)));
    }
    out
}

const MATRICES: [(&str, usize, usize); 9] = [
    ("token_embd.weight", DIM, VOCAB),
    ("output.weight", DIM, VOCAB),
    ("blk.0.attn_q.weight", DIM, DIM),
    ("blk.0.attn_k.weight", DIM, DIM / HEADS * KV_HEADS),
    ("blk.0.attn_v.weight", DIM, DIM / HEADS * KV_HEADS),
    ("blk.0.attn_output.weight", DIM, DIM),
    ("blk.0.ffn_gate.weight", DIM, HIDDEN),
    ("blk.0.ffn_up.weight", DIM, HIDDEN),
    ("blk.0.ffn_down.weight", HIDDEN, DIM),
];
const VECTORS: [&str; 3] = [
    "output_norm.weight",
    "blk.0.attn_norm.weight",
    "blk.0.ffn_norm.weight",
];

/// The model with the matrices `q4_1` names in `Q4_1` and the rest in `Q4_0`.
fn gguf(q4_1: fn(&str) -> bool) -> Vec<u8> {
    let mut tensors: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
    for (i, &(name, cols, rows)) in MATRICES.iter().enumerate() {
        let ty = if q4_1(name) {
            GgmlType::Q4_1
        } else {
            GgmlType::Q4_0
        };
        let data = encode(ty, &blocks(rows * cols / 32, i as u64 + 1));
        tensors.push((name, vec![cols as u64, rows as u64], ty, data));
    }
    for name in VECTORS {
        let data = (0..DIM).flat_map(|_| 1f32.to_le_bytes()).collect();
        tensors.push((name, vec![DIM as u64], GgmlType::F32, data));
    }

    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "llama");
    let tokens: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
    kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
    kv_u32(&mut kv, "llama.embedding_length", DIM as u32);
    kv_u32(&mut kv, "llama.feed_forward_length", HIDDEN as u32);
    kv_u32(&mut kv, "llama.block_count", 1);
    kv_u32(&mut kv, "llama.attention.head_count", HEADS as u32);
    kv_u32(&mut kv, "llama.attention.head_count_kv", KV_HEADS as u32);
    kv_u32(&mut kv, "llama.context_length", CONTEXT as u32);
    kv_f32(&mut kv, "llama.rope.freq_base", 10_000.0);
    kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_u32(&mut kv, "llama.rope.dimension_count", (DIM / HEADS) as u32);

    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&11u64.to_le_bytes());
    out.extend_from_slice(&kv);
    let mut offset = 0u64;
    for (name, dims, ty, data) in &tensors {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty.id().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        offset += data.len().next_multiple_of(32) as u64;
    }
    out.resize(out.len().next_multiple_of(32), 0);
    for (_, _, _, data) in &tensors {
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(32), 0);
    }
    out
}

/// The logits after a prompt and after one more token.
fn logits(bytes: &[u8], backend: &dyn Backend) -> Vec<f32> {
    let g = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let options = SessionOptions {
        kv_type: KvType::F32,
        context_len: CONTEXT,
        max_bytes: u64::MAX,
    };
    let mut session = Session::new(&model, options).unwrap();
    session
        .prefill(&[1, 5, 3, 9], backend, &InlinePool, &mut NoHook)
        .unwrap();
    let mut all = session.logits().to_vec();
    session
        .decode(7, backend, &InlinePool, &mut NoHook)
        .unwrap();
    all.extend_from_slice(session.logits());
    all
}

fn host() -> Aarch64 {
    Aarch64::new(CpuFeatures {
        neon: cfg!(target_arch = "aarch64"),
        dotprod: cfg!(all(target_arch = "aarch64", target_vendor = "apple")),
        ..CpuFeatures::default()
    })
}

/// Which matrices of one made-up model are of type `Q4_1`.
type Choice = fn(&str) -> bool;

#[test]
fn a_model_with_q4_1_tensors_says_what_its_q4_0_twin_says() {
    let plain = logits(&gguf(|_| false), &Scalar);
    assert!(
        plain.iter().any(|v| v.abs() > 0.1),
        "a model that says nothing"
    );
    let choices: [Choice; 3] = [
        |name| name == "blk.0.ffn_down.weight",
        |name| name.starts_with("blk."),
        |_| true,
    ];
    for (i, choice) in choices.into_iter().enumerate() {
        let bytes = gguf(choice);
        let scalar = logits(&bytes, &Scalar);
        // The two types round in different places.
        for (at, (a, b)) in scalar.iter().zip(&plain).enumerate() {
            assert!(
                (a - b).abs() <= 2e-3 * b.abs().max(1.0),
                "{i} {at}: {a} {b}"
            );
        }
        let neon = logits(&bytes, &host());
        assert!(
            neon.iter()
                .zip(&scalar)
                .all(|(a, b)| (a - b).abs() <= 1e-3 * b.abs().max(1.0)),
            "choice {i}"
        );
    }
}

/// `BMLLM_SMOLLM2`: SmolLM2-135M-Instruct-Q4_0.gguf of bartowski, which has
/// three `Q4_1` tensors. The ids are the file's own tokens for the question in
/// its chat form and for "The capital of France is Paris.", which llama.cpp
/// answers too.
#[test]
#[ignore = "needs the real file"]
fn the_real_file_answers_the_capital_of_france() {
    let path = std::env::var("BMLLM_SMOLLM2").expect("BMLLM_SMOLLM2");
    let file = std::fs::read(path).unwrap();
    let g = Gguf::parse(&file, &Limits::default()).unwrap();
    assert!(
        g.tensors().iter().any(|t| t.ty == GgmlType::Q4_1),
        "expected a mixed GGUF containing Q4_1 tensors"
    );
    let model = Model::load(&g).unwrap();
    let options = SessionOptions {
        kv_type: KvType::F32,
        context_len: 64,
        max_bytes: u64::MAX,
    };
    let question = [
        1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1, 520, 9531, 198,
    ];
    let mut session = Session::new(&model, options).unwrap();
    session
        .prefill(&question, &host(), &InlinePool, &mut NoHook)
        .unwrap();
    let mut said = Vec::new();
    for _ in 0..7 {
        let logits = session.logits();
        let next = (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u32;
        said.push(next);
        session
            .decode(next, &host(), &InlinePool, &mut NoHook)
            .unwrap();
    }
    assert_eq!(said, [504, 3575, 282, 4649, 314, 7042, 30]);
}
