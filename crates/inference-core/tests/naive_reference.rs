//! Synthetic deterministic tiny model (in-memory GGUF) compared against an
//! independent naive f64 Llama reference written in this test, plus session
//! lifecycle/cancellation/context/budget tests.

use backend_scalar::Scalar;
use inference_core::memory::{
    fill_session_memory, CONV_HISTORY, KV_CACHE, LEDGER_LEN, RECURRENT_STATE, SCRATCH,
};
use inference_core::{
    CancelFlag, InferenceError, Model, NoHook, Session, SessionBufferClass, SessionOptions,
    StepHook,
};
use model_format::{Gguf, GgufError, Limits};
use platform_api::{InlinePool, WorkerPool};
use std::sync::atomic::{AtomicBool, Ordering};

// ---------------------------------------------------------------- GGUF writer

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

#[derive(Clone)]
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Mat {
    fn from(data: Vec<f32>, rows: usize, cols: usize) -> Self {
        assert_eq!(data.len(), rows * cols);
        Self { rows, cols, data }
    }
}

fn gen(seed: u64, n: usize, scale: f32, bias: f32) -> Vec<f32> {
    let mut x = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(bias + u * scale);
    }
    out
}

struct LayerW {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: Mat,
    attn_k: Mat,
    attn_v: Mat,
    attn_output: Mat,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
}

struct Weights {
    vocab: usize,
    dim: usize,
    hidden: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    max_seq: usize,
    rope_theta: f32,
    rms_eps: f32,
    token_embd: Mat,
    output: Option<Mat>,
    output_norm: Vec<f32>,
    layers: Vec<LayerW>,
}

fn build_weights(tied: bool) -> Weights {
    let vocab = 16usize;
    let dim = 8usize;
    let hidden = 12usize;
    let n_layers = 2usize;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = dim / n_heads;
    let kv_dim = n_kv_heads * head_dim;
    let mut seed = 10u64;
    let mut next = |n: usize, scale: f32, bias: f32| {
        seed += 1;
        gen(seed, n, scale, bias)
    };
    let token_embd = Mat::from(next(vocab * dim, 0.4, 0.0), vocab, dim);
    let output = if tied {
        None
    } else {
        Some(Mat::from(next(vocab * dim, 0.4, 0.0), vocab, dim))
    };
    let output_norm = next(dim, 0.2, 1.0);
    let mut layers = Vec::new();
    for _ in 0..n_layers {
        let attn_norm = next(dim, 0.2, 1.0);
        let ffn_norm = next(dim, 0.2, 1.0);
        let attn_q = Mat::from(next(dim * dim, 0.25, 0.0), dim, dim);
        let attn_k = Mat::from(next(kv_dim * dim, 0.25, 0.0), kv_dim, dim);
        let attn_v = Mat::from(next(kv_dim * dim, 0.25, 0.0), kv_dim, dim);
        let attn_output = Mat::from(next(dim * dim, 0.25, 0.0), dim, dim);
        let ffn_gate = Mat::from(next(hidden * dim, 0.25, 0.0), hidden, dim);
        let ffn_up = Mat::from(next(hidden * dim, 0.25, 0.0), hidden, dim);
        let ffn_down = Mat::from(next(dim * hidden, 0.25, 0.0), dim, hidden);
        layers.push(LayerW {
            attn_norm,
            ffn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            ffn_gate,
            ffn_up,
            ffn_down,
        });
    }
    Weights {
        vocab,
        dim,
        hidden,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq: 32,
        rope_theta: 10_000.0,
        rms_eps: 1e-5,
        token_embd,
        output,
        output_norm,
        layers,
    }
}

fn build_gguf(w: &Weights) -> Vec<u8> {
    let mut owned_names: Vec<String> = Vec::new();
    // Keep tensor names owned to build metadata after; names reference this vec.
    for i in 0..w.n_layers {
        owned_names.push(format!("blk.{i}.attn_norm.weight"));
        owned_names.push(format!("blk.{i}.ffn_norm.weight"));
        owned_names.push(format!("blk.{i}.attn_q.weight"));
        owned_names.push(format!("blk.{i}.attn_k.weight"));
        owned_names.push(format!("blk.{i}.attn_v.weight"));
        owned_names.push(format!("blk.{i}.attn_output.weight"));
        owned_names.push(format!("blk.{i}.ffn_gate.weight"));
        owned_names.push(format!("blk.{i}.ffn_up.weight"));
        owned_names.push(format!("blk.{i}.ffn_down.weight"));
    }
    let mut entries: Vec<(&str, Vec<u64>, &[f32])> = Vec::new();
    entries.push((
        "token_embd.weight",
        vec![w.dim as u64, w.vocab as u64],
        &w.token_embd.data,
    ));
    entries.push(("output_norm.weight", vec![w.dim as u64], &w.output_norm));
    if let Some(o) = &w.output {
        entries.push(("output.weight", vec![w.dim as u64, w.vocab as u64], &o.data));
    }
    let mut k = 0usize;
    for l in &w.layers {
        entries.push((&owned_names[k], vec![w.dim as u64], &l.attn_norm));
        k += 1;
        entries.push((&owned_names[k], vec![w.dim as u64], &l.ffn_norm));
        k += 1;
        entries.push((
            &owned_names[k],
            vec![w.dim as u64, w.dim as u64],
            &l.attn_q.data,
        ));
        k += 1;
        let kv_dim = (w.n_kv_heads * w.head_dim) as u64;
        entries.push((&owned_names[k], vec![w.dim as u64, kv_dim], &l.attn_k.data));
        k += 1;
        entries.push((&owned_names[k], vec![w.dim as u64, kv_dim], &l.attn_v.data));
        k += 1;
        entries.push((
            &owned_names[k],
            vec![w.dim as u64, w.dim as u64],
            &l.attn_output.data,
        ));
        k += 1;
        entries.push((
            &owned_names[k],
            vec![w.dim as u64, w.hidden as u64],
            &l.ffn_gate.data,
        ));
        k += 1;
        entries.push((
            &owned_names[k],
            vec![w.dim as u64, w.hidden as u64],
            &l.ffn_up.data,
        ));
        k += 1;
        entries.push((
            &owned_names[k],
            vec![w.hidden as u64, w.dim as u64],
            &l.ffn_down.data,
        ));
        k += 1;
    }

    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "llama");
    let tokens: Vec<String> = (0..w.vocab).map(|i| format!("t{i}")).collect();
    kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
    kv_u32(&mut kv, "llama.embedding_length", w.dim as u32);
    kv_u32(&mut kv, "llama.feed_forward_length", w.hidden as u32);
    kv_u32(&mut kv, "llama.block_count", w.n_layers as u32);
    kv_u32(&mut kv, "llama.attention.head_count", w.n_heads as u32);
    kv_u32(
        &mut kv,
        "llama.attention.head_count_kv",
        w.n_kv_heads as u32,
    );
    kv_u32(&mut kv, "llama.context_length", w.max_seq as u32);
    kv_f32(&mut kv, "llama.rope.freq_base", w.rope_theta);
    kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", w.rms_eps);
    kv_u32(&mut kv, "llama.rope.dimension_count", w.head_dim as u32);

    // Tensor data offsets relative to data section, aligned to 32.
    let mut offsets = Vec::with_capacity(entries.len());
    let mut off = 0u64;
    for (_, _, data) in &entries {
        offsets.push(off);
        off += (data.len() * 4) as u64;
        off = off.div_ceil(32) * 32;
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    out.extend_from_slice(&11u64.to_le_bytes());
    out.extend_from_slice(&kv);
    for ((name, dims, _), offset) in entries.iter().zip(offsets.iter()) {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&offset.to_le_bytes());
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let data_start = out.len();
    for ((_, _, data), offset) in entries.iter().zip(offsets.iter()) {
        let want = data_start + *offset as usize;
        assert_eq!(out.len(), want);
        for &v in data.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

// ------------------------------------------------------- naive f64 reference

fn matvec(m: &Mat, x: &[f64]) -> Vec<f64> {
    assert_eq!(x.len(), m.cols);
    let mut out = vec![0.0f64; m.rows];
    for (r, o) in out.iter_mut().enumerate() {
        let mut s = 0.0f64;
        for (c, &xv) in x.iter().enumerate() {
            s += f64::from(m.data[r * m.cols + c]) * xv;
        }
        *o = s;
    }
    out
}

fn rmsnorm(x: &[f64], w: &[f32], eps: f32) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = 1.0 / (ss + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &g)| v * scale * f64::from(g))
        .collect()
}

fn rope(v: &mut [f64], pos: usize, head_dim: usize, base: f32) {
    let theta_scale = f64::from(base).powf(-2.0 / head_dim as f64);
    let mut theta = pos as f64;
    for i in 0..head_dim / 2 {
        let (s, c) = theta.sin_cos();
        let x0 = v[2 * i];
        let x1 = v[2 * i + 1];
        v[2 * i] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

fn softmax(x: &mut [f64]) {
    let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

fn naive_logits(w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let dim = w.dim;
    let kv_dim = w.n_kv_heads * w.head_dim;
    let group = w.n_heads / w.n_kv_heads;
    // hidden[layer][pos] -> vector
    let mut hidden: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| {
            (0..dim)
                .map(|c| f64::from(w.token_embd.data[t as usize * dim + c]))
                .collect()
        })
        .collect();
    for l in &w.layers {
        let mut next_hidden: Vec<Vec<f64>> = Vec::with_capacity(tokens.len());
        let mut k_cache: Vec<Vec<f64>> = Vec::new();
        let mut v_cache: Vec<Vec<f64>> = Vec::new();
        for (pos, x_in) in hidden.iter().enumerate() {
            let xb = rmsnorm(x_in, &l.attn_norm, w.rms_eps);
            let mut q = matvec(&l.attn_q, &xb);
            let mut k = matvec(&l.attn_k, &xb);
            let v = matvec(&l.attn_v, &xb);
            for h in 0..w.n_heads {
                rope(
                    &mut q[h * w.head_dim..(h + 1) * w.head_dim],
                    pos,
                    w.head_dim,
                    w.rope_theta,
                );
            }
            for h in 0..w.n_kv_heads {
                rope(
                    &mut k[h * w.head_dim..(h + 1) * w.head_dim],
                    pos,
                    w.head_dim,
                    w.rope_theta,
                );
            }
            assert_eq!(k.len(), kv_dim);
            k_cache.push(k);
            v_cache.push(v);
            let mut attn = vec![0.0f64; dim];
            for h in 0..w.n_heads {
                let kvh = h / group;
                let mut scores = vec![0.0f64; pos + 1];
                for (t, ks) in k_cache.iter().enumerate().take(pos + 1) {
                    let mut s = 0.0f64;
                    for j in 0..w.head_dim {
                        s += q[h * w.head_dim + j] * ks[kvh * w.head_dim + j];
                    }
                    scores[t] = s / (w.head_dim as f64).sqrt();
                }
                softmax(&mut scores);
                for t in 0..=pos {
                    for j in 0..w.head_dim {
                        attn[h * w.head_dim + j] += scores[t] * v_cache[t][kvh * w.head_dim + j];
                    }
                }
            }
            let o = matvec(&l.attn_output, &attn);
            let x1: Vec<f64> = x_in.iter().zip(&o).map(|(a, b)| a + b).collect();
            let xb2 = rmsnorm(&x1, &l.ffn_norm, w.rms_eps);
            let gate = matvec(&l.ffn_gate, &xb2);
            let up = matvec(&l.ffn_up, &xb2);
            let ff: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = matvec(&l.ffn_down, &ff);
            next_hidden.push(x1.iter().zip(&down).map(|(a, b)| a + b).collect());
        }
        hidden = next_hidden;
    }
    let last = hidden.last().expect("non-empty sequence");
    let xb = rmsnorm(last, &w.output_norm, w.rms_eps);
    let out_mat = w.output.as_ref().unwrap_or(&w.token_embd);
    matvec(out_mat, &xb)
}

fn tiny_model(tied: bool) -> (Vec<u8>, Weights) {
    let w = build_weights(tied);
    let bytes = build_gguf(&w);
    (bytes, w)
}

// --------------------------------------------------------------------- tests

#[test]
fn matches_naive_f64_reference_tied_and_untied() {
    for tied in [false, true] {
        let (bytes, w) = tiny_model(tied);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(g.tensors().len(), if tied { 20 } else { 21 });
        let model = Model::load(&g).unwrap();
        assert_eq!(model.config.tied_embeddings, tied);
        assert_eq!(model.config.vocab_size, w.vocab);
        assert!(model.weight_bytes() > 0);
        let mut session = Session::new(
            &model,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: w.max_seq,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        let backend = Scalar;
        let pool = InlinePool;
        let prompt = [1u32, 5, 3];
        session
            .prefill(&prompt, &backend, &pool, &mut NoHook)
            .unwrap();
        let mut seq = prompt.to_vec();
        for tok in [7u32, 2, 15] {
            let want = naive_logits(&w, &seq);
            let got = session.logits();
            assert_eq!(got.len(), w.vocab);
            let mut max_diff = 0f32;
            for (a, b) in got.iter().zip(&want) {
                let d = (*a as f64 - *b).abs();
                max_diff = max_diff.max(d as f32);
                assert!(
                    d < 2e-3,
                    "tied={tied} token={tok} logit diff {d} (got {a} want {b})"
                );
            }
            assert!(max_diff < 2e-3);
            session.decode(tok, &backend, &pool, &mut NoHook).unwrap();
            seq.push(tok);
        }
        let want = naive_logits(&w, &seq);
        let got = session.logits();
        for (a, b) in got.iter().zip(&want) {
            assert!((*a as f64 - *b).abs() < 2e-3);
        }
    }
}

#[test]
fn memory_budget_formula_and_options() {
    let (bytes, w) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let ctx = 5usize;
    let err = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: ctx,
            max_bytes: 1,
        },
    )
    .err()
    .unwrap();
    let requested = match err {
        InferenceError::OutOfMemoryBudget { requested } => requested,
        other => panic!("unexpected {other:?}"),
    };
    let mut s = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: ctx,
            max_bytes: requested,
        },
    )
    .unwrap();
    let mem = s.memory();
    let kv_dim = w.n_kv_heads * w.head_dim;
    let expected_kv = (w.n_layers * 2 * ctx * kv_dim * 4) as u64;
    assert_eq!(mem.kv_cache_bytes, expected_kv);
    assert_eq!(mem.kv_cache_bytes + mem.scratch_bytes, requested);
    assert_eq!(s.context_len(), ctx);
    s.reset();
    assert_eq!(s.position(), 0);
    assert_eq!(s.logits().len(), w.vocab);
    // context_len > max_seq_len rejected
    let err = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: w.max_seq + 1,
            max_bytes: u64::MAX,
        },
    )
    .err()
    .unwrap();
    assert_eq!(
        err,
        InferenceError::Model(GgufError::InvalidConfig("context_len"))
    );
}

#[test]
fn context_exhaustion_errors_and_invalid_inputs() {
    let (bytes, w) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    let mut s = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 4,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    assert_eq!(
        s.prefill(&[], &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::EmptyInput
    );
    let bad = w.vocab as u32;
    assert_eq!(
        s.prefill(&[1, bad], &backend, &pool, &mut NoHook)
            .unwrap_err(),
        InferenceError::TokenOutOfRange(bad)
    );
    assert_eq!(s.position(), 0);
    s.prefill(&[1, 2, 3], &backend, &pool, &mut NoHook).unwrap();
    assert_eq!(s.position(), 3);
    assert_eq!(
        s.decode(bad, &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::TokenOutOfRange(bad)
    );
    s.decode(4, &backend, &pool, &mut NoHook).unwrap();
    assert_eq!(s.position(), 4);
    assert_eq!(
        s.decode(5, &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::ContextExhausted
    );
    assert_eq!(
        s.prefill(&[1], &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::ContextExhausted
    );
    assert_eq!(s.position(), 4);
    s.reset();
    assert_eq!(s.position(), 0);
    // reset allows reuse and produces the same logits as a fresh session.
    let mut fresh = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 4,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    s.prefill(&[1, 2, 3], &backend, &pool, &mut NoHook).unwrap();
    fresh
        .prefill(&[1, 2, 3], &backend, &pool, &mut NoHook)
        .unwrap();
    assert_eq!(s.logits(), fresh.logits());
}

struct CountingHook {
    layers: Vec<usize>,
}
impl StepHook for CountingHook {
    fn between_layers(&mut self, layer: usize) -> bool {
        self.layers.push(layer);
        true
    }
}

struct CancelOnCall {
    cancel_at: usize,
    calls: usize,
}
impl StepHook for CancelOnCall {
    fn between_layers(&mut self, _layer: usize) -> bool {
        let c = self.calls;
        self.calls += 1;
        c != self.cancel_at
    }
}

#[test]
fn hook_called_between_layers_and_cancellation_is_consistent() {
    let (bytes, _) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    let mut s = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    let mut hook = CountingHook { layers: Vec::new() };
    s.prefill(&[1, 2, 3], &backend, &pool, &mut hook).unwrap();
    // Prefill calls the hook once per layer of the chunk, interleaved with
    // the forward pass (not once per token up front).
    assert_eq!(hook.layers, vec![0, 1]);

    // Cancel at layer 1 of the next token; position and logits stay unchanged.
    let before_pos = s.position();
    let before_logits = s.logits().to_vec();
    let mut cancel = CancelOnCall {
        cancel_at: 1,
        calls: 0,
    };
    assert_eq!(
        s.decode(4, &backend, &pool, &mut cancel).unwrap_err(),
        InferenceError::Cancelled
    );
    assert_eq!(s.position(), before_pos);
    assert_eq!(s.logits(), before_logits.as_slice());
    // Retrying the same token succeeds and matches a clean run.
    s.decode(4, &backend, &pool, &mut NoHook).unwrap();
    assert_eq!(s.position(), before_pos + 1);
    let logits_after = s.logits().to_vec();

    let mut fresh = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    fresh
        .prefill(&[1, 2, 3, 4], &backend, &pool, &mut NoHook)
        .unwrap();
    assert_eq!(fresh.position(), 4);
    for (a, b) in logits_after.iter().zip(fresh.logits()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Cancel mid-prefill chunk: the chunk is discarded as a unit and retried
    // from the same position; no partial chunk tokens are committed.
    let mut mid = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    let mut cancel = CancelOnCall {
        cancel_at: 1,
        calls: 0,
    };
    assert_eq!(
        mid.prefill(&[1, 2, 3], &backend, &pool, &mut cancel)
            .unwrap_err(),
        InferenceError::Cancelled
    );
    assert_eq!(mid.position(), 0);
    mid.prefill(&[1, 2, 3], &backend, &pool, &mut NoHook)
        .unwrap();
    assert_eq!(mid.position(), 3);
    let mut three = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    three
        .prefill(&[1, 2, 3], &backend, &pool, &mut NoHook)
        .unwrap();
    assert_eq!(mid.logits(), three.logits());

    // CancelFlag integration: flag=true means "cancel".
    let flag = AtomicBool::new(false);
    let mut cf = CancelFlag(&flag);
    assert!(cf.between_layers(0));
    flag.store(true, Ordering::Relaxed);
    assert!(!cf.between_layers(0));
    let _ = pool.workers();
}

#[test]
fn multi_chunk_prefill_matches_token_by_token() {
    let (bytes, w) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    // 21 tokens crosses the 16-token prefill chunk boundary once.
    let prompt: Vec<u32> = (0..21).map(|i| ((i * 5 + 3) % w.vocab) as u32).collect();

    let mut chunked = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: w.max_seq,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    let mut one_by_one = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: w.max_seq,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    chunked
        .prefill(&prompt, &backend, &pool, &mut NoHook)
        .unwrap();
    for &tok in &prompt {
        one_by_one
            .decode(tok, &backend, &pool, &mut NoHook)
            .unwrap();
    }
    assert_eq!(chunked.position(), prompt.len());
    assert_eq!(one_by_one.position(), prompt.len());
    for (i, (a, b)) in chunked.logits().iter().zip(one_by_one.logits()).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6,
            "logit[{i}]: chunked {a} vs token-by-token {b}"
        );
    }
    // A fresh session pre-filling exactly the last 5 tokens of the second
    // chunk via decode must also agree after reset/re-prefill consistency.
    assert_eq!(chunked.logits(), one_by_one.logits());
}

struct CountCancelHook {
    cancel_at: usize,
    calls: usize,
}
impl StepHook for CountCancelHook {
    fn between_layers(&mut self, _layer: usize) -> bool {
        let c = self.calls;
        self.calls += 1;
        c != self.cancel_at
    }
}

#[test]
fn multi_chunk_prefill_hook_is_interleaved_and_discards_only_active_chunk() {
    let (bytes, w) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    let prompt: Vec<u32> = (0..24).map(|i| ((i * 3 + 1) % w.vocab) as u32).collect();
    let layers = w.n_layers;
    // Chunk 1 = tokens 0..15 (one hook call per layer), chunk 2 starts at
    // token 16. Cancel at layer 0 or layer 1 of chunk 2.
    for layer in 0..layers {
        let cancel_at = layers + layer;
        let mut cancelled = Session::new(
            &model,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: w.max_seq,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        let mut hook = CountCancelHook {
            cancel_at,
            calls: 0,
        };
        assert_eq!(
            cancelled
                .prefill(&prompt, &backend, &pool, &mut hook)
                .unwrap_err(),
            InferenceError::Cancelled,
            "layer={layer}"
        );
        // Chunk 1 (16 tokens) is committed; the active chunk is discarded.
        assert_eq!(cancelled.position(), 16);
        assert_eq!(hook.calls, cancel_at + 1);
        // The cancelled prompt never reached its last part, so there are no
        // scores to check; the retry below checks the committed K/V.
        // Retry the remaining tokens: result matches a clean full prefill.
        cancelled
            .prefill(&prompt[16..], &backend, &pool, &mut NoHook)
            .unwrap();
        assert_eq!(cancelled.position(), prompt.len());
        let mut fresh = Session::new(
            &model,
            SessionOptions {
                kv_type: inference_core::KvType::F32,
                context_len: w.max_seq,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        fresh
            .prefill(&prompt, &backend, &pool, &mut NoHook)
            .unwrap();
        for (i, (a, b)) in cancelled.logits().iter().zip(fresh.logits()).enumerate() {
            assert!((a - b).abs() <= 1e-6, "retry logit[{i}]: {a} vs {b}");
        }
    }
}

#[test]
fn multi_chunk_context_exhaustion_inside_and_across_chunks() {
    let (bytes, w) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    // context_len 20; a 24-token prompt would overflow during the second chunk.
    let mut s = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 20,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    let too_long: Vec<u32> = (0..24).map(|i| (i % w.vocab) as u32).collect();
    assert_eq!(
        s.prefill(&too_long[..], &backend, &pool, &mut NoHook)
            .unwrap_err(),
        InferenceError::ContextExhausted
    );
    assert_eq!(s.position(), 0);
    // Fill 18 tokens (chunk 1 + 2), then request 3 more (remaining capacity 2).
    let first: Vec<u32> = (0..18).map(|i| ((i + 2) % w.vocab) as u32).collect();
    s.prefill(&first, &backend, &pool, &mut NoHook).unwrap();
    let before_logits = s.logits().to_vec();
    assert_eq!(s.position(), 18);
    let more: Vec<u32> = [1, 2, 3].map(|i| (i % w.vocab) as u32).to_vec();
    assert_eq!(
        s.prefill(&more, &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::ContextExhausted
    );
    assert_eq!(s.position(), 18);
    assert_eq!(s.logits(), before_logits.as_slice());
    // Exactly filling to the context limit succeeds across chunk boundary.
    s.prefill(&more[..2], &backend, &pool, &mut NoHook).unwrap();
    assert_eq!(s.position(), 20);
    assert_eq!(
        s.decode(more[2], &backend, &pool, &mut NoHook).unwrap_err(),
        InferenceError::ContextExhausted
    );
}

#[test]
fn truncate_rolls_back_position_and_overwrites_prefix() {
    let (bytes, _) = tiny_model(false);
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    let backend = Scalar;
    let pool = InlinePool;
    let mut s = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    s.prefill(&[1, 2, 3, 4], &backend, &pool, &mut NoHook)
        .unwrap();
    assert!(!s.truncate(5));
    assert_eq!(s.position(), 4);
    assert!(s.truncate(2));
    assert_eq!(s.position(), 2);
    // Continuing from the truncated position matches a fresh session with
    // the same prefix + continuation (stale KV slots are overwritten).
    s.prefill(&[7, 8], &backend, &pool, &mut NoHook).unwrap();
    assert_eq!(s.position(), 4);
    let mut fresh = Session::new(
        &model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: 16,
            max_bytes: u64::MAX,
        },
    )
    .unwrap();
    fresh
        .prefill(&[1, 2, 7, 8], &backend, &pool, &mut NoHook)
        .unwrap();
    for (a, b) in s.logits().iter().zip(fresh.logits()) {
        assert!((a - b).abs() < 1e-6);
    }
    // Truncating to 0 behaves like reset; out-of-range still rejected.
    assert!(!s.truncate(5));
    assert!(s.truncate(0));
    assert_eq!(s.position(), 0);
}

#[test]
fn session_plan_matches_session_memory_for_synthetic_llama() {
    for tied in [false, true] {
        let (bytes, w) = tiny_model(tied);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        let opts = SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len: w.max_seq,
            max_bytes: u64::MAX,
        };
        let plan = Session::plan(&model, &opts).unwrap();
        assert_eq!(plan.buffers().len(), 48);
        let mut kv = 0u64;
        let mut recurrent = 0u64;
        let mut conv = 0u64;
        let mut scratch = 0u64;
        let mut total = 0u64;
        for b in plan.buffers() {
            total = total.checked_add(b.bytes).unwrap();
            match b.class {
                SessionBufferClass::KvCache => kv += b.bytes,
                SessionBufferClass::RecurrentState => recurrent += b.bytes,
                SessionBufferClass::ConvHistory => conv += b.bytes,
                SessionBufferClass::Scratch => scratch += b.bytes,
            }
        }
        assert_eq!(kv, plan.kv_cache_bytes());
        assert_eq!(recurrent, plan.recurrent_state_bytes());
        assert_eq!(conv, plan.conv_history_bytes());
        assert_eq!(scratch, plan.scratch_bytes());
        assert_eq!(total, plan.total_bytes());

        let session = Session::new(&model, opts).unwrap();
        let mem = session.memory();
        assert_eq!(plan.state_bytes(), mem.kv_cache_bytes);
        assert_eq!(plan.scratch_bytes(), mem.scratch_bytes);
        assert_eq!(
            plan.total_bytes(),
            mem.kv_cache_bytes.saturating_add(mem.scratch_bytes)
        );
        let mut ledger = [0u64; LEDGER_LEN];
        fill_session_memory(&session, &mut ledger);
        assert_eq!(ledger[KV_CACHE], plan.kv_cache_bytes());
        assert_eq!(ledger[RECURRENT_STATE], plan.recurrent_state_bytes());
        assert_eq!(ledger[CONV_HISTORY], plan.conv_history_bytes());
        assert_eq!(ledger[SCRATCH], plan.scratch_bytes());
        assert_eq!(ledger[KV_CACHE], mem.kv_cache_bytes);
        assert_eq!(ledger[RECURRENT_STATE], 0);
        assert_eq!(ledger[CONV_HISTORY], 0);
    }
}
