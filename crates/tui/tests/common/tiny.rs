//! A tiny synthetic model, shared by the engine's and the app's tests.
#![allow(dead_code)]

extern crate alloc;
use alloc::{format, string::String, vec, vec::Vec};

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kv_header(out: &mut Vec<u8>, key: &str, ty: u32) {
    push_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}
fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    kv_header(out, key, 8);
    push_str(out, val);
}
fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    kv_header(out, key, 4);
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    kv_header(out, key, 6);
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_bool(out: &mut Vec<u8>, key: &str, val: bool) {
    kv_header(out, key, 7);
    out.push(val as u8);
}
fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}
fn kv_f32_array(out: &mut Vec<u8>, key: &str, vals: &[f32]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn kv_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
    kv_header(out, key, 9);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub fn tiny_gguf() -> Vec<u8> {
    tiny_gguf_with_context(128)
}

pub fn tiny_gguf_with_context(context: u32) -> Vec<u8> {
    build(context, false)
}

/// The same model with weights that differ from element to element, so that
/// what it says depends on what it has read.
pub fn tiny_gguf_varied(context: u32) -> Vec<u8> {
    build(context, true)
}

fn build(context: u32, varied: bool) -> Vec<u8> {
    let mut toks: Vec<String> = [
        "a",
        "<s>",
        "</s>",
        "\u{2581}",
        "\u{2581}h",
        "\u{2581}he",
        "\u{2581}hel",
        "\u{2581}hell",
        "\u{2581}hello",
    ]
    .iter()
    .map(|s| String::from(*s))
    .collect();
    let mut kinds = vec![1i32, 3, 3, 1, 1, 1, 1, 1, 1];
    let mut scores = vec![0.0f32, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -2.0, -1.5];
    for b in 0..=255u16 {
        toks.push(format!("<0x{:02X}>", b));
        kinds.push(6);
        scores.push(0.0);
    }
    let vocab = toks.len();

    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "llama");
    kv_str(&mut kv, "tokenizer.ggml.model", "llama");
    kv_str_array(&mut kv, "tokenizer.ggml.tokens", &toks);
    kv_f32_array(&mut kv, "tokenizer.ggml.scores", &scores);
    kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &kinds);
    kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1);
    kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2);
    kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
    kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", false);
    kv_u32(&mut kv, "llama.embedding_length", 2);
    kv_u32(&mut kv, "llama.feed_forward_length", 4);
    kv_u32(&mut kv, "llama.block_count", 1);
    kv_u32(&mut kv, "llama.attention.head_count", 1);
    kv_u32(&mut kv, "llama.attention.head_count_kv", 1);
    kv_u32(&mut kv, "llama.context_length", context);
    kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_u32(&mut kv, "llama.rope.dimension_count", 2);

    struct T {
        name: &'static str,
        dims: [u64; 2],
        n_dims: u32,
        fill: f32,
    }
    let tensors = [
        T {
            name: "token_embd.weight",
            dims: [2, vocab as u64],
            n_dims: 2,
            fill: 0.02,
        },
        T {
            name: "output_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.attn_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.attn_q.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_k.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_v.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.attn_output.weight",
            dims: [2, 2],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_norm.weight",
            dims: [2, 0],
            n_dims: 1,
            fill: 1.0,
        },
        T {
            name: "blk.0.ffn_gate.weight",
            dims: [2, 4],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_up.weight",
            dims: [2, 4],
            n_dims: 2,
            fill: 0.03,
        },
        T {
            name: "blk.0.ffn_down.weight",
            dims: [4, 2],
            n_dims: 2,
            fill: 0.03,
        },
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&17u64.to_le_bytes());
    out.extend_from_slice(&kv);

    let mut offset = 0u64;
    let mut sizes = Vec::new();
    for t in &tensors {
        push_str(&mut out, t.name);
        out.extend_from_slice(&t.n_dims.to_le_bytes());
        for d in t.dims.iter().take(t.n_dims as usize) {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
        let elems: u64 = t.dims.iter().take(t.n_dims as usize).product();
        let bytes = elems * 4;
        sizes.push((elems, bytes, t.fill));
        offset = (offset + bytes).next_multiple_of(32);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for (elems, bytes, fill) in sizes {
        for i in 0..elems {
            let scale = match varied {
                true => ((i * 7919 + elems) % 23) as f32 - 11.0,
                false => 1.0,
            };
            out.extend_from_slice(&(fill * scale).to_le_bytes());
        }
        let pad = (bytes as usize).next_multiple_of(32) - bytes as usize;
        out.extend(core::iter::repeat_n(0u8, pad));
    }
    out
}
