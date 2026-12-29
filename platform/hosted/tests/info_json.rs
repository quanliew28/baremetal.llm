//! `bmllm info --json` emits a machine-readable manifest. The GGUF is built in
//! memory (adapted from `crates/benchmark/tests`), so no model file is needed.

use std::process::Command;

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn push_kv_header(out: &mut Vec<u8>, key: &str, ty: u32) {
    push_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}
fn push_str_kv(out: &mut Vec<u8>, key: &str, val: &str) {
    push_kv_header(out, key, 8);
    push_str(out, val);
}
fn push_u32_kv(out: &mut Vec<u8>, key: &str, val: u32) {
    push_kv_header(out, key, 4);
    out.extend_from_slice(&val.to_le_bytes());
}
fn push_f32_kv(out: &mut Vec<u8>, key: &str, val: f32) {
    push_kv_header(out, key, 6);
    out.extend_from_slice(&val.to_le_bytes());
}
fn push_tokens_kv(out: &mut Vec<u8>, vals: &[&str]) {
    push_kv_header(out, "tokenizer.ggml.tokens", 9);
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}

/// dim=2, hidden=4, 1 layer, vocab=4, tied embeddings, all F32.
fn tiny_gguf() -> Vec<u8> {
    struct T {
        name: &'static str,
        dims: [u64; 2],
        n_dims: u32,
        fill: f32,
    }
    let tensors = [
        T {
            name: "token_embd.weight",
            dims: [2, 4],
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
    let mut kv = Vec::new();
    push_str_kv(&mut kv, "general.architecture", "llama");
    push_tokens_kv(&mut kv, &["<unk>", "<s>", "</s>", "a"]);
    push_str_kv(&mut kv, "tokenizer.ggml.model", "llama");
    push_u32_kv(&mut kv, "llama.embedding_length", 2);
    push_u32_kv(&mut kv, "llama.feed_forward_length", 4);
    push_u32_kv(&mut kv, "llama.block_count", 1);
    push_u32_kv(&mut kv, "llama.attention.head_count", 1);
    push_u32_kv(&mut kv, "llama.attention.head_count_kv", 1);
    push_u32_kv(&mut kv, "llama.context_length", 128);
    push_f32_kv(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    push_u32_kv(&mut kv, "llama.rope.dimension_count", 2);
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&11u64.to_le_bytes());
    out.extend_from_slice(&kv);
    let mut offset = 0u64;
    let mut sizes = Vec::new();
    for t in &tensors {
        push_str(&mut out, t.name);
        out.extend_from_slice(&t.n_dims.to_le_bytes());
        for d in t.dims.iter().take(t.n_dims as usize) {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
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
        for _ in 0..elems {
            out.extend_from_slice(&fill.to_le_bytes());
        }
        let pad = (bytes as usize).next_multiple_of(32) - bytes as usize;
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    out
}

fn tmp_gguf(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("bmllm-info-json-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&p, tiny_gguf()).expect("write gguf");
    p
}

#[test]
fn info_json_emits_a_model_manifest() {
    let path = tmp_gguf("manifest");
    let out = Command::new(env!("CARGO_BIN_EXE_bmllm"))
        .arg("info")
        .arg("--json")
        .arg("--model")
        .arg(&path)
        .output()
        .expect("run bmllm");
    let _ = std::fs::remove_file(&path);
    assert!(out.status.success(), "{out:?}");

    let text = String::from_utf8(out.stdout).expect("utf8 stdout");
    let line = text.trim();
    assert!(
        line.starts_with('{') && line.ends_with('}'),
        "expected one JSON object: {line}"
    );
    // Container, metadata and tensor manifest (need only the GGUF parse).
    for needle in [
        "\"bmllm_version\":",
        "\"platform\":{",
        "\"cpu_features\":{",
        "\"gguf_version\":3",
        "\"gguf_alignment\":32",
        "\"architecture\":\"llama\"",
        "\"metadata_count\":11",
        "\"tensor_count\":11",
        "\"metadata\":[",
        "\"key\":\"general.architecture\",\"type\":\"str\",\"value\":\"llama\"",
        "\"key\":\"tokenizer.ggml.tokens\",\"type\":\"array\",\"elem_type\":\"str\",\"len\":4",
        "\"key\":\"tokenizer.ggml.model\",\"type\":\"str\",\"value\":\"llama\"",
        "\"key\":\"llama.block_count\",\"type\":\"u32\",\"value\":1",
        "\"tensors\":[",
        "\"name\":\"token_embd.weight\",\"type\":\"F32\",\"n_dims\":2,\"dims\":[2,4]",
    ] {
        assert!(line.contains(needle), "missing {needle}\nin: {line}");
    }
    // Best-effort config and tokenizer (this GGUF is a loadable llama model).
    for needle in [
        "\"config\":{\"vocab_size\":4,",
        "\"tied_embeddings\":",
        "\"weight_bytes\":",
        "\"tokenizer\":{\"model\":\"llama\",\"vocab_size\":4,",
        "\"add_bos\":true}",
    ] {
        assert!(line.contains(needle), "missing {needle}\nin: {line}");
    }
    assert!(
        !line.contains("\"config_error\""),
        "a valid llama model should not report a config error: {line}"
    );
}

#[test]
fn info_json_without_model_is_platform_only() {
    let out = Command::new(env!("CARGO_BIN_EXE_bmllm"))
        .arg("info")
        .arg("--json")
        .output()
        .expect("run bmllm");
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).expect("utf8 stdout");
    let line = text.trim();
    assert!(
        line.starts_with('{') && line.ends_with('}'),
        "expected one JSON object: {line}"
    );
    assert!(line.contains("\"platform\":{"), "missing platform: {line}");
    assert!(
        !line.contains("\"model\":"),
        "no model given, so no model block: {line}"
    );
}
