mod support;

use model_format::{Gguf, Limits, Qwen35Config};
use model_store::{estimate, inspect_bytes, InspectLimits, RuntimeConfig};
use support::{push_f32_kv, push_str, push_str_array_kv, push_str_kv, push_u32_kv};

struct QwenSpec {
    omit_tensor: Option<&'static str>,
    recurrent: Option<Vec<bool>>,
}

impl Default for QwenSpec {
    fn default() -> Self {
        Self {
            omit_tensor: None,
            recurrent: Some(vec![true, false, false]),
        }
    }
}

fn push_bool_array(out: &mut Vec<u8>, key: &str, vals: &[bool]) {
    support::push_key(out, key, 9);
    out.extend_from_slice(&7u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.push(u8::from(v));
    }
}
fn push_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
    support::push_key(out, key, 9);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn push_tensor_info(out: &mut Vec<u8>, name: &str, dims: &[u64], offset: u64) {
    push_str(out, name);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // F32
    out.extend_from_slice(&offset.to_le_bytes());
}

/// Tiny valid qwen35 GGUF matching model-format's fixture geometry.
fn synthetic_qwen35(spec: &QwenSpec) -> Vec<u8> {
    let dim: u64 = 8;
    let hidden: u64 = 16;
    let vocab: u64 = 4;
    let n_layers_all: u64 = 3;
    let nextn: u64 = 1;
    let n_heads: u64 = 2;
    let n_kv: u64 = 1;
    let head_dim: u64 = 4;
    let rope_dims: u64 = 2;
    let ctx: u64 = 64;
    let conv_kernel: u64 = 2;
    let state: u64 = 4;
    let groups: u64 = 2;
    let v_heads: u64 = 2;
    let inner: u64 = 8;
    let n_layers = (n_layers_all - nextn) as usize;
    let rec = spec
        .recurrent
        .clone()
        .unwrap_or_else(|| vec![true, false, false]);
    let key_dim = groups * state;
    let conv_channels = 2 * key_dim + inner;
    let qkv_rows = 2 * key_dim + 2 * inner;
    let attention_span = n_heads * head_dim;
    let kv_dim = n_kv * head_dim;

    let mut meta = Vec::new();
    let mut count = 0u64;
    let mut add = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut meta);
        count += 1;
    };
    add(&mut |b| push_str_kv(b, "general.architecture", "qwen35"));
    add(&mut |b| push_u32_kv(b, "qwen35.block_count", n_layers_all as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.nextn_predict_layers", nextn as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.embedding_length", dim as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.feed_forward_length", hidden as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.head_count", 2));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.head_count_kv", 1));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.key_length", head_dim as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.value_length", head_dim as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.rope.dimension_count", rope_dims as u32));
    add(&mut |b| push_i32_array(b, "qwen35.rope.dimension_sections", &[1, 0, 0, 0]));
    add(&mut |b| push_f32_kv(b, "qwen35.rope.freq_base", 1e6));
    add(&mut |b| push_f32_kv(b, "qwen35.attention.layer_norm_rms_epsilon", 1e-6));
    add(&mut |b| push_u32_kv(b, "qwen35.context_length", ctx as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.conv_kernel", conv_kernel as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.state_size", state as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.group_count", groups as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.time_step_rank", v_heads as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.inner_size", inner as u32));
    add(&mut |b| push_bool_array(b, "qwen35.attention.recurrent_layers", &rec));
    add(&mut |b| push_u32_kv(b, "qwen35.full_attention_interval", 4));
    add(&mut |b| push_str_array_kv(b, "tokenizer.ggml.tokens", &["t0", "t1", "t2", "t3"]));
    add(&mut |b| push_str_kv(b, "tokenizer.ggml.model", "gpt2"));

    let mut shapes: Vec<(String, Vec<u64>)> = Vec::new();
    shapes.push(("token_embd.weight".into(), vec![dim, vocab]));
    shapes.push(("output_norm.weight".into(), vec![dim]));
    for (layer, &is_rec) in rec.iter().enumerate().take(n_layers) {
        let p = format!("blk.{layer}.");
        shapes.push((format!("{p}attn_norm.weight"), vec![dim]));
        shapes.push((format!("{p}post_attention_norm.weight"), vec![dim]));
        shapes.push((format!("{p}ffn_gate.weight"), vec![dim, hidden]));
        shapes.push((format!("{p}ffn_up.weight"), vec![dim, hidden]));
        shapes.push((format!("{p}ffn_down.weight"), vec![hidden, dim]));
        if is_rec {
            shapes.push((format!("{p}attn_qkv_gate.weight"), vec![dim, qkv_rows]));
            shapes.push((
                format!("{p}ssm_conv1d.weight"),
                vec![conv_kernel, conv_channels],
            ));
            shapes.push((format!("{p}ssm_a"), vec![v_heads]));
            shapes.push((format!("{p}ssm_dt.bias"), vec![v_heads]));
            shapes.push((format!("{p}ssm_beta_alpha.weight"), vec![dim, 2 * v_heads]));
            shapes.push((format!("{p}ssm_norm.weight"), vec![state]));
            shapes.push((format!("{p}ssm_out.weight"), vec![inner, dim]));
        } else {
            shapes.push((format!("{p}attn_q.weight"), vec![dim, 2 * attention_span]));
            shapes.push((format!("{p}attn_k.weight"), vec![dim, kv_dim]));
            shapes.push((format!("{p}attn_v.weight"), vec![dim, kv_dim]));
            shapes.push((format!("{p}attn_q_norm.weight"), vec![head_dim]));
            shapes.push((format!("{p}attn_k_norm.weight"), vec![head_dim]));
            shapes.push((format!("{p}attn_output.weight"), vec![attention_span, dim]));
        }
    }
    if let Some(omit) = spec.omit_tensor {
        shapes.retain(|(n, _)| n != omit);
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(shapes.len() as u64).to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&meta);
    let mut offset = 0u64;
    let mut datas: Vec<Vec<u8>> = Vec::new();
    for (name, dims) in &shapes {
        push_tensor_info(&mut out, name, dims, offset);
        let elems: u64 = dims.iter().product();
        let len = (elems * 4) as usize;
        let padded = (len + 31) & !31;
        let mut bytes = vec![0u8; len];
        bytes.resize(padded, 0);
        datas.push(bytes);
        offset += padded as u64;
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for data in datas {
        out.extend_from_slice(&data);
    }
    out
}

#[test]
fn inspect_qwen35_valid_and_malformed_headers() {
    let bytes = synthetic_qwen35(&QwenSpec::default());
    // Sanity: model-format accepts the same fixture.
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let cfg = Qwen35Config::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layers, 2);
    let info = inspect_bytes(&bytes, &InspectLimits::default()).unwrap();
    assert_eq!(info.arch.as_deref(), Some("qwen35"));
    assert!(info.supported, "reason={:?}", info.unsupported_reason);
    assert_eq!(info.layers, Some(2));
    assert_eq!(info.deltanet_layers, Some(1));
    assert_eq!(info.attention_layers, Some(1));
    assert_eq!(info.n_heads, Some(2));
    assert_eq!(info.n_kv_heads, Some(1));
    assert_eq!(info.head_dim, Some(4));
    assert_eq!(info.vocab, Some(4));
    assert_eq!(info.context_len, Some(64));
    assert_eq!(info.ssm_conv_kernel, Some(2));
    assert_eq!(info.ssm_state_size, Some(4));
    assert_eq!(info.ssm_groups, Some(2));
    assert_eq!(info.ssm_v_heads, Some(2));
    assert_eq!(info.ssm_inner, Some(8));
    let est = estimate(&info, &RuntimeConfig::new(32, 0)).unwrap();
    assert!(est.kv_cache > 0 && est.runtime_buffers > 0 && est.total > est.weights);

    // Missing a required trunk tensor -> from_gguf fails -> supported=false.
    let bad = synthetic_qwen35(&QwenSpec {
        omit_tensor: Some("blk.0.ssm_norm.weight"),
        ..QwenSpec::default()
    });
    let info = inspect_bytes(&bad, &InspectLimits::default()).unwrap();
    assert_eq!(info.arch.as_deref(), Some("qwen35"));
    assert!(!info.supported);
    assert_eq!(info.unsupported_reason, Some("missing tensor"));
}

#[test]
fn inspect_real_qwen35_header() {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/qwen3.5-0.8b-q4_0.gguf");
    let Ok(bytes) = std::fs::read(&path) else {
        if std::env::var("BMLLM_REQUIRE_MODELS").is_ok_and(|v| v == "1") {
            panic!("missing qwen35 model for inspect test: {}", path.display());
        }
        eprintln!(
            "skipping real qwen35 inspect test: {} missing",
            path.display()
        );
        return;
    };
    let info = inspect_bytes(&bytes, &InspectLimits::default()).unwrap();
    assert_eq!(info.arch.as_deref(), Some("qwen35"));
    assert!(info.supported, "reason={:?}", info.unsupported_reason);
    assert_eq!(info.layers, Some(24));
    assert_eq!(info.deltanet_layers, Some(18));
    assert_eq!(info.attention_layers, Some(6));
    assert_eq!(info.embedding, Some(1024));
    assert_eq!(info.hidden_dim, Some(3584));
    assert_eq!(info.n_heads, Some(8));
    assert_eq!(info.n_kv_heads, Some(2));
    assert_eq!(info.head_dim, Some(256));
    assert_eq!(info.vocab, Some(248_320));
    assert_eq!(info.tokenizer_merges, Some(247_587));
    assert_eq!(info.context_len, Some(262_144));
    assert_eq!(info.ssm_conv_kernel, Some(4));
    assert_eq!(info.ssm_state_size, Some(128));
    assert_eq!(info.ssm_groups, Some(16));
    assert_eq!(info.ssm_v_heads, Some(16));
    assert_eq!(info.ssm_inner, Some(2048));
    assert_eq!(info.quant, "Q4_0");
    let est = estimate(&info, &RuntimeConfig::new(2048, 0)).unwrap();
    assert!(est.total > info.file_size);
    assert!(est.tokenizer > 40_000_000);
}
