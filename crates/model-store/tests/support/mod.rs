//! In-memory `FileStore` with read accounting, for tests and host tools.

#![allow(dead_code)]

pub mod rewrite;

use compute::GgmlType;
use model_format::{Gguf, Limits, MetaValue};

use std::collections::BTreeMap;
use std::string::{String, ToString};
use std::vec::Vec;
use storage_api::{validate_path, DirEntry, FileStore, StorageError, StoreInfo};

/// Flat map of path → bytes. Directories are implied by path prefixes.
#[derive(Debug, Default)]
pub struct MemFileStore {
    files: BTreeMap<String, Vec<u8>>,
    /// Total bytes returned by `read_at`.
    pub bytes_read: u64,
    /// Largest single `read_at` request length seen.
    pub max_read: usize,
    /// Number of `read_at` calls.
    pub read_calls: u64,
    pub read_limit: Option<usize>,
    pub max_end: u64,
}

impl MemFileStore {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn insert(&mut self, path: &str, data: Vec<u8>) {
        self.files.insert(path.to_string(), data);
    }
    #[allow(dead_code)]
    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(|v| v.as_slice())
    }
    #[allow(dead_code)]
    pub fn get_mut(&mut self, path: &str) -> Option<&mut Vec<u8>> {
        self.files.get_mut(path)
    }
    #[allow(dead_code)]
    pub fn reset_counters(&mut self) {
        self.bytes_read = 0;
        self.max_read = 0;
        self.read_calls = 0;
        self.max_end = 0;
    }
}

impl FileStore for MemFileStore {
    fn info(&mut self) -> StoreInfo {
        StoreInfo {
            total_bytes: None,
            free_bytes: None,
            read_only: false,
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        if !dir.is_empty() {
            validate_path(dir)?;
        }
        let prefix = if dir.is_empty() {
            String::new()
        } else {
            std::format!("{dir}/")
        };
        let mut out: Vec<DirEntry> = Vec::new();
        for (p, d) in &self.files {
            let Some(rest) = p.strip_prefix(prefix.as_str()) else {
                continue;
            };
            match rest.split_once('/') {
                Some((sub, _)) => {
                    if !out.iter().any(|e| e.name == sub) {
                        out.push(DirEntry {
                            name: sub.to_string(),
                            size: 0,
                            is_dir: true,
                        });
                    }
                }
                None => out.push(DirEntry {
                    name: rest.to_string(),
                    size: d.len() as u64,
                    is_dir: false,
                }),
            }
        }
        if out.is_empty() && !dir.is_empty() {
            return Err(StorageError::NotFound);
        }
        Ok(out)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        validate_path(path)?;
        self.files
            .get(path)
            .map(|d| d.len() as u64)
            .ok_or(StorageError::NotFound)
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        validate_path(path)?;
        let d = self.files.get(path).ok_or(StorageError::NotFound)?;
        self.read_calls += 1;
        self.max_read = self.max_read.max(buf.len());
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= d.len() {
            return Ok(0);
        }
        let n = buf
            .len()
            .min(d.len() - off)
            .min(self.read_limit.unwrap_or(usize::MAX));
        buf[..n].copy_from_slice(&d[off..off + n]);
        self.bytes_read += n as u64;
        self.max_end = self.max_end.max(offset + n as u64);
        Ok(n)
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        validate_path(path)?;
        self.files.insert(path.to_string(), data.to_vec());
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        validate_path(path)?;
        self.files
            .remove(path)
            .map(|_| ())
            .ok_or(StorageError::NotFound)
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        validate_path(dir)
    }
}

// --- Synthetic GGUF fixtures shared by split/estimator tests ---

pub const U16_TYPE: u32 = 2;
pub const U32_TYPE: u32 = 4;
pub const I32_TYPE: u32 = 5;
pub const F32_TYPE: u32 = 6;
pub const STRING_TYPE: u32 = 8;
pub const ARRAY_TYPE: u32 = 9;

pub fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
pub fn push_key(out: &mut Vec<u8>, key: &str, ty: u32) {
    push_str(out, key);
    out.extend_from_slice(&ty.to_le_bytes());
}
pub fn push_u16_kv(out: &mut Vec<u8>, key: &str, v: u16) {
    push_key(out, key, U16_TYPE);
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn push_u32_kv(out: &mut Vec<u8>, key: &str, v: u32) {
    push_key(out, key, U32_TYPE);
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn push_i32_kv(out: &mut Vec<u8>, key: &str, v: i32) {
    push_key(out, key, I32_TYPE);
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn push_f32_kv(out: &mut Vec<u8>, key: &str, v: f32) {
    push_key(out, key, F32_TYPE);
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn push_str_kv(out: &mut Vec<u8>, key: &str, v: &str) {
    push_key(out, key, STRING_TYPE);
    push_str(out, v);
}
pub fn push_str_array_kv(out: &mut Vec<u8>, key: &str, vals: &[&str]) {
    push_key(out, key, ARRAY_TYPE);
    out.extend_from_slice(&STRING_TYPE.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}

pub fn encode_meta_value(out: &mut Vec<u8>, v: MetaValue<'_>) {
    match v {
        MetaValue::U8(x) => out.push(x),
        MetaValue::I8(x) => out.push(x as u8),
        MetaValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetaValue::Bool(x) => out.push(u8::from(x)),
        MetaValue::Str(s) => push_str(out, s),
        MetaValue::Array(a) => {
            out.extend_from_slice(&a.elem_type.to_le_bytes());
            out.extend_from_slice(&(a.len as u64).to_le_bytes());
            out.extend_from_slice(a.raw);
        }
    }
}

pub fn align_up(n: usize, a: usize) -> usize {
    (n + a - 1) & !(a - 1)
}

pub fn tensor_bytes(name: &str, elems: usize, seed: usize) -> Vec<u8> {
    let mut data = Vec::with_capacity(elems * 4);
    for i in 0..elems {
        let v = if name.ends_with("norm.weight") || name == "rope_freqs.weight" {
            1.0f32
        } else {
            let raw = ((i * 17 + seed * 31) % 29) as f32;
            (raw - 14.0) / 64.0
        };
        data.extend_from_slice(&v.to_le_bytes());
    }
    data
}

/// A valid tiny llama GGUF exercising every tensor `Model::load` needs.
pub fn synthetic_model() -> Vec<u8> {
    let dim = 8usize;
    let hidden = 16usize;
    let vocab = 8usize;
    let kv_dim = 4usize;
    let n_layers = 2usize;
    let mut meta = Vec::new();
    let mut kv_count = 0u64;
    push_str_kv(&mut meta, "general.architecture", "llama");
    push_str_kv(&mut meta, "tokenizer.ggml.model", "llama");
    push_str_array_kv(
        &mut meta,
        "tokenizer.ggml.tokens",
        &["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"],
    );
    push_u32_kv(&mut meta, "llama.embedding_length", dim as u32);
    push_u32_kv(&mut meta, "llama.feed_forward_length", hidden as u32);
    push_u32_kv(&mut meta, "llama.block_count", n_layers as u32);
    push_u32_kv(&mut meta, "llama.attention.head_count", 2);
    push_u32_kv(&mut meta, "llama.attention.head_count_kv", 1);
    push_u32_kv(&mut meta, "llama.context_length", 32);
    push_f32_kv(&mut meta, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_count += 10;
    let mut types = Vec::new();
    types.push((
        "token_embd.weight".to_string(),
        vec![dim as u64, vocab as u64],
    ));
    types.push(("output_norm.weight".to_string(), vec![dim as u64]));
    for i in 0..n_layers {
        let p = format!("blk.{i}.");
        types.push((format!("{p}attn_norm.weight"), vec![dim as u64]));
        types.push((format!("{p}ffn_norm.weight"), vec![dim as u64]));
        types.push((format!("{p}attn_q.weight"), vec![dim as u64, dim as u64]));
        types.push((format!("{p}attn_k.weight"), vec![dim as u64, kv_dim as u64]));
        types.push((format!("{p}attn_v.weight"), vec![dim as u64, kv_dim as u64]));
        types.push((
            format!("{p}attn_output.weight"),
            vec![dim as u64, dim as u64],
        ));
        types.push((
            format!("{p}ffn_gate.weight"),
            vec![dim as u64, hidden as u64],
        ));
        types.push((format!("{p}ffn_up.weight"), vec![dim as u64, hidden as u64]));
        types.push((
            format!("{p}ffn_down.weight"),
            vec![hidden as u64, dim as u64],
        ));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(types.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(&meta);
    let mut offset = 0usize;
    let mut datas = Vec::new();
    for (idx, (name, dims)) in types.iter().enumerate() {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&GgmlType::F32.id().to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        let data = tensor_bytes(name, elems, idx);
        offset = align_up(offset + data.len(), 32);
        datas.push(data);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for data in datas {
        out.extend_from_slice(&data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    out
}

/// Split raw GGUF bytes into `count` shards following `llama.cpp` naming and
/// metadata convention (original metadata on shard 0 only). Tensor payloads
/// are copied byte-for-byte so inference must be bit-identical.
pub fn split_gguf_bytes(bytes: &[u8], count: usize) -> Vec<Vec<u8>> {
    let g = Gguf::parse(bytes, &Limits::default()).unwrap();
    let tensors = g.tensors();
    let total = tensors.len();
    assert!(count >= 1 && total >= count);
    let mut shards = Vec::new();
    for shard in 0..count {
        let subset: Vec<_> = tensors
            .iter()
            .filter(|t| {
                let idx = tensors.iter().position(|x| x.name == t.name).unwrap();
                idx * count / total == shard
            })
            .collect();
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        if shard == 0 {
            for (k, v) in g.metadata() {
                if k.starts_with("split.") {
                    continue;
                }
                push_str(&mut kv, k);
                let ty = match v {
                    MetaValue::U8(_) => 0,
                    MetaValue::I8(_) => 1,
                    MetaValue::U16(_) => U16_TYPE,
                    MetaValue::I16(_) => 3,
                    MetaValue::U32(_) => U32_TYPE,
                    MetaValue::I32(_) => I32_TYPE,
                    MetaValue::F32(_) => F32_TYPE,
                    MetaValue::Bool(_) => 7,
                    MetaValue::Str(_) => STRING_TYPE,
                    MetaValue::Array(_) => ARRAY_TYPE,
                    MetaValue::U64(_) => 10,
                    MetaValue::I64(_) => 11,
                    MetaValue::F64(_) => 12,
                };
                kv.extend_from_slice(&ty.to_le_bytes());
                encode_meta_value(&mut kv, *v);
                kv_count += 1;
            }
        }
        push_u16_kv(&mut kv, "split.no", shard as u16);
        push_u16_kv(&mut kv, "split.count", count as u16);
        push_i32_kv(&mut kv, "split.tensors.count", total as i32);
        kv_count += 3;
        let align = g.alignment as usize;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&g.version.to_le_bytes());
        out.extend_from_slice(&(subset.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for t in &subset {
            push_str(&mut out, t.name);
            out.extend_from_slice(&t.n_dims.to_le_bytes());
            for &d in &t.dims[..t.n_dims as usize] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset as usize);
            offset = align_up(offset as usize + t.data.len(), align) as u64;
        }
        let data_start = align_up(out.len(), align);
        out.resize(data_start + offset as usize, 0);
        for (t, &off) in subset.iter().zip(&offsets) {
            out[data_start + off..data_start + off + t.data.len()].copy_from_slice(t.data);
        }
        shards.push(out);
    }
    shards
}

// --- Synthetic Qwen3.5 and Granite MoE fixtures for plan/session tests ---

fn push_typed_array_header(out: &mut Vec<u8>, key: &str, elem_type: u32, len: usize) {
    push_key(out, key, ARRAY_TYPE);
    out.extend_from_slice(&elem_type.to_le_bytes());
    out.extend_from_slice(&(len as u64).to_le_bytes());
}

fn push_bool_array(out: &mut Vec<u8>, key: &str, vals: &[bool]) {
    push_typed_array_header(out, key, 7, vals.len());
    for &v in vals {
        out.push(u8::from(v));
    }
}

fn push_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
    push_typed_array_header(out, key, 5, vals.len());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn finish_f32_gguf(meta: &[u8], kv_count: u64, shapes: &[(String, Vec<u64>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(shapes.len() as u64).to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(meta);
    let mut offset = 0usize;
    let mut datas = Vec::new();
    for (idx, (name, dims)) in shapes.iter().enumerate() {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&GgmlType::F32.id().to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        let data = tensor_bytes(name, elems, idx);
        offset = align_up(offset + data.len(), 32);
        datas.push(data);
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for data in datas {
        out.extend_from_slice(&data);
        while out.len() % 32 != 0 {
            out.push(0);
        }
    }
    out
}

/// Tiny valid qwen35 GGUF (3 trunk-readable layers: recurrent + attention),
/// matching the inference-core synthetic fixture geometry. `mtp` adds the
/// nextn block and sets `qwen35.nextn_predict_layers=1`.
pub fn synthetic_qwen35(mtp: bool) -> Vec<u8> {
    const VOCAB: u64 = 8;
    const DIM: u64 = 16;
    const HIDDEN: u64 = 24;
    const N_LAYERS: usize = 2;
    const MAX_SEQ: u64 = 32;
    const N_HEADS: u64 = 2;
    const N_KV_HEADS: u64 = 1;
    const HEAD_DIM: u64 = 8;
    const ROPE_DIMS: u64 = 4;
    const CONV_KERNEL: u64 = 4;
    const STATE: u64 = 4;
    const GROUPS: u64 = 2;
    const V_HEADS: u64 = 2;
    const INNER: u64 = V_HEADS * STATE;
    let n_layers_all = N_LAYERS + usize::from(mtp);
    let mut recurrent = vec![false; n_layers_all];
    recurrent[0] = true;

    let key_dim = GROUPS * STATE;
    let conv_channels = 2 * key_dim + INNER;
    let qkvz_rows = conv_channels + INNER;
    let attn_heads_dim = N_HEADS * HEAD_DIM;
    let kv_dim = N_KV_HEADS * HEAD_DIM;

    let mut meta = Vec::new();
    let mut kv_count = 0u64;
    let mut add = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut meta);
        kv_count += 1;
    };
    add(&mut |b| push_str_kv(b, "general.architecture", "qwen35"));
    add(&mut |b| push_u32_kv(b, "qwen35.block_count", n_layers_all as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.context_length", MAX_SEQ as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.embedding_length", DIM as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.feed_forward_length", HIDDEN as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.head_count", N_HEADS as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.head_count_kv", N_KV_HEADS as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.key_length", HEAD_DIM as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.attention.value_length", HEAD_DIM as u32));
    add(&mut |b| {
        push_u32_kv(
            b,
            "qwen35.nextn_predict_layers",
            (n_layers_all - N_LAYERS) as u32,
        )
    });
    add(&mut |b| push_u32_kv(b, "qwen35.rope.dimension_count", ROPE_DIMS as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.conv_kernel", CONV_KERNEL as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.state_size", STATE as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.group_count", GROUPS as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.time_step_rank", V_HEADS as u32));
    add(&mut |b| push_u32_kv(b, "qwen35.ssm.inner_size", INNER as u32));
    add(&mut |b| push_f32_kv(b, "qwen35.attention.layer_norm_rms_epsilon", 1e-5));
    add(&mut |b| push_f32_kv(b, "qwen35.rope.freq_base", 10_000.0));
    add(&mut |b| push_i32_array(b, "qwen35.rope.dimension_sections", &[1, 1, 0, 0]));
    add(&mut |b| push_bool_array(b, "qwen35.attention.recurrent_layers", &recurrent));
    add(&mut |b| {
        push_str_array_kv(
            b,
            "tokenizer.ggml.tokens",
            &["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"],
        )
    });

    let mut shapes: Vec<(String, Vec<u64>)> = Vec::new();
    shapes.push(("token_embd.weight".into(), vec![DIM, VOCAB]));
    shapes.push(("output_norm.weight".into(), vec![DIM]));
    for (layer, &is_rec) in recurrent.iter().enumerate().take(N_LAYERS) {
        let p = format!("blk.{layer}.");
        shapes.push((format!("{p}attn_norm.weight"), vec![DIM]));
        shapes.push((format!("{p}post_attention_norm.weight"), vec![DIM]));
        shapes.push((format!("{p}ffn_gate.weight"), vec![DIM, HIDDEN]));
        shapes.push((format!("{p}ffn_up.weight"), vec![DIM, HIDDEN]));
        shapes.push((format!("{p}ffn_down.weight"), vec![HIDDEN, DIM]));
        if is_rec {
            shapes.push((format!("{p}attn_qkv_gate.weight"), vec![DIM, qkvz_rows]));
            shapes.push((
                format!("{p}ssm_conv1d.weight"),
                vec![CONV_KERNEL, conv_channels],
            ));
            shapes.push((format!("{p}ssm_a"), vec![V_HEADS]));
            shapes.push((format!("{p}ssm_dt.bias"), vec![V_HEADS]));
            shapes.push((format!("{p}ssm_beta_alpha.weight"), vec![DIM, 2 * V_HEADS]));
            shapes.push((format!("{p}ssm_norm.weight"), vec![STATE]));
            shapes.push((format!("{p}ssm_out.weight"), vec![INNER, DIM]));
        } else {
            shapes.push((format!("{p}attn_q.weight"), vec![DIM, 2 * attn_heads_dim]));
            shapes.push((format!("{p}attn_k.weight"), vec![DIM, kv_dim]));
            shapes.push((format!("{p}attn_v.weight"), vec![DIM, kv_dim]));
            shapes.push((format!("{p}attn_q_norm.weight"), vec![HEAD_DIM]));
            shapes.push((format!("{p}attn_k_norm.weight"), vec![HEAD_DIM]));
            shapes.push((format!("{p}attn_output.weight"), vec![attn_heads_dim, DIM]));
        }
    }
    if mtp {
        let il = N_LAYERS;
        for suffix in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.shared_head_norm.weight",
        ] {
            shapes.push((format!("blk.{il}.{suffix}"), vec![DIM]));
        }
        shapes.push((format!("blk.{il}.attn_q_norm.weight"), vec![HEAD_DIM]));
        shapes.push((format!("blk.{il}.attn_k_norm.weight"), vec![HEAD_DIM]));
        shapes.push((format!("blk.{il}.nextn.eh_proj.weight"), vec![2 * DIM, DIM]));
        shapes.push((
            format!("blk.{il}.attn_q.weight"),
            vec![DIM, 2 * attn_heads_dim],
        ));
        shapes.push((format!("blk.{il}.attn_k.weight"), vec![DIM, kv_dim]));
        shapes.push((format!("blk.{il}.attn_v.weight"), vec![DIM, kv_dim]));
        shapes.push((
            format!("blk.{il}.attn_output.weight"),
            vec![attn_heads_dim, DIM],
        ));
        shapes.push((format!("blk.{il}.ffn_gate.weight"), vec![DIM, HIDDEN]));
        shapes.push((format!("blk.{il}.ffn_up.weight"), vec![DIM, HIDDEN]));
        shapes.push((format!("blk.{il}.ffn_down.weight"), vec![HIDDEN, DIM]));
    }
    finish_f32_gguf(&meta, kv_count, &shapes)
}

/// Tiny valid Granite MoE GGUF (tied embeddings, F32, unscaled defaults).
pub fn synthetic_granite() -> Vec<u8> {
    const VOCAB: u64 = 8;
    const DIM: u64 = 32;
    const N_FF: u64 = 32;
    const N_EXPERT: u64 = 4;
    const TOP_K: u64 = 2;
    const LAYERS: u64 = 2;
    const HEADS: u64 = 2;
    const KV_HEADS: u64 = 1;
    const HEAD_DIM: u64 = DIM / HEADS;
    const KV_DIM: u64 = KV_HEADS * HEAD_DIM;
    const MAX_SEQ: u64 = 32;

    let mut meta = Vec::new();
    let mut kv_count = 0u64;
    let mut add = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut meta);
        kv_count += 1;
    };
    add(&mut |b| push_str_kv(b, "general.architecture", "granitemoe"));
    add(&mut |b| push_u32_kv(b, "granitemoe.block_count", LAYERS as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.embedding_length", DIM as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.feed_forward_length", N_FF as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.expert_count", N_EXPERT as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.expert_used_count", TOP_K as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.attention.head_count", HEADS as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.attention.head_count_kv", KV_HEADS as u32));
    add(&mut |b| push_f32_kv(b, "granitemoe.attention.layer_norm_rms_epsilon", 1e-6));
    add(&mut |b| push_u32_kv(b, "granitemoe.context_length", MAX_SEQ as u32));
    add(&mut |b| push_f32_kv(b, "granitemoe.rope.freq_base", 10_000.0));
    add(&mut |b| push_u32_kv(b, "granitemoe.rope.dimension_count", HEAD_DIM as u32));
    add(&mut |b| push_u32_kv(b, "granitemoe.vocab_size", VOCAB as u32));
    add(&mut |b| push_f32_kv(b, "granitemoe.logit_scale", 1.0));

    let mut shapes: Vec<(String, Vec<u64>)> = Vec::new();
    shapes.push(("token_embd.weight".into(), vec![DIM, VOCAB]));
    shapes.push(("output_norm.weight".into(), vec![DIM]));
    for layer in 0..LAYERS {
        let p = format!("blk.{layer}.");
        shapes.push((format!("{p}attn_norm.weight"), vec![DIM]));
        shapes.push((format!("{p}ffn_norm.weight"), vec![DIM]));
        shapes.push((format!("{p}attn_q.weight"), vec![DIM, DIM]));
        shapes.push((format!("{p}attn_k.weight"), vec![DIM, KV_DIM]));
        shapes.push((format!("{p}attn_v.weight"), vec![DIM, KV_DIM]));
        shapes.push((format!("{p}attn_output.weight"), vec![DIM, DIM]));
        shapes.push((format!("{p}ffn_gate_inp.weight"), vec![DIM, N_EXPERT]));
        shapes.push((
            format!("{p}ffn_gate_exps.weight"),
            vec![DIM, N_FF, N_EXPERT],
        ));
        shapes.push((format!("{p}ffn_up_exps.weight"), vec![DIM, N_FF, N_EXPERT]));
        shapes.push((
            format!("{p}ffn_down_exps.weight"),
            vec![N_FF, DIM, N_EXPERT],
        ));
    }
    finish_f32_gguf(&meta, kv_count, &shapes)
}

/// What [`synthetic_lfm3_with`] writes, for tests that damage one value.
#[derive(Clone)]
pub struct Lfm3Shape {
    pub kv_heads: Vec<i32>,
    pub sliding: Vec<bool>,
    pub conv_width: u32,
    pub window: u32,
    pub heads: u32,
    pub rope_dims: u32,
    /// Tensor to leave out.
    pub without: &'static str,
    /// Tensor whose first dimension is one too many.
    pub misshapen: &'static str,
}

impl Default for Lfm3Shape {
    fn default() -> Self {
        Self {
            kv_heads: vec![0, 1, 0, 1],
            sliding: vec![false, false, false, true],
            conv_width: 3,
            window: 5,
            heads: 2,
            rope_dims: 8,
            without: "",
            misshapen: "",
        }
    }
}

/// Tiny valid lfm3 GGUF: convolution, full attention, convolution and
/// attention over 5 positions.
pub fn synthetic_lfm3() -> Vec<u8> {
    synthetic_lfm3_with(&Lfm3Shape::default())
}

pub fn synthetic_lfm3_with(shape: &Lfm3Shape) -> Vec<u8> {
    const VOCAB: u64 = 8;
    const DIM: u64 = 16;
    const HIDDEN: u64 = 24;
    const HEAD_DIM: u64 = 8;
    const KV_DIM: u64 = HEAD_DIM;
    let heads = u64::from(shape.heads);
    let mut meta = Vec::new();
    let mut kv_count = 0u64;
    let mut add = |f: &mut dyn FnMut(&mut Vec<u8>)| {
        f(&mut meta);
        kv_count += 1;
    };
    add(&mut |b| push_str_kv(b, "general.architecture", "lfm3"));
    for (key, value) in [
        ("lfm3.block_count", shape.kv_heads.len() as u32),
        ("lfm3.context_length", 32),
        ("lfm3.embedding_length", DIM as u32),
        ("lfm3.feed_forward_length", HIDDEN as u32),
        ("lfm3.attention.head_count", shape.heads),
        ("lfm3.attention.key_length", HEAD_DIM as u32),
        ("lfm3.attention.value_length", HEAD_DIM as u32),
        ("lfm3.attention.sliding_window", shape.window),
        ("lfm3.rope.dimension_count", shape.rope_dims),
        ("lfm3.shortconv.l_cache", shape.conv_width),
    ] {
        add(&mut |b| push_u32_kv(b, key, value));
    }
    add(&mut |b| push_f32_kv(b, "lfm3.attention.layer_norm_rms_epsilon", 1e-5));
    add(&mut |b| push_f32_kv(b, "lfm3.rope.freq_base", 1_000_000.0));
    add(&mut |b| push_f32_kv(b, "lfm3.rope.freq_base_swa", 10_000.0));
    add(&mut |b| push_i32_array(b, "lfm3.attention.head_count_kv", &shape.kv_heads));
    add(&mut |b| push_bool_array(b, "lfm3.attention.sliding_window_pattern", &shape.sliding));
    add(&mut |b| {
        push_str_array_kv(
            b,
            "tokenizer.ggml.tokens",
            &["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"],
        )
    });
    let mut shapes: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![DIM, VOCAB]),
        ("output_norm.weight".into(), vec![DIM]),
        ("rope_freqs.weight".into(), vec![HEAD_DIM / 2]),
    ];
    for (layer, &kv) in shape.kv_heads.iter().enumerate() {
        let mut push = |name: &str, dims: &[u64]| {
            shapes.push((format!("blk.{layer}.{name}.weight"), dims.to_vec()));
        };
        for norm in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            push(norm, &[DIM]);
        }
        push("ffn_gate", &[DIM, HIDDEN]);
        push("ffn_up", &[DIM, HIDDEN]);
        push("ffn_down", &[HIDDEN, DIM]);
        if kv == 0 {
            push("shortconv.conv", &[u64::from(shape.conv_width), DIM]);
            push("shortconv.in_proj", &[DIM, 3 * DIM]);
            push("shortconv.out_proj", &[DIM, DIM]);
        } else {
            push("attn_q", &[DIM, heads * HEAD_DIM]);
            push("attn_k", &[DIM, KV_DIM]);
            push("attn_v", &[DIM, KV_DIM]);
            push("attn_output", &[heads * HEAD_DIM, DIM]);
            push("attn_gate", &[DIM, heads]);
            push("attn_q_norm", &[HEAD_DIM]);
            push("attn_k_norm", &[HEAD_DIM]);
        }
    }
    shapes.retain(|(name, _)| name != shape.without);
    for (name, dims) in &mut shapes {
        if name == shape.misshapen {
            dims[0] += 1;
        }
    }
    finish_f32_gguf(&meta, kv_count, &shapes)
}
