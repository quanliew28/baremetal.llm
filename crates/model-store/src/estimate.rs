//! Conservative memory estimator matching `inference-core`'s allocation
//! formulas (session KV cache, prefill/decode scratch, model norm copies) plus
//! tokenizer and load-time temporary working sets.
//!
//! Storage size ([`MemoryEstimate::storage`], on-disk shards) is kept separate
//! from the runtime requirement ([`MemoryEstimate::total`], heap bytes).
//! The estimator runs on header-only [`ModelInfo`] so callers can refuse a
//! model before reading its weights.

use crate::inspect::ModelInfo;
use crate::load::{LoadConfig, ALIGN};
use compute::{Q8_0_BLOCK_BYTES, Q8_K_BLOCK_BYTES, QK_K};

/// Constants mirrored from `crates/inference-core/src/lib.rs`. Keep in sync;
/// the host allocator test compares this estimate with the real allocations.
const PREFILL_BATCH: u64 = 16;
const MAX_PREFILL_BATCH: u64 = 128;
const ATTN_MAX_SLOTS: u64 = 8;
const ATTN_MAX_BATCH: u64 = 8;

/// The prefill chunk the engine's policy picks before looking at free memory
/// (`inference_core::prefill_batch_for`, mirrored): pass it to
/// [`RuntimeConfig::with_prefill_batch`] so the estimate matches the session.
pub fn prefill_batch_for(model_bytes: u64, n_layers: usize, workers: usize) -> usize {
    let layer = (model_bytes / n_layers.max(1) as u64).max(1);
    let budget = (1u64 << 29) * workers.clamp(1, 4) as u64;
    let tokens = (budget / layer).min(64);
    (tokens / PREFILL_BATCH * PREFILL_BATCH).max(PREFILL_BATCH) as usize
}

// --- Prebuilt execution-graph session overhead (Session graphs + plans) ---
// Mirrors `exec_graph::Graph::heap()`/`PlacementPlan::heap_bytes()` and the
// session containers in `inference-core`. Values are exact `size_of` /
// topology counts of the fixed graph templates (verified against
// `Session::plan` and a counting allocator in the inference-core/model-store
// tests). Kept here because model-store estimates from a header-only ModelInfo
// and does not depend on exec-graph.
const TENSOR_SPEC_BYTES: u64 = 64;
const NODE_BYTES: u64 = 100;
const EDGE_BYTES: u64 = 12;
const U32_BYTES: u64 = 4;
const LAYER_START_BYTES: u64 = 8;
const NODE_PLACEMENT_BYTES: u64 = 2;
const EXECUTION_STATE_BYTES: u64 = 14_352;
const LLAMA_GRAPHS_CONTAINER_BYTES: u64 = 1_496;
const QWEN_GRAPHS_CONTAINER_BYTES: u64 = 1_864;

/// Exact bytes of one prebuilt graph's heap allocations plus its placement
/// plan: `(tensors, nodes, edges, out_targets)` topology, one layer run.
fn graph_template_bytes(tensors: u64, nodes: u64, edges: u64, out_targets: u64) -> u64 {
    let mut total = 0u64;
    let terms = [
        tensors.saturating_mul(TENSOR_SPEC_BYTES),
        nodes.saturating_mul(NODE_BYTES),
        edges.saturating_mul(EDGE_BYTES),
        nodes.saturating_add(1).saturating_mul(U32_BYTES), // in_offsets
        nodes.saturating_add(1).saturating_mul(U32_BYTES), // out_offsets
        out_targets.saturating_mul(U32_BYTES),
        LAYER_START_BYTES,
        nodes.saturating_mul(NODE_PLACEMENT_BYTES),
    ];
    for term in terms {
        total = total.saturating_add(term);
    }
    total
}

/// Prebuilt graph + placement + execution-state + container bytes for a
/// Llama session (embed, decode layer, prefill layer, head).
fn llama_graph_bytes() -> u64 {
    let embed = graph_template_bytes(1, 1, 0, 0);
    let layer = graph_template_bytes(9, 16, 37, 37);
    let head = graph_template_bytes(4, 3, 3, 3);
    embed
        .saturating_add(layer)
        .saturating_add(layer)
        .saturating_add(head)
        .saturating_add(EXECUTION_STATE_BYTES)
        .saturating_add(LLAMA_GRAPHS_CONTAINER_BYTES)
}

/// Prebuilt graph bytes for a Granite MoE session. `ModelInfo` does not carry
/// `embedding_scale`, so the estimator assumes the unscaled one-node embed
/// graph (the scaled variant is 126 B larger).
fn granite_graph_bytes() -> u64 {
    let embed = graph_template_bytes(1, 1, 0, 0);
    let layer = graph_template_bytes(9, 12, 24, 24);
    let head = graph_template_bytes(4, 4, 4, 4);
    embed
        .saturating_add(layer)
        .saturating_add(layer)
        .saturating_add(head)
        .saturating_add(EXECUTION_STATE_BYTES)
        .saturating_add(LLAMA_GRAPHS_CONTAINER_BYTES)
}

/// Prebuilt graph + placement + execution-state + container bytes for a
/// Qwen3.5 session (embed, recurrent layer, attention layer, head norm,
/// head projection).
fn qwen35_graph_bytes() -> u64 {
    let embed = graph_template_bytes(1, 1, 0, 0);
    let recurrent = graph_template_bytes(11, 20, 48, 48);
    let attention = graph_template_bytes(10, 22, 55, 55);
    let head_norm = graph_template_bytes(2, 1, 0, 0);
    let head_proj = graph_template_bytes(3, 2, 1, 1);
    embed
        .saturating_add(recurrent)
        .saturating_add(attention)
        .saturating_add(head_norm)
        .saturating_add(head_proj)
        .saturating_add(EXECUTION_STATE_BYTES)
        .saturating_add(QWEN_GRAPHS_CONTAINER_BYTES)
}

/// Runtime configuration for an estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// KV-cache length in tokens (must be <= the model's context length).
    pub context_len: usize,
    /// Heap bytes left for platform/UI/stack outside model and session.
    pub platform_reserve: u64,
    /// Prefill chunk size (`16..=128`); defaults to the kernel default 16.
    pub prefill_batch: usize,
    /// Attention KV-cache storage; defaults to `F32`, the largest.
    pub kv: KvPrecision,
}

/// KV-cache storage type, mirroring `inference_core::KvType`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvPrecision {
    #[default]
    F32,
    F16,
    Q8_0,
}

impl KvPrecision {
    fn bytes(self, elems: u64) -> Result<u64, EstimateError> {
        match self {
            Self::F32 => mul(elems, 4),
            Self::F16 => mul(elems, 2),
            Self::Q8_0 => mul(elems.div_ceil(32), Q8_0_BLOCK_BYTES as u64),
        }
    }
}

impl RuntimeConfig {
    pub const fn new(context_len: usize, platform_reserve: u64) -> Self {
        Self {
            context_len,
            platform_reserve,
            prefill_batch: PREFILL_BATCH as usize,
            kv: KvPrecision::F32,
        }
    }

    /// Sets the KV-cache storage type used for the state estimate.
    pub const fn with_kv(mut self, kv: KvPrecision) -> Self {
        self.kv = kv;
        self
    }

    /// Sets the prefill chunk size used for scratch estimation.
    pub const fn with_prefill_batch(mut self, prefill_batch: usize) -> Self {
        self.prefill_batch = prefill_batch;
        self
    }
}

/// Breakdown of the estimated runtime memory (all bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryEstimate {
    /// Resident model buffers: loaded GGUF bytes (incl. per-shard alignment
    /// slack) plus `Model` norm copies and layer descriptors.
    pub weights: u64,
    /// Session KV cache (`n_layers * 2 * context_len * kv_dim * 4` bytes).
    pub kv_cache: u64,
    /// Session scratch/activations (prefill batch, logits, q8, scores, staging).
    pub runtime_buffers: u64,
    /// Tokenizer tables (tokens, scores, kinds, token→id and merges maps).
    pub tokenizer: u64,
    /// Peak transient working set during header inspection and parsing.
    pub temporary: u64,
    /// Caller-supplied reserve (stack, UI, platform).
    pub platform_reserve: u64,
    /// Runtime heap requirement: sum of all components above.
    pub total: u64,
    /// Storage needed on disk (sum of shard files), NOT part of `total`.
    pub storage: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateError {
    /// A required model geometry field is absent from the header.
    Missing(&'static str),
    /// The model geometry or requested runtime config is invalid.
    InvalidConfig(&'static str),
    /// A size computation overflowed u64.
    Overflow,
}

fn mul(a: u64, b: u64) -> Result<u64, EstimateError> {
    a.checked_mul(b).ok_or(EstimateError::Overflow)
}
fn add(a: u64, b: u64) -> Result<u64, EstimateError> {
    a.checked_add(b).ok_or(EstimateError::Overflow)
}
fn sum3(a: u64, b: u64, c: u64) -> Result<u64, EstimateError> {
    add(add(a, b)?, c)
}

fn checked_ceil_div(a: u64, b: u64) -> Result<u64, EstimateError> {
    add(a, b - 1).map(|v| v / b)
}

/// Estimate runtime memory for `info` and `config`.
pub fn estimate(info: &ModelInfo, config: &RuntimeConfig) -> Result<MemoryEstimate, EstimateError> {
    let dim = info
        .embedding
        .ok_or(EstimateError::Missing("embedding_length"))?;
    let hidden = info
        .hidden_dim
        .ok_or(EstimateError::Missing("feed_forward_length"))?;
    let n_layers = info.layers.ok_or(EstimateError::Missing("block_count"))?;
    let n_heads = info
        .n_heads
        .ok_or(EstimateError::Missing("attention.head_count"))?;
    let n_kv_heads = info.n_kv_heads.unwrap_or(n_heads);
    let head_dim = match info.head_dim {
        Some(v) => v,
        None => {
            if n_heads == 0 || dim % n_heads != 0 {
                return Err(EstimateError::InvalidConfig("head_dim"));
            }
            dim / n_heads
        }
    };
    let vocab = info
        .vocab
        .ok_or(EstimateError::Missing("tokenizer.ggml.tokens"))?;
    let max_seq_len = info
        .context_len
        .ok_or(EstimateError::Missing("context_length"))?;
    if dim == 0
        || hidden == 0
        || n_layers == 0
        || n_heads == 0
        || n_kv_heads == 0
        || head_dim == 0
        || vocab == 0
    {
        return Err(EstimateError::InvalidConfig("zero dimension"));
    }
    if head_dim % 2 != 0 {
        return Err(EstimateError::InvalidConfig("head_dim"));
    }
    let ctx = config.context_len as u64;
    if ctx > max_seq_len {
        return Err(EstimateError::InvalidConfig("context_len"));
    }
    if config.prefill_batch < PREFILL_BATCH as usize
        || config.prefill_batch as u64 > MAX_PREFILL_BATCH
    {
        return Err(EstimateError::InvalidConfig("prefill_batch"));
    }
    let batch = config.prefill_batch as u64;

    let is_qwen35 = info.arch.as_deref() == Some("qwen35");

    // --- Session::new formulas (inference-core) ---
    let kv_dim = mul(n_kv_heads, head_dim)?;
    let (kv_cache, runtime_buffers, norm_copies, layer_descriptors) = if is_qwen35 {
        // Qwen3.5 hybrid state: f32 KV for attention trunk layers only, plus
        // Gated DeltaNet recurrent + convolution state for recurrent layers.
        let attention_layers = info
            .attention_layers
            .ok_or(EstimateError::Missing("qwen35.attention_layers"))?;
        let deltanet_layers = info
            .deltanet_layers
            .ok_or(EstimateError::Missing("qwen35.deltanet_layers"))?;
        let conv_kernel = info
            .ssm_conv_kernel
            .ok_or(EstimateError::Missing("qwen35.ssm.conv_kernel"))?;
        let state = info
            .ssm_state_size
            .ok_or(EstimateError::Missing("qwen35.ssm.state_size"))?;
        let groups = info
            .ssm_groups
            .ok_or(EstimateError::Missing("qwen35.ssm.group_count"))?;
        let v_heads = info
            .ssm_v_heads
            .ok_or(EstimateError::Missing("qwen35.ssm.time_step_rank"))?;
        let inner = info
            .ssm_inner
            .ok_or(EstimateError::Missing("qwen35.ssm.inner_size"))?;
        if attention_layers == 0
            || attention_layers.checked_add(deltanet_layers) != Some(n_layers)
            || conv_kernel == 0
            || state == 0
            || groups == 0
            || v_heads == 0
            || inner == 0
            || v_heads % groups != 0
            || v_heads.checked_mul(state) != Some(inner)
        {
            return Err(EstimateError::InvalidConfig("qwen35 geometry"));
        }
        let attn_elems = mul(mul(mul(attention_layers, 2)?, ctx)?, kv_dim)?;
        let attn_kv = config.kv.bytes(attn_elems)?;
        let recurrent_state = mul(mul(mul(mul(deltanet_layers, v_heads)?, state)?, state)?, 4)?;
        let key_dim = mul(groups, state)?;
        let conv_channels = add(mul(2, key_dim)?, inner)?;
        let conv_steps = conv_kernel - 1;
        let conv_state = mul(mul(mul(deltanet_layers, conv_steps)?, conv_channels)?, 4)?;
        let kv_cache = sum3(attn_kv, recurrent_state, conv_state)?;

        // Batched scratch matching inference-core Qwen3.5 Layout::compute.
        let attn_heads_dim = mul(n_heads, head_dim)?;
        let attn_q_rows = mul(2, attn_heads_dim)?;
        let qkv_rows = add(mul(2, key_dim)?, mul(2, inner)?)?;
        let proj_base = if deltanet_layers > 0 { qkv_rows } else { 0 }
            .max(if attention_layers > 0 { attn_q_rows } else { 0 });
        let conv_len = if deltanet_layers > 0 {
            conv_channels
        } else {
            0
        };
        let ba_base = if deltanet_layers > 0 {
            mul(2, v_heads)?
        } else {
            0
        };
        let q_len = if attention_layers > 0 {
            attn_heads_dim
        } else {
            0
        };
        let kv_buf_base = if attention_layers > 0 { kv_dim } else { 0 };
        let gate_len = mul(batch, hidden)?;
        let up_len = gate_len;
        let mix_base = if attention_layers > 0 {
            attn_heads_dim
        } else {
            0
        }
        .max(if deltanet_layers > 0 { inner } else { 0 });
        let mix_len = mul(batch, mix_base)?;
        let scores_len = if attention_layers > 0 {
            mul(mul(add(ctx, head_dim)?, ATTN_MAX_SLOTS)?, ATTN_MAX_BATCH)?
        } else {
            0
        };
        let rope_dim = info
            .rope_dims
            .ok_or(EstimateError::Missing("rope.dimension_count"))?;
        let rope_len = if attention_layers > 0 { rope_dim } else { 0 };
        let delta_len = if deltanet_layers > 0 { state } else { 0 };
        let head_out_len = if attention_layers > 0 { head_dim } else { 0 }
            .max(if deltanet_layers > 0 { state } else { 0 });
        let max_cols = dim.max(hidden).max(inner).max(if attention_layers > 0 {
            attn_heads_dim
        } else {
            0
        });
        let q8_row = mul(checked_ceil_div(max_cols, 32)?, Q8_0_BLOCK_BYTES as u64)?;
        let q8_len = mul(batch, q8_row)?;
        let staging_len = vocab
            .max(mul(qkv_rows, batch)?)
            .max(mul(hidden, batch)?)
            .max(mul(dim, batch)?)
            .max(mul(attn_q_rows, batch)?)
            .max(mul(mul(v_heads, 2)?, batch)?);
        let x_len = mul(dim, batch)?;
        let f32_lens = [
            x_len,
            x_len, // x, xb
            mul(proj_base, batch)?,
            conv_len,
            mul(ba_base, batch)?,
            q_len,
            mul(kv_buf_base, batch)?,
            mul(kv_buf_base, batch)?, // k, v
            gate_len,
            up_len,
            mix_len,
            vocab,
            scores_len,
            head_out_len,
            rope_len,
            delta_len,
        ];
        let mut scratch_bytes = 0u64;
        for len in f32_lens {
            scratch_bytes = add(scratch_bytes, mul(len, 4)?)?;
        }
        scratch_bytes = add(scratch_bytes, q8_len)?;
        if info.has_k_quant {
            // Same width rule as `scratch.q8`, in Q8_K super-blocks.
            let q8_k_row = mul(
                checked_ceil_div(max_cols, QK_K as u64)?,
                Q8_K_BLOCK_BYTES as u64,
            )?;
            scratch_bytes = add(scratch_bytes, mul(batch, q8_k_row)?)?;
        }
        scratch_bytes = add(scratch_bytes, mul(staging_len, 4)?)?;
        if info.rotation_bytes.is_some() {
            // One rotated activation row (`scratch.rotated`).
            scratch_bytes = add(scratch_bytes, mul(max_cols, 4)?)?;
        }
        let runtime_buffers = add(scratch_bytes, qwen35_graph_bytes())?;

        // Resident copies: output_norm, 2 norms per layer, q/k norms per
        // attention layer and ssm_norm + ssm_a/ssm_dt per DeltaNet layer.
        let attn_norms = add(mul(2, dim)?, mul(2, head_dim)?)?;
        let rec_norms = add(add(mul(2, dim)?, state)?, mul(2, v_heads)?)?;
        let norm_elems = add(
            dim,
            add(
                mul(attention_layers, attn_norms)?,
                mul(deltanet_layers, rec_norms)?,
            )?,
        )?;
        // The DeltaNet convolution weights are copied to f32 as well.
        let conv_elems = mul(mul(deltanet_layers, conv_kernel)?, conv_channels)?;
        let norm_copies = mul(add(norm_elems, conv_elems)?, 4)?;
        let layer_descriptors = add(mul(n_layers, 1536)?, info.rotation_bytes.unwrap_or(0))?;
        (kv_cache, runtime_buffers, norm_copies, layer_descriptors)
    } else if info.arch.as_deref() == Some("lfm3") {
        // `inference_core::lfm3::Layout`.
        let attention = info
            .attention_layers
            .ok_or(EstimateError::Missing("lfm3.attention_layers"))?;
        let width = info
            .ssm_conv_kernel
            .ok_or(EstimateError::Missing("lfm3.shortconv.l_cache"))?;
        let conv = n_layers
            .checked_sub(attention)
            .ok_or(EstimateError::InvalidConfig("lfm3 geometry"))?;
        let kept = width
            .checked_sub(1)
            .ok_or(EstimateError::InvalidConfig("lfm3 geometry"))?;
        let bank = mul(mul(mul(conv, kept)?, dim)?, 4)?;
        let kv = config
            .kv
            .bytes(mul(mul(mul(attention, 2)?, ctx)?, kv_dim)?)?;
        let kv_cache = sum3(kv, bank, bank)?;

        let span = mul(n_heads, head_dim)?;
        let model = dim.max(span);
        let wide = hidden.max(mul(dim, 3)?);
        let input = model.max(hidden);
        let x = mul(batch, model)?;
        let kv_rows = mul(batch, kv_dim)?;
        let floats = [
            x,
            x,
            x,
            mul(batch, wide)?,
            mul(batch, hidden)?,
            kv_rows,
            kv_rows,
            mul(add(kept, batch)?, dim)?,
            mul(batch, n_heads)?,
            vocab,
            mul(mul(add(ctx, head_dim)?, ATTN_MAX_SLOTS)?, ATTN_MAX_BATCH)?,
            vocab.max(mul(batch, wide.max(model))?),
        ];
        let mut scratch = 0u64;
        for len in floats {
            scratch = add(scratch, mul(len, 4)?)?;
        }
        let row = mul(checked_ceil_div(input, 32)?, Q8_0_BLOCK_BYTES as u64)?;
        scratch = add(scratch, mul(batch, row)?)?;
        if info.has_k_quant {
            let row = mul(
                checked_ceil_div(input, QK_K as u64)?,
                Q8_K_BLOCK_BYTES as u64,
            )?;
            scratch = add(scratch, mul(batch, row)?)?;
        }
        // Small tensors kept as f32: four norms a layer, the head norm, the
        // kernels, the query and key norms and the rotation divisors.
        let norms = mul(add(mul(n_layers, 4)?, 1)?, dim)?;
        let kernels = mul(mul(conv, width)?, dim)?;
        let heads = add(mul(mul(attention, 2)?, head_dim)?, head_dim / 2)?;
        let copies = mul(sum3(norms, kernels, heads)?, 4)?;
        (kv_cache, scratch, copies, mul(n_layers, 768)?)
    } else {
        let kv_elems = mul(mul(mul(n_layers, 2)?, ctx)?, kv_dim)?;
        let kv_cache = config.kv.bytes(kv_elems)?;

        let x_len = mul(batch, dim)?;
        let k_len = mul(batch, kv_dim)?;
        let h_len = mul(batch, hidden)?;
        let max_dim = dim.max(hidden);
        let q8_blocks = checked_ceil_div(max_dim, 32)?;
        let q8_row = mul(q8_blocks, Q8_0_BLOCK_BYTES as u64)?;
        let q8_len = mul(batch, q8_row)?;
        let batch_rows = mul(batch, max_dim)?;
        let staging_rows = vocab.max(batch_rows);
        let scores_len = mul(mul(add(ctx, head_dim)?, ATTN_MAX_SLOTS)?, ATTN_MAX_BATCH)?;
        let f32_lens = [
            x_len, x_len, // x, xb
            x_len, // q
            k_len, k_len, // k, v
            h_len, h_len,      // gate, up
            vocab,      // logits
            scores_len, // scores
            head_dim, head_dim, // rope, head_out
        ];
        let mut scratch_bytes = 0u64;
        for len in f32_lens {
            scratch_bytes = add(scratch_bytes, mul(len, 4)?)?;
        }
        scratch_bytes = add(scratch_bytes, q8_len)?;
        if info.has_k_quant {
            let q8_k_row = mul(
                checked_ceil_div(max_dim, QK_K as u64)?,
                Q8_K_BLOCK_BYTES as u64,
            )?;
            scratch_bytes = add(scratch_bytes, mul(batch, q8_k_row)?)?;
        }
        scratch_bytes = add(scratch_bytes, mul(staging_rows, 4)?)?;
        let graph_bytes = if info.arch.as_deref() == Some("granitemoe") {
            granite_graph_bytes()
        } else {
            llama_graph_bytes()
        };
        let runtime_buffers = add(scratch_bytes, graph_bytes)?;

        // Resident model heap: output_norm + 2 norms per layer.
        let norm_copies = mul(add(1, mul(2, n_layers)?)?, mul(dim, 4)?)?;
        // Approximate `Vec<Layer>`: 7 WeightMatrix + 2 Vec headers per layer.
        let layer_descriptors = mul(n_layers, 336)?;
        (kv_cache, runtime_buffers, norm_copies, layer_descriptors)
    };

    let shards = u64::from(info.shard_count.max(1));
    let align_slack = mul(shards, ALIGN as u64 - 1)?;
    let loaded = info.file_size;
    let weights = sum3(add(loaded, align_slack)?, norm_copies, layer_descriptors)?;

    // --- Tokenizer tables (tokens, scores, kinds, BTreeMaps) ---
    let tokens = vocab;
    let token_bytes = info.tokenizer_token_bytes;
    let merges = info.tokenizer_merges.unwrap_or(0);
    let merge_bytes = info.tokenizer_merge_bytes;
    let tokenizer = add(
        add(mul(2, token_bytes)?, mul(tokens, 88)?)?,
        add(mul(merge_bytes, 1)?, mul(merges, 64)?)?,
    )?;
    let tokenizer = add(tokenizer, 4096)?;

    // --- Transient parse/verify working set ---
    let header_kv = mul(info.kv_count, 64)?;
    let table = mul(info.tensor_count, 96)?;
    let per_shard = add(header_kv, table)?;
    let temporary = add(
        add(mul(per_shard, shards)?, 64 * 1024)?,
        LoadConfig::default().chunk() as u64,
    )?;

    let total = add(
        add(add(weights, kv_cache)?, add(runtime_buffers, tokenizer)?)?,
        add(temporary, config.platform_reserve)?,
    )?;

    Ok(MemoryEstimate {
        weights,
        kv_cache,
        runtime_buffers,
        tokenizer,
        temporary,
        platform_reserve: config.platform_reserve,
        total,
        storage: info.file_size,
    })
}

/// Header metadata a paged provider keeps: descriptors and names per tensor,
/// plus the retained key/values (rotation arrays as 4-byte integers).
fn paged_metadata_bytes(info: &ModelInfo) -> Result<u64, EstimateError> {
    sum3(
        mul(info.tensor_count, 256)?,
        mul(info.kv_count, 128)?,
        mul(info.rotation_bytes.unwrap_or(0), 5)?,
    )
}

/// Memory of a paged session without its weight frames. `weights` holds only
/// what stays resident: header metadata, the f32 copies of the small tensors,
/// layer descriptors and rotation tables. No tokenizer is counted unless
/// `tokenizer` asks for it.
pub fn estimate_paged(
    info: &ModelInfo,
    config: &RuntimeConfig,
    tokenizer: bool,
) -> Result<MemoryEstimate, EstimateError> {
    let mut est = estimate(info, config)?;
    let align_slack = mul(u64::from(info.shard_count.max(1)), ALIGN as u64 - 1)?;
    let copies = est.weights - info.file_size - align_slack;
    est.weights = add(copies, paged_metadata_bytes(info)?)?;
    if !tokenizer {
        est.tokenizer = 0;
    }
    est.total = add(
        add(add(est.weights, est.kv_cache)?, est.runtime_buffers)?,
        sum3(est.tokenizer, est.temporary, est.platform_reserve)?,
    )?;
    Ok(est)
}

/// Smallest frame cache a paged load accepts: one frame, and the largest
/// small tensor (the provider reads it under the same cap), which is the
/// DeltaNet convolution weight or a `dim`-wide norm.
pub fn paged_min_cache_bytes(info: &ModelInfo, frame_bytes: u64) -> u64 {
    let norm = info.embedding.unwrap_or(0).saturating_mul(4);
    let conv = match (info.ssm_conv_kernel, info.ssm_groups, info.ssm_state_size) {
        (Some(kernel), Some(groups), Some(state)) => groups
            .saturating_mul(state)
            .saturating_mul(2)
            .saturating_add(info.ssm_inner.unwrap_or(0))
            .saturating_mul(kernel)
            .saturating_mul(4),
        _ => 0,
    };
    frame_bytes.max(norm).max(conv)
}

/// Frame-cache bytes left of a total `ram_budget` for a paged run, or the
/// estimate (with the minimum cache in `total`) when not even
/// `min_cache_bytes` (see [`paged_min_cache_bytes`]) fit.
/// Per-frame bookkeeping is held back at 1/512 of the cache.
pub fn paged_frame_budget(
    fixed: &MemoryEstimate,
    min_cache_bytes: u64,
    ram_budget: u64,
) -> Result<u64, MemoryEstimate> {
    let spare = ram_budget.saturating_sub(fixed.total);
    // floor(spare * 512 / 513): `frame_bytes` fits exactly when `spare` is at
    // least `frame_bytes + ceil(frame_bytes / 512)`.
    let cache = spare - spare.div_ceil(513);
    if cache >= min_cache_bytes && min_cache_bytes > 0 {
        return Ok(cache);
    }
    let mut needed = *fixed;
    needed.total = fixed
        .total
        .saturating_add(min_cache_bytes)
        .saturating_add(min_cache_bytes.div_ceil(512));
    Err(needed)
}

/// Convenience: estimate from `info` and compare with an available heap
/// budget. Returns the estimate either way (callers can format the breakdown).
pub fn estimate_within_budget(
    info: &ModelInfo,
    config: &RuntimeConfig,
    available: u64,
) -> Result<MemoryEstimate, (MemoryEstimate, EstimateError)> {
    match estimate(info, config) {
        Ok(e) if e.total <= available => Ok(e),
        Ok(e) => Err((e, EstimateError::InvalidConfig("budget"))),
        Err(err) => Err((MemoryEstimate::default(), err)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    /// SmolLM2-135M geometry (llama, 30 layers, GQA 9/3, head_dim 64,
    /// hidden 1536, vocab 49152, context 8192) with synthetic sizes.
    fn smollm2_info() -> ModelInfo {
        ModelInfo {
            gguf_version: 3,
            name: None,
            arch: Some(String::from("llama")),
            quant: String::from("Q4_0"),
            file_type: Some(2),
            params: 135_000_000,
            context_len: Some(8192),
            embedding: Some(576),
            hidden_dim: Some(1536),
            layers: Some(30),
            n_heads: Some(9),
            n_kv_heads: Some(3),
            head_dim: Some(64),
            rope_dims: Some(64),
            vocab: Some(49152),
            tokenizer_merges: Some(49151),
            tokenizer_token_bytes: 900_000,
            tokenizer_merge_bytes: 1_200_000,
            tokenizer: Some(String::from("gpt2")),
            file_size: 90_000_000,
            tensor_count: 242,
            kv_count: 120,
            shard_count: 1,
            data_offset: 1000,
            deltanet_layers: None,
            attention_layers: None,
            ssm_conv_kernel: None,
            ssm_state_size: None,
            ssm_groups: None,
            ssm_v_heads: None,
            ssm_inner: None,
            supported: true,
            unsupported_reason: None,
            has_k_quant: false,
            rotation_bytes: None,
        }
    }

    #[test]
    fn smollm2_geometry_formulas_match_inference_core() {
        let info = smollm2_info();
        let est = estimate(&info, &RuntimeConfig::new(512, 64 << 20)).unwrap();
        // 30 layers * 2 (K/V) * 512 ctx * (3*64 kv_dim) * 4 bytes.
        assert_eq!(est.kv_cache, 30 * 2 * 512 * 192 * 4);
        // Scratch from inference-core Session::new for ctx=512 plus the
        // prebuilt graph/plan/execution-state heap (22_576 B).
        assert_eq!(est.runtime_buffers, 899_072 + 22_576);
        // Storage on disk is reported separately and excluded from total.
        assert_eq!(est.storage, 90_000_000);
        assert_eq!(est.platform_reserve, 64 << 20);
        assert_eq!(
            est.total,
            est.weights
                + est.kv_cache
                + est.runtime_buffers
                + est.tokenizer
                + est.temporary
                + est.platform_reserve
        );
        assert!(est.weights > est.storage);
        assert!(est.total > est.storage);
        // Long context increases KV linearly.
        let long = estimate(&info, &RuntimeConfig::new(2048, 0)).unwrap();
        assert_eq!(long.kv_cache, 30 * 2 * 2048 * 192 * 4);
    }

    #[test]
    fn granite_estimate_includes_granite_graph_bytes() {
        let mut info = smollm2_info();
        info.arch = Some(String::from("granitemoe"));
        let est = estimate(&info, &RuntimeConfig::new(512, 0)).unwrap();
        // Same scratch formula as Llama plus the Granite graph topology
        // (unscaled embed, 12-node layer, 4-node head, container 1496 B).
        assert_eq!(est.runtime_buffers, 899_072 + 21_406);
    }

    #[test]
    fn rejects_bad_geometry_and_context_overflow() {
        let info = smollm2_info();
        assert_eq!(
            estimate(&info, &RuntimeConfig::new(8193, 0)).unwrap_err(),
            EstimateError::InvalidConfig("context_len")
        );
        let mut missing = smollm2_info();
        missing.hidden_dim = None;
        assert_eq!(
            estimate(&missing, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::Missing("feed_forward_length")
        );
        let mut zero = smollm2_info();
        zero.layers = Some(0);
        assert_eq!(
            estimate(&zero, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::InvalidConfig("zero dimension")
        );
        let mut huge = smollm2_info();
        huge.file_size = u64::MAX;
        assert_eq!(
            estimate(&huge, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::Overflow
        );
        let (_, err) =
            estimate_within_budget(&info, &RuntimeConfig::new(512, 0), 1024).unwrap_err();
        assert_eq!(err, EstimateError::InvalidConfig("budget"));
    }

    /// Qwen3.5-0.8B geometry from the real GGUF header (trunk 24 layers:
    /// 18 DeltaNet + 6 attention, SSM state/conv, 248320 vocab).
    fn qwen35_info() -> ModelInfo {
        ModelInfo {
            gguf_version: 3,
            name: Some(String::from("Qwen3.5 0.8B")),
            arch: Some(String::from("qwen35")),
            quant: String::from("Q4_0"),
            file_type: Some(2),
            params: 800_000_000,
            context_len: Some(262_144),
            embedding: Some(1024),
            hidden_dim: Some(3584),
            layers: Some(24),
            n_heads: Some(8),
            n_kv_heads: Some(2),
            head_dim: Some(256),
            rope_dims: Some(64),
            vocab: Some(248_320),
            tokenizer_merges: Some(247_587),
            tokenizer_token_bytes: 5_000_000,
            tokenizer_merge_bytes: 3_000_000,
            tokenizer: Some(String::from("gpt2")),
            file_size: 447_000_000,
            tensor_count: 299,
            kv_count: 26,
            shard_count: 1,
            data_offset: 6_000_000,
            deltanet_layers: Some(18),
            attention_layers: Some(6),
            ssm_conv_kernel: Some(4),
            ssm_state_size: Some(128),
            ssm_groups: Some(16),
            ssm_v_heads: Some(16),
            ssm_inner: Some(2048),
            supported: true,
            unsupported_reason: None,
            has_k_quant: false,
            rotation_bytes: None,
        }
    }

    #[test]
    fn qwen35_estimator_formulas() {
        let info = qwen35_info();
        let ctx = 2048u64;
        let est = estimate(&info, &RuntimeConfig::new(ctx as usize, 64 << 20)).unwrap();
        // KV (attention layers only): 2 * 6 * (2*256) * ctx * 4.
        let attn_kv = 2 * 6 * 512 * ctx * 4;
        // DeltaNet recurrent state: 18 * 16 v-heads * 128 * 128 * 4.
        let recurrent = 18 * 16 * 128 * 128 * 4;
        // Conv state: 18 * (4-1) * (2*16*128 + 2048) * 4.
        let conv_channels = 2 * 16 * 128 + 2048;
        assert_eq!(conv_channels, 6144);
        let conv = 18 * 3 * conv_channels * 4;
        assert_eq!(est.kv_cache, attn_kv + recurrent + conv);
        assert_eq!(est.kv_cache, 70_533_120);

        // Batched scratch formula (kernel default batch = 16).
        let batch = 16u64;
        let qkv_rows = 2 * 16 * 128 + 2 * 2048;
        assert_eq!(qkv_rows, 8192);
        let q_len = 8 * 256;
        let kv_dim = 2 * 256;
        let scores_len = (ctx + 256) * ATTN_MAX_SLOTS * ATTN_MAX_BATCH;
        let f32_lens = [
            1024 * batch,
            1024 * batch,
            qkv_rows * batch,
            conv_channels,
            32 * batch,
            q_len,
            kv_dim * batch,
            kv_dim * batch,
            3584 * batch,
            3584 * batch,
            2048 * batch,
            248_320,
            scores_len,
            256,
            64,
            128,
        ];
        let q8_row = 3584usize.div_ceil(32) as u64 * Q8_0_BLOCK_BYTES as u64;
        let staging_rows = 248_320u64;
        let expected_scratch = f32_lens.iter().sum::<u64>() * 4 + q8_row * batch + staging_rows * 4;
        assert_eq!(est.runtime_buffers, expected_scratch + 24_748);
        assert_eq!(est.runtime_buffers, 3_984_640 + 24_748);
        let est64 = estimate(
            &info,
            &RuntimeConfig::new(ctx as usize, 64 << 20).with_prefill_batch(64),
        )
        .unwrap();
        assert_eq!(est64.runtime_buffers, 9_234_348);
        assert_eq!(
            estimate(
                &info,
                &RuntimeConfig::new(ctx as usize, 0).with_prefill_batch(129)
            )
            .unwrap_err(),
            EstimateError::InvalidConfig("prefill_batch")
        );

        // Weights: loaded bytes + alignment slack + norm copies + descriptors.
        let norm_elems = 1024 + 6 * (2 * 1024 + 2 * 256) + 18 * (2 * 1024 + 128 + 2 * 16);
        let conv_elems = 18 * 4 * conv_channels;
        let expected_weights =
            info.file_size + (ALIGN as u64 - 1) + (norm_elems + conv_elems) * 4 + 24 * 1536;
        assert_eq!(est.weights, expected_weights);

        // Tokenizer table estimate: 248320 tokens + 247587 merges.
        let expected_tokenizer = 2 * info.tokenizer_token_bytes
            + 248_320 * 88
            + info.tokenizer_merge_bytes
            + 247_587 * 64
            + 4096;
        assert_eq!(est.tokenizer, expected_tokenizer);

        assert_eq!(est.storage, info.file_size);
        assert_eq!(
            est.total,
            est.weights
                + est.kv_cache
                + est.runtime_buffers
                + est.tokenizer
                + est.temporary
                + est.platform_reserve
        );
        // KV + recurrent/conv state grows with context only through KV.
        let long = estimate(&info, &RuntimeConfig::new(4096, 0)).unwrap();
        assert_eq!(long.kv_cache, est.kv_cache + attn_kv);
    }

    #[test]
    fn paged_minimum_cache_holds_a_frame_and_the_conv_weights() {
        let info = qwen35_info();
        // 4 * (2*16*128 + 2048) f32 values.
        assert_eq!(paged_min_cache_bytes(&info, 64 << 10), 4 * 6144 * 4);
        assert_eq!(paged_min_cache_bytes(&info, 1 << 20), 1 << 20);
        let fixed = estimate_paged(&info, &RuntimeConfig::new(512, 0), false).unwrap();
        let needed = paged_frame_budget(&fixed, 98_304, 0).unwrap_err().total;
        assert_eq!(paged_frame_budget(&fixed, 98_304, needed), Ok(98_304));
        assert!(paged_frame_budget(&fixed, 98_304, needed - 1).is_err());
    }

    #[test]
    fn k_quant_adds_q8_k_scratch_only_when_has_k_quant() {
        for batch in [PREFILL_BATCH, 64] {
            let base_opts = RuntimeConfig::new(512, 0).with_prefill_batch(batch as usize);
            let mut llama = smollm2_info();
            let base = estimate(&llama, &base_opts).unwrap();
            llama.has_k_quant = true;
            let k = estimate(&llama, &base_opts).unwrap();
            let expected = batch * (1536u64.div_ceil(QK_K as u64)) * Q8_K_BLOCK_BYTES as u64;
            assert_eq!(k.runtime_buffers, base.runtime_buffers + expected);
            assert_eq!(k.kv_cache, base.kv_cache);
            assert_eq!(k.weights, base.weights);

            let mut qwen = qwen35_info();
            let base = estimate(&qwen, &base_opts).unwrap();
            qwen.has_k_quant = true;
            let k = estimate(&qwen, &base_opts).unwrap();
            // Actual Qwen3.5 max_cols = max(dim 1024, hidden 3584, inner 2048,
            // attn_heads_dim 2048) = 3584.
            let expected = batch * (3584u64.div_ceil(QK_K as u64)) * Q8_K_BLOCK_BYTES as u64;
            assert_eq!(k.runtime_buffers, base.runtime_buffers + expected);
            assert_eq!(k.kv_cache, base.kv_cache);
        }
    }

    #[test]
    fn qwen35_estimator_rejects_missing_or_inconsistent_geometry() {
        let mut info = qwen35_info();
        info.ssm_conv_kernel = None;
        assert_eq!(
            estimate(&info, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::Missing("qwen35.ssm.conv_kernel")
        );
        let mut info = qwen35_info();
        info.deltanet_layers = Some(17);
        assert_eq!(
            estimate(&info, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::InvalidConfig("qwen35 geometry")
        );
        let mut info = qwen35_info();
        info.ssm_inner = Some(2047);
        assert_eq!(
            estimate(&info, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::InvalidConfig("qwen35 geometry")
        );
        let mut info = qwen35_info();
        info.ssm_conv_kernel = Some(0);
        assert_eq!(
            estimate(&info, &RuntimeConfig::new(512, 0)).unwrap_err(),
            EstimateError::InvalidConfig("qwen35 geometry")
        );
    }

    #[test]
    fn prefill_batch_policy_mirrors_the_engine() {
        for bytes in [0, 1 << 20, 530 << 20, 1200 << 20, 8 << 30, u64::MAX] {
            for layers in [0, 1, 24, 32, 80] {
                for workers in 0..=8 {
                    assert_eq!(
                        prefill_batch_for(bytes, layers, workers),
                        inference_core::prefill_batch_for(bytes, layers, workers)
                    );
                }
            }
        }
    }
}
