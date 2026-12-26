//! Validated `lfm3` configuration (Liquid AI LFM3 text models): a mix of gated
//! short convolutions, sliding-window attention and full attention, each
//! followed by a SwiGLU feed-forward block, with norms before and after both.

use crate::{
    at_most, layer_tensor_name, meta_f64, meta_usize, Gguf, GgufError, MetaValue, TensorHeader,
    VALUE_TYPE_BOOL, VALUE_TYPE_STRING,
};

/// Upper bound on `lfm3.block_count`.
pub const LFM3_MAX_LAYERS: usize = 128;
/// Upper bound on `lfm3.shortconv.l_cache`.
pub const LFM3_MAX_CONV: usize = 32;
/// Plausibility upper bound on `lfm3.context_length`.
pub const LFM3_MAX_SEQ_LEN: usize = 1 << 24;

/// Upper bound on `lfm3.attention.key_length` (the engine's scratch width).
pub const LFM3_MAX_HEAD_DIM: usize = 512;

/// What the first half of a layer is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lfm3Op {
    /// Gated short convolution.
    Conv,
    /// Attention over every earlier position.
    Full,
    /// Attention over the last [`Lfm3Config::window`] positions.
    Sliding,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lfm3Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Of the attention layers.
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    /// Positions a sliding layer attends to, its own included.
    pub window: usize,
    /// Convolution width, the current position included.
    pub conv_width: usize,
    /// Full attention; its frequencies are divided by `rope_freqs.weight`.
    pub rope_theta: f32,
    /// Sliding-window attention.
    pub rope_theta_sliding: f32,
    pub rms_eps: f32,
    /// Only `..n_layers` is meaningful.
    pub ops: [Lfm3Op; LFM3_MAX_LAYERS],
    /// `output.weight` absent: logits use `token_embd.weight`.
    pub tied_embeddings: bool,
}

impl Lfm3Config {
    /// Validates the metadata and the shape of every tensor the engine reads.
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, GgufError> {
        from_parts(
            |key| g.get(key),
            |name| g.tensor(name).map(|t| (t.dims, t.n_dims)),
        )
    }

    /// The same validation from a header alone.
    pub fn from_header<'a>(
        metadata: &[(&str, MetaValue<'a>)],
        tensors: &[TensorHeader<'_>],
    ) -> Result<Self, GgufError> {
        from_parts(
            |key| metadata.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
            |name| {
                tensors
                    .iter()
                    .find(|t| t.name == name)
                    .map(|t| (t.dims, t.n_dims))
            },
        )
    }

    pub fn layer_ops(&self) -> &[Lfm3Op] {
        &self.ops[..self.n_layers]
    }

    pub fn conv_layers(&self) -> usize {
        self.layer_ops()
            .iter()
            .filter(|o| **o == Lfm3Op::Conv)
            .count()
    }

    pub fn attention_layers(&self) -> usize {
        self.n_layers - self.conv_layers()
    }
}

fn from_parts<'a>(
    get: impl Fn(&'static str) -> Option<MetaValue<'a>>,
    tensor: impl Fn(&str) -> Option<([u64; 4], u32)>,
) -> Result<Lfm3Config, GgufError> {
    use GgufError::InvalidConfig as Bad;
    let req = |key: &'static str| get(key).ok_or(GgufError::MissingKey(key));
    match req("general.architecture")? {
        MetaValue::Str("lfm3") => {}
        MetaValue::Str(_) => return Err(GgufError::UnsupportedArchitecture),
        _ => return Err(GgufError::WrongKeyType("general.architecture")),
    }
    let u = |key: &'static str| -> Result<usize, GgufError> {
        match meta_usize(req(key)?, key)? {
            0 => Err(Bad(key)),
            v => Ok(v),
        }
    };
    let f = |key: &'static str| -> Result<f32, GgufError> {
        let v = meta_f64(req(key)?, key)? as f32;
        if v.is_finite() && v > 0.0 {
            Ok(v)
        } else {
            Err(Bad(key))
        }
    };

    let n_layers = u("lfm3.block_count")?;
    let dim = u("lfm3.embedding_length")?;
    let hidden_dim = u("lfm3.feed_forward_length")?;
    let n_heads = u("lfm3.attention.head_count")?;
    let head_dim = u("lfm3.attention.key_length")?;
    let max_seq_len = u("lfm3.context_length")?;
    let window = u("lfm3.attention.sliding_window")?;
    let conv_width = u("lfm3.shortconv.l_cache")?;
    let rope_theta = f("lfm3.rope.freq_base")?;
    let rope_theta_sliding = f("lfm3.rope.freq_base_swa")?;
    let rms_eps = f("lfm3.attention.layer_norm_rms_epsilon")?;
    if n_layers > LFM3_MAX_LAYERS {
        return Err(Bad("lfm3.block_count"));
    }
    if max_seq_len > LFM3_MAX_SEQ_LEN {
        return Err(Bad("lfm3.context_length"));
    }
    at_most("lfm3.attention.sliding_window", window, LFM3_MAX_SEQ_LEN)?;
    at_most("lfm3.attention.key_length", head_dim, LFM3_MAX_HEAD_DIM)?;
    if !(2..=LFM3_MAX_CONV).contains(&conv_width) {
        return Err(Bad("lfm3.shortconv.l_cache"));
    }
    if !head_dim.is_multiple_of(2) || u("lfm3.attention.value_length")? != head_dim {
        return Err(Bad("lfm3.attention.key_length"));
    }
    if u("lfm3.rope.dimension_count")? != head_dim {
        return Err(Bad("lfm3.rope.dimension_count"));
    }

    const KV: &str = "lfm3.attention.head_count_kv";
    const SLIDING: &str = "lfm3.attention.sliding_window_pattern";
    let array = |key: &'static str| match req(key)? {
        MetaValue::Array(a) if a.len == n_layers => Ok(a),
        MetaValue::Array(_) => Err(Bad(key)),
        _ => Err(GgufError::WrongKeyType(key)),
    };
    let kv = array(KV)?;
    let sliding = array(SLIDING)?;
    if sliding.elem_type != VALUE_TYPE_BOOL || sliding.raw.len() != n_layers {
        return Err(Bad(SLIDING));
    }
    let mut ops = [Lfm3Op::Conv; LFM3_MAX_LAYERS];
    let mut n_kv_heads = 0usize;
    for (i, op) in ops.iter_mut().take(n_layers).enumerate() {
        let heads = usize::try_from(kv.int_at(i).ok_or(Bad(KV))?).map_err(|_| Bad(KV))?;
        let slides = sliding.raw[i] != 0;
        *op = match (heads, slides) {
            (0, false) => Lfm3Op::Conv,
            (0, true) => return Err(Bad(SLIDING)),
            (_, false) => Lfm3Op::Full,
            (_, true) => Lfm3Op::Sliding,
        };
        if heads != 0 {
            if n_kv_heads != 0 && heads != n_kv_heads {
                return Err(Bad(KV));
            }
            n_kv_heads = heads;
        }
    }
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(Bad(KV));
    }

    let vocab_size = match req("tokenizer.ggml.tokens")? {
        MetaValue::Array(a) if a.elem_type == VALUE_TYPE_STRING && a.len > 0 => a.len,
        _ => return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens")),
    };

    let check = |name: &str, expected: &[usize]| -> Result<(), GgufError> {
        let (dims, n_dims) = tensor(name).ok_or(GgufError::MissingTensor)?;
        let same = n_dims as usize == expected.len()
            && dims.iter().zip(expected).all(|(&d, &e)| d == e as u64);
        same.then_some(()).ok_or(GgufError::BadTensorShape)
    };
    let span = n_heads
        .checked_mul(head_dim)
        .ok_or(Bad("lfm3.attention.head_count"))?;
    let kv_dim = n_kv_heads * head_dim;
    let gated = dim.checked_mul(3).ok_or(Bad("lfm3.embedding_length"))?;
    for (layer, op) in ops.iter().enumerate().take(n_layers) {
        let common: [(&str, &[usize]); 7] = [
            ("attn_norm.weight", &[dim]),
            ("post_attention_norm.weight", &[dim]),
            ("ffn_norm.weight", &[dim]),
            ("post_ffw_norm.weight", &[dim]),
            ("ffn_gate.weight", &[dim, hidden_dim]),
            ("ffn_up.weight", &[dim, hidden_dim]),
            ("ffn_down.weight", &[hidden_dim, dim]),
        ];
        let conv: [(&str, &[usize]); 3] = [
            ("shortconv.conv.weight", &[conv_width, dim]),
            ("shortconv.in_proj.weight", &[dim, gated]),
            ("shortconv.out_proj.weight", &[dim, dim]),
        ];
        let attention: [(&str, &[usize]); 7] = [
            ("attn_q.weight", &[dim, span]),
            ("attn_k.weight", &[dim, kv_dim]),
            ("attn_v.weight", &[dim, kv_dim]),
            ("attn_output.weight", &[span, dim]),
            ("attn_gate.weight", &[dim, n_heads]),
            ("attn_q_norm.weight", &[head_dim]),
            ("attn_k_norm.weight", &[head_dim]),
        ];
        let own: &[(&str, &[usize])] = if *op == Lfm3Op::Conv {
            &conv
        } else {
            &attention
        };
        for (suffix, dims) in common.iter().chain(own) {
            let mut buf = [0u8; 64];
            let name =
                layer_tensor_name(&mut buf, layer, suffix).ok_or(Bad("layer tensor name"))?;
            check(name, dims)?;
        }
    }
    check("token_embd.weight", &[dim, vocab_size])?;
    check("output_norm.weight", &[dim])?;
    if ops[..n_layers].contains(&Lfm3Op::Full) {
        check("rope_freqs.weight", &[head_dim / 2])?;
    }
    let tied_embeddings = tensor("output.weight").is_none();
    if !tied_embeddings {
        check("output.weight", &[dim, vocab_size])?;
    }
    Ok(Lfm3Config {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        window,
        conv_width,
        rope_theta,
        rope_theta_sliding,
        rms_eps,
        ops,
        tied_embeddings,
    })
}
