//! The tensors a `llama` or `granitemoe` model must hold, checked from names,
//! shapes and types alone. The loader makes the same checks on the real
//! tensors; this is for header-only callers, and a test compares the two.
//! (`qwen35` and `lfm3` shapes are part of their config checks.)

use crate::{layer_tensor_name, GgufError, GraniteMoeConfig, LlamaConfig};
use compute::GgmlType;

/// `(dims, n_dims, ggml type id)` of the named tensor.
pub type ShapeOf<'f> = dyn Fn(&str) -> Option<([u64; 4], u32, u32)> + 'f;

/// Which types a tensor may have.
#[derive(Clone, Copy)]
enum Kind {
    /// Read as `f32` values.
    Vector,
    /// Any type the engine multiplies with.
    Matrix,
    /// A stack of expert matrices.
    Experts,
}

fn check(
    tensor: &ShapeOf<'_>,
    name: &str,
    expected: &[usize],
    kind: Kind,
) -> Result<(), GgufError> {
    let (dims, n_dims, ty) = tensor(name).ok_or(GgufError::MissingTensor)?;
    let fits = match (kind, GgmlType::from_id(ty)) {
        (Kind::Vector, Some(t)) => t == GgmlType::F32,
        (Kind::Matrix, Some(_)) => true,
        (Kind::Experts, Some(t)) => matches!(
            t,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Q4_0 | GgmlType::Q8_0
        ),
        (_, None) => false,
    };
    if !fits {
        return Err(GgufError::UnsupportedTensorType { ggml_type: ty });
    }
    let same = n_dims as usize == expected.len()
        && dims.iter().zip(expected).all(|(&d, &e)| d == e as u64);
    same.then_some(()).ok_or(GgufError::BadTensorShape)
}

fn check_layer(
    tensor: &ShapeOf<'_>,
    layer: usize,
    suffix: &str,
    expected: &[usize],
    kind: Kind,
) -> Result<(), GgufError> {
    let mut buf = [0u8; 64];
    let name = layer_tensor_name(&mut buf, layer, suffix).ok_or(GgufError::MissingTensor)?;
    check(tensor, name, expected, kind)
}

fn check_outer(
    tensor: &ShapeOf<'_>,
    dim: usize,
    vocab: usize,
    tied: bool,
) -> Result<(), GgufError> {
    check(tensor, "token_embd.weight", &[dim, vocab], Kind::Matrix)?;
    if !tied {
        check(tensor, "output.weight", &[dim, vocab], Kind::Matrix)?;
    }
    check(tensor, "output_norm.weight", &[dim], Kind::Vector)
}

/// The tensors of a validated `llama` config.
pub fn check_llama(cfg: &LlamaConfig, tensor: &ShapeOf<'_>) -> Result<(), GgufError> {
    let (dim, hidden) = (cfg.dim, cfg.hidden_dim);
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    check_outer(tensor, dim, cfg.vocab_size, cfg.tied_embeddings)?;
    for layer in 0..cfg.n_layers {
        for suffix in ["attn_norm.weight", "ffn_norm.weight"] {
            check_layer(tensor, layer, suffix, &[dim], Kind::Vector)?;
        }
        for (suffix, dims) in [
            ("attn_q.weight", [dim, dim]),
            ("attn_k.weight", [dim, kv_dim]),
            ("attn_v.weight", [dim, kv_dim]),
            ("attn_output.weight", [dim, dim]),
            ("ffn_gate.weight", [dim, hidden]),
            ("ffn_up.weight", [dim, hidden]),
            ("ffn_down.weight", [hidden, dim]),
        ] {
            check_layer(tensor, layer, suffix, &dims, Kind::Matrix)?;
        }
    }
    Ok(())
}

/// The tensors of a validated `granitemoe` config.
pub fn check_granite_moe(cfg: &GraniteMoeConfig, tensor: &ShapeOf<'_>) -> Result<(), GgufError> {
    let (dim, hidden) = (cfg.dim, cfg.hidden_dim);
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let experts = usize::from(cfg.n_expert);
    check_outer(tensor, dim, cfg.vocab_size, cfg.tied_embeddings)?;
    for layer in 0..cfg.n_layers {
        for suffix in ["attn_norm.weight", "ffn_norm.weight"] {
            check_layer(tensor, layer, suffix, &[dim], Kind::Vector)?;
        }
        for (suffix, dims) in [
            ("attn_q.weight", [dim, dim]),
            ("attn_k.weight", [dim, kv_dim]),
            ("attn_v.weight", [dim, kv_dim]),
            ("attn_output.weight", [dim, dim]),
        ] {
            check_layer(tensor, layer, suffix, &dims, Kind::Matrix)?;
        }
        check_layer(
            tensor,
            layer,
            "ffn_gate_inp.weight",
            &[dim, experts],
            Kind::Vector,
        )?;
        for (suffix, dims) in [
            ("ffn_gate_exps.weight", [dim, hidden, experts]),
            ("ffn_up_exps.weight", [dim, hidden, experts]),
            ("ffn_down_exps.weight", [hidden, dim, experts]),
        ] {
            check_layer(tensor, layer, suffix, &dims, Kind::Experts)?;
        }
        if cfg.n_ff_shexp > 0 {
            for (suffix, dims) in [
                ("ffn_gate_shexp.weight", [dim, cfg.n_ff_shexp]),
                ("ffn_up_shexp.weight", [dim, cfg.n_ff_shexp]),
                ("ffn_down_shexp.weight", [cfg.n_ff_shexp, dim]),
            ] {
                check_layer(tensor, layer, suffix, &dims, Kind::Matrix)?;
            }
        }
    }
    Ok(())
}
