//! `bmllm.kv=`, `bmllm.attn=` and `bmllm.ctxmem=`: how the sessions of this boot
//! store K/V, which f16 attention kernel they take and which context mode they
//! start in. Pure parsing, so that the host can
//! test it (`platform/hosted/tests/kernel_boot_options.rs`).

use inference_core::KvType;

/// `bmllm.attn=`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Attention {
    /// The register kernel.
    #[default]
    Gemm,
    /// The kernel of the plain rounding that widens K/V once a batch.
    Shared,
    /// The older kernel, with the bits of `Shared`.
    Old,
}

fn value<'a>(args: &'a str, key: &str) -> Option<&'a str> {
    args.split_whitespace().find_map(|t| t.strip_prefix(key))
}

/// `bmllm.kv=f32|f16|q8_0`, f16 when absent. An unknown value is the error;
/// the caller says so and takes f16. The first occurrence wins.
pub fn kv_type(args: &str) -> Result<KvType, &str> {
    match value(args, "bmllm.kv=") {
        None | Some("f16") => Ok(KvType::F16),
        Some("f32") => Ok(KvType::F32),
        Some("q8_0") => Ok(KvType::Q8_0),
        Some(other) => Err(other),
    }
}

/// `bmllm.attn=old|shared|gemm`. An unknown value is the error; the caller says so
/// and keeps the default. The first occurrence wins.
pub fn attention(args: &str) -> Result<Attention, &str> {
    match value(args, "bmllm.attn=") {
        None | Some("gemm") => Ok(Attention::Gemm),
        Some("shared") => Ok(Attention::Shared),
        Some("old") => Ok(Attention::Old),
        Some(other) => Err(other),
    }
}

/// `bmllm.ctxmem=<preset>`, `full` when absent. The name is checked where the
/// presets are known.
pub fn context_mode(args: &str) -> &str {
    value(args, "bmllm.ctxmem=").unwrap_or("full")
}

/// The type a model with heads of `head_dim` can store: `q8_0` takes whole
/// blocks of 32 values, so another head size gets f32.
pub fn kv_for_head(asked: KvType, head_dim: usize) -> KvType {
    if asked == KvType::Q8_0 && !head_dim.is_multiple_of(32) {
        KvType::F32
    } else {
        asked
    }
}
