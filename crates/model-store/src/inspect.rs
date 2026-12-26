//! Header-only GGUF inspection through a bounded read window.
//!
//! Reads the 24-byte header, the KV region (skipping large arrays such as the
//! tokenizer vocabulary by seeking) and the tensor-info table through one
//! fixed-size [`ReadWindow`] (at most 64 KiB and never larger than the file).
//! A refill may read ahead by at most one window; inspection never consumes
//! tensor data. Memory use is one window, one small scratch buffer plus bounded
//! metadata, independent of file size.

use crate::reader::{zeroed, FileRead, ReadAt, ReadWindow, SliceRead};
use crate::ModelError;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use compute::GgmlType;
use model_format::lfm3::Lfm3Config;
use model_format::{
    granite_moe_config_from_header, hadamard, llama_config_from_header, qwen35_config_from_header,
    shapes, GgufError, MetaArray, MetaValue, TensorHeader,
};
use storage_api::FileStore;

/// Bounds for untrusted headers (mirror `model_format::Limits`, plus a cap on
/// how many header bytes may be walked).
#[derive(Clone, Copy, Debug)]
pub struct InspectLimits {
    pub max_tensors: u64,
    pub max_metadata_kv: u64,
    pub max_string_len: u64,
    pub max_array_len: u64,
    /// Highest file offset the header (KV + tensor infos) may extend to.
    pub max_header_bytes: u64,
    /// Maximum `read_at` request size and read-window capacity (capped at
    /// [`MAX_READ_WINDOW`]).
    pub chunk: usize,
}

/// [`ModelInfo::unsupported_reason`] for a tensor type the engine lacks. It
/// needs no file but the one that has the tensor.
pub const UNSUPPORTED_TYPE: &str = "tensor type not supported by this engine";
/// The same for the architecture.
pub const UNSUPPORTED_ARCH: &str = "unsupported architecture";

/// Upper bound for the inspection read window.
const MAX_READ_WINDOW: usize = 64 * 1024;

impl Default for InspectLimits {
    fn default() -> Self {
        Self {
            max_tensors: 65_536,
            max_metadata_kv: 65_536,
            max_string_len: 1 << 20,
            max_array_len: 1 << 22,
            max_header_bytes: 64 << 20,
            chunk: MAX_READ_WINDOW,
        }
    }
}

/// What can be known about a model without loading it.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub gguf_version: u32,
    /// `general.name`, if present.
    pub name: Option<String>,
    /// `general.architecture`, if present.
    pub arch: Option<String>,
    /// Dominant tensor type by byte size (e.g. `Q4_0`).
    pub quant: String,
    /// `general.file_type`, if present.
    pub file_type: Option<u32>,
    /// Sum of tensor element counts.
    pub params: u64,
    pub context_len: Option<u64>,
    pub embedding: Option<u64>,
    pub hidden_dim: Option<u64>,
    pub layers: Option<u64>,
    pub n_heads: Option<u64>,
    pub n_kv_heads: Option<u64>,
    pub head_dim: Option<u64>,
    /// `*.rope.dimension_count`, when present (Qwen3.5 partial RoPE width).
    pub rope_dims: Option<u64>,
    /// Length of `tokenizer.ggml.tokens`.
    pub vocab: Option<u64>,
    /// Length of `tokenizer.ggml.merges`.
    pub tokenizer_merges: Option<u64>,
    /// Total UTF-8 payload bytes of token strings / merge strings.
    pub tokenizer_token_bytes: u64,
    pub tokenizer_merge_bytes: u64,
    /// `tokenizer.ggml.model` (e.g. `llama`, `gpt2`).
    pub tokenizer: Option<String>,
    pub file_size: u64,
    pub tensor_count: u64,
    pub kv_count: u64,
    /// Number of GGUF shards (1 for a single-file model).
    pub shard_count: u16,
    /// File offset where tensor data starts.
    pub data_offset: u64,
    /// qwen35: trunk layers using Gated DeltaNet (`ssm.*` fields below are
    /// `None` for llama models).
    pub deltanet_layers: Option<u64>,
    /// qwen35: trunk layers using gated full attention (KV-cached).
    pub attention_layers: Option<u64>,
    pub ssm_conv_kernel: Option<u64>,
    pub ssm_state_size: Option<u64>,
    pub ssm_groups: Option<u64>,
    pub ssm_v_heads: Option<u64>,
    pub ssm_inner: Option<u64>,
    /// Whether the architecture and tensor types are supported. Full model
    /// validation still happens in the inference loader.
    pub supported: bool,
    pub unsupported_reason: Option<&'static str>,
    /// True when any tensor uses a K-quant weight type (`Q4_K`/`Q5_K`/`Q6_K`).
    /// Header-only flag used to add the conditional Q8_K scratch term to the
    /// runtime estimate.
    pub has_k_quant: bool,
    /// Heap bytes of the `prism.hadamard.*` sign tables and weight names;
    /// `None` when the model is not rotated (or its metadata is refused).
    pub rotation_bytes: Option<u64>,
}

/// Inspect a file in a `FileStore`.
pub fn inspect_file(
    store: &mut dyn FileStore,
    path: &str,
    limits: &InspectLimits,
) -> Result<ModelInfo, ModelError> {
    inspect(&mut FileRead { store, path }, limits)
}

/// Inspect an in-memory (embedded) blob.
pub fn inspect_bytes(bytes: &[u8], limits: &InspectLimits) -> Result<ModelInfo, ModelError> {
    inspect(&mut SliceRead(bytes), limits)
}

/// Header-only split metadata plus every tensor name in one shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitHeader {
    pub split_no: Option<u16>,
    pub split_count: Option<u16>,
    pub split_tensors_count: Option<i32>,
    pub tensor_names: Vec<String>,
    pub declared_tensors: u64,
}

/// Read split keys and tensor names from a shard header with bounded reads.
pub fn read_shard_header_file(
    store: &mut dyn FileStore,
    path: &str,
    limits: &InspectLimits,
) -> Result<SplitHeader, ModelError> {
    read_shard_header(&mut FileRead { store, path }, limits)
}

fn read_shard_header(src: &mut dyn ReadAt, lim: &InspectLimits) -> Result<SplitHeader, ModelError> {
    let file_size = src.size()?;
    let window = ReadWindow::new(src, lim.chunk.clamp(1, MAX_READ_WINDOW))?;
    let mut w = Win {
        window,
        buf: zeroed(512)?,
        pos: 0,
        file_size,
        max_end: lim.max_header_bytes,
        reserve: 0,
    };
    if w.take(4)? != b"GGUF" {
        return Err(ModelError::BadMagic);
    }
    let version = w.u32()?;
    if version != 2 && version != 3 {
        return Err(ModelError::UnsupportedVersion(version));
    }
    let declared_tensors = w.u64()?;
    if declared_tensors > lim.max_tensors {
        return Err(ModelError::Limit("tensors"));
    }
    let kv_count = w.u64()?;
    if kv_count > lim.max_metadata_kv {
        return Err(ModelError::Limit("metadata_kv"));
    }
    let mut split_no = None;
    let mut split_count = None;
    let mut split_tensors_count = None;
    let mut alignment = 32u64;
    for index in 0..kv_count {
        let after = (kv_count - 1 - index)
            .saturating_mul(MIN_KV_BYTES)
            .saturating_add(declared_tensors.saturating_mul(MIN_TENSOR_BYTES));
        w.set_reserve(after);
        let key = w.string(lim, 512)?.ok_or(ModelError::Limit("key_len"))?;
        let v = read_value(&mut w, lim, false, false, false)?;
        match key.as_str() {
            "split.no" => {
                let n = match v.kind {
                    ValKind::Uint(n) => {
                        u16::try_from(n).map_err(|_| ModelError::Split("split.no"))?
                    }
                    _ => return Err(ModelError::Split("split.no")),
                };
                split_no = Some(n);
            }
            "split.count" => {
                let n = match v.kind {
                    ValKind::Uint(n) => {
                        u16::try_from(n).map_err(|_| ModelError::Split("split.count"))?
                    }
                    _ => return Err(ModelError::Split("split.count")),
                };
                split_count = Some(n);
            }
            "split.tensors.count" => {
                let n = match v.kind {
                    ValKind::Uint(n) => {
                        i32::try_from(n).map_err(|_| ModelError::Split("split.tensors.count"))?
                    }
                    _ => return Err(ModelError::Split("split.tensors.count")),
                };
                split_tensors_count = Some(n);
            }
            "general.alignment" => {
                if let ValKind::Uint(n) = v.kind {
                    if n == 0 || !n.is_power_of_two() {
                        return Err(ModelError::BadTensor("general.alignment"));
                    }
                    alignment = n;
                }
            }
            _ => {}
        }
    }
    let mut tensor_names: Vec<String> = Vec::new();
    for index in 0..declared_tensors {
        let after = (declared_tensors - 1 - index).saturating_mul(MIN_TENSOR_BYTES);
        w.set_reserve(after);
        let name = w
            .string(lim, 512)?
            .ok_or(ModelError::Limit("tensor_name"))?;
        let n_dims = w.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(ModelError::BadTensor("n_dims"));
        }
        for _ in 0..n_dims {
            if w.u64()? == 0 {
                return Err(ModelError::BadTensor("zero dimension"));
            }
        }
        let _ty = w.u32()?;
        let offset = w.u64()?;
        if !offset.is_multiple_of(alignment) {
            return Err(ModelError::BadTensor("misaligned offset"));
        }
        tensor_names
            .try_reserve(1)
            .map_err(|_| ModelError::AllocFailed {
                needed: core::mem::size_of::<String>() as u64,
            })?;
        tensor_names.push(name);
    }
    let mut sorted_names: Vec<&str> = Vec::new();
    sorted_names
        .try_reserve_exact(tensor_names.len())
        .map_err(|_| crate::alloc_failed::<&str>(tensor_names.len()))?;
    sorted_names.extend(tensor_names.iter().map(String::as_str));
    sorted_names.sort_unstable();
    if sorted_names.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(ModelError::Split("duplicate_tensor"));
    }
    let data_offset = {
        let m = alignment - 1;
        w.pos.checked_add(m).ok_or(ModelError::Truncated)? & !m
    };
    if declared_tensors > 0 && data_offset > file_size {
        return Err(ModelError::Truncated);
    }
    Ok(SplitHeader {
        split_no,
        split_count,
        split_tensors_count,
        tensor_names,
        declared_tensors,
    })
}

/// Minimum encoded bytes one KV entry or tensor info can occupy (used only to
/// bound read-ahead; never to size an allocation).
const MIN_KV_BYTES: u64 = 13;
const MIN_TENSOR_BYTES: u64 = 32;

/// Windowed sequential reader with forward seek.
struct Win<'a> {
    window: ReadWindow<'a>,
    buf: Vec<u8>,
    pos: u64,
    file_size: u64,
    max_end: u64,
    /// Guaranteed minimum header bytes following the current parse position
    /// (excluding the current field), so read-ahead stays inside the header.
    reserve: u64,
}

impl Win<'_> {
    fn set_reserve(&mut self, reserve: u64) {
        self.reserve = reserve;
    }

    fn read_limit(&self, offset: u64, n: usize) -> u64 {
        offset
            .saturating_add(self.reserve.max(n as u64))
            .min(self.max_end)
            .min(self.file_size)
    }

    fn take(&mut self, n: usize) -> Result<&[u8], ModelError> {
        if n > self.buf.len() {
            return Err(ModelError::Limit("scratch"));
        }
        let offset = self.pos;
        let limit = self.read_limit(offset, n);
        self.skip(n as u64)?;
        let dst = &mut self.buf[..n];
        self.window.read_exact_at_bounded(offset, dst, limit)?;
        Ok(dst)
    }

    fn read_bytes_vec(&mut self, n: usize) -> Result<Vec<u8>, ModelError> {
        let offset = self.pos;
        let limit = self.read_limit(offset, n);
        self.skip(n as u64)?;
        let mut out = zeroed(n)?;
        self.window.read_exact_at_bounded(offset, &mut out, limit)?;
        Ok(out)
    }

    fn skip(&mut self, n: u64) -> Result<(), ModelError> {
        let end = self.pos.checked_add(n).ok_or(ModelError::Truncated)?;
        if end > self.file_size {
            return Err(ModelError::Truncated);
        }
        if end > self.max_end {
            return Err(ModelError::Limit("header_bytes"));
        }
        self.pos = end;
        Ok(())
    }

    fn u32(&mut self) -> Result<u32, ModelError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, ModelError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    /// Read a GGUF string. Returns `Some(String)` when its length is at most
    /// `keep`, otherwise skips the payload and returns `None`.
    fn string(&mut self, lim: &InspectLimits, keep: usize) -> Result<Option<String>, ModelError> {
        let len = self.u64()?;
        if len > lim.max_string_len {
            return Err(ModelError::Limit("string_len"));
        }
        if len <= keep as u64 {
            let b = self.take(len as usize)?;
            let s = core::str::from_utf8(b).map_err(|_| ModelError::InvalidUtf8)?;
            let mut result = String::new();
            result
                .try_reserve_exact(s.len())
                .map_err(|_| ModelError::AllocFailed { needed: len })?;
            result.push_str(s);
            Ok(Some(result))
        } else {
            self.skip(len)?;
            Ok(None)
        }
    }
}

fn fixed_elem_size(ty: u32) -> Option<u64> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

struct Val {
    ty: u32,
    #[allow(dead_code)]
    raw: Vec<u8>,
    kind: ValKind,
}

enum ValKind {
    Uint(u64),
    Str(Option<String>),
    ArrayLen {
        len: u64,
        string_bytes: u64,
        elem_type: u32,
    },
    Other,
}

/// Owned copy of metadata/array bytes for qwen35 header validation.
struct OwnedMeta {
    key: String,
    ty: u32,
    raw: Vec<u8>,
    str_val: Option<String>,
    array: Option<(u32, u64)>,
}

fn decode_meta_value<'a>(ty: u32, raw: &'a [u8]) -> Option<MetaValue<'a>> {
    let get = |n: usize| raw.get(..n);
    Some(match ty {
        0 => MetaValue::U8(*raw.first()?),
        1 => MetaValue::I8(*raw.first()? as i8),
        2 => {
            let b = get(2)?;
            MetaValue::U16(u16::from_le_bytes([b[0], b[1]]))
        }
        3 => {
            let b = get(2)?;
            MetaValue::I16(i16::from_le_bytes([b[0], b[1]]))
        }
        4 => {
            let b = get(4)?;
            MetaValue::U32(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        5 => {
            let b = get(4)?;
            MetaValue::I32(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        6 => {
            let b = get(4)?;
            MetaValue::F32(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        7 => MetaValue::Bool(*raw.first()? != 0),
        9 => {
            let b = get(12)?;
            let elem_type = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let len = usize::try_from(u64::from_le_bytes([
                b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11],
            ]))
            .ok()?;
            MetaValue::Array(MetaArray {
                elem_type,
                len,
                raw: &raw[12..],
            })
        }
        10 => {
            let b = get(8)?;
            MetaValue::U64(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        11 => {
            let b = get(8)?;
            MetaValue::I64(i64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        12 => {
            let b = get(8)?;
            MetaValue::F64(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        _ => return None,
    })
}

fn read_value(
    w: &mut Win<'_>,
    lim: &InspectLimits,
    keep_string: bool,
    keep_raw: bool,
    keep_strings_array: bool,
) -> Result<Val, ModelError> {
    let ty = w.u32()?;
    let mut raw = Vec::new();
    let keep = |raw: &mut Vec<u8>, bytes: &[u8]| -> Result<(), ModelError> {
        if keep_raw {
            raw.try_reserve(bytes.len())
                .map_err(|_| ModelError::AllocFailed {
                    needed: bytes.len() as u64,
                })?;
            raw.extend_from_slice(bytes);
        }
        Ok(())
    };
    let kind = match ty {
        0 => {
            let b = w.take(1)?;
            keep(&mut raw, b)?;
            ValKind::Uint(u64::from(b[0]))
        }
        1 => {
            let b = w.take(1)?;
            keep(&mut raw, b)?;
            let v = b[0] as i8;
            if v >= 0 {
                ValKind::Uint(v as u64)
            } else {
                ValKind::Other
            }
        }
        2 => {
            let b = w.take(2)?;
            keep(&mut raw, b)?;
            ValKind::Uint(u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        3 => {
            let b = w.take(2)?;
            keep(&mut raw, b)?;
            let v = i16::from_le_bytes([b[0], b[1]]);
            if v >= 0 {
                ValKind::Uint(v as u64)
            } else {
                ValKind::Other
            }
        }
        4 => {
            let b = w.take(4)?;
            keep(&mut raw, b)?;
            ValKind::Uint(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        }
        5 => {
            let b = w.take(4)?;
            keep(&mut raw, b)?;
            let v = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if v >= 0 {
                ValKind::Uint(v as u64)
            } else {
                ValKind::Other
            }
        }
        6 => {
            let b = w.take(4)?;
            keep(&mut raw, b)?;
            ValKind::Other
        }
        7 => {
            let b = w.take(1)?;
            keep(&mut raw, b)?;
            ValKind::Other
        }
        8 => ValKind::Str(w.string(lim, if keep_string { 512 } else { 0 })?),
        9 => {
            let mut et_b = [0u8; 4];
            et_b.copy_from_slice(w.take(4)?);
            let et = u32::from_le_bytes(et_b);
            let mut n_b = [0u8; 8];
            n_b.copy_from_slice(w.take(8)?);
            let n = u64::from_le_bytes(n_b);
            if n > lim.max_array_len {
                return Err(ModelError::Limit("array_len"));
            }
            let mut string_bytes = 0u64;
            if et == 8 {
                let after_array = w.reserve;
                if keep_strings_array {
                    keep(&mut raw, &et_b)?;
                    keep(&mut raw, &n_b)?;
                }
                for index in 0..n {
                    w.set_reserve(after_array.saturating_add((n - index).saturating_mul(8)));
                    let l = w.u64()?;
                    if l > lim.max_string_len {
                        return Err(ModelError::Limit("string_len"));
                    }
                    if keep_strings_array {
                        let len =
                            usize::try_from(l).map_err(|_| ModelError::Limit("string_len"))?;
                        let bytes = w.read_bytes_vec(len)?;
                        keep(&mut raw, &l.to_le_bytes())?;
                        keep(&mut raw, &bytes)?;
                    } else {
                        w.skip(l)?;
                    }
                    string_bytes = string_bytes
                        .checked_add(l)
                        .ok_or(ModelError::Limit("array_len"))?;
                }
                w.set_reserve(after_array);
            } else if let Some(sz) = fixed_elem_size(et) {
                let total = n.checked_mul(sz).ok_or(ModelError::Limit("array_len"))?;
                if keep_raw {
                    let total_usize =
                        usize::try_from(total).map_err(|_| ModelError::Limit("array_len"))?;
                    let bytes = w.read_bytes_vec(total_usize)?;
                    raw.try_reserve(12 + total_usize)
                        .map_err(|_| ModelError::AllocFailed {
                            needed: (12 + total_usize) as u64,
                        })?;
                    raw.extend_from_slice(&et_b);
                    raw.extend_from_slice(&n_b);
                    raw.extend_from_slice(&bytes);
                } else {
                    w.skip(total)?;
                }
            } else {
                return Err(ModelError::BadValueType(et));
            }
            ValKind::ArrayLen {
                len: n,
                string_bytes,
                elem_type: et,
            }
        }
        10 => {
            let b = w.take(8)?;
            keep(&mut raw, b)?;
            ValKind::Uint(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        11 => {
            let b = w.take(8)?;
            keep(&mut raw, b)?;
            let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            if v >= 0 {
                ValKind::Uint(v as u64)
            } else {
                ValKind::Other
            }
        }
        12 => {
            let b = w.take(8)?;
            keep(&mut raw, b)?;
            ValKind::Other
        }
        other => return Err(ModelError::BadValueType(other)),
    };
    Ok(Val { ty, raw, kind })
}

/// (name, block elements, block bytes) for ggml types this engine does not
/// run but should still report correctly. Block sizes are the published GGML
/// layouts (`ggml-common.h` block structs: facts only).
fn foreign_type(id: u32) -> Option<(&'static str, u64, u64)> {
    Some(match id {
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        15 => ("Q8_K", 256, 292),
        30 => ("BF16", 1, 2),
        _ => return None,
    })
}

const ROTATION_PREFIX: &str = "prism.hadamard.";

/// Header-only mirror of the engine's rotation rules (`docs/phase24/CONTRACT.md`
/// §2 and §3): the metadata must parse, and every listed weight must be one a
/// trunk quantize step consumes. Returns the heap bytes the loaded tables and
/// names need.
fn rotation_support(
    metas: &[(&str, MetaValue<'_>)],
    headers: &[TensorHeader<'_>],
    types: &[u32],
    trunk_layers: usize,
) -> Result<u64, &'static str> {
    let h = match hadamard::from_header(metas, headers) {
        Ok(Some(h)) => h,
        Ok(None) => return Ok(0),
        Err(GgufError::InvalidConfig(reason)) => return Err(reason),
        Err(_) => return Err("prism.hadamard: invalid metadata"),
    };
    let type_of = |name: &str| {
        let i = headers.iter().position(|t| t.name == name)?;
        types.get(i).copied()
    };
    let has_mtp = headers.iter().any(|t| t.name.contains(".nextn."));
    let mut name_bytes = 0u64;
    for name in h.names() {
        name_bytes = name_bytes.saturating_add(name.len() as u64);
        if matches!(
            type_of(name).and_then(GgmlType::from_id),
            Some(GgmlType::F32 | GgmlType::F16)
        ) {
            return Err("prism.hadamard: rotated weight is not quantized");
        }
        if name == "output.weight" {
            if has_mtp {
                return Err("prism.hadamard: a rotated output weight with MTP");
            }
            continue;
        }
        let layer = name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(n, _)| n.parse::<usize>().ok());
        if layer.is_none_or(|n| n >= trunk_layers) {
            return Err("prism.hadamard: a rotated weight is not supported by the engine");
        }
    }
    const GROUPS: [&[&str]; 5] = [
        &["attn_qkv_gate", "attn_qkv", "attn_gate"],
        &["attn_q", "attn_k", "attn_v"],
        &["ffn_gate", "ffn_up"],
        &["ssm_out"],
        &["attn_output"],
    ];
    for layer in 0..trunk_layers {
        for group in GROUPS {
            let mut first = None;
            for kind in group {
                let name = alloc::format!("blk.{layer}.{kind}.weight");
                if type_of(&name).is_none() {
                    continue;
                }
                let rotation = h.rotation(&name);
                if *first.get_or_insert(rotation) != rotation {
                    return Err("prism.hadamard: weights sharing an input differ in rotation");
                }
            }
        }
    }
    // Sign tables: one byte per value. Each name entry is a `String`, a width
    // and an optional head permutation in a doubling `Vec`.
    let signs = metas
        .iter()
        .find(|(k, _)| *k == "prism.hadamard.sign_values")
        .map_or(0, |(_, v)| match v {
            MetaValue::Array(a) => a.len as u64,
            _ => 0,
        });
    let entries = (h.names().count() as u64).max(4).next_power_of_two();
    Ok(signs
        .saturating_add(name_bytes)
        .saturating_add(entries.saturating_mul(64))
        .saturating_add(512))
}

/// The loader's checks on types: values it reads as `f32`, the LFM3
/// convolution kernels, the Granite MoE activations and the Q8_0/Q8_K mix.
fn type_refusal(
    tensors: &[(String, [u64; 4], u32)],
    types: &[u32],
    arch: Option<&str>,
) -> Option<GgufError> {
    let (mut q8, mut q8_k) = (false, false);
    for ((name, _, n_dims), &id) in tensors.iter().zip(types) {
        let ty = GgmlType::from_id(id)?;
        let unsupported = Some(GgufError::UnsupportedTensorType { ggml_type: id });
        if *n_dims == 1 && ty != GgmlType::F32 {
            return unsupported;
        }
        if name.ends_with("shortconv.conv.weight") && !matches!(ty, GgmlType::F32 | GgmlType::F16) {
            return unsupported;
        }
        if arch == Some("granitemoe") && ty.is_q8_k_activated() {
            return unsupported;
        }
        // Expert stacks are read in four types only.
        if *n_dims == 3 && ty == GgmlType::Q4_1 {
            return unsupported;
        }
        q8 |= ty.is_q8_activated();
        q8_k |= ty.is_q8_k_activated();
    }
    // LFM3 quantizes each input to what its own matrices need.
    (q8 && q8_k && arch != Some("lfm3")).then_some(GgufError::InvalidConfig(
        "mixed Q8_0 and Q8_K quantized weights are not supported",
    ))
}

pub(crate) fn inspect(src: &mut dyn ReadAt, lim: &InspectLimits) -> Result<ModelInfo, ModelError> {
    let file_size = src.size()?;
    let window = ReadWindow::new(src, lim.chunk.clamp(1, MAX_READ_WINDOW))?;
    let mut w = Win {
        window,
        buf: zeroed(512)?,
        pos: 0,
        file_size,
        max_end: lim.max_header_bytes,
        reserve: 0,
    };
    if w.take(4)? != b"GGUF" {
        return Err(ModelError::BadMagic);
    }
    let version = w.u32()?;
    if version != 2 && version != 3 {
        return Err(ModelError::UnsupportedVersion(version));
    }
    let tensor_count = w.u64()?;
    if tensor_count > lim.max_tensors {
        return Err(ModelError::Limit("tensors"));
    }
    let kv_count = w.u64()?;
    if kv_count > lim.max_metadata_kv {
        return Err(ModelError::Limit("metadata_kv"));
    }

    let mut name = None;
    let mut arch = None;
    let mut tokenizer = None;
    let mut file_type = None;
    let mut vocab = None;
    let mut tokenizer_merges = None;
    let mut tokenizer_token_bytes = 0u64;
    let mut tokenizer_merge_bytes = 0u64;
    let mut alignment = 32u64;
    // Integer KVs whose key ends in one of these suffixes (resolved against the
    // architecture once the whole KV region has been read).
    let mut arch_ints: Vec<(String, u64)> = Vec::new();
    let mut qwen_meta: Vec<OwnedMeta> = Vec::new();
    let mut qwen_tensors: Vec<(String, [u64; 4], u32)> = Vec::new();
    let mut qwen_types: Vec<u32> = Vec::new();
    let mut has_rotation = false;

    for index in 0..kv_count {
        let after = (kv_count - 1 - index)
            .saturating_mul(MIN_KV_BYTES)
            .saturating_add(tensor_count.saturating_mul(MIN_TENSOR_BYTES));
        w.set_reserve(after);
        let key = w.string(lim, 512)?.ok_or(ModelError::Limit("key_len"))?;
        let is_rotation = key.starts_with(ROTATION_PREFIX);
        has_rotation |= is_rotation;
        let keep_string = is_rotation
            || matches!(
                key.as_str(),
                "general.name"
                    | "general.architecture"
                    | "tokenizer.ggml.model"
                    | "llama.rope.scaling.type"
                    | "granitemoe.rope.scaling.type"
            );
        let keep_qwen = is_rotation
            || key.starts_with("qwen35.")
            || key.starts_with("lfm3.")
            || key.starts_with("llama.")
            || key.starts_with("granitemoe.")
            || key == "general.architecture"
            || key == "tokenizer.ggml.tokens";
        let v = read_value(&mut w, lim, keep_string, keep_qwen, is_rotation)?;
        if keep_qwen {
            let (str_val, array, raw_copy) = match &v.kind {
                ValKind::Str(s) => (s.clone(), None, Vec::new()),
                ValKind::ArrayLen { elem_type, len, .. } if v.raw.is_empty() => {
                    (None, Some((*elem_type, *len)), Vec::new())
                }
                _ => (None, None, v.raw.clone()),
            };
            qwen_meta
                .try_reserve(1)
                .map_err(|_| ModelError::AllocFailed {
                    needed: core::mem::size_of::<OwnedMeta>() as u64,
                })?;
            qwen_meta.push(OwnedMeta {
                key: key.clone(),
                ty: v.ty,
                raw: raw_copy,
                str_val,
                array,
            });
        }
        match (key.as_str(), v.kind) {
            ("general.name", ValKind::Str(s)) => name = s,
            ("general.architecture", ValKind::Str(s)) => arch = s,
            ("tokenizer.ggml.model", ValKind::Str(s)) => tokenizer = s,
            ("general.file_type", ValKind::Uint(n)) => file_type = u32::try_from(n).ok(),
            ("general.alignment", ValKind::Uint(n)) => {
                if n == 0 || !n.is_power_of_two() {
                    return Err(ModelError::BadTensor("general.alignment"));
                }
                alignment = n;
            }
            (
                "tokenizer.ggml.tokens",
                ValKind::ArrayLen {
                    len, string_bytes, ..
                },
            ) => {
                vocab = Some(len);
                tokenizer_token_bytes = string_bytes;
            }
            (
                "tokenizer.ggml.merges",
                ValKind::ArrayLen {
                    len, string_bytes, ..
                },
            ) => {
                tokenizer_merges = Some(len);
                tokenizer_merge_bytes = string_bytes;
            }
            (k, ValKind::Uint(n))
                if k.ends_with(".context_length")
                    || k.ends_with(".embedding_length")
                    || k.ends_with(".feed_forward_length")
                    || k.ends_with(".block_count")
                    || k.ends_with(".attention.head_count")
                    || k.ends_with(".attention.head_count_kv")
                    || k.ends_with(".rope.dimension_count") =>
            {
                if arch_ints.len() < 64 {
                    arch_ints
                        .try_reserve(1)
                        .map_err(|_| ModelError::AllocFailed {
                            needed: core::mem::size_of::<(String, u64)>() as u64,
                        })?;
                    arch_ints.push((key, n));
                }
            }
            _ => {}
        }
    }
    let qwen35_arch = arch.as_deref() == Some("qwen35");
    let lfm3_arch = arch.as_deref() == Some("lfm3");
    let llama_arch = arch.as_deref() == Some("llama");
    let granite_arch = arch.as_deref() == Some("granitemoe");
    let known_arch = qwen35_arch || lfm3_arch || llama_arch || granite_arch;

    let mut params = 0u64;
    let mut by_type: Vec<(u32, &'static str, u64)> = Vec::new(); // (id, name, bytes)
    let mut runnable_types = true;
    let mut has_k_quant = false;
    let mut max_tensor_end = 0;
    for index in 0..tensor_count {
        let after = (tensor_count - 1 - index).saturating_mul(MIN_TENSOR_BYTES);
        w.set_reserve(after);
        let l = w.u64()?;
        if l > lim.max_string_len {
            return Err(ModelError::Limit("string_len"));
        }
        let tensor_name = if known_arch {
            let len = usize::try_from(l).map_err(|_| ModelError::Limit("string_len"))?;
            let bytes = w.read_bytes_vec(len)?;
            Some(String::from_utf8(bytes).map_err(|_| ModelError::InvalidUtf8)?)
        } else {
            w.skip(l)?;
            None
        };
        let n_dims = w.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(ModelError::BadTensor("n_dims"));
        }
        let mut dims = [1u64; 4];
        for d in dims.iter_mut().take(n_dims as usize) {
            *d = w.u64()?;
            if *d == 0 {
                return Err(ModelError::BadTensor("zero dimension"));
            }
        }
        let ty = w.u32()?;
        let offset = w.u64()?;
        if !offset.is_multiple_of(alignment) {
            return Err(ModelError::BadTensor("misaligned offset"));
        }
        if let Some(tname) = tensor_name {
            qwen_tensors
                .try_reserve(1)
                .map_err(|_| ModelError::AllocFailed {
                    needed: core::mem::size_of::<(String, [u64; 4], u32)>() as u64,
                })?;
            qwen_tensors.push((tname, dims, n_dims));
            qwen_types
                .try_reserve(1)
                .map_err(|_| ModelError::AllocFailed { needed: 4 })?;
            qwen_types.push(ty);
        }
        let mut elems = 1u64;
        for &d in &dims {
            elems = elems
                .checked_mul(d)
                .ok_or(ModelError::BadTensor("element count overflow"))?;
        }
        params = params
            .checked_add(elems)
            .ok_or(ModelError::BadTensor("param count overflow"))?;
        let (tname, belems, bbytes, engine) = match GgmlType::from_id(ty) {
            Some(t) => {
                if t.is_q8_k_activated() {
                    has_k_quant = true;
                }
                (
                    t.name(),
                    t.block_elems() as u64,
                    t.block_bytes() as u64,
                    true,
                )
            }
            None => match foreign_type(ty) {
                Some((n, e, b)) => (n, e, b, false),
                None => ("UNKNOWN", 0, 0, false),
            },
        };
        if !engine {
            runnable_types = false;
        }
        let bytes = if belems == 0 || !dims[0].is_multiple_of(belems) {
            if engine {
                return Err(ModelError::BadTensor("row not a multiple of block size"));
            }
            None
        } else {
            Some(
                (elems / belems)
                    .checked_mul(bbytes)
                    .ok_or(ModelError::BadTensor("tensor byte count overflow"))?,
            )
        };
        let end = offset
            .checked_add(bytes.unwrap_or(0))
            .ok_or(ModelError::BadTensor("tensor range overflow"))?;
        max_tensor_end = max_tensor_end.max(end);
        let already_unknown = tname == "UNKNOWN" && by_type.iter().any(|e| e.1 == "UNKNOWN");
        match by_type.iter_mut().find(|e| e.0 == ty) {
            Some(e) => e.2 = e.2.saturating_add(bytes.unwrap_or(0)),
            None if !already_unknown => {
                by_type
                    .try_reserve(1)
                    .map_err(|_| ModelError::AllocFailed {
                        needed: core::mem::size_of::<(u32, &str, u64)>() as u64,
                    })?;
                by_type.push((ty, tname, bytes.unwrap_or(0)));
            }
            None => {}
        }
    }

    let data_offset = {
        let m = alignment - 1;
        w.pos.checked_add(m).ok_or(ModelError::Truncated)? & !m
    };
    if tensor_count > 0 && data_offset > file_size {
        return Err(ModelError::Truncated);
    }
    if tensor_count != 0 && max_tensor_end > file_size - data_offset {
        return Err(ModelError::BadTensor("tensor data beyond end of file"));
    }

    let quant = by_type
        .iter()
        .max_by_key(|e| e.2)
        .map(|e| e.1.to_string())
        .unwrap_or_else(|| "none".to_string());

    let pick = |suffix: &str| -> Option<u64> {
        let a = arch.as_deref()?;
        arch_ints
            .iter()
            .find(|(k, _)| k.strip_prefix(a) == Some(suffix))
            .map(|(_, v)| *v)
    };
    let mut qwen_cfg = None;
    let mut lfm3_cfg = None;
    let mut rotation = Ok(None);
    // Why the config or the tensors would make `Model::load` refuse.
    let mut refusal: Option<GgufError> = None;
    if known_arch {
        let mut metas: Vec<(&str, MetaValue)> = Vec::new();
        for m in &qwen_meta {
            let value = if let Some(s) = &m.str_val {
                Some(MetaValue::Str(s.as_str()))
            } else if let Some((elem_type, len)) = m.array {
                if elem_type == 8 {
                    usize::try_from(len).ok().map(|len| {
                        MetaValue::Array(MetaArray {
                            elem_type,
                            len,
                            raw: &[],
                        })
                    })
                } else {
                    None
                }
            } else if m.raw.is_empty() {
                None
            } else {
                decode_meta_value(m.ty, &m.raw)
            };
            if let Some(v) = value {
                metas.try_reserve(1).map_err(|_| ModelError::AllocFailed {
                    needed: core::mem::size_of::<(&str, MetaValue)>() as u64,
                })?;
                metas.push((m.key.as_str(), v));
            }
        }
        let headers: Vec<TensorHeader> = qwen_tensors
            .iter()
            .map(|(name, dims, n_dims)| TensorHeader {
                name: name.as_str(),
                dims: *dims,
                n_dims: *n_dims,
            })
            .collect();
        let shape_of = |name: &str| {
            qwen_tensors
                .iter()
                .zip(&qwen_types)
                .find(|((n, _, _), _)| n == name)
                .map(|((_, dims, n_dims), ty)| (*dims, *n_dims, *ty))
        };
        if lfm3_arch {
            match Lfm3Config::from_header(&metas, &headers) {
                Ok(cfg) => lfm3_cfg = Some(cfg),
                Err(e) => refusal = Some(e),
            }
        } else if qwen35_arch {
            match qwen35_config_from_header(&metas, &headers) {
                Ok(cfg) => qwen_cfg = Some(cfg),
                Err(e) => refusal = Some(e),
            }
        } else if llama_arch {
            refusal = llama_config_from_header(&metas, &headers)
                .and_then(|cfg| shapes::check_llama(&cfg, &shape_of))
                .err();
        } else {
            refusal = granite_moe_config_from_header(&metas, &headers)
                .and_then(|cfg| shapes::check_granite_moe(&cfg, &shape_of))
                .err();
        }
        if refusal.is_none() {
            refusal = type_refusal(&qwen_tensors, &qwen_types, arch.as_deref());
        }
        if has_rotation && !qwen35_arch {
            rotation = Err("prism.hadamard: unsupported architecture");
        }
        if let (true, Some(cfg)) = (has_rotation, qwen_cfg.as_ref()) {
            rotation = rotation_support(&metas, &headers, &qwen_types, cfg.n_layers).map(Some);
        }
    } else if has_rotation {
        rotation = Err("prism.hadamard: unsupported architecture");
    }

    // In the order `Model::load` refuses.
    let why = if !runnable_types {
        Some(UNSUPPORTED_TYPE)
    } else if !known_arch {
        Some(UNSUPPORTED_ARCH)
    } else if let (false, Err(reason)) = (qwen35_arch, rotation) {
        Some(reason)
    } else if let Some(e) = refusal {
        Some(e.reason())
    } else {
        rotation.err()
    };
    let (supported, unsupported_reason) = (why.is_none(), why);
    let rotation_bytes = rotation.ok().flatten();
    let mut context_len = pick(".context_length");
    let mut embedding = pick(".embedding_length");
    let mut hidden_dim = pick(".feed_forward_length");
    let mut layers = pick(".block_count");
    let mut n_heads = pick(".attention.head_count");
    let mut n_kv_heads = pick(".attention.head_count_kv").or(n_heads);
    let mut head_dim = match (embedding, n_heads) {
        (Some(dim), Some(heads)) if heads > 0 && dim % heads == 0 => Some(dim / heads),
        _ => None,
    };
    let mut rope_dims = pick(".rope.dimension_count");
    let mut deltanet_layers = None;
    let mut attention_layers = None;
    let mut ssm_conv_kernel = None;
    let mut ssm_state_size = None;
    let mut ssm_groups = None;
    let mut ssm_v_heads = None;
    let mut ssm_inner = None;
    if let Some(cfg) = qwen_cfg {
        vocab = Some(cfg.vocab_size as u64);
        context_len = Some(cfg.max_seq_len as u64);
        embedding = Some(cfg.dim as u64);
        hidden_dim = Some(cfg.hidden_dim as u64);
        layers = Some(cfg.n_layers as u64);
        n_heads = Some(cfg.n_heads as u64);
        n_kv_heads = Some(cfg.n_kv_heads as u64);
        head_dim = Some(cfg.head_dim as u64);
        rope_dims = Some(cfg.rope_dims as u64);
        attention_layers = Some(cfg.attention_layers() as u64);
        deltanet_layers = Some((cfg.n_layers - cfg.attention_layers()) as u64);
        ssm_conv_kernel = Some(cfg.ssm.conv_kernel as u64);
        ssm_state_size = Some(cfg.ssm.state_size as u64);
        ssm_groups = Some(cfg.ssm.groups as u64);
        ssm_v_heads = Some(cfg.ssm.v_heads as u64);
        ssm_inner = Some(cfg.ssm.inner as u64);
    }
    if let Some(cfg) = lfm3_cfg {
        vocab = Some(cfg.vocab_size as u64);
        context_len = Some(cfg.max_seq_len as u64);
        embedding = Some(cfg.dim as u64);
        hidden_dim = Some(cfg.hidden_dim as u64);
        layers = Some(cfg.n_layers as u64);
        n_heads = Some(cfg.n_heads as u64);
        n_kv_heads = Some(cfg.n_kv_heads as u64);
        head_dim = Some(cfg.head_dim as u64);
        attention_layers = Some(cfg.attention_layers() as u64);
        ssm_conv_kernel = Some(cfg.conv_width as u64);
    }
    Ok(ModelInfo {
        gguf_version: version,
        name,
        arch,
        quant,
        file_type,
        params,
        context_len,
        embedding,
        hidden_dim,
        layers,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        vocab,
        tokenizer_merges,
        tokenizer_token_bytes,
        tokenizer_merge_bytes,
        tokenizer,
        file_size,
        tensor_count,
        kv_count,
        shard_count: 1,
        data_offset,
        deltanet_layers,
        attention_layers,
        ssm_conv_kernel,
        ssm_state_size,
        ssm_groups,
        ssm_v_heads,
        ssm_inner,
        supported,
        unsupported_reason,
        has_k_quant,
        rotation_bytes,
    })
}
