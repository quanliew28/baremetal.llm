//! Bounded, zero-copy GGUF (v2/v3) reader and Llama-family config extraction.
//!
//! `no_std + alloc`, no `unsafe`. Every length, count and offset read from the
//! file is validated against [`Limits`] and the buffer size with checked
//! arithmetic; malformed input yields [`GgufError`], never a panic.
//!
//! OWNER: Agent D (implementation). Public API frozen by the orchestrator;
//! additive changes only, coordinated through the orchestrator.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod hadamard;
pub mod lfm3;
pub mod shapes;

use alloc::vec::Vec;
use compute::{GgmlType, WeightMatrix};

/// Hard bounds applied while parsing untrusted files.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_tensors: u64,
    pub max_metadata_kv: u64,
    pub max_string_len: u64,
    pub max_array_len: u64,
    pub max_dims: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_tensors: 65_536,
            max_metadata_kv: 65_536,
            max_string_len: 1 << 20,
            max_array_len: 1 << 22,
            max_dims: 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgufError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    LimitExceeded(&'static str),
    InvalidUtf8,
    BadValueType(u32),
    /// Tensor uses a GGML type this engine does not implement.
    UnsupportedTensorType {
        ggml_type: u32,
    },
    BadTensorShape,
    TensorOutOfBounds,
    MisalignedTensor,
    DuplicateKey,
    MissingKey(&'static str),
    WrongKeyType(&'static str),
    UnsupportedArchitecture,
    MissingTensor,
    InvalidConfig(&'static str),
    /// A size in the metadata is above what this engine accepts.
    OutOfRange {
        key: &'static str,
        value: u64,
        max: u64,
    },
    /// Split-GGUF shard metadata or cross-shard tensor table is inconsistent.
    InvalidSplit(&'static str),
    /// Allocator refused memory for a parse/split table.
    AllocFailed,
}

impl GgufError {
    /// A short fixed text for this error: the metadata key where there is one.
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::BadMagic => "not a GGUF file",
            Self::UnsupportedVersion(_) => "unsupported GGUF version",
            Self::Truncated => "file is truncated",
            Self::InvalidUtf8 => "invalid UTF-8",
            Self::BadValueType(_) => "bad metadata value type",
            Self::UnsupportedTensorType { .. } => "tensor type not supported by this engine",
            Self::BadTensorShape => "bad tensor shape",
            Self::TensorOutOfBounds => "tensor data beyond end of file",
            Self::MisalignedTensor => "misaligned tensor",
            Self::DuplicateKey => "duplicate key or tensor name",
            Self::UnsupportedArchitecture => "unsupported architecture",
            Self::MissingTensor => "missing tensor",
            Self::AllocFailed => "out of memory",
            Self::LimitExceeded(key)
            | Self::MissingKey(key)
            | Self::WrongKeyType(key)
            | Self::InvalidConfig(key)
            | Self::InvalidSplit(key)
            | Self::OutOfRange { key, .. } => key,
        }
    }
}

/// A metadata value borrowed from the file.
#[derive(Clone, Copy, Debug)]
pub enum MetaValue<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(&'a str),
    Array(MetaArray<'a>),
}

/// Lazily decoded array (`raw` holds the encoded elements).
#[derive(Clone, Copy, Debug)]
pub struct MetaArray<'a> {
    pub elem_type: u32,
    pub len: usize,
    pub raw: &'a [u8],
}

const VALUE_TYPE_UINT8: u32 = 0;
const VALUE_TYPE_INT8: u32 = 1;
const VALUE_TYPE_UINT16: u32 = 2;
const VALUE_TYPE_INT16: u32 = 3;
const VALUE_TYPE_UINT32: u32 = 4;
const VALUE_TYPE_INT32: u32 = 5;
const VALUE_TYPE_FLOAT32: u32 = 6;
const VALUE_TYPE_BOOL: u32 = 7;
const VALUE_TYPE_STRING: u32 = 8;
const VALUE_TYPE_ARRAY: u32 = 9;
const VALUE_TYPE_UINT64: u32 = 10;
const VALUE_TYPE_INT64: u32 = 11;
const VALUE_TYPE_FLOAT64: u32 = 12;

fn fixed_elem_size(ty: u32) -> Option<usize> {
    Some(match ty {
        VALUE_TYPE_UINT8 | VALUE_TYPE_INT8 | VALUE_TYPE_BOOL => 1,
        VALUE_TYPE_UINT16 | VALUE_TYPE_INT16 => 2,
        VALUE_TYPE_UINT32 | VALUE_TYPE_INT32 | VALUE_TYPE_FLOAT32 => 4,
        VALUE_TYPE_UINT64 | VALUE_TYPE_INT64 | VALUE_TYPE_FLOAT64 => 8,
        _ => return None,
    })
}

struct ArrayStrings<'a> {
    raw: &'a [u8],
    pos: usize,
    remaining: usize,
}

impl<'a> Iterator for ArrayStrings<'a> {
    type Item = Result<&'a str, GgufError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let rest = &self.raw[self.pos..];
        if rest.len() < 8 {
            return Some(Err(GgufError::Truncated));
        }
        let len = u64::from_le_bytes([
            rest[0], rest[1], rest[2], rest[3], rest[4], rest[5], rest[6], rest[7],
        ]);
        let Ok(len) = usize::try_from(len) else {
            return Some(Err(GgufError::Truncated));
        };
        let start = match self.pos.checked_add(8) {
            Some(v) => v,
            None => return Some(Err(GgufError::Truncated)),
        };
        let end = match start.checked_add(len) {
            Some(v) if v <= self.raw.len() => v,
            _ => return Some(Err(GgufError::Truncated)),
        };
        self.pos = end;
        Some(core::str::from_utf8(&self.raw[start..end]).map_err(|_| GgufError::InvalidUtf8))
    }
}

impl<'a> MetaArray<'a> {
    /// Iterates string elements; `None` if this is not a string array.
    pub fn strings(&self) -> Option<impl Iterator<Item = Result<&'a str, GgufError>> + 'a> {
        if self.elem_type != VALUE_TYPE_STRING {
            return None;
        }
        Some(ArrayStrings {
            raw: self.raw,
            pos: 0,
            remaining: self.len,
        })
    }
    /// Element `i` as f32 (`f32` arrays only).
    pub fn f32_at(&self, i: usize) -> Option<f32> {
        if self.elem_type != VALUE_TYPE_FLOAT32 || i >= self.len {
            return None;
        }
        let o = i.checked_mul(4)?;
        let b = self.raw.get(o..o.checked_add(4)?)?;
        Some(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    /// Element `i` as i64 (any integer array).
    pub fn int_at(&self, i: usize) -> Option<i64> {
        if i >= self.len {
            return None;
        }
        let size = match self.elem_type {
            VALUE_TYPE_UINT8 | VALUE_TYPE_INT8 => 1,
            VALUE_TYPE_UINT16 | VALUE_TYPE_INT16 => 2,
            VALUE_TYPE_UINT32 | VALUE_TYPE_INT32 => 4,
            VALUE_TYPE_UINT64 | VALUE_TYPE_INT64 => 8,
            _ => return None,
        };
        let o = i.checked_mul(size)?;
        let b = self.raw.get(o..o.checked_add(size)?)?;
        Some(match self.elem_type {
            VALUE_TYPE_UINT8 => i64::from(b[0]),
            VALUE_TYPE_INT8 => i64::from(b[0] as i8),
            VALUE_TYPE_UINT16 => i64::from(u16::from_le_bytes([b[0], b[1]])),
            VALUE_TYPE_INT16 => i64::from(i16::from_le_bytes([b[0], b[1]])),
            VALUE_TYPE_UINT32 => i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            VALUE_TYPE_INT32 => i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            VALUE_TYPE_UINT64 => i64::try_from(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
            .ok()?,
            VALUE_TYPE_INT64 => {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            }
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TensorInfo<'a> {
    pub name: &'a str,
    /// GGUF order: `dims[0]` is the contiguous (column) dimension.
    pub dims: [u64; 4],
    pub n_dims: u32,
    pub ty: GgmlType,
    /// Tensor bytes inside the owning shard's file buffer. With
    /// [`Gguf::parse_held`], the bytes its caller placed.
    pub data: &'a [u8],
    /// For a matrix, the first row `data` holds; 0 unless [`Gguf::parse_held`]
    /// left rows out.
    pub first_row: usize,
    /// Zero-based shard index (`0` for a single-file model).
    pub shard: u32,
    /// Absolute byte offset of `data` inside that shard's file.
    pub offset: u64,
}

/// Split metadata written by `llama.cpp` `gguf-split` on every shard.
/// `no` is zero-based; `count` is the shard count; `tensor_count` is the
/// total tensor count across all shards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitInfo {
    pub no: u16,
    pub count: u16,
    pub tensor_count: i32,
}

/// Parsed split shard file name `<base>-00001-of-0000N.gguf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardFileName<'a> {
    pub base: &'a str,
    /// One-based shard number encoded in the name.
    pub index: u16,
    pub count: u16,
}

/// Parse the `llama.cpp` split naming convention. Returns `None` for a plain
/// single-file name or any name that does not follow the five-digit format.
pub fn parse_shard_file_name(name: &str) -> Option<ShardFileName<'_>> {
    let (stem, ext) = name.rsplit_once('.')?;
    if !ext.eq_ignore_ascii_case("gguf") {
        return None;
    }
    let (rest, count_s) = stem.rsplit_once("-of-")?;
    let (base, index_s) = rest.rsplit_once('-')?;
    if base.is_empty()
        || index_s.len() != 5
        || count_s.len() != 5
        || !index_s.bytes().all(|b| b.is_ascii_digit())
        || !count_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let index: u16 = index_s.parse().ok()?;
    let count: u16 = count_s.parse().ok()?;
    if count == 0 || index == 0 || index > count {
        return None;
    }
    Some(ShardFileName { base, index, count })
}

/// Format a split shard file name. `index` is one-based like `gguf-split`.
pub fn shard_file_name(base: &str, index: u16, count: u16) -> Option<alloc::string::String> {
    if base.is_empty() || count == 0 || index == 0 || index > count {
        return None;
    }
    Some(alloc::format!("{base}-{index:05}-of-{count:05}.gguf"))
}

impl<'a> TensorInfo<'a> {
    /// Element count, or `None` when the dimension product overflows u64.
    pub fn checked_n_elements(&self) -> Option<u64> {
        let n_dims = usize::try_from(self.n_dims).ok()?;
        if n_dims > self.dims.len() {
            return None;
        }
        self.dims[..n_dims]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
    pub fn n_elements(&self) -> u64 {
        self.checked_n_elements().unwrap_or(0)
    }
    /// View a 2-D tensor (`dims = [cols, rows]`) as a weight matrix.
    pub fn as_matrix(&self) -> Option<WeightMatrix<'a>> {
        if self.n_dims != 2 {
            return None;
        }
        WeightMatrix::held(
            self.ty,
            self.dims[1] as usize,
            self.dims[0] as usize,
            self.first_row,
            self.data,
        )
    }
}

/// Parsed GGUF file borrowing from the caller's buffer.
#[derive(Debug)]
pub struct Gguf<'a> {
    pub version: u32,
    pub alignment: u64,
    kv: Vec<(&'a str, MetaValue<'a>)>,
    tensors: Vec<TensorInfo<'a>>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if n > self.remaining() {
            return Err(GgufError::Truncated);
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn string(&mut self, limits: &Limits) -> Result<&'a str, GgufError> {
        let len = self.u64()?;
        if len > limits.max_string_len {
            return Err(GgufError::LimitExceeded("string_len"));
        }
        let len = usize::try_from(len).map_err(|_| GgufError::LimitExceeded("string_len"))?;
        let b = self.take(len)?;
        core::str::from_utf8(b).map_err(|_| GgufError::InvalidUtf8)
    }
}

fn read_value<'a>(r: &mut Reader<'a>, limits: &Limits) -> Result<MetaValue<'a>, GgufError> {
    let ty = r.u32()?;
    Ok(match ty {
        VALUE_TYPE_UINT8 => MetaValue::U8(r.u8()?),
        VALUE_TYPE_INT8 => MetaValue::I8(r.u8()? as i8),
        VALUE_TYPE_UINT16 => MetaValue::U16(r.u16()?),
        VALUE_TYPE_INT16 => MetaValue::I16(r.u16()? as i16),
        VALUE_TYPE_UINT32 => MetaValue::U32(r.u32()?),
        VALUE_TYPE_INT32 => MetaValue::I32(r.u32()? as i32),
        VALUE_TYPE_FLOAT32 => MetaValue::F32(f32::from_bits(r.u32()?)),
        VALUE_TYPE_BOOL => MetaValue::Bool(r.u8()? != 0),
        VALUE_TYPE_STRING => MetaValue::Str(r.string(limits)?),
        VALUE_TYPE_ARRAY => {
            let elem_type = r.u32()?;
            let len_u64 = r.u64()?;
            if len_u64 > limits.max_array_len {
                return Err(GgufError::LimitExceeded("array_len"));
            }
            let len =
                usize::try_from(len_u64).map_err(|_| GgufError::LimitExceeded("array_len"))?;
            if elem_type == VALUE_TYPE_STRING {
                let start = r.pos;
                for _ in 0..len {
                    let _ = r.string(limits)?;
                }
                let raw = &r.bytes[start..r.pos];
                MetaValue::Array(MetaArray {
                    elem_type,
                    len,
                    raw,
                })
            } else if let Some(size) = fixed_elem_size(elem_type) {
                let total = len
                    .checked_mul(size)
                    .ok_or(GgufError::LimitExceeded("array_len"))?;
                let raw = r.take(total)?;
                MetaValue::Array(MetaArray {
                    elem_type,
                    len,
                    raw,
                })
            } else if elem_type == VALUE_TYPE_ARRAY {
                return Err(GgufError::BadValueType(VALUE_TYPE_ARRAY));
            } else {
                return Err(GgufError::BadValueType(elem_type));
            }
        }
        VALUE_TYPE_UINT64 => MetaValue::U64(r.u64()?),
        VALUE_TYPE_INT64 => MetaValue::I64(r.u64()? as i64),
        VALUE_TYPE_FLOAT64 => MetaValue::F64(f64::from_bits(r.u64()?)),
        other => return Err(GgufError::BadValueType(other)),
    })
}

fn meta_u64(v: MetaValue<'_>, key: &'static str) -> Result<u64, GgufError> {
    match v {
        MetaValue::U8(x) => Ok(u64::from(x)),
        MetaValue::U16(x) => Ok(u64::from(x)),
        MetaValue::U32(x) => Ok(u64::from(x)),
        MetaValue::U64(x) => Ok(x),
        MetaValue::I8(x) if x >= 0 => Ok(x as u64),
        MetaValue::I16(x) if x >= 0 => Ok(x as u64),
        MetaValue::I32(x) if x >= 0 => Ok(x as u64),
        MetaValue::I64(x) if x >= 0 => Ok(x as u64),
        MetaValue::I8(_) | MetaValue::I16(_) | MetaValue::I32(_) | MetaValue::I64(_) => {
            Err(GgufError::InvalidConfig(key))
        }
        MetaValue::Bool(_)
        | MetaValue::F32(_)
        | MetaValue::F64(_)
        | MetaValue::Str(_)
        | MetaValue::Array(_) => Err(GgufError::WrongKeyType(key)),
    }
}

fn meta_usize(v: MetaValue<'_>, key: &'static str) -> Result<usize, GgufError> {
    let n = meta_u64(v, key)?;
    usize::try_from(n).map_err(|_| GgufError::InvalidConfig(key))
}

fn meta_f64(v: MetaValue<'_>, key: &'static str) -> Result<f64, GgufError> {
    let f = match v {
        MetaValue::F32(x) => f64::from(x),
        MetaValue::F64(x) => x,
        MetaValue::U8(x) => f64::from(x),
        MetaValue::U16(x) => f64::from(x),
        MetaValue::U32(x) => f64::from(x),
        MetaValue::U64(x) => x as f64,
        MetaValue::I8(x) => f64::from(x),
        MetaValue::I16(x) => f64::from(x),
        MetaValue::I32(x) => f64::from(x),
        MetaValue::I64(x) => x as f64,
        _ => return Err(GgufError::WrongKeyType(key)),
    };
    Ok(f)
}

fn tensor_size(ty: GgmlType, dims: &[u64], n_dims: u32) -> Result<u64, GgufError> {
    let be = ty.block_elems() as u64;
    if n_dims == 0 || dims[0] == 0 || !dims[0].is_multiple_of(be) {
        return Err(GgufError::BadTensorShape);
    }
    let mut elems: u64 = 1;
    for &d in dims {
        if d == 0 {
            return Err(GgufError::BadTensorShape);
        }
        elems = elems.checked_mul(d).ok_or(GgufError::BadTensorShape)?;
    }
    if !elems.is_multiple_of(be) {
        return Err(GgufError::BadTensorShape);
    }
    let bytes = (elems / be)
        .checked_mul(ty.block_bytes() as u64)
        .ok_or(GgufError::BadTensorShape)?;
    if n_dims == 2 {
        let cols = usize::try_from(dims[0]).map_err(|_| GgufError::BadTensorShape)?;
        let rows = usize::try_from(dims[1]).map_err(|_| GgufError::BadTensorShape)?;
        let row_bytes = ty.row_bytes(cols).ok_or(GgufError::BadTensorShape)?;
        let expected = (row_bytes as u64)
            .checked_mul(rows as u64)
            .ok_or(GgufError::BadTensorShape)?;
        if expected != bytes {
            return Err(GgufError::BadTensorShape);
        }
    }
    Ok(bytes)
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Convert a validated `[start, end)` u64 byte range into a slice of `bytes`.
/// Both ends must fit `usize` and lie inside the buffer; no truncation.
fn slice_range(bytes: &[u8], start: u64, end: u64) -> Option<&[u8]> {
    if start > end || end > bytes.len() as u64 {
        return None;
    }
    let start = usize::try_from(start).ok()?;
    let end = usize::try_from(end).ok()?;
    bytes.get(start..end)
}

/// Gives [`Gguf::parse_held`] a tensor's bytes and the first row they hold,
/// from its name, dimensions, type and byte range in the file.
pub type DataOf<'f, 'a> =
    dyn FnMut(&'a str, &[u64], GgmlType, u64, u64) -> Option<(&'a [u8], usize)> + 'f;

impl<'a> Gguf<'a> {
    pub fn parse(bytes: &'a [u8], limits: &Limits) -> Result<Self, GgufError> {
        let end = bytes.len() as u64;
        Self::parse_held(bytes, end, limits, &mut |_, _, _, start, end| {
            slice_range(bytes, start, end).map(|data| (data, 0))
        })
    }

    /// Parse the header and tensor table of a file of `file_len` bytes from
    /// `header`, a prefix of it, taking each tensor's bytes from `data_of`
    /// (name, dimensions, type, and the tensor's byte range in the file): a
    /// loader may place them apart, and may leave out a matrix's first rows.
    /// [`GgufError::Truncated`] if `header` ends inside the header.
    pub fn parse_held(
        header: &'a [u8],
        file_len: u64,
        limits: &Limits,
        data_of: &mut DataOf<'_, 'a>,
    ) -> Result<Self, GgufError> {
        let bytes = header;
        let mut r = Reader::new(bytes);
        if r.take(4)? != b"GGUF" {
            return Err(GgufError::BadMagic);
        }
        let version = r.u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count_raw = r.u64()?;
        if tensor_count_raw > limits.max_tensors {
            return Err(GgufError::LimitExceeded("tensors"));
        }
        let kv_count_raw = r.u64()?;
        if kv_count_raw > limits.max_metadata_kv {
            return Err(GgufError::LimitExceeded("metadata_kv"));
        }
        let tensor_count =
            usize::try_from(tensor_count_raw).map_err(|_| GgufError::LimitExceeded("tensors"))?;
        let kv_count =
            usize::try_from(kv_count_raw).map_err(|_| GgufError::LimitExceeded("metadata_kv"))?;

        let mut kv: Vec<(&'a str, MetaValue<'a>)> = Vec::new();
        kv.try_reserve_exact(kv_count)
            .map_err(|_| GgufError::AllocFailed)?;
        let mut keys: Vec<&'a str> = Vec::new();
        keys.try_reserve_exact(kv_count)
            .map_err(|_| GgufError::AllocFailed)?;
        for _ in 0..kv_count {
            let key = r.string(limits)?;
            keys.push(key);
            let value = read_value(&mut r, limits)?;
            kv.push((key, value));
        }
        keys.sort_unstable();
        if keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(GgufError::DuplicateKey);
        }

        let alignment = match kv.iter().find(|(k, _)| *k == "general.alignment") {
            Some((_, v)) => {
                let a = meta_u64(*v, "general.alignment")?;
                if a == 0 || !a.is_power_of_two() {
                    return Err(GgufError::InvalidConfig("general.alignment"));
                }
                a
            }
            None => 32,
        };

        struct Pending<'a> {
            name: &'a str,
            dims: [u64; 4],
            n_dims: u32,
            ty: GgmlType,
            offset: u64,
            bytes: u64,
        }
        let mut pending: Vec<Pending> = Vec::new();
        pending
            .try_reserve_exact(tensor_count)
            .map_err(|_| GgufError::AllocFailed)?;
        let mut tensor_names: Vec<&'a str> = Vec::new();
        tensor_names
            .try_reserve_exact(tensor_count)
            .map_err(|_| GgufError::AllocFailed)?;
        for _ in 0..tensor_count {
            let name = r.string(limits)?;
            tensor_names.push(name);
            let n_dims = r.u32()?;
            if n_dims == 0 || n_dims > 4 {
                return Err(GgufError::BadTensorShape);
            }
            if n_dims > limits.max_dims {
                return Err(GgufError::LimitExceeded("dims"));
            }
            let mut dims = [0u64; 4];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = r.u64()?;
            }
            let ty_id = r.u32()?;
            let ty = GgmlType::from_id(ty_id)
                .ok_or(GgufError::UnsupportedTensorType { ggml_type: ty_id })?;
            let nbytes = tensor_size(ty, &dims[..n_dims as usize], n_dims)?;
            let offset = r.u64()?;
            pending.push(Pending {
                name,
                dims,
                n_dims,
                ty,
                offset,
                bytes: nbytes,
            });
        }
        tensor_names.sort_unstable();
        if tensor_names.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(GgufError::DuplicateKey);
        }

        let data_start_u64 = align_up(r.pos as u64, alignment)
            .ok_or(GgufError::InvalidConfig("general.alignment"))?;
        if !pending.is_empty() && data_start_u64 > file_len {
            return Err(GgufError::Truncated);
        }
        let data_start = if pending.is_empty() {
            0
        } else {
            usize::try_from(data_start_u64).map_err(|_| GgufError::Truncated)?
        };
        let mut tensors = Vec::new();
        tensors
            .try_reserve_exact(pending.len())
            .map_err(|_| GgufError::AllocFailed)?;
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        ranges
            .try_reserve_exact(pending.len())
            .map_err(|_| GgufError::AllocFailed)?;
        for p in pending {
            if !p.offset.is_multiple_of(alignment) {
                return Err(GgufError::MisalignedTensor);
            }
            let start = (data_start as u64)
                .checked_add(p.offset)
                .ok_or(GgufError::TensorOutOfBounds)?;
            let end = start
                .checked_add(p.bytes)
                .ok_or(GgufError::TensorOutOfBounds)?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds);
            }
            ranges.push((start, end));
            let dims = &p.dims[..p.n_dims as usize];
            let (data, first_row) =
                data_of(p.name, dims, p.ty, start, end).ok_or(GgufError::TensorOutOfBounds)?;
            tensors.push(TensorInfo {
                name: p.name,
                dims: p.dims,
                n_dims: p.n_dims,
                ty: p.ty,
                data,
                first_row,
                shard: 0,
                offset: start,
            });
        }
        // Tensor data ranges must not overlap (they are independent views).
        ranges.sort_unstable_by_key(|r| r.0);
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(GgufError::TensorOutOfBounds);
            }
        }

        Ok(Self {
            version,
            alignment,
            kv,
            tensors,
        })
    }
    pub fn get(&self, key: &str) -> Option<MetaValue<'a>> {
        self.kv.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }
    pub fn metadata(&self) -> &[(&'a str, MetaValue<'a>)] {
        &self.kv
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo<'a>> {
        self.tensors.iter().find(|t| t.name == name)
    }
    pub fn tensors(&self) -> &[TensorInfo<'a>] {
        &self.tensors
    }

    /// `(shard, absolute offset)` location of a tensor, if present.
    pub fn tensor_location(&self, name: &str) -> Option<(u32, u64)> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| (t.shard, t.offset))
    }

    /// Split metadata from this shard, or `None` for a plain single-file GGUF.
    /// Requires all three `split.*` keys together.
    pub fn split_info(&self) -> Result<Option<SplitInfo>, GgufError> {
        let no = self.get("split.no");
        let count = self.get("split.count");
        let tensors = self.get("split.tensors.count");
        if no.is_none() && count.is_none() && tensors.is_none() {
            return Ok(None);
        }
        let (Some(no), Some(count), Some(tensors)) = (no, count, tensors) else {
            return Err(GgufError::InvalidSplit("missing_split_metadata"));
        };
        let no = u16::try_from(meta_u64(no, "split.no")?)
            .map_err(|_| GgufError::InvalidSplit("split.no"))?;
        let count = u16::try_from(meta_u64(count, "split.count")?)
            .map_err(|_| GgufError::InvalidSplit("split.count"))?;
        if count == 0 || no >= count {
            return Err(GgufError::InvalidSplit("split.no"));
        }
        let tensor_count = match tensors {
            MetaValue::I32(v) if v >= 0 => v,
            MetaValue::I16(v) if v >= 0 => i32::from(v),
            MetaValue::I8(v) if v >= 0 => i32::from(v),
            MetaValue::I64(v) => {
                i32::try_from(v).map_err(|_| GgufError::InvalidSplit("split.tensors.count"))?
            }
            MetaValue::I32(_) | MetaValue::I16(_) | MetaValue::I8(_) => {
                return Err(GgufError::InvalidSplit("split.tensors.count"));
            }
            other => i32::try_from(meta_u64(other, "split.tensors.count")?)
                .map_err(|_| GgufError::InvalidSplit("split.tensors.count"))?,
        };
        if tensor_count < 0 {
            return Err(GgufError::InvalidSplit("split.tensors.count"));
        }
        Ok(Some(SplitInfo {
            no,
            count,
            tensor_count,
        }))
    }

    /// Parse a split GGUF from its shard buffers in filename order.
    ///
    /// A single shard is the 1-shard case and behaves exactly like
    /// [`Gguf::parse`]. For multiple shards every shard's own tensor table is
    /// validated against its buffer, `split.*` metadata must agree
    /// (`split.no` zero-based in order, `split.count == shards.len()`,
    /// `split.tensors.count == total tensors`), tensor names must be unique
    /// across shards, and metadata is taken from shard 0 (matching
    /// `gguf-split`, which stores the original metadata only in the first
    /// shard). Each returned tensor carries its `(shard, offset)` origin.
    pub fn parse_shards(shards: &[&'a [u8]], limits: &Limits) -> Result<Self, GgufError> {
        let Some(&first_bytes) = shards.first() else {
            return Err(GgufError::InvalidSplit("no_shards"));
        };
        if shards.len() == 1 {
            let g = Gguf::parse(first_bytes, limits)?;
            if let Some(info) = g.split_info()? {
                if info.count != 1
                    || info.no != 0
                    || info.tensor_count as u64 != g.tensors.len() as u64
                {
                    return Err(GgufError::InvalidSplit("split_metadata_mismatch"));
                }
            }
            return Ok(g);
        }
        if shards.len() > u16::MAX as usize {
            return Err(GgufError::InvalidSplit("too_many_shards"));
        }
        let mut parsed = Vec::new();
        parsed
            .try_reserve_exact(shards.len())
            .map_err(|_| GgufError::AllocFailed)?;
        for shard in shards {
            parsed.push(Gguf::parse(shard, limits)?);
        }
        let first_info = parsed[0]
            .split_info()?
            .ok_or(GgufError::InvalidSplit("missing_split_metadata"))?;
        if first_info.count as usize != shards.len() {
            return Err(GgufError::InvalidSplit("split_count_mismatch"));
        }
        for (i, g) in parsed.iter().enumerate() {
            let info = g
                .split_info()?
                .ok_or(GgufError::InvalidSplit("missing_split_metadata"))?;
            if info.count != first_info.count {
                return Err(GgufError::InvalidSplit("split_count_mismatch"));
            }
            if info.no as usize != i {
                return Err(GgufError::InvalidSplit("shard_order"));
            }
            if info.tensor_count != first_info.tensor_count {
                return Err(GgufError::InvalidSplit("split_tensor_count_mismatch"));
            }
            if g.version != parsed[0].version {
                return Err(GgufError::InvalidSplit("version_mismatch"));
            }
            if g.alignment != parsed[0].alignment {
                return Err(GgufError::InvalidSplit("alignment_mismatch"));
            }
        }
        let mut seen: Vec<&'a str> = Vec::new();
        for g in &parsed {
            for t in &g.tensors {
                seen.try_reserve(1).map_err(|_| GgufError::AllocFailed)?;
                seen.push(t.name);
            }
        }
        if seen.len() as u64 != first_info.tensor_count as u64 {
            return Err(GgufError::InvalidSplit("split_tensor_count_mismatch"));
        }
        seen.sort_unstable();
        if seen.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(GgufError::InvalidSplit("duplicate_tensor"));
        }
        let total = seen.len();
        let mut combined = Vec::new();
        combined
            .try_reserve_exact(total)
            .map_err(|_| GgufError::AllocFailed)?;
        let mut iter = parsed.into_iter();
        let first = iter.next().expect("non-empty shards");
        let Gguf {
            version,
            alignment,
            kv,
            tensors: first_tensors,
        } = first;
        for (i, g) in core::iter::once(first_tensors)
            .chain(iter.map(|g| g.tensors))
            .enumerate()
        {
            for mut t in g {
                t.shard = i as u32;
                combined.push(t);
            }
        }
        Ok(Self {
            version,
            alignment,
            kv,
            tensors: combined,
        })
    }
}

/// Hyper-parameters of a Llama-compatible decoder (`general.architecture = "llama"`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    /// Grouped-query attention: `n_heads % n_kv_heads == 0`.
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Training context length (`llama.context_length`).
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// `output.weight` absent → logits use `token_embd.weight`.
    pub tied_embeddings: bool,
}

fn req<'a>(g: &Gguf<'a>, key: &'static str) -> Result<MetaValue<'a>, GgufError> {
    g.get(key).ok_or(GgufError::MissingKey(key))
}

impl LlamaConfig {
    /// Extracts and validates the config; rejects other architectures.
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, GgufError> {
        llama_from_parts(
            |key| g.get(key),
            |name| g.tensor(name).map(|t| (t.dims, t.n_dims)),
        )
    }
}

/// Validates llama metadata and tensor presence without requiring the full
/// tensor data buffer. Same validation as [`LlamaConfig::from_gguf`]; mirrors
/// [`qwen35_config_from_header`] for header-only (paged/streaming) callers.
pub fn llama_config_from_header<'a>(
    metadata: &[(&str, MetaValue<'a>)],
    tensors: &[TensorHeader<'_>],
) -> Result<LlamaConfig, GgufError> {
    llama_from_parts(
        |key| metadata.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        |name| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| (t.dims, t.n_dims))
        },
    )
}

/// The keys, and the refusal texts, of one architecture's RoPE scaling and
/// sliding attention window.
struct UncomputedKeys {
    scaling_type: &'static str,
    scaling_type_refusal: &'static str,
    scaling_factor: [&'static str; 2],
    scaling_factor_refusal: &'static str,
    window: &'static str,
    window_refusal: &'static str,
    pattern: &'static str,
    pattern_refusal: &'static str,
}

macro_rules! uncomputed_keys {
    ($arch:literal) => {
        UncomputedKeys {
            scaling_type: concat!($arch, ".rope.scaling.type"),
            scaling_type_refusal: concat!(
                $arch,
                ".rope.scaling.type is not computed (only none, or linear with factor 1)"
            ),
            scaling_factor: [
                concat!($arch, ".rope.scaling.factor"),
                concat!($arch, ".rope.scale_linear"),
            ],
            scaling_factor_refusal: concat!(
                $arch,
                ".rope.scaling.factor other than 1 is not computed"
            ),
            window: concat!($arch, ".attention.sliding_window"),
            window_refusal: concat!($arch, ".attention.sliding_window is not computed"),
            pattern: concat!($arch, ".attention.sliding_window_pattern"),
            pattern_refusal: concat!($arch, ".attention.sliding_window_pattern is not computed"),
        }
    };
}

const LLAMA_UNCOMPUTED: UncomputedKeys = uncomputed_keys!("llama");
const GRANITE_MOE_UNCOMPUTED: UncomputedKeys = uncomputed_keys!("granitemoe");

/// Refuses RoPE scaling and a sliding attention window, which neither the
/// `llama` nor the `granitemoe` path computes.
fn refuse_uncomputed<'a>(
    get: &impl Fn(&'static str) -> Option<MetaValue<'a>>,
    keys: &UncomputedKeys,
) -> Result<(), GgufError> {
    match get(keys.scaling_type) {
        None | Some(MetaValue::Str("none" | "linear")) => {}
        Some(MetaValue::Str(_)) => return Err(GgufError::InvalidConfig(keys.scaling_type_refusal)),
        Some(_) => return Err(GgufError::WrongKeyType(keys.scaling_type)),
    }
    for key in keys.scaling_factor {
        if let Some(v) = get(key) {
            if meta_f64(v, key)? != 1.0 {
                return Err(GgufError::InvalidConfig(keys.scaling_factor_refusal));
            }
        }
    }
    if let Some(v) = get(keys.window) {
        if meta_u64(v, keys.window)? != 0 {
            return Err(GgufError::InvalidConfig(keys.window_refusal));
        }
    }
    if get(keys.pattern).is_some() {
        return Err(GgufError::InvalidConfig(keys.pattern_refusal));
    }
    Ok(())
}

/// Refuses what `llama` metadata can ask for that the engine does not
/// compute: RoPE scaling, a head width other than `dim / heads` and a sliding
/// attention window.
fn llama_refuse_uncomputed<'a>(
    get: &impl Fn(&'static str) -> Option<MetaValue<'a>>,
    head_dim: usize,
) -> Result<(), GgufError> {
    refuse_uncomputed(get, &LLAMA_UNCOMPUTED)?;
    for key in ["llama.attention.key_length", "llama.attention.value_length"] {
        if let Some(v) = get(key) {
            if meta_usize(v, key)? != head_dim {
                return Err(GgufError::InvalidConfig(
                    "llama.attention.key_length or value_length differs from embedding_length / head_count",
                ));
            }
        }
    }
    Ok(())
}

fn llama_from_parts<'a, GetMeta, GetTensor>(
    get: GetMeta,
    tensor: GetTensor,
) -> Result<LlamaConfig, GgufError>
where
    GetMeta: Fn(&'static str) -> Option<MetaValue<'a>>,
    GetTensor: Fn(&str) -> Option<([u64; 4], u32)>,
{
    let req = |key: &'static str| get(key).ok_or(GgufError::MissingKey(key));
    match req("general.architecture")? {
        MetaValue::Str("llama") => {}
        MetaValue::Str(_) => return Err(GgufError::UnsupportedArchitecture),
        _ => return Err(GgufError::WrongKeyType("general.architecture")),
    }

    let dim = meta_usize(req("llama.embedding_length")?, "llama.embedding_length")?;
    let hidden_dim = meta_usize(
        req("llama.feed_forward_length")?,
        "llama.feed_forward_length",
    )?;
    let n_layers = meta_usize(req("llama.block_count")?, "llama.block_count")?;
    let n_heads = meta_usize(
        req("llama.attention.head_count")?,
        "llama.attention.head_count",
    )?;
    let n_kv_heads = match get("llama.attention.head_count_kv") {
        Some(v) => meta_usize(v, "llama.attention.head_count_kv")?,
        None => n_heads,
    };
    let max_seq_len = meta_usize(req("llama.context_length")?, "llama.context_length")?;
    let rope_theta = match get("llama.rope.freq_base") {
        Some(v) => meta_f64(v, "llama.rope.freq_base")? as f32,
        None => 10_000.0,
    };
    let rms_eps = meta_f64(
        req("llama.attention.layer_norm_rms_epsilon")?,
        "llama.attention.layer_norm_rms_epsilon",
    )? as f32;
    let rope_dim = match get("llama.rope.dimension_count") {
        Some(v) => Some(meta_usize(v, "llama.rope.dimension_count")?),
        None => None,
    };

    let vocab_size = match get("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(arr)) => {
            if arr.elem_type != VALUE_TYPE_STRING {
                return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens"));
            }
            arr.len
        }
        Some(_) => return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens")),
        None => match get("llama.vocab_size") {
            Some(v) => meta_usize(v, "llama.vocab_size")?,
            None => return Err(GgufError::MissingKey("tokenizer.ggml.tokens")),
        },
    };

    if dim == 0 || hidden_dim == 0 || n_layers == 0 || n_heads == 0 || n_kv_heads == 0 {
        return Err(GgufError::InvalidConfig("zero dimension"));
    }
    if max_seq_len == 0 {
        return Err(GgufError::InvalidConfig("llama.context_length"));
    }
    // Plausibility bound (P231-FUZZ-1): a crafted block_count of ~16M made
    // model load reserve gigabytes for per-layer tables before any tensor
    // was looked up. Real llama-family models have at most ~130 layers.
    if n_layers > LLAMA_MAX_LAYERS {
        return Err(GgufError::InvalidConfig("llama.block_count"));
    }
    at_most("llama.context_length", max_seq_len, MAX_CONTEXT_LEN)?;
    at_most("llama.embedding_length", dim, MAX_EMBEDDING_LEN)?;
    at_most(
        "llama.feed_forward_length",
        hidden_dim,
        MAX_FEED_FORWARD_LEN,
    )?;
    at_most("llama.attention.head_count", n_heads, MAX_HEADS)?;
    at_most("llama.attention.head_count_kv", n_kv_heads, MAX_HEADS)?;
    if !dim.is_multiple_of(n_heads) {
        return Err(GgufError::InvalidConfig("llama.attention.head_count"));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(GgufError::InvalidConfig("llama.attention.head_count_kv"));
    }
    let head_dim = dim / n_heads;
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(GgufError::InvalidConfig("head_dim"));
    }
    if rope_dim.unwrap_or(head_dim) != head_dim {
        return Err(GgufError::InvalidConfig("llama.rope.dimension_count"));
    }
    llama_refuse_uncomputed(&get, head_dim)?;
    if !(rope_theta.is_finite() && rope_theta > 0.0) {
        return Err(GgufError::InvalidConfig("llama.rope.freq_base"));
    }
    if !(rms_eps.is_finite() && rms_eps > 0.0) {
        return Err(GgufError::InvalidConfig(
            "llama.attention.layer_norm_rms_epsilon",
        ));
    }
    if vocab_size == 0 {
        return Err(GgufError::InvalidConfig("vocab_size"));
    }

    Ok(LlamaConfig {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta,
        rms_eps,
        tied_embeddings: tensor("output.weight").is_none(),
    })
}

/// Supported model architectures (`general.architecture`). Phase 19 frozen
/// contract: adding a variant goes through the orchestrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    /// `llama` (SmolLM2, TinyLlama, stories): [`LlamaConfig`].
    Llama,
    /// `qwen35` (Qwen3.5 dense, hybrid Gated DeltaNet + gated attention):
    /// [`Qwen35Config`].
    Qwen35,
    /// `granitemoe` (Granite 3.x MoE: Llama-style attention + softmax
    /// top-k MoE FFN with Granite scalar multipliers): [`GraniteMoeConfig`].
    GraniteMoe,
    /// `lfm3` (LFM3 text: short convolutions + sliding and full attention):
    /// [`lfm3::Lfm3Config`].
    Lfm3,
}

impl ModelArch {
    /// Reads `general.architecture`; anything else is
    /// [`GgufError::UnsupportedArchitecture`].
    pub fn detect(g: &Gguf<'_>) -> Result<Self, GgufError> {
        match req(g, "general.architecture")? {
            MetaValue::Str("llama") => Ok(Self::Llama),
            MetaValue::Str("qwen35") => Ok(Self::Qwen35),
            MetaValue::Str("granitemoe") => Ok(Self::GraniteMoe),
            MetaValue::Str("lfm3") => Ok(Self::Lfm3),
            MetaValue::Str(_) => Err(GgufError::UnsupportedArchitecture),
            _ => Err(GgufError::WrongKeyType("general.architecture")),
        }
    }
}

/// Upper bound on `context_length` for `llama` and `granitemoe`.
pub const MAX_CONTEXT_LEN: usize = 1 << 24;
/// Upper bound on `embedding_length` for `llama` and `granitemoe`.
pub const MAX_EMBEDDING_LEN: usize = 1 << 16;
/// Upper bound on the feed-forward and shared-expert widths.
pub const MAX_FEED_FORWARD_LEN: usize = 1 << 18;
/// Upper bound on `attention.head_count` and `head_count_kv`.
pub const MAX_HEADS: usize = 1024;

/// Refuses `value` above `max`, naming the metadata key.
pub(crate) fn at_most(key: &'static str, value: usize, max: usize) -> Result<(), GgufError> {
    if value > max {
        return Err(GgufError::OutOfRange {
            key,
            value: value as u64,
            max: max as u64,
        });
    }
    Ok(())
}

/// Upper bound on `llama.block_count` (same plausibility bound as
/// [`QWEN35_MAX_LAYERS_ALL`]).
pub const LLAMA_MAX_LAYERS: usize = 1024;
/// Upper bound on trunk layers this engine accepts for `qwen35`.
pub const QWEN35_MAX_LAYERS: usize = 128;
/// Upper bound on `qwen35.block_count` (trunk + MTP layers).
pub const QWEN35_MAX_LAYERS_ALL: usize = 1024;
/// Plausibility upper bound on `qwen35.context_length`.
pub const QWEN35_MAX_SEQ_LEN: usize = 1 << 24;

/// Gated DeltaNet (linear attention) hyper-parameters of a `qwen35` model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Ssm {
    /// `qwen35.ssm.conv_kernel` (causal depthwise conv width, 4).
    pub conv_kernel: usize,
    /// `qwen35.ssm.state_size`: per-head key/value dim (128).
    pub state_size: usize,
    /// `qwen35.ssm.group_count`: number of k/q heads (16).
    pub groups: usize,
    /// `qwen35.ssm.time_step_rank`: number of v heads (16).
    pub v_heads: usize,
    /// `qwen35.ssm.inner_size`: `v_heads * state_size` (2048).
    pub inner: usize,
}

/// Validated `qwen35` config (Phase 19 frozen contract). The MTP / nextn
/// layers (`qwen35.nextn_predict_layers`) are excluded: `n_layers` counts
/// only the trunk layers used for ordinary decoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub dim: usize,
    pub hidden_dim: usize,
    /// Trunk layers (`block_count - nextn_predict_layers`).
    pub n_layers: usize,
    /// `block_count` as stored (trunk + MTP layers).
    pub n_layers_all: usize,
    /// Full-attention heads / KV heads / head dim (`attention.key_length`).
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Rotary dims per head (`rope.dimension_count`) and sections.
    pub rope_dims: usize,
    pub rope_sections: [u32; 4],
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub max_seq_len: usize,
    pub ssm: Qwen35Ssm,
    /// `recurrent[i]`: layer `i` is a Gated DeltaNet layer (else full
    /// attention). Only `..n_layers` is meaningful.
    pub recurrent: [bool; QWEN35_MAX_LAYERS],
    /// `output.weight` absent -> logits use `token_embd.weight`.
    pub tied_embeddings: bool,
}

/// Header-only tensor shape used by [`qwen35_config_from_header`].
#[derive(Clone, Copy, Debug)]
pub struct TensorHeader<'a> {
    pub name: &'a str,
    pub dims: [u64; 4],
    pub n_dims: u32,
}

/// Which of the two accepted forms one recurrent layer uses for a projection:
/// the merged tensor (`Ok(false)`) or the split pair (`Ok(true)`). `has`
/// answers for `blk.{layer}.{suffix}`. Both forms together are refused, and
/// half of a pair (or neither form) is a missing tensor.
pub fn qwen35_split_form(
    has: impl Fn(&str) -> bool,
    merged: &str,
    first: &str,
    second: &str,
) -> Result<bool, GgufError> {
    match (has(merged), has(first), has(second)) {
        (true, false, false) => Ok(false),
        (false, true, true) => Ok(true),
        (true, _, _) => Err(GgufError::InvalidConfig(
            "qwen35 merged and split tensors both present",
        )),
        _ => Err(GgufError::MissingTensor),
    }
}

/// Validates `qwen35` metadata and tensor shapes without requiring the full
/// tensor data buffer. This is the same validation as
/// [`Qwen35Config::from_gguf`], shared with the streaming header inspector in
/// `model-store` (which never maps weight payloads).
pub fn qwen35_config_from_header<'a>(
    metadata: &[(&str, MetaValue<'a>)],
    tensors: &[TensorHeader<'_>],
) -> Result<Qwen35Config, GgufError> {
    qwen35_from_parts(
        |key| metadata.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        |name| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| (t.dims, t.n_dims))
        },
    )
}

fn qwen35_from_parts<'a, GetMeta, GetTensor>(
    get: GetMeta,
    tensor: GetTensor,
) -> Result<Qwen35Config, GgufError>
where
    GetMeta: Fn(&'static str) -> Option<MetaValue<'a>>,
    GetTensor: Fn(&str) -> Option<([u64; 4], u32)>,
{
    let req = |key: &'static str| get(key).ok_or(GgufError::MissingKey(key));
    match req("general.architecture")? {
        MetaValue::Str("qwen35") => {}
        MetaValue::Str(_) => return Err(GgufError::UnsupportedArchitecture),
        _ => return Err(GgufError::WrongKeyType("general.architecture")),
    }

    let u = |key: &'static str| -> Result<usize, GgufError> { meta_usize(req(key)?, key) };
    let f = |key: &'static str| -> Result<f32, GgufError> {
        let v = meta_f64(req(key)?, key)? as f32;
        if !v.is_finite() {
            return Err(GgufError::InvalidConfig(key));
        }
        Ok(v)
    };

    let n_layers_all = u("qwen35.block_count")?;
    let nextn = u("qwen35.nextn_predict_layers")?;
    let dim = u("qwen35.embedding_length")?;
    let hidden_dim = u("qwen35.feed_forward_length")?;
    let n_heads = u("qwen35.attention.head_count")?;
    let n_kv_heads = u("qwen35.attention.head_count_kv")?;
    let head_dim = u("qwen35.attention.key_length")?;
    let value_length = u("qwen35.attention.value_length")?;
    let rope_dims = u("qwen35.rope.dimension_count")?;
    let rope_theta = f("qwen35.rope.freq_base")?;
    let rms_eps = f("qwen35.attention.layer_norm_rms_epsilon")?;
    let max_seq_len = u("qwen35.context_length")?;
    let conv_kernel = u("qwen35.ssm.conv_kernel")?;
    let state_size = u("qwen35.ssm.state_size")?;
    let groups = u("qwen35.ssm.group_count")?;
    let v_heads = u("qwen35.ssm.time_step_rank")?;
    let inner = u("qwen35.ssm.inner_size")?;

    let rope_sections = match req("qwen35.rope.dimension_sections")? {
        MetaValue::Array(arr) => {
            if arr.elem_type != VALUE_TYPE_INT32 || arr.len != 4 {
                return Err(GgufError::InvalidConfig("qwen35.rope.dimension_sections"));
            }
            let mut sections = [0u32; 4];
            for (i, slot) in sections.iter_mut().enumerate() {
                let v = arr
                    .int_at(i)
                    .ok_or(GgufError::InvalidConfig("qwen35.rope.dimension_sections"))?;
                if v < 0 {
                    return Err(GgufError::InvalidConfig("qwen35.rope.dimension_sections"));
                }
                *slot = u32::try_from(v)
                    .map_err(|_| GgufError::InvalidConfig("qwen35.rope.dimension_sections"))?;
            }
            sections
        }
        _ => return Err(GgufError::WrongKeyType("qwen35.rope.dimension_sections")),
    };

    let vocab_size = match req("tokenizer.ggml.tokens")? {
        MetaValue::Array(arr) => {
            if arr.elem_type != VALUE_TYPE_STRING {
                return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens"));
            }
            arr.len
        }
        _ => return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens")),
    };

    if dim == 0
        || hidden_dim == 0
        || n_layers_all == 0
        || n_heads == 0
        || n_kv_heads == 0
        || head_dim == 0
        || vocab_size == 0
        || conv_kernel == 0
        || state_size == 0
        || groups == 0
        || v_heads == 0
        || inner == 0
    {
        return Err(GgufError::InvalidConfig("zero dimension"));
    }
    if n_layers_all > QWEN35_MAX_LAYERS_ALL {
        return Err(GgufError::InvalidConfig("qwen35.block_count"));
    }
    if nextn > n_layers_all {
        return Err(GgufError::InvalidConfig("qwen35.nextn_predict_layers"));
    }
    let n_layers = n_layers_all - nextn;
    if n_layers == 0 {
        return Err(GgufError::InvalidConfig("qwen35.block_count"));
    }
    if n_layers > QWEN35_MAX_LAYERS {
        return Err(GgufError::InvalidConfig("qwen35.block_count"));
    }
    if max_seq_len == 0 || max_seq_len > QWEN35_MAX_SEQ_LEN {
        return Err(GgufError::InvalidConfig("qwen35.context_length"));
    }
    if value_length != head_dim {
        return Err(GgufError::InvalidConfig("qwen35.attention.value_length"));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(GgufError::InvalidConfig("qwen35.attention.key_length"));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(GgufError::InvalidConfig("qwen35.attention.head_count_kv"));
    }
    if rope_dims == 0 || rope_dims > head_dim || !rope_dims.is_multiple_of(2) {
        return Err(GgufError::InvalidConfig("qwen35.rope.dimension_count"));
    }
    // Sections are in rotary-pair units and partition `rope_dims`; each value
    // and their total must fit in the `rope_dims / 2` pairs.
    let max_section = rope_dims / 2;
    let mut section_sum = 0usize;
    for &section in &rope_sections {
        let section = section as usize;
        if section > max_section {
            return Err(GgufError::InvalidConfig("qwen35.rope.dimension_sections"));
        }
        section_sum = section_sum
            .checked_add(section)
            .ok_or(GgufError::InvalidConfig("qwen35.rope.dimension_sections"))?;
    }
    if section_sum > max_section {
        return Err(GgufError::InvalidConfig("qwen35.rope.dimension_sections"));
    }
    if rope_theta <= 0.0 {
        return Err(GgufError::InvalidConfig("qwen35.rope.freq_base"));
    }
    if rms_eps <= 0.0 {
        return Err(GgufError::InvalidConfig(
            "qwen35.attention.layer_norm_rms_epsilon",
        ));
    }
    if v_heads % groups != 0 {
        return Err(GgufError::InvalidConfig("qwen35.ssm.group_count"));
    }
    if v_heads
        .checked_mul(state_size)
        .ok_or(GgufError::InvalidConfig("qwen35.ssm.inner_size"))?
        != inner
    {
        return Err(GgufError::InvalidConfig("qwen35.ssm.inner_size"));
    }
    let key_dim = groups
        .checked_mul(state_size)
        .ok_or(GgufError::InvalidConfig("qwen35.ssm.inner_size"))?;
    let conv_channels = key_dim
        .checked_mul(2)
        .and_then(|v| v.checked_add(inner))
        .ok_or(GgufError::InvalidConfig("qwen35.ssm.inner_size"))?;
    let qkv_gate_rows = key_dim
        .checked_mul(2)
        .and_then(|v| v.checked_add(inner.checked_mul(2)?))
        .ok_or(GgufError::InvalidConfig("qwen35.ssm.inner_size"))?;

    let mut recurrent = [false; QWEN35_MAX_LAYERS];
    match get("qwen35.attention.recurrent_layers") {
        Some(MetaValue::Array(arr)) => {
            if arr.elem_type != VALUE_TYPE_BOOL || arr.len != n_layers_all {
                return Err(GgufError::InvalidConfig(
                    "qwen35.attention.recurrent_layers",
                ));
            }
            if arr.raw.len() != n_layers_all {
                return Err(GgufError::InvalidConfig(
                    "qwen35.attention.recurrent_layers",
                ));
            }
            for (i, slot) in recurrent.iter_mut().take(n_layers).enumerate() {
                *slot = arr.raw[i] != 0;
            }
        }
        Some(_) => return Err(GgufError::WrongKeyType("qwen35.attention.recurrent_layers")),
        None => {
            let interval = match get("qwen35.full_attention_interval") {
                Some(v) => meta_usize(v, "qwen35.full_attention_interval")?,
                None => 4,
            };
            if interval == 0 {
                return Err(GgufError::InvalidConfig("qwen35.full_attention_interval"));
            }
            for (i, slot) in recurrent.iter_mut().take(n_layers).enumerate() {
                *slot = !(i + 1).is_multiple_of(interval);
            }
        }
    }
    let attention_layers = recurrent[..n_layers].iter().filter(|r| !**r).count();
    if attention_layers == 0 {
        return Err(GgufError::InvalidConfig(
            "qwen35.attention.recurrent_layers",
        ));
    }

    // Tensor shape helpers (GGUF dims: [cols, rows] for matrices, [n] for vectors).
    let check = |name: &str, expected: &[u64]| -> Result<(), GgufError> {
        let (dims, n_dims) = tensor(name).ok_or(GgufError::MissingTensor)?;
        if n_dims as usize != expected.len() {
            return Err(GgufError::BadTensorShape);
        }
        for (i, &want) in expected.iter().enumerate() {
            if dims[i] != want {
                return Err(GgufError::BadTensorShape);
            }
        }
        Ok(())
    };
    let check_matrix =
        |suffix: &str, layer: usize, cols: usize, rows: usize| -> Result<(), GgufError> {
            let mut buf = [0u8; 64];
            let name = layer_tensor_name(&mut buf, layer, suffix)
                .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
            check(name, &[cols as u64, rows as u64])
        };
    let check_vector = |suffix: &str, layer: usize, len: usize| -> Result<(), GgufError> {
        let mut buf = [0u8; 64];
        let name = layer_tensor_name(&mut buf, layer, suffix)
            .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
        check(name, &[len as u64])
    };

    let attention_span = n_heads
        .checked_mul(head_dim)
        .ok_or(GgufError::InvalidConfig("qwen35.attention.key_length"))?;
    let kv_dim = n_kv_heads
        .checked_mul(head_dim)
        .ok_or(GgufError::InvalidConfig("qwen35.attention.key_length"))?;
    let q_rows = attention_span
        .checked_mul(2)
        .ok_or(GgufError::InvalidConfig("qwen35.attention.head_count"))?;

    let split_form = |layer: usize, merged: &str, first: &str, second: &str| {
        qwen35_split_form(
            |suffix| {
                let mut buf = [0u8; 64];
                layer_tensor_name(&mut buf, layer, suffix).is_some_and(|n| tensor(n).is_some())
            },
            merged,
            first,
            second,
        )
    };

    for (layer, &is_recurrent) in recurrent.iter().enumerate().take(n_layers) {
        check_vector("attn_norm.weight", layer, dim)?;
        check_vector("post_attention_norm.weight", layer, dim)?;
        check_matrix("ffn_gate.weight", layer, dim, hidden_dim)?;
        check_matrix("ffn_up.weight", layer, dim, hidden_dim)?;
        check_matrix("ffn_down.weight", layer, hidden_dim, dim)?;
        if is_recurrent {
            if split_form(
                layer,
                "attn_qkv_gate.weight",
                "attn_qkv.weight",
                "attn_gate.weight",
            )? {
                check_matrix("attn_qkv.weight", layer, dim, conv_channels)?;
                check_matrix("attn_gate.weight", layer, dim, inner)?;
            } else {
                check_matrix("attn_qkv_gate.weight", layer, dim, qkv_gate_rows)?;
            }
            check_matrix("ssm_conv1d.weight", layer, conv_kernel, conv_channels)?;
            check_vector("ssm_a", layer, v_heads)?;
            check_vector("ssm_dt.bias", layer, v_heads)?;
            if split_form(
                layer,
                "ssm_beta_alpha.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
            )? {
                check_matrix("ssm_beta.weight", layer, dim, v_heads)?;
                check_matrix("ssm_alpha.weight", layer, dim, v_heads)?;
            } else {
                check_matrix(
                    "ssm_beta_alpha.weight",
                    layer,
                    dim,
                    v_heads
                        .checked_mul(2)
                        .ok_or(GgufError::InvalidConfig("qwen35.ssm.time_step_rank"))?,
                )?;
            }
            check_vector("ssm_norm.weight", layer, state_size)?;
            check_matrix("ssm_out.weight", layer, inner, dim)?;
        } else {
            check_matrix("attn_q.weight", layer, dim, q_rows)?;
            check_matrix("attn_k.weight", layer, dim, kv_dim)?;
            check_matrix("attn_v.weight", layer, dim, kv_dim)?;
            check_vector("attn_q_norm.weight", layer, head_dim)?;
            check_vector("attn_k_norm.weight", layer, head_dim)?;
            check_matrix("attn_output.weight", layer, attention_span, dim)?;
        }
    }

    // Optional global tensors: validate shape when present.
    if let Some((dims, n_dims)) = tensor("token_embd.weight") {
        if n_dims != 2 || dims[0] != dim as u64 || dims[1] != vocab_size as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }
    if let Some((dims, n_dims)) = tensor("output_norm.weight") {
        if n_dims != 1 || dims[0] != dim as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }
    if let Some((dims, n_dims)) = tensor("output.weight") {
        if n_dims != 2 || dims[0] != dim as u64 || dims[1] != vocab_size as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }

    Ok(Qwen35Config {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_layers_all,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_dims,
        rope_sections,
        rope_theta,
        rms_eps,
        max_seq_len,
        ssm: Qwen35Ssm {
            conv_kernel,
            state_size,
            groups,
            v_heads,
            inner,
        },
        recurrent,
        tied_embeddings: tensor("output.weight").is_none(),
    })
}

/// Writes `"blk.{layer}.{suffix}"` into `buf`; `None` if it does not fit.
fn layer_tensor_name<'b>(buf: &'b mut [u8; 64], layer: usize, suffix: &str) -> Option<&'b str> {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    let mut v = layer;
    loop {
        i -= 1;
        digits[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let count = digits.len() - i;
    let end = 4usize
        .checked_add(count)?
        .checked_add(1)?
        .checked_add(suffix.len())?;
    if end > buf.len() {
        return None;
    }
    buf[..4].copy_from_slice(b"blk.");
    buf[4..4 + count].copy_from_slice(&digits[i..]);
    buf[4 + count] = b'.';
    buf[5 + count..end].copy_from_slice(suffix.as_bytes());
    core::str::from_utf8(&buf[..end]).ok()
}

impl Qwen35Config {
    /// Number of full-attention (KV-cached) trunk layers.
    pub fn attention_layers(&self) -> usize {
        self.recurrent[..self.n_layers]
            .iter()
            .filter(|r| !**r)
            .count()
    }

    /// Extracts and validates the config; rejects other architectures.
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, GgufError> {
        match ModelArch::detect(g)? {
            ModelArch::Qwen35 => qwen35_from_parts(
                |key| g.get(key),
                |name| g.tensor(name).map(|t| (t.dims, t.n_dims)),
            ),
            ModelArch::Llama | ModelArch::GraniteMoe | ModelArch::Lfm3 => {
                Err(GgufError::UnsupportedArchitecture)
            }
        }
    }
}

/// Maximum number of experts accepted by the `granitemoe` config extractor.
pub const GRANITEMOE_MAX_EXPERTS: usize = 1024;
/// Maximum top-k accepted by the `granitemoe` config extractor.
pub const GRANITEMOE_MAX_TOP_K: usize = 32;
/// Plausibility upper bound on `granitemoe.context_length`.
pub const GRANITEMOE_MAX_SEQ_LEN: usize = 1 << 24;

/// Validated `granitemoe` config (Granite 3.x 1B-A400M etc.).
///
/// The four Granite scalars store the effective multipliers after llama.cpp's
/// defaults: an absent or `0.0` `embedding_scale`/`residual_scale` resolves to
/// `1.0` (no scaling), and an absent or `0.0` `attention_scale` resolves to
/// `1 / sqrt(head_dim)`. `logit_scale` is required and must be finite and
/// non-zero; final logits are divided by it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraniteMoeConfig {
    pub vocab_size: usize,
    pub dim: usize,
    /// `granitemoe.feed_forward_length` (also the per-expert width for
    /// Granite MoE, as used by llama.cpp `granite-moe.cpp`).
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    /// `output.weight` absent -> logits use `token_embd.weight`.
    pub tied_embeddings: bool,
    /// `granitemoe.expert_count` (number of routed experts).
    pub n_expert: u16,
    /// `granitemoe.expert_used_count` (top-k selected per token).
    pub n_expert_used: u16,
    /// `granitemoe.expert_shared_feed_forward_length`; `0` when absent (no
    /// shared expert).
    pub n_ff_shexp: usize,
    /// Effective embedding multiplier (`1.0` when absent/`0.0`).
    pub embedding_scale: f32,
    /// Effective residual multiplier (`1.0` when absent/`0.0`).
    pub residual_scale: f32,
    /// Effective attention score scale (`1 / sqrt(head_dim)` when
    /// absent/`0.0`).
    pub attention_scale: f32,
    /// Required metadata value; final logits are multiplied by `1 / logit_scale`.
    pub logit_scale: f32,
}

impl GraniteMoeConfig {
    /// Extracts and validates the config from a parsed GGUF; rejects other
    /// architectures.
    pub fn from_gguf(g: &Gguf<'_>) -> Result<Self, GgufError> {
        granite_moe_from_parts(
            |key| g.get(key),
            |name| g.tensor(name).map(|t| (t.dims, t.n_dims)),
        )
    }
}

/// Validates `granitemoe` metadata and tensor shapes without requiring the
/// full tensor data buffer (same validation as
/// [`GraniteMoeConfig::from_gguf`], for header-only callers).
pub fn granite_moe_config_from_header<'a>(
    metadata: &[(&str, MetaValue<'a>)],
    tensors: &[TensorHeader<'_>],
) -> Result<GraniteMoeConfig, GgufError> {
    granite_moe_from_parts(
        |key| metadata.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        |name| {
            tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| (t.dims, t.n_dims))
        },
    )
}

fn granite_moe_from_parts<'a, GetMeta, GetTensor>(
    get: GetMeta,
    tensor: GetTensor,
) -> Result<GraniteMoeConfig, GgufError>
where
    GetMeta: Fn(&'static str) -> Option<MetaValue<'a>>,
    GetTensor: Fn(&str) -> Option<([u64; 4], u32)>,
{
    let req = |key: &'static str| get(key).ok_or(GgufError::MissingKey(key));
    match req("general.architecture")? {
        MetaValue::Str("granitemoe") => {}
        MetaValue::Str(_) => return Err(GgufError::UnsupportedArchitecture),
        _ => return Err(GgufError::WrongKeyType("general.architecture")),
    }

    let u = |key: &'static str| -> Result<usize, GgufError> { meta_usize(req(key)?, key) };
    let f = |key: &'static str| -> Result<f32, GgufError> {
        let v = meta_f64(req(key)?, key)? as f32;
        if !v.is_finite() {
            return Err(GgufError::InvalidConfig(key));
        }
        Ok(v)
    };
    let opt_f = |key: &'static str| -> Result<Option<f32>, GgufError> {
        match get(key) {
            Some(v) => {
                let x = meta_f64(v, key)? as f32;
                if !x.is_finite() {
                    return Err(GgufError::InvalidConfig(key));
                }
                Ok(Some(x))
            }
            None => Ok(None),
        }
    };

    let dim = u("granitemoe.embedding_length")?;
    let hidden_dim = u("granitemoe.feed_forward_length")?;
    let n_layers = u("granitemoe.block_count")?;
    let n_heads = u("granitemoe.attention.head_count")?;
    let n_kv_heads = match get("granitemoe.attention.head_count_kv") {
        Some(v) => meta_usize(v, "granitemoe.attention.head_count_kv")?,
        None => n_heads,
    };
    let max_seq_len = u("granitemoe.context_length")?;
    let rope_theta = match get("granitemoe.rope.freq_base") {
        Some(v) => {
            let x = meta_f64(v, "granitemoe.rope.freq_base")? as f32;
            if !x.is_finite() || x <= 0.0 {
                return Err(GgufError::InvalidConfig("granitemoe.rope.freq_base"));
            }
            x
        }
        None => 10_000.0,
    };
    if n_layers == 0 || n_layers > LLAMA_MAX_LAYERS {
        return Err(GgufError::InvalidConfig("granitemoe.block_count"));
    }
    let rms_eps = f("granitemoe.attention.layer_norm_rms_epsilon")?;
    if rms_eps <= 0.0 {
        return Err(GgufError::InvalidConfig(
            "granitemoe.attention.layer_norm_rms_epsilon",
        ));
    }
    let rope_dim = match get("granitemoe.rope.dimension_count") {
        Some(v) => Some(meta_usize(v, "granitemoe.rope.dimension_count")?),
        None => None,
    };
    refuse_uncomputed(&get, &GRANITE_MOE_UNCOMPUTED)?;

    let n_expert_u = u("granitemoe.expert_count")?;
    let n_expert_used_u = u("granitemoe.expert_used_count")?;
    if n_expert_u == 0 || n_expert_u > GRANITEMOE_MAX_EXPERTS {
        return Err(GgufError::InvalidConfig("granitemoe.expert_count"));
    }
    if n_expert_used_u == 0
        || n_expert_used_u > n_expert_u
        || n_expert_used_u > GRANITEMOE_MAX_TOP_K
    {
        return Err(GgufError::InvalidConfig("granitemoe.expert_used_count"));
    }
    let n_expert = u16::try_from(n_expert_u)
        .map_err(|_| GgufError::InvalidConfig("granitemoe.expert_count"))?;
    let n_expert_used = u16::try_from(n_expert_used_u)
        .map_err(|_| GgufError::InvalidConfig("granitemoe.expert_used_count"))?;

    let n_ff_shexp = match get("granitemoe.expert_shared_feed_forward_length") {
        Some(v) => meta_usize(v, "granitemoe.expert_shared_feed_forward_length")?,
        None => 0,
    };

    let nonneg_scale = |key: &'static str| -> Result<Option<f32>, GgufError> {
        match opt_f(key)? {
            Some(v) if v < 0.0 => Err(GgufError::InvalidConfig(key)),
            other => Ok(other),
        }
    };
    let embedding_scale = match nonneg_scale("granitemoe.embedding_scale")? {
        Some(v) if v != 0.0 => v,
        _ => 1.0,
    };
    let residual_scale = match nonneg_scale("granitemoe.residual_scale")? {
        Some(v) if v != 0.0 => v,
        _ => 1.0,
    };
    let logit_scale =
        opt_f("granitemoe.logit_scale")?.ok_or(GgufError::MissingKey("granitemoe.logit_scale"))?;
    if logit_scale <= 0.0 {
        return Err(GgufError::InvalidConfig("granitemoe.logit_scale"));
    }

    let vocab_size = match get("tokenizer.ggml.tokens") {
        Some(MetaValue::Array(arr)) => {
            if arr.elem_type != VALUE_TYPE_STRING {
                return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens"));
            }
            arr.len
        }
        Some(_) => return Err(GgufError::WrongKeyType("tokenizer.ggml.tokens")),
        None => match get("granitemoe.vocab_size") {
            Some(v) => meta_usize(v, "granitemoe.vocab_size")?,
            None => return Err(GgufError::MissingKey("tokenizer.ggml.tokens")),
        },
    };

    if dim == 0 || hidden_dim == 0 || n_layers == 0 || n_heads == 0 || n_kv_heads == 0 {
        return Err(GgufError::InvalidConfig("zero dimension"));
    }
    if max_seq_len == 0 {
        return Err(GgufError::InvalidConfig("granitemoe.context_length"));
    }
    at_most(
        "granitemoe.context_length",
        max_seq_len,
        GRANITEMOE_MAX_SEQ_LEN,
    )?;
    at_most("granitemoe.embedding_length", dim, MAX_EMBEDDING_LEN)?;
    at_most(
        "granitemoe.feed_forward_length",
        hidden_dim,
        MAX_FEED_FORWARD_LEN,
    )?;
    at_most(
        "granitemoe.expert_shared_feed_forward_length",
        n_ff_shexp,
        MAX_FEED_FORWARD_LEN,
    )?;
    at_most("granitemoe.attention.head_count", n_heads, MAX_HEADS)?;
    at_most("granitemoe.attention.head_count_kv", n_kv_heads, MAX_HEADS)?;
    if !dim.is_multiple_of(n_heads) {
        return Err(GgufError::InvalidConfig("granitemoe.attention.head_count"));
    }
    if !n_heads.is_multiple_of(n_kv_heads) {
        return Err(GgufError::InvalidConfig(
            "granitemoe.attention.head_count_kv",
        ));
    }
    let head_dim = dim / n_heads;
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(GgufError::InvalidConfig("head_dim"));
    }
    if rope_dim.unwrap_or(head_dim) != head_dim {
        return Err(GgufError::InvalidConfig("granitemoe.rope.dimension_count"));
    }
    if vocab_size == 0 {
        return Err(GgufError::InvalidConfig("vocab_size"));
    }
    let attention_scale = match nonneg_scale("granitemoe.attention.scale")? {
        Some(v) if v != 0.0 => v,
        _ => 1.0 / compute::math::sqrtf(head_dim as f32),
    };

    // Tensor shape helpers (GGUF dims: [cols, rows] for matrices, [n] for vectors).
    let check = |name: &str, expected: &[u64]| -> Result<(), GgufError> {
        let (dims, n_dims) = tensor(name).ok_or(GgufError::MissingTensor)?;
        if n_dims as usize != expected.len() {
            return Err(GgufError::BadTensorShape);
        }
        for (i, &want) in expected.iter().enumerate() {
            if dims[i] != want {
                return Err(GgufError::BadTensorShape);
            }
        }
        Ok(())
    };
    let check_matrix =
        |suffix: &str, layer: usize, cols: usize, rows: usize| -> Result<(), GgufError> {
            let mut buf = [0u8; 64];
            let name = layer_tensor_name(&mut buf, layer, suffix)
                .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
            check(name, &[cols as u64, rows as u64])
        };
    let check_vector = |suffix: &str, layer: usize, len: usize| -> Result<(), GgufError> {
        let mut buf = [0u8; 64];
        let name = layer_tensor_name(&mut buf, layer, suffix)
            .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
        check(name, &[len as u64])
    };
    let kv_dim = n_kv_heads
        .checked_mul(head_dim)
        .ok_or(GgufError::InvalidConfig(
            "granitemoe.attention.head_count_kv",
        ))?;
    let check_expert_stack =
        |suffix: &str, layer: usize, cols: usize, rows: usize| -> Result<(), GgufError> {
            let mut buf = [0u8; 64];
            let name = layer_tensor_name(&mut buf, layer, suffix)
                .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
            check(name, &[cols as u64, rows as u64, n_expert_u as u64])
        };

    for layer in 0..n_layers {
        check_vector("attn_norm.weight", layer, dim)?;
        check_vector("ffn_norm.weight", layer, dim)?;
        check_matrix("attn_q.weight", layer, dim, dim)?;
        check_matrix("attn_k.weight", layer, dim, kv_dim)?;
        check_matrix("attn_v.weight", layer, dim, kv_dim)?;
        check_matrix("attn_output.weight", layer, dim, dim)?;
        let mut buf = [0u8; 64];
        let name = layer_tensor_name(&mut buf, layer, "ffn_gate_inp.weight")
            .ok_or(GgufError::InvalidConfig("layer tensor name"))?;
        check(name, &[dim as u64, n_expert_u as u64])?;
        check_expert_stack("ffn_gate_exps.weight", layer, dim, hidden_dim)?;
        check_expert_stack("ffn_up_exps.weight", layer, dim, hidden_dim)?;
        check_expert_stack("ffn_down_exps.weight", layer, hidden_dim, dim)?;
        if n_ff_shexp > 0 {
            check_matrix("ffn_gate_shexp.weight", layer, dim, n_ff_shexp)?;
            check_matrix("ffn_up_shexp.weight", layer, dim, n_ff_shexp)?;
            check_matrix("ffn_down_shexp.weight", layer, n_ff_shexp, dim)?;
        }
    }

    // Optional global tensors: validate shape when present.
    if let Some((dims, n_dims)) = tensor("token_embd.weight") {
        if n_dims != 2 || dims[0] != dim as u64 || dims[1] != vocab_size as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }
    if let Some((dims, n_dims)) = tensor("output_norm.weight") {
        if n_dims != 1 || dims[0] != dim as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }
    if let Some((dims, n_dims)) = tensor("output.weight") {
        if n_dims != 2 || dims[0] != dim as u64 || dims[1] != vocab_size as u64 {
            return Err(GgufError::BadTensorShape);
        }
    }

    Ok(GraniteMoeConfig {
        vocab_size,
        dim,
        hidden_dim,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        max_seq_len,
        rope_theta,
        rms_eps,
        tied_embeddings: tensor("output.weight").is_none(),
        n_expert,
        n_expert_used,
        n_ff_shexp,
        embedding_scale,
        residual_scale,
        attention_scale,
        logit_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn push_kv_header(out: &mut Vec<u8>, key: &str, ty: u32) {
        push_str(out, key);
        out.extend_from_slice(&ty.to_le_bytes());
    }
    fn push_str_kv(out: &mut Vec<u8>, key: &str, val: &str) {
        push_kv_header(out, key, VALUE_TYPE_STRING);
        push_str(out, val);
    }
    fn push_u32_kv(out: &mut Vec<u8>, key: &str, val: u32) {
        push_kv_header(out, key, VALUE_TYPE_UINT32);
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_f32_kv(out: &mut Vec<u8>, key: &str, val: f32) {
        push_kv_header(out, key, VALUE_TYPE_FLOAT32);
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_str_array_kv(out: &mut Vec<u8>, key: &str, vals: &[&str]) {
        push_kv_header(out, key, VALUE_TYPE_ARRAY);
        out.extend_from_slice(&VALUE_TYPE_STRING.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(out, v);
        }
    }
    fn push_tensor_info(out: &mut Vec<u8>, name: &str, dims: &[u64], ty_id: u32, offset: u64) {
        push_str(out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&ty_id.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }

    /// Minimal valid llama GGUF: dim=2, head_dim=2, 1 layer, vocab=3, one f32 tensor.
    fn small_valid(alignment: u32) -> Vec<u8> {
        small_valid_impl(alignment, true)
    }

    fn small_valid_impl(alignment: u32, include_rope_dim: bool) -> Vec<u8> {
        let mut kv = Vec::new();
        let mut kv_count = 9u64;
        if alignment != 32 {
            push_u32_kv(&mut kv, "general.alignment", alignment);
            kv_count += 1;
        }
        push_str_kv(&mut kv, "general.architecture", "llama");
        push_str_array_kv(&mut kv, "tokenizer.ggml.tokens", &["<unk>", "a", "b"]);
        push_u32_kv(&mut kv, "llama.embedding_length", 2);
        push_u32_kv(&mut kv, "llama.feed_forward_length", 4);
        push_u32_kv(&mut kv, "llama.block_count", 1);
        push_u32_kv(&mut kv, "llama.attention.head_count", 1);
        push_u32_kv(&mut kv, "llama.attention.head_count_kv", 1);
        push_u32_kv(&mut kv, "llama.context_length", 16);
        push_f32_kv(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        if include_rope_dim {
            push_u32_kv(&mut kv, "llama.rope.dimension_count", 2);
            kv_count += 1;
        }
        // tensor: token_embd.weight F32 [2, 3] = 6 floats = 24 bytes
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        push_tensor_info(&mut out, "token_embd.weight", &[2, 3], 0, 0);
        let align = alignment as usize;
        while out.len() % align != 0 {
            out.push(0);
        }
        for i in 0..6u32 {
            out.extend_from_slice(&(i as f32).to_le_bytes());
        }
        out
    }

    #[test]
    fn parse_valid_and_config() {
        let bytes = small_valid(32);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.alignment, 32);
        assert_eq!(g.tensors().len(), 1);
        let t = g.tensor("token_embd.weight").unwrap();
        assert_eq!(t.dims, [2, 3, 0, 0]);
        assert_eq!(t.n_dims, 2);
        assert_eq!(t.ty, GgmlType::F32);
        assert_eq!(t.data.len(), 24);
        assert_eq!(t.n_elements(), 6);
        let m = t.as_matrix().unwrap();
        assert_eq!((m.rows(), m.cols()), (3, 2));
        // read f32 via compute
        assert_eq!(compute::read_f32(m.row(1), 0), 2.0);

        let cfg = LlamaConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.vocab_size, 3);
        assert_eq!(cfg.dim, 2);
        assert_eq!(cfg.hidden_dim, 4);
        assert_eq!(cfg.n_layers, 1);
        assert_eq!(cfg.n_heads, 1);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.head_dim, 2);
        assert_eq!(cfg.max_seq_len, 16);
        assert_eq!(cfg.rope_theta, 10000.0);
        assert_eq!(cfg.rms_eps, 1e-5);
        assert!(cfg.tied_embeddings);
        assert_eq!(g.metadata().len(), 10);
    }

    #[test]
    fn custom_alignment() {
        let bytes = small_valid(64);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(g.alignment, 64);
        assert_eq!(g.tensor("token_embd.weight").unwrap().data.len(), 24);
    }

    #[test]
    fn truncation_every_offset_errors_never_panics() {
        let bytes = small_valid(32);
        for len in 0..bytes.len() {
            let r = Gguf::parse(&bytes[..len], &Limits::default());
            assert!(r.is_err(), "len={len} parsed unexpectedly");
        }
        assert!(Gguf::parse(&bytes, &Limits::default()).is_ok());
    }

    #[test]
    fn corrupt_tensor_table_never_panics() {
        let bytes = small_valid(32);
        // flip every byte in header/KV/tensor-info region and ensure only Err.
        for i in 0..usize::min(bytes.len(), 300) {
            let mut b = bytes.clone();
            b[i] ^= 0xFF;
            let _ = Gguf::parse(&b, &Limits::default());
        }
    }

    #[test]
    fn rejects_bad_magic_version_and_duplicate_keys() {
        let mut b = small_valid(32);
        b[0] = b'X';
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::BadMagic
        );
        let mut b = small_valid(32);
        b[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(matches!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::UnsupportedVersion(4)
        ));
        // duplicate key
        let mut kv = Vec::new();
        push_str_kv(&mut kv, "general.architecture", "llama");
        push_str_kv(&mut kv, "general.architecture", "llama");
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&kv);
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::DuplicateKey
        );
    }

    #[test]
    fn limits_reject_oversized_counts() {
        let mut b = small_valid(32);
        b[8..16].copy_from_slice(&1_000_000u64.to_le_bytes());
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::LimitExceeded("tensors")
        );
        // oversized array length
        let mut kv = Vec::new();
        push_kv_header(&mut kv, "arr", VALUE_TYPE_ARRAY);
        kv.extend_from_slice(&VALUE_TYPE_FLOAT32.to_le_bytes());
        kv.extend_from_slice(&(u64::from(u32::MAX)).to_le_bytes());
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        let limits = Limits {
            max_array_len: 16,
            ..Limits::default()
        };
        assert_eq!(
            Gguf::parse(&b, &limits).unwrap_err(),
            GgufError::LimitExceeded("array_len")
        );
    }

    #[test]
    fn all_value_types_and_arrays() {
        let mut kv = Vec::new();
        let mut kvn: u64 = 0;
        macro_rules! add {
            ($key:expr, $ty:expr, $bytes:expr) => {{
                push_kv_header(&mut kv, $key, $ty);
                kv.extend_from_slice(&$bytes);
                kvn += 1;
            }};
        }
        add!("u8", VALUE_TYPE_UINT8, [7u8]);
        add!("i8", VALUE_TYPE_INT8, [(-3i8) as u8]);
        add!("u16", VALUE_TYPE_UINT16, 300u16.to_le_bytes());
        add!("i16", VALUE_TYPE_INT16, (-300i16).to_le_bytes());
        add!("u32", VALUE_TYPE_UINT32, 70_000u32.to_le_bytes());
        add!("i32", VALUE_TYPE_INT32, (-70_000i32).to_le_bytes());
        add!("f32", VALUE_TYPE_FLOAT32, 1.5f32.to_le_bytes());
        add!("bool", VALUE_TYPE_BOOL, [1u8]);
        add!("str", VALUE_TYPE_STRING, {
            let mut s = Vec::new();
            push_str(&mut s, "héllo");
            s
        });
        add!("u64", VALUE_TYPE_UINT64, 123456789u64.to_le_bytes());
        add!("i64", VALUE_TYPE_INT64, (-123456789i64).to_le_bytes());
        add!("f64", VALUE_TYPE_FLOAT64, 2.25f64.to_le_bytes());
        // int array
        push_kv_header(&mut kv, "iarr", VALUE_TYPE_ARRAY);
        kv.extend_from_slice(&VALUE_TYPE_INT32.to_le_bytes());
        kv.extend_from_slice(&3u64.to_le_bytes());
        for v in [-1i32, 0, 5] {
            kv.extend_from_slice(&v.to_le_bytes());
        }
        kvn += 1;
        // f32 array
        push_kv_header(&mut kv, "farr", VALUE_TYPE_ARRAY);
        kv.extend_from_slice(&VALUE_TYPE_FLOAT32.to_le_bytes());
        kv.extend_from_slice(&2u64.to_le_bytes());
        for v in [0.25f32, -4.0] {
            kv.extend_from_slice(&v.to_le_bytes());
        }
        kvn += 1;
        // string array
        push_str_array_kv(&mut kv, "sarr", &["a", "bc"]);
        kvn += 1;

        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&kvn.to_le_bytes());
        b.extend_from_slice(&kv);
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert!(matches!(g.get("u8"), Some(MetaValue::U8(7))));
        assert!(matches!(g.get("i8"), Some(MetaValue::I8(-3))));
        assert!(matches!(g.get("u16"), Some(MetaValue::U16(300))));
        assert!(matches!(g.get("i16"), Some(MetaValue::I16(-300))));
        assert!(matches!(g.get("u32"), Some(MetaValue::U32(70_000))));
        assert!(matches!(g.get("i32"), Some(MetaValue::I32(-70_000))));
        assert!(matches!(g.get("f32"), Some(MetaValue::F32(x)) if x == 1.5));
        assert!(matches!(g.get("bool"), Some(MetaValue::Bool(true))));
        assert!(matches!(g.get("str"), Some(MetaValue::Str("héllo"))));
        assert!(matches!(g.get("u64"), Some(MetaValue::U64(123456789))));
        assert!(matches!(g.get("i64"), Some(MetaValue::I64(-123456789))));
        assert!(matches!(g.get("f64"), Some(MetaValue::F64(x)) if x == 2.25));
        let Some(MetaValue::Array(a)) = g.get("iarr") else {
            panic!()
        };
        assert_eq!(a.int_at(0), Some(-1));
        assert_eq!(a.int_at(2), Some(5));
        assert_eq!(a.int_at(3), None);
        assert!(a.f32_at(0).is_none());
        let Some(MetaValue::Array(a)) = g.get("farr") else {
            panic!()
        };
        assert_eq!(a.f32_at(1), Some(-4.0));
        assert!(a.int_at(0).is_none());
        let Some(MetaValue::Array(a)) = g.get("sarr") else {
            panic!()
        };
        let strs: Vec<String> = a
            .strings()
            .unwrap()
            .map(|x| String::from(x.unwrap()))
            .collect();
        assert_eq!(strs, vec![String::from("a"), String::from("bc")]);
    }

    fn tensor_file(tensor_offset: u64, dims: [u64; 2], alignment: u32, data_len: usize) -> Vec<u8> {
        let mut kv = Vec::new();
        push_u32_kv(&mut kv, "general.alignment", alignment);
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        push_tensor_info(&mut b, "t", &dims, 0, tensor_offset);
        let align = alignment as usize;
        while b.len() % align != 0 {
            b.push(0);
        }
        b.resize(b.len() + data_len, 0);
        b
    }

    #[test]
    fn rope_dimension_optional_defaults_to_head_dim() {
        let bytes = small_valid_impl(32, false);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let cfg = LlamaConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.head_dim, 2);
    }

    #[test]
    fn n_elements_is_checked_and_ranges_must_not_overlap() {
        let empty: [u8; 0] = [];
        let t = TensorInfo {
            first_row: 0,
            name: "t",
            dims: [u64::MAX, 2, 0, 0],
            n_dims: 2,
            ty: GgmlType::F32,
            data: &empty,
            shard: 0,
            offset: 0,
        };
        assert_eq!(t.n_elements(), 0);

        fn two_tensor_file(off1: u64, off2: u64) -> Vec<u8> {
            let mut kv = Vec::new();
            push_u32_kv(&mut kv, "general.alignment", 32);
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&2u64.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&kv);
            push_tensor_info(&mut b, "a", &[2, 2], 0, off1);
            push_tensor_info(&mut b, "b", &[2, 2], 0, off2);
            while b.len() % 32 != 0 {
                b.push(0);
            }
            b.resize(b.len() + 64, 0);
            b
        }
        assert!(Gguf::parse(&two_tensor_file(0, 32), &Limits::default()).is_ok());
        assert_eq!(
            Gguf::parse(&two_tensor_file(0, 0), &Limits::default()).unwrap_err(),
            GgufError::TensorOutOfBounds
        );
    }

    #[test]
    fn tensor_offset_validation() {
        // dims [2,2] F32 = 16 bytes; offset 0 aligned works
        let ok = tensor_file(0, [2, 2], 32, 16);
        let g = Gguf::parse(&ok, &Limits::default()).unwrap();
        assert_eq!(g.tensor("t").unwrap().data.len(), 16);
        // misaligned offset
        let bad = tensor_file(4, [2, 2], 32, 32);
        assert_eq!(
            Gguf::parse(&bad, &Limits::default()).unwrap_err(),
            GgufError::MisalignedTensor
        );
        // out of bounds
        let bad = tensor_file(32, [2, 2], 32, 16);
        assert_eq!(
            Gguf::parse(&bad, &Limits::default()).unwrap_err(),
            GgufError::TensorOutOfBounds
        );
        // shape not multiple of block for quantized
        let mut kv = Vec::new();
        push_u32_kv(&mut kv, "general.alignment", 32);
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        push_tensor_info(&mut b, "t", &[17, 1], 8, 0); // Q8_0 cols 17
        while b.len() % 32 != 0 {
            b.push(0);
        }
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::BadTensorShape
        );
        // unsupported type
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_info(&mut b, "t", &[4], 99, 0);
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::UnsupportedTensorType { ggml_type: 99 }
        );
    }

    /// P231-FUZZ-1: an implausible layer count is rejected at config time,
    /// before model load reserves per-layer tables.
    #[test]
    fn config_rejects_implausible_block_count() {
        let mut b = small_valid_impl(32, false);
        let key = b"llama.block_count";
        let at = b.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 4;
        let at_limit = LLAMA_MAX_LAYERS as u32;
        b[at..at + 4].copy_from_slice(&at_limit.to_le_bytes());
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert_eq!(
            LlamaConfig::from_gguf(&g).unwrap().n_layers,
            LLAMA_MAX_LAYERS
        );
        b[at..at + 4].copy_from_slice(&(at_limit + 1).to_le_bytes());
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert_eq!(
            LlamaConfig::from_gguf(&g).unwrap_err(),
            GgufError::InvalidConfig("llama.block_count")
        );
        b[at..at + 4].copy_from_slice(&16_777_221u32.to_le_bytes());
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert!(LlamaConfig::from_gguf(&g).is_err());
    }

    #[test]
    fn config_rejects_other_architecture_and_missing_keys() {
        let mut kv = Vec::new();
        push_str_kv(&mut kv, "general.architecture", "gpt2");
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert_eq!(
            LlamaConfig::from_gguf(&g).unwrap_err(),
            GgufError::UnsupportedArchitecture
        );
        let mut kv = Vec::new();
        push_str_kv(&mut kv, "general.architecture", "llama");
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert!(matches!(
            LlamaConfig::from_gguf(&g),
            Err(GgufError::MissingKey(_))
        ));
    }

    #[test]
    fn sixty_four_bit_ranges_and_overflow_are_checked() {
        // 4 GiB offset must be rejected as out of file, not truncated to u32.
        let b = tensor_file((1u64 << 32) + 32, [2, 2], 32, 16);
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::TensorOutOfBounds
        );
        // Highest aligned u64 offset: data_start + offset overflows u64.
        let b = tensor_file(u64::MAX - 31, [2, 2], 32, 16);
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::TensorOutOfBounds
        );
        // Dimension product overflow (both orders; dims[0] is block-valid).
        for dims in [[u64::MAX, 2], [2, u64::MAX], [1 << 32, 1 << 32]] {
            let b = tensor_file(0, dims, 32, 16);
            assert_eq!(
                Gguf::parse(&b, &Limits::default()).unwrap_err(),
                GgufError::BadTensorShape,
                "dims {dims:?}"
            );
        }
        // Alignment with no padding helper (large/invalid values would loop or
        // divide by zero in `tensor_file`).
        fn aligned_header(alignment: u32) -> Vec<u8> {
            let mut kv = Vec::new();
            if alignment != 32 {
                push_u32_kv(&mut kv, "general.alignment", alignment);
            }
            let mut b = Vec::new();
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&kv);
            push_tensor_info(&mut b, "t", &[2, 2], 0, 0);
            b
        }
        // Huge alignment pushes the data section past the file (no wrap).
        let b = aligned_header(0x8000_0000);
        assert_eq!(
            Gguf::parse(&b, &Limits::default()).unwrap_err(),
            GgufError::Truncated
        );
        // Alignment must be a non-zero power of two.
        for bad in [0u32, 3, 24] {
            let b = aligned_header(bad);
            assert_eq!(
                Gguf::parse(&b, &Limits::default()).unwrap_err(),
                GgufError::InvalidConfig("general.alignment")
            );
        }
        // Checked alignment helper itself rejects overflow.
        assert_eq!(align_up(u64::MAX, 32), None);
        assert_eq!(align_up(u64::MAX, 1 << 63), None);
        assert_eq!(align_up(1 << 63, 1 << 63), Some(1 << 63));
        assert_eq!(align_up(33, 32), Some(64));
        // Checked element count helper reports overflow instead of a value.
        let empty: [u8; 0] = [];
        let t = TensorInfo {
            first_row: 0,
            name: "t",
            dims: [u64::MAX, 2, 0, 0],
            n_dims: 2,
            ty: GgmlType::F32,
            data: &empty,
            shard: 0,
            offset: 0,
        };
        assert_eq!(t.checked_n_elements(), None);
        assert_eq!(t.n_elements(), 0);
    }

    fn push_u16_kv(out: &mut Vec<u8>, key: &str, val: u16) {
        push_kv_header(out, key, VALUE_TYPE_UINT16);
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_i32_kv(out: &mut Vec<u8>, key: &str, val: i32) {
        push_kv_header(out, key, VALUE_TYPE_INT32);
        out.extend_from_slice(&val.to_le_bytes());
    }

    /// Build one shard of a split GGUF. Only shard 0 carries the original
    /// llama metadata, matching `llama.cpp` `gguf-split`.
    fn split_shard(no: u16, count: u16, total_tensors: i32, tensors: &[(&str, &[u64])]) -> Vec<u8> {
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        if no == 0 {
            push_str_kv(&mut kv, "general.architecture", "llama");
            push_str_array_kv(&mut kv, "tokenizer.ggml.tokens", &["<unk>", "a", "b"]);
            push_u32_kv(&mut kv, "llama.embedding_length", 2);
            push_u32_kv(&mut kv, "llama.feed_forward_length", 4);
            push_u32_kv(&mut kv, "llama.block_count", 1);
            push_u32_kv(&mut kv, "llama.attention.head_count", 1);
            push_u32_kv(&mut kv, "llama.attention.head_count_kv", 1);
            push_u32_kv(&mut kv, "llama.context_length", 16);
            push_f32_kv(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
            kv_count += 9;
        }
        push_u16_kv(&mut kv, "split.no", no);
        push_u16_kv(&mut kv, "split.count", count);
        push_i32_kv(&mut kv, "split.tensors.count", total_tensors);
        kv_count += 3;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut offset = 0u64;
        let mut offsets = Vec::new();
        for (name, dims) in tensors {
            push_tensor_info(&mut out, name, dims, 0, offset);
            let bytes: u64 = dims.iter().product::<u64>() * 4;
            offsets.push((offset, bytes));
            offset = align_up(offset + bytes, 32).unwrap();
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len() as u64;
        out.resize((data_start + offset) as usize, 0);
        for (i, (name, _)) in tensors.iter().enumerate() {
            let (off, bytes) = offsets[i];
            let tag = name.as_bytes().first().copied().unwrap_or(0);
            let start = (data_start + off) as usize;
            out[start] = tag;
            out[start + bytes as usize - 1] = tag;
        }
        out
    }

    #[test]
    fn shard_file_name_convention() {
        let parsed = parse_shard_file_name("smollm2-135m-q4_0-00002-of-00003.gguf").unwrap();
        assert_eq!(parsed.base, "smollm2-135m-q4_0");
        assert_eq!(parsed.index, 2);
        assert_eq!(parsed.count, 3);
        assert_eq!(
            shard_file_name(parsed.base, 2, 3).unwrap(),
            "smollm2-135m-q4_0-00002-of-00003.gguf"
        );
        assert!(parse_shard_file_name("plain.gguf").is_none());
        assert!(parse_shard_file_name("x-00000-of-00002.gguf").is_none());
        assert!(parse_shard_file_name("x-00003-of-00002.gguf").is_none());
        assert!(parse_shard_file_name("x-00001-of-00000.gguf").is_none());
        assert!(parse_shard_file_name("x-1-of-2.gguf").is_none());
        assert!(parse_shard_file_name("x-00001-of-0002.gguf").is_none());
        assert!(parse_shard_file_name("x-00001-of-00002.bin").is_none());
        assert!(shard_file_name("", 1, 2).is_none());
        assert!(shard_file_name("x", 0, 2).is_none());
    }

    #[test]
    fn parse_shards_combines_tensors_and_metadata_from_first_shard() {
        let s0 = split_shard(
            0,
            2,
            3,
            &[
                ("token_embd.weight", &[2, 3]),
                ("blk.0.attn_q.weight", &[2, 2]),
            ],
        );
        let s1 = split_shard(1, 2, 3, &[("output.weight", &[3, 2])]);
        let single = Gguf::parse(&s0, &Limits::default()).unwrap();
        assert_eq!(
            single.split_info().unwrap(),
            Some(SplitInfo {
                no: 0,
                count: 2,
                tensor_count: 3
            })
        );
        let g = Gguf::parse_shards(&[&s0, &s1], &Limits::default()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors().len(), 3);
        assert_eq!(g.tensor("token_embd.weight").unwrap().shard, 0);
        assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().shard, 0);
        let out = g.tensor("output.weight").unwrap();
        assert_eq!(out.shard, 1);
        assert_eq!(out.data.len(), 24);
        assert_eq!(out.data[0], b'o');
        assert_eq!(out.data[23], b'o');
        assert_eq!(g.tensor_location("output.weight"), Some((1, out.offset)));
        // Metadata only existed in shard 0 and must survive.
        let raw0 = Gguf::parse(&s0, &Limits::default()).unwrap();
        let cfg = LlamaConfig::from_gguf(&g).unwrap();
        assert_eq!(cfg.dim, 2);
        let raw_cfg = LlamaConfig::from_gguf(&raw0).unwrap();
        assert_eq!(cfg.vocab_size, raw_cfg.vocab_size);
        // A single shard without split metadata keeps the old 1-shard view.
        let plain = small_valid(32);
        let g1 = Gguf::parse_shards(&[&plain], &Limits::default()).unwrap();
        assert_eq!(g1.tensors().len(), 1);
        assert_eq!(g1.tensor("token_embd.weight").unwrap().shard, 0);
        assert!(g1.tensor("token_embd.weight").unwrap().offset > 0);
    }

    #[test]
    fn parse_shards_rejects_inconsistent_sets() {
        let a = split_shard(0, 2, 2, &[("a", &[2, 2])]);
        let b = split_shard(1, 2, 2, &[("b", &[2, 2])]);
        let limits = Limits::default();
        assert!(Gguf::parse_shards(&[&a, &b], &limits).is_ok());
        // Out of order shards.
        assert_eq!(
            Gguf::parse_shards(&[&b, &a], &limits).unwrap_err(),
            GgufError::InvalidSplit("shard_order")
        );
        // Wrong split.count in one shard.
        let b_bad_count = split_shard(1, 3, 2, &[("b", &[2, 2])]);
        assert_eq!(
            Gguf::parse_shards(&[&a, &b_bad_count], &limits).unwrap_err(),
            GgufError::InvalidSplit("split_count_mismatch")
        );
        // Missing split metadata on a non-first shard.
        let plain = small_valid(32);
        assert_eq!(
            Gguf::parse_shards(&[&a, &plain], &limits).unwrap_err(),
            GgufError::InvalidSplit("missing_split_metadata")
        );
        // Duplicate tensor name across shards.
        let b_dup = split_shard(1, 2, 2, &[("a", &[2, 2])]);
        assert_eq!(
            Gguf::parse_shards(&[&a, &b_dup], &limits).unwrap_err(),
            GgufError::InvalidSplit("duplicate_tensor")
        );
        // Declared total tensor count does not match the shards.
        let b_wrong_total = split_shard(1, 2, 3, &[("b", &[2, 2])]);
        assert_eq!(
            Gguf::parse_shards(&[&a, &b_wrong_total], &limits).unwrap_err(),
            GgufError::InvalidSplit("split_tensor_count_mismatch")
        );
        let a_wrong_total = split_shard(0, 2, 5, &[("a", &[2, 2])]);
        assert_eq!(
            Gguf::parse_shards(&[&a_wrong_total, &b], &limits).unwrap_err(),
            GgufError::InvalidSplit("split_tensor_count_mismatch")
        );
        // Single-shard files with split metadata must agree with the data.
        let one_bad = split_shard(0, 1, 2, &[("a", &[2, 2])]);
        assert_eq!(
            Gguf::parse_shards(&[&one_bad], &limits).unwrap_err(),
            GgufError::InvalidSplit("split_metadata_mismatch")
        );
        let one_ok = split_shard(0, 1, 1, &[("a", &[2, 2])]);
        assert!(Gguf::parse_shards(&[&one_ok], &limits).is_ok());
        assert_eq!(
            Gguf::parse_shards(&[], &limits).unwrap_err(),
            GgufError::InvalidSplit("no_shards")
        );
        // Incomplete split.* key set is rejected by split_info.
        let mut kv = Vec::new();
        push_u16_kv(&mut kv, "split.no", 0);
        let mut f = Vec::new();
        f.extend_from_slice(b"GGUF");
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        f.extend_from_slice(&1u64.to_le_bytes());
        f.extend_from_slice(&kv);
        let g = Gguf::parse(&f, &limits).unwrap();
        assert_eq!(
            g.split_info().unwrap_err(),
            GgufError::InvalidSplit("missing_split_metadata")
        );
    }

    // ------------------------------------------------------------ qwen35

    fn push_u64_kv(out: &mut Vec<u8>, key: &str, val: u64) {
        push_kv_header(out, key, VALUE_TYPE_UINT64);
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn push_bool_array_kv(out: &mut Vec<u8>, key: &str, vals: &[bool]) {
        push_kv_header(out, key, VALUE_TYPE_ARRAY);
        out.extend_from_slice(&VALUE_TYPE_BOOL.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.push(u8::from(v));
        }
    }
    fn push_i32_array_kv(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_kv_header(out, key, VALUE_TYPE_ARRAY);
        out.extend_from_slice(&VALUE_TYPE_INT32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    #[derive(Clone)]
    struct QwenSpec {
        dim: u64,
        hidden: u64,
        vocab: u64,
        n_layers_all: u64,
        nextn: u64,
        n_heads: u64,
        n_kv: u64,
        head_dim: u64,
        value_len: u64,
        rope_dims: u64,
        sections: Vec<i32>,
        theta: f32,
        eps: f32,
        ctx: u64,
        conv_kernel: u64,
        state: u64,
        groups: u64,
        v_heads: u64,
        inner: u64,
        recurrent: Option<Vec<bool>>,
        interval: Option<u64>,
        skip_key: Option<&'static str>,
        remove_tensor: Option<String>,
        override_tensor: Option<(String, Vec<u64>)>,
        write_output: bool,
    }

    impl QwenSpec {
        fn tiny() -> Self {
            Self {
                dim: 8,
                hidden: 16,
                vocab: 4,
                n_layers_all: 3,
                nextn: 1,
                n_heads: 2,
                n_kv: 1,
                head_dim: 4,
                value_len: 4,
                rope_dims: 4,
                sections: vec![1, 1, 0, 0],
                theta: 1e6,
                eps: 1e-6,
                ctx: 64,
                conv_kernel: 2,
                state: 4,
                groups: 2,
                v_heads: 2,
                inner: 8,
                recurrent: Some(vec![true, false, false]),
                interval: Some(4),
                skip_key: None,
                remove_tensor: None,
                override_tensor: None,
                write_output: false,
            }
        }

        fn meta_bytes(&self) -> Vec<u8> {
            fn add(kv: &mut Vec<u8>, count: &mut u64, enc: impl FnOnce(&mut Vec<u8>)) {
                enc(kv);
                *count += 1;
            }
            let mut kv = Vec::new();
            let mut count = 0u64;
            let skip = self.skip_key;
            if skip != Some("general.architecture") {
                add(&mut kv, &mut count, |b| {
                    push_str_kv(b, "general.architecture", "qwen35")
                });
            }
            let mut nums: Vec<(&'static str, u64)> = alloc::vec![
                ("qwen35.block_count", self.n_layers_all),
                ("qwen35.nextn_predict_layers", self.nextn),
                ("qwen35.embedding_length", self.dim),
                ("qwen35.feed_forward_length", self.hidden),
                ("qwen35.attention.head_count", self.n_heads),
                ("qwen35.attention.head_count_kv", self.n_kv),
                ("qwen35.attention.key_length", self.head_dim),
                ("qwen35.attention.value_length", self.value_len),
                ("qwen35.rope.dimension_count", self.rope_dims),
                ("qwen35.context_length", self.ctx),
                ("qwen35.ssm.conv_kernel", self.conv_kernel),
                ("qwen35.ssm.state_size", self.state),
                ("qwen35.ssm.group_count", self.groups),
                ("qwen35.ssm.time_step_rank", self.v_heads),
                ("qwen35.ssm.inner_size", self.inner),
            ];
            if let Some(interval) = self.interval {
                nums.push(("qwen35.full_attention_interval", interval));
            }
            for (key, v) in nums {
                if skip != Some(key) {
                    add(&mut kv, &mut count, |b| push_u64_kv(b, key, v));
                }
            }
            if skip != Some("qwen35.rope.dimension_sections") {
                add(&mut kv, &mut count, |b| {
                    push_i32_array_kv(b, "qwen35.rope.dimension_sections", &self.sections)
                });
            }
            if skip != Some("qwen35.rope.freq_base") {
                add(&mut kv, &mut count, |b| {
                    push_f32_kv(b, "qwen35.rope.freq_base", self.theta)
                });
            }
            if skip != Some("qwen35.attention.layer_norm_rms_epsilon") {
                add(&mut kv, &mut count, |b| {
                    push_f32_kv(b, "qwen35.attention.layer_norm_rms_epsilon", self.eps)
                });
            }
            if let Some(rec) = &self.recurrent {
                if skip != Some("qwen35.attention.recurrent_layers") {
                    add(&mut kv, &mut count, |b| {
                        push_bool_array_kv(b, "qwen35.attention.recurrent_layers", rec)
                    });
                }
            }
            if skip != Some("tokenizer.ggml.tokens") {
                let toks: Vec<&str> = (0..self.vocab).map(|_| "t").collect();
                add(&mut kv, &mut count, |b| {
                    push_str_array_kv(b, "tokenizer.ggml.tokens", &toks)
                });
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes()); // tensor count patched later
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&kv);
            out
        }

        fn tensor_shapes(&self) -> Vec<(String, Vec<u64>)> {
            let mut t: Vec<(String, Vec<u64>)> = Vec::new();
            t.push((
                String::from("token_embd.weight"),
                vec![self.dim, self.vocab],
            ));
            t.push((String::from("output_norm.weight"), vec![self.dim]));
            if self.write_output {
                t.push((String::from("output.weight"), vec![self.dim, self.vocab]));
            }
            let n_layers = (self.n_layers_all - self.nextn) as usize;
            let rec = self.recurrent.clone().unwrap_or_else(|| {
                let interval = self.interval.unwrap_or(4).max(1);
                (0..n_layers)
                    .map(|i| !(i as u64 + 1).is_multiple_of(interval))
                    .collect()
            });
            let key_dim = self.groups * self.state;
            let conv_channels = 2 * key_dim + self.inner;
            let qkv_rows = 2 * key_dim + 2 * self.inner;
            let attention_span = self.n_heads * self.head_dim;
            let kv_dim = self.n_kv * self.head_dim;
            for layer in 0..n_layers {
                let p = format!("blk.{layer}.");
                t.push((format!("{p}attn_norm.weight"), vec![self.dim]));
                t.push((format!("{p}post_attention_norm.weight"), vec![self.dim]));
                t.push((format!("{p}ffn_gate.weight"), vec![self.dim, self.hidden]));
                t.push((format!("{p}ffn_up.weight"), vec![self.dim, self.hidden]));
                t.push((format!("{p}ffn_down.weight"), vec![self.hidden, self.dim]));
                let is_rec = rec.get(layer).copied().unwrap_or(false);
                if is_rec {
                    t.push((format!("{p}attn_qkv_gate.weight"), vec![self.dim, qkv_rows]));
                    t.push((
                        format!("{p}ssm_conv1d.weight"),
                        vec![self.conv_kernel, conv_channels],
                    ));
                    t.push((format!("{p}ssm_a"), vec![self.v_heads]));
                    t.push((format!("{p}ssm_dt.bias"), vec![self.v_heads]));
                    t.push((
                        format!("{p}ssm_beta_alpha.weight"),
                        vec![self.dim, 2 * self.v_heads],
                    ));
                    t.push((format!("{p}ssm_norm.weight"), vec![self.state]));
                    t.push((format!("{p}ssm_out.weight"), vec![self.inner, self.dim]));
                } else {
                    t.push((
                        format!("{p}attn_q.weight"),
                        vec![self.dim, 2 * attention_span],
                    ));
                    t.push((format!("{p}attn_k.weight"), vec![self.dim, kv_dim]));
                    t.push((format!("{p}attn_v.weight"), vec![self.dim, kv_dim]));
                    t.push((format!("{p}attn_q_norm.weight"), vec![self.head_dim]));
                    t.push((format!("{p}attn_k_norm.weight"), vec![self.head_dim]));
                    t.push((
                        format!("{p}attn_output.weight"),
                        vec![attention_span, self.dim],
                    ));
                }
            }
            if let Some(remove) = &self.remove_tensor {
                t.retain(|(name, _)| name != remove);
            }
            if let Some((name, dims)) = &self.override_tensor {
                if let Some(entry) = t.iter_mut().find(|(n, _)| n == name) {
                    entry.1 = dims.clone();
                }
            }
            t
        }

        fn gguf_bytes(&self) -> Vec<u8> {
            let mut head = self.meta_bytes();
            let shapes = self.tensor_shapes();
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(shapes.len() as u64).to_le_bytes());
            // kv_count is already encoded at offset 16 in `head`.
            out.extend_from_slice(&head[16..]);
            let mut offset = 0u64;
            let mut datas = Vec::new();
            for (name, dims) in &shapes {
                push_tensor_info(&mut out, name, dims, 0, offset);
                let elems: u64 = dims.iter().product();
                datas.push(vec![0u8; (elems * 4) as usize]);
                offset += elems * 4;
                offset = (offset + 31) & !31;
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
            head.clear();
            out
        }
    }

    fn parse_qwen(spec: &QwenSpec) -> Result<Qwen35Config, GgufError> {
        let bytes = spec.gguf_bytes();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        Qwen35Config::from_gguf(&g)
    }

    #[test]
    fn qwen35_valid_config_and_header_view() {
        let spec = QwenSpec::tiny();
        let bytes = spec.gguf_bytes();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(ModelArch::detect(&g).unwrap(), ModelArch::Qwen35);
        let cfg = Qwen35Config::from_gguf(&g).unwrap();
        assert_eq!(cfg.vocab_size, 4);
        assert_eq!(cfg.dim, 8);
        assert_eq!(cfg.hidden_dim, 16);
        assert_eq!(cfg.n_layers, 2);
        assert_eq!(cfg.n_layers_all, 3);
        assert_eq!(cfg.n_heads, 2);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.head_dim, 4);
        assert_eq!(cfg.rope_dims, 4);
        assert_eq!(cfg.rope_sections, [1, 1, 0, 0]);
        assert_eq!(cfg.max_seq_len, 64);
        assert_eq!(cfg.ssm.conv_kernel, 2);
        assert_eq!(cfg.ssm.state_size, 4);
        assert_eq!(cfg.ssm.groups, 2);
        assert_eq!(cfg.ssm.v_heads, 2);
        assert_eq!(cfg.ssm.inner, 8);
        assert!(cfg.recurrent[0]);
        assert!(!cfg.recurrent[1]);
        assert!(!cfg.recurrent[2]);
        assert_eq!(cfg.attention_layers(), 1);
        assert!(cfg.tied_embeddings);

        // The header-only view (used by model-store's streaming inspector)
        // yields the exact same config.
        let headers: Vec<TensorHeader> = g
            .tensors()
            .iter()
            .map(|t| TensorHeader {
                name: t.name,
                dims: t.dims,
                n_dims: t.n_dims,
            })
            .collect();
        let from_header = qwen35_config_from_header(g.metadata(), &headers).unwrap();
        assert_eq!(from_header, cfg);

        let mut untied = spec.clone();
        untied.write_output = true;
        let cfg = parse_qwen(&untied).unwrap();
        assert!(!cfg.tied_embeddings);
        // LlamaConfig rejects qwen35 and Qwen35Config rejects llama.
        assert_eq!(
            LlamaConfig::from_gguf(&g).unwrap_err(),
            GgufError::UnsupportedArchitecture
        );
        let llama = small_valid(32);
        let gl = Gguf::parse(&llama, &Limits::default()).unwrap();
        assert_eq!(
            Qwen35Config::from_gguf(&gl).unwrap_err(),
            GgufError::UnsupportedArchitecture
        );
    }

    #[test]
    fn qwen35_missing_keys_and_wrong_types() {
        let required = [
            "general.architecture",
            "qwen35.block_count",
            "qwen35.nextn_predict_layers",
            "qwen35.embedding_length",
            "qwen35.feed_forward_length",
            "qwen35.attention.head_count",
            "qwen35.attention.head_count_kv",
            "qwen35.attention.key_length",
            "qwen35.attention.value_length",
            "qwen35.rope.dimension_count",
            "qwen35.rope.dimension_sections",
            "qwen35.rope.freq_base",
            "qwen35.attention.layer_norm_rms_epsilon",
            "qwen35.context_length",
            "qwen35.ssm.conv_kernel",
            "qwen35.ssm.state_size",
            "qwen35.ssm.group_count",
            "qwen35.ssm.time_step_rank",
            "qwen35.ssm.inner_size",
            "tokenizer.ggml.tokens",
        ];
        for key in required {
            let mut spec = QwenSpec::tiny();
            spec.skip_key = Some(key);
            let bytes = spec.meta_bytes();
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            assert_eq!(
                Qwen35Config::from_gguf(&g).unwrap_err(),
                GgufError::MissingKey(key),
                "key {key}"
            );
        }
        // Wrong architecture string.
        let mut kv = Vec::new();
        push_str_kv(&mut kv, "general.architecture", "llama");
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&kv);
        let g = Gguf::parse(&b, &Limits::default()).unwrap();
        assert_eq!(
            Qwen35Config::from_gguf(&g).unwrap_err(),
            GgufError::UnsupportedArchitecture
        );
        // Wrong rope sections length and wrong sections type.
        let mut spec = QwenSpec::tiny();
        spec.sections = vec![1, 1, 0];
        assert_eq!(
            parse_qwen(&spec).unwrap_err(),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
        let mut spec = QwenSpec::tiny();
        spec.sections = vec![1, -1, 0, 0];
        assert_eq!(
            parse_qwen(&spec).unwrap_err(),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
        // Malformed recurrent_layers (wrong length or wrong type).
        let mut spec = QwenSpec::tiny();
        spec.recurrent = Some(vec![true, false]);
        assert_eq!(
            parse_qwen(&spec).unwrap_err(),
            GgufError::InvalidConfig("qwen35.attention.recurrent_layers")
        );
    }

    #[test]
    fn qwen35_recurrent_fallback_and_metadata_validation() {
        // Fallback rule `(i + 1) % interval != 0` matches llama.cpp; the MTP
        // layer is not recurrent and is excluded from trunk validation.
        let mut spec = QwenSpec::tiny();
        spec.n_layers_all = 8;
        spec.nextn = 1;
        spec.recurrent = None;
        spec.interval = Some(4);
        let cfg = parse_qwen(&spec).unwrap();
        assert_eq!(cfg.n_layers, 7);
        assert_eq!(cfg.n_layers_all, 8);
        assert_eq!(cfg.attention_layers(), 1);
        assert_eq!(
            &cfg.recurrent[..7],
            &[true, true, true, false, true, true, true]
        );
        assert!(!cfg.recurrent[7]);
        // Same flags when the explicit array is present.
        let mut explicit = spec.clone();
        explicit.recurrent = Some(vec![true, true, true, false, true, true, true, false]);
        let cfg2 = parse_qwen(&explicit).unwrap();
        assert_eq!(cfg2, cfg);
        // Default interval is 4 when neither key is present.
        let mut no_interval = spec.clone();
        no_interval.interval = None;
        let cfg3 = parse_qwen(&no_interval).unwrap();
        assert_eq!(cfg3, cfg);

        // Validation failures (metadata-only Gguf: checked before tensors).
        let check = |f: &dyn Fn(&mut QwenSpec)| {
            let mut spec = QwenSpec::tiny();
            f(&mut spec);
            let bytes = spec.meta_bytes();
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            Qwen35Config::from_gguf(&g).unwrap_err()
        };
        assert_eq!(
            check(&|s| s.inner = 7),
            GgufError::InvalidConfig("qwen35.ssm.inner_size")
        );
        assert_eq!(
            check(&|s| s.groups = 3),
            GgufError::InvalidConfig("qwen35.ssm.group_count")
        );
        assert_eq!(
            check(&|s| {
                s.head_dim = 3;
                s.value_len = 3;
                s.rope_dims = 2;
            }),
            GgufError::InvalidConfig("qwen35.attention.key_length")
        );
        assert_eq!(
            check(&|s| s.value_len = 2),
            GgufError::InvalidConfig("qwen35.attention.value_length")
        );
        assert_eq!(
            check(&|s| s.rope_dims = 6),
            GgufError::InvalidConfig("qwen35.rope.dimension_count")
        );
        assert_eq!(
            check(&|s| s.rope_dims = 3),
            GgufError::InvalidConfig("qwen35.rope.dimension_count")
        );
        assert_eq!(
            check(&|s| {
                s.n_heads = 3;
                s.n_kv = 2;
            }),
            GgufError::InvalidConfig("qwen35.attention.head_count_kv")
        );
        assert_eq!(
            check(&|s| s.n_layers_all = 130),
            GgufError::InvalidConfig("qwen35.block_count")
        );
        assert_eq!(
            check(&|s| s.nextn = 4),
            GgufError::InvalidConfig("qwen35.nextn_predict_layers")
        );
        assert_eq!(
            check(&|s| s.recurrent = Some(vec![true, true, true])),
            GgufError::InvalidConfig("qwen35.attention.recurrent_layers")
        );
        // Checked arithmetic overflow: state_size * v_heads overflows usize.
        assert_eq!(
            check(&|s| {
                s.state = u64::MAX / 2 + 1;
                s.v_heads = 2;
                s.inner = 1;
            }),
            GgufError::InvalidConfig("qwen35.ssm.inner_size")
        );
        assert_eq!(
            check(&|s| s.theta = 0.0),
            GgufError::InvalidConfig("qwen35.rope.freq_base")
        );
        assert_eq!(
            check(&|s| s.eps = -1.0),
            GgufError::InvalidConfig("qwen35.attention.layer_norm_rms_epsilon")
        );
        assert_eq!(
            check(&|s| s.dim = 0),
            GgufError::InvalidConfig("zero dimension")
        );
    }

    #[test]
    fn qwen35_metadata_bounds_reject_malicious_values() {
        // Metadata-only parse: bounds must reject before tensor inspection or
        // any allocation sized by the rejected values.
        let meta_err = |f: &dyn Fn(&mut QwenSpec)| {
            let mut spec = QwenSpec::tiny();
            f(&mut spec);
            let bytes = spec.meta_bytes();
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            Qwen35Config::from_gguf(&g).unwrap_err()
        };

        // R-01: rope.dimension_sections bounded by rope_dims / 2.
        assert_eq!(
            meta_err(&|s| s.sections = vec![100, 100, 100, 100]),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
        assert_eq!(
            meta_err(&|s| s.sections = vec![i32::MAX, i32::MAX, 0, 0]),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
        assert_eq!(
            meta_err(&|s| s.sections = vec![2, 2, 0, 0]),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
        assert_eq!(
            meta_err(&|s| s.sections = vec![3, 0, 0, 0]),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );

        // R-02: block_count / nextn_predict_layers bounds.
        let huge = u64::MAX;
        assert_eq!(
            meta_err(&|s| {
                s.n_layers_all = huge;
                s.nextn = huge - 4;
                s.recurrent = None;
            }),
            GgufError::InvalidConfig("qwen35.block_count")
        );
        assert_eq!(
            meta_err(&|s| {
                s.n_layers_all = huge;
                s.nextn = huge - 1;
                s.recurrent = None;
            }),
            GgufError::InvalidConfig("qwen35.block_count")
        );
        assert_eq!(
            meta_err(&|s| s.n_layers_all = QWEN35_MAX_LAYERS_ALL as u64 + 1),
            GgufError::InvalidConfig("qwen35.block_count")
        );
        assert_eq!(
            meta_err(&|s| {
                s.n_layers_all = 3;
                s.nextn = 4;
            }),
            GgufError::InvalidConfig("qwen35.nextn_predict_layers")
        );

        // R-03: context_length plausibility bound.
        assert_eq!(
            meta_err(&|s| s.ctx = u64::MAX),
            GgufError::InvalidConfig("qwen35.context_length")
        );
        assert_eq!(
            meta_err(&|s| s.ctx = QWEN35_MAX_SEQ_LEN as u64 + 1),
            GgufError::InvalidConfig("qwen35.context_length")
        );
        let mut spec = QwenSpec::tiny();
        spec.ctx = QWEN35_MAX_SEQ_LEN as u64;
        assert_eq!(parse_qwen(&spec).unwrap().max_seq_len, QWEN35_MAX_SEQ_LEN);

        // Bounds hold for the header-only path too (no tensor payload).
        let mut spec = QwenSpec::tiny();
        spec.sections = vec![i32::MAX, i32::MAX, 0, 0];
        let bytes = spec.meta_bytes();
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(
            qwen35_config_from_header(g.metadata(), &[]).unwrap_err(),
            GgufError::InvalidConfig("qwen35.rope.dimension_sections")
        );
    }

    #[test]
    fn qwen35_tensor_shapes_are_validated() {
        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.0.attn_qkv_gate.weight".into(), vec![8, 31]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.0.ssm_conv1d.weight".into(), vec![2, 23]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.1.attn_q.weight".into(), vec![8, 8]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.1.attn_q_norm.weight".into(), vec![3]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.0.ffn_down.weight".into(), vec![8, 16]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.override_tensor = Some(("blk.0.ssm_norm.weight".into(), vec![8]));
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::BadTensorShape);

        let mut spec = QwenSpec::tiny();
        spec.remove_tensor = Some("blk.0.ssm_beta_alpha.weight".into());
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::MissingTensor);

        let mut spec = QwenSpec::tiny();
        spec.remove_tensor = Some("blk.1.attn_output.weight".into());
        assert_eq!(parse_qwen(&spec).unwrap_err(), GgufError::MissingTensor);

        // MTP layer (blk.2) tensors are ignored: a wrong shape or missing
        // MTP tensor does not affect trunk validation.
        let mut spec = QwenSpec::tiny();
        spec.n_layers_all = 3;
        spec.recurrent = Some(vec![true, false, false]);
        spec.override_tensor = Some(("blk.2.attn_q.weight".into(), vec![1, 1]));
        let _ = parse_qwen(&spec).unwrap();
    }

    #[test]
    fn qwen35_split_form_accepts_exactly_one_form() {
        let form = |present: &[&str]| qwen35_split_form(|n| present.contains(&n), "m", "a", "b");
        assert_eq!(form(&["m"]), Ok(false));
        assert_eq!(form(&["a", "b"]), Ok(true));
        for both in [&["m", "a"][..], &["m", "b"], &["m", "a", "b"]] {
            assert!(matches!(form(both), Err(GgufError::InvalidConfig(_))));
        }
        for missing in [&[][..], &["a"], &["b"]] {
            assert_eq!(form(missing), Err(GgufError::MissingTensor));
        }
    }

    #[test]
    fn qwen35_real_file_config() {
        extern crate std;
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/qwen3.5-0.8b-q4_0.gguf");
        let Ok(bytes) = std::fs::read(&path) else {
            std::eprintln!("skipping real qwen35 file test: {} missing", path.display());
            return;
        };
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(ModelArch::detect(&g).unwrap(), ModelArch::Qwen35);
        let cfg = Qwen35Config::from_gguf(&g).unwrap();
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.dim, 1024);
        assert_eq!(cfg.hidden_dim, 3584);
        assert_eq!(cfg.n_layers_all, 25);
        assert_eq!(cfg.n_layers, 24);
        assert_eq!(cfg.n_heads, 8);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rope_dims, 64);
        assert_eq!(cfg.rope_sections, [11, 11, 10, 0]);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
        assert_eq!(cfg.rms_eps, 1e-6);
        assert_eq!(cfg.max_seq_len, 262_144);
        assert_eq!(cfg.ssm.conv_kernel, 4);
        assert_eq!(cfg.ssm.state_size, 128);
        assert_eq!(cfg.ssm.groups, 16);
        assert_eq!(cfg.ssm.v_heads, 16);
        assert_eq!(cfg.ssm.inner, 2048);
        assert_eq!(cfg.attention_layers(), 6);
        assert_eq!(cfg.recurrent[..24].iter().filter(|r| **r).count(), 18);
        assert!(!cfg.recurrent[24]);
        for layer in 0..24 {
            assert_eq!(cfg.recurrent[layer], (layer + 1) % 4 != 0);
        }
        assert!(cfg.tied_embeddings);
    }
    fn granite_tiny_gguf(scalars: Option<(f32, f32, f32, f32)>, logit: Option<f32>) -> Vec<u8> {
        let dim = 4usize;
        let n_ff = 4usize;
        let n_expert = 2usize;
        let vocab = 2usize;
        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! add_kv {
            ($call:expr) => {{
                $call;
                kv_count += 1;
            }};
        }
        add_kv!(push_str_kv(&mut kv, "general.architecture", "granitemoe"));
        add_kv!(push_str_array_kv(
            &mut kv,
            "tokenizer.ggml.tokens",
            &["<unk>", "a"]
        ));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.block_count", 1));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.embedding_length", 4));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.feed_forward_length", 4));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.attention.head_count", 1));
        add_kv!(push_u32_kv(
            &mut kv,
            "granitemoe.attention.head_count_kv",
            1
        ));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.context_length", 16));
        add_kv!(push_f32_kv(&mut kv, "granitemoe.rope.freq_base", 10_000.0));
        add_kv!(push_f32_kv(
            &mut kv,
            "granitemoe.attention.layer_norm_rms_epsilon",
            1e-6
        ));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.expert_count", 2));
        add_kv!(push_u32_kv(&mut kv, "granitemoe.expert_used_count", 1));
        if let Some((embed, resid, attn, _)) = scalars {
            add_kv!(push_f32_kv(&mut kv, "granitemoe.embedding_scale", embed));
            add_kv!(push_f32_kv(&mut kv, "granitemoe.residual_scale", resid));
            add_kv!(push_f32_kv(&mut kv, "granitemoe.attention.scale", attn));
        }
        if let Some(v) = logit {
            add_kv!(push_f32_kv(&mut kv, "granitemoe.logit_scale", v));
        }
        let mut tensors: Vec<(String, Vec<u64>, usize)> = Vec::new();
        let mut push_tensor = |name: String, dims: Vec<u64>| {
            let elems: u64 = dims.iter().product();
            let bytes = (elems * 4) as usize;
            tensors.push((name, dims, bytes));
        };
        push_tensor("token_embd.weight".into(), vec![dim as u64, vocab as u64]);
        push_tensor("output_norm.weight".into(), vec![dim as u64]);
        let names = [
            ("attn_norm.weight", vec![dim as u64]),
            ("ffn_norm.weight", vec![dim as u64]),
            ("attn_q.weight", vec![dim as u64, dim as u64]),
            ("attn_k.weight", vec![dim as u64, dim as u64]),
            ("attn_v.weight", vec![dim as u64, dim as u64]),
            ("attn_output.weight", vec![dim as u64, dim as u64]),
            ("ffn_gate_inp.weight", vec![dim as u64, n_expert as u64]),
            (
                "ffn_gate_exps.weight",
                vec![dim as u64, n_ff as u64, n_expert as u64],
            ),
            (
                "ffn_up_exps.weight",
                vec![dim as u64, n_ff as u64, n_expert as u64],
            ),
            (
                "ffn_down_exps.weight",
                vec![n_ff as u64, dim as u64, n_expert as u64],
            ),
        ];
        for (name, dims) in names {
            push_tensor(format!("blk.0.{name}"), dims);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut offsets = Vec::new();
        let mut data_len = 0usize;
        for (_, _, bytes) in &tensors {
            data_len = data_len.div_ceil(32) * 32;
            offsets.push(data_len as u64);
            data_len += bytes;
        }
        for (i, (name, dims, _)) in tensors.iter().enumerate() {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offsets[i].to_le_bytes());
        }
        let data_start = out.len().div_ceil(32) * 32;
        out.resize(data_start + data_len, 0);
        out
    }

    #[test]
    fn granite_moe_config_header_matches_full_gguf_and_defaults() {
        // Absent embedding/residual/attention scales default to raw 0.0
        // (effective 1.0 / 1/sqrt(head_dim)); logit_scale is required.
        let bytes = granite_tiny_gguf(None, Some(1.08));
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(ModelArch::detect(&g).unwrap(), ModelArch::GraniteMoe);
        let cfg = GraniteMoeConfig::from_gguf(&g).unwrap();
        let headers: Vec<TensorHeader<'_>> = g
            .tensors()
            .iter()
            .map(|t| TensorHeader {
                name: t.name,
                dims: t.dims,
                n_dims: t.n_dims,
            })
            .collect();
        let header_cfg = granite_moe_config_from_header(g.metadata(), &headers).unwrap();
        assert_eq!(header_cfg, cfg);
        assert_eq!(cfg.dim, 4);
        assert_eq!(cfg.hidden_dim, 4);
        assert_eq!(cfg.n_layers, 1);
        assert_eq!(cfg.n_expert, 2);
        assert_eq!(cfg.n_expert_used, 1);
        assert_eq!(cfg.n_ff_shexp, 0);
        assert_eq!(cfg.embedding_scale, 1.0);
        assert_eq!(cfg.residual_scale, 1.0);
        assert_eq!(cfg.attention_scale, 0.5);
        assert_eq!(cfg.logit_scale, 1.08f32);
        assert!(cfg.tied_embeddings);

        let bytes = granite_tiny_gguf(Some((2.0, 0.25, 0.5, 0.0)), Some(6.0));
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let cfg = GraniteMoeConfig::from_gguf(&g).unwrap();
        let headers: Vec<TensorHeader<'_>> = g
            .tensors()
            .iter()
            .map(|t| TensorHeader {
                name: t.name,
                dims: t.dims,
                n_dims: t.n_dims,
            })
            .collect();
        assert_eq!(
            granite_moe_config_from_header(g.metadata(), &headers).unwrap(),
            cfg
        );
        assert_eq!(cfg.embedding_scale, 2.0);
        assert_eq!(cfg.residual_scale, 0.25);
        assert_eq!(cfg.attention_scale, 0.5);
        assert_eq!(cfg.logit_scale, 6.0);
    }

    #[test]
    fn granite_moe_config_rejects_missing_or_zero_logit_scale() {
        let bytes = granite_tiny_gguf(None, None);
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(
            GraniteMoeConfig::from_gguf(&g).unwrap_err(),
            GgufError::MissingKey("granitemoe.logit_scale")
        );
        let bytes = granite_tiny_gguf(None, Some(0.0));
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        assert_eq!(
            GraniteMoeConfig::from_gguf(&g).unwrap_err(),
            GgufError::InvalidConfig("granitemoe.logit_scale")
        );
    }

    #[test]
    fn granite_moe_rejects_implausible_block_count() {
        let bytes = granite_tiny_gguf(Some((1.0, 1.0, 1.0, 1.0)), Some(1.08));
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let base_meta = g.metadata().to_vec();
        let headers: Vec<TensorHeader<'_>> = g
            .tensors()
            .iter()
            .map(|t| TensorHeader {
                name: t.name,
                dims: t.dims,
                n_dims: t.n_dims,
            })
            .collect();
        for layers in [0u64, LLAMA_MAX_LAYERS as u64 + 1, 16_777_221] {
            let mut meta = base_meta.clone();
            meta.iter_mut()
                .find(|(k, _)| *k == "granitemoe.block_count")
                .expect("block_count present")
                .1 = MetaValue::U64(layers);
            assert_eq!(
                granite_moe_config_from_header(&meta, &headers).unwrap_err(),
                GgufError::InvalidConfig("granitemoe.block_count"),
                "{layers} layers"
            );
        }
    }

    #[test]
    fn granite_moe_header_rejects_hostile_values_and_dimensions() {
        let bytes = granite_tiny_gguf(Some((1.0, 1.0, 1.0, 1.0)), Some(1.08));
        let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let base_meta = g.metadata().to_vec();
        let base_headers: Vec<TensorHeader<'_>> = g
            .tensors()
            .iter()
            .map(|t| TensorHeader {
                name: t.name,
                dims: t.dims,
                n_dims: t.n_dims,
            })
            .collect();
        assert!(granite_moe_config_from_header(&base_meta, &base_headers).is_ok());

        macro_rules! meta_err {
            ($key:expr, $val:expr) => {{
                let mut meta = base_meta.clone();
                let slot = meta
                    .iter_mut()
                    .find(|(k, _)| *k == $key)
                    .expect("metadata key present");
                slot.1 = $val;
                granite_moe_config_from_header(&meta, &base_headers).unwrap_err()
            }};
        }

        for key in [
            "granitemoe.embedding_scale",
            "granitemoe.residual_scale",
            "granitemoe.attention.scale",
            "granitemoe.logit_scale",
        ] {
            assert_eq!(
                meta_err!(key, MetaValue::F32(f32::NAN)),
                GgufError::InvalidConfig(key)
            );
            assert_eq!(
                meta_err!(key, MetaValue::F64(f64::INFINITY)),
                GgufError::InvalidConfig(key)
            );
            assert_eq!(
                meta_err!(key, MetaValue::F32(-0.5)),
                GgufError::InvalidConfig(key)
            );
            assert_eq!(
                meta_err!(key, MetaValue::Bool(true)),
                GgufError::WrongKeyType(key)
            );
            assert_eq!(
                meta_err!(key, MetaValue::Str("1.0")),
                GgufError::WrongKeyType(key)
            );
        }

        for (key, value) in [
            ("granitemoe.expert_count", 0u64),
            ("granitemoe.expert_count", 1025),
            ("granitemoe.expert_used_count", 0),
            ("granitemoe.expert_used_count", 3),
            ("granitemoe.context_length", 0),
        ] {
            assert_eq!(
                meta_err!(key, MetaValue::U64(value)),
                GgufError::InvalidConfig(key),
                "{key}={value}"
            );
        }
        for value in [GRANITEMOE_MAX_SEQ_LEN as u64 + 1, u64::MAX] {
            let key = "granitemoe.context_length";
            assert_eq!(
                meta_err!(key, MetaValue::U64(value)),
                GgufError::OutOfRange {
                    key,
                    value,
                    max: GRANITEMOE_MAX_SEQ_LEN as u64,
                }
            );
        }
        assert_eq!(
            meta_err!("granitemoe.expert_count", MetaValue::Str("2")),
            GgufError::WrongKeyType("granitemoe.expert_count")
        );
        assert_eq!(
            meta_err!("granitemoe.embedding_length", MetaValue::Str("4")),
            GgufError::WrongKeyType("granitemoe.embedding_length")
        );

        // The plausibility bound itself is accepted.
        let mut meta = base_meta.clone();
        meta.iter_mut()
            .find(|(k, _)| *k == "granitemoe.context_length")
            .unwrap()
            .1 = MetaValue::U64(GRANITEMOE_MAX_SEQ_LEN as u64);
        assert_eq!(
            granite_moe_config_from_header(&meta, &base_headers)
                .unwrap()
                .max_seq_len,
            GRANITEMOE_MAX_SEQ_LEN
        );

        // Header-only dim overflow, wrong order, mismatched expert stacks and
        // wrong rank all fail with BadTensorShape.
        let mut headers = base_headers.clone();
        headers
            .iter_mut()
            .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
            .unwrap()
            .dims = [u64::MAX, u64::MAX, 2, 0];
        assert_eq!(
            granite_moe_config_from_header(&base_meta, &headers).unwrap_err(),
            GgufError::BadTensorShape
        );
        for (name, dims) in [
            ("blk.0.ffn_gate_exps.weight", [4, 2, 4, 0]),
            ("blk.0.ffn_up_exps.weight", [4, 2, 4, 0]),
            ("blk.0.ffn_down_exps.weight", [4, 2, 4, 0]),
        ] {
            let mut headers = base_headers.clone();
            headers.iter_mut().find(|t| t.name == name).unwrap().dims = dims;
            assert_eq!(
                granite_moe_config_from_header(&base_meta, &headers).unwrap_err(),
                GgufError::BadTensorShape,
                "{name} dims {dims:?}"
            );
        }
        let mut headers = base_headers.clone();
        headers
            .iter_mut()
            .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
            .unwrap()
            .n_dims = 2;
        assert_eq!(
            granite_moe_config_from_header(&base_meta, &headers).unwrap_err(),
            GgufError::BadTensorShape
        );
    }
}
