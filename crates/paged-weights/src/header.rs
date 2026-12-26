//! Header-only GGUF metadata: tensor descriptors, shard geometry and config
//! extraction through a bounded 64 KiB read window.
//!
//! Never reads a tensor byte. Header arrays (tokenizer vocabulary, scores)
//! are skipped by advancing the read position; only small fixed arrays needed
//! by config validation are retained.

use crate::{map_read_error, PagedError};
use alloc::string::String;
use alloc::vec::Vec;
use compute::GgmlType;
use core::fmt;
use core::mem::size_of;
use model_format::{
    granite_moe_config_from_header, llama_config_from_header, qwen35_config_from_header, GgufError,
    GraniteMoeConfig, LlamaConfig, MetaArray, MetaValue, Qwen35Config, TensorHeader,
};
use storage_api::{FileStore, StorageError};

/// Maximum header read window / single read request.
pub const HEADER_CHUNK: usize = 64 * 1024;
/// Minimum encoded KV entry size (key length prefix + 1-byte key + type + 1-byte value).
pub const MIN_KV_BYTES: u64 = 13;
/// Minimum encoded tensor info size (name prefix + 1-byte name + ndims + 1 dim + type + offset).
pub const MIN_TENSOR_BYTES: u64 = 32;
const RETAIN_ARRAY_BYTES: u64 = 4096;

/// Bounds for untrusted headers (mirrors `model_store::InspectLimits`).
#[derive(Clone, Copy, Debug)]
pub struct HeaderLimits {
    pub max_tensors: u64,
    pub max_metadata_kv: u64,
    pub max_string_len: u64,
    pub max_array_len: u64,
    /// Highest file offset the header (KV + tensor infos) may extend to.
    pub max_header_bytes: u64,
    /// Maximum `read_exact_at` request size and window capacity (capped at 64 KiB).
    pub chunk: usize,
}

impl Default for HeaderLimits {
    fn default() -> Self {
        Self {
            max_tensors: 65_536,
            max_metadata_kv: 65_536,
            max_string_len: 1 << 20,
            max_array_len: 1 << 22,
            max_header_bytes: 64 << 20,
            chunk: HEADER_CHUNK,
        }
    }
}

/// Exact-access shard source. One shard per index; a single-file model is one
/// shard. `read_exact_at` must fill `buf` exactly; short reads/EOF return
/// `StorageError::Corrupt(crate::SHORT_READ)` (mapped to [`PagedError::Truncated`]).
pub trait ShardStore {
    /// Number of shards (>= 1 for a valid model).
    fn shard_count(&self) -> u32;
    /// Total size in bytes of `shard`.
    fn size(&mut self, shard: u32) -> Result<u64, StorageError>;
    /// Fill `buf` exactly from `shard` at `offset`; never crosses a shard boundary.
    fn read_exact_at(
        &mut self,
        shard: u32,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), StorageError>;
}

/// `storage_api::FileStore` adapter over split shard paths in index order.
pub struct FileStoreShards<'a> {
    store: &'a mut dyn FileStore,
    paths: Vec<String>,
}

impl fmt::Debug for FileStoreShards<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileStoreShards")
            .field("paths", &self.paths)
            .finish_non_exhaustive()
    }
}

impl<'a> FileStoreShards<'a> {
    pub fn new(store: &'a mut dyn FileStore, paths: Vec<String>) -> Self {
        Self { store, paths }
    }

    pub fn paths(&self) -> &[String] {
        &self.paths
    }

    pub fn store(&self) -> &dyn FileStore {
        self.store
    }
}

impl ShardStore for FileStoreShards<'_> {
    fn shard_count(&self) -> u32 {
        u32::try_from(self.paths.len()).unwrap_or(u32::MAX)
    }

    fn size(&mut self, shard: u32) -> Result<u64, StorageError> {
        let path = self
            .paths
            .get(shard as usize)
            .ok_or(StorageError::BadPath)?;
        self.store.size(path)
    }

    fn read_exact_at(
        &mut self,
        shard: u32,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), StorageError> {
        let path = self
            .paths
            .get(shard as usize)
            .ok_or(StorageError::BadPath)?;
        let mut done = 0usize;
        while done < buf.len() {
            let pos = offset
                .checked_add(done as u64)
                .ok_or(StorageError::Corrupt(crate::SHORT_READ))?;
            let n = self.store.read_at(path, pos, &mut buf[done..])?;
            if n == 0 || n > buf.len() - done {
                return Err(StorageError::Corrupt(crate::SHORT_READ));
            }
            done += n;
        }
        Ok(())
    }
}

/// Token id inside a [`HeaderModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(pub u32);

/// 2-D matrix geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixDesc {
    pub rows: u32,
    pub cols: u32,
    pub ty: GgmlType,
    pub row_bytes: u32,
}

/// 3-D expert-stack geometry (`ffn_*_exps` style tensors).
///
/// GGUF dims are `[cols, rows, n_expert]`: each expert is a contiguous 2-D
/// slice of `rows × cols` bytes `[e * slice_bytes, (e + 1) * slice_bytes)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertMatrixDesc {
    pub n_expert: u32,
    /// Rows per expert slice (`dims[1]`).
    pub rows: u32,
    /// Contiguous input columns (`dims[0]`).
    pub cols: u32,
    pub ty: GgmlType,
    pub row_bytes: u32,
    /// Bytes in one expert slice (`rows * row_bytes`).
    pub slice_bytes: u64,
}

/// Header-only descriptor of one tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub name: String,
    /// GGUF order: `dims[0]` is contiguous (columns), `dims[1]` rows for 2-D.
    pub dims: [u64; 4],
    pub n_dims: u8,
    pub ty: GgmlType,
    pub shard: u32,
    /// Absolute byte offset inside `shard`.
    pub offset: u64,
    pub len: u64,
    /// `None` for non-2-D/3-D tensors; validated whole blocks otherwise.
    pub row_bytes: Option<u64>,
    /// `Some(rows * row_bytes)` geometry for 2-D tensors.
    pub matrix: Option<MatrixDesc>,
}

#[derive(Clone, Debug)]
enum OwnedVal {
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
    Str(String),
    Array {
        elem_type: u32,
        len: usize,
        raw: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
struct OwnedMeta {
    key: String,
    val: OwnedVal,
}

impl OwnedVal {
    fn as_meta(&self) -> MetaValue<'_> {
        match self {
            Self::U8(v) => MetaValue::U8(*v),
            Self::I8(v) => MetaValue::I8(*v),
            Self::U16(v) => MetaValue::U16(*v),
            Self::I16(v) => MetaValue::I16(*v),
            Self::U32(v) => MetaValue::U32(*v),
            Self::I32(v) => MetaValue::I32(*v),
            Self::U64(v) => MetaValue::U64(*v),
            Self::I64(v) => MetaValue::I64(*v),
            Self::F32(v) => MetaValue::F32(*v),
            Self::F64(v) => MetaValue::F64(*v),
            Self::Bool(v) => MetaValue::Bool(*v),
            Self::Str(v) => MetaValue::Str(v.as_str()),
            Self::Array {
                elem_type,
                len,
                raw,
            } => MetaValue::Array(MetaArray {
                elem_type: *elem_type,
                len: *len,
                raw: raw.as_slice(),
            }),
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            Self::I8(v) if *v >= 0 => Some(*v as u64),
            Self::I16(v) if *v >= 0 => Some(*v as u64),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
}

/// Header-only view: descriptors + shard-0 metadata + shard geometry.
/// Never holds tensor data.
#[derive(Debug)]
pub struct HeaderModel {
    descriptors: Vec<TensorDesc>,
    /// 3-D expert-stack descriptors as `(tensor_id, desc)` sorted by tensor
    /// id (stored out-of-line so 2-D/1-D descriptor size and metadata
    /// footprint stay unchanged).
    experts: Vec<(u32, ExpertMatrixDesc)>,
    /// Indices into `descriptors`, sorted by tensor name.
    name_order: Vec<u32>,
    metadata: Vec<OwnedMeta>,
    shard_sizes: Vec<u64>,
    version: u32,
    alignment: u64,
    metadata_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitInfo {
    no: u16,
    count: u16,
    tensor_count: i32,
}

struct PendingTensor {
    name: String,
    dims: [u64; 4],
    n_dims: u32,
    ty: GgmlType,
    rel_offset: u64,
    len: u64,
    row_bytes: Option<u64>,
    matrix: Option<MatrixDesc>,
    expert: Option<ExpertMatrixDesc>,
}

struct ParsedShard {
    version: u32,
    alignment: u64,
    metadata: Vec<OwnedMeta>,
    tensors: Vec<TensorDesc>,
    experts: Vec<(u32, ExpertMatrixDesc)>,
    split: Option<SplitInfo>,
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

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

fn meta_get<'a>(meta: &'a [OwnedMeta], key: &str) -> Option<&'a OwnedVal> {
    meta.iter().find(|m| m.key == key).map(|m| &m.val)
}

fn split_info_of(meta: &[OwnedMeta]) -> Result<Option<SplitInfo>, PagedError> {
    let no = meta_get(meta, "split.no");
    let count = meta_get(meta, "split.count");
    let tensors = meta_get(meta, "split.tensors.count");
    if no.is_none() && count.is_none() && tensors.is_none() {
        return Ok(None);
    }
    let (Some(no), Some(count), Some(tensors)) = (no, count, tensors) else {
        return Err(PagedError::Split("missing_split_metadata"));
    };
    let no = u16::try_from(no.as_u64().ok_or(PagedError::Split("split.no"))?)
        .map_err(|_| PagedError::Split("split.no"))?;
    let count = u16::try_from(count.as_u64().ok_or(PagedError::Split("split.count"))?)
        .map_err(|_| PagedError::Split("split.count"))?;
    if count == 0 || no >= count {
        return Err(PagedError::Split("split.no"));
    }
    let tensor_count = i32::try_from(
        tensors
            .as_u64()
            .ok_or(PagedError::Split("split.tensors.count"))?,
    )
    .map_err(|_| PagedError::Split("split.tensors.count"))?;
    Ok(Some(SplitInfo {
        no,
        count,
        tensor_count,
    }))
}

struct HeaderWindow<'a> {
    store: &'a mut dyn ShardStore,
    shard: u32,
    file_size: u64,
    max_header: u64,
    buf: Vec<u8>,
    start: u64,
    valid: usize,
    pos: u64,
    reserve: u64,
}

impl<'a> HeaderWindow<'a> {
    fn new(
        store: &'a mut dyn ShardStore,
        shard: u32,
        file_size: u64,
        limits: &HeaderLimits,
    ) -> Result<Self, PagedError> {
        let cap = limits.chunk.clamp(1, HEADER_CHUNK) as u64;
        let want = if file_size == 0 {
            0
        } else {
            file_size.min(cap).min(limits.max_header_bytes.max(1)) as usize
        };
        let mut buf = Vec::new();
        buf.try_reserve_exact(want)
            .map_err(|_| PagedError::AllocFailed {
                needed: want as u64,
            })?;
        buf.resize(want, 0);
        Ok(Self {
            store,
            shard,
            file_size,
            max_header: limits.max_header_bytes,
            buf,
            start: 0,
            valid: 0,
            pos: 0,
            reserve: 0,
        })
    }

    fn set_reserve(&mut self, reserve: u64) {
        self.reserve = reserve;
    }

    fn read_limit(&self, pos: u64, n: usize) -> u64 {
        pos.saturating_add(self.reserve.max(n as u64))
            .min(self.max_header)
            .min(self.file_size)
    }

    fn skip(&mut self, n: u64) -> Result<(), PagedError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(PagedError::BadHeader("header truncation"))?;
        if end > self.file_size {
            return Err(PagedError::Truncated {
                shard: self.shard,
                offset: self.pos,
                wanted: n,
                got: self.file_size.saturating_sub(self.pos),
            });
        }
        if end > self.max_header {
            return Err(PagedError::BadHeader("header too large"));
        }
        self.pos = end;
        Ok(())
    }

    fn read_into(&mut self, dst: &mut [u8]) -> Result<(), PagedError> {
        if dst.is_empty() {
            return Ok(());
        }
        let offset = self.pos;
        let limit = self.read_limit(offset, dst.len());
        self.skip(dst.len() as u64)?;
        let mut done = 0usize;
        while done < dst.len() {
            let pos = offset + done as u64;
            let cached = self.valid != 0
                && pos >= self.start
                && pos < self.start.saturating_add(self.valid as u64);
            if !cached {
                self.refill(pos, limit)?;
            }
            let within = (pos - self.start) as usize;
            let take = (dst.len() - done).min(self.valid - within);
            dst[done..done + take].copy_from_slice(&self.buf[within..within + take]);
            done += take;
        }
        Ok(())
    }

    fn refill(&mut self, pos: u64, limit: u64) -> Result<(), PagedError> {
        let cap = self.buf.len() as u64;
        if cap == 0 {
            return Err(PagedError::Truncated {
                shard: self.shard,
                offset: pos,
                wanted: 1,
                got: 0,
            });
        }
        let aligned = (pos / cap) * cap;
        let max_end = aligned.saturating_add(cap).min(self.file_size).min(limit);
        if max_end <= aligned {
            return Err(PagedError::Truncated {
                shard: self.shard,
                offset: pos,
                wanted: 1,
                got: self.file_size.saturating_sub(pos),
            });
        }
        let len = (max_end - aligned) as usize;
        self.store
            .read_exact_at(self.shard, aligned, &mut self.buf[..len])
            .map_err(|e| map_read_error(self.shard, aligned, len, e))?;
        self.start = aligned;
        self.valid = len;
        Ok(())
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], PagedError> {
        let mut out = [0u8; N];
        self.read_into(&mut out)?;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, PagedError> {
        Ok(self.take::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, PagedError> {
        let b = self.take::<2>()?;
        Ok(u16::from_le_bytes(b))
    }

    fn u32(&mut self) -> Result<u32, PagedError> {
        let b = self.take::<4>()?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, PagedError> {
        let b = self.take::<8>()?;
        Ok(u64::from_le_bytes(b))
    }

    fn string(&mut self, limits: &HeaderLimits) -> Result<String, PagedError> {
        let len = self.u64()?;
        if len > limits.max_string_len {
            return Err(PagedError::BadHeader("string_len"));
        }
        let n = usize::try_from(len).map_err(|_| PagedError::BadHeader("string_len"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(n)
            .map_err(|_| PagedError::AllocFailed { needed: len })?;
        bytes.resize(n, 0);
        self.read_into(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| PagedError::BadHeader("invalid utf8"))
    }

    fn skip_string(&mut self, limits: &HeaderLimits) -> Result<(), PagedError> {
        let len = self.u64()?;
        if len > limits.max_string_len {
            return Err(PagedError::BadHeader("string_len"));
        }
        self.skip(len)
    }

    /// A string array's elements as stored (`u64` length, bytes), for keys
    /// whose values are read back after parsing.
    fn string_array(&mut self, len: usize, limits: &HeaderLimits) -> Result<Vec<u8>, PagedError> {
        let mut raw = Vec::new();
        for _ in 0..len {
            let n = self.u64()?;
            if n > limits.max_string_len {
                return Err(PagedError::BadHeader("string_len"));
            }
            let n = usize::try_from(n).map_err(|_| PagedError::BadHeader("string_len"))?;
            let start = raw.len() + 8;
            raw.try_reserve(8 + n)
                .map_err(|_| PagedError::AllocFailed {
                    needed: (start + n) as u64,
                })?;
            raw.extend_from_slice(&(n as u64).to_le_bytes());
            raw.resize(start + n, 0);
            self.read_into(&mut raw[start..])?;
        }
        Ok(raw)
    }

    /// `keep` retains array contents whatever their size or element type;
    /// otherwise string arrays and large arrays keep only their length.
    fn value(&mut self, limits: &HeaderLimits, keep: bool) -> Result<OwnedVal, PagedError> {
        let ty = self.u32()?;
        Ok(match ty {
            0 => OwnedVal::U8(self.u8()?),
            1 => OwnedVal::I8(self.u8()? as i8),
            2 => OwnedVal::U16(self.u16()?),
            3 => OwnedVal::I16(self.u16()? as i16),
            4 => OwnedVal::U32(self.u32()?),
            5 => OwnedVal::I32(self.u32()? as i32),
            6 => OwnedVal::F32(f32::from_bits(self.u32()?)),
            7 => OwnedVal::Bool(self.u8()? != 0),
            8 => OwnedVal::Str(self.string(limits)?),
            9 => {
                let elem_type = self.u32()?;
                let len_u64 = self.u64()?;
                if len_u64 > limits.max_array_len {
                    return Err(PagedError::BadHeader("array_len"));
                }
                let len =
                    usize::try_from(len_u64).map_err(|_| PagedError::BadHeader("array_len"))?;
                if elem_type == 8 && keep {
                    OwnedVal::Array {
                        elem_type,
                        len,
                        raw: self.string_array(len, limits)?,
                    }
                } else if elem_type == 8 {
                    for _ in 0..len {
                        self.skip_string(limits)?;
                    }
                    OwnedVal::Array {
                        elem_type,
                        len,
                        raw: Vec::new(),
                    }
                } else if let Some(size) = fixed_elem_size(elem_type) {
                    let total = (len as u64)
                        .checked_mul(size)
                        .ok_or(PagedError::BadHeader("array_len"))?;
                    if keep || total <= RETAIN_ARRAY_BYTES {
                        // Do not allocate for more than the header may hold.
                        if total > limits.max_header_bytes {
                            return Err(PagedError::BadHeader("array_len"));
                        }
                        let n = total as usize;
                        let mut raw = Vec::new();
                        raw.try_reserve_exact(n)
                            .map_err(|_| PagedError::AllocFailed { needed: total })?;
                        raw.resize(n, 0);
                        self.read_into(&mut raw)?;
                        OwnedVal::Array {
                            elem_type,
                            len,
                            raw,
                        }
                    } else {
                        self.skip(total)?;
                        OwnedVal::Array {
                            elem_type,
                            len,
                            raw: Vec::new(),
                        }
                    }
                } else {
                    return Err(PagedError::BadHeader("bad value type"));
                }
            }
            10 => OwnedVal::U64(self.u64()?),
            11 => OwnedVal::I64(self.u64()? as i64),
            12 => OwnedVal::F64(f64::from_bits(self.u64()?)),
            _ => return Err(PagedError::BadHeader("bad value type")),
        })
    }
}

fn parse_limits_check(limits: &HeaderLimits) -> Result<(), PagedError> {
    if limits.chunk == 0 {
        return Err(PagedError::BadHeader("chunk"));
    }
    if limits.max_header_bytes == 0 {
        return Err(PagedError::BadHeader("max_header_bytes"));
    }
    Ok(())
}

fn parse_shard(
    store: &mut dyn ShardStore,
    shard: u32,
    file_size: u64,
    limits: &HeaderLimits,
) -> Result<ParsedShard, PagedError> {
    let mut w = HeaderWindow::new(store, shard, file_size, limits)?;
    let mut magic = [0u8; 4];
    w.read_into(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(PagedError::BadHeader("magic"));
    }
    let version = w.u32()?;
    if version != 2 && version != 3 {
        return Err(PagedError::BadHeader("version"));
    }
    let tensor_count_raw = w.u64()?;
    if tensor_count_raw > limits.max_tensors {
        return Err(PagedError::BadHeader("tensors"));
    }
    let kv_count_raw = w.u64()?;
    if kv_count_raw > limits.max_metadata_kv {
        return Err(PagedError::BadHeader("metadata_kv"));
    }
    let tensor_count =
        usize::try_from(tensor_count_raw).map_err(|_| PagedError::BadHeader("tensors"))?;
    let kv_count =
        usize::try_from(kv_count_raw).map_err(|_| PagedError::BadHeader("metadata_kv"))?;

    let mut metadata: Vec<OwnedMeta> = Vec::new();
    metadata
        .try_reserve_exact(kv_count)
        .map_err(|_| PagedError::AllocFailed {
            needed: (kv_count as u64).saturating_mul(size_of::<OwnedMeta>() as u64),
        })?;

    for index in 0..kv_count {
        let after = (kv_count_raw - 1 - index as u64)
            .saturating_mul(MIN_KV_BYTES)
            .saturating_add(tensor_count_raw.saturating_mul(MIN_TENSOR_BYTES));
        w.set_reserve(after);
        let key = w.string(limits)?;
        // The rotation's name and sign lists are read after parsing.
        let val = w.value(limits, key.starts_with("prism.hadamard."))?;
        metadata.push(OwnedMeta { key, val });
    }

    let mut keys: Vec<&str> = Vec::new();
    keys.try_reserve_exact(metadata.len())
        .map_err(|_| PagedError::AllocFailed {
            needed: (metadata.len() as u64).saturating_mul(size_of::<&str>() as u64),
        })?;
    for m in &metadata {
        keys.push(m.key.as_str());
    }
    keys.sort_unstable();
    if keys.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(PagedError::BadHeader("duplicate key"));
    }

    let alignment = match meta_get(&metadata, "general.alignment") {
        Some(v) => {
            let a = v
                .as_u64()
                .ok_or(PagedError::BadHeader("general.alignment"))?;
            if a == 0 || !a.is_power_of_two() {
                return Err(PagedError::BadHeader("general.alignment"));
            }
            a
        }
        None => 32,
    };

    let mut pending: Vec<PendingTensor> = Vec::new();
    pending
        .try_reserve_exact(tensor_count)
        .map_err(|_| PagedError::AllocFailed {
            needed: (tensor_count as u64).saturating_mul(size_of::<PendingTensor>() as u64),
        })?;
    for index in 0..tensor_count {
        let after = (tensor_count_raw - 1 - index as u64).saturating_mul(MIN_TENSOR_BYTES);
        w.set_reserve(after);
        let name = w.string(limits)?;
        let n_dims = w.u32()?;
        if n_dims == 0 || n_dims > 4 {
            return Err(PagedError::BadHeader("tensor dims"));
        }
        let mut dims = [0u64; 4];
        for d in dims.iter_mut().take(n_dims as usize) {
            *d = w.u64()?;
            if *d == 0 {
                return Err(PagedError::BadHeader("zero dim"));
            }
        }
        let ty_id = w.u32()?;
        let ty = GgmlType::from_id(ty_id).ok_or(PagedError::UnsupportedTensorType(ty_id))?;
        let rel_offset = w.u64()?;
        if !rel_offset.is_multiple_of(alignment) {
            return Err(PagedError::BadHeader("misaligned tensor"));
        }
        let be = ty.block_elems() as u64;
        if !dims[0].is_multiple_of(be) {
            return Err(PagedError::BadHeader("tensor shape"));
        }
        let mut elems = 1u64;
        for &d in dims.iter().take(n_dims as usize) {
            elems = elems
                .checked_mul(d)
                .ok_or(PagedError::BadHeader("tensor shape"))?;
        }
        if !elems.is_multiple_of(be) {
            return Err(PagedError::BadHeader("tensor shape"));
        }
        let len = (elems / be)
            .checked_mul(ty.block_bytes() as u64)
            .ok_or(PagedError::BadHeader("tensor shape"))?;
        let (row_bytes, matrix, expert) = if n_dims == 2 {
            let cols =
                usize::try_from(dims[0]).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rows =
                usize::try_from(dims[1]).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rb = ty
                .row_bytes(cols)
                .ok_or(PagedError::BadHeader("tensor shape"))?;
            let expected = (rb as u64)
                .checked_mul(rows as u64)
                .ok_or(PagedError::BadHeader("tensor shape"))?;
            if expected != len {
                return Err(PagedError::BadHeader("tensor shape"));
            }
            let cols_u32 =
                u32::try_from(cols).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rows_u32 =
                u32::try_from(rows).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rb_u32 = u32::try_from(rb).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            (
                Some(rb as u64),
                Some(MatrixDesc {
                    rows: rows_u32,
                    cols: cols_u32,
                    ty,
                    row_bytes: rb_u32,
                }),
                None,
            )
        } else if n_dims == 3 {
            let cols =
                usize::try_from(dims[0]).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rows =
                usize::try_from(dims[1]).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let n_expert =
                u32::try_from(dims[2]).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            if n_expert == 0 || rows == 0 || cols == 0 {
                return Err(PagedError::BadHeader("tensor shape"));
            }
            let rb = ty
                .row_bytes(cols)
                .ok_or(PagedError::BadHeader("tensor shape"))?;
            let slice_bytes = (rb as u64)
                .checked_mul(rows as u64)
                .ok_or(PagedError::BadHeader("tensor shape"))?;
            let expected = slice_bytes
                .checked_mul(u64::from(n_expert))
                .ok_or(PagedError::BadHeader("tensor shape"))?;
            if expected != len {
                return Err(PagedError::BadHeader("tensor shape"));
            }
            let cols_u32 =
                u32::try_from(cols).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rows_u32 =
                u32::try_from(rows).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            let rb_u32 = u32::try_from(rb).map_err(|_| PagedError::BadHeader("tensor shape"))?;
            (
                Some(rb as u64),
                None,
                Some(ExpertMatrixDesc {
                    n_expert,
                    rows: rows_u32,
                    cols: cols_u32,
                    ty,
                    row_bytes: rb_u32,
                    slice_bytes,
                }),
            )
        } else {
            (None, None, None)
        };
        pending.push(PendingTensor {
            name,
            dims,
            n_dims,
            ty,
            rel_offset,
            len,
            row_bytes,
            matrix,
            expert,
        });
    }

    let data_start =
        align_up(w.pos, alignment).ok_or(PagedError::BadHeader("header alignment overflow"))?;
    if !pending.is_empty() && data_start > file_size {
        return Err(PagedError::Truncated {
            shard,
            offset: w.pos,
            wanted: data_start - w.pos,
            got: file_size.saturating_sub(w.pos),
        });
    }

    let mut tensors: Vec<TensorDesc> = Vec::new();
    tensors
        .try_reserve_exact(pending.len())
        .map_err(|_| PagedError::AllocFailed {
            needed: (pending.len() as u64).saturating_mul(size_of::<TensorDesc>() as u64),
        })?;
    let expert_count = pending.iter().filter(|p| p.expert.is_some()).count();
    let mut experts: Vec<(u32, ExpertMatrixDesc)> = Vec::new();
    experts
        .try_reserve_exact(expert_count)
        .map_err(|_| PagedError::AllocFailed {
            needed: (expert_count as u64)
                .saturating_mul(size_of::<(u32, ExpertMatrixDesc)>() as u64),
        })?;
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    ranges
        .try_reserve_exact(pending.len())
        .map_err(|_| PagedError::AllocFailed {
            needed: (pending.len() as u64).saturating_mul(size_of::<(u64, u64)>() as u64),
        })?;
    for (index, p) in pending.into_iter().enumerate() {
        let offset = data_start
            .checked_add(p.rel_offset)
            .ok_or(PagedError::OutOfBounds {
                shard,
                offset: data_start,
                len: p.len,
            })?;
        let end = offset.checked_add(p.len).ok_or(PagedError::OutOfBounds {
            shard,
            offset,
            len: p.len,
        })?;
        if end > file_size {
            return Err(PagedError::OutOfBounds {
                shard,
                offset,
                len: p.len,
            });
        }
        ranges.push((offset, end));
        if let Some(expert) = p.expert {
            let id = u32::try_from(index).map_err(|_| PagedError::BadHeader("tensors"))?;
            experts.push((id, expert));
        }
        tensors.push(TensorDesc {
            name: p.name,
            dims: p.dims,
            n_dims: p.n_dims as u8,
            ty: p.ty,
            shard,
            offset,
            len: p.len,
            row_bytes: p.row_bytes,
            matrix: p.matrix,
        });
    }
    ranges.sort_unstable_by_key(|r| r.0);
    for pair in ranges.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(PagedError::BadHeader("overlapping tensors"));
        }
    }

    let split = split_info_of(&metadata)?;
    Ok(ParsedShard {
        version,
        alignment,
        metadata,
        tensors,
        experts,
        split,
    })
}

fn map_gguf_error(e: GgufError) -> PagedError {
    match e {
        GgufError::BadMagic => PagedError::BadHeader("magic"),
        GgufError::UnsupportedVersion(_) => PagedError::BadHeader("version"),
        GgufError::Truncated => PagedError::BadHeader("truncated"),
        GgufError::LimitExceeded(k) | GgufError::OutOfRange { key: k, .. } => {
            PagedError::BadHeader(k)
        }
        GgufError::InvalidUtf8 => PagedError::BadHeader("invalid utf8"),
        GgufError::BadValueType(_) => PagedError::BadHeader("bad value type"),
        GgufError::UnsupportedTensorType { ggml_type } => {
            PagedError::UnsupportedTensorType(ggml_type)
        }
        GgufError::BadTensorShape => PagedError::BadHeader("tensor shape"),
        GgufError::TensorOutOfBounds => PagedError::BadHeader("tensor out of bounds"),
        GgufError::MisalignedTensor => PagedError::BadHeader("misaligned tensor"),
        GgufError::DuplicateKey => PagedError::BadHeader("duplicate key"),
        GgufError::MissingKey(k) | GgufError::WrongKeyType(k) | GgufError::InvalidConfig(k) => {
            PagedError::BadHeader(k)
        }
        GgufError::UnsupportedArchitecture => PagedError::BadHeader("unsupported architecture"),
        GgufError::MissingTensor => PagedError::MissingTensor,
        GgufError::InvalidSplit(r) => PagedError::Split(r),
        GgufError::AllocFailed => PagedError::AllocFailed { needed: 0 },
    }
}

impl HeaderModel {
    /// Parse only the headers of every shard. Never reads a tensor byte.
    pub fn open(store: &mut dyn ShardStore, limits: &HeaderLimits) -> Result<Self, PagedError> {
        parse_limits_check(limits)?;
        let shards = store.shard_count();
        if shards == 0 {
            return Err(PagedError::Split("no_shards"));
        }
        if shards > u16::MAX as u32 {
            return Err(PagedError::Split("too_many_shards"));
        }
        let mut shard_sizes: Vec<u64> = Vec::new();
        shard_sizes
            .try_reserve_exact(shards as usize)
            .map_err(|_| PagedError::AllocFailed {
                needed: (shards as u64).saturating_mul(8),
            })?;
        let mut sizes = Vec::new();
        sizes
            .try_reserve_exact(shards as usize)
            .map_err(|_| PagedError::AllocFailed {
                needed: (shards as u64).saturating_mul(8),
            })?;
        for shard in 0..shards {
            let size = store.size(shard).map_err(|e| PagedError::Io {
                shard,
                offset: 0,
                error: e,
            })?;
            sizes.push(size);
            shard_sizes.push(size);
        }

        let mut descriptors: Vec<TensorDesc> = Vec::new();
        let mut experts: Vec<(u32, ExpertMatrixDesc)> = Vec::new();
        let mut metadata_kept: Vec<OwnedMeta> = Vec::new();
        let mut splits: Vec<Option<SplitInfo>> = Vec::new();
        splits
            .try_reserve_exact(shards as usize)
            .map_err(|_| PagedError::AllocFailed {
                needed: (shards as u64).saturating_mul(size_of::<Option<SplitInfo>>() as u64),
            })?;
        let mut first_version = 0u32;
        let mut first_alignment = 0u64;
        for (i, &size) in sizes.iter().enumerate() {
            let shard = i as u32;
            let parsed = parse_shard(store, shard, size, limits)?;
            if i == 0 {
                first_version = parsed.version;
                first_alignment = parsed.alignment;
                metadata_kept = parsed.metadata;
            } else {
                if parsed.version != first_version {
                    return Err(PagedError::Split("version_mismatch"));
                }
                if parsed.alignment != first_alignment {
                    return Err(PagedError::Split("alignment_mismatch"));
                }
            }
            splits.push(parsed.split);
            let base =
                u32::try_from(descriptors.len()).map_err(|_| PagedError::BadHeader("tensors"))?;
            descriptors
                .try_reserve(parsed.tensors.len())
                .map_err(|_| PagedError::AllocFailed {
                    needed: (parsed.tensors.len() as u64)
                        .saturating_mul(size_of::<TensorDesc>() as u64),
                })?;
            descriptors.extend(parsed.tensors);
            if !parsed.experts.is_empty() {
                experts
                    .try_reserve(parsed.experts.len())
                    .map_err(|_| PagedError::AllocFailed {
                        needed: (parsed.experts.len() as u64).saturating_mul(size_of::<(
                            u32,
                            ExpertMatrixDesc,
                        )>(
                        )
                            as u64),
                    })?;
                for (local_id, desc) in parsed.experts {
                    let id = base
                        .checked_add(local_id)
                        .ok_or(PagedError::BadHeader("tensors"))?;
                    experts.push((id, desc));
                }
            }
        }

        // Unique tensor names across shards and a sorted name index.
        let mut name_order: Vec<u32> = Vec::new();
        name_order
            .try_reserve_exact(descriptors.len())
            .map_err(|_| PagedError::AllocFailed {
                needed: (descriptors.len() as u64).saturating_mul(4),
            })?;
        for i in 0..descriptors.len() {
            name_order.push(i as u32);
        }
        name_order.sort_unstable_by(|&a, &b| {
            descriptors[a as usize]
                .name
                .cmp(&descriptors[b as usize].name)
        });
        for pair in name_order.windows(2) {
            if descriptors[pair[0] as usize].name == descriptors[pair[1] as usize].name {
                return if shards == 1 {
                    Err(PagedError::BadHeader("duplicate tensor"))
                } else {
                    Err(PagedError::Split("duplicate_tensor"))
                };
            }
        }

        // Split metadata agreement.
        if shards == 1 {
            if let Some(info) = splits[0] {
                if info.count != 1
                    || info.no != 0
                    || info.tensor_count as u64 != descriptors.len() as u64
                {
                    return Err(PagedError::Split("split_metadata_mismatch"));
                }
            }
        } else {
            let first_info = splits[0].ok_or(PagedError::Split("missing_split_metadata"))?;
            if first_info.count as u32 != shards {
                return Err(PagedError::Split("split_count_mismatch"));
            }
            if first_info.tensor_count < 0 {
                return Err(PagedError::Split("split_tensor_count_mismatch"));
            }
            for (i, info) in splits.iter().enumerate() {
                let info = info.ok_or(PagedError::Split("missing_split_metadata"))?;
                if info.count != first_info.count {
                    return Err(PagedError::Split("split_count_mismatch"));
                }
                if info.no as usize != i {
                    return Err(PagedError::Split("shard_order"));
                }
                if info.tensor_count != first_info.tensor_count {
                    return Err(PagedError::Split("split_tensor_count_mismatch"));
                }
            }
            if descriptors.len() as u64 != first_info.tensor_count as u64 {
                return Err(PagedError::Split("split_tensor_count_mismatch"));
            }
        }

        let mut metadata_bytes: u64 =
            (descriptors.capacity() as u64).saturating_mul(size_of::<TensorDesc>() as u64);
        for d in &descriptors {
            metadata_bytes = metadata_bytes.saturating_add(d.name.capacity() as u64);
        }
        metadata_bytes = metadata_bytes
            .saturating_add((name_order.capacity() as u64).saturating_mul(4))
            .saturating_add(
                (experts.capacity() as u64)
                    .saturating_mul(size_of::<(u32, ExpertMatrixDesc)>() as u64),
            )
            .saturating_add(
                (metadata_kept.capacity() as u64).saturating_mul(size_of::<OwnedMeta>() as u64),
            )
            .saturating_add((shard_sizes.capacity() as u64).saturating_mul(8));
        for m in &metadata_kept {
            metadata_bytes = metadata_bytes.saturating_add(m.key.capacity() as u64);
            match &m.val {
                OwnedVal::Str(s) => {
                    metadata_bytes = metadata_bytes.saturating_add(s.capacity() as u64);
                }
                OwnedVal::Array { raw, .. } => {
                    metadata_bytes = metadata_bytes.saturating_add(raw.capacity() as u64);
                }
                _ => {}
            }
        }
        metadata_bytes = metadata_bytes.saturating_add(size_of::<Self>() as u64);

        Ok(Self {
            descriptors,
            experts,
            name_order,
            metadata: metadata_kept,
            shard_sizes,
            version: first_version,
            alignment: first_alignment,
            metadata_bytes,
        })
    }

    pub fn tensor_id(&self, name: &str) -> Option<TensorId> {
        let mut lo = 0usize;
        let mut hi = self.name_order.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let idx = self.name_order[mid] as usize;
            match self.descriptors[idx].name.as_str().cmp(name) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Greater => hi = mid,
                core::cmp::Ordering::Equal => return Some(TensorId(idx as u32)),
            }
        }
        None
    }

    /// Descriptor for a valid id. Panics only for an id not produced by this
    /// model's `tensor_id`.
    pub fn desc(&self, id: TensorId) -> &TensorDesc {
        &self.descriptors[id.0 as usize]
    }

    pub fn try_desc(&self, id: TensorId) -> Result<&TensorDesc, PagedError> {
        self.descriptors
            .get(id.0 as usize)
            .ok_or(PagedError::MissingTensor)
    }

    pub fn descriptors(&self) -> &[TensorDesc] {
        &self.descriptors
    }

    /// 3-D expert-stack descriptor for `id`, if that tensor is a validated
    /// `dims = [cols, rows, n_expert]` expert stack.
    pub fn expert_desc(&self, id: TensorId) -> Option<ExpertMatrixDesc> {
        self.experts
            .binary_search_by_key(&id.0, |&(tensor, _)| tensor)
            .ok()
            .map(|idx| self.experts[idx].1)
    }

    pub fn tensor_count(&self) -> usize {
        self.descriptors.len()
    }

    pub fn shard_count(&self) -> u32 {
        self.shard_sizes.len() as u32
    }

    pub fn shard_size(&self, shard: u32) -> Option<u64> {
        self.shard_sizes.get(shard as usize).copied()
    }

    pub fn shard_sizes(&self) -> &[u64] {
        &self.shard_sizes
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Resident metadata bytes (descriptors + names + shard-0 KV metadata +
    /// geometry) reported in `PagedStats::metadata_bytes`.
    pub fn metadata_bytes(&self) -> u64 {
        self.metadata_bytes
    }

    /// `general.architecture` from shard-0 metadata, if present.
    pub fn architecture(&self) -> Option<&str> {
        match meta_get(&self.metadata, "general.architecture") {
            Some(OwnedVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn meta_views(&self) -> Result<Vec<(&str, MetaValue<'_>)>, PagedError> {
        let mut views: Vec<(&str, MetaValue<'_>)> = Vec::new();
        views
            .try_reserve_exact(self.metadata.len())
            .map_err(|_| PagedError::AllocFailed {
                needed: (self.metadata.len() as u64)
                    .saturating_mul(size_of::<(&str, MetaValue<'_>)>() as u64),
            })?;
        for m in &self.metadata {
            views.push((m.key.as_str(), m.val.as_meta()));
        }
        Ok(views)
    }

    fn tensor_headers(&self) -> Result<Vec<TensorHeader<'_>>, PagedError> {
        let mut headers: Vec<TensorHeader<'_>> = Vec::new();
        headers
            .try_reserve_exact(self.descriptors.len())
            .map_err(|_| PagedError::AllocFailed {
                needed: (self.descriptors.len() as u64)
                    .saturating_mul(size_of::<TensorHeader<'_>>() as u64),
            })?;
        for d in &self.descriptors {
            headers.push(TensorHeader {
                name: d.name.as_str(),
                dims: d.dims,
                n_dims: d.n_dims as u32,
            });
        }
        Ok(headers)
    }

    /// Architecture config derived from shard-0 metadata + descriptors.
    pub fn llama_config(&self) -> Result<LlamaConfig, PagedError> {
        let views = self.meta_views()?;
        let headers = self.tensor_headers()?;
        llama_config_from_header(&views, &headers).map_err(map_gguf_error)
    }

    /// Qwen3.5 config derived from shard-0 metadata + descriptors.
    pub fn qwen35_config(&self) -> Result<Qwen35Config, PagedError> {
        let views = self.meta_views()?;
        let headers = self.tensor_headers()?;
        qwen35_config_from_header(&views, &headers).map_err(map_gguf_error)
    }

    /// Activation rotation (`prism.hadamard.*`), `None` when not declared.
    pub fn hadamard(&self) -> Result<Option<model_format::hadamard::Hadamard>, PagedError> {
        let views = self.meta_views()?;
        let headers = self.tensor_headers()?;
        model_format::hadamard::from_header(&views, &headers).map_err(map_gguf_error)
    }

    /// Granite MoE config derived from shard-0 metadata + descriptors.
    pub fn granite_moe_config(&self) -> Result<GraniteMoeConfig, PagedError> {
        let views = self.meta_views()?;
        let headers = self.tensor_headers()?;
        granite_moe_config_from_header(&views, &headers).map_err(map_gguf_error)
    }
}
