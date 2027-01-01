//! Tensor element types, quantized block layouts and the compute-backend contract.
//!
//! `no_std`, no allocation, no `unsafe`. Block layouts are bit-compatible with
//! GGML/GGUF (llama.cpp) so model files are used zero-copy.
//!
//! ## Numerical semantics (all backends MUST follow these)
//!
//! * `F32` weights: `out[r] = Σ_c W[r,c] · x[c]` in f32.
//! * `F16` weights: weights widened to f32, then as `F32`.
//! * `Q8_0` / `Q4_0` weights: follow GGML exactly — the activation is first
//!   quantized to `Q8_0` (`quantize_row_q8_0`), each 32-element block product
//!   is an exact integer sum `Σ qw·qx` (i32), scaled by `d_w · d_x` (f32), and
//!   block results are summed in f32. Only the f32 summation order may differ
//!   between backends (tolerance documented in `backends/*` tests).
//! * `Q4_K` / `Q5_K` / `Q6_K` weights pair with `Q8_K` super-block activations
//!   (`QK_K = 256` elements per block). Dequantization and the Q8_K quantizer
//!   bytes follow GGML bit-for-bit; dot products keep the per-super-block
//!   integer partials exact in i32 and use the canonical no-FMA f32 order of
//!   `docs/phase21/k-quants.md` §3.1. `is_q8_activated` remains false for
//!   these types: callers must select [`ActivationKind::Q8_K`].
//! * `Q2_K` / `Q3_K` / `TQ1_0` weights also pair with `Q8_K` activations.
//!   Dequantization and dot products follow GGML's generic (non-SIMD)
//!   reference bit for bit, with no FMA; each type has its own f32 order
//!   (see `backend-scalar` and `docs/phase24/CONTRACT.md`).
//! * [`Backend::matmul`] (batched matvec) has the same numerical semantics
//!   per token row as `matvec`: integer block sums are exact and only f32
//!   accumulation order may differ, with the same per-backend tolerances as
//!   `matvec`. Its default implementation calls `matvec` once per token.
//! * [`Backend::attention_head`] computes one head of scaled dot-product
//!   attention over contiguous per-head K/V blocks: `dot(q, K[t]) * scale`
//!   per position, stable softmax, then `out = Σ_t p[t] · V[t]`. The default
//!   implementation composes `dot`, `softmax` and `axpy` in that order;
//!   backends may override it with the same tolerance as those primitives.
#![no_std]
#![forbid(unsafe_code)]

use core::ops::Range;

pub mod f16;
pub mod hadamard;
pub mod kv;
pub mod math;
pub mod timing;

/// GGML tensor type ids (subset supported by this engine).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    /// 4-bit affine in blocks of `QK` ([`Q4_1_BLOCK_BYTES`]): a scale and a
    /// minimum per block. Pairs with `Q8_0` activations. Common "Q4_0" files
    /// hold a few tensors of it.
    Q4_1,
    Q8_0,
    /// Internal layout, never read from a GGUF: GGUF `Q4_0` rows repacked in
    /// groups of four (see [`repack_q4_0x4`]). Same bytes per row and per
    /// block as `Q4_0`; individual rows are not contiguous, so
    /// [`WeightMatrix::row`] refuses it.
    Q4_0x4,
    /// Internal layout, never read from a GGUF: GGUF `Q4_0` rows in groups of
    /// four, whole blocks side by side (see [`repack_q4_0r4`]), for CPUs
    /// without `FEAT_DotProd`. Same bytes per row and per block as `Q4_0`;
    /// [`WeightMatrix::row`] refuses it.
    Q4_0r4,
    /// Internal layout, never read from a GGUF: GGUF `Q8_0` rows repacked in
    /// groups of four (see [`repack_q8_0x4`]). Same bytes per row and per
    /// block as `Q8_0`; individual rows are not contiguous, so
    /// [`WeightMatrix::row`] refuses it.
    Q8_0x4,
    /// K-quant 4-bit affine super-block (`QK_K` elements, [`Q4_K_BLOCK_BYTES`]
    /// bytes); pairs with [`ActivationKind::Q8_K`].
    Q4_K,
    /// Internal layout, never read from a GGUF: GGUF `Q4_K` rows repacked in
    /// groups of four (see [`repack_kx4`]). Same bytes per row and per block
    /// as `Q4_K`; individual rows are not contiguous, so
    /// [`WeightMatrix::row`] refuses it.
    Q4_Kx4,
    /// Internal layout, never read from a GGUF: GGUF `Q6_K` rows repacked in
    /// groups of four (see [`repack_kx4`]), like [`GgmlType::Q4_Kx4`].
    Q6_Kx4,
    /// K-quant 5-bit affine super-block ([`Q5_K_BLOCK_BYTES`] bytes); pairs
    /// with [`ActivationKind::Q8_K`].
    Q5_K,
    /// K-quant 6-bit signed-scale super-block ([`Q6_K_BLOCK_BYTES`] bytes);
    /// pairs with [`ActivationKind::Q8_K`].
    Q6_K,
    /// K-quant 2-bit affine super-block ([`Q2_K_BLOCK_BYTES`] bytes); pairs
    /// with [`ActivationKind::Q8_K`].
    Q2_K,
    /// K-quant 3-bit signed-scale super-block ([`Q3_K_BLOCK_BYTES`] bytes);
    /// pairs with [`ActivationKind::Q8_K`].
    Q3_K,
    /// Ternary super-block ([`TQ1_0_BLOCK_BYTES`] bytes); pairs with
    /// [`ActivationKind::Q8_K`].
    TQ1_0,
}

/// Quantized activation layout consumed by a weight type.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationKind {
    /// `Q8_0`: `f16 d` + 32 `i8` values per 32-element block.
    Q8_0,
    /// `Q8_K`: `f32 d` + 256 `i8` values + 16 `i16` 16-element sums per
    /// 256-element super-block.
    Q8_K,
}

impl GgmlType {
    /// Whether rows of this type are interleaved in groups of four, so that
    /// a row is not a contiguous slice.
    pub const fn is_interleaved(self) -> bool {
        matches!(
            self,
            Self::Q4_0x4 | Self::Q4_0r4 | Self::Q8_0x4 | Self::Q4_Kx4 | Self::Q6_Kx4
        )
    }
    /// Whether matvec/matmul over this type consume Q8_0-quantized
    /// activations (only the legacy `QK = 32` quantized layouts).
    pub const fn is_q8_activated(self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::Q4_0x4 | Self::Q4_0r4 | Self::Q8_0x4
        )
    }
    /// Whether matvec/matmul over this type consume Q8_K-quantized
    /// activations (`QK_K = 256` super-blocks).
    pub const fn is_q8_k_activated(self) -> bool {
        matches!(
            self,
            Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::Q4_Kx4
                | Self::Q6_Kx4
                | Self::Q2_K
                | Self::Q3_K
                | Self::TQ1_0
        )
    }
    /// Quantized activation layout paired with this weight type, or `None`
    /// for F32/F16 weights.
    pub const fn activation_kind(self) -> Option<ActivationKind> {
        match self {
            Self::F32 | Self::F16 => None,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::Q4_0x4 | Self::Q4_0r4 | Self::Q8_0x4 => {
                Some(ActivationKind::Q8_0)
            }
            Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q4_Kx4
            | Self::Q6_Kx4
            | Self::Q2_K
            | Self::Q3_K
            | Self::TQ1_0 => Some(ActivationKind::Q8_K),
        }
    }
    /// Maps a GGUF `ggml_type` id; `None` for unsupported types.
    pub const fn from_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2_K),
            11 => Some(Self::Q3_K),
            12 => Some(Self::Q4_K),
            13 => Some(Self::Q5_K),
            14 => Some(Self::Q6_K),
            34 => Some(Self::TQ1_0),
            _ => None,
        }
    }
    pub const fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            // The data is GGUF Q4_0, only reordered.
            Self::Q4_0 | Self::Q4_0x4 | Self::Q4_0r4 => 2,
            Self::Q4_1 => 3,
            Self::Q8_0 | Self::Q8_0x4 => 8,
            Self::Q4_K | Self::Q4_Kx4 => 12,
            Self::Q5_K => 13,
            Self::Q6_K | Self::Q6_Kx4 => 14,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::TQ1_0 => 34,
        }
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q8_0 => "Q8_0",
            Self::Q4_0x4 => "Q4_0x4",
            Self::Q4_0r4 => "Q4_0r4",
            Self::Q8_0x4 => "Q8_0x4",
            Self::Q4_K => "Q4_K",
            Self::Q4_Kx4 => "Q4_Kx4",
            Self::Q6_Kx4 => "Q6_Kx4",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::TQ1_0 => "TQ1_0",
        }
    }
    /// Elements per block.
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q8_0 | Self::Q4_0x4 | Self::Q4_0r4 | Self::Q8_0x4 => QK,
            Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q4_Kx4
            | Self::Q6_Kx4
            | Self::Q2_K
            | Self::Q3_K
            | Self::TQ1_0 => QK_K,
        }
    }
    /// Bytes per block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q4_0 | Self::Q4_0x4 | Self::Q4_0r4 => Q4_0_BLOCK_BYTES,
            Self::Q4_1 => Q4_1_BLOCK_BYTES,
            Self::Q8_0 | Self::Q8_0x4 => Q8_0_BLOCK_BYTES,
            Self::Q4_K | Self::Q4_Kx4 => Q4_K_BLOCK_BYTES,
            Self::Q5_K => Q5_K_BLOCK_BYTES,
            Self::Q6_K | Self::Q6_Kx4 => Q6_K_BLOCK_BYTES,
            Self::Q2_K => Q2_K_BLOCK_BYTES,
            Self::Q3_K => Q3_K_BLOCK_BYTES,
            Self::TQ1_0 => TQ1_0_BLOCK_BYTES,
        }
    }
    /// Bytes for one row of `n` elements; `None` if `n` is not a whole
    /// number of blocks or the size overflows.
    pub const fn row_bytes(self, n: usize) -> Option<usize> {
        let be = self.block_elems();
        if !n.is_multiple_of(be) {
            return None;
        }
        (n / be).checked_mul(self.block_bytes())
    }
}

/// Elements per quantization block (`Q4_0`/`Q8_0`).
pub const QK: usize = 32;
/// `Q8_0`: `f16 d` + `i8 qs[32]`; value = `d * qs[i]`.
pub const Q8_0_BLOCK_BYTES: usize = 2 + QK;
/// `Q4_0`: `f16 d` + `u8 qs[16]`; element `i < 16` is `(qs[i] & 0xF) - 8`,
/// element `i + 16` is `(qs[i] >> 4) - 8`; value = `d * q`.
pub const Q4_0_BLOCK_BYTES: usize = 2 + QK / 2;
/// `Q4_1`: `f16 d` + `f16 min` + `u8 qs[16]`; element `i < 16` is `qs[i] &
/// 0xF`, element `i + 16` is `qs[i] >> 4`; value = `d * q + min`.
pub const Q4_1_BLOCK_BYTES: usize = 4 + QK / 2;

/// Elements per K-quant super-block.
pub const QK_K: usize = 256;
/// Packed 6-bit scale/min bytes in a `Q4_K`/`Q5_K` block.
pub const K_SCALE_SIZE: usize = 12;
/// `Q4_K`: `f16 d`, `f16 dmin`, `u8 scales[12]`, `u8 qs[128]`.
pub const Q4_K_BLOCK_BYTES: usize = 2 * 2 + K_SCALE_SIZE + QK_K / 2;
/// `Q5_K`: `f16 d`, `f16 dmin`, `u8 scales[12]`, `u8 qh[32]`, `u8 qs[128]`.
pub const Q5_K_BLOCK_BYTES: usize = 2 * 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2;
/// `Q6_K`: `u8 ql[128]`, `u8 qh[64]`, `i8 scales[16]`, `f16 d`.
pub const Q6_K_BLOCK_BYTES: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2;
/// `Q2_K`: `u8 scales[16]` (low nibble scale, high nibble min), `u8 qs[64]`,
/// `f16 d`, `f16 dmin`.
pub const Q2_K_BLOCK_BYTES: usize = QK_K / 16 + QK_K / 4 + 2 * 2;
/// `Q3_K`: `u8 hmask[32]`, `u8 qs[64]`, `u8 scales[12]`, `f16 d`.
pub const Q3_K_BLOCK_BYTES: usize = QK_K / 8 + QK_K / 4 + K_SCALE_SIZE + 2;
/// `TQ1_0`: `u8 qs[48]` (5 trits per byte), `u8 qh[4]` (4 trits per byte),
/// `f16 d`.
pub const TQ1_0_BLOCK_BYTES: usize = 48 + 4 + 2;
/// `Q8_K` activation super-block: `f32 d`, `i8 qs[256]`, `i16 bsums[16]`.
pub const Q8_K_BLOCK_BYTES: usize = 4 + QK_K + 16 * 2;

/// Unpacks the 6-bit scale and min of sub-block `j` (`0..8`) from the 12
/// packed `Q4_K`/`Q5_K` scale bytes: `get_scale_min_k4` from GGML.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    assert!(j < 8 && q.len() >= K_SCALE_SIZE);
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

/// Unpacks the 16 six-bit scales of a `Q3_K` block from its 12 packed bytes.
/// Bytes `0..8` carry the low nibbles; bytes `8..12` carry two high bits for
/// each of four scales.
#[inline]
pub fn q3_k_scales(packed: &[u8]) -> [u8; 16] {
    assert!(packed.len() >= K_SCALE_SIZE);
    let mut s = [0u8; 16];
    for j in 0..4 {
        let h = packed[8 + j];
        s[j] = (packed[j] & 0x0F) | ((h & 3) << 4);
        s[4 + j] = (packed[4 + j] & 0x0F) | (((h >> 2) & 3) << 4);
        s[8 + j] = (packed[j] >> 4) | (((h >> 4) & 3) << 4);
        s[12 + j] = (packed[4 + j] >> 4) | (((h >> 6) & 3) << 4);
    }
    s
}

/// The 256 signed quants of a `Q3_K` block in element order, each in `-4..=3`
/// (two bits of `qs` minus four unless the `hmask` bit is set).
#[inline]
pub fn q3_k_quants(block: &[u8]) -> [i8; QK_K] {
    assert!(block.len() >= Q3_K_BLOCK_BYTES);
    let hmask = &block[..QK_K / 8];
    let qs = &block[QK_K / 8..QK_K / 8 + QK_K / 4];
    let mut out = [0i8; QK_K];
    for (n, o) in out.iter_mut().enumerate() {
        let low = (qs[(n / 128) * 32 + n % 32] >> (2 * ((n / 32) % 4))) & 3;
        let high = hmask[n % 32] & (1 << (n / 32)) != 0;
        *o = low as i8 - if high { 0 } else { 4 };
    }
    out
}

/// Trit `n` (most significant first) of a `TQ1_0` byte, in `-1..=1`.
#[inline]
fn trit(byte: u8, n: usize) -> i8 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let q = byte.wrapping_mul(POW3[n]);
    ((u16::from(q) * 3) >> 8) as i8 - 1
}

/// The 256 trits of a `TQ1_0` block in element order.
#[inline]
pub fn tq1_0_trits(block: &[u8]) -> [i8; QK_K] {
    assert!(block.len() >= TQ1_0_BLOCK_BYTES);
    let qs = &block[..48];
    let qh = &block[48..52];
    let mut out = [0i8; QK_K];
    for (r, o) in out.iter_mut().enumerate() {
        *o = if r < 160 {
            trit(qs[r % 32], r / 32)
        } else if r < 240 {
            trit(qs[32 + (r - 160) % 16], (r - 160) / 16)
        } else {
            trit(qh[(r - 240) % 4], (r - 240) / 4)
        };
    }
    out
}

/// Row-major 2-D weight matrix, `rows × cols`, viewed zero-copy from a model.
#[derive(Clone, Copy, Debug)]
pub struct WeightMatrix<'a> {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    /// Rows `first .. rows`, `ty.row_bytes(cols)` bytes each, GGML layout.
    data: &'a [u8],
    /// Rows before this one are not in host memory ([`WeightMatrix::held`]).
    first: usize,
}

impl<'a> WeightMatrix<'a> {
    /// Validates shape against data length.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) -> Option<Self> {
        let rb = ty.row_bytes(cols)?;
        if rows.checked_mul(rb)? != data.len() {
            return None;
        }
        Some(Self {
            ty,
            rows,
            cols,
            data,
            first: 0,
        })
    }
    /// A matrix of which only rows `first .. rows` are in host memory, the
    /// others being somewhere else (a GPU's copy). No kernel can read it:
    /// [`WeightMatrix::data`] and the row accessors panic. A backend that knows
    /// about it computes rows through [`WeightMatrix::part`]. Interleaved
    /// types are refused.
    pub fn held(
        ty: GgmlType,
        rows: usize,
        cols: usize,
        first: usize,
        data: &'a [u8],
    ) -> Option<Self> {
        if first == 0 {
            return Self::new(ty, rows, cols, data);
        }
        if ty.is_interleaved() {
            return None;
        }
        let rb = ty.row_bytes(cols)?;
        if rows.checked_sub(first)?.checked_mul(rb)? != data.len() {
            return None;
        }
        Some(Self {
            ty,
            rows,
            cols,
            data,
            first,
        })
    }
    /// The first row in host memory; 0 for a whole matrix.
    pub const fn first_held(&self) -> usize {
        self.first
    }
    /// The bytes in host memory: rows [`WeightMatrix::first_held`] on.
    pub const fn held_data(&self) -> &'a [u8] {
        self.data
    }
    /// Rows `rows` as a whole matrix of their own; `None` if some are not in
    /// host memory, or the type is interleaved.
    pub fn part(&self, rows: core::ops::Range<usize>) -> Option<WeightMatrix<'a>> {
        if self.ty.is_interleaved() {
            return None;
        }
        if rows.start < self.first || rows.end > self.rows || rows.start > rows.end {
            return None;
        }
        let rb = self.row_bytes();
        let data = &self.data[(rows.start - self.first) * rb..(rows.end - self.first) * rb];
        WeightMatrix::new(self.ty, rows.len(), self.cols, data)
    }
    /// Weight element type.
    pub const fn ty(&self) -> GgmlType {
        self.ty
    }
    /// Number of rows.
    pub const fn rows(&self) -> usize {
        self.rows
    }
    /// Number of columns (a whole number of blocks for quantized types).
    pub const fn cols(&self) -> usize {
        self.cols
    }
    /// Raw GGML-layout weight bytes (`rows * ty.row_bytes(cols)`). Panics for
    /// a partly held matrix, so that no kernel reads it as a whole one.
    pub const fn data(&self) -> &'a [u8] {
        assert!(
            self.first == 0,
            "WeightMatrix::data on a partly held matrix"
        );
        self.data
    }
    pub fn row_bytes(&self) -> usize {
        // Invariant established by the private `new` constructor.
        self.ty.row_bytes(self.cols).unwrap_or(0)
    }
    /// One row in GGML layout. Panics for [`GgmlType::Q4_0x4`] and
    /// [`GgmlType::Q8_0x4`], whose rows are interleaved: use
    /// [`WeightMatrix::q4_0_block`], [`WeightMatrix::q8_0_block`] or
    /// [`WeightMatrix::dequantize_row`].
    pub fn row(&self, r: usize) -> &'a [u8] {
        assert!(
            !self.ty.is_interleaved(),
            "WeightMatrix::row on interleaved {0}",
            self.ty.name()
        );
        let rb = self.row_bytes();
        &self.data()[r * rb..(r + 1) * rb]
    }

    /// Block `b` of row `r` in GGUF `Q4_0` byte layout, for `Q4_0` and
    /// `Q4_0x4` weights. Panics for other types or out-of-range indices.
    pub fn q4_0_block(&self, r: usize, b: usize) -> [u8; Q4_0_BLOCK_BYTES] {
        assert!(r < self.rows && b < self.cols / QK);
        let rb = self.row_bytes();
        let mut out = [0u8; Q4_0_BLOCK_BYTES];
        match self.ty {
            GgmlType::Q4_0 => {
                let o = r * rb + b * Q4_0_BLOCK_BYTES;
                out.copy_from_slice(&self.data()[o..o + Q4_0_BLOCK_BYTES]);
            }
            GgmlType::Q4_0x4 => {
                let groups = self.rows / 4;
                if r >= groups * 4 {
                    // Tail rows keep the GGUF layout after the groups.
                    let o = r * rb + b * Q4_0_BLOCK_BYTES;
                    out.copy_from_slice(&self.data()[o..o + Q4_0_BLOCK_BYTES]);
                } else {
                    let (g, i) = (r / 4, r % 4);
                    let o = g * 4 * rb + b * Q4_0X4_GROUP_BLOCK_BYTES;
                    out[..2].copy_from_slice(&self.data()[o + 2 * i..o + 2 * i + 2]);
                    for k in 0..4 {
                        for j in 0..4 {
                            out[2 + 4 * k + j] = self.data()[o + 8 + 16 * k + 4 * i + j] ^ 0x88;
                        }
                    }
                }
            }
            GgmlType::Q4_0r4 => {
                let groups = self.rows / 4;
                if r >= groups * 4 {
                    let o = r * rb + b * Q4_0_BLOCK_BYTES;
                    out.copy_from_slice(&self.data()[o..o + Q4_0_BLOCK_BYTES]);
                } else {
                    let (g, i) = (r / 4, r % 4);
                    let o = g * 4 * rb + b * Q4_0R4_GROUP_BLOCK_BYTES;
                    out[..2].copy_from_slice(&self.data()[o + 2 * i..o + 2 * i + 2]);
                    let q = o + 8 + 16 * i;
                    out[2..].copy_from_slice(&self.data()[q..q + 16]);
                }
            }
            _ => panic!("q4_0_block on {:?}", self.ty),
        }
        out
    }

    /// Writes block `b` of row `r` in the GGUF byte layout into `out`, for
    /// `Q4_K`, `Q6_K` and their interleaved forms. Panics for other types,
    /// out-of-range indices or an `out` that is not one block.
    pub fn k_block(&self, r: usize, b: usize, out: &mut [u8]) {
        assert!(r < self.rows && b < self.cols / QK_K);
        assert!(matches!(
            self.ty,
            GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4
        ));
        let bytes = self.ty.block_bytes();
        assert_eq!(out.len(), bytes);
        let rb = self.row_bytes();
        // Plain rows, and the rows after the last whole group.
        if !self.ty.is_interleaved() || r >= self.rows / 4 * 4 {
            let o = r * rb + b * bytes;
            out.copy_from_slice(&self.data()[o..o + bytes]);
            return;
        }
        let o = r / 4 * 4 * rb + b * 4 * bytes;
        unpack_kx4_row(self.ty, &self.data()[o..o + 4 * bytes], r % 4, out);
    }

    /// Block `b` of row `r` in GGUF `Q8_0` byte layout, for `Q8_0` and
    /// `Q8_0x4` weights. Panics for other types or out-of-range indices.
    pub fn q8_0_block(&self, r: usize, b: usize) -> [u8; Q8_0_BLOCK_BYTES] {
        assert!(r < self.rows && b < self.cols / QK);
        let rb = self.row_bytes();
        let mut out = [0u8; Q8_0_BLOCK_BYTES];
        match self.ty {
            GgmlType::Q8_0 => {
                let o = r * rb + b * Q8_0_BLOCK_BYTES;
                out.copy_from_slice(&self.data()[o..o + Q8_0_BLOCK_BYTES]);
            }
            GgmlType::Q8_0x4 => {
                let groups = self.rows / 4;
                if r >= groups * 4 {
                    // Tail rows keep the GGUF layout after the groups.
                    let o = r * rb + b * Q8_0_BLOCK_BYTES;
                    out.copy_from_slice(&self.data()[o..o + Q8_0_BLOCK_BYTES]);
                } else {
                    let (g, i) = (r / 4, r % 4);
                    let o = g * 4 * rb + b * Q8_0X4_GROUP_BLOCK_BYTES;
                    out[..2].copy_from_slice(&self.data()[o + 2 * i..o + 2 * i + 2]);
                    for k in 0..8 {
                        for j in 0..4 {
                            out[2 + 4 * k + j] = self.data()[o + 8 + 16 * k + 4 * i + j];
                        }
                    }
                }
            }
            _ => panic!("q8_0_block on {:?}", self.ty),
        }
        out
    }

    /// Dequantizes row `r` into `out` (`out.len() == cols`) for every type,
    /// including the interleaved `Q4_0x4` and `Q8_0x4` layouts.
    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        match self.ty {
            GgmlType::Q4_Kx4 => {
                assert_eq!(out.len(), self.cols);
                for (b, o) in out.chunks_exact_mut(QK_K).enumerate() {
                    let mut blk = [0u8; Q4_K_BLOCK_BYTES];
                    self.k_block(r, b, &mut blk);
                    dequantize_row(GgmlType::Q4_K, &blk, o);
                }
                return;
            }
            GgmlType::Q6_Kx4 => {
                assert_eq!(out.len(), self.cols);
                for (b, o) in out.chunks_exact_mut(QK_K).enumerate() {
                    let mut blk = [0u8; Q6_K_BLOCK_BYTES];
                    self.k_block(r, b, &mut blk);
                    dequantize_row(GgmlType::Q6_K, &blk, o);
                }
                return;
            }
            GgmlType::Q4_0x4 | GgmlType::Q4_0r4 => {
                assert_eq!(out.len(), self.cols);
                for (b, o) in out.chunks_exact_mut(QK).enumerate() {
                    let blk = self.q4_0_block(r, b);
                    dequantize_row(GgmlType::Q4_0, &blk, o);
                }
                return;
            }
            GgmlType::Q8_0x4 => {
                assert_eq!(out.len(), self.cols);
                for (b, o) in out.chunks_exact_mut(QK).enumerate() {
                    let blk = self.q8_0_block(r, b);
                    dequantize_row(GgmlType::Q8_0, &blk, o);
                }
                return;
            }
            _ => {}
        }
        dequantize_row(self.ty, self.row(r), out);
    }
}

// ------------------------------------------------ interleaved K-quant rows
//
// A group block holds one super-block of four rows in as many bytes.
//
// `Q4_Kx4` (576 bytes): four f16 `d`, four f16 `dmin`, then each of the three
// words of the packed scales for the four rows, then the 128 packed bytes of
// each row in 4-byte units, the four rows' unit `u` together.
//
// `Q6_Kx4` (840 bytes): four f16 `d`, then the 16 scales as `[scale][row]`,
// then for each 16-element group 48 bytes: three 16-byte vectors whose byte
// `4 * row + j` holds in its low 6 bits the value of element `4 * w + j`
// (`w` = 0, 1, 2 for the three vectors). The top 2 bits of the three bytes
// are bits 0-1, 2-3 and 4-5 of element `4 * 3 + j`.

/// Byte of a `Q4_Kx4` group block holding byte `o` of row `r`'s block.
const fn q4_kx4_offset(r: usize, o: usize) -> usize {
    if o < 2 {
        2 * r + o
    } else if o < 4 {
        8 + 2 * r + (o - 2)
    } else if o < 16 {
        16 + 16 * ((o - 4) / 4) + 4 * r + o % 4
    } else {
        64 + 16 * ((o - 16) / 4) + 4 * r + o % 4
    }
}

/// Where element `e` of a `Q6_K` block has its low four bits (byte, shift)
/// and its high two bits (byte, shift).
const fn q6_k_fields(e: usize) -> (usize, u32, usize, u32) {
    let (half, i, l) = (e / 128, e % 128 / 32, e % 32);
    (
        half * 64 + (i % 2) * 32 + l,
        4 * (i / 2) as u32,
        128 + half * 32 + l,
        2 * i as u32,
    )
}

/// Writes row `r`'s block `src` (GGUF layout) into the group block `dst`,
/// every byte of the row's share of it. This runs over every weight at load,
/// so it moves 4- and 16-byte runs; [`unpack_kx4_row`] states the layout
/// element by element.
fn pack_kx4_row(ty: GgmlType, src: &[u8], r: usize, dst: &mut [u8]) {
    match ty {
        GgmlType::Q4_Kx4 => {
            dst[2 * r..2 * r + 2].copy_from_slice(&src[..2]);
            dst[8 + 2 * r..10 + 2 * r].copy_from_slice(&src[2..4]);
            for (u, word) in src[4..16].chunks_exact(4).enumerate() {
                dst[16 + 16 * u + 4 * r..][..4].copy_from_slice(word);
            }
            for (u, word) in src[16..144].chunks_exact(4).enumerate() {
                dst[64 + 16 * u + 4 * r..][..4].copy_from_slice(word);
            }
        }
        GgmlType::Q6_Kx4 => {
            dst[2 * r..2 * r + 2].copy_from_slice(&src[208..210]);
            for c in 0..16 {
                dst[8 + 4 * c + r] = src[192 + c];
            }
            for c in 0..16 {
                // Elements 16c..16c+16 have their low bits in 16 bytes of
                // one run, and their high bits in 16 bytes of another.
                let e = 16 * c;
                let (lo, ls, hi, hs) = q6_k_fields(e);
                let (low, high) = (&src[lo..lo + 16], &src[hi..hi + 16]);
                let v: [u8; 16] =
                    core::array::from_fn(|i| ((low[i] >> ls) & 15) | (((high[i] >> hs) & 3) << 4));
                let at = 72 + 48 * c + 4 * r;
                for k in 0..3 {
                    let out: &mut [u8] = &mut dst[at + 16 * k..][..4];
                    for (j, o) in out.iter_mut().enumerate() {
                        *o = v[4 * k + j] | (((v[12 + j] >> (2 * k)) & 3) << 6);
                    }
                }
            }
        }
        _ => unreachable!("an interleaved K type"),
    }
}

/// Row `r`'s block in the GGUF layout, from the group block `src`.
fn unpack_kx4_row(ty: GgmlType, src: &[u8], r: usize, out: &mut [u8]) {
    match ty {
        GgmlType::Q4_Kx4 => {
            for (o, v) in out.iter_mut().enumerate() {
                *v = src[q4_kx4_offset(r, o)];
            }
        }
        GgmlType::Q6_Kx4 => {
            out.fill(0);
            out[208..210].copy_from_slice(&src[2 * r..2 * r + 2]);
            for c in 0..16 {
                out[192 + c] = src[8 + 4 * c + r];
            }
            for e in 0..QK_K {
                let (c, w, j) = (e / 16, e % 16 / 4, e % 4);
                let at = 72 + 48 * c + 4 * r + j;
                let v = if w < 3 {
                    src[at + 16 * w] & 63
                } else {
                    (src[at] >> 6) | (src[at + 16] >> 6) << 2 | (src[at + 32] >> 6) << 4
                };
                let (lo, ls, hi, hs) = q6_k_fields(e);
                out[lo] |= (v & 15) << ls;
                out[hi] |= (v >> 4) << hs;
            }
        }
        _ => unreachable!("an interleaved K type"),
    }
}

/// Scratch bytes [`repack_kx4`] needs for a `ty` (`Q4_Kx4` or `Q6_Kx4`) matrix
/// of `cols` columns (four rows), or `None` for another type or if `cols` is
/// not whole blocks.
pub const fn kx4_scratch_bytes(ty: GgmlType, cols: usize) -> Option<usize> {
    if !matches!(ty, GgmlType::Q4_Kx4 | GgmlType::Q6_Kx4) {
        return None;
    }
    match ty.row_bytes(cols) {
        Some(rb) => rb.checked_mul(4),
        None => None,
    }
}

/// Rewrites the row groups `groups` of a `rows × cols` `Q4_K` / `Q6_K` matrix
/// in place into `ty` (`Q4_Kx4` / `Q6_Kx4`). Rows after the last whole group
/// stay as they are. Returns `false`, changing nothing, if a shape, range or
/// the scratch does not fit.
pub fn repack_kx4(
    ty: GgmlType,
    data: &mut [u8],
    rows: usize,
    cols: usize,
    groups: Range<usize>,
    scratch: &mut [u8],
) -> bool {
    let Some(need) = kx4_scratch_bytes(ty, cols) else {
        return false;
    };
    let rb = need / 4;
    if rows.checked_mul(rb) != Some(data.len()) || groups.end > rows / 4 || scratch.len() < need {
        return false;
    }
    let bytes = ty.block_bytes();
    for g in groups {
        let group = &mut data[g * need..(g + 1) * need];
        scratch[..need].copy_from_slice(group);
        for (b, dst) in group.chunks_exact_mut(4 * bytes).enumerate() {
            for r in 0..4 {
                let o = r * rb + b * bytes;
                pack_kx4_row(ty, &scratch[o..o + bytes], r, dst);
            }
        }
    }
    true
}

/// Bytes of one interleaved block group of [`GgmlType::Q4_0x4`]: four f16
/// scales then 64 packed bytes.
pub const Q4_0X4_GROUP_BLOCK_BYTES: usize = 4 * Q4_0_BLOCK_BYTES;

/// Scratch bytes [`repack_q4_0x4`] needs for a matrix of `cols` columns
/// (one group of four rows), or `None` if `cols` is not whole blocks.
pub const fn q4_0x4_scratch_bytes(cols: usize) -> Option<usize> {
    match GgmlType::Q4_0.row_bytes(cols) {
        Some(rb) => rb.checked_mul(4),
        None => None,
    }
}

/// Repacks the row groups `groups` (group `g` = rows `4g..4g+4`) of a GGUF
/// `Q4_0` matrix in place into the [`GgmlType::Q4_0x4`] layout. Rows after
/// the last full group are left unchanged. For every block `b` of group `g`
/// the group's bytes hold, at `b * 72`: the four rows' f16 scales (8 bytes),
/// then four 16-byte chunks where chunk `k` is `qs[row][4k..4k+4] ^ 0x88`
/// for rows 0..4 in order. Same total size, so no second copy of the model.
///
/// Call it over all groups `0..rows / 4` exactly once before building a
/// `Q4_0x4` [`WeightMatrix`] over `data`; callers may split the range to
/// check for cancellation between calls. Returns `false` (and changes
/// nothing) on a shape mismatch or a too-small `scratch`
/// ([`q4_0x4_scratch_bytes`]).
pub fn repack_q4_0x4(
    data: &mut [u8],
    rows: usize,
    cols: usize,
    groups: core::ops::Range<usize>,
    scratch: &mut [u8],
) -> bool {
    let Some(rb) = GgmlType::Q4_0.row_bytes(cols) else {
        return false;
    };
    if cols == 0
        || rows.checked_mul(rb) != Some(data.len())
        || groups.end > rows / 4
        || scratch.len() < 4 * rb
    {
        return false;
    }
    let nb = cols / QK;
    let tmp = &mut scratch[..4 * rb];
    for g in groups {
        let grp = &mut data[g * 4 * rb..(g + 1) * 4 * rb];
        tmp.copy_from_slice(grp);
        for b in 0..nb {
            let o = b * Q4_0X4_GROUP_BLOCK_BYTES;
            for i in 0..4 {
                let src = &tmp[i * rb + b * Q4_0_BLOCK_BYTES..][..Q4_0_BLOCK_BYTES];
                grp[o + 2 * i..o + 2 * i + 2].copy_from_slice(&src[..2]);
                for k in 0..4 {
                    for j in 0..4 {
                        grp[o + 8 + 16 * k + 4 * i + j] = src[2 + 4 * k + j] ^ 0x88;
                    }
                }
            }
        }
    }
    true
}

/// Bytes of one block group of [`GgmlType::Q4_0r4`]: four f16 scales then the
/// 16 weight bytes of each row.
pub const Q4_0R4_GROUP_BLOCK_BYTES: usize = 4 * Q4_0_BLOCK_BYTES;

/// Like [`repack_q4_0x4`], into the [`GgmlType::Q4_0r4`] layout: at `b * 72`
/// the four rows' f16 scales, then the 16 weight bytes of rows 0 to 3, as they
/// are in the file.
pub fn repack_q4_0r4(
    data: &mut [u8],
    rows: usize,
    cols: usize,
    groups: core::ops::Range<usize>,
    scratch: &mut [u8],
) -> bool {
    let Some(rb) = GgmlType::Q4_0.row_bytes(cols) else {
        return false;
    };
    if cols == 0
        || rows.checked_mul(rb) != Some(data.len())
        || groups.end > rows / 4
        || scratch.len() < 4 * rb
    {
        return false;
    }
    let tmp = &mut scratch[..4 * rb];
    for g in groups {
        let grp = &mut data[g * 4 * rb..(g + 1) * 4 * rb];
        tmp.copy_from_slice(grp);
        for (b, o) in grp.chunks_exact_mut(Q4_0R4_GROUP_BLOCK_BYTES).enumerate() {
            for i in 0..4 {
                let src = &tmp[i * rb + b * Q4_0_BLOCK_BYTES..][..Q4_0_BLOCK_BYTES];
                o[2 * i..2 * i + 2].copy_from_slice(&src[..2]);
                o[8 + 16 * i..24 + 16 * i].copy_from_slice(&src[2..]);
            }
        }
    }
    true
}

/// Bytes of one interleaved block group of [`GgmlType::Q8_0x4`]: four f16
/// scales then 128 packed bytes (eight 16-byte chunks).
pub const Q8_0X4_GROUP_BLOCK_BYTES: usize = 4 * Q8_0_BLOCK_BYTES;

/// Scratch bytes [`repack_q8_0x4`] needs for a matrix of `cols` columns
/// (one group of four rows), or `None` if `cols` is not whole blocks.
pub const fn q8_0x4_scratch_bytes(cols: usize) -> Option<usize> {
    match GgmlType::Q8_0.row_bytes(cols) {
        Some(rb) => rb.checked_mul(4),
        None => None,
    }
}

/// Repacks the row groups `groups` (group `g` = rows `4g..4g+4`) of a GGUF
/// `Q8_0` matrix in place into the [`GgmlType::Q8_0x4`] layout. Rows after
/// the last full group are left unchanged. For every block `b` of group `g`
/// the group's bytes hold, at `b * 136`: the four rows' f16 scales (8 bytes),
/// then eight 16-byte chunks where chunk `k` holds bytes `4k..4k+4` of row
/// `0..4` in order. Same total size, so no second copy of the model.
///
/// Call it over all groups `0..rows / 4` exactly once before building a
/// `Q8_0x4` [`WeightMatrix`] over `data`; callers may split the range to
/// check for cancellation between calls. Returns `false` (and changes
/// nothing) on a shape mismatch or a too-small `scratch`
/// ([`q8_0x4_scratch_bytes`]).
pub fn repack_q8_0x4(
    data: &mut [u8],
    rows: usize,
    cols: usize,
    groups: core::ops::Range<usize>,
    scratch: &mut [u8],
) -> bool {
    let Some(rb) = GgmlType::Q8_0.row_bytes(cols) else {
        return false;
    };
    if cols == 0
        || rows.checked_mul(rb) != Some(data.len())
        || groups.end > rows / 4
        || scratch.len() < 4 * rb
    {
        return false;
    }
    let nb = cols / QK;
    let tmp = &mut scratch[..4 * rb];
    for g in groups {
        let grp = &mut data[g * 4 * rb..(g + 1) * 4 * rb];
        tmp.copy_from_slice(grp);
        for b in 0..nb {
            let o = b * Q8_0X4_GROUP_BLOCK_BYTES;
            for i in 0..4 {
                let src = &tmp[i * rb + b * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
                grp[o + 2 * i..o + 2 * i + 2].copy_from_slice(&src[..2]);
                for k in 0..8 {
                    for j in 0..4 {
                        grp[o + 8 + 16 * k + 4 * i + j] = src[2 + 4 * k + j];
                    }
                }
            }
        }
    }
    true
}

/// An activation vector prepared for a matvec. `q8` holds `x` quantized to
/// `Q8_0` (`cols / 32` blocks) and must be present for `Q8_0`/`Q4_0`/`Q4_0x4`/`Q8_0x4`
/// weights; `q8_k` holds `x` quantized to `Q8_K` (`cols / 256` super-blocks)
/// and must be present for K-family weights
/// ([`GgmlType::is_q8_k_activated`]). Quantize once per
/// vector, then share across rows/workers.
#[derive(Clone, Copy, Debug)]
pub struct Activation<'a> {
    pub f32: &'a [f32],
    pub q8: Option<&'a [u8]>,
    pub q8_k: Option<&'a [u8]>,
}

/// What a session is doing, for backends whose choice of device depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// A prompt chunk, or a speculative verification batch.
    Prefill,
    /// One generated token.
    Decode,
}

/// Hot-path kernels. Every implementation must be numerically equivalent to
/// `backend-scalar` within the tolerances its tests document.
///
/// Implementations are stateless or internally immutable and are shared
/// across worker threads (`Sync`).
pub trait Backend: Sync {
    /// Stable identifier recorded in benchmark output, e.g. `"scalar"`,
    /// `"aarch64-neon-dotprod"`.
    fn name(&self) -> &'static str;

    /// The calls that follow belong to `phase`. Only where each matmul runs
    /// may depend on it, never its result: no state is moved between phases.
    fn begin_phase(&self, _phase: Phase) {}

    /// Whether `matmul` should get all rows of `w` in one call from the
    /// dispatching thread instead of row ranges from the worker pool: true
    /// for a backend that runs `w` on an accelerator.
    fn takes_whole(&self, _w: &WeightMatrix<'_>) -> bool {
        false
    }

    /// Whether an accelerator takes part of the rows of `w`: the dispatching
    /// thread then uses [`Self::start_matmul`].
    fn shares(&self, _w: &WeightMatrix<'_>) -> bool {
        false
    }

    /// True when results written since the last [`Self::begin_phase`] may be
    /// wrong or missing, because rows of a matrix could not be computed. A
    /// matmul returns nothing, so whoever runs a model asks after each step
    /// and uses none of it: no logits, keys, values or state.
    ///
    /// Without a default, so that no wrapper can forget to pass it on.
    fn lost(&self) -> bool;

    /// Whether a prompt `matmul` of `w` does work once a call that should
    /// not be repeated for every few rows (interleaving the activations), so
    /// a caller splitting by rows should pass as many rows a call as it can.
    fn wants_wide_rows(&self, _w: &WeightMatrix<'_>) -> bool {
        false
    }

    /// Start computing rows `0..n` of this `matmul` on an accelerator, without
    /// waiting, and return `n` (0: nothing was started). The caller computes
    /// rows `n..` and then calls [`Self::finish_matmul`] with the same
    /// arguments, once.
    fn start_matmul(
        &self,
        _w: &WeightMatrix<'_>,
        _x: &[f32],
        _xq: Option<&[u8]>,
        _xq_k: Option<&[u8]>,
        _tokens: usize,
    ) -> usize {
        0
    }

    /// Wait for the rows of [`Self::start_matmul`] and write them into `out`,
    /// which holds all `tokens * w.rows()` results, token by token. False:
    /// nothing was written and the caller must compute those rows.
    fn finish_matmul(
        &self,
        _w: &WeightMatrix<'_>,
        _x: &[f32],
        _xq: Option<&[u8]>,
        _xq_k: Option<&[u8]>,
        _tokens: usize,
        _out: &mut [f32],
    ) -> bool {
        false
    }

    /// `out[i] = Σ_c W[rows.start + i, c] · x[c]` for every row in `rows`.
    /// Panics if `out.len() != rows.len()`, `rows.end > w.rows()`,
    /// `x.f32.len() != w.cols()`, or `q8` is missing for a quantized weight.
    fn matvec(&self, w: &WeightMatrix<'_>, x: &Activation<'_>, rows: Range<usize>, out: &mut [f32]);

    /// GGML `quantize_row_q8_0_reference`: `x.len()` multiple of 32,
    /// `out.len() == x.len() / 32 * Q8_0_BLOCK_BYTES`.
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]);

    /// GGML `quantize_row_q8_K_ref`: `x.len()` multiple of 256,
    /// `out.len() == x.len() / 256 * Q8_K_BLOCK_BYTES`.
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]);

    /// `out[i] = x[i] / sqrt(mean(x²) + eps) * weight[i]`.
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32);

    /// In-place numerically stable softmax.
    fn softmax(&self, x: &mut [f32]);

    fn dot(&self, a: &[f32], b: &[f32]) -> f32;

    /// `y += a · x`.
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]);

    /// `gate[i] = silu(gate[i]) * up[i]` (SwiGLU).
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]);

    /// Causal depthwise conv + SiLU over `channels` independent channels for
    /// one token. `data[..channels]` is the input row and is overwritten with
    /// the outputs; `state` is `[channels][kernel - 1]` oldest-first and is
    /// shifted in place; `weights` is `[channels][kernel]`. The default is
    /// the scalar reference: per channel, accumulate `history[j] * w[j]` in
    /// ascending `j` order (then `x * w[last]`) with separate f32 mul/add
    /// (no FMA), shift history, and apply `x / (1 + expf(-x))`. Overrides
    /// must preserve bit-identical outputs and state.
    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        assert!(channels > 0, "conv_silu: channels must be > 0");
        assert!(
            !weights.is_empty() && weights.len().is_multiple_of(channels),
            "conv_silu: weights must be channels * kernel"
        );
        let kernel = weights.len() / channels;
        let prev = kernel - 1;
        assert!(
            data.len() >= channels,
            "conv_silu: data shorter than channels"
        );
        assert!(
            state.len() >= channels * prev,
            "conv_silu: state shorter than channels * (kernel - 1)"
        );
        for c in 0..channels {
            let hist = &mut state[c * prev..(c + 1) * prev];
            let w = &weights[c * kernel..(c + 1) * kernel];
            let x = data[c];
            let mut sum = 0.0f32;
            for j in 0..prev {
                sum += hist[j] * w[j];
            }
            sum += x * w[prev];
            if prev > 0 {
                for j in 0..prev - 1 {
                    hist[j] = hist[j + 1];
                }
                hist[prev - 1] = x;
            }
            data[c] = sum / (1.0 + math::expf(-sum));
        }
    }

    /// Batched matvec: for every token `t in 0..tokens` and row
    /// `i in 0..rows.len()`, `out[t * rows.len() + i] =
    /// Σ_c W[rows.start + i, c] · x[t * w.cols() + c]`.
    ///
    /// `x` is `tokens × w.cols()` row-major. `xq` is required for Q8_0-
    /// activated weights (`Q4_0`/`Q8_0`/`Q4_0x4`/`Q8_0x4`) and holds `tokens`
    /// consecutive Q8_0 rows (`w.cols() / 32 * Q8_0_BLOCK_BYTES` bytes each);
    /// `xq_k` is required for Q8_K-activated weights
    /// ([`GgmlType::is_q8_k_activated`])
    /// and holds `tokens` consecutive Q8_K rows (`w.cols() / 256 *
    /// Q8_K_BLOCK_BYTES` bytes each). Both are ignored for F32/F16. `out` is
    /// `tokens × rows.len()` row-major. Panics on any shape mismatch
    /// (`out.len() != tokens * rows.len()`, `rows.end > w.rows()`,
    /// `x.len() != tokens * w.cols()`, or missing/wrong-length quantized
    /// activations for a quantized `w`).
    ///
    /// The default implementation calls `matvec` once per token; overrides
    /// may reuse weights across the token batch but MUST keep the same
    /// numerical semantics (exact integer block sums for Q8_0/Q4_0 and K
    /// quants; only f32 accumulation order may differ, with the same
    /// tolerances as `matvec`).
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        let row_count = rows.len();
        assert_eq!(out.len(), tokens * row_count);
        assert!(rows.end <= w.rows());
        assert_eq!(x.len(), tokens * w.cols());
        let cols = w.cols();
        let qrow = cols / QK * Q8_0_BLOCK_BYTES;
        let qrow_k = cols / QK_K * Q8_K_BLOCK_BYTES;
        match w.ty().activation_kind() {
            Some(ActivationKind::Q8_0) => {
                let q = xq.expect("quantized matmul requires q8 activations");
                assert_eq!(q.len(), tokens * qrow);
            }
            Some(ActivationKind::Q8_K) => {
                let q = xq_k.expect("K-quant matmul requires Q8_K activations");
                assert_eq!(q.len(), tokens * qrow_k);
            }
            None => {}
        }
        for t in 0..tokens {
            let act = Activation {
                f32: &x[t * cols..(t + 1) * cols],
                q8: xq.map(|q| &q[t * qrow..(t + 1) * qrow]),
                q8_k: xq_k.map(|q| &q[t * qrow_k..(t + 1) * qrow_k]),
            };
            self.matvec(
                w,
                &act,
                rows.clone(),
                &mut out[t * row_count..(t + 1) * row_count],
            );
        }
    }

    /// [`Backend::attention_head_batch`] over binary16 K/V rows. Overrides
    /// must give each token the bits of [`Backend::attention_head_f16`].
    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u16],
        v: &[u16],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        assert_eq!(kv_lens.len(), n);
        for (i, &kv_len) in kv_lens.iter().enumerate() {
            let (q_off, s_off, o_off) = (i * q_stride, i * scores_stride, i * out_stride);
            self.attention_head_f16(
                &q[q_off..q_off + head_dim],
                &k[..kv_len * head_dim],
                &v[..kv_len * head_dim],
                kv_len,
                head_dim,
                scale,
                &mut scores[s_off..s_off + kv_len],
                &mut out[o_off..o_off + head_dim],
            );
        }
    }

    /// F16-KV variant of [`Backend::attention_head`]: `k` and `v` are
    /// contiguous per-head blocks of IEEE half values (`u16`), widened to
    /// f32 on read. Same shapes, score fill, softmax and output contract as
    /// `attention_head`. The default implementation follows the scalar
    /// reference order (widening dot, `softmax`, widening V accumulation).
    #[allow(clippy::too_many_arguments)]
    fn attention_head_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        assert_eq!(q.len(), head_dim);
        assert_eq!(k.len(), kv_len * head_dim);
        assert_eq!(v.len(), kv_len * head_dim);
        assert!(scores.len() >= kv_len);
        assert_eq!(out.len(), head_dim);
        for t in 0..kv_len {
            let kr = &k[t * head_dim..(t + 1) * head_dim];
            let mut s = 0f32;
            for d in 0..head_dim {
                s += q[d] * f16::f16_to_f32(kr[d]);
            }
            scores[t] = s * scale;
        }
        self.softmax(&mut scores[..kv_len]);
        out.fill(0.0);
        for t in 0..kv_len {
            let p = scores[t];
            let vr = &v[t * head_dim..(t + 1) * head_dim];
            for d in 0..head_dim {
                out[d] += p * f16::f16_to_f32(vr[d]);
            }
        }
    }

    /// Q8_0-KV variant of [`Backend::attention_head`]: `k` and `v` are
    /// contiguous per-head blocks of GGML `Q8_0` rows (`head_dim / 32`
    /// blocks per row; each block is `f16 d` + `i8[32]`, value = `d * qs`).
    /// `head_dim` must be a multiple of 32. The default implementation is the
    /// scalar reference: widening dot in block order, `softmax`, widening V
    /// accumulation in block order.
    #[allow(clippy::too_many_arguments)]
    fn attention_head_q8(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        assert_eq!(q.len(), head_dim);
        assert!(head_dim.is_multiple_of(QK));
        let row_bytes = head_dim / QK * Q8_0_BLOCK_BYTES;
        assert_eq!(k.len(), kv_len * row_bytes);
        assert_eq!(v.len(), kv_len * row_bytes);
        assert!(scores.len() >= kv_len);
        assert_eq!(out.len(), head_dim);
        for t in 0..kv_len {
            let kr = &k[t * row_bytes..(t + 1) * row_bytes];
            let mut s = 0f32;
            for (b, blk) in kr.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..QK {
                    let v = d * f32::from(blk[2 + i] as i8);
                    s += q[b * QK + i] * v;
                }
            }
            scores[t] = s * scale;
        }
        self.softmax(&mut scores[..kv_len]);
        out.fill(0.0);
        for t in 0..kv_len {
            let p = scores[t];
            let vr = &v[t * row_bytes..(t + 1) * row_bytes];
            for (b, blk) in vr.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
                let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..QK {
                    out[b * QK + i] += p * (d * f32::from(blk[2 + i] as i8));
                }
            }
        }
    }

    /// One head of scaled dot-product attention over contiguous per-head K/V
    /// blocks: `k` and `v` are `kv_len × head_dim` row-major slices for a
    /// single KV head. Fills `scores[..kv_len]` with `dot(q, K[t]) * scale`,
    /// applies stable softmax, and overwrites `out` (`out.len() ==
    /// head_dim`) with `Σ_t prob[t] · V[t]`.
    ///
    /// Panics if `q.len() != head_dim`, `k.len() != kv_len * head_dim`,
    /// `v.len() != kv_len * head_dim`, `scores.len() < kv_len`, or
    /// `out.len() != head_dim`. The default implementation composes `dot`,
    /// `softmax` and `axpy` in increasing `t` order, so overrides must match
    /// those primitives' documented tolerances.
    #[allow(clippy::too_many_arguments)]
    fn attention_head(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        assert_eq!(q.len(), head_dim);
        assert_eq!(k.len(), kv_len * head_dim);
        assert_eq!(v.len(), kv_len * head_dim);
        assert!(scores.len() >= kv_len);
        assert_eq!(out.len(), head_dim);
        for t in 0..kv_len {
            let kr = &k[t * head_dim..(t + 1) * head_dim];
            scores[t] = self.dot(q, kr) * scale;
        }
        self.softmax(&mut scores[..kv_len]);
        out.fill(0.0);
        for t in 0..kv_len {
            let vr = &v[t * head_dim..(t + 1) * head_dim];
            self.axpy(scores[t], vr, out);
        }
    }

    /// Multi-token F32-KV attention for `n` (1..=8) queries of one head
    /// sharing the same contiguous K/V rows. Token `i` has query
    /// `q[i * q_stride ..][..head_dim]`, attends to the prefix of `kv_lens[i]`
    /// rows of `k`/`v` (`max(kv_lens) * head_dim` elements each), writes its
    /// `kv_lens[i]` scores at `scores[i * scores_stride ..]` and its output at
    /// `out[i * out_stride ..][..head_dim]`. Getting a head's shared K/V rows
    /// processed once for several consecutive tokens must not change any
    /// token's arithmetic: the default implementation simply calls
    /// [`Backend::attention_head`] once per token, and overrides must be
    /// bit-identical to that per-token result.
    ///
    /// Panics on shape mismatch.
    #[allow(clippy::too_many_arguments)]
    fn attention_head_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        v: &[f32],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        assert_eq!(kv_lens.len(), n);
        assert!(n <= 8);
        assert!(q.len() >= (n.saturating_sub(1)) * q_stride + head_dim);
        let max_kv = kv_lens.iter().copied().max().unwrap_or(0);
        assert_eq!(k.len(), max_kv * head_dim);
        assert_eq!(v.len(), max_kv * head_dim);
        assert!(scores.len() >= (n.saturating_sub(1)) * scores_stride + max_kv);
        assert!(out.len() >= (n.saturating_sub(1)) * out_stride + head_dim);
        for (i, &kv_len) in kv_lens.iter().enumerate() {
            let q_off = i * q_stride;
            let s_off = i * scores_stride;
            let o_off = i * out_stride;
            self.attention_head(
                &q[q_off..q_off + head_dim],
                &k[..kv_len * head_dim],
                &v[..kv_len * head_dim],
                kv_len,
                head_dim,
                scale,
                &mut scores[s_off..s_off + kv_len],
                &mut out[o_off..o_off + head_dim],
            );
        }
    }
    /// `out[t] = scale * dot(q, row t)` over `out.len()` rows of `codec`.
    /// Overrides stay within `1e-5 * max(1, |ref|)` of [`kv::scores_scalar`]
    /// per unit of `|q||k|`. Panics on shape mismatch.
    fn kv_scores(&self, codec: kv::KvCodec, q: &[f32], rows: &[u8], scale: f32, out: &mut [f32]) {
        kv::scores_scalar(codec, q, rows, scale, out);
    }

    /// `out += p[t] * row t` over `p.len()` rows of `codec`, with the
    /// tolerance of [`Backend::kv_scores`]. Panics on shape mismatch.
    fn kv_accumulate(&self, codec: kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        kv::accumulate_scalar(codec, p, rows, out);
    }

    /// [`Backend::kv_scores`] for four queries over the same rows; query `i`
    /// writes the `i`-th quarter of `out`.
    fn kv_scores4(
        &self,
        codec: kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        assert_eq!(out.len() % 4, 0);
        let n = out.len() / 4;
        for (i, q) in q.into_iter().enumerate() {
            self.kv_scores(codec, q, rows, scale, &mut out[i * n..(i + 1) * n]);
        }
    }

    /// [`Backend::kv_accumulate`] for four queries over the same rows: quarter
    /// `i` of `p` into quarter `i` of `out`.
    fn kv_accumulate4(&self, codec: kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        assert_eq!((p.len() % 4, out.len() % 4), (0, 0));
        let (n, d) = (p.len() / 4, out.len() / 4);
        for i in 0..4 {
            let out = &mut out[i * d..(i + 1) * d];
            self.kv_accumulate(codec, &p[i * n..(i + 1) * n], rows, out);
        }
    }

    /// See [`kv::weights_scalar`]; overrides stay within `1e-6` per weight.
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        kv::weights_scalar(logits, floor)
    }

    /// Single-token gated DeltaNet recurrence (Qwen3.5). Default is the
    /// scalar reference [`delta_net_step_scalar`]; a backend override must
    /// document its numerical tolerance in its tests. Panics on shape
    /// mismatch, like the other kernels.
    #[allow(clippy::too_many_arguments)]
    fn delta_net_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        gate: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        delta_net_step_scalar(state, q, k, v, beta, gate, delta, out);
    }
}

/// Scalar reference for the gated DeltaNet single-token recurrence
/// (Qwen3.5): `state` is the transposed recurrent matrix `M[j * S + i] =
/// S[i][j]`, `S = v.len()`. Decays the state by `exp(gate)`, computes
/// `delta[j] = (v[j] - dot(M[j], k)) * beta`, updates `M[j] += k * delta[j]`,
/// and writes `out[j] = dot(M[j], q) / sqrt(S)`. Qwen3.5 uses this exact
/// scalar reference; backends may override [`Backend::delta_net_step`] with
/// vectorised kernels that match it within their documented tolerance.
#[allow(clippy::too_many_arguments)]
pub fn delta_net_step_scalar(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    gate: f32,
    delta: &mut [f32],
    out: &mut [f32],
) {
    let s = v.len();
    assert_eq!(state.len(), s * s);
    assert_eq!(q.len(), s);
    assert_eq!(k.len(), s);
    assert!(delta.len() >= s);
    assert!(out.len() >= s);
    let decay = math::expf(gate);
    for e in state.iter_mut() {
        *e *= decay;
    }
    for j in 0..s {
        let row = &state[j * s..(j + 1) * s];
        let mut sum = 0.0f32;
        for i in 0..s {
            sum += row[i] * k[i];
        }
        delta[j] = (v[j] - sum) * beta;
    }
    for j in 0..s {
        let d = delta[j];
        let row = &mut state[j * s..(j + 1) * s];
        for i in 0..s {
            row[i] += k[i] * d;
        }
    }
    let scale = 1.0 / math::sqrtf(s as f32);
    for j in 0..s {
        let row = &state[j * s..(j + 1) * s];
        let mut sum = 0.0f32;
        for i in 0..s {
            sum += row[i] * q[i];
        }
        out[j] = sum * scale;
    }
}

/// Reads a little-endian f32 at byte offset `i * 4` (alignment-agnostic).
#[inline]
pub fn read_f32(b: &[u8], i: usize) -> f32 {
    let o = i * 4;
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Copies a little-endian f32 byte slice into `out` (`out.len() * 4 == b.len()`).
pub fn copy_f32_le(b: &[u8], out: &mut [f32]) {
    assert_eq!(b.len(), out.len() * 4);
    for (o, c) in out.iter_mut().zip(b.chunks_exact(4)) {
        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
}

/// Dequantizes `Q4_K` blocks (GGML `dequantize_row_q4_K` operation order).
pub fn dequantize_row_q4_k(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * Q4_K_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(Q4_K_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..4 + K_SCALE_SIZE];
        let qs = &blk[4 + K_SCALE_SIZE..];
        let mut is = 0usize;
        for chunk in 0..QK_K / 64 {
            let q = &qs[chunk * 32..chunk * 32 + 32];
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = min * f32::from(m);
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = min * f32::from(m);
            let base = chunk * 64;
            for l in 0..32 {
                o[base + l] = d1 * f32::from(q[l] & 0x0F) - m1;
                o[base + 32 + l] = d2 * f32::from(q[l] >> 4) - m2;
            }
            is += 2;
        }
    }
}

/// Dequantizes `Q5_K` blocks (GGML `dequantize_row_q5_K` operation order).
pub fn dequantize_row_q5_k(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * Q5_K_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(Q5_K_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..4 + K_SCALE_SIZE];
        let qh = &blk[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
        let qs = &blk[4 + K_SCALE_SIZE + QK_K / 8..];
        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;
        for chunk in 0..QK_K / 64 {
            let ql = &qs[chunk * 32..chunk * 32 + 32];
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * f32::from(sc);
            let m1 = min * f32::from(m);
            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * f32::from(sc);
            let m2 = min * f32::from(m);
            let base = chunk * 64;
            for l in 0..32 {
                let lo = (ql[l] & 0x0F) + if qh[l] & u1 != 0 { 16 } else { 0 };
                let hi = (ql[l] >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                o[base + l] = d1 * f32::from(lo) - m1;
                o[base + 32 + l] = d2 * f32::from(hi) - m2;
            }
            is += 2;
            if chunk + 1 < QK_K / 64 {
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

/// Dequantizes `Q6_K` blocks (GGML `dequantize_row_q6_K` operation order).
pub fn dequantize_row_q6_k(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * Q6_K_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(Q6_K_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let ql = &blk[..QK_K / 2];
        let qh = &blk[QK_K / 2..QK_K / 2 + QK_K / 4];
        let scales = &blk[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
        for half in 0..2 {
            let qlh = &ql[half * 64..half * 64 + 64];
            let qhh = &qh[half * 32..half * 32 + 32];
            let sch = &scales[half * 8..half * 8 + 8];
            let oh = half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((qlh[l] & 0x0F) | ((qhh[l] & 3) << 4)) as i8 - 32;
                let q2 = ((qlh[l + 32] & 0x0F) | (((qhh[l] >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) as i8 - 32;
                o[oh + l] = d * f32::from(sch[is] as i8) * f32::from(q1);
                o[oh + l + 32] = d * f32::from(sch[is + 2] as i8) * f32::from(q2);
                o[oh + l + 64] = d * f32::from(sch[is + 4] as i8) * f32::from(q3);
                o[oh + l + 96] = d * f32::from(sch[is + 6] as i8) * f32::from(q4);
            }
        }
    }
}

/// Dequantizes `Q2_K` blocks (GGML `dequantize_row_q2_K` operation order).
pub fn dequantize_row_q2_k(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * Q2_K_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(Q2_K_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let scales = &blk[..16];
        let qs = &blk[16..80];
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let min = f16::f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        for (n, v) in o.iter_mut().enumerate() {
            let sc = scales[n / 16];
            let q = (qs[(n / 128) * 32 + n % 32] >> (2 * ((n / 32) % 4))) & 3;
            let dl = d * f32::from(sc & 0x0F);
            let ml = min * f32::from(sc >> 4);
            *v = dl * f32::from(q) - ml;
        }
    }
}

/// Dequantizes `Q3_K` blocks (GGML `dequantize_row_q3_K` operation order).
pub fn dequantize_row_q3_k(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * Q3_K_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(Q3_K_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let scales = q3_k_scales(&blk[96..108]);
        let quants = q3_k_quants(blk);
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        for (n, v) in o.iter_mut().enumerate() {
            let dl = d * f32::from(i16::from(scales[n / 16]) - 32);
            *v = dl * f32::from(quants[n]);
        }
    }
}

/// Dequantizes `TQ1_0` blocks (GGML `dequantize_row_tq1_0` operation order).
pub fn dequantize_row_tq1_0(src: &[u8], out: &mut [f32]) {
    assert_eq!(out.len() % QK_K, 0);
    assert_eq!(src.len(), out.len() / QK_K * TQ1_0_BLOCK_BYTES);
    for (blk, o) in src
        .chunks_exact(TQ1_0_BLOCK_BYTES)
        .zip(out.chunks_exact_mut(QK_K))
    {
        let d = f16::f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
        for (v, t) in o.iter_mut().zip(tq1_0_trits(blk)) {
            *v = f32::from(t) * d;
        }
    }
}

/// Dequantizes one row of `n` elements of type `ty` into `out`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(Some(src.len()), ty.row_bytes(n));
    match ty {
        GgmlType::F32 => copy_f32_le(src, out),
        GgmlType::F16 => {
            for (o, c) in out.iter_mut().zip(src.chunks_exact(2)) {
                *o = f16::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        GgmlType::Q8_0 => {
            for (blk, o) in src
                .chunks_exact(Q8_0_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(QK))
            {
                let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for (v, &q) in o.iter_mut().zip(&blk[2..]) {
                    *v = d * f32::from(q as i8);
                }
            }
        }
        GgmlType::Q4_0x4
        | GgmlType::Q4_0r4
        | GgmlType::Q8_0x4
        | GgmlType::Q4_Kx4
        | GgmlType::Q6_Kx4 => {
            panic!("dequantize_row on interleaved layout: use WeightMatrix::dequantize_row")
        }
        GgmlType::Q4_0 => {
            for (blk, o) in src
                .chunks_exact(Q4_0_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(QK))
            {
                let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..QK / 2 {
                    let q = blk[2 + j];
                    o[j] = d * f32::from((q & 0x0F) as i8 - 8);
                    o[j + QK / 2] = d * f32::from((q >> 4) as i8 - 8);
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk, o) in src
                .chunks_exact(Q4_1_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(QK))
            {
                let d = f16::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let min = f16::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                for j in 0..QK / 2 {
                    let q = blk[4 + j];
                    o[j] = d * f32::from(q & 0x0F) + min;
                    o[j + QK / 2] = d * f32::from(q >> 4) + min;
                }
            }
        }
        GgmlType::Q4_K => dequantize_row_q4_k(src, out),
        GgmlType::Q5_K => dequantize_row_q5_k(src, out),
        GgmlType::Q6_K => dequantize_row_q6_k(src, out),
        GgmlType::Q2_K => dequantize_row_q2_k(src, out),
        GgmlType::Q3_K => dequantize_row_q3_k(src, out),
        GgmlType::TQ1_0 => dequantize_row_tq1_0(src, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bytes() {
        assert_eq!(GgmlType::Q8_0.row_bytes(64), Some(68));
        assert_eq!(GgmlType::Q4_0.row_bytes(64), Some(36));
        assert_eq!(GgmlType::Q4_0.row_bytes(33), None);
        assert_eq!(GgmlType::F32.row_bytes(usize::MAX), None);
    }

    #[test]
    fn dequant_q4_0() {
        let mut blk = [0u8; Q4_0_BLOCK_BYTES];
        blk[..2].copy_from_slice(&f16::f32_to_f16(0.5).to_le_bytes());
        blk[2] = 0xF0; // low nibble 0 -> -8, high nibble 15 -> 7
        let mut out = [0f32; QK];
        dequantize_row(GgmlType::Q4_0, &blk, &mut out);
        assert_eq!(out[0], -4.0);
        assert_eq!(out[16], 3.5);
    }

    #[test]
    fn quantized_weight_matrix_rejects_unblocked_width() {
        // A quantized width not divisible by 32 must not construct: the NEON
        // kernels treat every row as whole 34/18-byte blocks.
        for ty in [GgmlType::Q4_0, GgmlType::Q8_0] {
            for cols in [1, 16, 31, 33, 47] {
                assert!(
                    WeightMatrix::new(ty, 1, cols, &[]).is_none(),
                    "{ty:?} {cols}"
                );
            }
            // Even an oversized slice cannot bypass shape validation.
            let data = [0u8; 64];
            assert!(WeightMatrix::new(ty, 1, 33, &data).is_none(), "{ty:?}");
            let block = ty.block_bytes();
            let bytes = [0u8; 2 * Q8_0_BLOCK_BYTES];
            let m = WeightMatrix::new(ty, 2, QK, &bytes[..2 * block]).unwrap();
            assert_eq!(m.ty(), ty);
            assert_eq!(m.rows(), 2);
            assert_eq!(m.cols(), QK);
            assert_eq!(m.row_bytes(), block);
            assert_eq!(m.data().len(), 2 * block);
            assert_eq!(m.row(1).len(), block);
        }
    }

    #[test]
    fn q4_0x4_repack_round_trips_every_block() {
        extern crate std;
        use std::vec;
        for rows in [1usize, 3, 4, 5, 8, 11] {
            for cols in [32usize, 64, 96] {
                let rb = GgmlType::Q4_0.row_bytes(cols).unwrap();
                let orig: std::vec::Vec<u8> = (0..rows * rb).map(|i| (i * 131 + 7) as u8).collect();
                let mut data = orig.clone();
                let mut scratch = vec![0u8; q4_0x4_scratch_bytes(cols).unwrap()];
                assert!(repack_q4_0x4(
                    &mut data,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                assert_eq!(data.len(), orig.len());
                let a = WeightMatrix::new(GgmlType::Q4_0, rows, cols, &orig).unwrap();
                let b = WeightMatrix::new(GgmlType::Q4_0x4, rows, cols, &data).unwrap();
                let mut ra = vec![0f32; cols];
                let mut rb2 = vec![0f32; cols];
                for r in 0..rows {
                    for blk in 0..cols / QK {
                        assert_eq!(
                            a.q4_0_block(r, blk),
                            b.q4_0_block(r, blk),
                            "{rows}x{cols} r{r} b{blk}"
                        );
                    }
                    a.dequantize_row(r, &mut ra);
                    b.dequantize_row(r, &mut rb2);
                    let bits =
                        |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<std::vec::Vec<_>>();
                    assert_eq!(bits(&ra), bits(&rb2));
                }
            }
        }
        // Shape errors change nothing.
        let mut d = [0u8; 18];
        let mut s = [0u8; 4];
        assert!(!repack_q4_0x4(&mut d, 1, 32, 0..0, &mut s));
        assert!(!repack_q4_0x4(&mut d, 2, 32, 0..0, &mut [0u8; 72]));
    }

    #[test]
    fn q8_0x4_repack_round_trips_every_block() {
        extern crate std;
        use std::vec;
        for rows in [1usize, 3, 4, 5, 8, 11] {
            for cols in [32usize, 64, 96] {
                let rb = GgmlType::Q8_0.row_bytes(cols).unwrap();
                let orig: std::vec::Vec<u8> =
                    (0..rows * rb).map(|i| (i * 157 + 11) as u8).collect();
                let mut data = orig.clone();
                let mut scratch = vec![0u8; q8_0x4_scratch_bytes(cols).unwrap()];
                assert!(repack_q8_0x4(
                    &mut data,
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                assert_eq!(data.len(), orig.len());
                let a = WeightMatrix::new(GgmlType::Q8_0, rows, cols, &orig).unwrap();
                let b = WeightMatrix::new(GgmlType::Q8_0x4, rows, cols, &data).unwrap();
                let mut ra = vec![0f32; cols];
                let mut rb2 = vec![0f32; cols];
                for r in 0..rows {
                    for blk in 0..cols / QK {
                        assert_eq!(
                            a.q8_0_block(r, blk),
                            b.q8_0_block(r, blk),
                            "{rows}x{cols} r{r} b{blk}"
                        );
                    }
                    a.dequantize_row(r, &mut ra);
                    b.dequantize_row(r, &mut rb2);
                    let bits =
                        |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<std::vec::Vec<_>>();
                    assert_eq!(bits(&ra), bits(&rb2));
                }
            }
        }
        // Shape errors change nothing.
        let mut d = [0u8; 34];
        let mut s = [0u8; 4];
        assert!(!repack_q8_0x4(&mut d, 1, 32, 0..0, &mut s));
        assert!(!repack_q8_0x4(&mut d, 2, 32, 0..0, &mut [0u8; 136]));
    }

    #[test]
    fn kx4_repack_round_trips_every_block() {
        let mut seed = 0x9e37_79b9u32;
        for (plain, x4) in [
            (GgmlType::Q4_K, GgmlType::Q4_Kx4),
            (GgmlType::Q6_K, GgmlType::Q6_Kx4),
        ] {
            for (rows, cols) in [(4usize, 256usize), (9, 768), (3, 256)] {
                let mut data = [0u8; 9 * 3 * 210];
                let len = rows * plain.row_bytes(cols).unwrap();
                for v in data[..len].iter_mut() {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *v = seed as u8;
                }
                let mut packed = data;
                let mut scratch = [0u8; 4 * 3 * 210];
                assert!(repack_kx4(
                    x4,
                    &mut packed[..len],
                    rows,
                    cols,
                    0..rows / 4,
                    &mut scratch
                ));
                assert_eq!(rows < 4, packed == data);
                let w = WeightMatrix::new(x4, rows, cols, &packed[..len]).unwrap();
                let bytes = plain.block_bytes();
                for r in 0..rows {
                    for b in 0..cols / QK_K {
                        let mut blk = [0u8; Q6_K_BLOCK_BYTES];
                        w.k_block(r, b, &mut blk[..bytes]);
                        let o = r * plain.row_bytes(cols).unwrap() + b * bytes;
                        assert_eq!(
                            &blk[..bytes],
                            &data[o..o + bytes],
                            "{x4:?} row {r} block {b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "interleaved")]
    fn row_refuses_interleaved_layout() {
        let d = [0u8; 72];
        WeightMatrix::new(GgmlType::Q4_0x4, 4, 32, &d)
            .unwrap()
            .row(0);
    }

    #[test]
    fn f32_weight_matrix_accessors_and_shape_checks() {
        let bytes = [0u8; 3 * 2 * 4];
        let m = WeightMatrix::new(GgmlType::F32, 3, 2, &bytes).unwrap();
        assert_eq!(
            (m.ty(), m.rows(), m.cols(), m.row_bytes()),
            (GgmlType::F32, 3, 2, 8)
        );
    }

    #[test]
    fn k_quant_types_layouts_and_row_bytes() {
        extern crate std;
        use std::vec;
        assert_eq!((QK_K, K_SCALE_SIZE), (256, 12));
        assert_eq!(
            (
                Q4_K_BLOCK_BYTES,
                Q5_K_BLOCK_BYTES,
                Q6_K_BLOCK_BYTES,
                Q8_K_BLOCK_BYTES
            ),
            (144, 176, 210, 292)
        );
        for (ty, id, name, bytes) in [
            (GgmlType::Q4_K, 12u32, "Q4_K", 144usize),
            (GgmlType::Q5_K, 13, "Q5_K", 176),
            (GgmlType::Q6_K, 14, "Q6_K", 210),
        ] {
            assert_eq!(GgmlType::from_id(id), Some(ty));
            assert_eq!(ty.id(), id);
            assert_eq!(ty.name(), name);
            assert_eq!(ty.block_elems(), QK_K);
            assert_eq!(ty.block_bytes(), bytes);
            assert!(!ty.is_q8_activated());
            assert!(ty.is_q8_k_activated());
            assert_eq!(ty.activation_kind(), Some(ActivationKind::Q8_K));
            assert_eq!(ty.row_bytes(256), Some(bytes));
            assert_eq!(ty.row_bytes(512), Some(2 * bytes));
            assert_eq!(ty.row_bytes(0), Some(0));
            for bad in [1usize, 32, 128, 255, 384] {
                assert_eq!(ty.row_bytes(bad), None, "{name} {bad}");
            }
            // K-quant rows are below one byte per element, so a whole-row
            // width cannot overflow; non-multiple widths are still refused.
            let data = vec![0u8; 2 * 2 * bytes];
            let m = WeightMatrix::new(ty, 2, 512, &data);
            assert_eq!(
                m.expect("K matrix shape").row_bytes(),
                2 * bytes,
                "{name} row_bytes"
            );
            assert!(WeightMatrix::new(ty, 2, 255, &[]).is_none());
        }
        assert_eq!(GgmlType::Q4_0.activation_kind(), Some(ActivationKind::Q8_0));
        assert!(!GgmlType::Q4_0.is_q8_k_activated());
        assert_eq!(GgmlType::F32.activation_kind(), None);
        assert_eq!(GgmlType::from_id(15), None); // Q8_K is intermediate only.
    }

    #[test]
    fn get_scale_min_k4_decodes_canonical_packing() {
        let q = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        for j in 0..4 {
            assert_eq!(get_scale_min_k4(j, &q), (j as u8 + 1, j as u8 + 5));
        }
        for j in 4..8 {
            assert_eq!(get_scale_min_k4(j, &q), (j as u8 + 5, 0));
        }
        let all_ones = [0xFFu8; K_SCALE_SIZE];
        for j in 0..8 {
            assert_eq!(get_scale_min_k4(j, &all_ones), (63, 63));
        }
    }
}
