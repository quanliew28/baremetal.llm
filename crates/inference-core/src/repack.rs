//! Load-time weight repacking: GGUF `Q4_0` matrices rewritten in place into
//! the interleaved [`GgmlType::Q4_0x4`] layout (phase 20 B1) and, for phase
//! 21 G4, GGUF `Q8_0` matrices rewritten in place into the interleaved
//! [`GgmlType::Q8_0x4`] layout.
//!
//! The repack runs on the caller's owned model buffers **before**
//! [`Model::load`] borrows them, needs only a few KiB of scratch (four
//! rows), and never changes a buffer's size. It is only worth doing on CPUs
//! with the Armv8.2 DotProd extension: elsewhere the backends fall back to a
//! per-block gather that is slower than the plain Q4_0 kernels. CPUs without
//! it have a layout of their own, [`GgmlType::Q4_0r4`] ([`repack_q4_0r4`]). Callers that
//! hash model bytes (sidecar sha256, benchmark provenance) must do so before
//! repacking, because the bytes no longer match the file afterwards.
//!
//! [`Q4x4Repacked`] / [`Q8x4Repacked`] record the exact byte ranges that
//! were rewritten; [`Model::adopt_q4_0x4`] / [`Model::adopt_q8_0x4`] retag a
//! model's matrices only when every matrix of that type it holds is one of
//! those ranges, so a model can never read a repacked tensor as its plain
//! type or a plain tensor as the repacked layout.

use crate::{InferenceError, Model};
use alloc::vec::Vec;
use compute::{GgmlType, WeightMatrix};
use model_format::{Gguf, Limits, TensorInfo};

/// Whether a GGUF tensor is rewritten by [`repack_q4_0x4`]: every 2-D Q4_0
/// tensor with at least one whole group of four rows. 3-D expert stacks
/// (`n_dims > 2`) are deliberately skipped: MoE reads them as plain Q4_0
/// per-expert slices, so their bytes must stay un-repacked. Tail rows after
/// the last whole group (odd row counts) stay in the plain layout and are
/// handled by `q4_0_block` / the per-row gather paths.
fn eligible(t: &TensorInfo<'_>) -> bool {
    t.ty == GgmlType::Q4_0
        && t.n_dims == 2
        && t.dims[1] >= 4
        && t.dims[0] != 0
        && t.dims[0].is_multiple_of(compute::QK as u64)
}

/// Proof of a completed repack: the address ranges `(start, len)` of every
/// rewritten tensor, sorted by start.
#[derive(Debug)]
pub struct Q4x4Repacked {
    /// The layout they were rewritten to: `Q4_0x4` or `Q4_0r4`.
    layout: GgmlType,
    ranges: Vec<(usize, usize)>,
    /// Bytes rewritten (equal to the eligible tensors' total size).
    pub bytes: u64,
}

impl Default for Q4x4Repacked {
    fn default() -> Self {
        Self {
            layout: GgmlType::Q4_0x4,
            ranges: Vec::new(),
            bytes: 0,
        }
    }
}

impl Q4x4Repacked {
    /// Number of tensors rewritten.
    pub fn tensors(&self) -> usize {
        self.ranges.len()
    }

    fn contains(&self, data: &[u8]) -> bool {
        let key = (data.as_ptr() as usize, data.len());
        self.ranges.binary_search(&key).is_ok()
    }
}

/// Repacks every eligible Q4_0 tensor of `shards` (one buffer per GGUF
/// shard, in order) in place. `keep_going` is polled between tensors; a
/// `false` returns [`InferenceError::Cancelled`] and leaves the buffers
/// partially repacked, so the caller must discard them (they no longer
/// match the file).
pub fn repack_q4_0x4(
    shards: &mut [&mut [u8]],
    limits: &Limits,
    keep_going: &mut dyn FnMut() -> bool,
) -> Result<Q4x4Repacked, InferenceError> {
    repack_q4_0(shards, limits, keep_going, GgmlType::Q4_0x4)
}

/// [`repack_q4_0x4`] into the [`GgmlType::Q4_0r4`] layout, for CPUs with NEON
/// but without the DotProd extension.
pub fn repack_q4_0r4(
    shards: &mut [&mut [u8]],
    limits: &Limits,
    keep_going: &mut dyn FnMut() -> bool,
) -> Result<Q4x4Repacked, InferenceError> {
    repack_q4_0(shards, limits, keep_going, GgmlType::Q4_0r4)
}

fn repack_q4_0(
    shards: &mut [&mut [u8]],
    limits: &Limits,
    keep_going: &mut dyn FnMut() -> bool,
    layout: GgmlType,
) -> Result<Q4x4Repacked, InferenceError> {
    // Plan from an immutable parse: (shard, offset, len, rows, cols).
    let mut plan: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    {
        let mut views: Vec<&[u8]> = Vec::new();
        views
            .try_reserve_exact(shards.len())
            .map_err(|_| InferenceError::AllocFailed)?;
        views.extend(shards.iter().map(|s| &**s));
        let g = Gguf::parse_shards(&views, limits)?;
        let n = g.tensors().iter().filter(|t| eligible(t)).count();
        plan.try_reserve_exact(n)
            .map_err(|_| InferenceError::AllocFailed)?;
        for t in g.tensors().iter().filter(|t| eligible(t)) {
            let shard = t.shard as usize;
            let base = views[shard].as_ptr() as usize;
            let off = (t.data.as_ptr() as usize)
                .checked_sub(base)
                .ok_or(InferenceError::Model(
                    model_format::GgufError::TensorOutOfBounds,
                ))?;
            let rows = usize::try_from(t.dims[1]).map_err(|_| InferenceError::AllocFailed)?;
            let cols = usize::try_from(t.dims[0]).map_err(|_| InferenceError::AllocFailed)?;
            plan.push((shard, off, t.data.len(), rows, cols));
        }
    }

    let max_cols = plan.iter().map(|p| p.4).max().unwrap_or(0);
    let scratch_len = compute::q4_0x4_scratch_bytes(max_cols).ok_or(InferenceError::AllocFailed)?;
    let mut scratch = crate::alloc_u8(scratch_len)?;

    let repack = match layout {
        GgmlType::Q4_0r4 => compute::repack_q4_0r4,
        _ => compute::repack_q4_0x4,
    };
    let mut out = Q4x4Repacked {
        layout,
        ..Default::default()
    };
    out.ranges
        .try_reserve_exact(plan.len())
        .map_err(|_| InferenceError::AllocFailed)?;
    for &(shard, off, len, rows, cols) in &plan {
        if !keep_going() {
            return Err(InferenceError::Cancelled);
        }
        let buf = &mut shards[shard][off..off + len];
        let need = compute::q4_0x4_scratch_bytes(cols).ok_or(InferenceError::AllocFailed)?;
        if !repack(buf, rows, cols, 0..rows / 4, &mut scratch[..need]) {
            return Err(InferenceError::Model(
                model_format::GgufError::BadTensorShape,
            ));
        }
        out.ranges.push((buf.as_ptr() as usize, len));
        out.bytes += len as u64;
    }
    out.ranges.sort_unstable();
    Ok(out)
}

/// Retags `w` as the proof's layout if it is a repacked tensor; errors if it is an
/// eligible Q4_0 matrix that the proof does not cover.
pub(crate) fn adopt(w: &mut WeightMatrix<'_>, proof: &Q4x4Repacked) -> Result<(), InferenceError> {
    if w.ty() != GgmlType::Q4_0 || w.rows() < 4 {
        return Ok(());
    }
    if !proof.contains(w.data()) {
        return Err(InferenceError::Model(
            model_format::GgufError::InvalidConfig("q4_0x4: matrix not repacked"),
        ));
    }
    *w = WeightMatrix::new(proof.layout, w.rows(), w.cols(), w.data()).ok_or(
        InferenceError::Model(model_format::GgufError::BadTensorShape),
    )?;
    Ok(())
}

impl<'a> Model<'a> {
    /// Switches this model to the interleaved layout after the buffers it
    /// borrows were rewritten by [`repack_q4_0x4`]. Fails, leaving the model
    /// unusable for Q4_0 matrices, if any Q4_0 matrix was not repacked.
    pub fn adopt_q4_0x4(&mut self, proof: &Q4x4Repacked) -> Result<(), InferenceError> {
        self.for_each_matrix_mut(&mut |w| adopt(w, proof))
    }

    /// Switches this model to the interleaved Q8_0 layout after the buffers
    /// it borrows were rewritten by [`repack_q8_0x4`]. Fails, leaving the
    /// model unusable for Q8_0 matrices, if any Q8_0 matrix was not repacked.
    pub fn adopt_q8_0x4(&mut self, proof: &Q8x4Repacked) -> Result<(), InferenceError> {
        self.for_each_matrix_mut(&mut |w| adopt_q8(w, proof))
    }

    /// Switches this model to the interleaved `Q4_K` / `Q6_K` layouts after
    /// the buffers it borrows were rewritten by [`repack_kx4`]. Fails,
    /// leaving the model unusable, if any such matrix was not repacked.
    pub fn adopt_kx4(&mut self, proof: &KRepacked) -> Result<(), InferenceError> {
        self.for_each_matrix_mut(&mut |w| adopt_k(w, proof))
    }
}

/// Whether a GGUF tensor is rewritten by [`repack_q8_0x4`]: every 2-D Q8_0
/// tensor with at least one whole group of four rows. 3-D expert stacks
/// (`n_dims > 2`) are deliberately skipped for the same reason as Q4_0x4;
/// tail rows after the last whole group stay plain GGUF Q8_0 and are
/// handled by `WeightMatrix::q8_0_block` / the per-row gather paths.
fn eligible_q8(t: &TensorInfo<'_>) -> bool {
    t.ty == GgmlType::Q8_0
        && t.n_dims == 2
        && t.dims[1] >= 4
        && t.dims[0] != 0
        && t.dims[0].is_multiple_of(compute::QK as u64)
}

/// Proof of a completed Q8_0x4 repack: the address ranges `(start, len)` of
/// every rewritten tensor, sorted by start.
#[derive(Debug, Default)]
pub struct Q8x4Repacked {
    ranges: Vec<(usize, usize)>,
    /// Bytes rewritten (equal to the eligible tensors' total size).
    pub bytes: u64,
}

impl Q8x4Repacked {
    /// Number of tensors rewritten.
    pub fn tensors(&self) -> usize {
        self.ranges.len()
    }

    fn contains(&self, data: &[u8]) -> bool {
        let key = (data.as_ptr() as usize, data.len());
        self.ranges.binary_search(&key).is_ok()
    }
}

/// Repacks every eligible Q8_0 tensor of `shards` (one buffer per GGUF
/// shard, in order) in place. `keep_going` is polled between tensors; a
/// `false` returns [`InferenceError::Cancelled`] and leaves the buffers
/// partially repacked, so the caller must discard them (they no longer
/// match the file).
pub fn repack_q8_0x4(
    shards: &mut [&mut [u8]],
    limits: &Limits,
    keep_going: &mut dyn FnMut() -> bool,
) -> Result<Q8x4Repacked, InferenceError> {
    // Plan from an immutable parse: (shard, offset, len, rows, cols).
    let mut plan: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    {
        let mut views: Vec<&[u8]> = Vec::new();
        views
            .try_reserve_exact(shards.len())
            .map_err(|_| InferenceError::AllocFailed)?;
        views.extend(shards.iter().map(|s| &**s));
        let g = Gguf::parse_shards(&views, limits)?;
        let n = g.tensors().iter().filter(|t| eligible_q8(t)).count();
        plan.try_reserve_exact(n)
            .map_err(|_| InferenceError::AllocFailed)?;
        for t in g.tensors().iter().filter(|t| eligible_q8(t)) {
            let shard = t.shard as usize;
            let base = views[shard].as_ptr() as usize;
            let off = (t.data.as_ptr() as usize)
                .checked_sub(base)
                .ok_or(InferenceError::Model(
                    model_format::GgufError::TensorOutOfBounds,
                ))?;
            let rows = usize::try_from(t.dims[1]).map_err(|_| InferenceError::AllocFailed)?;
            let cols = usize::try_from(t.dims[0]).map_err(|_| InferenceError::AllocFailed)?;
            plan.push((shard, off, t.data.len(), rows, cols));
        }
    }

    let max_cols = plan.iter().map(|p| p.4).max().unwrap_or(0);
    let scratch_len = compute::q8_0x4_scratch_bytes(max_cols).ok_or(InferenceError::AllocFailed)?;
    let mut scratch = crate::alloc_u8(scratch_len)?;

    let mut out = Q8x4Repacked::default();
    out.ranges
        .try_reserve_exact(plan.len())
        .map_err(|_| InferenceError::AllocFailed)?;
    for &(shard, off, len, rows, cols) in &plan {
        if !keep_going() {
            return Err(InferenceError::Cancelled);
        }
        let buf = &mut shards[shard][off..off + len];
        let need = compute::q8_0x4_scratch_bytes(cols).ok_or(InferenceError::AllocFailed)?;
        if !compute::repack_q8_0x4(buf, rows, cols, 0..rows / 4, &mut scratch[..need]) {
            return Err(InferenceError::Model(
                model_format::GgufError::BadTensorShape,
            ));
        }
        out.ranges.push((buf.as_ptr() as usize, len));
        out.bytes += len as u64;
    }
    out.ranges.sort_unstable();
    Ok(out)
}

/// Retags `w` as Q8_0x4 if it is a repacked tensor; errors if it is an
/// eligible Q8_0 matrix that the proof does not cover.
fn adopt_q8(w: &mut WeightMatrix<'_>, proof: &Q8x4Repacked) -> Result<(), InferenceError> {
    if w.ty() != GgmlType::Q8_0 || w.rows() < 4 {
        return Ok(());
    }
    if !proof.contains(w.data()) {
        return Err(InferenceError::Model(
            model_format::GgufError::InvalidConfig("q8_0x4: matrix not repacked"),
        ));
    }
    *w = WeightMatrix::new(GgmlType::Q8_0x4, w.rows(), w.cols(), w.data()).ok_or(
        InferenceError::Model(model_format::GgufError::BadTensorShape),
    )?;
    Ok(())
}

/// The interleaved layout of a GGUF K type, for the types that have one.
fn kx4_of(ty: GgmlType) -> Option<GgmlType> {
    match ty {
        GgmlType::Q4_K => Some(GgmlType::Q4_Kx4),
        GgmlType::Q6_K => Some(GgmlType::Q6_Kx4),
        _ => None,
    }
}

/// Whether a GGUF tensor is rewritten by [`repack_kx4`]: every 2-D `Q4_K` or
/// `Q6_K` tensor with at least one whole group of four rows. 3-D expert
/// stacks are skipped for the same reason as `Q4_0x4`.
fn eligible_k(t: &TensorInfo<'_>) -> bool {
    kx4_of(t.ty).is_some()
        && t.n_dims == 2
        && t.dims[1] >= 4
        && t.dims[0] != 0
        && t.dims[0].is_multiple_of(compute::QK_K as u64)
}

/// Proof of a completed `Q4_K` / `Q6_K` repack: the address ranges
/// `(start, len)` of every rewritten tensor, sorted by start.
#[derive(Debug, Default)]
pub struct KRepacked {
    ranges: Vec<(usize, usize)>,
    /// Bytes rewritten (equal to the eligible tensors' total size).
    pub bytes: u64,
}

impl KRepacked {
    /// Number of tensors rewritten.
    pub fn tensors(&self) -> usize {
        self.ranges.len()
    }

    fn contains(&self, data: &[u8]) -> bool {
        let key = (data.as_ptr() as usize, data.len());
        self.ranges.binary_search(&key).is_ok()
    }
}

/// Repacks every eligible `Q4_K` and `Q6_K` tensor of `shards` in place into
/// the interleaved layouts; otherwise as [`repack_q4_0x4`].
pub fn repack_kx4(
    shards: &mut [&mut [u8]],
    limits: &Limits,
    keep_going: &mut dyn FnMut() -> bool,
) -> Result<KRepacked, InferenceError> {
    // Plan from an immutable parse: (type, shard, offset, len, rows, cols).
    let mut plan: Vec<(GgmlType, usize, usize, usize, usize, usize)> = Vec::new();
    {
        let mut views: Vec<&[u8]> = Vec::new();
        views
            .try_reserve_exact(shards.len())
            .map_err(|_| InferenceError::AllocFailed)?;
        views.extend(shards.iter().map(|s| &**s));
        let g = Gguf::parse_shards(&views, limits)?;
        let n = g.tensors().iter().filter(|t| eligible_k(t)).count();
        plan.try_reserve_exact(n)
            .map_err(|_| InferenceError::AllocFailed)?;
        for t in g.tensors().iter().filter(|t| eligible_k(t)) {
            let shard = t.shard as usize;
            let base = views[shard].as_ptr() as usize;
            let off = (t.data.as_ptr() as usize)
                .checked_sub(base)
                .ok_or(InferenceError::Model(
                    model_format::GgufError::TensorOutOfBounds,
                ))?;
            let rows = usize::try_from(t.dims[1]).map_err(|_| InferenceError::AllocFailed)?;
            let cols = usize::try_from(t.dims[0]).map_err(|_| InferenceError::AllocFailed)?;
            let ty = kx4_of(t.ty).ok_or(InferenceError::AllocFailed)?;
            plan.push((ty, shard, off, t.data.len(), rows, cols));
        }
    }

    let need = |p: &(GgmlType, usize, usize, usize, usize, usize)| {
        compute::kx4_scratch_bytes(p.0, p.5).ok_or(InferenceError::AllocFailed)
    };
    let mut max = 0;
    for p in &plan {
        max = max.max(need(p)?);
    }
    let mut scratch = crate::alloc_u8(max)?;

    let mut out = KRepacked::default();
    out.ranges
        .try_reserve_exact(plan.len())
        .map_err(|_| InferenceError::AllocFailed)?;
    for p in &plan {
        if !keep_going() {
            return Err(InferenceError::Cancelled);
        }
        let &(ty, shard, off, len, rows, cols) = p;
        let buf = &mut shards[shard][off..off + len];
        let n = need(p)?;
        if !compute::repack_kx4(ty, buf, rows, cols, 0..rows / 4, &mut scratch[..n]) {
            return Err(InferenceError::Model(
                model_format::GgufError::BadTensorShape,
            ));
        }
        out.ranges.push((buf.as_ptr() as usize, len));
        out.bytes += len as u64;
    }
    out.ranges.sort_unstable();
    Ok(out)
}

/// Retags `w` as interleaved if it is a repacked tensor; errors if it is an
/// eligible K matrix that the proof does not cover.
fn adopt_k(w: &mut WeightMatrix<'_>, proof: &KRepacked) -> Result<(), InferenceError> {
    let Some(ty) = kx4_of(w.ty()) else {
        return Ok(());
    };
    if w.rows() < 4 {
        return Ok(());
    }
    if !proof.contains(w.data()) {
        return Err(InferenceError::Model(
            model_format::GgufError::InvalidConfig("kx4: matrix not repacked"),
        ));
    }
    *w = WeightMatrix::new(ty, w.rows(), w.cols(), w.data()).ok_or(InferenceError::Model(
        model_format::GgufError::BadTensorShape,
    ))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::mtp::MtpState;
    use crate::{Model, NoHook};
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use backend_api::OpCounters;
    use backend_scalar::Scalar;
    use model_format::{Gguf, Limits, Qwen35Config, Qwen35Ssm};
    use platform_api::InlinePool;

    const DIM: usize = 32;
    const HIDDEN: usize = 32;
    const VOCAB: usize = 8;
    const TRUNK_LAYERS: usize = 2;
    const ALL_LAYERS: usize = 3;
    const MAX_SEQ: usize = 16;
    const N_HEADS: usize = 2;
    const N_KV_HEADS: usize = 1;
    const HEAD_DIM: usize = 32;
    const ROPE_DIMS: usize = 8;
    const CONV_KERNEL: usize = 4;
    const STATE: usize = 8;
    const GROUPS: usize = 2;
    const V_HEADS: usize = 2;
    const INNER: usize = V_HEADS * STATE;

    #[derive(Clone)]
    struct Entry {
        name: String,
        dims: Vec<u64>,
        ty: u32,
        data: Vec<u8>,
    }

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, val);
    }
    fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
        push_str(out, key);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(out, v);
        }
    }

    fn gen(seed: u64, n: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
            out.push(bias + u * scale);
        }
        out
    }

    fn f32_entry(name: impl Into<String>, dims: Vec<u64>, vals: &[f32]) -> Entry {
        let mut data = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        Entry {
            name: name.into(),
            dims,
            ty: 0,
            data,
        }
    }

    fn q4_0_entry(name: impl Into<String>, dims: Vec<u64>, vals: &[f32]) -> Entry {
        assert_eq!(vals.len() % 32, 0);
        let mut data = Vec::with_capacity(vals.len() / 32 * 18);
        for blk in vals.chunks_exact(32) {
            let mut max = 0f32;
            for &v in blk {
                max = max.max(v.abs());
            }
            let d = max / 7.0;
            let dh = compute::f16::f32_to_f16(d);
            data.extend_from_slice(&dh.to_le_bytes());
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let q0 = if d == 0.0 {
                    0
                } else {
                    (blk[j] / d).round() as i32
                };
                let q1 = if d == 0.0 {
                    0
                } else {
                    (blk[j + 16] / d).round() as i32
                };
                let lo = (q0.clamp(-8, 7) + 8) as u8;
                let hi = (q1.clamp(-8, 7) + 8) as u8;
                qs[j] = (lo & 0x0F) | ((hi & 0x0F) << 4);
            }
            data.extend_from_slice(&qs);
        }
        Entry {
            name: name.into(),
            dims,
            ty: 2, // Q4_0
            data,
        }
    }

    fn q4_fixture() -> (Qwen35Config, Vec<Entry>) {
        let mut recurrent = [false; model_format::QWEN35_MAX_LAYERS];
        recurrent[0] = true;
        recurrent[1] = false;
        recurrent[2] = false;
        let cfg = Qwen35Config {
            vocab_size: VOCAB,
            dim: DIM,
            hidden_dim: HIDDEN,
            n_layers: TRUNK_LAYERS,
            n_layers_all: ALL_LAYERS,
            n_heads: N_HEADS,
            n_kv_heads: N_KV_HEADS,
            head_dim: HEAD_DIM,
            rope_dims: ROPE_DIMS,
            rope_sections: [1, 1, 0, 0],
            rope_theta: 10_000.0,
            rms_eps: 1e-5,
            max_seq_len: MAX_SEQ,
            ssm: Qwen35Ssm {
                conv_kernel: CONV_KERNEL,
                state_size: STATE,
                groups: GROUPS,
                v_heads: V_HEADS,
                inner: INNER,
            },
            recurrent,
            tied_embeddings: true,
        };
        let mut entries = Vec::new();
        let mut seed = 50u64;
        let mut add_mat = |entries: &mut Vec<Entry>, name: String, rows: usize, cols: usize| {
            seed += 1;
            entries.push(f32_entry(
                name,
                vec![cols as u64, rows as u64],
                &gen(seed, rows * cols, 0.05, 0.0),
            ));
        };
        // Shared token embedding/LM head is Q4_0 so repack retags the tied view.
        entries.push(q4_0_entry(
            "token_embd.weight",
            vec![DIM as u64, VOCAB as u64],
            &gen(1, VOCAB * DIM, 0.2, 0.0),
        ));
        entries.push(f32_entry(
            "output_norm.weight",
            vec![DIM as u64],
            &gen(2, DIM, 0.05, 1.0),
        ));
        let key_dim = GROUPS * STATE;
        let conv_channels = 2 * key_dim + INNER;
        let qkvz_rows = conv_channels + INNER;
        let ahd = N_HEADS * HEAD_DIM;
        let kv_dim = N_KV_HEADS * HEAD_DIM;
        for (i, &is_rec) in recurrent.iter().enumerate().take(TRUNK_LAYERS) {
            entries.push(f32_entry(
                format!("blk.{i}.attn_norm.weight"),
                vec![DIM as u64],
                &gen(10 + i as u64 * 30 + 1, DIM, 0.05, 1.0),
            ));
            entries.push(f32_entry(
                format!("blk.{i}.post_attention_norm.weight"),
                vec![DIM as u64],
                &gen(10 + i as u64 * 30 + 2, DIM, 0.05, 1.0),
            ));
            add_mat(
                &mut entries,
                format!("blk.{i}.ffn_gate.weight"),
                HIDDEN,
                DIM,
            );
            add_mat(&mut entries, format!("blk.{i}.ffn_up.weight"), HIDDEN, DIM);
            add_mat(
                &mut entries,
                format!("blk.{i}.ffn_down.weight"),
                DIM,
                HIDDEN,
            );
            if is_rec {
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_qkv_gate.weight"),
                    qkvz_rows,
                    DIM,
                );
                entries.push(f32_entry(
                    format!("blk.{i}.ssm_conv1d.weight"),
                    vec![CONV_KERNEL as u64, conv_channels as u64],
                    &gen(100 + i as u64, CONV_KERNEL * conv_channels, 0.05, 0.0),
                ));
                entries.push(f32_entry(
                    format!("blk.{i}.ssm_a"),
                    vec![V_HEADS as u64],
                    &gen(200 + i as u64, V_HEADS, 0.05, -0.5),
                ));
                entries.push(f32_entry(
                    format!("blk.{i}.ssm_dt.bias"),
                    vec![V_HEADS as u64],
                    &gen(300 + i as u64, V_HEADS, 0.05, 0.0),
                ));
                add_mat(
                    &mut entries,
                    format!("blk.{i}.ssm_beta_alpha.weight"),
                    V_HEADS * 2,
                    DIM,
                );
                entries.push(f32_entry(
                    format!("blk.{i}.ssm_norm.weight"),
                    vec![STATE as u64],
                    &gen(400 + i as u64, STATE, 0.05, 1.0),
                ));
                add_mat(&mut entries, format!("blk.{i}.ssm_out.weight"), DIM, INNER);
            } else {
                add_mat(&mut entries, format!("blk.{i}.attn_q.weight"), ahd * 2, DIM);
                add_mat(&mut entries, format!("blk.{i}.attn_k.weight"), kv_dim, DIM);
                add_mat(&mut entries, format!("blk.{i}.attn_v.weight"), kv_dim, DIM);
                entries.push(f32_entry(
                    format!("blk.{i}.attn_q_norm.weight"),
                    vec![HEAD_DIM as u64],
                    &gen(500 + i as u64, HEAD_DIM, 0.05, 1.0),
                ));
                entries.push(f32_entry(
                    format!("blk.{i}.attn_k_norm.weight"),
                    vec![HEAD_DIM as u64],
                    &gen(600 + i as u64, HEAD_DIM, 0.05, 1.0),
                ));
                add_mat(
                    &mut entries,
                    format!("blk.{i}.attn_output.weight"),
                    DIM,
                    ahd,
                );
            }
        }
        // MTP block at layer TRUNK_LAYERS: all8 matrices Q4_0, norms F32.
        let il = TRUNK_LAYERS;
        for (suffix, seed) in [
            ("attn_norm.weight", 1000),
            ("post_attention_norm.weight", 1001),
            ("nextn.enorm.weight", 1002),
            ("nextn.hnorm.weight", 1003),
            ("nextn.shared_head_norm.weight", 1004),
        ] {
            entries.push(f32_entry(
                format!("blk.{il}.{suffix}"),
                vec![DIM as u64],
                &gen(seed, DIM, 0.05, 1.0),
            ));
        }
        for (suffix, seed) in [("attn_q_norm.weight", 1005), ("attn_k_norm.weight", 1006)] {
            entries.push(f32_entry(
                format!("blk.{il}.{suffix}"),
                vec![HEAD_DIM as u64],
                &gen(seed, HEAD_DIM, 0.05, 1.0),
            ));
        }
        let mut q4_mat = |entries: &mut Vec<Entry>, name: String, rows: usize, cols: usize| {
            seed += 1;
            entries.push(q4_0_entry(
                name,
                vec![cols as u64, rows as u64],
                &gen(seed, rows * cols, 0.05, 0.0),
            ));
        };
        q4_mat(
            &mut entries,
            format!("blk.{il}.nextn.eh_proj.weight"),
            DIM,
            2 * DIM,
        );
        q4_mat(
            &mut entries,
            format!("blk.{il}.attn_q.weight"),
            ahd * 2,
            DIM,
        );
        q4_mat(&mut entries, format!("blk.{il}.attn_k.weight"), kv_dim, DIM);
        q4_mat(&mut entries, format!("blk.{il}.attn_v.weight"), kv_dim, DIM);
        q4_mat(
            &mut entries,
            format!("blk.{il}.attn_output.weight"),
            DIM,
            ahd,
        );
        q4_mat(
            &mut entries,
            format!("blk.{il}.ffn_gate.weight"),
            HIDDEN,
            DIM,
        );
        q4_mat(&mut entries, format!("blk.{il}.ffn_up.weight"), HIDDEN, DIM);
        q4_mat(
            &mut entries,
            format!("blk.{il}.ffn_down.weight"),
            DIM,
            HIDDEN,
        );
        (cfg, entries)
    }

    fn encode_gguf(cfg: &Qwen35Config, entries: &[Entry]) -> Vec<u8> {
        let mut kv = Vec::new();
        kv_str(&mut kv, "general.architecture", "qwen35");
        kv_u32(&mut kv, "qwen35.block_count", cfg.n_layers_all as u32);
        kv_u32(&mut kv, "qwen35.context_length", cfg.max_seq_len as u32);
        kv_u32(&mut kv, "qwen35.embedding_length", cfg.dim as u32);
        kv_u32(&mut kv, "qwen35.feed_forward_length", cfg.hidden_dim as u32);
        kv_u32(&mut kv, "qwen35.attention.head_count", cfg.n_heads as u32);
        kv_u32(
            &mut kv,
            "qwen35.attention.head_count_kv",
            cfg.n_kv_heads as u32,
        );
        kv_u32(&mut kv, "qwen35.attention.key_length", cfg.head_dim as u32);
        kv_u32(
            &mut kv,
            "qwen35.attention.value_length",
            cfg.head_dim as u32,
        );
        kv_u32(
            &mut kv,
            "qwen35.nextn_predict_layers",
            (cfg.n_layers_all - cfg.n_layers) as u32,
        );
        kv_u32(&mut kv, "qwen35.rope.dimension_count", cfg.rope_dims as u32);
        kv_u32(
            &mut kv,
            "qwen35.ssm.conv_kernel",
            cfg.ssm.conv_kernel as u32,
        );
        kv_u32(&mut kv, "qwen35.ssm.state_size", cfg.ssm.state_size as u32);
        kv_u32(&mut kv, "qwen35.ssm.group_count", cfg.ssm.groups as u32);
        kv_u32(&mut kv, "qwen35.ssm.time_step_rank", cfg.ssm.v_heads as u32);
        kv_u32(&mut kv, "qwen35.ssm.inner_size", cfg.ssm.inner as u32);
        kv_f32(
            &mut kv,
            "qwen35.attention.layer_norm_rms_epsilon",
            cfg.rms_eps,
        );
        kv_f32(&mut kv, "qwen35.rope.freq_base", cfg.rope_theta);
        push_str(&mut kv, "qwen35.rope.dimension_sections");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&5u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for &s in &cfg.rope_sections {
            kv.extend_from_slice(&(s as i32).to_le_bytes());
        }
        push_str(&mut kv, "qwen35.attention.recurrent_layers");
        kv.extend_from_slice(&9u32.to_le_bytes());
        kv.extend_from_slice(&7u32.to_le_bytes());
        kv.extend_from_slice(&(cfg.n_layers_all as u64).to_le_bytes());
        for i in 0..cfg.n_layers_all {
            kv.push(u8::from(cfg.recurrent[i]));
        }
        let tokens: Vec<String> = (0..cfg.vocab_size).map(|i| format!("t{i}")).collect();
        kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
        let kv_count = 21u64;

        let mut offsets = Vec::new();
        let mut off = 0u64;
        for e in entries {
            offsets.push(off);
            off = (off + e.data.len() as u64).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        for (e, offset) in entries.iter().zip(offsets.iter()) {
            push_str(&mut out, &e.name);
            out.extend_from_slice(&(e.dims.len() as u32).to_le_bytes());
            for &d in &e.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&e.ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        let data_start = out.len();
        for (e, offset) in entries.iter().zip(offsets.iter()) {
            let want = data_start + *offset as usize;
            if out.len() < want {
                out.resize(want, 0);
            }
            out.extend_from_slice(&e.data);
        }
        out
    }

    fn mtp_output_bits(model: &Model<'_>) -> (u32, Vec<u32>, Vec<u32>) {
        let weights = model.mtp_weights().expect("MTP weights loaded");
        let dim = weights.config().dim;
        let mut state = MtpState::new(weights, MAX_SEQ).unwrap();
        let scalar = Scalar;
        let backend: &dyn compute::Backend = &scalar;
        let counters = OpCounters::new();
        let exec = backend_api::CpuExecutor::new(backend, &counters);
        let pool = InlinePool;
        let h = vec![0f32; dim];
        let mut out_h = vec![0f32; dim];
        let tok = state
            .draft_step(weights, 0, &h, 0, &exec, &pool, &mut NoHook, &mut out_h)
            .unwrap();
        (
            tok,
            out_h.iter().map(|v| v.to_bits()).collect(),
            state.logits().iter().map(|v| v.to_bits()).collect(),
        )
    }

    #[test]
    fn qwen35_mtp_draft_matches_repacked_vs_plain() {
        let (cfg, entries) = q4_fixture();
        let plain = encode_gguf(&cfg, &entries);
        let g_plain = Gguf::parse(&plain, &Limits::default()).unwrap();
        let model_plain = Model::load(&g_plain).unwrap();
        assert!(model_plain.mtp_weights().is_some());
        let plain_out = mtp_output_bits(&model_plain);

        let mut packed = plain.clone();
        let proof =
            repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
        // token_embd + 8 MTP matrices are Q4_0 and eligible.
        assert_eq!(proof.tensors(), 9);
        assert!(proof.bytes > 0);
        assert_ne!(packed, plain);
        let g_packed = Gguf::parse(&packed, &Limits::default()).unwrap();
        let mut model_packed = Model::load(&g_packed).unwrap();
        model_packed.adopt_q4_0x4(&proof).unwrap();
        let packed_out = mtp_output_bits(&model_packed);
        assert_eq!(plain_out, packed_out);
    }

    fn raw_q4_entry(name: &str, dims: Vec<u64>, elems: usize) -> Entry {
        Entry {
            name: name.into(),
            dims,
            ty: 2, // Q4_0
            data: vec![0u8; elems / 32 * compute::Q4_0_BLOCK_BYTES],
        }
    }

    fn model_logits_bits(model: &Model<'_>, prompt: &[u32]) -> Vec<u32> {
        let backend = Scalar;
        let pool = InlinePool;
        let mut hook = NoHook;
        let mut session = crate::Session::new(
            model,
            crate::SessionOptions {
                kv_type: crate::KvType::F32,
                context_len: 8,
                max_bytes: u64::MAX,
            },
        )
        .unwrap();
        session.prefill(prompt, &backend, &pool, &mut hook).unwrap();
        session.logits().iter().map(|v| v.to_bits()).collect()
    }

    fn plain_logits_bits(bytes: &[u8], prompt: &[u32]) -> Vec<u32> {
        let g = Gguf::parse(bytes, &Limits::default()).unwrap();
        let model = Model::load(&g).unwrap();
        model_logits_bits(&model, prompt)
    }

    #[test]
    fn repack_eligibility_skips_hostile_shapes_and_preserves_logits() {
        let (cfg, mut entries) = q4_fixture();
        // Unused Q4_0 tensors with shapes that must never be repacked: 1-D,
        // 3-D, and fewer than four rows (no whole 4-row group). All are valid
        // GGUF, so the model still loads.
        let extras = [
            ("extra.1d.weight", vec![32u64], 32usize),
            ("extra.3d.weight", vec![32, 4, 1], 128),
            ("extra.rows2.weight", vec![32, 2], 64),
        ];
        for (name, dims, elems) in &extras {
            entries.push(raw_q4_entry(name, dims.clone(), *elems));
        }
        let bytes = encode_gguf(&cfg, &entries);
        let prompt = [1u32, 2, 3];
        let plain_logits = plain_logits_bits(&bytes, &prompt);
        let extra_before: Vec<Vec<u8>> = {
            let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
            extras
                .iter()
                .map(|(name, _, _)| g.tensor(name).unwrap().data.to_vec())
                .collect()
        };

        let mut packed = bytes.clone();
        let proof =
            repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
        // Only the nine eligible dense Q4_0 matrices are rewritten.
        assert_eq!(proof.tensors(), 9);
        let g = Gguf::parse(&packed, &Limits::default()).unwrap();
        for ((name, _, _), before) in extras.iter().zip(&extra_before) {
            let t = g.tensor(name).unwrap();
            assert_eq!(t.ty, GgmlType::Q4_0, "{name} type changed");
            assert_eq!(&t.data, before, "{name} bytes changed");
        }
        let mut model = Model::load(&g).unwrap();
        model.adopt_q4_0x4(&proof).unwrap();
        assert_eq!(model_logits_bits(&model, &prompt), plain_logits);
    }

    #[test]
    fn repack_odd_row_counts_are_repacked_and_bit_identical() {
        for (rows, prompt) in [(5usize, &[1u32, 2][..]), (11, &[1, 4, 2][..])] {
            let (mut cfg, mut entries) = q4_fixture();
            cfg.vocab_size = rows;
            let t = entries
                .iter_mut()
                .find(|e| e.name == "token_embd.weight")
                .unwrap();
            *t = q4_0_entry(
                "token_embd.weight",
                vec![DIM as u64, rows as u64],
                &gen(1, rows * DIM, 0.2, 0.0),
            );
            let bytes = encode_gguf(&cfg, &entries);
            // `token_embd` has `rows` (5 / 11, both odd) rows; it is used for
            // both embedding lookup and the tied LM head, so the tail rows
            // participate in the logits.
            let plain_logits = plain_logits_bits(&bytes, prompt);
            let token_before = {
                let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
                g.tensor("token_embd.weight").unwrap().data.to_vec()
            };

            let mut packed = bytes.clone();
            let proof =
                repack_q4_0x4(&mut [&mut packed[..]], &Limits::default(), &mut || true).unwrap();
            assert_eq!(proof.tensors(), 9, "rows={rows}");
            assert!(proof.bytes > 0);
            let g = Gguf::parse(&packed, &Limits::default()).unwrap();
            let token = g.tensor("token_embd.weight").unwrap();
            assert_eq!(token.ty, GgmlType::Q4_0);
            assert_ne!(token.data, token_before, "rows={rows}: not repacked");
            let mut model = Model::load(&g).unwrap();
            model.adopt_q4_0x4(&proof).unwrap();
            assert_eq!(
                model_logits_bits(&model, prompt),
                plain_logits,
                "rows={rows}: repacked logits differ from plain"
            );
        }
    }

    #[test]
    fn repack_refuses_hostile_q4_0_tensor_shapes() {
        let (cfg, entries) = q4_fixture();
        let base = encode_gguf(&cfg, &entries);
        let prompt = [1u32, 2, 3];
        let base_logits = plain_logits_bits(&base, &prompt);

        // Columns not a multiple of 32 and zero dimensions are rejected by the
        // GGUF parser before repacking and leave the buffer untouched.
        for (label, dims) in [
            ("cols_not_multiple_of_32", vec![31u64, 8]),
            ("zero_cols", vec![0, 8]),
            ("zero_rows", vec![32, 0]),
        ] {
            let mut broken = entries.clone();
            let t = broken
                .iter_mut()
                .find(|e| e.name == "token_embd.weight")
                .unwrap();
            t.dims = dims;
            let bytes = encode_gguf(&cfg, &broken);
            let mut same = bytes.clone();
            let err =
                repack_q4_0x4(&mut [&mut same[..]], &Limits::default(), &mut || true).unwrap_err();
            assert!(
                matches!(err, InferenceError::Model(_)),
                "{label}: unexpected {err:?}"
            );
            assert_eq!(same, bytes, "{label}: buffer changed on error");
            assert_eq!(plain_logits_bits(&base, &prompt), base_logits);
        }

        // Short/truncated length (len mismatch) is a typed error too.
        let mut truncated = base.clone();
        truncated.truncate(truncated.len() - 1);
        let mut same = truncated.clone();
        let err =
            repack_q4_0x4(&mut [&mut same[..]], &Limits::default(), &mut || true).unwrap_err();
        assert!(matches!(err, InferenceError::Model(_)), "{err:?}");
        assert_eq!(same, truncated);
        assert_eq!(plain_logits_bits(&base, &prompt), base_logits);
    }
}
