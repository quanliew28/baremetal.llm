//! A copy of what a session holds of a chat, to go back to it without reading
//! it again.
//!
//! Every architecture stores K/V as `[layer][K, V][head][position][head_dim]`,
//! so the first positions of a chat are the first rows of each head's block.
//! Only those are copied, bit for bit; the context length may differ when they
//! are put back.

use alloc::vec::Vec;

use crate::{
    alloc_f32, checkpoint, kv_bytes, InferenceError, KvStorage, KvType, Session, SessionState,
};

/// See the module. It belongs to the model whose session it was taken from:
/// the owner has to keep it from any other, as only the sizes are checked.
#[derive(Debug)]
pub struct ParkedState {
    kv: KvStorage,
    pos: usize,
    recurrent: Vec<f32>,
    conv: Vec<f32>,
}

impl ParkedState {
    /// Compact, head-major F32 rows for non-recurrent sessions.
    pub fn f32_rows(&self) -> Option<&[f32]> {
        match &self.kv {
            KvStorage::F32(rows) if self.recurrent.is_empty() && self.conv.is_empty() => Some(rows),
            _ => None,
        }
    }

    /// Tokens it holds.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn bytes(&self) -> u64 {
        self.kv.bytes() + 4 * (self.recurrent.len() + self.conv.len()) as u64
    }
}

/// Copies the first `len` of every `from_block` elements of `from` to the
/// start of every `to_block` of `to`. `false`, with nothing copied, if they do
/// not have the same blocks.
fn copy_rows<T: Copy>(
    from: &[T],
    from_block: usize,
    to: &mut [T],
    to_block: usize,
    len: usize,
) -> bool {
    if len == 0 {
        return true;
    }
    let same = from_block >= len
        && to_block >= len
        && from.len().is_multiple_of(from_block)
        && to.len().is_multiple_of(to_block)
        && from.len() / from_block == to.len() / to_block;
    if same {
        for (from, to) in from
            .chunks_exact(from_block)
            .zip(to.chunks_exact_mut(to_block))
        {
            to[..len].copy_from_slice(&from[..len]);
        }
    }
    same
}

/// [`copy_rows`] of `pos` rows between caches of `from_ctx` and `to_ctx`.
fn copy_kv(
    from: &KvStorage,
    from_ctx: usize,
    to: &mut KvStorage,
    to_ctx: usize,
    pos: usize,
    head_dim: usize,
) -> bool {
    match (from, to) {
        (KvStorage::F32(f), KvStorage::F32(t)) => {
            copy_rows(f, from_ctx * head_dim, t, to_ctx * head_dim, pos * head_dim)
        }
        (KvStorage::F16(f), KvStorage::F16(t)) => {
            copy_rows(f, from_ctx * head_dim, t, to_ctx * head_dim, pos * head_dim)
        }
        (KvStorage::Q8_0(f), KvStorage::Q8_0(t)) => {
            // Whole blocks: a session is refused for another head size.
            let Ok(Ok(row)) = kv_bytes(KvType::Q8_0, head_dim).map(usize::try_from) else {
                return false;
            };
            copy_rows(f, from_ctx * row, t, to_ctx * row, pos * row)
        }
        _ => false,
    }
}

impl Session<'_, '_> {
    fn kv(&self) -> &KvStorage {
        match &self.state {
            SessionState::Llama(s) => &s.kv,
            SessionState::Qwen35(s) => s.kv(),
            SessionState::Lfm3(s) => s.kv(),
        }
    }

    /// Bytes [`Self::park`] would take now.
    pub fn parked_bytes(&self) -> u64 {
        let kv = self.kv().bytes() / self.context_len.max(1) as u64 * self.pos as u64;
        kv.saturating_add(checkpoint::plan(self.model).total_bytes())
    }

    /// Restore compact F32 rows into a fresh Llama shard. The caller must
    /// verify model identity, partition and token history before calling.
    pub fn restore_shard_rows(&mut self, pos: usize, rows: Vec<f32>) -> bool {
        if self.pos != 0
            || pos == 0
            || pos > self.context_len
            || !matches!(self.state, SessionState::Llama(_))
            || !matches!(self.kv(), KvStorage::F32(_))
            || rows.len() != self.kv().shape().1 / self.context_len * pos
            || !rows.iter().all(|v| v.is_finite())
        {
            return false;
        }
        self.unpark(&ParkedState {
            kv: KvStorage::F32(rows),
            pos,
            recurrent: Vec::new(),
            conv: Vec::new(),
        })
    }

    /// Copies what the session holds of its `position()` tokens.
    pub fn park(&self) -> Result<ParkedState, InferenceError> {
        let head_dim = self.model.config.head_dim;
        let kv = self.kv();
        let (ty, elems) = kv.shape();
        let mut parked = ParkedState {
            kv: KvStorage::alloc(ty, elems / self.context_len.max(1) * self.pos)?,
            pos: self.pos,
            recurrent: Vec::new(),
            conv: Vec::new(),
        };
        let mut done = copy_kv(
            kv,
            self.context_len,
            &mut parked.kv,
            self.pos,
            self.pos,
            head_dim,
        );
        if self.has_recurrent_state() {
            let plan = checkpoint::plan(self.model);
            let len = |bytes: u64| usize::try_from(bytes / 4).unwrap_or(usize::MAX);
            parked.recurrent = alloc_f32(len(plan.recurrent_bytes))?;
            parked.conv = alloc_f32(len(plan.conv_bytes))?;
            done &= self.snapshot_recurrent_state(&mut parked.recurrent, &mut parked.conv);
        }
        if done {
            Ok(parked)
        } else {
            Err(InferenceError::AllocFailed)
        }
    }

    /// Puts a copy back in place of what the session holds. `false` if it
    /// does not fit; the session is empty then. `logits()` is unspecified
    /// until the next token was read.
    pub fn unpark(&mut self, parked: &ParkedState) -> bool {
        self.reset();
        if parked.pos > self.context_len {
            return false;
        }
        let head_dim = self.model.config.head_dim;
        let ctx = self.context_len;
        let kv = match &mut self.state {
            SessionState::Llama(s) => &mut s.kv,
            SessionState::Qwen35(s) => s.kv_mut(),
            SessionState::Lfm3(s) => s.kv_mut(),
        };
        if !copy_kv(&parked.kv, parked.pos, kv, ctx, parked.pos, head_dim) {
            return false;
        }
        if self.has_recurrent_state() {
            return self.restore_recurrent_state(parked.pos, &parked.recurrent, &parked.conv);
        }
        self.pos = parked.pos;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_go_to_the_start_of_the_same_block() {
        // Two blocks of three rows of two, the first two rows of each.
        let from: Vec<u16> = (0..12).collect();
        let mut kept = [0u16; 8];
        assert!(copy_rows(&from, 6, &mut kept, 4, 4));
        assert_eq!(kept, [0, 1, 2, 3, 6, 7, 8, 9]);
        let mut wider = [99u16; 16];
        assert!(copy_rows(&kept, 4, &mut wider, 8, 4));
        assert_eq!(wider[..4], [0, 1, 2, 3]);
        assert_eq!(wider[4..8], [99; 4]);
        assert_eq!(wider[8..12], [6, 7, 8, 9]);
    }

    #[test]
    fn other_shapes_are_refused_unchanged() {
        let from = [1u16; 8];
        for (len, block) in [(4, 4), (12, 4), (7, 4), (8, 2)] {
            let mut to = alloc::vec![0u16; len];
            assert!(!copy_rows(&from, 4, &mut to, block, 4), "{len} {block}");
            assert!(to.iter().all(|&v| v == 0));
        }
        let f32s = KvStorage::F32(alloc::vec![0.0; 8]);
        let mut f16s = KvStorage::F16(alloc::vec![0; 8]);
        assert!(!copy_kv(&f32s, 2, &mut f16s, 2, 1, 4));
    }
}
