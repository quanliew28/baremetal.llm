//! One softmax over many tiles.
//!
//! Tiles are never normalised on their own. [`SoftmaxAcc`] keeps the largest
//! logit so far and the sum of `exp(logit - max)`; a larger one rescales what
//! was added before, so the result does not depend on how rows were cut.

use compute::kv::KvCodec;
use compute::Backend;

/// Rows of one KV head that share a query rotation.
#[derive(Clone, Copy, Debug)]
pub struct Segment<'a> {
    pub key_codec: KvCodec,
    pub value_codec: KvCodec,
    pub keys: &'a [u8],
    pub values: &'a [u8],
    pub rows: usize,
}

/// Rows scored at once; bounds the scratch, not the segment.
pub const TILE: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct SoftmaxAcc {
    max: f32,
    sum: f32,
}

impl Default for SoftmaxAcc {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftmaxAcc {
    pub const fn new() -> Self {
        Self {
            max: f32::NEG_INFINITY,
            sum: 0.0,
        }
    }

    /// The state as two numbers, to be kept next to the sums it belongs to.
    pub const fn into_parts(self) -> (f32, f32) {
        (self.max, self.sum)
    }

    pub const fn from_parts(max: f32, sum: f32) -> Self {
        Self { max, sum }
    }

    /// Adds `seg` to the running, unnormalised `out`. `scores` needs
    /// `min(rows, TILE)` values. A row whose logit is not finite is left out.
    pub fn add(
        &mut self,
        backend: &dyn Backend,
        q: &[f32],
        scale: f32,
        seg: &Segment<'_>,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let (kb, vb) = (
            seg.key_codec.row_bytes(q.len()),
            seg.value_codec.row_bytes(q.len()),
        );
        let mut at = 0;
        while at < seg.rows {
            let n = (seg.rows - at).min(TILE);
            let s = &mut scores[..n];
            backend.kv_scores(
                seg.key_codec,
                q,
                &seg.keys[at * kb..(at + n) * kb],
                scale,
                s,
            );
            self.weigh(backend, s, out);
            backend.kv_accumulate(seg.value_codec, s, &seg.values[at * vb..(at + n) * vb], out);
            at += n;
        }
    }

    /// Turns logits into weights for this state, and scales what is in `out`
    /// down where one of them is larger than all before.
    fn weigh(&mut self, backend: &dyn Backend, logits: &mut [f32], out: &mut [f32]) {
        let (top, sum) = backend.kv_weights(logits, self.max);
        if top > self.max {
            if self.sum > 0.0 {
                let shrink = compute::math::expf(self.max - top);
                self.sum *= shrink;
                for o in out.iter_mut() {
                    *o *= shrink;
                }
            }
            self.max = top;
        }
        self.sum += sum;
    }

    /// [`Self::add`] for four queries that read the same rows. `out` holds
    /// their sums one after the other, `scores` four times `min(rows, TILE)`.
    pub fn add4(
        states: &mut [Self; 4],
        backend: &dyn Backend,
        q: [&[f32]; 4],
        scale: f32,
        seg: &Segment<'_>,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        let d = q[0].len();
        let (kb, vb) = (seg.key_codec.row_bytes(d), seg.value_codec.row_bytes(d));
        let mut at = 0;
        while at < seg.rows {
            let n = (seg.rows - at).min(TILE);
            let s = &mut scores[..4 * n];
            let keys = &seg.keys[at * kb..(at + n) * kb];
            backend.kv_scores4(seg.key_codec, q, keys, scale, s);
            for (i, state) in states.iter_mut().enumerate() {
                let s = &mut s[i * n..(i + 1) * n];
                state.weigh(backend, s, &mut out[i * d..(i + 1) * d]);
            }
            let values = &seg.values[at * vb..(at + n) * vb];
            backend.kv_accumulate4(seg.value_codec, s, values, out);
            at += n;
        }
    }

    /// Normalises `out`. With no rows at all it stays zero.
    pub fn finish(self, out: &mut [f32]) {
        if self.sum > 0.0 {
            let inv = 1.0 / self.sum;
            for o in out {
                *o *= inv;
            }
        }
    }
}
