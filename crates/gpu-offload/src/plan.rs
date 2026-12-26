//! The memory the GPU's arena must give a split model, worked out before any
//! weight is read and then taken with the same sizes. Every figure is a number
//! of words that is allocated as it stands: the weights by the load, the
//! kernels' code and the buffers for activations and outputs by the runner
//! and [`Scratch`](crate::Scratch).

use alloc::vec::Vec;
use compute::{ActivationKind, GgmlType};
use gpu_runner::gpu::{page_bytes, MAX_WORDS};
use split_load::load::Header;

use crate::kernels::FORMATS;

/// The most matrices of one input, and so of output buffers.
pub(crate) const GROUP: usize = 4;
/// The prompt chunk of a session that is not told otherwise.
pub const DEFAULT_CHUNK: usize = 16;

/// Words of a buffer that is replaced by a larger one when needed.
pub(crate) fn grown(words: usize) -> usize {
    words.next_power_of_two().min(MAX_WORDS)
}

/// One matrix the GPU is to take part of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) format: usize,
    /// Rows on the GPU.
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// All of its rows: it may be computed with others of its input.
    pub(crate) whole: bool,
}

/// The shapes of a split load, and the bytes of arena its weights take.
pub(crate) fn shapes(header: &Header<'_>) -> (Vec<Shape>, u64) {
    let mut weights = 0;
    let shapes = header
        .tensors
        .iter()
        .filter_map(|t| {
            let (fit, _, row_bytes) = t.gpu?;
            weights += page_bytes(fit.scale_words()) + page_bytes(fit.data_words());
            let f = &FORMATS[fit.layout];
            let filled = fit.rows.next_multiple_of(f.r);
            Some(Shape {
                format: fit.layout,
                rows: fit.rows,
                cols: fit.blocks / filled.max(1) * f.block,
                whole: fit.rows == (t.len as usize) / row_bytes.max(1),
            })
        })
        .collect();
    (shapes, weights)
}

/// Words of each buffer for activations and outputs; 0: not used.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScratchWords {
    pub(crate) q8_meta: usize,
    pub(crate) q8_data: usize,
    pub(crate) q8_k: usize,
    pub(crate) y: [usize; GROUP],
}

impl ScratchWords {
    pub(crate) fn bytes(&self) -> u64 {
        [self.q8_meta, self.q8_data, self.q8_k]
            .iter()
            .chain(&self.y)
            .filter(|&&w| w > 0)
            .map(|&w| page_bytes(grown(w)))
            .sum()
    }
}

/// What prompt chunks of `chunk` tokens need. The output head (`Q3_K`) is
/// asked for one token at a time; were it asked for more, its buffers would
/// grow as they do without a plan.
pub(crate) fn scratch(shapes: &[Shape], chunk: usize) -> ScratchWords {
    let mut need = ScratchWords::default();
    for s in shapes {
        let f = &FORMATS[s.format];
        let head = f.ty == GgmlType::Q3_K;
        let tokens = if head { 1 } else { chunk };
        let blocks = tokens * (s.cols / f.block);
        if f.ty.activation_kind() == Some(ActivationKind::Q8_0) {
            need.q8_meta = need.q8_meta.max(blocks * adreno_repack::Q8_0_META_WORDS);
            need.q8_data = need.q8_data.max(blocks * adreno_repack::Q8_0_X_WORDS);
        } else {
            need.q8_k = need.q8_k.max(blocks * adreno_repack::Q8_K_WORDS);
        }
        let positions = if s.whole && !head { GROUP } else { 1 };
        for y in need.y.iter_mut().take(positions) {
            *y = (*y).max(tokens * s.rows);
        }
    }
    need
}

/// What the arena must still give, against what it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    /// Prompt tokens a chunk the buffers are sized for.
    pub chunk: usize,
    /// Bytes, whole pages.
    pub weights: u64,
    /// Kernel code and descriptor tables.
    pub code: u64,
    /// Activations and outputs.
    pub scratch: u64,
    /// Free in the arena before any of these.
    pub free: u64,
}

impl MemoryPlan {
    pub fn need(&self) -> u64 {
        self.weights + self.code + self.scratch
    }

    pub fn fits(&self) -> bool {
        self.need() <= self.free
    }
}

impl core::fmt::Display for MemoryPlan {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "chunk={} need={} weights={} code={} scratch={} free={} {}={}",
            self.chunk,
            self.need(),
            self.weights,
            self.code,
            self.scratch,
            self.free,
            if self.fits() { "slack" } else { "short" },
            self.free.abs_diff(self.need()),
        )
    }
}
