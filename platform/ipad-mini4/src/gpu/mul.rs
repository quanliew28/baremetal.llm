//! `Q4_0` matrices times rows of numbers on the GPU: how the numbers go to
//! the program `mul1`, which takes one row of them. (One for four rows at a
//! time needs four times the registers and was four times slower.)
//!
//! It looks at two weights at a time, 16 bits apart in a word, and
//! multiplies them at once with two activations, also 16 bits apart but the
//! other way round: the upper half of the product is the sum of the two
//! products that are wanted.

use super::job::{Dispatch, Program};
use super::memory::Memory;
use super::{Error, Gpu};

pub const MUL1: (&[u8], u32) = (include_bytes!("programs/mul1.usc"), 38);

/// Columns of a block, and the bytes of its activations: a scale and them.
const BLOCK: usize = 32;
pub const ACTIVATION: usize = 34;
/// Words for one block of activations.
pub const PAIRS: usize = 16;
pub const SCALES: usize = 4;
/// Rows of a lane, and of a workgroup.
pub const GROUP_ROWS: usize = 4 * 32;

/// One block of activations for the programs: pairs, and the scale with the
/// two sums to begin with.
pub fn pack(block: &[u8; ACTIVATION], scale: f32) -> ([u32; PAIRS], [u32; SCALES]) {
    let x = |i: usize| i32::from(block[2 + i] as i8);
    let mut pairs = [0; PAIRS];
    let mut begin = [0x8000i32; 2];
    for (i, pair) in pairs.iter_mut().enumerate() {
        // Word i/4 of a row's nibbles, shifted by i%4 nibbles.
        let at = i / 4 * 4 + [0, 16, 1, 17][i % 4];
        let (a, b) = (x(at), x(at + 2));
        *pair = b.wrapping_add(a << 16) as u32;
        begin[i / 8] -= (8 * (a + b)) << 16;
    }
    (
        pairs,
        [scale.to_bits(), begin[0] as u32, begin[1] as u32, 0],
    )
}

/// Packs `blocks` and puts them where the programs read them: pairs from the
/// start of `pairs`, scales from the start of `scales`.
pub fn put(pairs: &Memory, scales: &Memory, blocks: &[u8]) {
    for (i, block) in blocks.chunks_exact(ACTIVATION).enumerate() {
        let scale = compute::f16::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        #[cfg(target_arch = "aarch64")]
        let (p, s) = {
            // SAFETY: every ARM processor that this runs on has NEON; the
            // block is `ACTIVATION` bytes.
            unsafe { pack_neon(block, scale) }
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (p, s) = {
            let mut whole = [0; ACTIVATION];
            whole.copy_from_slice(block);
            pack(&whole, scale)
        };
        pairs.put_words(4 * PAIRS * i, &p);
        scales.put_words(4 * SCALES * i, &s);
    }
}

/// [`pack`], eight numbers at a time.
///
/// # Safety
/// `block` must be [`ACTIVATION`] bytes long.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pack_neon(block: &[u8], scale: f32) -> ([u32; PAIRS], [u32; SCALES]) {
    use core::arch::aarch64::*;
    debug_assert_eq!(block.len(), ACTIVATION);
    let mut pairs = [0u32; PAIRS];
    let mut begin = [0u32; 2];
    // SAFETY: 32 bytes are read behind the two of the scale, and 16 words are
    // written.
    unsafe {
        let x = block.as_ptr().add(2).cast::<i8>();
        let (low, high) = (vld1q_s8(x), vld1q_s8(x.add(16)));
        for (half, (low, high)) in [
            (vget_low_s8(low), vget_low_s8(high)),
            (vget_high_s8(low), vget_high_s8(high)),
        ]
        .into_iter()
        .enumerate()
        {
            // Of each four a b c d: a and c are one pair, b and d the next.
            // Words c d a b, as 16-bit numbers.
            let low = vrev64q_s16(vrev32q_s16(vmovl_s8(low)));
            let high = vrev64q_s16(vrev32q_s16(vmovl_s8(high)));
            // Then c a | d b in each half.
            let wide = |v: int16x8_t| {
                let v = vreinterpretq_s8_s16(v);
                const ORDER: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];
                let v = vqtbl1q_s8(v, vld1q_u8(ORDER.as_ptr()));
                // A negative lower half takes one from the upper.
                let v = vreinterpretq_s32_s8(v);
                let lower = vshrq_n_s32::<16>(vshlq_n_s32::<16>(v));
                let upper = vshlq_n_s32::<16>(vshrq_n_s32::<16>(v));
                vaddq_s32(lower, upper)
            };
            let sum = vaddlvq_s16(low) + vaddlvq_s16(high);
            begin[half] = 0x8000u32.wrapping_sub(((8 * sum) << 16) as u32);
            let (low, high) = (wide(low), wide(high));
            let to = pairs.as_mut_ptr().add(8 * half).cast::<i32>();
            vst1q_s32(to, vzip1q_s32(low, high));
            vst1q_s32(to.add(4), vzip2q_s32(low, high));
        }
    }
    (pairs, [scale.to_bits(), begin[0], begin[1], 0])
}

#[derive(Clone, Copy, Debug)]
pub struct Programs {
    one: Program,
}

/// Where a matrix and its numbers are, as programs see them.
#[derive(Clone, Copy, Debug)]
pub struct Work {
    pub weights: u64,
    pub pairs: u64,
    pub scales: u64,
    pub out: u64,
    /// Four words for each start of a program, up to [`MAX_STARTS`].
    pub sizes: Memory,
    pub sizes_at: u64,
    pub cols: usize,
    /// Whole workgroups: a multiple of [`GROUP_ROWS`].
    pub rows: usize,
    pub tokens: usize,
}

pub const MAX_STARTS: usize = 64;

impl Programs {
    pub fn new(gpu: &mut Gpu) -> Result<Self, Error> {
        let one = gpu.add_program(MUL1.0, MUL1.1, 32).ok_or(Error::Room)?;
        Ok(Self { one })
    }

    /// Starts the multiplication; [`Gpu::finish`] waits for it.
    pub fn submit(&self, gpu: &mut Gpu, w: &Work) -> Result<u32, Error> {
        let blocks = w.cols / BLOCK;
        let groups = [(w.rows / GROUP_ROWS) as u32, 1, 1];
        let mut buffers = [[0u64; 5]; MAX_STARTS];
        if w.tokens > MAX_STARTS {
            return Err(Error::Room);
        }
        for (token, buffers) in buffers[..w.tokens].iter_mut().enumerate() {
            let sizes = 16 * token;
            w.sizes
                .put_words(sizes, &[blocks as u32, 0, w.rows as u32, 0x000F_000F]);
            // The order in which the compiler numbered them.
            *buffers = [
                w.sizes_at + sizes as u64,
                w.scales + (4 * SCALES * blocks * token) as u64,
                w.pairs + (4 * PAIRS * blocks * token) as u64,
                w.weights,
                w.out + (4 * w.rows * token) as u64,
            ];
        }
        let list: [Dispatch<'_>; MAX_STARTS] = core::array::from_fn(|i| Dispatch {
            program: self.one,
            buffers: &buffers[i],
            groups,
        });
        gpu.submit(&list[..w.tokens])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the program does with one row of a block.
    #[test]
    fn two_weights_at_a_time_give_the_sum_of_products() {
        let mut seed = 7u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        for round in 0..2000 {
            let mut block = [0u8; ACTIVATION];
            let mut row = [0u8; 16];
            match round {
                0 => (block, row) = ([0x81; ACTIVATION], [0; 16]),
                1 => (block, row) = ([127; ACTIVATION], [0; 16]),
                2 => (block, row) = ([0x81; ACTIVATION], [255; 16]),
                _ => {
                    block.fill_with(|| next().max(0x81).wrapping_add(next() & 1));
                    row.fill_with(&mut next);
                }
            }
            let (pairs, [scale, begin @ .., _]) = pack(&block, 0.5);
            assert_eq!(scale, 0.5f32.to_bits());
            #[cfg(target_arch = "aarch64")]
            // SAFETY: the block is an array of `ACTIVATION` bytes.
            unsafe {
                assert_eq!(pack_neon(&block, 0.5), pack(&block, 0.5), "{round}");
            }
            let mut sums = begin;
            for (i, pair) in pairs.into_iter().enumerate() {
                let word = u32::from_le_bytes(row[i / 4 * 4..][..4].try_into().unwrap());
                let weights = word >> (4 * (i % 4)) & 0x000F_000F;
                sums[i / 8] = sums[i / 8].wrapping_add(weights.wrapping_mul(pair));
            }
            let got: i32 = sums.map(|s| s as i32 >> 16).iter().sum();
            let want: i32 = (0..32)
                .map(|i| {
                    let nibble = row[i % 16] >> (i / 16 * 4) & 15;
                    (i32::from(nibble) - 8) * i32::from(block[2 + i] as i8)
                })
                .sum();
            assert_eq!(got, want, "{round}");
        }
    }
}
