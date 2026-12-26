//! Area average to make smaller, bilinear to make larger, each axis by itself,
//! in exact whole numbers and a few rows of memory.

use crate::{zeroed, Error};

/// How one axis goes from `from` samples to `to`.
#[derive(Clone, Copy)]
struct Axis {
    from: u64,
    to: u64,
}

impl Axis {
    /// What the weights of one output sample add up to.
    fn total(self) -> u64 {
        if self.to < self.from {
            self.from
        } else {
            2 * self.to
        }
    }

    /// The input samples of output `i`, each with its weight.
    fn taps(self, i: usize) -> impl Iterator<Item = (usize, u64)> {
        let Axis { from, to } = self;
        let i = i as u64;
        let (first, count, start, end, between) = if to < from {
            // In units of 1/to of an input sample.
            let (start, end) = (i * from, (i + 1) * from);
            let first = start / to;
            (first, end.div_ceil(to) - first, start, end, 0)
        } else {
            // The output's centre, in units of 1/(2 to), from the first
            // input's centre; the edges repeat.
            let at = ((2 * i + 1) * from).saturating_sub(to);
            let at = at.min((from - 1) * 2 * to);
            let (first, part) = (at / (2 * to), at % (2 * to));
            (first, 1 + u64::from(part > 0), 0, 0, part)
        };
        (first..first + count).map(move |j| {
            let weight = if to < from {
                ((j + 1) * to).min(end) - (j * to).max(start)
            } else if j == first {
                2 * to - between
            } else {
                between
            };
            (j as usize, weight)
        })
    }
}

/// `row(y, out)` gives input row `y` as RGB; `out` takes `to.0 * to.1 * 3`.
pub(crate) fn resize(
    from: (usize, usize),
    to: (usize, usize),
    mut row: impl FnMut(usize, &mut [u8]),
    out: &mut [u8],
) -> Result<(), Error> {
    if from == to {
        for (y, line) in out.chunks_exact_mut(to.0 * 3).enumerate() {
            row(y, line);
        }
        return Ok(());
    }
    let axis = |from, to| Axis {
        from: from as u64,
        to: to as u64,
    };
    let (across, down) = (axis(from.0, to.0), axis(from.1, to.1));
    let mut input: alloc::vec::Vec<u8> = zeroed(from.0 * 3)?;
    let mut narrow: alloc::vec::Vec<u32> = zeroed(to.0 * 3)?;
    let mut sums: alloc::vec::Vec<u64> = zeroed(to.0 * 3)?;
    // The columns' inputs and weights, worked out once: every output's in
    // turn, each list ended by where it stops. At most from + 2 to of them.
    let mut taps: alloc::vec::Vec<(u32, u32)> = alloc::vec::Vec::new();
    let mut ends: alloc::vec::Vec<usize> = zeroed(to.0)?;
    taps.try_reserve_exact(from.0 + 2 * to.0)
        .map_err(|_| Error::Memory)?;
    for (x, end) in ends.iter_mut().enumerate() {
        taps.extend(across.taps(x).map(|(j, w)| (j as u32, w as u32)));
        *end = taps.len();
    }
    let mut held = None;
    let total = across.total() * down.total();
    for (i, line) in out.chunks_exact_mut(to.0 * 3).enumerate() {
        sums.fill(total / 2);
        for (y, weight) in down.taps(i) {
            // Rows are asked for in order, so one kept row is enough.
            if held != Some(y) {
                row(y, &mut input);
                let mut start = 0;
                for (pixel, &end) in narrow.chunks_exact_mut(3).zip(&ends) {
                    let mut sum = [0u32; 3];
                    for &(j, w) in &taps[start..end] {
                        let at = j as usize * 3;
                        for (s, v) in sum.iter_mut().zip(&input[at..at + 3]) {
                            // At most 255 * 2 * MAX_SIDE.
                            *s += u32::from(*v) * w;
                        }
                    }
                    pixel.copy_from_slice(&sum);
                    start = end;
                }
                held = Some(y);
            }
            for (s, v) in sums.iter_mut().zip(&narrow) {
                *s += u64::from(*v) * weight;
            }
        }
        for (o, s) in line.iter_mut().zip(&sums) {
            *o = (s / total) as u8;
        }
    }
    Ok(())
}
