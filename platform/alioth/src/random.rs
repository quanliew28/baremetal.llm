//! Random bytes for keys, from the chip's own generator.

use sm8250::gcc::ALIOTH_GCC_BASE;
pub use sm8250::rng::RngError;
use sm8250::rng::{self, ALIOTH_RNG_BASE};

/// Fills `out`, or gives an error and zeros. Call it from the main core only:
/// it changes one bit of a clock register that the touch driver's start and
/// this share with nothing else.
pub fn fill(out: &mut [u8]) -> Result<(), RngError> {
    // SAFETY: both windows are in the identity-mapped device memory of the
    // SM8250 (`mmu.rs` maps the low 10 GiB so), this platform runs on no other
    // chip, and the clock registers are written by the main core alone.
    unsafe { rng::fill(ALIOTH_RNG_BASE, ALIOTH_GCC_BASE, out) }
}
