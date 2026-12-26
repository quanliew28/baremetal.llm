//! One counter for every volume, so that an `ETag` never comes back within a
//! boot, not even after a disk was remounted.

use core::sync::atomic::{AtomicU64, Ordering};

static LAST: AtomicU64 = AtomicU64::new(0);

pub(crate) fn next() -> u64 {
    LAST.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
}

/// Starts the counts of versions and of writes elsewhere, once, before the
/// first volume: a browser that goes on with a transfer after a restart must
/// not take another file of the same size for the one it began.
pub fn start_at(seed: u64) {
    // Mixed, because two boots differ in little of it.
    let mixed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    LAST.store(mixed, Ordering::Relaxed);
    crate::writes::start_at((mixed >> 32) as u32);
}
