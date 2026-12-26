//! A buffer's address that is asked for once and kept.

use core::sync::atomic::{AtomicUsize, Ordering};

/// Holds an address, 0 while there is none.
#[derive(Debug)]
pub struct Once(AtomicUsize);

impl Once {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Once {
        Once(AtomicUsize::new(0))
    }

    /// The address kept, or what `make` gives; 0 from `make` is not kept.
    pub fn get_or(&self, make: impl FnOnce() -> usize) -> usize {
        let at = self.0.load(Ordering::Acquire);
        if at != 0 {
            return at;
        }
        let at = make();
        self.0.store(at, Ordering::Release);
        at
    }
}
