//! Writes that are remembered, so that a step can put them back.

use alloc::vec::Vec;

use crate::{Bus, Fault};

#[derive(Debug, Default)]
pub struct Journal {
    entries: Vec<(u32, u32)>,
}

impl Journal {
    /// Changes the bits of `mask` and reads them back. The old value of the
    /// register is kept for [`Journal::restore`].
    pub fn set(&mut self, bus: &mut impl Bus, at: u32, mask: u32, value: u32) -> Result<(), Fault> {
        self.blind(bus, at, mask, value);
        if bus.read(at) & mask != value & mask {
            return Err(Fault::ReadBack(at));
        }
        Ok(())
    }

    /// As [`Journal::set`] for a register that reads something else.
    pub fn blind(&mut self, bus: &mut impl Bus, at: u32, mask: u32, value: u32) {
        let old = bus.read(at);
        self.entries.push((at, old));
        bus.write(at, (old & !mask) | (value & mask));
    }

    /// Whether nothing was changed.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Writes the old values back, the last first.
    pub fn restore(&mut self, bus: &mut impl Bus) {
        while let Some((at, old)) = self.entries.pop() {
            bus.write(at, old);
        }
    }
}
