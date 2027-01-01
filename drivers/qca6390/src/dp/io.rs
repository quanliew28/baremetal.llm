//! What a call of the data path works with: the rings' shared state (`hal`),
//! the chip's registers and the arena.

use crate::hal::{Hal, Regs, Ring};
use crate::Memory;

pub struct Io<'a, R, M> {
    pub(super) hal: &'a Hal,
    pub(super) regs: &'a mut R,
    pub(super) mem: &'a mut M,
    /// Ring accesses that failed: a pointer out of its ring, a chip asleep.
    faults: u32,
}

impl<'a, R: Regs, M: Memory> Io<'a, R, M> {
    pub fn new(hal: &'a Hal, regs: &'a mut R, mem: &'a mut M) -> Self {
        Io {
            hal,
            regs,
            mem,
            faults: 0,
        }
    }

    /// The address of the next entry of a ring the host fills; `None`: full.
    pub(super) fn fill(&mut self, ring: &mut Ring) -> Option<u32> {
        match ring.next_to_fill(self.mem) {
            Ok(slot) => slot.map(|s| s.at),
            Err(_) => {
                self.faults += 1;
                None
            }
        }
    }

    /// The address of the next entry the chip filled.
    pub(super) fn done(&mut self, ring: &mut Ring) -> Option<u32> {
        match ring.next_done(self.mem) {
            Ok(slot) => slot.map(|s| s.at),
            Err(_) => {
                self.faults += 1;
                None
            }
        }
    }

    pub(super) fn publish(&mut self, ring: &Ring) {
        if ring.publish(self.hal, self.regs, self.mem).is_err() {
            self.faults += 1;
        }
    }

    /// Publishes a ring again if the chip has not taken all of it.
    pub(super) fn remind(&mut self, ring: &Ring) {
        match ring.untaken(self.mem) {
            Ok(true) => self.publish(ring),
            Ok(false) => {}
            Err(_) => self.faults += 1,
        }
    }

    pub(super) fn take_faults(&mut self) -> u32 {
        core::mem::take(&mut self.faults)
    }
}

impl<R, M> core::fmt::Debug for Io<'_, R, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Io")
    }
}
