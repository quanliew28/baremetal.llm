//! The Wi-Fi chip of the POCO F3 (QCA6390) as a station. The chip runs the
//! phone's own firmware; this starts it and talks to it.
//!
//! From the bottom: [`Bus`] and [`Memory`] are the platform; `pcie` brings the
//! link up; `mhi` loads the firmware and carries `qrtr` and `wlfw` (how the
//! host tells the firmware about itself); `hal`, `ce` and `htc` carry the
//! commands of `wmi`; `dp` carries data. `docs/wifi/CONTRACTS.md` has the rules.
//!
//! NOT RUN on the phone.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod ce;
pub mod dp;
pub mod hal;
pub mod htc;
pub mod listen;
pub mod mhi;
pub mod pcie;
pub mod qrtr;
pub mod radio;
#[cfg(test)]
mod sim;
pub mod start;
pub mod wlfw;
pub mod wmi;

pub use hal::{Hal, Regs, Ring, RingType, Setup, Slot};
pub use mhi::{LinkRegs, Mhi};
pub use pcie::Link;
pub use radio::{Pcie, Radio, Wire};
pub use start::Control;
pub use wlfw::{Firmware, Wlfw};

/// The link and the bus together, as the rings want them. The chip is kept
/// awake from mission mode on ([`Mhi::start`]), so waking has nothing to do.
#[derive(Debug)]
pub struct Bar<'a, B, L> {
    pub bus: &'a mut B,
    pub link: &'a mut L,
}

impl<B: Bus, L: LinkRegs> Regs for Bar<'_, B, L> {
    fn read(&mut self, offset: u32) -> u32 {
        self.link.read(self.bus, offset)
    }

    fn write(&mut self, offset: u32, value: u32) {
        self.link.write(self.bus, offset, value);
    }
}

/// Registers by physical address, and time. Every access is one plain 32-bit
/// load or store of device memory.
pub trait Bus {
    fn read(&mut self, at: u32) -> u32;
    fn write(&mut self, at: u32, value: u32);
    fn delay_us(&mut self, us: u32);
    fn now_us(&mut self) -> u64;
    /// Votes a supply (`smpa6`, ...) to at least `millivolts`. Never lower, never
    /// off: others share them. For a level resource (`cx.lvl`) the number is
    /// the level. `false`: not taken.
    fn supply(&mut self, resource: &str, millivolts: u32) -> bool;
    /// The chip may reach the arena and nothing else. `false`: refused, and then
    /// it must not be made a bus master.
    fn confine(&mut self) -> bool;
    /// Undoes `confine`. Only after the chip is in reset.
    fn release(&mut self);
    /// A fault the SMMU caught since the last call: `(status, address)`.
    fn fault(&mut self) -> Option<(u32, u64)>;
}

/// The one piece of memory the chip can reach. Addresses are the chip's; what
/// is outside the arena is never touched and reads as zero.
pub trait Memory {
    /// First address and size, both multiples of 4096.
    fn arena(&self) -> (u32, u32);
    /// What the chip wrote, not what a cache remembers.
    fn read(&mut self, at: u32, out: &mut [u8]);
    /// In the chip's sight before this returns, in order with [`Bus::write`].
    fn write(&mut self, at: u32, data: &[u8]);

    fn read32(&mut self, at: u32) -> u32 {
        let mut word = [0; 4];
        self.read(at, &mut word);
        u32::from_le_bytes(word)
    }

    fn write32(&mut self, at: u32, value: u32) {
        self.write(at, &value.to_le_bytes());
    }
}

/// Hands out the arena from the front. Nothing is given back before the chip
/// is in reset; then the whole arena is wiped and starts anew.
#[derive(Debug)]
pub struct Arena {
    next: u32,
    end: u32,
}

impl Arena {
    pub fn new(memory: &impl Memory) -> Arena {
        let (start, len) = memory.arena();
        Arena {
            next: start,
            end: start.saturating_add(len),
        }
    }

    /// `len` bytes at a multiple of `align` (a power of two), not wiped.
    pub fn take(&mut self, len: u32, align: u32) -> Result<u32, Error> {
        let at = self
            .next
            .checked_next_multiple_of(align.max(1))
            .ok_or(Error::ArenaFull)?;
        let next = at.checked_add(len).ok_or(Error::ArenaFull)?;
        if next > self.end {
            return Err(Error::ArenaFull);
        }
        self.next = next;
        Ok(at)
    }

    pub fn left(&self) -> u32 {
        self.end - self.next
    }
}

/// Says one line. Never a password, a key, a frame's content or a whole
/// hardware address.
pub type Say<'a> = dyn FnMut(core::fmt::Arguments<'_>) + 'a;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ArenaFull,
    Supply(&'static str),
    /// A status that did not come in time.
    Timeout(&'static str),
    /// Something other than what this chip answers.
    Surprise {
        what: &'static str,
        found: u32,
    },
    /// The SMMU was not set up: the chip may not reach memory.
    NotConfined,
    /// The chip reached for memory it may not have.
    Fault {
        status: u32,
        address: u64,
    },
    /// The firmware refused a request.
    Refused {
        what: &'static str,
        code: u32,
    },
    /// The firmware said it has crashed, or stopped answering.
    FirmwareGone,
    /// A message that does not fit its own lengths.
    Malformed(&'static str),
    /// A ring or queue is full; try again later.
    Full,
    /// Not in this state.
    State(&'static str),
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(u32, u32);
    impl Memory for Fixed {
        fn arena(&self) -> (u32, u32) {
            (self.0, self.1)
        }
        fn read(&mut self, _: u32, out: &mut [u8]) {
            out.fill(0);
        }
        fn write(&mut self, _: u32, _: &[u8]) {}
    }

    #[test]
    fn the_arena_aligns_and_ends() {
        let mut arena = Arena::new(&Fixed(0x1000, 0x2000));
        assert_eq!(arena.take(10, 4), Ok(0x1000));
        assert_eq!(arena.take(4, 256), Ok(0x1100));
        assert_eq!(arena.take(0x2000, 1), Err(Error::ArenaFull));
        assert_eq!(arena.take(0x1efc, 4), Ok(0x1104));
        assert_eq!((arena.left(), arena.take(1, 1)), (0, Err(Error::ArenaFull)));
        let mut top = Arena::new(&Fixed(0xffff_f000, 0x1000));
        assert_eq!(top.take(0x1000, 0x2000), Err(Error::ArenaFull));
    }
}
