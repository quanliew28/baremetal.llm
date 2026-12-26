//! Buffers of one size in the arena, each with one owner. The cookie that goes
//! to the chip carries a generation, so an old or invented one is refused.

use crate::{Arena, Error};
use alloc::vec::Vec;

pub const BUFFER: u32 = 2048;
/// Index bits of a cookie; the generation lies above them.
const INDEX_BITS: u32 = 10;
const GENERATION: u32 = 0x7f;
pub const MAX_BUFFERS: u32 = (1 << INDEX_BITS) - 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    /// Free, the host's.
    Free,
    /// The chip's until it returns the cookie.
    Chip,
    /// Returned, the host still reading it (a chain not complete yet).
    Held,
}

#[derive(Clone, Copy)]
struct Slot {
    owner: Owner,
    generation: u32,
}

pub struct Pool {
    base: u32,
    slots: Vec<Slot>,
    free: Vec<u16>,
}

impl Pool {
    pub fn new(arena: &mut Arena, count: u32) -> Result<Pool, Error> {
        let count = count.min(MAX_BUFFERS);
        let base = arena.take(count * BUFFER, BUFFER)?;
        Ok(Pool {
            base,
            slots: (0..count)
                .map(|_| Slot {
                    owner: Owner::Free,
                    generation: 0,
                })
                .collect(),
            free: (0..count as u16).rev().collect(),
        })
    }

    pub fn address(&self, index: u16) -> u32 {
        self.base + u32::from(index) * BUFFER
    }

    /// Gives a free buffer to the chip: its index, address and cookie (never 0).
    pub fn hand_out(&mut self) -> Option<(u16, u32, u32)> {
        let index = self.free.pop()?;
        let slot = self.slots.get_mut(usize::from(index))?;
        slot.owner = Owner::Chip;
        let cookie = (u32::from(index) + 1) | slot.generation << INDEX_BITS;
        Some((index, self.address(index), cookie))
    }

    /// The buffer a cookie from the chip names, now the host's (`Held`).
    pub fn take_back(&mut self, cookie: u32) -> Option<u16> {
        let index = (cookie & MAX_BUFFERS).checked_sub(1)?;
        let slot = self.slots.get_mut(index as usize)?;
        if slot.owner != Owner::Chip || cookie >> INDEX_BITS != slot.generation {
            return None;
        }
        slot.owner = Owner::Held;
        Some(index as u16)
    }

    /// Back to the free list; the old cookie is worth nothing from now on.
    pub fn release(&mut self, index: u16) {
        if let Some(slot) = self.slots.get_mut(usize::from(index)) {
            if slot.owner != Owner::Free {
                slot.owner = Owner::Free;
                slot.generation = (slot.generation + 1) & GENERATION;
                self.free.push(index);
            }
        }
    }

    pub fn count(&self, owner: Owner) -> usize {
        self.slots.iter().filter(|s| s.owner == owner).count()
    }

    pub fn count_free(&self) -> usize {
        self.free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct At;
    impl crate::Memory for At {
        fn arena(&self) -> (u32, u32) {
            (0x1000, 0x10000)
        }
        fn read(&mut self, _: u32, out: &mut [u8]) {
            out.fill(0);
        }
        fn write(&mut self, _: u32, _: &[u8]) {}
    }

    #[test]
    fn a_cookie_is_good_once() {
        let mut pool = Pool::new(&mut Arena::new(&At), 2).unwrap();
        let (a, at, cookie) = pool.hand_out().unwrap();
        assert_eq!((a, at, cookie), (0, 0x1000, 1));
        assert!(pool.hand_out().is_some() && pool.hand_out().is_none());
        for bad in [0, 3, 1 | 1 << 10, u32::MAX] {
            assert_eq!(pool.take_back(bad), None);
        }
        assert_eq!(pool.take_back(cookie), Some(0));
        assert_eq!(pool.take_back(cookie), None);
        pool.release(0);
        pool.release(0);
        assert_eq!(pool.count(Owner::Free), 1);
        let (_, _, next) = pool.hand_out().unwrap();
        assert_ne!(next, cookie);
        assert_eq!(pool.take_back(cookie), None);
    }
}
