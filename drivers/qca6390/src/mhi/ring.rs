//! Rings in the arena. The host writes elements; the chip says how far it got
//! through pointers that are checked before use.

use super::regs::{CTX_RBASE, CTX_RLEN, CTX_RP, CTX_WP, ELEMENT};
use crate::{Arena, Error, Memory};

pub(super) fn zero(mem: &mut impl Memory, at: u32, len: u32) {
    const ZEROS: [u8; 4096] = [0; 4096];
    let mut done = 0;
    while done < len {
        let n = (len - done).min(ZEROS.len() as u32);
        mem.write(at + done, &ZEROS[..n as usize]);
        done += n;
    }
}

pub(super) fn write64(mem: &mut impl Memory, at: u32, value: u64) {
    mem.write(at, &value.to_le_bytes());
}

pub(super) fn element(mem: &mut impl Memory, at: u32) -> (u64, u32, u32) {
    let mut b = [0; ELEMENT as usize];
    mem.read(at, &mut b);
    let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    (
        u64::from(word(0)) | u64::from(word(4)) << 32,
        word(8),
        word(12),
    )
}

pub(super) fn put_element(mem: &mut impl Memory, at: u32, ptr: u32, dword0: u32, dword1: u32) {
    let mut b = [0; ELEMENT as usize];
    b[..4].copy_from_slice(&ptr.to_le_bytes());
    b[8..12].copy_from_slice(&dword0.to_le_bytes());
    b[12..].copy_from_slice(&dword1.to_le_bytes());
    mem.write(at, &b);
}

/// A ring of `n` elements at `base`, described by the context at `ctx`.
#[derive(Debug)]
pub(super) struct Ring {
    pub base: u32,
    pub n: u32,
    pub ctx: u32,
}

impl Ring {
    pub fn new(mem: &mut impl Memory, arena: &mut Arena, n: u32, ctx: u32) -> Result<Ring, Error> {
        let len = n * ELEMENT;
        let base = arena.take(len, len)?;
        zero(mem, base, len);
        write64(mem, ctx + CTX_RBASE, base.into());
        write64(mem, ctx + CTX_RLEN, len.into());
        write64(mem, ctx + CTX_RP, base.into());
        write64(mem, ctx + CTX_WP, base.into());
        Ok(Ring { base, n, ctx })
    }

    pub fn at(&self, index: u32) -> u32 {
        self.base + (index % self.n) * ELEMENT
    }

    /// The index of an element address the chip gave, or `None` if it is not one.
    pub fn index(&self, at: u64) -> Option<u32> {
        let off = at.checked_sub(self.base.into())?;
        let off = u32::try_from(off).ok()?;
        (off < self.n * ELEMENT && off % ELEMENT == 0).then_some(off / ELEMENT)
    }

    /// Where the chip says it is (event rings: its write pointer).
    pub fn chip_index(&self, mem: &mut impl Memory) -> Result<u32, Error> {
        let mut b = [0; 8];
        mem.read(self.ctx + CTX_RP, &mut b);
        self.index(u64::from_le_bytes(b))
            .ok_or(Error::Malformed("ring pointer"))
    }

    pub fn set_wp(&self, mem: &mut impl Memory, index: u32) -> u32 {
        let at = self.at(index);
        write64(mem, self.ctx + CTX_WP, at.into());
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_elements_of_the_ring_are_taken() {
        let ring = Ring {
            base: 0x1000,
            n: 4,
            ctx: 0,
        };
        assert_eq!(ring.index(0x1000), Some(0));
        assert_eq!(ring.index(0x1030), Some(3));
        for bad in [0, 0xfff, 0x1040, 0x1008, u64::MAX] {
            assert_eq!(ring.index(bad), None);
        }
        assert_eq!(ring.at(5), 0x1010);
    }
}
