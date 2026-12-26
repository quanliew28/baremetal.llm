//! A disk in memory, its formatter, and the volume of files on it.

mod format;
mod volume;

pub(crate) use format::plan;
pub use format::{format, FormatError, MIN_DISK};
pub use volume::DiskVolume;

use alloc::boxed::Box;
use alloc::vec::Vec;
use block_device::{check_request, BlockDevice, BlockError, BlockInfo, Lba};

/// A disk as the USB driver takes and gives it back.
pub type Medium = Box<dyn BlockDevice + Send>;

pub const BLOCK: usize = 512;
/// One allocation of the disk: large blocks are easier on the heap than one.
const PIECE: usize = 1 << 20;

/// A block device on the heap.
pub struct RamDisk {
    pieces: Vec<Vec<u8>>,
    blocks: u64,
}

impl core::fmt::Debug for RamDisk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "RamDisk({} blocks)", self.blocks)
    }
}

impl RamDisk {
    /// A zeroed disk of `bytes`, rounded down to whole blocks, or `None` if
    /// the heap has no room.
    pub fn new(bytes: u64) -> Option<Self> {
        let blocks = bytes / BLOCK as u64;
        let mut left = usize::try_from(blocks * BLOCK as u64).ok()?;
        let mut pieces = Vec::new();
        pieces.try_reserve_exact(left.div_ceil(PIECE)).ok()?;
        while left != 0 {
            let len = left.min(PIECE);
            let mut piece = Vec::new();
            piece.try_reserve_exact(len).ok()?;
            piece.resize(len, 0);
            pieces.push(piece);
            left -= len;
        }
        Some(Self { pieces, blocks })
    }
}

impl BlockDevice for RamDisk {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BLOCK as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let mut at = lba as usize * BLOCK;
        for block in buf.chunks_exact_mut(BLOCK) {
            block.copy_from_slice(&self.pieces[at / PIECE][at % PIECE..][..BLOCK]);
            at += BLOCK;
        }
        Ok(())
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let mut at = lba as usize * BLOCK;
        for block in buf.chunks_exact(BLOCK) {
            self.pieces[at / PIECE][at % PIECE..][..BLOCK].copy_from_slice(block);
            at += BLOCK;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
