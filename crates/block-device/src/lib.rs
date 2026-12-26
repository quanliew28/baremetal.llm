//! Platform-independent block storage interface (no_std, no alloc).
//!
//! Frozen Phase 17 contract. Backends: [`MemBlockDevice`] (tests, fault
//! injection), virtio-blk (QEMU), and read-only physical storage where it has
//! been validated. Every operation is bounded: backends must return
//! [`BlockError::Timeout`] instead of waiting forever, and must validate
//! ranges and buffer sizes before touching hardware or DMA memory.
#![no_std]

use core::fmt;

/// Logical block address (in units of [`BlockDevice::block_size`]).
pub type Lba = u64;

/// Errors every backend reports. No backend may panic on bad input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockError {
    /// `lba + count` exceeds the device, or overflows.
    OutOfRange,
    /// Buffer length is not `count * block_size`, or misaligned for DMA.
    BadBuffer,
    /// The device is read-only (by hardware or by policy).
    ReadOnly,
    /// The device did not complete within its bounded wait.
    Timeout,
    /// The device reported an I/O or protocol error.
    Io,
    /// The device is absent, not initialized, or failed initialization.
    NotReady,
    /// Operation not supported by this backend.
    Unsupported,
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OutOfRange => "block range out of bounds",
            Self::BadBuffer => "bad buffer length or alignment",
            Self::ReadOnly => "device is read-only",
            Self::Timeout => "device timed out",
            Self::Io => "device I/O error",
            Self::NotReady => "device not ready",
            Self::Unsupported => "operation not supported",
        })
    }
}

/// Static facts about a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockInfo {
    /// Bytes per block (512 or 4096 typically).
    pub block_size: u32,
    /// Number of blocks.
    pub block_count: Lba,
    /// Writes are refused (hardware or policy).
    pub read_only: bool,
}

/// A block device. Implementations must validate `lba`, `count` and buffer
/// length before any side effect.
pub trait BlockDevice {
    /// Device geometry and access policy.
    fn info(&self) -> BlockInfo;

    /// Read `buf.len() / block_size` blocks starting at `lba`.
    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError>;

    /// Write `buf.len() / block_size` blocks starting at `lba`.
    /// Read-only devices return [`BlockError::ReadOnly`] with no side effect.
    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError>;

    /// Make completed writes durable. Default: nothing to do.
    fn flush(&mut self) -> Result<(), BlockError> {
        Ok(())
    }
}

/// A device lent to a filesystem, so that it can be had back if the mount is
/// refused.
impl<D: BlockDevice + ?Sized> BlockDevice for &mut D {
    fn info(&self) -> BlockInfo {
        (**self).info()
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        (**self).read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        (**self).write_blocks(lba, buf)
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        (**self).flush()
    }
}

/// Validate a request against `info`; returns the block count.
pub fn check_request(info: &BlockInfo, lba: Lba, len: usize) -> Result<u64, BlockError> {
    let bs = info.block_size as usize;
    if bs == 0 || len == 0 || !len.is_multiple_of(bs) {
        return Err(BlockError::BadBuffer);
    }
    let count = (len / bs) as u64;
    let end = lba.checked_add(count).ok_or(BlockError::OutOfRange)?;
    if end > info.block_count {
        return Err(BlockError::OutOfRange);
    }
    Ok(count)
}

/// Fault to inject into a [`MemBlockDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// No fault.
    None,
    /// The next `n`th write (1 = next) fails with `Io` after writing only
    /// `blocks_written` blocks of it: simulates power loss mid-write.
    TornWrite { nth: u32, blocks_written: u32 },
    /// Every operation after `ops` successful ones returns `Timeout`.
    TimeoutAfter { ops: u32 },
}

/// RAM-backed block device over a caller-provided buffer, with fault
/// injection. Used for tests and disposable virtual disks.
#[derive(Debug)]
pub struct MemBlockDevice<'a> {
    data: &'a mut [u8],
    block_size: u32,
    read_only: bool,
    fault: Fault,
    writes: u32,
    ops: u32,
}

impl<'a> MemBlockDevice<'a> {
    /// `data.len()` must be a multiple of `block_size`; trailing bytes are ignored.
    pub fn new(data: &'a mut [u8], block_size: u32) -> Self {
        Self {
            data,
            block_size,
            read_only: false,
            fault: Fault::None,
            writes: 0,
            ops: 0,
        }
    }

    /// Refuse writes (policy read-only).
    pub fn set_read_only(&mut self, ro: bool) {
        self.read_only = ro;
    }

    /// Arm a fault (resets the operation counters).
    pub fn inject(&mut self, fault: Fault) {
        self.fault = fault;
        self.writes = 0;
        self.ops = 0;
    }

    /// Raw backing bytes (for test assertions).
    pub fn bytes(&self) -> &[u8] {
        self.data
    }

    fn tick(&mut self) -> Result<(), BlockError> {
        if let Fault::TimeoutAfter { ops } = self.fault {
            if self.ops >= ops {
                return Err(BlockError::Timeout);
            }
        }
        self.ops += 1;
        Ok(())
    }
}

impl BlockDevice for MemBlockDevice<'_> {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: self.block_size,
            block_count: (self.data.len() / self.block_size.max(1) as usize) as Lba,
            read_only: self.read_only,
        }
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        self.tick()?;
        let off = lba as usize * self.block_size as usize;
        buf.copy_from_slice(&self.data[off..off + buf.len()]);
        Ok(())
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        let info = self.info();
        check_request(&info, lba, buf.len())?;
        if info.read_only {
            return Err(BlockError::ReadOnly);
        }
        self.tick()?;
        self.writes += 1;
        let off = lba as usize * self.block_size as usize;
        if let Fault::TornWrite {
            nth,
            blocks_written,
        } = self.fault
        {
            if self.writes == nth {
                let n = (blocks_written as usize * self.block_size as usize).min(buf.len());
                self.data[off..off + n].copy_from_slice(&buf[..n]);
                return Err(BlockError::Io);
            }
        }
        self.data[off..off + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

/// Power lost at a chosen write: that write reaches the device only in part
/// (`torn` blocks of it), and nothing after it works until the wrapper is
/// taken apart. Writes before it are taken to be durable; a model of a
/// volatile write cache needs its own device.
#[derive(Debug)]
pub struct PowerCut<D> {
    inner: D,
    /// Writes still to succeed.
    left: u32,
    torn: u32,
    off: bool,
}

impl<D: BlockDevice> PowerCut<D> {
    /// The write after `writes` good ones is the one cut.
    pub fn new(inner: D, writes: u32, torn: u32) -> Self {
        Self {
            inner,
            left: writes,
            torn,
            off: false,
        }
    }

    /// Whether the cut has happened.
    pub fn cut(&self) -> bool {
        self.off
    }

    /// The device as the next boot finds it.
    pub fn into_inner(self) -> D {
        self.inner
    }

    fn powered(&self) -> Result<(), BlockError> {
        if self.off {
            Err(BlockError::NotReady)
        } else {
            Ok(())
        }
    }
}

impl<D: BlockDevice> BlockDevice for PowerCut<D> {
    fn info(&self) -> BlockInfo {
        self.inner.info()
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.powered()?;
        self.inner.read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        self.powered()?;
        if self.left == 0 {
            self.off = true;
            let block = self.info().block_size as usize;
            let part = (self.torn as usize)
                .saturating_mul(block)
                .min(buf.len() - block);
            if part != 0 {
                self.inner.write_blocks(lba, &buf[..part])?;
            }
            return Err(BlockError::Io);
        }
        self.left -= 1;
        self.inner.write_blocks(lba, buf)
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        self.powered()?;
        self.inner.flush()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn power_cut_tears_one_write_and_stops_the_rest() {
        let mut mem = [0u8; 512 * 4];
        let mut d = PowerCut::new(MemBlockDevice::new(&mut mem, 512), 1, 1);
        assert_eq!(d.write_blocks(0, &[1u8; 512]), Ok(()));
        assert!(!d.cut());
        assert_eq!(d.write_blocks(1, &[2u8; 1024]), Err(BlockError::Io));
        assert_eq!(d.write_blocks(3, &[3u8; 512]), Err(BlockError::NotReady));
        assert_eq!(d.flush(), Err(BlockError::NotReady));
        assert!(d.cut());
        let mem = d.into_inner();
        assert!(mem.bytes()[..1024].iter().all(|&b| b != 0));
        assert!(mem.bytes()[1024..].iter().all(|&b| b == 0));
    }

    use super::*;

    #[test]
    fn bounds_and_buffers() {
        let mut mem = [0u8; 512 * 8];
        let mut d = MemBlockDevice::new(&mut mem, 512);
        let mut b = [0u8; 512];
        assert_eq!(d.read_blocks(8, &mut b), Err(BlockError::OutOfRange));
        assert_eq!(d.read_blocks(u64::MAX, &mut b), Err(BlockError::OutOfRange));
        assert_eq!(d.read_blocks(0, &mut b[..100]), Err(BlockError::BadBuffer));
        assert_eq!(d.read_blocks(0, &mut []), Err(BlockError::BadBuffer));
        assert!(d.write_blocks(7, &[1u8; 512]).is_ok());
        d.read_blocks(7, &mut b).unwrap();
        assert!(b.iter().all(|&x| x == 1));
    }

    #[test]
    fn read_only_has_no_side_effect() {
        let mut mem = [0u8; 512 * 2];
        let mut d = MemBlockDevice::new(&mut mem, 512);
        d.set_read_only(true);
        assert_eq!(d.write_blocks(0, &[9u8; 512]), Err(BlockError::ReadOnly));
        assert!(d.bytes().iter().all(|&x| x == 0));
    }

    #[test]
    fn torn_write_and_timeout() {
        let mut mem = [0u8; 512 * 4];
        let mut d = MemBlockDevice::new(&mut mem, 512);
        d.inject(Fault::TornWrite {
            nth: 1,
            blocks_written: 1,
        });
        assert_eq!(d.write_blocks(0, &[7u8; 1024]), Err(BlockError::Io));
        assert!(d.bytes()[..512].iter().all(|&x| x == 7));
        assert!(d.bytes()[512..1024].iter().all(|&x| x == 0));
        d.inject(Fault::TimeoutAfter { ops: 1 });
        let mut b = [0u8; 512];
        assert!(d.read_blocks(0, &mut b).is_ok());
        assert_eq!(d.read_blocks(0, &mut b), Err(BlockError::Timeout));
    }
}
