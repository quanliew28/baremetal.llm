//! The shared memory with the DSP, over a small trait.

/// Bytes of the shared memory region.
pub const SMEM_SIZE: u32 = 0x20_0000;

/// The shared memory. Offsets are from its start; the implementer refuses
/// those outside [`SMEM_SIZE`] (reads then give zeros).
pub trait Shared {
    fn read(&mut self, at: u32, out: &mut [u8]);
    /// `at` is a multiple of 4.
    fn write32(&mut self, at: u32, value: u32);
    /// Everything written so far is visible to the DSP.
    fn barrier(&mut self);

    fn word(&mut self, at: u32) -> u32 {
        let mut b = [0; 4];
        self.read(at, &mut b);
        u32::from_le_bytes(b)
    }
}
