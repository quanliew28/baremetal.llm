//! The controller of the iPad mini 4: power, PHY, registers, DMA memory.

use super::dwc2::{Buf, Bus, BULK_IN_LEN, BULK_OUT_LEN};
use crate::{mmio, mmu};

const CORE: usize = 0x2_0C10_0000;
const PHY: usize = 0x2_0C00_0030;
const COMPLEX: usize = 0x2_0C90_0000;
/// Power switches of the USB complex, the control bus and the device block.
const GATES: [usize; 3] = [0x2_0E02_0248, 0x2_0E02_0250, 0x2_0E02_0288];
/// The controller gives 32 address bits; the complex puts this above them.
const TO_RAM: u32 = 1 << 8 | 8;
const RAM_BASE: u64 = 0x8_0000_0000;

#[repr(C, align(4096))]
struct Memory {
    bulk_out: [u8; BULK_OUT_LEN],
    bulk_in: [u8; BULK_IN_LEN],
    control_in: [u8; 512],
    control_out: [u8; 512],
}

static mut MEMORY: Memory = Memory {
    bulk_out: [0; BULK_OUT_LEN],
    bulk_in: [0; BULK_IN_LEN],
    control_in: [0; 512],
    control_out: [0; 512],
};

/// The one owner of the controller's registers and [`MEMORY`].
#[derive(Debug)]
pub struct Hardware(());

/// What the PHY was set to by the loader.
#[derive(Clone, Copy, Debug)]
pub struct Phy {
    pub config: [u32; 2],
    pub powered: bool,
}

impl Hardware {
    /// Switches the controller on and starts its PHY as a device.
    ///
    /// # Safety
    /// Call once, with the device window and this kernel's RAM mapped.
    pub unsafe fn new() -> (Self, Phy) {
        let mut powered = true;
        for gate in GATES {
            // SAFETY: power switches of the USB blocks alone; the low four
            // bits are the wanted state, bits 4 to 7 the present one.
            powered &= unsafe {
                mmio::write(gate, mmio::read(gate) | 0xF);
                mmio::wait(10_000, || mmio::read(gate) >> 4 & 0xF == 0xF)
            };
        }
        let mut config = [0; 2];
        if powered {
            // SAFETY: the PHY is powered now; these are only read.
            config = unsafe { [mmio::read(PHY + 8), mmio::read(PHY + 0xC)] };
            Self::wake_phy();
        }
        (Self(()), Phy { config, powered })
    }

    fn wake_phy() {
        // SAFETY: called with the PHY and the complex powered. The order and
        // the bits are m1n1's; the two tuning words of this device stay as
        // m1n1 took them from Apple's device tree.
        unsafe {
            for remap in [0x1C, 0x3C, 0x5C, 0x7C] {
                mmio::write(COMPLEX + remap, TO_RAM);
            }
            mmio::write(PHY, mmio::read(PHY) | 1);
            mmio::delay_us(20);
            mmio::write(PHY, mmio::read(PHY) & !0xC);
            mmio::delay_us(20);
            mmio::write(PHY, mmio::read(PHY) & !1);
            mmio::delay_us(20);
            mmio::write(PHY + 4, mmio::read(PHY + 4) & !2);
            mmio::delay_us(1500);
        }
    }

    fn buffer(buf: Buf) -> (*mut u8, usize) {
        let memory = &raw mut MEMORY;
        // SAFETY: only addresses of fields of a static are formed.
        unsafe {
            match buf {
                Buf::BulkOut => ((&raw mut (*memory).bulk_out).cast(), BULK_OUT_LEN),
                Buf::BulkIn => ((&raw mut (*memory).bulk_in).cast(), BULK_IN_LEN),
                Buf::ControlIn => ((&raw mut (*memory).control_in).cast(), 512),
                Buf::ControlOut => ((&raw mut (*memory).control_out).cast(), 512),
            }
        }
    }
}

impl Bus for Hardware {
    fn read(&mut self, reg: usize) -> u32 {
        // SAFETY: a register of the powered controller; `reg` is one of the
        // offsets in `dwc2::reg`.
        unsafe { mmio::read(CORE + reg) }
    }

    fn write(&mut self, reg: usize, value: u32) {
        mmu::dsb_sy();
        // SAFETY: as in `read`; the values follow m1n1's driver.
        unsafe { mmio::write(CORE + reg, value) };
    }

    fn now_us(&mut self) -> u64 {
        mmio::now_us()
    }

    fn address(&self, buf: Buf) -> u32 {
        (Self::buffer(buf).0 as u64 - RAM_BASE) as u32
    }

    fn send(&mut self, buf: Buf, fill: &mut dyn FnMut(&mut [u8]) -> usize) -> usize {
        let (start, size) = Self::buffer(buf);
        // SAFETY: the buffer belongs to `self`, and the driver fills an IN
        // buffer only while no transfer reads it.
        let len = fill(unsafe { core::slice::from_raw_parts_mut(start, size) }).min(size);
        mmu::clean_range(start as usize, start as usize + len);
        len
    }

    fn lend(&mut self, buf: Buf) {
        let (start, size) = Self::buffer(buf);
        // No dirty line may land on what the controller will write.
        mmu::clean_invalidate_range(start as usize, start as usize + size);
        mmu::dsb_sy();
    }

    fn received(&mut self, buf: Buf, from: usize, to: usize) -> &[u8] {
        let (start, size) = Self::buffer(buf);
        assert!(from <= to && to <= size);
        // Lines read ahead of the transfer are old.
        mmu::invalidate_range(start as usize + from, start as usize + to);
        // SAFETY: in bounds of the buffer that belongs to `self`; the
        // controller has written these bytes and does not write them again
        // before the next `lend`.
        unsafe { core::slice::from_raw_parts(start.add(from), to - from) }
    }

    fn reset_phy(&mut self) {
        Self::wake_phy();
    }

    fn connect(&mut self) {
        // SAFETY: the PHY is powered, see `new`.
        unsafe { mmio::write(PHY + 4, mmio::read(PHY + 4) | 2) };
    }
}
