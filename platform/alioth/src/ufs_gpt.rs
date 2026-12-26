//! `bmllm.ufs=gpt` (owner-approved, read-only): lists the GPT of each UFS
//! logical unit using the controller exactly as ABL left it.
//!
//! Only READ CAPACITY(10) and READ(10) are issued (see `sm8250::ufs`), only
//! partition-table blocks are read (protective MBR, GPT header, entry array),
//! and no partition contents are read. There is no write path.
//!
//! Memory: the firmware request lists (`UTRLBA`/`UTMRLBA`) are excluded from
//! the heap by [`exclusions`] before the MMU is enabled; the command
//! descriptor and a bounce buffer are static, cache-maintained around every
//! command. The UFS stream IDs' SMMU contexts were observed with translation
//! disabled (identity), so physical addresses are device addresses.

use block_device::{BlockDevice, BlockError, BlockInfo, Lba};
use gpt::Gpt;
use platform_qemu_virt::fdt::MemoryRegion;
use sm8250::ufs::{Capacity, Ufs, UfsError, UfsHw, MAX_TRANSFER, UCD_SIZE};
use sm8250::ufs_probe::ALIOTH_UFSHCI_BASE;

const UTRLBA: usize = 0x50;
const UTMRLBA: usize = 0x70;
/// Standard logical units probed (alioth Android shows sda..sdf).
const MAX_LUN: u8 = 7;
/// ~100 ms per command at 10 us polls.
const POLL_LIMIT: u32 = 10_000;
/// Bytes of one READ(10) unless `bmllm.ufs_kib=` asks for less: 256 KiB, 13 s
/// less than 64 KiB for full Loyal (docs/phase27/SESSION-14.md).
const DEFAULT_REQUEST: usize = MAX_TRANSFER;

#[repr(C, align(4096))]
struct Ucd([u8; 4096]);
#[repr(C, align(4096))]
struct Bounce([u8; MAX_TRANSFER]);

static mut UCD: Ucd = Ucd([0; 4096]);
static mut BOUNCE_BUF: Bounce = Bounce([0; MAX_TRANSFER]);
/// Bytes of the bounce buffer the reads use: the largest request.
static REQUEST: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(DEFAULT_REQUEST);

/// `bmllm.ufs_kib=64|128|256`: the most one READ(10) asks for. Anything else
/// keeps 256 KiB.
fn request_bytes(bootargs: Option<&str>) -> usize {
    let asked = bootargs.and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.ufs_kib="))
    });
    match asked {
        Some("64") => 64 * 1024,
        Some("128") => 128 * 1024,
        _ => DEFAULT_REQUEST,
    }
}

/// Takes the request size from the boot arguments, before [`attach`].
pub(crate) fn set_request_bytes(bootargs: Option<&str>) {
    REQUEST.store(
        request_bytes(bootargs),
        core::sync::atomic::Ordering::Relaxed,
    );
}

pub fn requested(bootargs: Option<&str>) -> bool {
    bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.ufs=gpt"))
}

fn mmio_read(off: usize) -> u32 {
    // SAFETY: UFSHCI window, Device memory (identity map, or MMU off during
    // early boot); aligned 32-bit load of a readable register.
    unsafe { crate::mmio::read32(ALIOTH_UFSHCI_BASE + off) }
}

/// Set once boot has excluded the firmware request-list pages from the heap.
static RESERVED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
/// Sticky after a timed-out command: the controller may still own the static
/// UCD/bounce memory, so no further command is issued in this boot.
static QUARANTINED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

fn quarantine() {
    QUARANTINED.store(true, core::sync::atomic::Ordering::Relaxed);
}

fn quarantined() -> bool {
    QUARANTINED.load(core::sync::atomic::Ordering::Relaxed)
}

/// READ CAPACITY(10) with the shared quarantine rule: a timeout may leave the
/// controller owning DMA memory, so nothing else is issued afterwards.
pub(crate) fn read_capacity(
    ufs: &mut Ufs<Hw>,
    lun: u8,
    buf: &mut [u8],
) -> Result<Capacity, UfsError> {
    if quarantined() {
        return Err(UfsError::Timeout);
    }
    match ufs.read_capacity(lun, buf) {
        Ok(cap) => Ok(cap),
        Err(e) => {
            if e == UfsError::Timeout {
                quarantine();
            }
            Err(e)
        }
    }
}

/// Records that boot kept the firmware request-list pages out of the heap.
pub fn mark_reserved() {
    RESERVED.store(true, core::sync::atomic::Ordering::Relaxed);
}

/// Whether `attach` is allowed: the request-list pages must be reserved.
pub fn reserved() -> bool {
    RESERVED.load(core::sync::atomic::Ordering::Relaxed)
}

/// The 4 KiB pages holding ABL's transfer and task-management request lists,
/// to keep out of the heap. Read-only; call with the MMU off or on.
pub fn exclusions() -> [Option<MemoryRegion>; 2] {
    let page = |base: u32| {
        (base != 0).then(|| MemoryRegion {
            base: u64::from(base) & !0xfff,
            size: 0x1000,
        })
    };
    [page(mmio_read(UTRLBA)), page(mmio_read(UTMRLBA))]
}

pub(crate) struct Hw;

impl UfsHw for Hw {
    fn read32(&mut self, off: usize) -> u32 {
        mmio_read(off)
    }

    fn write32(&mut self, off: usize, value: u32) {
        // Only UTRLDBR, UTRLCLR and IS are written by `sm8250::ufs`.
        debug_assert!(matches!(off, 0x58 | 0x5c | 0x20));
        // SAFETY: UFSHCI window; the driver writes only the doorbell, the
        // slot-clear and the interrupt-status (write-1-to-clear) registers.
        unsafe { crate::mmio::write32(ALIOTH_UFSHCI_BASE + off, value) }
    }

    fn dma_sync(&mut self, addr: usize, len: usize) {
        let ctr: u64;
        // SAFETY: CTR_EL0 is readable at EL1.
        unsafe { core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr) };
        let line = 4usize << ((ctr >> 16) & 0xf);
        let end = addr.saturating_add(len);
        let mut p = addr & !(line - 1);
        while p < end {
            // SAFETY: clean+invalidate by VA of mapped Normal memory owned by
            // the caller; does not change memory contents.
            unsafe { core::arch::asm!("dc civac, {}", in(reg) p) };
            p += line;
        }
        // SAFETY: barrier only.
        unsafe { core::arch::asm!("dsb sy") };
    }

    fn delay_us(&mut self, us: u32) {
        let ticks = crate::board::TIMER_FREQ_HZ * u64::from(us) / 1_000_000;
        let start = crate::timer::counter_value();
        while crate::timer::counter_value().wrapping_sub(start) < ticks {
            core::hint::spin_loop();
        }
    }
}

/// One logical unit as a read-only block device through the bounce buffer.
pub(crate) struct Lun<'a> {
    ufs: &'a mut Ufs<Hw>,
    lun: u8,
    block_size: u32,
    block_count: u64,
    bounce: &'a mut [u8],
    reads: u32,
}

impl<'a> Lun<'a> {
    pub(crate) fn new(
        ufs: &'a mut Ufs<Hw>,
        lun: u8,
        cap: sm8250::ufs::Capacity,
        bounce: &'a mut [u8],
    ) -> Self {
        Self {
            ufs,
            lun,
            block_size: cap.block_size,
            block_count: cap.block_count,
            bounce,
            reads: 0,
        }
    }
}

impl BlockDevice for Lun<'_> {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: self.block_size,
            block_count: self.block_count,
            read_only: true,
        }
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        if quarantined() {
            return Err(BlockError::Timeout);
        }
        let bs = self.block_size as usize;
        let per = (self.bounce.len() / bs).max(1);
        let mut done = 0usize;
        while done < buf.len() {
            let n = ((buf.len() - done) / bs).min(per);
            let at = lba + (done / bs) as u64;
            let at = u32::try_from(at).map_err(|_| BlockError::OutOfRange)?;
            let chunk = &mut self.bounce[..n * bs];
            self.ufs
                .read10(self.lun, at, self.block_size, chunk)
                .map_err(|e| {
                    if e == UfsError::Timeout {
                        quarantine();
                    }
                    match e {
                        UfsError::Timeout => BlockError::Timeout,
                        _ => BlockError::Io,
                    }
                })?;
            self.reads = self.reads.saturating_add(1);
            buf[done..done + n * bs].copy_from_slice(chunk);
            done += n * bs;
        }
        Ok(())
    }

    fn write_blocks(&mut self, _lba: Lba, _buf: &[u8]) -> Result<(), BlockError> {
        Err(BlockError::ReadOnly)
    }
}

/// Attaches to ABL's running controller with this module's static UCD and
/// returns it with the bounce buffer. Prints why on failure.
pub(crate) fn attach() -> Option<(Ufs<Hw>, &'static mut [u8])> {
    if !reserved() {
        crate::uart::print(format_args!(
            "BMLLM: ufs: not attaching: request list was not reserved at boot\n"
        ));
        return None;
    }
    if quarantined() {
        crate::uart::print(format_args!(
            "BMLLM: ufs: not attaching: quarantined after an earlier timeout\n"
        ));
        return None;
    }
    // SAFETY: single-threaded boot; these statics are only used through the
    // one `attach` call made per boot.
    let (ucd, bounce) = unsafe {
        (
            &mut (*core::ptr::addr_of_mut!(UCD)).0,
            &mut (*core::ptr::addr_of_mut!(BOUNCE_BUF)).0,
        )
    };
    debug_assert!(UCD_SIZE <= ucd.len());
    // SAFETY: `ucd` is a static 4 KiB-aligned buffer used only by this
    // driver; the firmware request-list pages were excluded from the heap
    // (`exclusions`), and the DRAM identity map covers them.
    match unsafe { Ufs::attach(Hw, ucd.as_mut_ptr() as usize, POLL_LIMIT) } {
        Ok(u) => {
            crate::uart::print(format_args!(
                "BMLLM: ufs: attached (request list 0x{:x}, read-only)\n",
                sm8250::ufs::request_list_base(&mut Hw)
            ));
            let len = REQUEST.load(core::sync::atomic::Ordering::Relaxed);
            crate::uart::print(format_args!("BMLLM: ufs: reads of {} KiB\n", len / 1024));
            Some((u, &mut bounce[..len]))
        }
        Err(e) => {
            crate::uart::print(format_args!("BMLLM: ufs: not attaching: {:?}\n", e));
            None
        }
    }
}

/// Prints capacity and partition table of each logical unit.
pub fn run() {
    let print = |args: core::fmt::Arguments<'_>| crate::uart::print(args);
    let Some((mut ufs, bounce)) = attach() else {
        return;
    };
    for lun in 0..=MAX_LUN {
        let cap = match read_capacity(&mut ufs, lun, &mut bounce[..64]) {
            Ok(c) => c,
            Err(e) => {
                print(format_args!(
                    "BMLLM: ufs-gpt: lun {} capacity {:?}\n",
                    lun, e
                ));
                if matches!(e, UfsError::Timeout | UfsError::Busy(_)) {
                    return;
                }
                continue;
            }
        };
        print(format_args!(
            "BMLLM: ufs-gpt: lun {} block={} blocks={} ({} MiB)\n",
            lun,
            cap.block_size,
            cap.block_count,
            cap.block_count * u64::from(cap.block_size) / (1024 * 1024)
        ));
        let mut dev = Lun::new(&mut ufs, lun, cap, &mut bounce[..]);
        let gpt = match Gpt::open(&mut dev) {
            Ok(g) => g,
            Err(e) => {
                print(format_args!("BMLLM: ufs-gpt: lun {} gpt {:?}\n", lun, e));
                continue;
            }
        };
        print(format_args!(
            "BMLLM: ufs-gpt: lun {} gpt source={:?} primary_problem={:?} entries={}\n",
            lun,
            gpt.source,
            gpt.primary_problem,
            gpt.entry_count()
        ));
        if let Err(err) = gpt.validate_entries(&mut dev) {
            print(format_args!(
                "BMLLM: ufs-gpt: lun {} entries invalid {:?}\n",
                lun, err
            ));
            continue;
        }
        for i in 0..gpt.entry_count() {
            match gpt.entry(&mut dev, i) {
                Ok(Some(e)) => {
                    let mut name = [0u8; 72];
                    let n = e.name_utf8(&mut name);
                    let name = core::str::from_utf8(&name[..n]).unwrap_or("?");
                    print(format_args!(
                        "BMLLM: ufs-gpt: lun {} #{} {} first={} blocks={} ({} KiB)\n",
                        lun,
                        i,
                        name,
                        e.first_lba,
                        e.block_count(),
                        e.block_count() * u64::from(cap.block_size) / 1024
                    ));
                }
                Ok(None) => {}
                Err(err) => {
                    print(format_args!(
                        "BMLLM: ufs-gpt: lun {} #{} {:?}\n",
                        lun, i, err
                    ));
                    break;
                }
            }
        }
        print(format_args!(
            "BMLLM: ufs-gpt: lun {} done reads={}\n",
            lun, dev.reads
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_listed_request_sizes_are_taken() {
        assert_eq!(request_bytes(None), 256 * 1024);
        assert_eq!(request_bytes(Some("bmllm.stage=2")), 256 * 1024);
        assert_eq!(request_bytes(Some("bmllm.ufs_kib=64")), 64 * 1024);
        assert_eq!(request_bytes(Some("a bmllm.ufs_kib=128 b")), 128 * 1024);
        assert_eq!(request_bytes(Some("bmllm.ufs_kib=256")), 256 * 1024);
        for bad in [
            "bmllm.ufs_kib=0",
            "bmllm.ufs_kib=4",
            "bmllm.ufs_kib=512",
            "bmllm.ufs_kib=256k",
            "bmllm.ufs_kib=",
        ] {
            assert_eq!(request_bytes(Some(bad)), 256 * 1024, "{bad}");
        }
    }
}
