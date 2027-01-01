//! Opt-in USB device-mode console (`bmllm.usb=acm`).
//!
//! Global glue for the DWC3 hardware layer in [`dwc3`]:
//! * parses the `bmllm.usb=acm` bootarg (default OFF);
//! * owns the static driver behind a spinlock so console writes and the
//!   100 Hz timer tick can poll it (the timer path uses try-lock so it can
//!   never deadlock against the console path);
//! * keeps the last 256 KiB of `uart::print` for a host that was away
//!   (`usb_acm::link`), and has a 2 KiB RX ring behind [`read_byte`].
//!
//! With `bmllm.net=usb` the device is also a CDC-ECM network card, whose frames
//! pass through [`net_receive`] and [`net_send`].
//!
//! Nothing here has been validated on physical hardware. Stage 1 never calls
//! this module. `unsafe` is limited to the `static mut DRIVER` access under
//! the lock; MMIO/DMA unsafe lives in `usb/dwc3.rs`.

pub mod dwc3;
#[cfg(test)]
mod sim;
#[cfg(test)]
mod sim_tests;

extern crate alloc;

use alloc::boxed::Box;
use core::sync::atomic::{AtomicBool, Ordering};

use block_device::BlockDevice;
pub use dwc3::UsbError;
use dwc3::{Disk, Dwc3, Net};
use usb_acm::ether::{FrameQueue, SLOT};
use usb_acm::msc::{Bot, Config, Events};

/// DWC3 wrapper/core base (`ssusb@a600000` / `dwc3@a600000`).
pub const DWC3_BASE: u64 = 0x0a60_0000;
/// Wrapper MMIO window size mapped Device-nGnRE by the alioth MMU.
pub const DWC3_MMIO_SIZE: u64 = 0x10_0000;

/// 64 KiB alignment keeps the small pool inside one 2 MiB block (one L3 table;
/// the pool with the disk may take two) and gives a natural 4 KiB/64-byte DMA
/// alignment.
pub const DMA_POOL_ALIGN: u64 = 0x1_0000;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static LOCK: AtomicBool = AtomicBool::new(false);
static mut DRIVER: Option<Dwc3> = None;
/// What was printed last, for a host that comes back.
// SAFETY: borrowed once, by `init`, which boot code calls once; the driver then
// owns it and is used only under LOCK.
static mut LOG_BUFFER: [u8; dwc3::LOG_BYTES] = [0; dwc3::LOG_BYTES];

/// Frames kept in each direction.
const NET_FRAMES: usize = 16;
// SAFETY: as LOG_BUFFER.
static mut NET_RX: ([[u8; SLOT]; NET_FRAMES], [u16; NET_FRAMES]) =
    ([[0; SLOT]; NET_FRAMES], [0; NET_FRAMES]);
// SAFETY: as `LOG_BUFFER`.
static mut NET_TX: ([[u8; SLOT]; NET_FRAMES], [u16; NET_FRAMES]) =
    ([[0; SLOT]; NET_FRAMES], [0; NET_FRAMES]);

/// A panic or an exception is being reported.
static FATAL: AtomicBool = AtomicBool::new(false);
/// How long a fatal report waits for the lock. Its own core may hold it, and
/// would then wait for ever while the timer keeps the watchdog quiet.
const FATAL_LOCK_TICKS: u64 = crate::board::TIMER_FREQ_HZ / 20;

/// From now on nothing waits for the driver without end.
pub fn fatal() {
    FATAL.store(true, Ordering::Release);
}

/// False only for a fatal report that could not have the lock.
fn lock() -> bool {
    let mut since = None;
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        if FATAL.load(Ordering::Acquire) {
            let now = crate::timer::counter_value();
            if now.wrapping_sub(*since.get_or_insert(now)) >= FATAL_LOCK_TICKS {
                return false;
            }
        }
        core::hint::spin_loop();
    }
    true
}

fn unlock() {
    LOCK.store(false, Ordering::Release);
}

fn with_driver_locked<R>(f: impl FnOnce(&mut Dwc3) -> R) -> Option<R> {
    if !lock() {
        return None;
    }
    // SAFETY: LOCK is held exclusively for the closure call; DRIVER is only
    // written in `init` under the same lock and never aliased elsewhere. The
    // closure calls only `Dwc3` field/ring methods that never print or
    // re-enter this module.
    let out = unsafe { (*core::ptr::addr_of_mut!(DRIVER)).as_mut().map(f) };
    unlock();
    out
}

fn with_driver_try<R>(f: impl FnOnce(&mut Dwc3) -> R) -> Option<R> {
    if LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return None;
    }
    // SAFETY: as `with_driver_locked`; LOCK was acquired exclusively. Used by
    // the timer tick so an interrupted console writer cannot deadlock.
    let out = unsafe { (*core::ptr::addr_of_mut!(DRIVER)).as_mut().map(f) };
    unlock();
    out
}

/// Prints a USB bring-up breadcrumb and pauses ~1 s, so the last step
/// before a reset is readable on screen/video (and lands in ramoops when
/// `bmllm.ramoops=1`). Boot-time only.
pub(crate) fn step(args: core::fmt::Arguments<'_>) {
    crate::uart::print(format_args!("BMLLM: usb-step {}\n", args));
    let start = crate::timer::counter_value();
    while crate::timer::counter_value().wrapping_sub(start) < crate::board::TIMER_FREQ_HZ {
        core::hint::spin_loop();
    }
}

static NO_DMA_TEST: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// `bmllm.usbtest=nodma`: bring the core up and set RUN_STOP with every
/// device/endpoint event disabled, so the controller never DMA-writes the
/// event ring. Isolates "connect + DMA" from "connect" for reset triage.
pub fn configure_test_mode(bootargs: Option<&str>) {
    let on = bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.usbtest=nodma"));
    NO_DMA_TEST.store(on, Ordering::Release);
}

pub fn no_dma_test() -> bool {
    NO_DMA_TEST.load(Ordering::Acquire)
}

/// Qualcomm apps SMMU (SMMU-500) on SM8250, global register space 0.
const APPS_SMMU_BASE: usize = 0x1500_0000;
/// USB DWC3 stream ID on SM8250 (`iommus = <&apps_smmu 0x0 0x0>`, register
/// fact from the mainline sm8250 DT; no code copied).
const USB_SID: u32 = 0x0;

/// Upper bound of the apps SMMU register window touched here (global
/// spaces + context banks; SMMU-500 with <= 128 CBs of 4 KiB/64 KiB pages
/// fits in 0x10_0000 only for 4 KiB pages, enforced below).
pub(crate) const APPS_SMMU_WINDOW: usize = 0x10_0000;

pub(crate) fn smmu_read(off: usize) -> u32 {
    assert!(off < APPS_SMMU_WINDOW);
    // SAFETY: APPS_SMMU_BASE + off (< 1 MiB) is inside the apps SMMU
    // register window, in the default Device-nGnRE map below 10 GiB; aligned
    // 32-bit read access, no side effects on SMMU configuration registers.
    unsafe { crate::mmio::read32(APPS_SMMU_BASE + off) }
}

fn smmu_write(off: usize, value: u32) {
    assert!(off < APPS_SMMU_WINDOW);
    // SAFETY: as `smmu_read`; callers write only a free SMR, its S2CR, and
    // an unreferenced context bank's CBAR/CBA2R/SCTLR (`smmu_usb_bypass`).
    unsafe { crate::mmio::write32(APPS_SMMU_BASE + off, value) }
    core::sync::atomic::fence(Ordering::SeqCst);
}

/// `bmllm.smmu=usb-bypass`: give the USB stream (SID 0) an identity path.
///
/// The apps SMMU faults unmatched streams (sCR0.USFCFG=1), and on Qualcomm
/// parts the firmware is documented (mainline arm-smmu-qcom bypass quirk;
/// facts only) to turn S2CR type=bypass into fault. So use the same idea:
/// an unused stage-1 context bank (CBAR type 1 = S1 translate, S2 bypass)
/// with SCTLR.M=0 (translation disabled = identity), and a free SMR
/// matching SID 0 exactly whose S2CR (type translate) points at it.
pub fn smmu_usb_bypass() -> bool {
    let idr0 = smmu_read(0x20);
    let idr1 = smmu_read(0x24);
    let num_smrg = (idr0 & 0xff) as usize;
    let page_shift = if idr1 & (1 << 31) != 0 { 16 } else { 12 };
    let numpage = 1usize << (((idr1 >> 28) & 7) + 1);
    let num_cb = (idr1 & 0xff) as usize;
    let cb_base = numpage << page_shift; // context banks start at half the size
    let gr1 = 1usize << page_shift;
    if cb_base * 2 > APPS_SMMU_WINDOW || num_cb == 0 || num_smrg == 0 {
        crate::uart::print(format_args!(
            "BMLLM: smmu usb-bypass: unsupported geometry IDR1=0x{:08x} (skipped)\n",
            idr1
        ));
        return false;
    }
    // Context banks referenced by any valid SMR's S2CR, and a free SMR.
    let mut used = [false; 256];
    let mut free_smr = None;
    for i in 0..num_smrg.min(128) {
        let smr = smmu_read(0x800 + 4 * i);
        if smr & (1 << 31) == 0 {
            if free_smr.is_none() {
                free_smr = Some(i);
            }
            continue;
        }
        let s2cr = smmu_read(0xc00 + 4 * i);
        if (s2cr >> 16) & 3 == 0 {
            used[(s2cr & 0xff) as usize] = true;
        }
    }
    // Highest-numbered context bank that no SMR references and whose SCTLR
    // shows it disabled (M=0), so we never repurpose a live context.
    let mut free_cb = None;
    for cb in (0..num_cb.min(256)).rev() {
        if !used[cb] && smmu_read(cb_base + (cb << page_shift)) & 1 == 0 {
            free_cb = Some(cb);
            break;
        }
    }
    let (Some(smr_idx), Some(cb)) = (free_smr, free_cb) else {
        crate::uart::print(format_args!(
            "BMLLM: smmu usb-bypass: no free SMR/context bank (skipped)\n"
        ));
        return false;
    };
    step(format_args!(
        "B1 smmu usb-bypass: SMR[{}] SID 0x{:x} -> CB{} (S1, M=0) numcb={} page=0x{:x}",
        smr_idx,
        USB_SID,
        cb,
        num_cb,
        1usize << page_shift
    ));
    let cb_off = cb_base + (cb << page_shift);
    smmu_write(cb_off, 0); // SCTLR: M=0, no faults reported
    smmu_write(gr1 + 0x800 + 4 * cb, 1); // CBA2R: VA64
    smmu_write(gr1 + 4 * cb, 1 << 16); // CBAR: type 1 (S1 translate, S2 bypass)
    smmu_write(0xc00 + 4 * smr_idx, cb as u32); // S2CR: type 0 (translate), CBNDX
    smmu_write(0x800 + 4 * smr_idx, (1 << 31) | USB_SID); // SMR: valid, mask 0
    step(format_args!(
        "B2 smmu readback SMR=0x{:08x} S2CR=0x{:08x} CBAR=0x{:08x} SCTLR=0x{:08x} sGFSR=0x{:08x}",
        smmu_read(0x800 + 4 * smr_idx),
        smmu_read(0xc00 + 4 * smr_idx),
        smmu_read(gr1 + 4 * cb),
        smmu_read(cb_off),
        smmu_read(0x48)
    ));
    true
}

/// Read-only dump of the apps SMMU state relevant to USB DMA (`bmllm.smmu=dump`).
pub fn smmu_dump() {
    step(format_args!("S1 reading apps SMMU @0x{:x}", APPS_SMMU_BASE));
    let scr0 = smmu_read(0x0);
    let idr0 = smmu_read(0x20);
    let sgfsr = smmu_read(0x48);
    let sgfsynr0 = smmu_read(0x50);
    let num_smrg = (idr0 & 0xff) as usize;
    crate::uart::print(format_args!(
        "BMLLM: smmu sCR0=0x{:08x} (CLIENTPD={} USFCFG={}) IDR0=0x{:08x} NUMSMRG={} sGFSR=0x{:08x} sGFSYNR0=0x{:08x}\n",
        scr0,
        scr0 & 1,
        (scr0 >> 10) & 1,
        idr0,
        num_smrg,
        sgfsr,
        sgfsynr0
    ));
    let mut valid = 0usize;
    let mut shown = 0usize;
    for i in 0..num_smrg.min(128) {
        let smr = smmu_read(0x800 + 4 * i);
        if smr & (1 << 31) == 0 {
            continue;
        }
        valid += 1;
        let id = smr & 0x7fff;
        let mask = (smr >> 16) & 0x7fff;
        if (id & !mask) == (USB_SID & !mask) && shown < 6 {
            shown += 1;
            let s2cr = smmu_read(0xc00 + 4 * i);
            crate::uart::print(format_args!(
                "BMLLM: smmu SMR[{}]=0x{:08x} (id=0x{:x} mask=0x{:x}) matches USB SID 0x{:x}; S2CR=0x{:08x} type={} cb={}\n",
                i, smr, id, mask, USB_SID, s2cr, (s2cr >> 16) & 3, s2cr & 0xff
            ));
        }
    }
    step(format_args!(
        "S2 smmu valid SMRs={} matching USB SID={}",
        valid, shown
    ));
}

/// Raw (event-ring bytes pending, DSTS) without consuming events; `None`
/// when inactive or the driver lock is busy.
pub fn peek() -> Option<(u32, u32)> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    with_driver_try(|driver| driver.peek())
}

/// True when bootargs request `bmllm.usb=acm` (default OFF).
pub fn requested(bootargs: Option<&str>) -> bool {
    match bootargs {
        Some(args) => args.split_whitespace().any(|tok| tok == "bmllm.usb=acm"),
        None => false,
    }
}

/// True when bootargs request `bmllm.net=usb` (default OFF).
pub fn net_requested(bootargs: Option<&str>) -> bool {
    bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.net=usb"))
}

/// `bmllm.msc=`: whether the device is also a disk, and whether the computer
/// may write to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Msc {
    Off,
    Ram,
    ReadOnly,
}

pub fn msc_mode(bootargs: Option<&str>) -> Msc {
    let mut mode = Msc::Off;
    for token in bootargs.unwrap_or("").split_whitespace() {
        match token {
            "bmllm.msc=off" => mode = Msc::Off,
            "bmllm.msc=ram" => mode = Msc::Ram,
            "bmllm.msc=readonly" => mode = Msc::ReadOnly,
            _ => {}
        }
    }
    mode
}

/// The DMA pool to reserve out of the heap (Normal-NC): event buffer, TRBs and
/// endpoint buffers, and the disk's when its interface is asked for.
pub fn dma_pool_size(bootargs: Option<&str>) -> u64 {
    if msc_mode(bootargs) == Msc::Off {
        dwc3::DMA_USED_BYTES as u64
    } else {
        dwc3::DMA_DISK_BYTES as u64
    }
}

/// Whether the device has the disk interface: it was asked for and the
/// controller has room for it.
pub fn has_disk() -> bool {
    is_active() && with_driver_locked(|d| d.has_disk()).unwrap_or(false)
}

/// Puts a medium into the empty drive. It is dropped here, outside the driver's
/// lock, if there is no drive or it is not empty. The driver calls the medium
/// while polling, also from the timer interrupt: it must not allocate, free,
/// lock or wait. Not for interrupt context itself.
pub fn disk_attach(medium: Box<dyn BlockDevice + Send>) {
    let mut medium = Some(medium);
    if is_active() {
        with_driver_locked(|d| d.disk_attach(&mut medium));
    }
    drop(medium);
}

/// Takes the medium back; `None` if there is none, and in the middle of a
/// command unless `force`. With the cable out nothing ends a command that was
/// cut off, so a person must be able to force it; what the computer had not yet
/// written is lost, and the volume must be checked. The caller owns the box and
/// drops it, outside the driver's lock.
pub fn disk_detach(force: bool) -> Option<Box<dyn BlockDevice + Send>> {
    if !is_active() {
        return None;
    }
    with_driver_locked(|d| d.disk_detach(force)).flatten()
}

/// Leaves the bus at once, as if the cable was pulled, and is back after `ms`:
/// the computer then forgets all it knew of the disk. Serial and network break
/// off too.
pub fn reconnect(ms: u32) {
    if is_active() {
        with_driver_locked(|d| d.detach(ms));
    }
}

/// What the computer did with the disk since the last call.
pub fn disk_events() -> Events {
    if !is_active() {
        return Events::default();
    }
    with_driver_locked(|d| d.disk_events()).unwrap_or_default()
}

/// The host has the network open.
pub fn net_up() -> bool {
    is_active() && with_driver_locked(|d| d.net().is_some()).unwrap_or(false)
}

/// Take the oldest frame from the host, after a look for new ones.
pub fn net_receive<R>(take: impl FnOnce(&[u8]) -> R) -> Option<R> {
    if !is_active() {
        return None;
    }
    with_driver_locked(|d| {
        d.poll();
        d.net()?.rx.pop_with(take)
    })
    .flatten()
}

/// Whether [`net_send`] has room for a frame.
pub fn net_room() -> bool {
    is_active() && with_driver_locked(|d| d.net().is_some_and(|n| !n.tx.is_full())).unwrap_or(false)
}

/// Queue a frame of `len` bytes that `fill` writes. False: it was dropped.
pub fn net_send(len: usize, fill: impl FnOnce(&mut [u8])) -> bool {
    is_active()
        && with_driver_locked(|d| {
            let sent = d.net().is_some_and(|n| n.tx.push_with(len, fill));
            d.poll();
            sent
        })
        .unwrap_or(false)
}

/// True after `init` succeeded and the driver is being polled.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Initialise the DWC3 device-mode CDC-ACM driver. Must be called once after
/// the alioth stage-2 MMU and screen console are up; `dma_base..+dma_size`
/// must be the reserved Normal-NC DMA pool excluded from the heap. Prints the
/// handoff register dump before touching the controller.
/// `network`: be a network card too. `msc`: be a disk too.
pub fn init(dma_base: u64, dma_size: u64, network: bool, msc: Msc) -> Result<(), UsbError> {
    if dma_base == 0 || dma_size < dwc3::DMA_USED_BYTES as u64 || !dma_base.is_multiple_of(0x1000) {
        return Err(UsbError::InvalidDmaPool);
    }
    // SAFETY: boot-time single-threaded init, called once (documented above);
    // LOG_BUFFER is not used anywhere else.
    let buffer: &'static mut [u8] = unsafe { &mut *core::ptr::addr_of_mut!(LOG_BUFFER) };
    // Differs from one start to the next: the counter runs since power-on.
    let boot = crate::timer::counter_value() as u32;
    let log = usb_acm::link::OutLog::new(buffer, boot);
    let net = network.then(|| {
        // SAFETY: as for LOG_BUFFER: taken once, here, and used nowhere else.
        let (rx, tx) = unsafe {
            (
                &mut *core::ptr::addr_of_mut!(NET_RX),
                &mut *core::ptr::addr_of_mut!(NET_TX),
            )
        };
        Net::new(
            FrameQueue::new(&mut rx.0, &mut rx.1),
            FrameQueue::new(&mut tx.0, &mut tx.1),
        )
    });
    let disk = (msc != Msc::Off).then(|| {
        Disk::new(Bot::new(Config {
            max_transfer: dwc3::DISK_BUFFER,
            read_only: msc == Msc::ReadOnly,
            vendor: *b"BMLLM   ",
            product: *b"Shared files    ",
            revision: *b"0001",
            serial: usb_acm::Descriptors::test_device().serial,
        }))
    });
    let driver = Dwc3::init(
        DWC3_BASE as usize,
        dma_base as usize,
        dma_size as usize,
        log,
        net,
        disk,
    )?;
    // Not fatal yet: this waits until it has the lock.
    let _ = lock();
    // SAFETY: boot-time single-threaded init; LOCK held; no other references
    // to DRIVER exist and ACTIVE is still false.
    unsafe {
        *core::ptr::addr_of_mut!(DRIVER) = Some(driver);
    }
    unlock();
    ACTIVE.store(true, Ordering::Release);
    Ok(())
}

static WAIT_TICKS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// `(time writes waited for the host in microseconds since the last call,
/// repairs of stuck output, text lost to the host in bytes)`.
pub fn take_link_state() -> (u64, u32, u64) {
    let us = WAIT_TICKS
        .swap(0, Ordering::Relaxed)
        .saturating_mul(1_000_000)
        / crate::board::TIMER_FREQ_HZ;
    let (repairs, lost) =
        with_driver_locked(|driver| (driver.repairs(), driver.stats().2)).unwrap_or((0, 0));
    (us, repairs, lost)
}

/// Mirror console output into the ACM TX ring and poll the controller. While
/// the host is configured, a write that does not fit waits (bounded) for the
/// host to drain the ring; otherwise oldest bytes are dropped. Safe no-op
/// before `init`.
pub fn write_str(s: &str) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(ticks) = with_driver_locked(|driver| driver.write_console(s.as_bytes())) {
        WAIT_TICKS.fetch_add(ticks, Ordering::Relaxed);
    }
}

/// Wait until the host has taken everything written so far, at most `ticks` of
/// the system counter. The host takes nothing before it opens the port.
pub fn flush(ticks: u64) -> bool {
    let now = || {
        let count: u64;
        // SAFETY: a readable timer register without side effects.
        unsafe { core::arch::asm!("isb", "mrs {}, cntvct_el0", out(reg) count, options(nostack)) };
        count
    };
    let start = now();
    while ACTIVE.load(Ordering::Acquire) {
        let pending = with_driver_locked(|driver| {
            driver.poll();
            driver.tx_pending()
        });
        if pending == Some(0) {
            return true;
        }
        if now() - start > ticks {
            break;
        }
        core::hint::spin_loop();
    }
    false
}

/// Best-effort, non-blocking mirror for IRQ-context messages: uses the
/// try-lock path and never waits for ring space, so an interrupted console
/// writer holding LOCK cannot deadlock the interrupt. Drops the message when
/// the driver is inactive or busy.
pub fn try_write_str(s: &str) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let _ = with_driver_try(|driver| {
        for chunk in s.as_bytes().chunks(1024) {
            driver.tx_push(chunk);
            driver.poll();
        }
    });
}

/// Poll the controller (try-lock; safe from the timer interrupt and from the
/// console write path).
pub fn poll() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let _ = with_driver_try(|driver| driver.poll());
}

/// As [`read_byte`] for the timer interrupt: never waits, prints nothing.
pub(crate) fn try_read_byte() -> Option<u8> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    with_driver_try(|driver| {
        driver.poll();
        driver.rx_pop()
    })?
}

/// Pop one received CDC-ACM byte, polling pending USB events first. Non-
/// blocking; returns `None` when disabled or no byte is pending.
pub fn read_byte() -> Option<u8> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    let (byte, care) = with_driver_locked(|driver| {
        driver.poll();
        let care = driver.care();
        (driver.rx_pop(), care)
    })?;
    if let Some(care) = care {
        if care.link {
            crate::uart::print(format_args!(
                "BMLLM: usb-acm link back={} repairs={} fault={:?}\n",
                care.back, care.repairs, care.fault
            ));
        }
        if let Some(packet) = care.configured {
            crate::uart::print(format_args!(
                "BMLLM: usb configured by the host: {}-speed, bulk packet {packet}\n",
                if packet == 512 { "high" } else { "full" }
            ));
        }
    }
    byte
}

/// From now on [`read`] gets what the host writes, up to `room` at a time.
/// Again: nothing changes.
pub fn open_inbox(room: usize) {
    if with_driver_locked(|driver| driver.has_inbox()) == Some(false) {
        let memory = alloc::vec![0; room].leak();
        with_driver_locked(|driver| driver.open_inbox(memory));
    }
}

/// Bytes for the inbox that arrived so far.
pub fn read(out: &mut [u8]) -> usize {
    if !ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    with_driver_locked(|driver| {
        driver.poll();
        driver.take(out)
    })
    .unwrap_or(0)
}

/// Writes bytes as fast as the host takes them. 0x1E is not for programs.
pub fn write_bytes(bytes: &[u8]) {
    if ACTIVE.load(Ordering::Acquire) {
        with_driver_locked(|driver| driver.write_console(bytes));
    }
}

/// True once the host has issued SET_CONFIGURATION(1).
pub fn is_configured() -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    with_driver_locked(|driver| driver.is_configured()).unwrap_or(false)
}

/// First hardware/protocol failure seen during polling, if any.
pub fn fault() -> Option<UsbError> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    with_driver_locked(|driver| driver.fault()).flatten()
}

/// Driver counters `(events_processed, event_errors, tx_dropped, rx_overflow,
/// last_event_raw)` for diagnostics.
pub fn stats() -> Option<(u64, u64, u64, u64, u32)> {
    if !ACTIVE.load(Ordering::Acquire) {
        return None;
    }
    with_driver_locked(|driver| driver.stats())
}

/// Bytes waiting in the USB RX ring (diagnostics).
pub fn rx_pending() -> usize {
    if !ACTIVE.load(Ordering::Acquire) {
        return 0;
    }
    with_driver_locked(|driver| driver.rx_pending()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disk_is_asked_for_by_name_and_only_then_takes_memory() {
        assert_eq!(msc_mode(None), Msc::Off);
        assert_eq!(msc_mode(Some("bmllm.msc=ramdisk")), Msc::Off);
        assert_eq!(msc_mode(Some("a bmllm.msc=ram b")), Msc::Ram);
        assert_eq!(msc_mode(Some("bmllm.msc=readonly")), Msc::ReadOnly);
        assert_eq!(msc_mode(Some("bmllm.msc=ram bmllm.msc=off")), Msc::Off);
        assert_eq!(dma_pool_size(Some("bmllm.net=usb")), 0x8000);
        assert_eq!(dma_pool_size(Some("bmllm.msc=ram")), 0x28000);
    }
}
