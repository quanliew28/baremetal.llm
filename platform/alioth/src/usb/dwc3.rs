//! Polled DWC3 device-mode driver for alioth (`dwc3@a600000`), CDC-ACM.
//!
//! All MMIO in the USB path is confined to this module. The stage-2 alioth
//! MMU maps `0xa600000..+0x100000` Device-nGnRE and the DMA pool Normal-NC
//! before [`Dwc3::init`] is called; the fixed register reads/writes and DMA
//! accesses are therefore plain volatile accesses with memory barriers.
//!
//! Hardware assumptions (unverified on the phone, see
//! `docs/hardware/usb-dwc3.md`):
//! * ABL left the wrapper clocks, GDSC, HS PHY and regulators on; we never
//!   program GCC/GDSC/PMIC/PHY/SMMU registers, only the DWC3 core itself.
//! * ABL's DWC3 clock/quirk state is reusable after a DWC3 core soft reset
//!   (`DCTL.CSFTRST`) and device-mode re-initialisation.
//! * No `dma-coherent`: the DMA pool is Normal-NC, accessed with volatile
//!   loads/stores and `dmb ish` (Rust `fence`) around device hand-offs.

extern crate alloc;

use alloc::boxed::Box;
use core::sync::atomic::{fence, Ordering};

use crate::failsafe::{note, served};
use block_device::BlockDevice;
use flight_recorder::{Kind, Service, RECORDER};
use usb_acm::ether::{link_notice, FrameQueue, SLOT};
use usb_acm::gate::TxGate;
use usb_acm::link::{LinkCommand, LinkFilter, OutLog, Received, Recovery, Repair, CANCEL_LINE};
use usb_acm::msc::{Action, Bot, Events};
use usb_acm::{
    ByteRing, ControlPipe, Descriptors, DeviceEventKind, EndpointEventKind, Event, Inbox, Next,
    SetupOutcome, Trb, TrbType, EP_STATUS_BUS_ERROR, EP_STATUS_CONTROL_DATA,
    EP_STATUS_CONTROL_STATUS, MAX_REPLY, TRB_STATUS_SETUP_PENDING,
};

/// DWC3 core MMIO window size (`dwc3@a600000`, reg 0xd93c; wrapper 0x100000).
pub const CORE_MMIO_SIZE: usize = 0x10_0000;

/// DMA pool used bytes: 4 KiB event buffer + 64 B TRBs + 6 x 4 KiB buffers.
pub const DMA_USED_BYTES: usize = 32 * 1024;
/// The disk's buffer in each direction, and its longest transfer.
pub const DISK_BUFFER: usize = 64 * 1024;
const DISK_OUT_AT: usize = DMA_USED_BYTES;
const DISK_IN_AT: usize = DISK_OUT_AT + DISK_BUFFER;
/// The pool of a device with a disk.
pub const DMA_DISK_BYTES: usize = DISK_IN_AT + DISK_BUFFER;
const EVENT_BUF_OFFSET: usize = 0;
const EVENT_BUF_SIZE: usize = 4096;
const TRB_OFFSET: usize = 4096;
const TRB_STRIDE: usize = 64;
const BUFFER_OFFSET: usize = 8192;
const EP_BUFFER_SIZE: usize = 4096;
const EP_COUNT: usize = 12;
/// Endpoints of the serial port alone, and with the network.
const EP_COUNT_ACM: usize = 6;
const EP_COUNT_NET: usize = 10;

const EP0_OUT: usize = 0;
const EP0_IN: usize = 1;
const EP_NOTIFY: usize = 3;
const EP_BULK_OUT: usize = 4;
const EP_BULK_IN: usize = 5;
const EP_NET_OUT: usize = 6;
const EP_NET_IN: usize = 7;
const EP_NET_NOTIFY: usize = 9;
const EP_DISK_OUT: usize = 10;
const EP_DISK_IN: usize = 11;
/// Endpoint-enable bits (`DALEPENA`).
const ENABLE_CONTROL: u32 = 0x3;
const ENABLE_ACM: u32 = 0x3b;
const ENABLE_NET_NOTIFY: u32 = 1 << EP_NET_NOTIFY;
const ENABLE_NET_DATA: u32 = 1 << EP_NET_OUT | 1 << EP_NET_IN;
const ENABLE_DISK: u32 = 1 << EP_DISK_OUT | 1 << EP_DISK_IN;
/// TX FIFOs in use with every function: one for each IN endpoint number.
const TX_FIFOS: usize = (EP_DISK_IN >> 1) + 1;
/// The MAC address the host takes; the phone's own ends in 02. Locally
/// administered, and the same on every phone: the link has two ends.
const HOST_MAC: &str = "02424D4C4C01";

/// Printed text kept for a host that was away.
pub const LOG_BYTES: usize = 256 * 1024;
/// Between two looks at the state of the link.
const CARE_US: u64 = 10_000;
/// `STARTTRANSFER` failures in a row before the controller is set up again.
const MAX_START_ERRORS: u8 = 3;
const RX_RING_BYTES: usize = 2048;
/// One short packet per bulk IN transfer (maxpacket 512 at HS) avoids needing
/// zero-length-packet termination on the CDC-ACM IN endpoint.
const BULK_IN_CHUNK: usize = 511;
const EVENT_BUDGET: usize = 64;
/// The longest a write waits for a configured host to make room before the
/// ring falls back to drop-oldest. A time, not a number of polls: a poll can
/// take 100 ms when the controller stops answering. After one such wait failed, writes no
/// longer wait until the host reads again (`TxGate`): a page of log lines
/// would otherwise hold up the touch interface for seconds.
const TX_WAIT_US: u64 = 300_000;

// ----------------------------------------------------------- DWC3 registers
const GCTL: u32 = 0xc110;
const GSNPSID: u32 = 0xc120;
const GHWPARAMS0: u32 = 0xc140;
const GHWPARAMS1: u32 = 0xc144;
const GHWPARAMS3: u32 = 0xc14c;
const GUSB2PHYCFG0: u32 = 0xc200;
const GTXFIFOSIZ0: u32 = 0xc300;
const GRXFIFOSIZ0: u32 = 0xc380;
const GEVNTADRLO0: u32 = 0xc400;
const GEVNTADRHI0: u32 = 0xc404;
const GEVNTSIZ0: u32 = 0xc408;
const GEVNTCOUNT0: u32 = 0xc40c;

const DCFG: u32 = 0xc700;
const DCTL: u32 = 0xc704;
const DEVTEN: u32 = 0xc708;
const DSTS: u32 = 0xc70c;
const DALEPENA: u32 = 0xc720;

const fn gevntsiz(n: u32) -> u32 {
    0xc408 + n * 0x10
}
const fn gevntcount(n: u32) -> u32 {
    0xc40c + n * 0x10
}
const fn gevntadrlo(n: u32) -> u32 {
    0xc400 + n * 0x10
}
const fn gevntadrhi(n: u32) -> u32 {
    0xc404 + n * 0x10
}
const fn depcmdp0(ep: u32) -> u32 {
    0xc808 + ep * 0x10
}
const fn depcmdp1(ep: u32) -> u32 {
    0xc804 + ep * 0x10
}
const fn depcmdp2(ep: u32) -> u32 {
    0xc800 + ep * 0x10
}
const fn depcmd(ep: u32) -> u32 {
    0xc80c + ep * 0x10
}

// GCTL
const GCTL_PRTCAPDIR_MASK: u32 = 3 << 12;
const GCTL_PRTCAPDIR_DEVICE: u32 = 2 << 12;
const GCTL_GBLHIBERNATIONEN: u32 = 1 << 1;
// GEVNTSIZ / GEVNTCOUNT
const GEVNTSIZ_INTMASK: u32 = 1 << 31;
const GEVNTCOUNT_MASK: u32 = 0xfffc;
// DCTL
const DCTL_RUN_STOP: u32 = 1 << 31;
const DCTL_CSFTRST: u32 = 1 << 30;
// DCFG
const DCFG_SPEED_MASK: u32 = 7;
const DCFG_DEVADDR_MASK: u32 = 0x7f << 3;
const DCFG_LPM_CAP: u32 = 1 << 22;
const DCFG_HIGHSPEED: u32 = 0;
// DEVTEN
const DEVTEN_DISCONNECT: u32 = 1 << 0;
const DEVTEN_USBRST: u32 = 1 << 1;
const DEVTEN_CONNECTDONE: u32 = 1 << 2;
const DEVTEN_ERRTICERR: u32 = 1 << 9;
const DEVTEN_EVNTOVERFLOW: u32 = 1 << 11;
// DSTS
const DSTS_DEVCTRLHLT: u32 = 1 << 22;
const DSTS_CONNECTSPD_MASK: u32 = 7;
/// Link state; 3 is a bus without traffic: suspended, or no cable.
const DSTS_LINK_SHIFT: u32 = 18;
const DSTS_LINK_IDLE_BUS: u32 = 3;
// Qualcomm QSCRATCH wrapper (offsets/bits as documented by the mainline
// dwc3-qcom binding/driver; facts only, see docs/provenance.md). In device
// mode the core only connects (D+ pull-up) once VBUS/session valid is
// signalled; with no PMIC/extcon driver we assert the software override.
const QSCRATCH_OFFSET: usize = 0xf_8800;
const QSCRATCH_SIZE: usize = 0x400;
const QSCRATCH_HS_PHY_CTRL: u32 = 0x10;
const HS_UTMI_OTG_VBUS_VALID: u32 = 1 << 20;
const HS_SW_SESSVLD_SEL: u32 = 1 << 28;
const QSCRATCH_SS_PHY_CTRL: u32 = 0x30;
const SS_LANE0_PWR_PRESENT: u32 = 1 << 24;

// GUSB2PHYCFG
const GUSB2PHYCFG_SUSPHY: u32 = 1 << 6;
const GUSB2PHYCFG_ENBLSLPM: u32 = 1 << 8;
// DEPCFG parameter 0/1
const fn depcfg_ep_type(n: u32) -> u32 {
    (n & 3) << 1
}
const fn depcfg_max_packet_size(n: u32) -> u32 {
    (n & 0x7ff) << 3
}
const fn depcfg_fifo_number(n: u32) -> u32 {
    (n & 0x1f) << 17
}
const DEPCFG_ACTION_MODIFY: u32 = 2 << 30;
const DEPCFG_XFER_COMPLETE_EN: u32 = 1 << 8;
const DEPCFG_XFER_NOT_READY_EN: u32 = 1 << 10;
const fn depcfg_binterval_m1(n: u32) -> u32 {
    (n & 0xff) << 16
}
const fn depcfg_ep_number(n: u32) -> u32 {
    (n & 0x1f) << 25
}
// DEPCMD
const DEPCMD_CMDACT: u32 = 1 << 10;
const DEPCMD_HIPRI_FORCERM: u32 = 1 << 11;
const DEPCMD_DEPSTARTCFG: u32 = 0x09;
const DEPCMD_ENDTRANSFER: u32 = 0x08;
const DEPCMD_STARTTRANSFER: u32 = 0x06;
const DEPCMD_CLEARSTALL: u32 = 0x05;
const DEPCMD_SETSTALL: u32 = 0x04;
const DEPCMD_SETTRANSFRESOURCE: u32 = 0x02;
const DEPCMD_SETEPCONFIG: u32 = 0x01;
const DEPCMD_PARAM_SHIFT: u32 = 16;
// Endpoint types
const TYPE_CONTROL: u32 = 0;
const TYPE_BULK: u32 = 2;
const TYPE_INTR: u32 = 3;

const COMMAND_TIMEOUT_US: u64 = 100_000;
const HALT_TIMEOUT_US: u64 = 100_000;
const RESET_TIMEOUT_US: u64 = 200_000;

fn now_ticks() -> u64 {
    crate::timer::counter_value()
}

fn ticks_for_us(us: u64) -> u64 {
    let freq = crate::board::TIMER_FREQ_HZ.max(1);
    us.saturating_mul(freq) / 1_000_000
}

fn spin_delay_us(us: u64) {
    let ticks = ticks_for_us(us).max(1);
    let start = now_ticks();
    while now_ticks().wrapping_sub(start) < ticks {
        core::hint::spin_loop();
    }
}

/// Where an endpoint's data lies in the pool. There are six small buffers: the
/// two unused by the serial port (there is no endpoint 2, and nothing is sent
/// on its notification endpoint) serve the network's data, and the end of the
/// control IN one its notices.
const fn buffer_offset(ep: usize) -> usize {
    match ep {
        EP_NET_OUT => BUFFER_OFFSET + 2 * EP_BUFFER_SIZE,
        EP_NET_IN => BUFFER_OFFSET + EP_NOTIFY * EP_BUFFER_SIZE,
        EP_NET_NOTIFY => BUFFER_OFFSET + EP0_IN * EP_BUFFER_SIZE + EP_BUFFER_SIZE / 2,
        EP_DISK_OUT => DISK_OUT_AT,
        EP_DISK_IN => DISK_IN_AT,
        _ => BUFFER_OFFSET + ep * EP_BUFFER_SIZE,
    }
}

/// Every part of the pool as `(offset, length)`, the disk's last.
const REGIONS: [(usize, usize); 11] = [
    (EVENT_BUF_OFFSET, EVENT_BUF_SIZE),
    (TRB_OFFSET, EP_COUNT * TRB_STRIDE),
    (buffer_offset(EP0_OUT), EP_BUFFER_SIZE),
    (buffer_offset(EP0_IN), EP_BUFFER_SIZE / 2),
    (buffer_offset(EP_NET_NOTIFY), EP_BUFFER_SIZE / 2),
    (buffer_offset(EP_NET_OUT), EP_BUFFER_SIZE),
    (buffer_offset(EP_NET_IN), EP_BUFFER_SIZE),
    (buffer_offset(EP_BULK_OUT), EP_BUFFER_SIZE),
    (buffer_offset(EP_BULK_IN), EP_BUFFER_SIZE),
    (buffer_offset(EP_DISK_OUT), DISK_BUFFER),
    (buffer_offset(EP_DISK_IN), DISK_BUFFER),
];

/// Whether the first `count` regions lie inside `size` bytes and apart.
const fn apart(count: usize, size: usize) -> bool {
    let mut i = 0;
    while i < count {
        let (at, len) = REGIONS[i];
        if at + len > size {
            return false;
        }
        let mut j = i + 1;
        while j < count {
            let (other, other_len) = REGIONS[j];
            if at < other + other_len && other < at + len {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

const _: () = assert!(apart(REGIONS.len() - 2, DMA_USED_BYTES));
const _: () = assert!(apart(REGIONS.len(), DMA_DISK_BYTES));
const _: () = assert!(MAX_REPLY <= EP_BUFFER_SIZE / 2 && SLOT <= EP_BUFFER_SIZE);

/// Why the hardware cannot carry the disk beside the other functions.
fn disk_shortage(
    hwparams0: u32,
    hwparams3: u32,
    fifo: &[u32; TX_FIFOS],
    pool: usize,
) -> Option<&'static str> {
    let endpoints = (hwparams3 >> 12) & 0x3f;
    let in_endpoints = (hwparams3 >> 18) & 0x1f;
    // GHWPARAMS0 has the width of a FIFO word in bits.
    let word = ((hwparams0 >> 8) & 0xff) / 8;
    let disk_fifo = (fifo[TX_FIFOS - 1] & 0x7fff) * word;
    if pool < DMA_DISK_BYTES {
        Some("the DMA pool is too small")
    } else if endpoints < EP_COUNT as u32 {
        Some("fewer than 12 endpoints")
    } else if in_endpoints < TX_FIFOS as u32 {
        Some("fewer than 6 TX FIFOs")
    } else if disk_fifo < 512 {
        Some("TX FIFO 5 is smaller than one packet")
    } else {
        None
    }
}

/// Init / command errors with a human-readable reason for the screen console.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsbError {
    InvalidDmaPool,
    InvalidId(u32),
    InvalidHwParams { hwparams1: u32, hwparams3: u32 },
    HaltTimeout,
    ResetTimeout,
    CommandTimeout { ep: u8, cmd: u8 },
    CommandStatus { ep: u8, cmd: u8, status: u8 },
    UnsupportedSpeed(u32),
}

impl core::fmt::Display for UsbError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::InvalidDmaPool => f.write_str("DMA pool invalid/too small"),
            Self::InvalidId(id) => write!(
                f,
                "DWC3 GSNPSID=0x{id:08x} (unsupported ID; clocks/PHY gated?)"
            ),
            Self::InvalidHwParams {
                hwparams1,
                hwparams3,
            } => write!(
                f,
                "DWC3 HWPARAMS unexpected (GHWPARAMS1=0x{hwparams1:08x} GHWPARAMS3=0x{hwparams3:08x})"
            ),
            Self::HaltTimeout => f.write_str("DWC3 did not halt (DSTS.DEVCTRLHLT timeout)"),
            Self::ResetTimeout => f.write_str("DWC3 core soft reset timeout (DCTL.CSFTRST)"),
            Self::CommandTimeout { ep, cmd } => {
                write!(f, "DWC3 EP{ep} command 0x{cmd:x} timeout")
            }
            Self::CommandStatus { ep, cmd, status } => {
                write!(f, "DWC3 EP{ep} command 0x{cmd:x} failed status={status}")
            }
            Self::UnsupportedSpeed(speed) => {
                write!(f, "DWC3 unsupported connect speed {speed} (high-speed only)")
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ep0Stage {
    Setup,
    InDataWait,
    InDataActive,
    StatusOutWait,
    StatusOutActive,
    OutDataWait,
    OutDataActive,
    StatusInWait,
    StatusInActive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpAction {
    Init,
    Reinit,
    Modify,
}

/// The network function's part of the state.
#[derive(Debug)]
pub struct Net {
    /// From the host, and to it.
    pub rx: FrameQueue<'static>,
    pub tx: FrameQueue<'static>,
    /// The host chose the setting with endpoints.
    on: bool,
    /// The host is to be told of the link.
    notice: bool,
    /// The frame under way fills its last packet: an empty one must follow.
    end_packet: bool,
}

impl Net {
    pub fn new(rx: FrameQueue<'static>, tx: FrameQueue<'static>) -> Self {
        Self {
            rx,
            tx,
            on: false,
            notice: false,
            end_packet: false,
        }
    }

    fn set(&mut self, on: bool) {
        self.on = on;
        self.notice = on;
        self.end_packet = false;
        self.rx.clear();
        self.tx.clear();
    }
}

/// The disk function's part of the state.
pub struct Disk {
    bot: Bot,
    medium: Option<Box<dyn BlockDevice + Send>>,
    /// The OUT and IN endpoints are stalled.
    halted: [bool; 2],
    /// Length of the transfer under way.
    armed: u32,
}

impl Disk {
    pub fn new(bot: Bot) -> Self {
        Self {
            bot,
            medium: None,
            halted: [false; 2],
            armed: 0,
        }
    }

    /// The host started over: no halt and no command is left.
    fn forget(&mut self) {
        self.halted = [false; 2];
        self.bot.bus_reset();
    }
}

impl core::fmt::Debug for Disk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Disk")
            .field("medium", &self.medium.is_some())
            .field("halted", &self.halted)
            .field("idle", &self.bot.between_commands())
            .finish_non_exhaustive()
    }
}

fn as_medium(medium: &mut Option<Box<dyn BlockDevice + Send>>) -> Option<&mut dyn BlockDevice> {
    match medium {
        Some(medium) => Some(&mut **medium),
        None => None,
    }
}

/// Polled DWC3 device-mode driver state.
#[derive(Debug)]
pub struct Dwc3 {
    base: usize,
    dma_base: usize,
    dma_size: usize,
    usb31: bool,
    packet_size: u16,
    configured: bool,
    control: ControlPipe,
    ep0_stage: Ep0Stage,
    control_three_stage: bool,
    control_in_len: u16,
    control_out_len: u16,
    ep_active: [bool; EP_COUNT],
    ep_resource: [u8; EP_COUNT],
    in_length: u32,
    event_offset: usize,
    events_processed: u64,
    event_errors: u64,
    last_event: u32,
    fault: Option<UsbError>,
    log: OutLog<'static>,
    filter: LinkFilter,
    recovery: Recovery,
    /// The host has the port open (DTR).
    port_open: bool,
    start_errors: u8,
    next_care: u64,
    /// Off the bus until this counter value.
    detached_until: Option<u64>,
    detach_wanted: Option<u32>,
    repairs: u32,
    tx_gate: TxGate,
    rx_ring: ByteRing<RX_RING_BYTES>,
    /// Where received bytes go instead, for a program that reads many.
    inbox: Option<Inbox<'static>>,
    tx_dropped: u64,
    rx_overflow: u64,
    net: Option<Net>,
    disk: Option<Disk>,
    /// The host has configured the device, and its speed is not yet printed.
    speed_news: bool,
}

/// News of [`Dwc3::care`].
#[derive(Clone, Copy, Debug)]
pub struct Care {
    /// Back on the bus after a detach.
    pub back: bool,
    pub repairs: u32,
    pub fault: Option<UsbError>,
    /// The host configured the device: the bulk packet size says how fast.
    pub configured: Option<u16>,
    /// Anything above but `configured` is news.
    pub link: bool,
}

impl Dwc3 {
    pub(crate) fn new(
        base: usize,
        dma_base: usize,
        dma_size: usize,
        log: OutLog<'static>,
        net: Option<Net>,
        disk: Option<Disk>,
    ) -> Self {
        Self {
            base,
            dma_base,
            dma_size,
            usb31: false,
            packet_size: 512,
            configured: false,
            control: ControlPipe::new(Self::layout(net.is_some(), disk.is_some())),
            ep0_stage: Ep0Stage::Setup,
            control_three_stage: false,
            control_in_len: 0,
            control_out_len: 0,
            ep_active: [false; EP_COUNT],
            ep_resource: [0; EP_COUNT],
            in_length: 0,
            event_offset: 0,
            events_processed: 0,
            event_errors: 0,
            last_event: 0,
            fault: None,
            log,
            filter: LinkFilter::new(),
            recovery: Recovery::new(),
            port_open: false,
            start_errors: 0,
            next_care: 0,
            detached_until: None,
            detach_wanted: None,
            repairs: 0,
            tx_gate: TxGate::new(),
            rx_ring: ByteRing::new(),
            inbox: None,
            tx_dropped: 0,
            rx_overflow: 0,
            net,
            disk,
            speed_news: false,
        }
    }

    fn layout(network: bool, disk: bool) -> Descriptors {
        let mut descriptors = Descriptors::test_device();
        if network {
            descriptors = descriptors.with_network(HOST_MAC);
        }
        if disk {
            descriptors = descriptors.with_storage();
        }
        descriptors
    }

    /// Prints what the hardware has for the layout, and drops the disk if that
    /// is not enough. Before the controller is first set up.
    fn check_resources(&mut self) {
        let hwparams0 = self.read32(GHWPARAMS0);
        let hwparams3 = self.read32(GHWPARAMS3);
        let mut fifo = [0u32; TX_FIFOS];
        for (n, size) in fifo.iter_mut().enumerate() {
            *size = self.read32(GTXFIFOSIZ0 + 4 * n as u32);
        }
        crate::uart::print(format_args!(
            "BMLLM: usb endpoints={} in={} fifo_word_bits={} GTXFIFOSIZ0..5={:08x?}\n",
            (hwparams3 >> 12) & 0x3f,
            (hwparams3 >> 18) & 0x1f,
            (hwparams0 >> 8) & 0xff,
            fifo
        ));
        if self.disk.is_none() {
            return;
        }
        if let Some(why) = disk_shortage(hwparams0, hwparams3, &fifo, self.dma_size) {
            crate::uart::print(format_args!("BMLLM: usb-msc: no disk interface: {why}\n"));
            self.disk = None;
            self.control = ControlPipe::new(Self::layout(self.net.is_some(), false));
        }
    }

    /// One of the disk's buffers.
    ///
    /// # Safety
    /// The pool holds `DMA_DISK_BYTES`, no transfer that uses this buffer is
    /// under way, and no other reference to the buffer is alive.
    unsafe fn disk_buffer<'a>(dma_base: usize, offset: usize) -> &'a mut [u8] {
        // SAFETY: inside the pool, which is mapped Normal-NC (unaligned access
        // is allowed) and is this driver's alone; the caller keeps the rest.
        unsafe { core::slice::from_raw_parts_mut((dma_base + offset) as *mut u8, DISK_BUFFER) }
    }

    // ------------------------------------------------------------ MMIO / DMA

    /// Reads a Qualcomm QSCRATCH wrapper register (`base + 0xf8800 + off`),
    /// inside the 1 MiB `ssusb@a600000` window mapped Device-nGnRE.
    fn qscratch_read(&self, off: u32) -> u32 {
        assert!(off as usize + 4 <= QSCRATCH_SIZE);
        #[cfg(test)]
        if self.base == 0 {
            return super::sim::read(QSCRATCH_OFFSET as u32 + off);
        }
        let ptr = (self.base + QSCRATCH_OFFSET + off as usize) as *const u32;
        // SAFETY: `base + QSCRATCH_OFFSET + off` lies inside the wrapper
        // window `[0xa600000, +0x100000)` mapped Device-nGnRE by the stage-2
        // MMU (`usb::DWC3_MMIO_SIZE`); 4-byte aligned register.
        unsafe { crate::mmio::read32(ptr as usize) }
    }

    fn qscratch_write(&self, off: u32, value: u32) {
        assert!(off as usize + 4 <= QSCRATCH_SIZE);
        #[cfg(test)]
        if self.base == 0 {
            return super::sim::write(QSCRATCH_OFFSET as u32 + off, value);
        }
        let ptr = (self.base + QSCRATCH_OFFSET + off as usize) as *mut u32;
        // SAFETY: as `qscratch_read`.
        unsafe { crate::mmio::write32(ptr as usize, value) }
    }

    fn read32(&self, off: u32) -> u32 {
        debug_assert!((off as usize) + 4 <= CORE_MMIO_SIZE);
        // No controller lies at address zero: it is the simulated one.
        #[cfg(test)]
        if self.base == 0 {
            return super::sim::read(off);
        }
        let ptr = (self.base + off as usize) as *const u32;
        // SAFETY: `base` is the alioth DWC3 core MMIO base (0xa600000),
        // mapped Device-nGnRE by the stage-2 alioth MMU, and every `off` is a
        // fixed 4-byte-aligned DWC3 register offset within the 1 MiB wrapper
        // window (`debug_assert` above).
        unsafe { core::ptr::read_volatile(ptr) }
    }

    fn write32(&self, off: u32, value: u32) {
        debug_assert!((off as usize) + 4 <= CORE_MMIO_SIZE);
        #[cfg(test)]
        if self.base == 0 {
            return super::sim::write(off, value);
        }
        let ptr = (self.base + off as usize) as *mut u32;
        // SAFETY: as `read32`; writes only documented DWC3 core registers at
        // fixed offsets inside the Device-nGnRE-mapped core window.
        unsafe { core::ptr::write_volatile(ptr, value) }
    }

    fn dma_read_bytes(&self, off: usize, out: &mut [u8]) {
        debug_assert!(off + out.len() <= DMA_USED_BYTES.min(self.dma_size));
        // Uncached: whole words where the buffer starts on one, as all do.
        let words = if off.is_multiple_of(8) {
            out.len() / 8
        } else {
            0
        };
        let (head, tail) = out.split_at_mut(words * 8);
        for (i, chunk) in head.chunks_exact_mut(8).enumerate() {
            let ptr = (self.dma_base + off + i * 8) as *const u64;
            // SAFETY: as below; the pool starts on a page and `off` is a
            // multiple of 8, so `ptr` is aligned.
            chunk.copy_from_slice(&unsafe { core::ptr::read_volatile(ptr) }.to_le_bytes());
        }
        for (i, slot) in tail.iter_mut().enumerate() {
            let ptr = (self.dma_base + off + words * 8 + i) as *const u8;
            // SAFETY: the DMA pool is the labelled Normal-NC heap exclusion
            // validated to be at least DMA_USED_BYTES in `init`; all callers
            // use fixed layout offsets (event buffer, TRB slots, per-EP
            // buffers) inside `DMA_USED_BYTES`, so `ptr` is valid and owned.
            *slot = unsafe { core::ptr::read_volatile(ptr) };
        }
    }

    fn dma_write_bytes(&self, off: usize, data: &[u8]) {
        debug_assert!(off + data.len() <= DMA_USED_BYTES.min(self.dma_size));
        let words = if off.is_multiple_of(8) {
            data.len() / 8
        } else {
            0
        };
        let (head, tail) = data.split_at(words * 8);
        for (i, chunk) in head.chunks_exact(8).enumerate() {
            let ptr = (self.dma_base + off + i * 8) as *mut u64;
            let mut word = [0u8; 8];
            word.copy_from_slice(chunk);
            // SAFETY: as below, and aligned as in `dma_read_bytes`.
            unsafe { core::ptr::write_volatile(ptr, u64::from_le_bytes(word)) };
        }
        for (i, &byte) in tail.iter().enumerate() {
            let ptr = (self.dma_base + off + words * 8 + i) as *mut u8;
            // SAFETY: as `dma_read_bytes`; offsets stay inside the Normal-NC
            // DMA pool and the region is exclusively owned by this driver.
            unsafe { core::ptr::write_volatile(ptr, byte) };
        }
    }

    fn zero_dma(&self) {
        let zeros = [0u8; 64];
        let mut off = 0usize;
        while off < DMA_USED_BYTES {
            self.dma_write_bytes(off, &zeros);
            off += zeros.len();
        }
        if self.disk.is_some() {
            for offset in [DISK_OUT_AT, DISK_IN_AT] {
                // SAFETY: the disk is kept only with a large enough pool, and
                // the controller is stopped.
                unsafe { Self::disk_buffer(self.dma_base, offset) }.fill(0);
            }
        }
        fence(Ordering::SeqCst);
    }

    fn trb_offset(ep: usize) -> usize {
        TRB_OFFSET + ep * TRB_STRIDE
    }

    // --------------------------------------------------------- diagnostics

    fn log_initial_registers(&self) {
        crate::uart::print(format_args!(
            "BMLLM: usb-acm DWC3 handoff GSNPSID=0x{:08x} GCTL=0x{:08x} DCFG=0x{:08x} DCTL=0x{:08x} DSTS=0x{:08x}\n",
            self.read32(GSNPSID),
            self.read32(GCTL),
            self.read32(DCFG),
            self.read32(DCTL),
            self.read32(DSTS),
        ));
        crate::uart::print(format_args!(
            "BMLLM: usb-acm DWC3 handoff GUSB2PHYCFG=0x{:08x} GHWPARAMS0=0x{:08x} GHWPARAMS1=0x{:08x} GHWPARAMS3=0x{:08x}\n",
            self.read32(GUSB2PHYCFG0),
            self.read32(GHWPARAMS0),
            self.read32(GHWPARAMS1),
            self.read32(GHWPARAMS3),
        ));
        crate::uart::print(format_args!(
            "BMLLM: usb-acm DWC3 handoff GTXFIFOSIZ0=0x{:08x} GRXFIFOSIZ0=0x{:08x} GEVNTCOUNT=0x{:08x} DALEPENA=0x{:08x}\n",
            self.read32(GTXFIFOSIZ0),
            self.read32(GRXFIFOSIZ0),
            self.read32(GEVNTCOUNT0),
            self.read32(DALEPENA),
        ));
    }

    // ---------------------------------------------------------- endpoint cmds

    fn ep_command(
        &mut self,
        ep: usize,
        cmd: u32,
        p0: u32,
        p1: u32,
        p2: u32,
    ) -> Result<u32, UsbError> {
        let ep_u32 = ep as u32;
        let phy = self.read32(GUSB2PHYCFG0);
        let suspend = GUSB2PHYCFG_SUSPHY | GUSB2PHYCFG_ENBLSLPM;
        if phy & suspend != 0 {
            self.write32(GUSB2PHYCFG0, phy & !suspend);
        }
        self.write32(depcmdp0(ep_u32), p0);
        self.write32(depcmdp1(ep_u32), p1);
        self.write32(depcmdp2(ep_u32), p2);
        fence(Ordering::SeqCst);
        self.write32(depcmd(ep_u32), cmd | DEPCMD_CMDACT);

        let cmd_type = cmd & 0xf;
        if self.usb31 && cmd_type == DEPCMD_ENDTRANSFER {
            // DWC_usb31 databook: do not poll CMDACT for ENDTRANSFER; wait
            // the documented no-IOC delay before reusing the endpoint.
            spin_delay_us(1000);
            if phy & suspend != 0 {
                self.write32(GUSB2PHYCFG0, phy);
            }
            return Ok(0);
        }

        let start = now_ticks();
        let timeout = ticks_for_us(COMMAND_TIMEOUT_US).max(1);
        let result = loop {
            let reg = self.read32(depcmd(ep_u32));
            if reg & DEPCMD_CMDACT == 0 {
                break reg;
            }
            if now_ticks().wrapping_sub(start) >= timeout {
                if phy & suspend != 0 {
                    self.write32(GUSB2PHYCFG0, phy);
                }
                note(Kind::UsbCommandFail, (ep as u32) << 8 | cmd_type);
                return Err(UsbError::CommandTimeout {
                    ep: ep as u8,
                    cmd: cmd_type as u8,
                });
            }
            core::hint::spin_loop();
        };
        if phy & suspend != 0 {
            self.write32(GUSB2PHYCFG0, phy);
        }
        let status = ((result >> 12) & 0xf) as u8;
        if status != 0 {
            note(Kind::UsbCommandFail, (ep as u32) << 8 | cmd_type);
            return Err(UsbError::CommandStatus {
                ep: ep as u8,
                cmd: cmd_type as u8,
                status,
            });
        }
        if cmd_type == DEPCMD_STARTTRANSFER {
            self.ep_resource[ep] = ((result >> 16) & 0x7f) as u8;
        }
        Ok(result)
    }

    fn configure_ep(
        &mut self,
        ep: usize,
        ep_type: u32,
        max_packet: u32,
        interval_m1: u32,
        action: EpAction,
    ) -> Result<(), UsbError> {
        let mut p0 = depcfg_ep_type(ep_type) | depcfg_max_packet_size(max_packet);
        if ep & 1 != 0 {
            p0 |= depcfg_fifo_number((ep >> 1) as u32);
        }
        if action == EpAction::Modify {
            p0 |= DEPCFG_ACTION_MODIFY;
        }
        let mut p1 =
            DEPCFG_XFER_COMPLETE_EN | DEPCFG_XFER_NOT_READY_EN | depcfg_ep_number(ep as u32);
        if interval_m1 != 0 {
            p1 |= depcfg_binterval_m1(interval_m1.min(13));
        }
        self.ep_command(ep, DEPCMD_SETEPCONFIG, p0, p1, 0)?;
        if action == EpAction::Init {
            self.ep_command(ep, DEPCMD_SETTRANSFRESOURCE, 1, 0, 0)?;
        }
        Ok(())
    }

    fn start_transfer(
        &mut self,
        ep: usize,
        buffer_off: usize,
        len: u32,
        trb_type: TrbType,
    ) -> Result<(), UsbError> {
        let trb_addr = self.dma_base as u64 + Self::trb_offset(ep) as u64;
        let buffer_addr = self.dma_base as u64 + buffer_off as u64;
        let trb = Trb::new(buffer_addr, len, trb_type);
        self.dma_write_bytes(Self::trb_offset(ep), &trb.encode());
        fence(Ordering::SeqCst);
        self.ep_command(
            ep,
            DEPCMD_STARTTRANSFER,
            (trb_addr >> 32) as u32,
            trb_addr as u32,
            0,
        )?;
        Ok(())
    }

    fn end_transfer(&mut self, ep: usize) -> Result<(), UsbError> {
        if !self.ep_active[ep] {
            return Ok(());
        }
        let resource = u32::from(self.ep_resource[ep]);
        let cmd = DEPCMD_ENDTRANSFER | DEPCMD_HIPRI_FORCERM | (resource << DEPCMD_PARAM_SHIFT);
        let ended = self.ep_command(ep, cmd, 0, 0, 0);
        // Also on failure: nothing would end it later, and nothing new starts
        // on an endpoint that counts as busy.
        self.ep_active[ep] = false;
        self.ep_resource[ep] = 0;
        ended.map(|_| ())
    }

    fn end_noncontrol(&mut self) -> Result<(), UsbError> {
        let mut result = Ok(());
        if self.ep_active[EP_BULK_IN] {
            self.log.undelivered();
        }
        for ep in EP_NOTIFY..EP_COUNT {
            result = result.and(self.end_transfer(ep));
        }
        self.in_length = 0;
        result
    }

    /// Ends a transfer under way; `pump` starts the next one, with what may not
    /// have reached the host.
    fn end_waiting(&mut self, ep: usize) {
        if ep >= EP_NOTIFY && self.ep_active[ep] {
            let _ = self.end_transfer(ep);
            self.ep_active[ep] = false;
            if ep == EP_BULK_IN {
                self.in_length = 0;
                self.log.undelivered();
            }
        }
    }

    /// The host closed the port, or is gone.
    fn port_closed(&mut self) {
        if core::mem::take(&mut self.port_open) {
            self.log.closed();
        } else {
            self.log.undelivered();
        }
        if self.filter.closed() {
            self.rx_ring.push_drop_newest(CANCEL_LINE);
        }
    }

    fn port_state(&mut self) {
        let open = self.configured && self.control.control_line().dtr;
        if self.port_open && !open {
            self.end_waiting(EP_BULK_IN);
            self.port_closed();
        }
        self.port_open = open;
    }

    fn arm_setup(&mut self) -> Result<(), UsbError> {
        if self.ep_active[EP0_OUT] {
            let _ = self.end_transfer(EP0_OUT);
        }
        self.start_transfer(EP0_OUT, buffer_offset(EP0_OUT), 8, TrbType::ControlSetup)?;
        self.ep_active[EP0_OUT] = true;
        self.ep0_stage = Ep0Stage::Setup;
        Ok(())
    }

    fn ep0_stall_restart(&mut self) {
        if let Err(err) = self.ep_command(EP0_OUT, DEPCMD_SETSTALL, 0, 0, 0) {
            if self.fault.is_none() {
                self.fault = Some(err);
            }
        }
        self.control.abort();
        if let Err(err) = self.arm_setup() {
            if self.fault.is_none() {
                self.fault = Some(err);
            }
        }
    }

    // -------------------------------------------------------------- events

    fn handle_bus_reset(&mut self) {
        self.configured = false;
        self.in_length = 0;
        let setup_armed = self.ep0_stage == Ep0Stage::Setup && self.ep_active[EP0_OUT];
        for ep in EP_NOTIFY..EP_COUNT {
            if self.ep_active[ep] {
                if let Err(err) = self.end_transfer(ep) {
                    if self.fault.is_none() {
                        self.fault = Some(err);
                    }
                }
                self.ep_active[ep] = false;
            }
        }
        if self.ep_active[EP0_IN] {
            let _ = self.end_transfer(EP0_IN);
            self.ep_active[EP0_IN] = false;
        }
        if !setup_armed && self.ep_active[EP0_OUT] {
            let _ = self.end_transfer(EP0_OUT);
            self.ep_active[EP0_OUT] = false;
        }
        self.ep_active[2] = false;
        if let Some(net) = &mut self.net {
            net.set(false);
        }
        self.disk_bus_reset();
        self.write32(DALEPENA, ENABLE_CONTROL);
        let dcfg = self.read32(DCFG) & !DCFG_DEVADDR_MASK;
        self.write32(DCFG, dcfg);
        self.rx_ring.clear();
        self.port_closed();
        self.ep0_stage = Ep0Stage::Setup;
        self.ep_active[EP0_OUT] = setup_armed;
    }

    fn handle_connect_done(&mut self) -> Result<(), UsbError> {
        let dsts = self.read32(DSTS);
        let speed = dsts & DSTS_CONNECTSPD_MASK;
        self.packet_size = match speed {
            0 => 512,
            1 | 2 => 64,
            other => return Err(UsbError::UnsupportedSpeed(other)),
        };
        self.configured = false;
        let pkt = u32::from(self.packet_size);
        self.configure_ep(EP0_OUT, TYPE_CONTROL, 64, 0, EpAction::Modify)?;
        self.configure_ep(EP0_IN, TYPE_CONTROL, 64, 0, EpAction::Modify)?;
        self.configure_ep(EP_NOTIFY, TYPE_INTR, 16, 9, EpAction::Modify)?;
        self.configure_ep(EP_BULK_OUT, TYPE_BULK, pkt, 0, EpAction::Modify)?;
        self.configure_ep(EP_BULK_IN, TYPE_BULK, pkt, 0, EpAction::Modify)?;
        self.configure_net(pkt, EpAction::Modify)?;
        self.configure_disk(pkt, EpAction::Modify)?;
        self.write32(DALEPENA, ENABLE_CONTROL);
        if !(self.ep0_stage == Ep0Stage::Setup && self.ep_active[EP0_OUT]) {
            self.arm_setup()?;
        } else {
            self.ep0_stage = Ep0Stage::Setup;
        }
        Ok(())
    }

    /// The network's endpoints, if this device has them.
    fn configure_net(&mut self, packet: u32, action: EpAction) -> Result<(), UsbError> {
        if self.net.is_some() {
            self.configure_ep(EP_NET_OUT, TYPE_BULK, packet, 0, action)?;
            self.configure_ep(EP_NET_IN, TYPE_BULK, packet, 0, action)?;
            self.configure_ep(EP_NET_NOTIFY, TYPE_INTR, 16, 8, action)?;
        }
        Ok(())
    }

    /// The host started or stopped the network.
    fn set_network(&mut self, on: bool) -> Result<(), UsbError> {
        for ep in [EP_NET_OUT, EP_NET_IN] {
            self.end_waiting(ep);
        }
        let Some(net) = &mut self.net else {
            return Ok(());
        };
        net.set(on);
        let enabled = self.read32(DALEPENA) & !ENABLE_NET_DATA;
        if on {
            let packet = u32::from(self.packet_size);
            self.configure_ep(EP_NET_OUT, TYPE_BULK, packet, 0, EpAction::Reinit)?;
            self.configure_ep(EP_NET_IN, TYPE_BULK, packet, 0, EpAction::Reinit)?;
        }
        self.write32(DALEPENA, enabled | if on { ENABLE_NET_DATA } else { 0 });
        Ok(())
    }

    // ---------------------------------------------------------------- disk

    fn configure_disk(&mut self, packet: u32, action: EpAction) -> Result<(), UsbError> {
        if self.disk.is_some() {
            self.configure_ep(EP_DISK_OUT, TYPE_BULK, packet, 0, action)?;
            self.configure_ep(EP_DISK_IN, TYPE_BULK, packet, 0, action)?;
        }
        Ok(())
    }

    /// Stalls what the transport asks for and is not stalled yet.
    fn disk_stall(&mut self, input: bool, output: bool) -> Result<(), UsbError> {
        for (wanted, ep) in [(output, EP_DISK_OUT), (input, EP_DISK_IN)] {
            let side = ep & 1;
            if !wanted || self.disk.as_ref().is_none_or(|d| d.halted[side]) {
                continue;
            }
            self.ep_command(ep, DEPCMD_SETSTALL, 0, 0, 0)?;
            if let Some(disk) = &mut self.disk {
                disk.halted[side] = true;
            }
            self.control.disk_halted(side == 1);
        }
        Ok(())
    }

    /// A transfer of the disk failed: the host is made to run its reset
    /// recovery, so that no data is taken twice or left out.
    fn disk_fault(&mut self, ep: usize) {
        self.ep_active[ep] = false;
        if let Some(disk) = &mut self.disk {
            disk.bot.reset();
        }
        if let Err(err) = self.disk_stall(ep == EP_DISK_IN, ep == EP_DISK_OUT) {
            self.fault.get_or_insert(err);
        }
    }

    fn disk_end(&mut self) {
        self.end_waiting(EP_DISK_OUT);
        self.end_waiting(EP_DISK_IN);
    }

    /// Bulk-Only Mass Storage Reset. Halts and data toggles stay (BOT 3.1).
    fn disk_reset(&mut self) {
        self.disk_end();
        if let Some(disk) = &mut self.disk {
            disk.bot.reset();
        }
    }

    /// Clears a halt, which also restarts the data toggle.
    fn disk_clear_halt(&mut self, ep: usize) {
        if self.ep_active[ep] {
            let mut bytes = [0u8; 16];
            self.dma_read_bytes(Self::trb_offset(ep), &mut bytes);
            // A transfer that completed meanwhile is counted, not repeated.
            if Trb::decode(&bytes).hwo() {
                self.end_waiting(ep);
            } else {
                self.handle_ep_xfer_complete(ep);
            }
        }
        if let Err(err) = self.ep_command(ep, DEPCMD_CLEARSTALL, 0, 0, 0) {
            self.fault.get_or_insert(err);
        }
        if let Some(disk) = &mut self.disk {
            disk.halted[ep & 1] = false;
            disk.bot.halt_cleared(ep == EP_DISK_IN);
        }
    }

    /// SET_INTERFACE: the transport starts over, with halts and data toggles
    /// cleared.
    fn disk_set_interface(&mut self) {
        self.disk_reset();
        if self.disk.is_some() {
            self.disk_clear_halt(EP_DISK_OUT);
            self.disk_clear_halt(EP_DISK_IN);
        }
    }

    /// Bus reset, disconnect or a new configuration.
    fn disk_bus_reset(&mut self) {
        self.disk_end();
        for ep in [EP_DISK_OUT, EP_DISK_IN] {
            if self.disk.as_ref().is_some_and(|d| d.halted[ep & 1]) {
                if let Err(err) = self.ep_command(ep, DEPCMD_CLEARSTALL, 0, 0, 0) {
                    self.fault.get_or_insert(err);
                }
            }
        }
        if let Some(disk) = &mut self.disk {
            disk.forget();
        }
    }

    /// Starts the transfer the transport asks for. Bulk-only is one transfer
    /// at a time, so this moves at most one buffer.
    fn pump_disk(&mut self) -> Result<(), UsbError> {
        if self.ep_active[EP_DISK_OUT] || self.ep_active[EP_DISK_IN] {
            return Ok(());
        }
        let packet = usize::from(self.packet_size);
        let dma_base = self.dma_base;
        let Some(disk) = &mut self.disk else {
            return Ok(());
        };
        // SAFETY: neither disk endpoint has a transfer under way, and the
        // slice ends with the call to `next`.
        let buffer = unsafe { Self::disk_buffer(dma_base, DISK_IN_AT) };
        let (ep, len) = match disk.bot.next(as_medium(&mut disk.medium), buffer) {
            // OUT transfers are whole packets; a short one ends them early.
            Action::Receive { len } if !disk.halted[0] => (
                EP_DISK_OUT,
                len.clamp(1, DISK_BUFFER).next_multiple_of(packet),
            ),
            Action::Send { len } if !disk.halted[1] => (EP_DISK_IN, len.min(DISK_BUFFER)),
            Action::Stall { input, output } => return self.disk_stall(input, output),
            _ => return Ok(()),
        };
        disk.armed = len as u32;
        fence(Ordering::SeqCst);
        // A failed start changes nothing: `next` gives the same again.
        self.start_transfer(ep, buffer_offset(ep), len as u32, TrbType::Normal)?;
        self.ep_active[ep] = true;
        Ok(())
    }

    fn disk_completed(&mut self, ep: usize, residual: u32, status: u8) {
        let dma_base = self.dma_base;
        let Some(disk) = &mut self.disk else {
            return;
        };
        if status != 0 || residual > disk.armed || (ep == EP_DISK_IN && residual != 0) {
            self.disk_fault(ep);
            return;
        }
        let len = (disk.armed - residual) as usize;
        let moved = len as u64;
        if ep == EP_DISK_OUT {
            RECORDER.usb_moved(moved, 0);
        } else {
            RECORDER.usb_moved(0, moved);
        }
        fence(Ordering::SeqCst);
        // SAFETY: the transfer is complete, and no other reference exists.
        let data = unsafe { &Self::disk_buffer(dma_base, buffer_offset(ep))[..len] };
        if ep == EP_DISK_OUT {
            disk.bot.received(as_medium(&mut disk.medium), data);
        } else {
            disk.bot.sent();
        }
    }

    /// Whether this device has the disk interface.
    pub fn has_disk(&self) -> bool {
        self.disk.is_some()
    }

    /// Takes the medium if the drive is there and empty; else it is left with
    /// the caller, to drop outside the driver's lock.
    pub fn disk_attach(&mut self, medium: &mut Option<Box<dyn BlockDevice + Send>>) {
        if let Some(disk) = self.disk.as_mut().filter(|d| d.medium.is_none()) {
            disk.medium = medium.take();
            disk.bot.medium_changed();
        }
    }

    /// The medium, unless a command is under way. `force` breaks that command
    /// off: the computer finds an empty drive after its own reset recovery.
    pub fn disk_detach(&mut self, force: bool) -> Option<Box<dyn BlockDevice + Send>> {
        if force {
            self.disk_reset();
        }
        self.disk
            .as_mut()
            .filter(|d| d.bot.between_commands())
            .and_then(|d| d.medium.take())
    }

    pub fn disk_events(&mut self) -> Events {
        self.disk
            .as_mut()
            .map(|d| d.bot.events())
            .unwrap_or_default()
    }

    // ------------------------------------------------------------- network

    /// Starts what the network can do now.
    fn pump_net(&mut self) -> Result<(), UsbError> {
        let Some(net) = &mut self.net else {
            return Ok(());
        };
        if !net.on {
            return Ok(());
        }
        let (notice, room) = (net.notice, !net.rx.is_full());
        let idle = |ep: usize, d: &Self| !d.ep_active[ep];
        if notice && idle(EP_NET_NOTIFY, self) {
            let bytes = link_notice(true);
            let at = buffer_offset(EP_NET_NOTIFY);
            self.dma_write_bytes(at, &bytes);
            fence(Ordering::SeqCst);
            self.start_transfer(EP_NET_NOTIFY, at, bytes.len() as u32, TrbType::Normal)?;
            self.ep_active[EP_NET_NOTIFY] = true;
            if let Some(net) = &mut self.net {
                net.notice = false;
            }
        }
        // With no room the host is made to wait, not its frame dropped.
        if room && idle(EP_NET_OUT, self) {
            let at = buffer_offset(EP_NET_OUT);
            self.start_transfer(EP_NET_OUT, at, SLOT as u32, TrbType::Normal)?;
            self.ep_active[EP_NET_OUT] = true;
        }
        if idle(EP_NET_IN, self) {
            let at = buffer_offset(EP_NET_IN);
            let packet = usize::from(self.packet_size);
            // Taken out for the call: `dma_write_bytes` needs the rest of `self`.
            let Some(mut net) = self.net.take() else {
                return Ok(());
            };
            let len = if core::mem::take(&mut net.end_packet) {
                Some(0)
            } else {
                net.tx.pop_with(|frame| {
                    self.dma_write_bytes(at, frame);
                    frame.len()
                })
            };
            net.end_packet = len.is_some_and(|n| n != 0 && n.is_multiple_of(packet));
            self.net = Some(net);
            if let Some(len) = len {
                RECORDER.usb_moved(0, len as u64);
                fence(Ordering::SeqCst);
                self.start_transfer(EP_NET_IN, at, len as u32, TrbType::Normal)?;
                self.ep_active[EP_NET_IN] = true;
            }
        }
        Ok(())
    }

    /// A frame from the host is in the buffer.
    fn net_received(&mut self, len: usize) {
        if let Some(mut net) = self.net.take() {
            // An empty transfer is no frame.
            if len != 0 {
                let at = buffer_offset(EP_NET_OUT);
                net.rx.push_with(len, |to| self.dma_read_bytes(at, to));
            }
            self.net = Some(net);
        }
    }

    pub fn net(&mut self) -> Option<&mut Net> {
        self.net.as_mut().filter(|n| n.on)
    }

    fn apply_configuration(&mut self, value: u8) -> Result<(), UsbError> {
        if self.configured {
            self.end_noncontrol()?;
        }
        self.disk_bus_reset();
        if value != 0 {
            let pkt = u32::from(self.packet_size);
            self.configure_ep(EP_NOTIFY, TYPE_INTR, 16, 9, EpAction::Reinit)?;
            self.configure_ep(EP_BULK_OUT, TYPE_BULK, pkt, 0, EpAction::Reinit)?;
            self.configure_ep(EP_BULK_IN, TYPE_BULK, pkt, 0, EpAction::Reinit)?;
            if self.net.is_some() {
                self.configure_ep(EP_NET_NOTIFY, TYPE_INTR, 16, 8, EpAction::Reinit)?;
            }
            self.configure_disk(pkt, EpAction::Reinit)?;
        }
        let mut enable = ENABLE_CONTROL;
        if value != 0 {
            enable = ENABLE_ACM;
            if self.net.is_some() {
                // The data endpoints follow with the interface's setting.
                enable |= ENABLE_NET_NOTIFY;
            }
            if self.disk.is_some() {
                enable |= ENABLE_DISK;
            }
        }
        self.write32(DALEPENA, enable);
        note(Kind::UsbConfigured, u32::from(value));
        self.configured = value != 0;
        if let Some(net) = &mut self.net {
            net.set(false);
        }
        self.ep_active[EP_NOTIFY..].fill(false);
        self.in_length = 0;
        self.speed_news = value != 0;
        Ok(())
    }

    fn handle_setup(&mut self) -> Result<(), UsbError> {
        let mut raw = [0u8; 8];
        self.dma_read_bytes(buffer_offset(EP0_OUT), &mut raw);
        match self.control.on_setup(&raw) {
            SetupOutcome::DataIn { len } => {
                let n = self.control.reply().len().min(len as usize).min(MAX_REPLY);
                let mut tmp = [0u8; MAX_REPLY];
                tmp[..n].copy_from_slice(&self.control.reply()[..n]);
                self.dma_write_bytes(buffer_offset(EP0_IN), &tmp[..n]);
                fence(Ordering::SeqCst);
                self.control_in_len = len;
                self.control_three_stage = true;
                self.ep0_stage = Ep0Stage::InDataWait;
            }
            SetupOutcome::DataOut { len } => {
                self.control_out_len = len;
                self.control_three_stage = true;
                self.ep0_stage = Ep0Stage::OutDataWait;
            }
            SetupOutcome::StatusIn => {
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::SetAddress(addr) => {
                let dcfg =
                    (self.read32(DCFG) & !DCFG_DEVADDR_MASK) | ((u32::from(addr) & 0x7f) << 3);
                self.write32(DCFG, dcfg);
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::SetConfiguration(value) => {
                self.apply_configuration(value)?;
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::ClearEndpointHalt(addr) => {
                if let Some(ep @ (EP_DISK_OUT | EP_DISK_IN)) = physical_endpoint(addr) {
                    self.disk_clear_halt(ep);
                } else if let Some(ep) = physical_endpoint(addr) {
                    // macOS also does this when the port is closed. The
                    // transfer may never complete after the clear, and the
                    // endpoint would wait for it for ever.
                    self.end_waiting(ep);
                    let _ = self.ep_command(ep, DEPCMD_CLEARSTALL, 0, 0, 0);
                }
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::ResetStorage => {
                self.disk_reset();
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::SetStorageInterface => {
                self.disk_set_interface();
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::SetNetwork(on) => {
                self.set_network(on)?;
                self.control_three_stage = false;
                self.ep0_stage = Ep0Stage::StatusInWait;
            }
            SetupOutcome::Stall => self.ep0_stall_restart(),
        }
        Ok(())
    }

    fn handle_ep_xfer_complete(&mut self, ep: usize) {
        if ep >= EP_COUNT || !self.ep_active[ep] {
            return;
        }
        let mut bytes = [0u8; 16];
        self.dma_read_bytes(Self::trb_offset(ep), &mut bytes);
        let trb = Trb::decode(&bytes);
        // A transfer is counted only when the controller is done with it: a
        // late event of one that was ended (by a reset or a new
        // configuration as well) must not complete the next.
        if ep >= 2 && trb.hwo() {
            return;
        }
        self.ep_active[ep] = false;
        let residual = trb.residual();
        let trb_status = trb.status();

        if ep < 2 {
            if trb_status == TRB_STATUS_SETUP_PENDING {
                self.control.abort();
                if let Err(err) = self.arm_setup() {
                    if self.fault.is_none() {
                        self.fault = Some(err);
                    }
                }
                return;
            }
            match self.ep0_stage {
                Ep0Stage::Setup => {
                    if ep != EP0_OUT || residual != 0 {
                        self.ep0_stall_restart();
                        return;
                    }
                    if let Err(err) = self.handle_setup() {
                        if self.fault.is_none() {
                            self.fault = Some(err);
                        }
                        self.ep0_stall_restart();
                    }
                }
                Ep0Stage::InDataActive => {
                    if ep != EP0_IN || residual != 0 {
                        self.ep0_stall_restart();
                        return;
                    }
                    match self.control.data_in_done() {
                        Next::StatusOut => {
                            self.ep0_stage = Ep0Stage::StatusOutWait;
                        }
                        _ => self.ep0_stall_restart(),
                    }
                }
                Ep0Stage::OutDataActive => {
                    let expected = usize::from(self.control_out_len);
                    if ep != EP0_OUT || expected > 64 || residual != (64 - expected) as u32 {
                        self.ep0_stall_restart();
                        return;
                    }
                    let mut data = [0u8; 64];
                    self.dma_read_bytes(buffer_offset(EP0_OUT), &mut data[..expected]);
                    match self.control.data_out(&data[..expected]) {
                        Next::StatusIn => {
                            self.ep0_stage = Ep0Stage::StatusInWait;
                        }
                        _ => self.ep0_stall_restart(),
                    }
                }
                Ep0Stage::StatusInActive | Ep0Stage::StatusOutActive => {
                    let expected_ep = if self.ep0_stage == Ep0Stage::StatusInActive {
                        EP0_IN
                    } else {
                        EP0_OUT
                    };
                    if ep != expected_ep {
                        self.ep0_stall_restart();
                        return;
                    }
                    self.control.status_complete();
                    self.port_state();
                    if let Err(err) = self.arm_setup() {
                        if self.fault.is_none() {
                            self.fault = Some(err);
                        }
                    }
                }
                _ => self.ep0_stall_restart(),
            }
            return;
        }

        if ep >= EP_DISK_OUT {
            self.disk_completed(ep, residual, trb_status);
            return;
        }
        if trb_status != 0 {
            return;
        }
        if ep == EP_BULK_OUT {
            if residual > EP_BUFFER_SIZE as u32 {
                return;
            }
            let actual = EP_BUFFER_SIZE - residual as usize;
            let mut chunk = [0u8; 64];
            let mut remaining = actual;
            let mut off = 0usize;
            while remaining > 0 {
                let n = remaining.min(chunk.len());
                self.dma_read_bytes(buffer_offset(EP_BULK_OUT) + off, &mut chunk[..n]);
                for &b in &chunk[..n] {
                    match self.filter.push(b) {
                        Received::Byte(b) => {
                            let kept = match &mut self.inbox {
                                Some(inbox) => inbox.push(b),
                                None => self.rx_ring.push_drop_newest(b),
                            };
                            if !kept {
                                self.rx_overflow = self.rx_overflow.saturating_add(1);
                            }
                        }
                        Received::Command(command) => self.link_command(command),
                        Received::Nothing => {}
                    }
                }
                off += n;
                remaining -= n;
            }
        } else if ep == EP_BULK_IN {
            RECORDER.usb_moved(0, u64::from(self.in_length));
            self.in_length = 0;
            self.log.delivered();
            self.recovery.progress();
        } else if ep == EP_NET_OUT && residual <= SLOT as u32 {
            RECORDER.usb_moved(u64::from(SLOT as u32 - residual), 0);
            self.net_received(SLOT - residual as usize);
        }
    }

    fn handle_endpoint_event(&mut self, ev: usb_acm::EndpointEvent) {
        let ep = usize::from(ev.endpoint);
        if ep >= EP_COUNT {
            return;
        }
        match ev.kind {
            EndpointEventKind::XferComplete => {
                if ev.status & EP_STATUS_BUS_ERROR != 0 {
                    note(Kind::UsbBusError, ep as u32);
                    if ep < 2 {
                        self.ep_active[ep] = false;
                        self.ep0_stall_restart();
                    } else if ep >= EP_DISK_OUT {
                        // Not for a transfer that was ended meanwhile.
                        if self.ep_active[ep] {
                            self.disk_fault(ep);
                        }
                    } else {
                        self.ep_active[ep] = false;
                        if ep == EP_BULK_IN {
                            self.in_length = 0;
                            self.log.undelivered();
                        }
                    }
                    return;
                }
                self.handle_ep_xfer_complete(ep);
            }
            EndpointEventKind::XferNotReady => {
                let status_kind = ev.status & 0x3;
                match self.ep0_stage {
                    Ep0Stage::InDataWait
                        if ep == EP0_IN && status_kind == EP_STATUS_CONTROL_DATA =>
                    {
                        let len = u32::from(self.control_in_len);
                        if let Err(err) = self.start_transfer(
                            EP0_IN,
                            buffer_offset(EP0_IN),
                            len,
                            TrbType::ControlData,
                        ) {
                            if self.fault.is_none() {
                                self.fault = Some(err);
                            }
                            self.ep0_stall_restart();
                            return;
                        }
                        self.ep_active[EP0_IN] = true;
                        self.ep0_stage = Ep0Stage::InDataActive;
                    }
                    Ep0Stage::OutDataWait
                        if ep == EP0_OUT && status_kind == EP_STATUS_CONTROL_DATA =>
                    {
                        if let Err(err) = self.start_transfer(
                            EP0_OUT,
                            buffer_offset(EP0_OUT),
                            64,
                            TrbType::ControlData,
                        ) {
                            if self.fault.is_none() {
                                self.fault = Some(err);
                            }
                            self.ep0_stall_restart();
                            return;
                        }
                        self.ep_active[EP0_OUT] = true;
                        self.ep0_stage = Ep0Stage::OutDataActive;
                    }
                    Ep0Stage::StatusInWait
                        if ep == EP0_IN && status_kind == EP_STATUS_CONTROL_STATUS =>
                    {
                        let trb_type = if self.control_three_stage {
                            TrbType::ControlStatus3
                        } else {
                            TrbType::ControlStatus2
                        };
                        if let Err(err) =
                            self.start_transfer(EP0_IN, buffer_offset(EP0_IN), 0, trb_type)
                        {
                            if self.fault.is_none() {
                                self.fault = Some(err);
                            }
                            self.ep0_stall_restart();
                            return;
                        }
                        self.ep_active[EP0_IN] = true;
                        self.ep0_stage = Ep0Stage::StatusInActive;
                    }
                    Ep0Stage::StatusOutWait
                        if ep == EP0_OUT && status_kind == EP_STATUS_CONTROL_STATUS =>
                    {
                        if let Err(err) = self.start_transfer(
                            EP0_OUT,
                            buffer_offset(EP0_OUT),
                            0,
                            TrbType::ControlStatus3,
                        ) {
                            if self.fault.is_none() {
                                self.fault = Some(err);
                            }
                            self.ep0_stall_restart();
                            return;
                        }
                        self.ep_active[EP0_OUT] = true;
                        self.ep0_stage = Ep0Stage::StatusOutActive;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn handle_event(&mut self, ev: Event) {
        match ev {
            Event::Device(dev) => match dev.kind {
                kind if self.control.reset_on_event(kind) => {
                    let what = if kind == DeviceEventKind::Disconnect {
                        Kind::UsbDisconnect
                    } else {
                        Kind::UsbReset
                    };
                    note(what, self.endpoints_busy());
                    self.handle_bus_reset();
                }
                DeviceEventKind::ConnectDone => {
                    note(Kind::UsbConnect, self.read32(DSTS) & DSTS_CONNECTSPD_MASK);
                    if let Err(err) = self.handle_connect_done() {
                        if self.fault.is_none() {
                            self.fault = Some(err);
                        }
                    }
                }
                DeviceEventKind::Overflow | DeviceEventKind::ErraticError => {
                    self.event_errors = self.event_errors.saturating_add(1);
                    note(Kind::UsbOverflow, self.event_errors as u32);
                }
                _ => {}
            },
            Event::Endpoint(ep) => self.handle_endpoint_event(ep),
            Event::Unknown(raw) => {
                self.event_errors = self.event_errors.saturating_add(1);
                self.last_event = raw;
            }
        }
    }

    fn pump(&mut self) -> Result<(), UsbError> {
        if !self.configured {
            return Ok(());
        }
        if !self.ep_active[EP_BULK_OUT] {
            self.start_transfer(
                EP_BULK_OUT,
                buffer_offset(EP_BULK_OUT),
                EP_BUFFER_SIZE as u32,
                TrbType::Normal,
            )?;
            self.ep_active[EP_BULK_OUT] = true;
        }
        if !self.ep_active[EP_BULK_IN] && !self.log.is_idle() {
            let mut chunk = [0u8; BULK_IN_CHUNK];
            let count = self.log.take(&mut chunk);
            if count > 0 {
                self.dma_write_bytes(buffer_offset(EP_BULK_IN), &chunk[..count]);
                fence(Ordering::SeqCst);
                if let Err(err) = self.start_transfer(
                    EP_BULK_IN,
                    buffer_offset(EP_BULK_IN),
                    count as u32,
                    TrbType::Normal,
                ) {
                    self.log.undelivered();
                    return Err(err);
                }
                self.ep_active[EP_BULK_IN] = true;
                self.in_length = count as u32;
            }
        }
        // Last, so that serial and network have had their turn.
        self.pump_net()?;
        self.pump_disk()
    }

    // ------------------------------------------------------------- public

    /// Stop and soft-reset the DWC3 core, then initialise device mode and
    /// start the controller. The handoff register dump is printed first.
    pub fn init(
        base: usize,
        dma_base: usize,
        dma_size: usize,
        log: OutLog<'static>,
        net: Option<Net>,
        disk: Option<Disk>,
    ) -> Result<Self, UsbError> {
        if dma_base == 0 || dma_size < DMA_USED_BYTES || dma_base & 0xfff != 0 {
            return Err(UsbError::InvalidDmaPool);
        }
        let mut d = Self::new(base, dma_base, dma_size, log, net, disk);
        d.log_initial_registers();
        d.check_resources();
        d.bring_up(false)?;
        Ok(d)
    }

    /// Stops and resets the core, and connects as a device. `quiet` prints
    /// nothing, for a driver whose lock is held.
    pub(crate) fn bring_up(&mut self, quiet: bool) -> Result<(), UsbError> {
        let d = self;

        let id = d.read32(GSNPSID);
        let ip = id & 0xffff_0000;
        if ip != 0x5533_0000 && ip != 0x3331_0000 {
            return Err(UsbError::InvalidId(id));
        }
        d.usb31 = ip == 0x3331_0000;

        let hwparams1 = d.read32(GHWPARAMS1);
        let hwparams3 = d.read32(GHWPARAMS3);
        let interrupters = (hwparams1 >> 15) & 0x3f;
        let total_eps = (hwparams3 >> 12) & 0x3f;
        let in_eps = (hwparams3 >> 18) & 0x1f;
        let (eps, ins) = match (&d.net, &d.disk) {
            (_, Some(_)) => (EP_COUNT, TX_FIFOS as u32),
            (Some(_), None) => (EP_COUNT_NET, 5),
            (None, None) => (EP_COUNT_ACM, 3),
        };
        if interrupters == 0
            || interrupters > 32
            || total_eps < eps as u32
            || in_eps < ins
            || total_eps - in_eps < 3
        {
            return Err(UsbError::InvalidHwParams {
                hwparams1,
                hwparams3,
            });
        }

        // Stop the device side, then halt with a bounded wait, draining any
        // events left by the previous USB owner so the halt can complete.
        let dctl = d.read32(DCTL);
        d.write32(DCTL, dctl & !DCTL_RUN_STOP);
        let halt_start = now_ticks();
        let halt_timeout = ticks_for_us(HALT_TIMEOUT_US).max(1);
        loop {
            if d.read32(DSTS) & DSTS_DEVCTRLHLT != 0 {
                break;
            }
            for ring in 0..interrupters {
                let pending = d.read32(gevntcount(ring)) & GEVNTCOUNT_MASK;
                if pending != 0 {
                    d.write32(gevntcount(ring), pending);
                }
            }
            if now_ticks().wrapping_sub(halt_start) >= halt_timeout {
                if !quiet {
                    return Err(UsbError::HaltTimeout);
                }
                // Back after a detach: the reset below is the only way on.
                d.fault = Some(UsbError::HaltTimeout);
                break;
            }
            core::hint::spin_loop();
        }

        // Core soft reset limited to the DWC3 core (no GCC/GDSC/PHY reset).
        let dctl = d.read32(DCTL);
        d.write32(DCTL, (dctl | DCTL_CSFTRST) & !DCTL_RUN_STOP);
        let reset_start = now_ticks();
        let reset_timeout = ticks_for_us(RESET_TIMEOUT_US).max(1);
        loop {
            if d.read32(DCTL) & DCTL_CSFTRST == 0 {
                break;
            }
            if now_ticks().wrapping_sub(reset_start) >= reset_timeout {
                return Err(UsbError::ResetTimeout);
            }
            core::hint::spin_loop();
        }

        d.write32(DEVTEN, 0);
        d.write32(DALEPENA, 0);
        for ring in 0..interrupters {
            d.write32(gevntsiz(ring), GEVNTSIZ_INTMASK);
            let pending = d.read32(gevntcount(ring)) & GEVNTCOUNT_MASK;
            d.write32(gevntcount(ring), pending);
            d.write32(gevntadrlo(ring), 0);
            d.write32(gevntadrhi(ring), 0);
        }
        d.zero_dma();

        // Device role, high-speed DCFG, address 0.
        let gctl = (d.read32(GCTL) & !(GCTL_PRTCAPDIR_MASK | GCTL_GBLHIBERNATIONEN))
            | GCTL_PRTCAPDIR_DEVICE;
        d.write32(GCTL, gctl);
        let dcfg = (d.read32(DCFG) & !(DCFG_SPEED_MASK | DCFG_DEVADDR_MASK | DCFG_LPM_CAP))
            | DCFG_HIGHSPEED;
        d.write32(DCFG, dcfg);

        // VBUS/session-valid override in the Qualcomm wrapper (see consts).
        if !quiet {
            super::step(format_args!("Q1 reading QSCRATCH"));
        }
        let hs = d.qscratch_read(QSCRATCH_HS_PHY_CTRL);
        let ss = d.qscratch_read(QSCRATCH_SS_PHY_CTRL);
        if !quiet {
            crate::uart::print(format_args!(
                "BMLLM: usb-acm QSCRATCH handoff HS_PHY_CTRL=0x{:08x} SS_PHY_CTRL=0x{:08x}\n",
                hs, ss
            ));
        }
        d.qscratch_write(
            QSCRATCH_HS_PHY_CTRL,
            hs | HS_UTMI_OTG_VBUS_VALID | HS_SW_SESSVLD_SEL,
        );
        d.qscratch_write(QSCRATCH_SS_PHY_CTRL, ss | SS_LANE0_PWR_PRESENT);
        fence(Ordering::SeqCst);
        if !quiet {
            super::step(format_args!(
                "Q2 override written DSTS=0x{:08x} GEVNTCOUNT=0x{:x}",
                d.read32(DSTS),
                d.read32(GEVNTCOUNT0)
            ));
            crate::uart::print(format_args!(
                "BMLLM: usb-acm QSCRATCH vbus override HS_PHY_CTRL=0x{:08x} SS_PHY_CTRL=0x{:08x}\n",
                d.qscratch_read(QSCRATCH_HS_PHY_CTRL),
                d.qscratch_read(QSCRATCH_SS_PHY_CTRL)
            ));
        }

        // Event ring 0 in the Normal-NC DMA pool; interrupt masked (polled).
        let ev_addr = d.dma_base as u64;
        d.write32(GEVNTADRLO0, ev_addr as u32);
        d.write32(GEVNTADRHI0, (ev_addr >> 32) as u32);
        d.write32(GEVNTSIZ0, EVENT_BUF_SIZE as u32 | GEVNTSIZ_INTMASK);
        d.write32(GEVNTCOUNT0, 0);
        fence(Ordering::SeqCst);

        let devten = if super::no_dma_test() {
            0
        } else {
            DEVTEN_DISCONNECT
                | DEVTEN_USBRST
                | DEVTEN_CONNECTDONE
                | DEVTEN_ERRTICERR
                | DEVTEN_EVNTOVERFLOW
        };
        d.write32(DEVTEN, devten);

        d.ep_command(EP0_OUT, DEPCMD_DEPSTARTCFG, 0, 0, 0)?;
        d.configure_ep(EP0_OUT, TYPE_CONTROL, 64, 0, EpAction::Init)?;
        d.configure_ep(EP0_IN, TYPE_CONTROL, 64, 0, EpAction::Init)?;
        d.configure_ep(EP_NOTIFY, TYPE_INTR, 16, 9, EpAction::Init)?;
        d.configure_ep(EP_BULK_OUT, TYPE_BULK, 512, 0, EpAction::Init)?;
        d.configure_ep(EP_BULK_IN, TYPE_BULK, 512, 0, EpAction::Init)?;
        d.configure_net(512, EpAction::Init)?;
        d.configure_disk(512, EpAction::Init)?;
        d.write32(
            DALEPENA,
            if super::no_dma_test() {
                0
            } else {
                ENABLE_CONTROL
            },
        );

        if !quiet {
            super::step(format_args!("R1 endpoints configured; setting RUN_STOP"));
        }
        let dctl = d.read32(DCTL);
        d.write32(DCTL, dctl | DCTL_RUN_STOP);
        fence(Ordering::SeqCst);
        if !quiet {
            super::step(format_args!(
                "R2 RUN_STOP set DSTS=0x{:08x} GEVNTCOUNT=0x{:x}",
                d.read32(DSTS),
                d.read32(GEVNTCOUNT0)
            ));
        }
        Ok(())
    }

    fn link_command(&mut self, command: LinkCommand) {
        match command {
            LinkCommand::Resume { boot, position } => {
                self.end_waiting(EP_BULK_IN);
                self.log.resume(boot, position);
            }
            // Not here, among the events of a running controller.
            LinkCommand::Detach { ms } => self.detach_wanted = Some(ms),
        }
    }

    /// Leaves the bus, as if the cable was pulled; [`Self::care`] returns.
    pub fn detach(&mut self, ms: u32) {
        note(Kind::UsbDetach, self.endpoints_busy());
        // The controller does not stop with transfers under way.
        for ep in 0..EP_COUNT {
            let _ = self.end_transfer(ep);
        }
        let dctl = self.read32(DCTL);
        self.write32(DCTL, dctl & !DCTL_RUN_STOP);
        self.control.bus_reset();
        self.configured = false;
        self.ep_active = [false; EP_COUNT];
        self.in_length = 0;
        self.ep0_stage = Ep0Stage::Setup;
        self.port_closed();
        if let Some(net) = &mut self.net {
            net.set(false);
        }
        if let Some(disk) = &mut self.disk {
            disk.forget();
        }
        self.detached_until = Some(now_ticks() + ticks_for_us(u64::from(ms) * 1000));
    }

    /// Whether the bus has no traffic: no cable, or a sleeping host.
    fn bus_is_idle(&self) -> bool {
        (self.read32(DSTS) >> DSTS_LINK_SHIFT) & 0xf == DSTS_LINK_IDLE_BUS
    }

    /// Repairs output that is stuck, and returns to the bus after a detach.
    /// Takes milliseconds when it does: not for the timer interrupt.
    /// Returns what to print, outside the driver's lock.
    pub fn care(&mut self) -> Option<Care> {
        let faults = self.fault;
        let repairs = self.repairs;
        let was_detached = self.detached_until.is_some();
        self.care_now();
        let back = was_detached && self.detached_until.is_none();
        let link = back || repairs != self.repairs || faults != self.fault;
        let configured = core::mem::take(&mut self.speed_news).then_some(self.packet_size);
        (link || configured.is_some()).then_some(Care {
            back,
            repairs: self.repairs,
            fault: self.fault,
            configured,
            link,
        })
    }

    fn care_now(&mut self) {
        let now = now_ticks();
        if now < self.next_care {
            return;
        }
        self.next_care = now + ticks_for_us(CARE_US);
        if let Some(until) = self.detached_until {
            if now >= until {
                self.event_offset = 0;
                self.start_errors = 0;
                // A failure is tried again, in a second.
                self.detached_until = match self.bring_up(true) {
                    Ok(()) => {
                        note(Kind::UsbAttach, 0);
                        None
                    }
                    Err(err) => {
                        self.fault.get_or_insert(err);
                        Some(now + ticks_for_us(1_000_000))
                    }
                };
            }
            return;
        }
        if let Some(ms) = self.detach_wanted.take() {
            self.detach(ms);
            return;
        }
        let repair = if self.start_errors >= MAX_START_ERRORS {
            self.start_errors = 0;
            self.recovery.reattach()
        } else {
            let waiting = self.port_open && self.ep_active[EP_BULK_IN] && !self.bus_is_idle();
            self.recovery
                .check(now / ticks_for_us(1000).max(1), waiting)
        };
        match repair {
            Repair::None => return,
            Repair::RestartEndpoint => {
                self.end_waiting(EP_BULK_IN);
                self.end_waiting(EP_BULK_OUT);
            }
            Repair::Reattach => self.detach(500),
        }
        self.repairs += 1;
        note(Kind::UsbRepair, self.repairs);
    }

    /// (pending event-ring bytes, DSTS) without consuming anything.
    pub fn peek(&self) -> (u32, u32) {
        (
            self.read32(GEVNTCOUNT0) & GEVNTCOUNT_MASK,
            self.read32(DSTS),
        )
    }

    /// Poll the event ring and re-arm bulk endpoints. Never prints.
    pub fn poll(&mut self) {
        served(Service::Usb);
        if self.detached_until.is_some() {
            return;
        }
        let mut pending = self.read32(GEVNTCOUNT0) & GEVNTCOUNT_MASK;
        if pending > EVENT_BUF_SIZE as u32 {
            self.event_errors = self.event_errors.saturating_add(1);
            self.write32(GEVNTCOUNT0, pending);
            self.event_offset = 0;
            pending = 0;
        }
        fence(Ordering::SeqCst);
        let mut consumed = 0usize;
        while pending >= 4 && consumed < EVENT_BUDGET {
            let mut raw_bytes = [0u8; 4];
            self.dma_read_bytes(EVENT_BUF_OFFSET + self.event_offset, &mut raw_bytes);
            let raw = u32::from_le_bytes(raw_bytes);
            self.event_offset = (self.event_offset + 4) % EVENT_BUF_SIZE;
            self.last_event = raw;
            self.events_processed = self.events_processed.saturating_add(1);
            self.handle_event(Event::decode(raw));
            self.write32(GEVNTCOUNT0, 4);
            pending -= 4;
            consumed += 1;
        }
        match self.pump() {
            Ok(()) => self.start_errors = 0,
            Err(err) => {
                self.start_errors = self.start_errors.saturating_add(1);
                self.fault.get_or_insert(err);
            }
        }
        // Read only: a sleeping computer or a pulled cable shows here and in
        // no event.
        let link = (self.read32(DSTS) >> DSTS_LINK_SHIFT) & 0xf;
        if RECORDER.usb(self.configured, link, self.endpoints_busy()) {
            note(Kind::UsbLink, link);
        }
    }

    /// Queue console bytes; the oldest unread ones are lost when full.
    pub fn tx_push(&mut self, bytes: &[u8]) {
        let over = bytes.len().saturating_sub(self.log.free());
        self.tx_dropped = self.tx_dropped.saturating_add(over as u64);
        self.log.push(bytes);
    }

    /// Queues console text and sends what it can. While the host has the port
    /// open, a write that does not fit waits for it to make room, a bounded
    /// time; else the oldest text is lost. Returns the ticks waited.
    pub fn write_console(&mut self, bytes: &[u8]) -> u64 {
        let mut waited = 0;
        for chunk in bytes.chunks(1024) {
            let start = now_ticks();
            let limit = ticks_for_us(TX_WAIT_US);
            let mut polled = false;
            while self.configured && self.tx_should_wait(chunk.len()) {
                self.poll();
                core::hint::spin_loop();
                polled = true;
                if now_ticks().wrapping_sub(start) >= limit {
                    self.tx_gave_up();
                }
            }
            if polled {
                waited += now_ticks().wrapping_sub(start);
            }
            self.tx_push(chunk);
            self.poll();
        }
        waited
    }

    /// Whether a console write of `need` bytes should wait for the host.
    pub fn tx_should_wait(&mut self, need: usize) -> bool {
        // With nobody at the other end there is nothing to wait for.
        self.port_open && self.tx_gate.should_wait(self.log.free(), need) && !self.bus_is_idle()
    }

    pub fn tx_gave_up(&mut self) {
        self.tx_gate.gave_up();
    }

    /// From now on [`Self::take`] gets what the host writes.
    pub fn open_inbox(&mut self, memory: &'static mut [u8]) {
        self.inbox = Some(Inbox::new(memory));
    }

    pub fn has_inbox(&self) -> bool {
        self.inbox.is_some()
    }

    /// Bytes for the inbox; how many.
    pub fn take(&mut self, out: &mut [u8]) -> usize {
        self.inbox.as_mut().map_or(0, |inbox| inbox.take(out))
    }

    pub fn rx_pop(&mut self) -> Option<u8> {
        self.rx_ring.pop()
    }

    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// One bit for each endpoint with a transfer under way.
    pub fn endpoints_busy(&self) -> u32 {
        let bit = |(ep, busy): (usize, &bool)| u32::from(*busy) << ep;
        self.ep_active.iter().enumerate().map(bit).sum()
    }

    /// Lets the next `care` look at once.
    #[cfg(test)]
    pub(crate) fn care_at_once(&mut self) {
        self.next_care = 0;
    }

    pub fn fault(&self) -> Option<UsbError> {
        self.fault
    }

    pub fn rx_pending(&self) -> usize {
        self.rx_ring.len()
    }

    pub fn tx_pending(&self) -> usize {
        self.log.backlog()
    }

    /// How often stuck output was repaired.
    pub fn repairs(&self) -> u32 {
        self.repairs
    }

    pub fn stats(&self) -> (u64, u64, u64, u64, u32) {
        (
            self.events_processed,
            self.event_errors,
            self.tx_dropped,
            self.rx_overflow,
            self.last_event,
        )
    }
}

fn physical_endpoint(address: u8) -> Option<usize> {
    let num = usize::from((address & 0x0f) << 1);
    let ep = if address & 0x80 != 0 { num | 1 } else { num };
    if ep < EP_COUNT {
        Some(ep)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 16 endpoints, 8 of them IN, 64-bit words, FIFOs of 1 KiB.
    const HW0: u32 = 64 << 8;
    const HW3: u32 = 16 << 12 | 8 << 18;

    #[test]
    fn the_disk_needs_endpoints_fifos_and_its_pool() {
        let fifo = [128u32; TX_FIFOS];
        assert_eq!(disk_shortage(HW0, HW3, &fifo, DMA_DISK_BYTES), None);
        assert!(disk_shortage(HW0, HW3, &fifo, DMA_USED_BYTES).is_some());
        let few = 10 << 12 | 8 << 18;
        assert!(disk_shortage(HW0, few, &fifo, DMA_DISK_BYTES).is_some());
        let few = 16 << 12 | 5 << 18;
        assert!(disk_shortage(HW0, few, &fifo, DMA_DISK_BYTES).is_some());
        let mut small = fifo;
        // 63 words of 8 bytes; the start address in the upper half is no depth.
        small[5] = 0x0400_003f;
        assert!(disk_shortage(HW0, HW3, &small, DMA_DISK_BYTES).is_some());
    }

    #[test]
    fn the_disk_has_endpoint_five_in_both_directions() {
        assert_eq!(physical_endpoint(0x05), Some(EP_DISK_OUT));
        assert_eq!(physical_endpoint(0x85), Some(EP_DISK_IN));
        assert_eq!(physical_endpoint(0x06), None);
    }
}
