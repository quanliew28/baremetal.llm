//! Serial port over the Synopsys DWC2 controller in device mode, polled, with
//! its own DMA. The order of the register writes follows m1n1's
//! `src/usb_dwc2.c` (MIT, The Asahi Linux Contributors), which is known to work
//! on this chip.
//!
//! No `unsafe` here: registers and DMA buffers are behind [`Bus`], so the
//! tests run the driver against a small model of the controller.

use usb_acm::link::OutLog;
use usb_acm::{ControlPipe, Descriptors, Next, SetupOutcome};

/// Registers, by their offset.
pub mod reg {
    pub const GAHBCFG: usize = 0x008;
    pub const GUSBCFG: usize = 0x00C;
    pub const GRSTCTL: usize = 0x010;
    pub const GINTSTS: usize = 0x014;
    pub const GINTMSK: usize = 0x018;
    pub const GRXFSIZ: usize = 0x024;
    pub const GNPTXFSIZ: usize = 0x028;
    pub const GSNPSID: usize = 0x040;
    pub const GHWCFG1: usize = 0x044;
    pub const GHWCFG2: usize = 0x048;
    pub const DCFG: usize = 0x800;
    pub const DCTL: usize = 0x804;
    pub const DSTS: usize = 0x808;
    pub const DIEPMSK: usize = 0x810;
    pub const DOEPMSK: usize = 0x814;
    pub const DAINT: usize = 0x818;
    pub const DAINTMSK: usize = 0x81C;
    pub const fn dtxfsiz(n: usize) -> usize {
        0x104 + 4 * (n - 1)
    }
    /// Control, interrupt, size and DMA address of an endpoint, by direction.
    pub const fn ctl(ep: usize, input: bool) -> usize {
        (if input { 0x900 } else { 0xB00 }) + 0x20 * ep
    }
    pub const fn int(ep: usize, input: bool) -> usize {
        ctl(ep, input) + 0x08
    }
    pub const fn size(ep: usize, input: bool) -> usize {
        ctl(ep, input) + 0x10
    }
    pub const fn dma(ep: usize, input: bool) -> usize {
        ctl(ep, input) + 0x14
    }
}

pub const EP_ENABLE: u32 = 1 << 31;
const EP_DISABLE: u32 = 1 << 30;
const SET_D0: u32 = 1 << 28;
const SET_NAK: u32 = 1 << 27;
const CLEAR_NAK: u32 = 1 << 26;
pub const STALL: u32 = 1 << 21;
const ACTIVE: u32 = 1 << 15;

pub const INT_RESET: u32 = 1 << 12;
pub const INT_ENUMERATED: u32 = 1 << 13;
const INT_OUT_NAK: u32 = 1 << 7;
const INT_IN: u32 = 1 << 18;
const INT_OUT: u32 = 1 << 19;
/// Endpoint interrupts.
pub const DONE: u32 = 1;
const DISABLED: u32 = 1 << 1;
pub const SETUP: u32 = 1 << 3;

pub const SOFT_DISCONNECT: u32 = 1 << 1;
const DMA_ON: u32 = 1 << 5;

const SIZE_MASK: u32 = 0x7FFFF;
const PACKETS_SHIFT: u32 = 19;

// FIFO sizes in words, as in m1n1.
const RX_WORDS: u32 = 10 + 2 * (128 + 8) + 1;
const TX_WORDS: u32 = 256;

const NOTIFY: usize = 1;
// As in m1n1: one direction each. Apple's controller need not have both
// directions of a number.
const BULK_OUT: usize = 2;
pub const BULK_IN: usize = 3;
const PACKET: usize = 512;
/// What one transfer of the bulk endpoints takes.
pub const BULK_OUT_LEN: usize = 128 * 1024;
pub const BULK_IN_LEN: usize = 4 * 1024;
/// Text that stops arriving is passed on after this long, whole transfer or
/// not: a host need not end a write with a short packet.
const QUIET_US: u64 = 50;
/// A control request that stands still for this long is lost.
const STUCK_US: u64 = 1_000_000;
/// The first text for the host goes out in far less than this.
const FIRST_SEND_US: u64 = 2_000_000;
const QUIET_HOST_US: u64 = 15_000_000;
const QUIET_RESTARTS: u32 = 12;
/// How long a restart stays off the bus, for the host to notice.
const AWAY_US: u64 = 20_000;

/// Ways to run the port. The next one is taken when one fails before any text
/// reached the host.
#[derive(Clone, Copy, Debug)]
struct Way {
    /// Most bytes of one transfer to the host.
    send: usize,
    /// Refuse SET_LINE_CODING, the only control request with data from the
    /// host, as m1n1 does on this chip.
    refuse_coding: bool,
    /// AHB burst code: 7 is 16 words, 0 single ones.
    burst: u32,
}

const WAYS: [Way; 4] = [
    Way {
        send: BULK_IN_LEN,
        refuse_coding: true,
        burst: 7,
    },
    Way {
        send: BULK_IN_LEN,
        refuse_coding: false,
        burst: 7,
    },
    Way {
        send: PACKET,
        refuse_coding: true,
        burst: 7,
    },
    Way {
        send: PACKET,
        refuse_coding: true,
        burst: 0,
    },
];

/// The state of the port as text.
#[derive(Clone, Copy, Debug)]
pub struct Report {
    buf: [u8; 640],
    len: usize,
}

impl Report {
    const fn new() -> Self {
        Self {
            buf: [0; 640],
            len: 0,
        }
    }
    pub fn text(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("?")
    }
}

impl core::fmt::Write for Report {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let n = s.len().min(self.buf.len() - self.len);
        self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        Ok(())
    }
}

/// The DMA buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Buf {
    ControlOut,
    ControlIn,
    BulkOut,
    BulkIn,
}

/// What the driver needs of the board.
pub trait Bus {
    fn read(&mut self, reg: usize) -> u32;
    fn write(&mut self, reg: usize, value: u32);
    fn now_us(&mut self) -> u64;
    /// The buffer's address as the controller sees it.
    fn address(&self, buf: Buf) -> u32;
    /// Fills the start of an IN buffer through `fill`, which says how much it
    /// wrote, and makes it visible to the controller.
    fn send(&mut self, buf: Buf, fill: &mut dyn FnMut(&mut [u8]) -> usize) -> usize;
    /// Hands an OUT buffer to the controller.
    fn lend(&mut self, buf: Buf);
    /// `from..to` of an OUT buffer, as the controller wrote it.
    fn received(&mut self, buf: Buf, from: usize, to: usize) -> &[u8];
    /// Resets the PHY, as before the first start.
    fn reset_phy(&mut self);
    /// Tells the PHY that a cable is there; after the controller is set up.
    fn connect(&mut self);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    Setup,
    /// Data to the host; an empty packet follows when `true`.
    DataIn(bool),
    DataOut,
    StatusIn,
    StatusOut,
}

#[derive(Clone, Copy, Debug)]
struct BulkOut {
    armed: bool,
    taken: usize,
    seen: usize,
    seen_us: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub resets: u32,
    pub received: u64,
    pub sent: u64,
    pub setups: u32,
    pub restarts: u32,
}

#[derive(Debug)]
pub struct Dwc2<B> {
    pub bus: B,
    pipe: ControlPipe,
    control: Control,
    out: BulkOut,
    /// A transfer to the host is under way.
    sending: bool,
    /// It needs an empty packet after it.
    empty_after: bool,
    pub counts: Counts,
    /// The last control request, and when the control endpoint last moved.
    last_setup: [u8; 8],
    moved_us: u64,
    way: usize,
    /// Text has reached the host; when the transfer under way began.
    proven: bool,
    sent_us: u64,
    /// What a restart found, until somebody takes it.
    pub failure: Option<Report>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoController(pub u32);

impl<B: Bus> Dwc2<B> {
    pub fn new(bus: B, descriptors: Descriptors) -> Self {
        Self {
            bus,
            pipe: ControlPipe::new(descriptors),
            control: Control::Setup,
            out: BulkOut {
                armed: false,
                taken: 0,
                seen: 0,
                seen_us: 0,
            },
            sending: false,
            empty_after: false,
            counts: Counts::default(),
            last_setup: [0; 8],
            moved_us: 0,
            way: 0,
            proven: false,
            sent_us: 0,
            failure: None,
        }
    }

    fn set(&mut self, reg: usize, bits: u32) {
        let old = self.bus.read(reg);
        self.bus.write(reg, old | bits);
    }

    fn clear(&mut self, reg: usize, bits: u32) {
        let old = self.bus.read(reg);
        self.bus.write(reg, old & !bits);
    }

    fn wait(&mut self, reg: usize, mask: u32, value: u32, us: u64) -> bool {
        let start = self.bus.now_us();
        loop {
            if self.bus.read(reg) & mask == value {
                return true;
            }
            if self.bus.now_us() - start > us {
                return false;
            }
        }
    }

    /// Sets the controller up and appears on the bus.
    pub fn start(&mut self) -> Result<(), NoController> {
        let id = self.bus.read(reg::GSNPSID);
        if id & 0xFFFF_0000 != 0x4F54_0000 {
            return Err(NoController(id));
        }
        // PHY width and turnaround by the kind of PHY.
        let old = self.bus.read(reg::GUSBCFG);
        let usb = match self.bus.read(reg::GHWCFG2) >> 6 & 3 {
            1 if old & 1 << 3 == 0 => 9 << 10,
            2 => 9 << 10,
            _ => 1 << 3 | 5 << 10,
        };
        self.set(reg::DCTL, SOFT_DISCONNECT);
        let burst = WAYS[self.way].burst;
        self.bus.write(reg::GAHBCFG, burst << 1 | DMA_ON);
        self.bus.write(reg::GUSBCFG, usb);
        self.bus.write(reg::DCFG, 1 << 2);
        for mask in [reg::GINTMSK, reg::DOEPMSK, reg::DIEPMSK, reg::DAINTMSK] {
            self.bus.write(mask, 0);
        }
        self.bus.write(reg::int(0, true), 0x1F);
        self.bus.write(reg::int(0, false), 0x0F);
        self.bus.write(reg::GINTMSK, INT_RESET | INT_ENUMERATED);
        self.clear(reg::DCTL, SOFT_DISCONNECT);
        self.activate(0, true, 0);
        self.activate(0, false, 0);
        self.bus.connect();
        Ok(())
    }

    /// Leaves the bus and stops the DMA.
    pub fn stop(&mut self) {
        self.set(reg::DCTL, SOFT_DISCONNECT);
        self.clear(reg::GAHBCFG, DMA_ON);
        self.set(reg::GRSTCTL, 1);
        self.wait(reg::GRSTCTL, 1, 0, 10_000);
    }

    /// `kind`: 0 control, 2 bulk, 3 interrupt.
    fn activate(&mut self, ep: usize, input: bool, kind: u32) {
        let ctl = reg::ctl(ep, input);
        let packet = match kind {
            0 => 64,
            2 => PACKET as u32,
            _ => 16,
        };
        let mut value = SET_D0 | SET_NAK | kind << 18 | ACTIVE | packet;
        if kind == 3 {
            // m1n1 does this for its notification endpoints.
            value |= CLEAR_NAK;
        }
        self.bus.write(ctl, 0);
        if input {
            // Each IN endpoint has the FIFO of its own number; the memory
            // behind them is given out without gaps.
            value |= (ep as u32) << 22;
            if ep > 0 {
                let place = if ep == NOTIFY { 1 } else { 2 };
                let start = RX_WORDS + TX_WORDS * place;
                self.bus.write(reg::dtxfsiz(ep), TX_WORDS << 16 | start);
            }
        }
        self.bus.write(ctl, value);
        self.set(reg::DAINTMSK, 1 << (ep + if input { 0 } else { 16 }));
    }

    fn abort(&mut self, ep: usize, input: bool) {
        let (ctl, int) = (reg::ctl(ep, input), reg::int(ep, input));
        if self.bus.read(ctl) & EP_ENABLE != 0 {
            if input {
                self.set(ctl, EP_DISABLE | SET_NAK);
                self.wait(int, DISABLED, DISABLED, 1000);
            } else {
                self.bus.write(reg::GINTSTS, INT_OUT_NAK);
                self.set(reg::DCTL, 1 << 9);
                if self.wait(reg::GINTSTS, INT_OUT_NAK, INT_OUT_NAK, 1000) {
                    self.set(ctl, EP_DISABLE | SET_NAK);
                    self.wait(int, DISABLED, DISABLED, 1000);
                }
                self.set(reg::DCTL, 1 << 10);
            }
        }
        let pending = self.bus.read(int);
        self.bus.write(int, pending);
    }

    fn bus_reset(&mut self) {
        self.counts.resets += 1;
        self.pipe.bus_reset();
        self.close();
        for (ep, input) in [(NOTIFY, true), (BULK_IN, true), (BULK_OUT, false)] {
            self.abort(ep, input);
        }
        self.clear(reg::DCFG, 0x7F << 4);
        for mask in [reg::DOEPMSK, reg::DIEPMSK, reg::DAINTMSK] {
            self.bus.write(mask, 0);
        }
        self.bus.write(reg::int(0, true), 0x1F);
        self.bus.write(reg::int(0, false), 0x0F);
        self.bus.write(reg::GRXFSIZ, RX_WORDS);
        self.bus.write(reg::GNPTXFSIZ, TX_WORDS << 16 | RX_WORDS);
        // Without a flush after the new sizes, chips of this family stop after
        // some 1500 words.
        self.wait(reg::GRSTCTL, EP_ENABLE, EP_ENABLE, 1000);
        self.bus.write(reg::GRSTCTL, 0x10 << 6 | 1 << 5 | 1 << 4);
        self.wait(reg::GRSTCTL, 1 << 5 | 1 << 4, 0, 1000);
        self.bus.write(reg::ctl(0, false), 0);
        self.bus.write(reg::ctl(0, true), 0);
        self.set(reg::GINTMSK, INT_IN | INT_OUT);
        self.bus.write(reg::DOEPMSK, 0xD);
        self.bus.write(reg::DIEPMSK, 0xD);
    }

    fn close(&mut self) {
        self.out.armed = false;
        self.sending = false;
        self.empty_after = false;
    }

    fn receive(&mut self, ep: usize, buf: Buf, len: usize, packets: u32, clear_nak: bool) {
        self.bus.lend(buf);
        let address = self.bus.address(buf);
        self.bus.write(reg::dma(ep, false), address);
        self.bus
            .write(reg::size(ep, false), packets << PACKETS_SHIFT | len as u32);
        let nak = if clear_nak { CLEAR_NAK } else { 0 };
        self.set(reg::ctl(ep, false), EP_ENABLE | nak);
    }

    fn transmit(&mut self, ep: usize, buf: Buf, len: usize) {
        let packet = if ep == 0 { 64 } else { PACKET };
        let packets = len.div_ceil(packet).max(1) as u32;
        let address = self.bus.address(buf);
        self.bus.write(reg::dma(ep, true), address);
        self.bus
            .write(reg::size(ep, true), packets << PACKETS_SHIFT | len as u32);
        self.set(reg::ctl(ep, true), EP_ENABLE | CLEAR_NAK);
        if ep == 0 {
            self.set(reg::ctl(0, false), CLEAR_NAK);
        }
    }

    // ------------------------------------------------------ control endpoint

    fn await_setup(&mut self) {
        self.control = Control::Setup;
        self.receive(0, Buf::ControlOut, 64, 1, false);
    }

    fn status_in(&mut self) {
        self.control = Control::StatusIn;
        self.transmit(0, Buf::ControlIn, 0);
    }

    fn stall(&mut self) {
        self.set(reg::ctl(0, true), STALL);
        self.set(reg::ctl(0, false), STALL);
        self.await_setup();
    }

    fn setup(&mut self) {
        // The interrupt can come just before the packet is in memory.
        let start = self.bus.now_us();
        while self.bus.now_us() - start < 3 {}
        let mut packet = [0; 8];
        packet.copy_from_slice(self.bus.received(Buf::ControlOut, 0, 8));
        self.last_setup = packet;
        self.counts.setups += 1;
        let wanted = usize::from(u16::from_le_bytes([packet[6], packet[7]]));
        if packet[..2] == [0x21, 0x20] && WAYS[self.way].refuse_coding {
            self.stall();
            return;
        }
        match self.pipe.on_setup(&packet) {
            SetupOutcome::DataIn { len } => {
                let len = usize::from(len);
                let pipe = &self.pipe;
                self.bus.send(Buf::ControlIn, &mut |out| {
                    out[..len].copy_from_slice(&pipe.reply()[..len]);
                    len
                });
                // A reply that is shorter than asked for and ends on a full
                // packet needs an empty one after it.
                self.control = Control::DataIn(len.is_multiple_of(64) && len < wanted);
                self.transmit(0, Buf::ControlIn, len);
            }
            SetupOutcome::DataOut { .. } => {
                self.control = Control::DataOut;
                self.receive(0, Buf::ControlOut, 64, 1, true);
            }
            SetupOutcome::SetAddress(address) => {
                self.clear(reg::DCFG, 0x7F << 4);
                self.set(reg::DCFG, u32::from(address & 0x7F) << 4);
                self.status_in();
            }
            SetupOutcome::SetConfiguration(value) => {
                self.close();
                if value != 0 {
                    self.activate(NOTIFY, true, 3);
                    self.activate(BULK_IN, true, 2);
                    self.activate(BULK_OUT, false, 2);
                }
                self.status_in();
            }
            SetupOutcome::ClearEndpointHalt(address) => {
                let ctl = reg::ctl(usize::from(address & 0xF), address & 0x80 != 0);
                self.clear(ctl, STALL);
                self.set(ctl, SET_D0);
                self.status_in();
            }
            SetupOutcome::Stall => self.stall(),
            SetupOutcome::StatusIn
            | SetupOutcome::SetNetwork(_)
            | SetupOutcome::ResetStorage
            | SetupOutcome::SetStorageInterface => self.status_in(),
        }
    }

    fn control_sent(&mut self) {
        match self.control {
            Control::DataIn(true) => {
                self.control = Control::DataIn(false);
                self.transmit(0, Buf::ControlIn, 0);
            }
            Control::DataIn(false) => match self.pipe.data_in_done() {
                Next::StatusOut => {
                    self.control = Control::StatusOut;
                    self.receive(0, Buf::ControlOut, 64, 1, false);
                }
                Next::StatusIn => self.status_in(),
                Next::Stall => self.stall(),
            },
            Control::StatusIn => {
                self.pipe.status_complete();
                self.await_setup();
            }
            Control::Setup | Control::DataOut | Control::StatusOut => {}
        }
    }

    fn control_received(&mut self) {
        match self.control {
            Control::DataOut => {
                let left = (self.bus.read(reg::size(0, false)) & 0x7F) as usize;
                let len = 64 - left.min(64);
                match self
                    .pipe
                    .data_out(self.bus.received(Buf::ControlOut, 0, len))
                {
                    Next::StatusIn => self.status_in(),
                    _ => self.stall(),
                }
            }
            Control::StatusOut => {
                self.pipe.status_complete();
                self.await_setup();
            }
            Control::Setup | Control::DataIn(_) | Control::StatusIn => {}
        }
    }

    // ---------------------------------------------------------------- serial

    /// The host has the port open.
    /// Configured, and the bus is not at rest, as it is without a cable.
    pub fn has_host(&mut self) -> bool {
        self.pipe.configured() != 0 && self.bus.read(reg::DSTS) & 1 == 0
    }

    pub fn is_open(&self) -> bool {
        self.pipe.configured() != 0 && self.pipe.control_line().dtr
    }

    fn take_bulk(&mut self, all: bool, sink: &mut dyn FnMut(&[u8])) {
        if !self.out.armed {
            return;
        }
        let left = (self.bus.read(reg::size(BULK_OUT, false)) & SIZE_MASK) as usize;
        let got = BULK_OUT_LEN - left.min(BULK_OUT_LEN);
        if got > self.out.taken {
            let now = self.bus.now_us();
            if got != self.out.seen {
                self.out.seen = got;
                self.out.seen_us = now;
            }
            if all || now - self.out.seen_us > QUIET_US {
                sink(self.bus.received(Buf::BulkOut, self.out.taken, got));
                self.counts.received += (got - self.out.taken) as u64;
                self.out.taken = got;
            }
        }
        if all {
            self.out.armed = false;
        }
    }

    fn arm_bulk(&mut self) {
        if self.out.armed || !self.is_open() {
            return;
        }
        self.out = BulkOut {
            armed: true,
            taken: 0,
            seen: 0,
            seen_us: 0,
        };
        let packets = (BULK_OUT_LEN / PACKET) as u32;
        self.receive(BULK_OUT, Buf::BulkOut, BULK_OUT_LEN, packets, true);
    }

    fn send_bulk(&mut self, log: &mut OutLog<'_>) {
        if self.sending || !self.is_open() {
            return;
        }
        if self.empty_after {
            self.empty_after = false;
            self.sending = true;
            self.transmit(BULK_IN, Buf::BulkIn, 0);
            return;
        }
        let most = WAYS[self.way].send;
        let len = self
            .bus
            .send(Buf::BulkIn, &mut |out| log.take(&mut out[..most]));
        if len == 0 {
            return;
        }
        self.empty_after = len.is_multiple_of(PACKET);
        self.sending = true;
        self.counts.sent += len as u64;
        self.sent_us = self.bus.now_us();
        self.transmit(BULK_IN, Buf::BulkIn, len);
    }

    // ------------------------------------------------------------------ turn

    /// Handles what the controller reports, passes received bytes to `sink`
    /// and sends what `log` holds.
    pub fn poll(&mut self, log: &mut OutLog<'_>, sink: &mut dyn FnMut(&[u8])) {
        let was_open = self.is_open();
        // A few rounds: one answer often lets the next question in.
        for _ in 0..4 {
            let status = self.bus.read(reg::GINTSTS);
            let events = status & (INT_RESET | INT_ENUMERATED | INT_IN | INT_OUT);
            if events == 0 {
                break;
            }
            self.bus.write(reg::GINTSTS, events);
            if events & INT_RESET != 0 {
                self.bus_reset();
            }
            if events & INT_ENUMERATED != 0 {
                self.activate(0, false, 0);
                self.activate(0, true, 0);
                self.await_setup();
            }
            if events & (INT_IN | INT_OUT) != 0 {
                self.endpoints(log, sink);
            }
        }
        if was_open && !self.is_open() {
            log.closed();
        }
        self.arm_bulk();
        self.take_bulk(false, sink);
        self.send_bulk(log);
        let now = self.bus.now_us();
        let lost = self.control != Control::Setup && now - self.moved_us > STUCK_US;
        let unread = !self.proven && self.sending && now - self.sent_us > FIRST_SEND_US;
        // Requests that never arrive look like a quiet host: until the port
        // has worked once, a few new starts find out.
        let quiet = !self.proven
            && self.counts.restarts < QUIET_RESTARTS
            && self.pipe.configured() != 0
            && !self.is_open()
            && now - self.moved_us > QUIET_HOST_US;
        if lost || unread || quiet {
            let mut report = Report::new();
            let _ = self.describe(&mut report);
            self.failure = Some(report);
            log.closed();
            self.restart();
        }
    }

    /// Leaves the bus and comes back, so the host starts over.
    fn restart(&mut self) {
        self.counts.restarts += 1;
        if !self.proven {
            self.way = (self.way + 1) % WAYS.len();
        }
        self.stop();
        self.bus.reset_phy();
        self.pipe.bus_reset();
        self.close();
        self.control = Control::Setup;
        self.moved_us = self.bus.now_us();
        while self.bus.now_us() - self.moved_us < AWAY_US {}
        // The controller was there before, so it is there now.
        let _ = self.start();
    }

    /// For the screen: what the port is doing.
    pub fn describe(&mut self, out: &mut dyn core::fmt::Write) -> core::fmt::Result {
        let c = self.counts;
        write!(
            out,
            "way={} open={} sending={} out={} resets={} restarts={} setups={} last={:02x?} {:?} cfg={}",
            self.way,
            self.is_open(),
            self.sending,
            c.sent,
            c.resets,
            c.restarts,
            c.setups,
            self.last_setup,
            self.control,
            self.pipe.configured()
        )?;
        for (name, reg) in [
            ("hw1", reg::GHWCFG1),
            ("hw3", reg::GHWCFG2 + 4),
            ("hw4", reg::GHWCFG2 + 8),
            ("int", reg::GINTSTS),
            ("dsts", reg::DSTS),
            ("dctl", reg::DCTL),
            ("daint", reg::DAINT),
            ("out0", reg::ctl(0, false)),
            ("size", reg::size(0, false)),
            ("oint", reg::int(0, false)),
            ("in0", reg::ctl(0, true)),
            ("iint", reg::int(0, true)),
            ("in3", reg::ctl(BULK_IN, true)),
            ("size3", reg::size(BULK_IN, true)),
            ("int3", reg::int(BULK_IN, true)),
            ("fifo3", reg::ctl(BULK_IN, true) + 0x18),
            ("rst", reg::GRSTCTL),
        ] {
            write!(out, " {name}={:x}", self.bus.read(reg))?;
        }
        Ok(())
    }

    fn endpoints(&mut self, log: &mut OutLog<'_>, sink: &mut dyn FnMut(&[u8])) {
        let which = self.bus.read(reg::DAINT);
        let mut pending = |ep: usize, input: bool| {
            if which & 1 << (ep + if input { 0 } else { 16 }) == 0 {
                return 0;
            }
            let int = reg::int(ep, input);
            let bits = self.bus.read(int);
            self.bus.write(int, bits);
            bits
        };
        let control_in = pending(0, true);
        let control_out = pending(0, false);
        let bulk_out = pending(BULK_OUT, false);
        let bulk_in = pending(BULK_IN, true);
        pending(NOTIFY, true);
        if (control_in | control_out) != 0 {
            self.moved_us = self.bus.now_us();
        }
        if control_in & DONE != 0 {
            self.control_sent();
        }
        if control_out & SETUP != 0 {
            self.setup();
        } else if control_out & DONE != 0 {
            self.control_received();
        }
        if bulk_out & DONE != 0 {
            // As with SETUP: the last bytes may still be on their way.
            let start = self.bus.now_us();
            while self.bus.now_us() - start < 3 {}
            self.take_bulk(true, sink);
        }
        if bulk_in & DONE != 0 && self.sending {
            self.sending = false;
            self.proven = true;
            log.delivered();
        }
    }
}
