//! A simulated DWC3 controller and USB host for host tests of [`super::dwc3`].
//!
//! It models what the driver relies on: the registers it reads, endpoint
//! commands, one TRB per endpoint in real memory, and the event ring. It also
//! notes what no controller may be asked to do, in [`Sim::violations`]. It is
//! not the hardware: timing, the link and the PHY are not modelled.

extern crate std;

use std::alloc::{alloc_zeroed, Layout};
use std::cell::RefCell;
use std::collections::HashMap;
use std::vec::Vec;
use std::{boxed::Box, format, string::String, vec};

use block_device::MemBlockDevice;
use usb_acm::descriptors::NET_DATA_INTERFACE;
use usb_acm::ether::{FrameQueue, SLOT};
use usb_acm::link::OutLog;
use usb_acm::msc::{Bot, Config};
use usb_acm::{DeviceEventKind, EndpointEvent, EndpointEventKind, Event, Trb};

use super::dwc3::{Disk, Dwc3, Net, DISK_BUFFER, DMA_DISK_BYTES};

const EPS: usize = 12;
const DEPCMD0: u32 = 0xc80c;

#[derive(Default)]
pub struct Sim {
    regs: HashMap<u32, u32>,
    /// The address of the TRB of each endpoint with a transfer under way.
    pub active: [Option<u64>; EPS],
    /// Endpoint commands never finish.
    pub stuck: bool,
    write_at: u32,
    pub violations: Vec<String>,
}

std::thread_local! {
    static SIM: RefCell<Sim> = RefCell::new(Sim::default());
}

pub fn with<R>(f: impl FnOnce(&mut Sim) -> R) -> R {
    SIM.with(|s| f(&mut s.borrow_mut()))
}

pub fn read(off: u32) -> u32 {
    with(|s| s.read(off))
}

pub fn write(off: u32, value: u32) {
    with(|s| s.write(off, value))
}

const GSNPSID: u32 = 0xc120;
const DCTL: u32 = 0xc704;
const DSTS: u32 = 0xc70c;
const GEVNTADRLO: u32 = 0xc400;
const GEVNTADRHI: u32 = 0xc404;
const GEVNTSIZ: u32 = 0xc408;
pub const GEVNTCOUNT: u32 = 0xc40c;

fn trb_at(address: u64) -> Trb {
    let mut bytes = [0u8; 16];
    // SAFETY: the driver gave this address inside its pool, which outlives the
    // test.
    unsafe { core::ptr::copy(address as *const u8, bytes.as_mut_ptr(), 16) };
    Trb::decode(&bytes)
}

impl Sim {
    fn read(&mut self, off: u32) -> u32 {
        let stored = self.regs.get(&off).copied().unwrap_or(0);
        match off {
            DSTS => {
                // Halted whenever RUN_STOP is clear.
                let halted = self.read(DCTL) & (1 << 31) == 0;
                stored | u32::from(halted) << 22
            }
            _ => stored,
        }
    }

    fn write(&mut self, off: u32, value: u32) {
        match off {
            DCTL => {
                // A core soft reset is over at once and ends every transfer.
                if value & (1 << 30) != 0 {
                    self.active = [None; EPS];
                    self.write_at = 0;
                    self.regs.insert(GEVNTCOUNT, 0);
                }
                self.regs.insert(off, value & !(1 << 30));
            }
            GEVNTCOUNT => {
                let count = self.read(GEVNTCOUNT);
                self.regs.insert(off, count.saturating_sub(value));
            }
            _ if off >= DEPCMD0 && (off - DEPCMD0).is_multiple_of(0x10) => {
                let ep = ((off - DEPCMD0) / 0x10) as usize;
                let done = if self.stuck {
                    value
                } else {
                    self.command(ep, value)
                };
                self.regs.insert(off, done);
            }
            _ => {
                self.regs.insert(off, value);
            }
        }
    }

    fn command(&mut self, ep: usize, value: u32) -> u32 {
        let done = value & !(1 << 10);
        match value & 0xf {
            // STARTTRANSFER
            0x06 => {
                let par0 = self.read(0xc808 + 0x10 * ep as u32);
                let par1 = self.read(0xc804 + 0x10 * ep as u32);
                if self.active[ep].is_some() {
                    self.violations.push(format!("start on busy endpoint {ep}"));
                }
                self.active[ep] = Some(u64::from(par0) << 32 | u64::from(par1));
                done | (ep as u32 + 1) << 16
            }
            // ENDTRANSFER
            0x08 => {
                if value >> 16 != ep as u32 + 1 && self.active[ep].is_some() {
                    self.violations
                        .push(format!("end of endpoint {ep} with a wrong resource"));
                }
                self.active[ep] = None;
                done
            }
            _ => done,
        }
    }

    pub fn event(&mut self, event: Event) {
        let size = self.read(GEVNTSIZ) & 0xffff;
        let base = u64::from(self.read(GEVNTADRHI)) << 32 | u64::from(self.read(GEVNTADRLO));
        if size == 0 || base == 0 {
            return;
        }
        let count = self.read(GEVNTCOUNT);
        if count + 4 > size {
            return;
        }
        let at = base + u64::from(self.write_at);
        // SAFETY: inside the event buffer the driver gave.
        unsafe { (at as *mut u32).write_volatile(event.encode()) };
        self.write_at = (self.write_at + 4) % size;
        self.regs.insert(GEVNTCOUNT, count + 4);
    }

    pub fn device(&mut self, kind: DeviceEventKind) {
        self.event(Event::Device(usb_acm::DeviceEvent { kind, info: 0 }));
    }

    pub fn endpoint(&mut self, ep: usize, kind: EndpointEventKind, status: u8) {
        self.event(Event::Endpoint(EndpointEvent {
            endpoint: ep as u8,
            kind,
            status,
            parameters: 0,
        }));
    }

    pub fn link(&mut self, state: u32) {
        let dsts = self.read(DSTS) & !(0xf << 18);
        self.regs.insert(DSTS, dsts | state << 18);
    }

    /// The transfer on `ep` ends with a bus error.
    pub fn bus_error(&mut self, ep: usize) {
        if self.active[ep].take().is_some() {
            self.endpoint(ep, EndpointEventKind::XferComplete, 1);
        }
    }

    /// The host is done with the transfer on `ep`: for OUT it sent `data`, for
    /// IN it takes what was offered. `None` with no transfer under way.
    pub fn complete(&mut self, ep: usize, data: &[u8]) -> Option<Vec<u8>> {
        let address = self.active[ep].take()?;
        let mut trb = trb_at(address);
        let size = trb.residual() as usize;
        let buffer = trb.buffer() as *mut u8;
        let input = ep & 1 != 0;
        let mut taken = Vec::new();
        let residual = if input {
            taken = vec![0; size];
            // SAFETY: the TRB's buffer of `size` bytes, inside the pool.
            unsafe { core::ptr::copy(buffer, taken.as_mut_ptr(), size) };
            0
        } else {
            let n = data.len().min(size);
            // SAFETY: as above; `n` is no more than the buffer's length.
            unsafe { core::ptr::copy(data.as_ptr(), buffer, n) };
            size - n
        };
        trb.ctrl &= !1;
        trb.size = residual as u32;
        let bytes = trb.encode();
        // SAFETY: the TRB's own 16 bytes.
        unsafe { core::ptr::copy(bytes.as_ptr(), address as *mut u8, 16) };
        self.endpoint(ep, EndpointEventKind::XferComplete, 0);
        Some(taken)
    }
}

/// A driver over a fresh controller, with serial port, network and disk.
pub fn device(id: u32) -> Box<Dwc3> {
    with(|s| {
        *s = Sim::default();
        s.regs.insert(GSNPSID, id);
        s.regs.insert(0xc140, 64 << 8);
        s.regs.insert(0xc144, 1 << 15);
        s.regs.insert(0xc14c, 16 << 12 | 8 << 18);
    });
    let layout = Layout::from_size_align(DMA_DISK_BYTES, 0x1_0000).unwrap();
    // SAFETY: the layout has a size; the pool is leaked, so it outlives every
    // address the simulated controller keeps.
    let pool = unsafe { alloc_zeroed(layout) };
    assert!(!pool.is_null());
    let leak = |n: usize| -> &'static mut [u8] { Box::leak(vec![0u8; n].into_boxed_slice()) };
    let queue = || {
        FrameQueue::new(
            Box::leak(vec![[0u8; SLOT]; 4].into_boxed_slice()),
            Box::leak(vec![0u16; 4].into_boxed_slice()),
        )
    };
    let disk = Disk::new(Bot::new(Config {
        max_transfer: DISK_BUFFER,
        ..Config::default()
    }));
    let mut d = Box::new(Dwc3::new(
        0,
        pool as usize,
        DMA_DISK_BYTES,
        OutLog::new(leak(16 * 1024), 7),
        Some(Net::new(queue(), queue())),
        Some(disk),
    ));
    d.bring_up(true).expect("bring up");
    let mut medium: Option<Box<dyn block_device::BlockDevice + Send>> =
        Some(Box::new(MemBlockDevice::new(leak(64 * 512), 512)));
    d.disk_attach(&mut medium);
    d
}

/// Polls until the events are used up.
pub fn run(d: &mut Dwc3) {
    for _ in 0..8 {
        d.poll();
    }
}

/// A control request without a data stage, as a host does it.
pub fn request(d: &mut Dwc3, kind: u8, request: u8, value: u16, index: u16) {
    let mut setup = [kind, request, 0, 0, 0, 0, 0, 0];
    setup[2..4].copy_from_slice(&value.to_le_bytes());
    setup[4..6].copy_from_slice(&index.to_le_bytes());
    run(d);
    assert!(with(|s| s.complete(0, &setup)).is_some(), "SETUP armed");
    run(d);
    with(|s| s.endpoint(1, EndpointEventKind::XferNotReady, 2));
    run(d);
    assert!(with(|s| s.complete(1, &[])).is_some(), "status stage");
    run(d);
}

/// Reset, address, configuration, an open port and the network on.
pub fn enumerate(d: &mut Dwc3) {
    with(|s| {
        s.link(0);
        s.device(DeviceEventKind::Reset);
        s.device(DeviceEventKind::ConnectDone);
    });
    run(d);
    request(d, 0x00, 5, 9, 0);
    request(d, 0x00, 9, 1, 0);
    request(d, 0x21, 0x22, 3, 0);
    request(d, 0x01, 11, 1, u16::from(NET_DATA_INTERFACE));
}

/// Everything the serial port has to say.
pub fn read_console(d: &mut Dwc3) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        run(d);
        match with(|s| s.complete(5, &[])) {
            Some(bytes) => out.extend(bytes),
            None => return out,
        }
    }
}
