//! The driver against a model of the controller and a host.

use super::dwc2::{reg, Buf, Bus, Dwc2, NoController, BULK_IN, BULK_IN_LEN, BULK_OUT_LEN};
use super::dwc2::{DONE, EP_ENABLE, INT_ENUMERATED, INT_RESET, SETUP, SOFT_DISCONNECT, STALL};
use std::collections::HashMap;
use usb_acm::link::OutLog;
use usb_acm::Descriptors;

const NAK_CLEARED: u32 = 1 << 26;
const ID: u32 = 0x4F54_280A;

struct Model {
    regs: HashMap<usize, u32>,
    buffers: HashMap<u32, Vec<u8>>,
    us: u64,
}

fn number(buf: Buf) -> u32 {
    0x1_0000_00 * (buf as u32 + 1)
}

impl Model {
    fn new(id: u32) -> Self {
        let size = |buf| match buf {
            Buf::BulkOut => BULK_OUT_LEN,
            Buf::BulkIn => BULK_IN_LEN,
            _ => 512,
        };
        let buffers = [Buf::BulkOut, Buf::BulkIn, Buf::ControlIn, Buf::ControlOut];
        Self {
            regs: HashMap::from([(reg::GSNPSID, id), (reg::GHWCFG2, 1 << 6)]),
            buffers: buffers.map(|b| (number(b), vec![0; size(b)])).into(),
            us: 0,
        }
    }

    fn get(&self, reg: usize) -> u32 {
        self.regs.get(&reg).copied().unwrap_or(0)
    }

    fn pending(&self) -> u32 {
        (0..16)
            .map(|bit| {
                let (int, mask) = (reg::int(bit % 8, bit < 8), [reg::DOEPMSK, reg::DIEPMSK]);
                let on = self.get(int) & self.get(mask[usize::from(bit < 8)]) != 0;
                u32::from(on) << (bit % 8 + if bit < 8 { 0 } else { 16 })
            })
            .sum::<u32>()
            & self.get(reg::DAINTMSK)
    }

    fn raise(&mut self, reg: usize, bits: u32) {
        *self.regs.entry(reg).or_default() |= bits;
    }
}

impl Bus for Model {
    fn read(&mut self, reg: usize) -> u32 {
        self.us += 1;
        match reg {
            reg::DAINT => self.pending(),
            reg::GINTSTS => {
                let ep = self.pending();
                self.get(reg) | u32::from(ep & 0xFFFF != 0) << 18 | u32::from(ep >> 16 != 0) << 19
            }
            reg::GRSTCTL => 1 << 31,
            _ => self.get(reg),
        }
    }

    fn write(&mut self, reg: usize, value: u32) {
        let old = self.get(reg);
        let endpoint = reg >= 0x900;
        let new = match reg {
            reg::GINTSTS => old & !value,
            reg::GRSTCTL => value & !1,
            reg::DCTL => {
                if value & 1 << 9 != 0 {
                    self.raise(reg::GINTSTS, 1 << 7);
                }
                value & !(3 << 9)
            }
            _ if endpoint && reg % 0x20 == 8 => old & !value,
            _ if endpoint && reg % 0x20 == 0 && value & 1 << 30 != 0 => {
                self.raise(reg + 8, 2);
                value & !(EP_ENABLE | 1 << 30)
            }
            _ => value,
        };
        self.regs.insert(reg, new);
    }

    fn now_us(&mut self) -> u64 {
        self.us += 1;
        self.us
    }

    fn address(&self, buf: Buf) -> u32 {
        number(buf)
    }

    fn send(&mut self, buf: Buf, fill: &mut dyn FnMut(&mut [u8]) -> usize) -> usize {
        fill(self.buffers.get_mut(&number(buf)).unwrap())
    }

    fn lend(&mut self, _: Buf) {}

    fn received(&mut self, buf: Buf, from: usize, to: usize) -> &[u8] {
        &self.buffers[&number(buf)][from..to]
    }

    fn reset_phy(&mut self) {}
    fn connect(&mut self) {}
}

struct Host {
    device: Dwc2<Model>,
    log: OutLog<'static>,
    typed: Vec<u8>,
}

impl Host {
    fn new() -> Self {
        let mut device = Dwc2::new(
            Model::new(ID),
            Descriptors::test_device().with_bulk_in(0x83),
        );
        device.start().unwrap();
        assert_eq!(device.bus.get(reg::DCTL) & SOFT_DISCONNECT, 0);
        let mut host = Self {
            device,
            log: OutLog::new(Vec::leak(vec![0; 65536]), 0),
            typed: Vec::new(),
        };
        host.reset();
        host
    }

    fn poll(&mut self) {
        let typed = &mut self.typed;
        self.device
            .poll(&mut self.log, &mut |bytes| typed.extend(bytes));
    }

    fn reset(&mut self) {
        self.device.bus.raise(reg::GINTSTS, INT_RESET);
        self.poll();
        self.device.bus.raise(reg::GINTSTS, INT_ENUMERATED);
        self.poll();
        assert!(self.enabled(0, false));
    }

    fn enabled(&self, ep: usize, input: bool) -> bool {
        self.device.bus.get(reg::ctl(ep, input)) & EP_ENABLE != 0
    }

    /// The host sends one transfer's worth of packets to an OUT endpoint. The
    /// transfer ends on a short packet or when it is full.
    fn out(&mut self, ep: usize, bytes: &[u8], packet: usize, setup: bool) {
        let bus = &mut self.device.bus;
        assert!(bus.get(reg::ctl(ep, false)) & EP_ENABLE != 0, "not armed");
        let size = bus.get(reg::size(ep, false));
        let room = (size & 0x7FFFF) as usize;
        assert!(bytes.len() <= room);
        let full = BULK_OUT_LEN.max(room);
        let at = if ep == 0 { 0 } else { full - room };
        let dma = bus.get(reg::dma(ep, false));
        bus.buffers.get_mut(&dma).unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
        let left = room - bytes.len();
        bus.write(reg::size(ep, false), left as u32);
        if setup {
            // A new question ends an old stall.
            for input in [true, false] {
                let ctl = bus.get(reg::ctl(0, input));
                bus.write(reg::ctl(0, input), ctl & !STALL & !EP_ENABLE);
            }
            bus.raise(reg::int(0, false), SETUP);
        } else if left == 0 || !bytes.len().is_multiple_of(packet) || bytes.is_empty() {
            let ctl = bus.get(reg::ctl(ep, false));
            bus.write(reg::ctl(ep, false), ctl & !EP_ENABLE);
            bus.raise(reg::int(ep, false), DONE);
        }
        self.poll();
    }

    /// Takes the transfer that an IN endpoint offers.
    fn take(&mut self, ep: usize) -> Option<Vec<u8>> {
        if !self.enabled(ep, true) {
            return None;
        }
        let bus = &mut self.device.bus;
        let ctl = bus.get(reg::ctl(ep, true));
        assert!(ctl & NAK_CLEARED != 0);
        let size = bus.get(reg::size(ep, true));
        let len = (size & 0x7FFFF) as usize;
        let packet = if ep == 0 { 64 } else { 512 };
        assert_eq!((size >> 19) as usize, len.div_ceil(packet).max(1));
        let bytes = bus.buffers[&bus.get(reg::dma(ep, true))][..len].to_vec();
        bus.write(reg::ctl(ep, true), ctl & !EP_ENABLE & !NAK_CLEARED);
        bus.raise(reg::int(ep, true), DONE);
        self.poll();
        Some(bytes)
    }

    /// A control request with data to the host; `None` when it was refused.
    fn ask(&mut self, setup: [u8; 8]) -> Option<Vec<u8>> {
        self.out(0, &setup, 64, true);
        if self.device.bus.get(reg::ctl(0, true)) & STALL != 0 {
            return None;
        }
        let wanted = usize::from(u16::from_le_bytes([setup[6], setup[7]]));
        let mut all = Vec::new();
        while all.len() < wanted {
            let part = self.take(0).unwrap();
            let short = part.is_empty() || !part.len().is_multiple_of(64);
            all.extend(part);
            if short {
                break;
            }
        }
        assert!(!self.enabled(0, true));
        self.out(0, &[], 64, false);
        Some(all)
    }

    fn tell(&mut self, setup: [u8; 8]) {
        self.out(0, &setup, 64, true);
        assert_eq!(self.take(0), Some(vec![]));
        assert!(self.enabled(0, false));
    }

    fn open(&mut self) {
        self.tell([0, 5, 9, 0, 0, 0, 0, 0]);
        assert_eq!(self.device.bus.get(reg::DCFG) >> 4 & 0x7F, 9);
        self.tell([0, 9, 1, 0, 0, 0, 0, 0]);
        // Line coding, then DTR.
        self.out(0, &[0x21, 0x20, 0, 0, 0, 0, 7, 0], 64, true);
        if self.device.bus.get(reg::ctl(0, true)) & STALL == 0 {
            self.out(0, &[0, 0xC2, 1, 0, 0, 0, 8], 64, false);
            assert_eq!(self.take(0), Some(vec![]));
        }
        self.tell([0x21, 0x22, 3, 0, 0, 0, 0, 0]);
        assert!(self.device.is_open());
    }
}

#[test]
fn a_host_finds_the_port_and_reads_the_kept_text() {
    let mut host = Host::new();
    host.log.push(b"BMLLM: boot\n");
    let device = host.ask([0x80, 6, 0, 1, 0, 0, 64, 0]).unwrap();
    assert_eq!(device.len(), 18);
    assert_eq!(device[8..12], [0x09, 0x12, 1, 0]);
    let config = host.ask([0x80, 6, 0, 2, 0, 0, 255, 0]).unwrap();
    assert_eq!(config.len(), usize::from(config[2]));
    // Only as much as asked for.
    assert_eq!(host.ask([0x80, 6, 0, 2, 0, 0, 9, 0]).unwrap(), config[..9]);
    assert_eq!(host.ask([0x80, 6, 0, 0x0F, 0, 0, 255, 0]), None);
    // The port works on after the refusal.
    assert_eq!(host.ask([0x80, 6, 0, 1, 0, 0, 18, 0]).unwrap(), device);
    assert_eq!(host.take(BULK_IN), None);
    host.open();
    assert_eq!(host.take(BULK_IN).unwrap(), b"BMLLM: boot\n");
    assert_eq!(host.take(BULK_IN), None);
    assert_eq!(host.device.counts.sent, 12);
}

#[test]
fn text_that_fills_its_packets_gets_an_empty_one_after_it() {
    let mut host = Host::new();
    host.open();
    let text: Vec<u8> = (0..BULK_IN_LEN + 512)
        .map(|i| b'a' + (i % 23) as u8)
        .collect();
    host.log.push(&text);
    host.poll();
    let mut got = Vec::new();
    let mut empty = 0;
    while let Some(part) = host.take(BULK_IN) {
        empty += usize::from(part.is_empty());
        got.extend(part);
    }
    assert_eq!(got, text);
    assert!(empty >= 1);
}

#[test]
fn takes_long_files_and_unfinished_writes() {
    let mut host = Host::new();
    host.open();
    // A whole number of packets, no end mark: passed on after a quiet moment.
    let part = vec![7; 1024];
    host.out(2, &part, 512, false);
    for _ in 0..100 {
        host.poll();
    }
    assert_eq!(host.typed, part);
    host.out(2, b"end", 512, false);
    assert_eq!(host.typed.len(), 1027);
    assert_eq!(host.typed[1024..], *b"end");
    host.typed.clear();
    let file: Vec<u8> = (0..3 * BULK_OUT_LEN + 100).map(|i| (i / 7) as u8).collect();
    for part in file.chunks(BULK_OUT_LEN) {
        host.out(2, part, 512, false);
    }
    assert_eq!(host.typed, file);
    assert_eq!(host.device.counts.received, 1027 + file.len() as u64);
}

#[test]
fn a_pulled_cable_and_a_new_host() {
    let mut host = Host::new();
    host.open();
    host.log.push(b"lost on the way");
    host.poll();
    assert!(host.enabled(BULK_IN, true));
    host.reset();
    assert!(!host.device.is_open());
    assert!(!host.enabled(BULK_IN, true) && !host.enabled(2, false));
    host.open();
    assert_eq!(host.take(BULK_IN).unwrap(), b"lost on the way");
    host.out(2, b"hi\n", 512, false);
    assert_eq!(host.typed, b"hi\n");
    // A question in the middle of an answer starts over.
    host.out(0, &[0x80, 6, 0, 1, 0, 0, 18, 0], 64, true);
    host.device.bus.raise(reg::int(0, false), 0);
    let ctl = host.device.bus.get(reg::ctl(0, false));
    host.device.bus.write(reg::ctl(0, false), ctl | EP_ENABLE);
    host.device.bus.write(reg::size(0, false), 64);
    assert_eq!(host.ask([0x80, 6, 0, 1, 0, 0, 18, 0]).unwrap().len(), 18);
}

#[test]
fn says_when_there_is_no_controller() {
    let mut device = Dwc2::new(Model::new(0), Descriptors::test_device());
    assert_eq!(device.start(), Err(NoController(0)));
}

#[test]
fn a_lost_request_does_not_end_the_port() {
    let mut host = Host::new();
    host.open();
    // The host asks, and never takes the answer.
    host.out(0, &[0x80, 0, 0, 0, 0, 0, 2, 0], 64, true);
    assert!(!host.enabled(0, false));
    host.poll();
    assert_eq!(host.device.counts.restarts, 0);
    host.device.bus.us += 1_100_000;
    host.poll();
    assert_eq!(host.device.counts.restarts, 1);
    assert!(!host.device.is_open());
    assert_eq!(host.device.bus.get(reg::DCTL) & SOFT_DISCONNECT, 0);
    host.reset();
    host.open();
    host.log.push(b"back");
    host.poll();
    assert_eq!(host.take(BULK_IN).unwrap(), b"back");
    // A port at rest stays.
    host.device.bus.us += 9_000_000;
    host.poll();
    assert_eq!(host.device.counts.restarts, 1);
}

#[test]
fn text_that_never_leaves_makes_it_try_another_way() {
    let mut host = Host::new();
    host.log.push(b"hello");
    for restarts in 1..=5 {
        host.open();
        assert!(host.enabled(BULK_IN, true));
        host.device.bus.us += 2_100_000;
        host.poll();
        assert_eq!(host.device.counts.restarts, restarts);
        let report = host.device.failure.take().unwrap();
        assert!(report.text().contains("open=true sending=true"));
        host.reset();
    }
    host.open();
    assert_eq!(host.take(BULK_IN).unwrap(), b"hello");
    // Now it works, and a host that is slow to read is no failure.
    host.log.push(b"more");
    host.poll();
    host.device.bus.us += 60_000_000;
    host.poll();
    assert_eq!(host.device.counts.restarts, 5);
}

#[test]
fn a_host_that_never_opens_gets_a_few_new_starts_only() {
    let mut host = Host::new();
    for _ in 0..20 {
        host.tell([0, 9, 1, 0, 0, 0, 0, 0]);
        host.device.bus.us += 16_000_000;
        host.poll();
        host.reset();
    }
    assert_eq!(host.device.counts.restarts, 12);
}

#[test]
fn only_a_port_that_stays_in_use_is_jammed() {
    let jam = super::Jam::default();
    // Always in use when the tick comes, but by one short use after another.
    assert!((0..5000).all(|turn| !jam.is_jammed(turn)));
    let jammed: Vec<_> = (1..=1200).filter(|_| jam.is_jammed(4999)).collect();
    assert_eq!(jammed, [500, 1000]);
    assert!(!jam.is_jammed(5000));
}
