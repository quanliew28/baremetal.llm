//! A simulated QCA6390 for the start part: BHI, BHIE, the MHI rings, QRTR and
//! a WLFW firmware that answers, misbehaves, is silent or crashes. The images
//! are made up.

use std::cell::{RefCell, RefMut};
use std::collections::{BTreeMap, VecDeque};
use std::rc::Rc;
use std::string::String;
use std::vec;
use std::vec::Vec;

use crate::mhi::*;
use crate::qrtr::sim as peer;
use crate::wlfw::tlv::{Message, Writer, INDICATION, RESPONSE};
use crate::wlfw::{self, Firmware, Host, Wlfw};
use crate::{Arena, Bus, Control, Error, Memory};

pub const BASE: u32 = 0xa000_0000;
const LEN: usize = 24 << 20;
const BHI: u32 = 0x100;
const BHIE: u32 = 0x224;
const CHDB: u32 = 0x300;
const ERDB: u32 = 0x700;

/// What goes wrong.
#[derive(Clone, Default)]
pub struct Faults {
    pub link_down: bool,
    pub bhi_refuses: bool,
    pub bhi_silent: bool,
    pub bhie_silent: bool,
    pub no_mission: bool,
    pub no_service: bool,
    pub command_refused: bool,
    /// A request never answered.
    pub silent_at: Option<u16>,
    /// A request answered with an error.
    pub refuse: Option<u16>,
    /// Crashes on seeing this request.
    pub crash_at: Option<u16>,
    pub crash_rddm: bool,
    /// Writes an event ring pointer outside the ring.
    pub bad_pointer: bool,
    pub asks: Option<Vec<u32>>,
    pub off_silent: bool,
}

#[derive(Default)]
pub struct Seen {
    pub sbl: Vec<u8>,
    pub image: Vec<u8>,
    pub files: BTreeMap<u8, Vec<u8>>,
    pub m3: Vec<u8>,
    pub shadow: usize,
    pub modes: Vec<u32>,
    pub segments: Vec<(u64, u32)>,
    pub packets: u32,
}

pub struct Chip {
    pub faults: Faults,
    pub seen: Seen,
    pub mem: Vec<u8>,
    regs: BTreeMap<u32, u32>,
    pub now: u64,
    pub fault: Option<(u32, u64)>,
    m3_wanted: Vec<u8>,
    /// Elements taken from the command, TX and RX rings.
    taken: [u32; 3],
    events: [VecDeque<(u64, u32, u32)>; 2],
    inbound: VecDeque<Vec<u8>>,
    greeted: bool,
}

impl Chip {
    pub fn shared(faults: Faults, m3: &[u8]) -> Shared {
        let chip = Chip {
            faults,
            seen: Seen::default(),
            mem: vec![0xa5; LEN],
            regs: first_registers(),
            now: 1000,
            fault: None,
            m3_wanted: m3.to_vec(),
            taken: [0; 3],
            events: Default::default(),
            inbound: VecDeque::new(),
            greeted: false,
        };
        Shared(Rc::new(RefCell::new(chip)), None)
    }

    /// As after a reset and a new start; what goes wrong stays.
    pub fn reset(&mut self) {
        self.seen = Seen::default();
        self.mem.fill(0);
        self.regs = first_registers();
        self.fault = None;
        self.taken = [0; 3];
        self.events = Default::default();
        self.inbound.clear();
        self.greeted = false;
    }

    /// A register of the rings.
    pub fn register(&self, at: u32) -> u32 {
        self.reg(at)
    }

    pub fn set_register(&mut self, at: u32, value: u32) {
        self.set(at, value);
    }

    /// Every register written or read as it stands.
    pub fn registers(&self) -> BTreeMap<u32, u32> {
        self.regs.clone()
    }

    fn reg(&self, at: u32) -> u32 {
        self.regs.get(&at).copied().unwrap_or(0)
    }

    fn set(&mut self, at: u32, v: u32) {
        self.regs.insert(at, v);
    }

    fn slice(&self, at: u64, len: usize) -> &[u8] {
        let off = (at - u64::from(BASE)) as usize;
        &self.mem[off..off + len]
    }

    fn get32(&self, at: u32) -> u32 {
        u32::from_le_bytes(self.slice(at.into(), 4).try_into().unwrap())
    }

    fn get64(&self, at: u32) -> u64 {
        u64::from_le_bytes(self.slice(at.into(), 8).try_into().unwrap())
    }

    fn put(&mut self, at: u32, data: &[u8]) {
        let off = (at - BASE) as usize;
        self.mem[off..off + data.len()].copy_from_slice(data);
    }

    pub fn crash(&mut self) {
        if self.faults.crash_rddm {
            self.set(BHI + BHI_EXECENV, EE_RDDM);
        } else {
            self.set(STATUS, STATE_SYS_ERR << 8 | STATUS_SYSERR);
            self.event(0, 0, STATE_SYS_ERR << 24, TYPE_STATE_EVENT << 16);
        }
    }

    fn event(&mut self, ring: usize, ptr: u64, d0: u32, d1: u32) {
        self.events[ring].push_back((ptr, d0, d1));
    }

    /// Writes waiting events and delivers waiting packets, as far as the host
    /// has given room.
    fn pump(&mut self) {
        self.deliver();
        let ctxts = self.reg(ECABAP);
        if ctxts == 0 {
            return;
        }
        for r in 0..2 {
            let ctx = ctxts + r as u32 * CONTEXT;
            let base = self.get64(ctx + CTX_RBASE);
            let len = self.get64(ctx + CTX_RLEN);
            while !self.events[r].is_empty() {
                let rp = self.get64(ctx + CTX_RP);
                if rp == self.get64(ctx + CTX_WP) {
                    break;
                }
                let (ptr, d0, d1) = self.events[r].pop_front().unwrap();
                let mut e = [0; 16];
                e[..8].copy_from_slice(&ptr.to_le_bytes());
                e[8..12].copy_from_slice(&d0.to_le_bytes());
                e[12..].copy_from_slice(&d1.to_le_bytes());
                self.put(rp as u32, &e);
                let mut next = rp + 16;
                if next == base + len {
                    next = base;
                }
                if self.faults.bad_pointer && r == 1 {
                    next = base + len + 16;
                }
                self.put(ctx + CTX_RP, &next.to_le_bytes());
            }
        }
    }

    /// The channel context, and the element `taken` of its ring if the host's
    /// write pointer is past it.
    fn next_element(&mut self, ctx: u32, which: usize) -> Option<(u32, u64, u32)> {
        let base = self.get64(ctx + CTX_RBASE);
        let n = self.get64(ctx + CTX_RLEN) / 16;
        let at = base + u64::from(self.taken[which]) % n * 16;
        if at == self.get64(ctx + CTX_WP) {
            return None;
        }
        self.taken[which] += 1;
        let ptr = self.get64(at as u32);
        let len = self.get32(at as u32 + 8);
        Some((at as u32, ptr, len))
    }

    fn deliver(&mut self) {
        let channels = self.reg(CCABAP);
        if channels == 0 {
            return;
        }
        let ctx = channels + CH_RX * CONTEXT;
        while !self.inbound.is_empty() {
            let Some((at, buffer, room)) = self.next_element(ctx, 2) else {
                return;
            };
            let packet = self.inbound.pop_front().unwrap();
            assert!(packet.len() <= room as usize);
            self.put(buffer as u32, &packet);
            self.event(
                1,
                at.into(),
                CC_EOT << 24 | packet.len() as u32,
                CH_RX << 24 | TYPE_TX_EVENT << 16,
            );
        }
    }

    fn write(&mut self, at: u32, value: u32) {
        self.set(at, value);
        match at {
            CTRL if value & CTRL_RESET != 0 => {
                self.set(CTRL, 0);
                self.set(STATUS, 0);
                self.set(CCABAP, 0);
                self.set(ECABAP, 0);
                self.events = Default::default();
                self.inbound.clear();
            }
            CTRL if (value & CTRL_STATE) >> 8 == STATE_M0 => {
                self.set(STATUS, STATUS_READY | STATE_M0 << 8);
                self.set(BHI + BHI_EXECENV, EE_SBL);
                self.event(0, 0, STATE_M0 << 24, TYPE_STATE_EVENT << 16);
                self.event(0, 0, EE_SBL << 24, TYPE_EE_EVENT << 16);
            }
            a if a == BHI + BHI_IMGTXDB => self.first_image(),
            a if a == BHIE + BHIE_TXVECDB && value != 0 => self.whole_image(value),
            CRDB => self.commands(),
            a if a == CHDB + CH_TX * 8 => self.outbound(),
            _ => {}
        }
        self.pump();
    }

    fn first_image(&mut self) {
        if self.faults.bhi_silent {
            return;
        }
        if self.faults.bhi_refuses {
            self.set(BHI + BHI_ERRCODE, 0x77);
            self.set(BHI + BHI_STATUS, 3 << 30);
            return;
        }
        let at = self.reg(BHI + BHI_IMGADDR);
        let size = self.reg(BHI + BHI_IMGSIZE) as usize;
        self.seen.sbl = self.slice(at.into(), size).to_vec();
        self.set(BHI + BHI_STATUS, 2 << 30);
        self.set(STATUS, STATUS_READY | 1 << 8);
    }

    fn whole_image(&mut self, sequence: u32) {
        if self.faults.bhie_silent {
            return;
        }
        let table = self.reg(BHIE + BHIE_TXVECADDR);
        let entries = self.reg(BHIE + BHIE_TXVECSIZE) / 16;
        let mut image = Vec::new();
        for i in 0..entries {
            let at = self.get64(table + i * 16);
            let size = self.get64(table + i * 16 + 8) as usize;
            image.extend_from_slice(self.slice(at, size));
        }
        self.seen.image = image;
        self.set(BHIE + BHIE_TXVECSTATUS, 2 << 30 | sequence);
        if !self.faults.no_mission {
            self.set(BHI + BHI_EXECENV, EE_AMSS);
            self.set(VERSION, 0x0100_0000);
            self.event(0, 0, EE_AMSS << 24, TYPE_EE_EVENT << 16);
        }
    }

    fn commands(&mut self) {
        let ctx = self.reg(CRCBAP);
        while let Some((at, _, _)) = self.next_element(ctx, 0) {
            let dword1 = self.get32(at + 12);
            assert_eq!((dword1 >> 16) & 0xff, TYPE_START_CHAN);
            let code = if self.faults.command_refused {
                0x11
            } else {
                CC_SUCCESS
            };
            self.event(0, at.into(), code << 24, TYPE_COMMAND_EVENT << 16);
        }
    }

    fn outbound(&mut self) {
        let ctx = self.reg(CCABAP) + CH_TX * CONTEXT;
        while let Some((at, buffer, len)) = self.next_element(ctx, 1) {
            let packet = self.slice(buffer, len as usize).to_vec();
            self.event(
                1,
                at.into(),
                CC_EOT << 24 | len,
                CH_TX << 24 | TYPE_TX_EVENT << 16,
            );
            self.packet(&packet);
        }
    }

    fn packet(&mut self, packet: &[u8]) {
        self.seen.packets += 1;
        let (kind, payload, confirm) = peer::read(packet).expect("a QRTR packet");
        match kind {
            2 if !self.greeted => {
                self.greeted = true;
                self.inbound.push_back(peer::hello());
                if !self.faults.no_service {
                    self.inbound.push_back(peer::server(true, 69, 0x101));
                }
            }
            1 => {
                if confirm {
                    self.inbound.push_back(peer::resume_tx());
                }
                self.request(&payload);
            }
            _ => {}
        }
    }

    fn reply(&mut self, m: Vec<u8>) {
        self.inbound.push_back(peer::data(&m, true));
    }

    fn indicate(&mut self, w: Writer) {
        self.reply(w.finish());
    }

    fn request(&mut self, bytes: &[u8]) {
        let m = Message::parse(bytes).expect("a QMI request");
        if self.faults.crash_at == Some(m.id) {
            return self.crash();
        }
        if self.faults.silent_at == Some(m.id) {
            return;
        }
        let ok = |result: u16, error: u16| {
            let mut v = result.to_le_bytes().to_vec();
            v.extend_from_slice(&error.to_le_bytes());
            Writer::new(RESPONSE, m.txn, m.id).item(2, &v)
        };
        if self.faults.refuse == Some(m.id) {
            return self.reply(ok(1, 90).finish());
        }
        let ind = |id| Writer::new(INDICATION, 0, id);
        match m.id {
            wlfw::HOST_CAP => {
                self.reply(ok(0, 0).finish());
                let asks = self
                    .faults
                    .asks
                    .clone()
                    .unwrap_or_else(|| vec![0x5e_0000, 0xd_8000]);
                let mut list = vec![asks.len() as u8];
                for (i, size) in asks.iter().enumerate() {
                    list.extend_from_slice(&size.to_le_bytes());
                    list.extend_from_slice(&[1u32, 4][i % 2].to_le_bytes());
                    list.push(0);
                }
                self.indicate(ind(wlfw::REQUEST_MEM).item(1, &list));
            }
            wlfw::RESPOND_MEM => {
                let mut r = m.get(1).unwrap();
                for _ in 0..r.u8().unwrap() {
                    let at = r.u64().unwrap();
                    let size = r.u32().unwrap();
                    r.u32().unwrap();
                    assert_eq!(r.u8(), Ok(0));
                    assert!(self.slice(at, size as usize).iter().all(|&b| b == 0));
                    self.seen.segments.push((at, size));
                }
                r.done().unwrap();
                self.reply(ok(0, 0).finish());
                self.indicate(ind(wlfw::MEM_READY));
            }
            wlfw::CAP => {
                let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
                let mut version = words(&[0x1016_046e]);
                version.push(2);
                version.extend_from_slice(b"ab");
                let w = ok(0, 0)
                    .item(0x10, &words(&[0, 0xb]))
                    .item(0x11, &words(&[0xff]))
                    .item(0x12, &words(&[0x400c_0200]))
                    .item(0x13, &version);
                self.reply(w.finish());
            }
            wlfw::FILE => {
                let mut kind = m.get(0x15).unwrap();
                let kind = kind.u8().unwrap();
                let mut data = m.get(0x13).unwrap();
                let n = usize::from(data.u16().unwrap());
                assert!(n <= 6144);
                let data = data.take(n).unwrap().to_vec();
                self.seen.files.entry(kind).or_default().extend(data);
                self.reply(ok(0, 0).finish());
            }
            wlfw::M3_INFO => {
                let at = m.get(1).unwrap().u64().unwrap();
                let size = m.get(2).unwrap().u32().unwrap() as usize;
                self.seen.m3 = self.slice(at, size).to_vec();
                assert_eq!(self.seen.m3, self.m3_wanted);
                self.reply(ok(0, 0).finish());
                self.indicate(ind(wlfw::INIT_DONE));
            }
            wlfw::WLAN_CFG => {
                let mut pipes = m.get(0x11).unwrap();
                assert_eq!(pipes.u8(), Ok(9));
                pipes.take(9 * 20).unwrap();
                pipes.done().unwrap();
                let mut services = m.get(0x12).unwrap();
                assert_eq!(services.u8(), Ok(14));
                services.take(14 * 12).unwrap();
                services.done().unwrap();
                self.seen.shadow = m.get(0x14).map_or(0, |mut r| usize::from(r.u8().unwrap()));
                self.reply(ok(0, 0).finish());
            }
            wlfw::WLAN_MODE => {
                let mode = m.get(1).unwrap().u32().unwrap();
                self.seen.modes.push(mode);
                if mode == 4 && self.faults.off_silent {
                    return;
                }
                self.reply(ok(0, 0).finish());
                if mode == 7 {
                    self.indicate(ind(wlfw::CAL_DONE));
                }
            }
            _ => self.reply(ok(0, 0).finish()),
        }
    }
}

/// The second part runs after time has passed: other parts of the chip.
#[derive(Clone)]
pub struct Shared(pub Rc<RefCell<Chip>>, pub Option<Rc<dyn Fn()>>);

impl Shared {
    pub fn chip(&self) -> RefMut<'_, Chip> {
        self.0.borrow_mut()
    }
}

impl Bus for Shared {
    fn read(&mut self, _: u32) -> u32 {
        0
    }
    fn write(&mut self, _: u32, _: u32) {}
    fn delay_us(&mut self, us: u32) {
        {
            let mut chip = self.chip();
            chip.now += u64::from(us);
            chip.pump();
        }
        if let Some(more) = &self.1 {
            more();
        }
    }
    fn now_us(&mut self) -> u64 {
        self.chip().now
    }
    fn supply(&mut self, _: &str, _: u32) -> bool {
        true
    }
    fn confine(&mut self) -> bool {
        true
    }
    fn release(&mut self) {}
    fn fault(&mut self) -> Option<(u32, u64)> {
        self.chip().fault.take()
    }
}

impl Memory for Shared {
    fn arena(&self) -> (u32, u32) {
        (BASE, LEN as u32)
    }
    fn read(&mut self, at: u32, out: &mut [u8]) {
        out.copy_from_slice(self.chip().slice(at.into(), out.len()));
    }
    fn write(&mut self, at: u32, data: &[u8]) {
        self.chip().put(at, data);
    }
}

impl crate::LinkRegs for Shared {
    fn read(&mut self, _: &mut impl Bus, offset: u32) -> u32 {
        let chip = self.chip();
        if chip.faults.link_down {
            u32::MAX
        } else {
            chip.reg(offset)
        }
    }
    fn write(&mut self, _: &mut impl Bus, offset: u32, value: u32) {
        self.chip().write(offset, value);
    }
}

fn first_registers() -> BTreeMap<u32, u32> {
    BTreeMap::from([
        (REG_LEN, 0x100),
        (VERSION, 0xdead_beef),
        (BHIOFF, BHI),
        (BHIEOFF, BHIE),
        (CHDBOFF, CHDB),
        (ERDBOFF, ERDB),
        (BHI + BHI_VERSION_MAJOR, 1),
    ])
}

fn bytes(n: usize, seed: u8) -> Vec<u8> {
    (0..n)
        .map(|i| (i as u8).wrapping_mul(31) ^ seed ^ (i >> 9) as u8)
        .collect()
}

pub struct Images {
    pub amss: Vec<u8>,
    pub m3: Vec<u8>,
    pub board: Vec<u8>,
    pub regdb: Vec<u8>,
}

impl Images {
    pub fn new() -> Images {
        let mut board = b"\x7fELF".to_vec();
        board.extend(bytes(60_000, 3));
        Images {
            amss: bytes(3 * 512 * 1024 + 100, 1),
            m3: bytes(0x411bc, 2),
            board,
            regdb: bytes(20_000, 4),
        }
    }
}

fn picks<'a, F: Fn(u32) -> Option<&'a [u8]>>(f: F) -> F {
    f
}

/// The host side of one start, over a simulated chip.
pub struct Run {
    pub bus: Shared,
    pub mem: Shared,
    pub link: Shared,
    pub arena: Arena,
    pub images: Images,
    pub control: Option<Control>,
    pub lines: Vec<String>,
}

impl Run {
    pub fn new(faults: Faults) -> Run {
        let images = Images::new();
        let chip = Chip::shared(faults, &images.m3);
        Run {
            bus: chip.clone(),
            mem: chip.clone(),
            link: chip.clone(),
            arena: Arena::new(&chip),
            images,
            control: None,
            lines: Vec::new(),
        }
    }

    /// Loads, then polls until the firmware is ready or calibrated.
    pub fn boot(&mut self, calibrated: bool) -> Result<(), Error> {
        self.with(|run, firmware, say| {
            run.control = Some(Control::start(
                &mut run.bus,
                &mut run.mem,
                &mut run.arena,
                &mut run.link,
                firmware,
                calibrated,
                say,
            )?);
            Ok(())
        })?;
        self.until(|w| w.ready())
    }

    fn with<T>(&mut self, f: impl FnOnce(&mut Run, &Firmware<'_>, &mut crate::Say<'_>) -> T) -> T {
        let images = core::mem::replace(
            &mut self.images,
            Images {
                amss: Vec::new(),
                m3: Vec::new(),
                board: Vec::new(),
                regdb: Vec::new(),
            },
        );
        let file = images.board.as_slice();
        let board = picks(move |id| (id == 0xff && !file.is_empty()).then_some(file));
        let firmware = Firmware {
            amss: &images.amss,
            m3: &images.m3,
            board: &board,
            regdb: Some(&images.regdb),
        };
        let mut lines = Vec::new();
        let out = f(self, &firmware, &mut |a| {
            lines.push(std::format!("{a}"));
        });
        self.lines.append(&mut lines);
        self.images = images;
        out
    }

    pub fn until(&mut self, done: impl Fn(&Wlfw) -> bool) -> Result<(), Error> {
        for _ in 0..200_000 {
            if done(&self.control.as_ref().unwrap().wlfw) {
                return Ok(());
            }
            self.with(|run, firmware, say| {
                run.control.as_mut().unwrap().poll(
                    &mut run.bus,
                    &mut run.mem,
                    &mut run.arena,
                    &mut run.link,
                    firmware,
                    say,
                )
            })?;
            self.bus.delay_us(1000);
        }
        panic!("neither done nor timed out");
    }

    pub fn command(
        &mut self,
        f: impl FnOnce(&mut Wlfw, &mut Host<'_, '_, '_, Shared>) -> Result<Vec<u8>, Error>,
    ) -> Result<(), Error> {
        self.with(|run, firmware, say| {
            let control = run.control.as_mut().unwrap();
            let now_us = run.bus.now_us();
            let mut host = Host {
                mem: &mut run.mem,
                arena: &mut run.arena,
                firmware,
                say,
                now_us,
            };
            let message = f(&mut control.wlfw, &mut host)?;
            control.send(&mut run.bus, &mut run.mem, &mut run.link, message)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fails(faults: Faults) -> Error {
        Run::new(faults).boot(false).expect_err("must fail")
    }

    #[test]
    fn the_firmware_starts_runs_and_stops() {
        let mut run = Run::new(Faults::default());
        run.boot(false).unwrap();
        {
            let chip = run.bus.chip();
            assert_eq!(chip.seen.sbl, run.images.amss[..512 * 1024]);
            assert_eq!(chip.seen.image, run.images.amss);
            assert_eq!(chip.seen.files[&4], run.images.regdb);
            assert_eq!(chip.seen.files[&1], run.images.board);
            assert_eq!(chip.seen.m3, run.images.m3);
            assert_eq!(chip.seen.segments.len(), 2);
            assert!(chip.seen.segments.iter().all(|s| s.0 % (1 << 20) == 0));
        }
        let target = run.control.as_ref().unwrap().wlfw.target();
        assert_eq!((target.board_id, target.fw_version), (0xff, 0x1016_046e));
        run.command(|w, h| w.run(h, &[0x100, 0x104, 0x108]))
            .unwrap();
        run.until(Wlfw::running).unwrap();
        assert_eq!(run.bus.chip().seen.shadow, 3);
        assert_eq!(run.bus.chip().seen.modes, [0]);
        run.command(|w, h| Ok(w.stop(h))).unwrap();
        run.until(Wlfw::stopped).unwrap();
        assert_eq!(run.bus.chip().seen.modes, [0, 4]);
        let Run {
            mut bus,
            mut link,
            control,
            lines,
            ..
        } = run;
        control
            .unwrap()
            .mhi
            .stop(&mut bus, &mut link, &mut |_| {})
            .unwrap();
        let log = lines.join("\n");
        for wanted in [
            "mission mode, environment 2",
            "board id 0xff",
            "firmware 0x1016046e",
            "firmware ready",
            "mission mode on",
        ] {
            assert!(log.contains(wanted), "{wanted} missing in\n{log}");
        }
    }

    #[test]
    fn calibration_is_asked_for_and_ends() {
        let mut run = Run::new(Faults::default());
        run.boot(false).unwrap();
        run.command(|w, h| w.calibrate(h)).unwrap();
        run.until(Wlfw::calibration_done).unwrap();
        assert_eq!(run.bus.chip().seen.modes, [7]);
    }

    #[test]
    fn an_unanswered_mode_off_is_not_an_error() {
        let mut run = Run::new(Faults {
            off_silent: true,
            ..Faults::default()
        });
        run.boot(true).unwrap();
        run.command(|w, h| w.run(h, &[])).unwrap();
        run.until(Wlfw::running).unwrap();
        run.command(|w, h| Ok(w.stop(h))).unwrap();
        run.until(Wlfw::stopped).unwrap();
    }

    #[test]
    fn loading_failures_are_told_apart() {
        let f = Faults::default;
        assert_eq!(
            fails(Faults {
                link_down: true,
                ..f()
            }),
            Error::Surprise {
                what: "BHI offset",
                found: u32::MAX
            }
        );
        assert_eq!(
            fails(Faults {
                bhi_refuses: true,
                ..f()
            }),
            Error::Refused {
                what: "first firmware image",
                code: 0x77
            }
        );
        assert_eq!(
            fails(Faults {
                bhi_silent: true,
                ..f()
            }),
            Error::Timeout("first firmware image")
        );
        assert_eq!(
            fails(Faults {
                bhie_silent: true,
                ..f()
            }),
            Error::Timeout("whole firmware image")
        );
        assert_eq!(
            fails(Faults {
                no_mission: true,
                ..f()
            }),
            Error::Timeout("mission mode")
        );
        assert_eq!(
            fails(Faults {
                command_refused: true,
                ..f()
            }),
            Error::Refused {
                what: "channel start",
                code: 0x11
            }
        );
        assert_eq!(
            fails(Faults {
                no_service: true,
                ..f()
            }),
            Error::Timeout("firmware's service")
        );
        assert_eq!(
            fails(Faults {
                bad_pointer: true,
                ..f()
            }),
            Error::Malformed("ring pointer")
        );
    }

    #[test]
    fn a_silent_or_refusing_firmware_ends_each_step() {
        let steps = [
            (wlfw::IND_REGISTER, "indication register"),
            (wlfw::HOST_CAP, "host capability"),
            (wlfw::RESPOND_MEM, "memory answer"),
            (wlfw::CAP, "capability"),
            (wlfw::M3_INFO, "M3 file"),
        ];
        for (id, what) in steps {
            let silent = Faults {
                silent_at: Some(id),
                ..Faults::default()
            };
            assert_eq!(fails(silent), Error::Timeout(what));
            let refusing = Faults {
                refuse: Some(id),
                ..Faults::default()
            };
            assert_eq!(fails(refusing), Error::Refused { what, code: 90 });
        }
        // A refused regdb is passed over, a refused board file is not.
        let e = fails(Faults {
            refuse: Some(wlfw::FILE),
            ..Faults::default()
        });
        assert_eq!(
            e,
            Error::Refused {
                what: "board file",
                code: 90
            }
        );
    }

    #[test]
    fn crashes_are_seen_at_any_time() {
        for rddm in [false, true] {
            let e = fails(Faults {
                crash_at: Some(wlfw::CAP),
                crash_rddm: rddm,
                ..Faults::default()
            });
            assert_eq!(e, Error::FirmwareGone);
        }
        let mut run = Run::new(Faults::default());
        run.boot(false).unwrap();
        run.bus.chip().crash();
        assert_eq!(run.until(Wlfw::running), Err(Error::FirmwareGone));
        assert_eq!(run.until(Wlfw::running), Err(Error::FirmwareGone));
        let mut run = Run::new(Faults::default());
        run.boot(false).unwrap();
        run.bus.chip().fault = Some((2, 0x1234));
        assert_eq!(
            run.until(Wlfw::running),
            Err(Error::Fault {
                status: 2,
                address: 0x1234
            })
        );
    }

    #[test]
    fn more_memory_than_the_arena_is_refused() {
        for asks in [vec![0x200_0000], vec![u32::MAX, u32::MAX]] {
            let e = fails(Faults {
                asks: Some(asks),
                ..Faults::default()
            });
            assert_eq!(e, Error::ArenaFull);
        }
        let none = Faults {
            asks: Some(vec![]),
            ..Faults::default()
        };
        assert_eq!(fails(none), Error::Malformed("memory request"));
    }

    #[test]
    fn a_missing_board_file_stops_the_start() {
        let mut run = Run::new(Faults::default());
        run.images.board = Vec::new();
        assert_eq!(
            run.boot(false),
            Err(Error::Malformed("no board file for this board id"))
        );
    }

    #[test]
    fn many_packets_go_round_the_rings() {
        // More requests than the TX ring holds, so every index wraps.
        let mut run = Run::new(Faults::default());
        run.images.board.extend(bytes(200_000, 9));
        run.images.regdb = bytes(250_000, 8);
        run.boot(false).unwrap();
        assert!(run.bus.chip().seen.packets > 70);
        assert_eq!(run.bus.chip().seen.files[&4], run.images.regdb);
    }
}
