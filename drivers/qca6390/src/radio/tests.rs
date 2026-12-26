//! The whole radio on a simulated phone: the start part's chip, the command
//! rings' chip and the data rings' chip over one arena, and the simulated
//! access point of `wlan` on the air. Names, keys and addresses are made up.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU64, Ordering};

use wlan::radio::{Radio as _, Status};
use wlan::rsn::Security;
use wlan::sim::{AccessPoint, Air, Setup, AP, NAME, PASSWORD, STA};
use wlan::Mac;
use wlan::{Password, Ssid};

use super::air::{self, Heard};
use super::{Log, Radio, Wire};
use crate::dp::desc::Encap;
use crate::dp::sim as data;
use crate::hal::{table, Regs, RingType};
use crate::sim::commands::Chip as Commands;
use crate::sim::start::{Chip as Firmware_, Faults, Images, Shared};
use crate::{Bus, Error, Firmware, Say};

/// The registers of the rings, in the start part's chip.
struct SimRegs(Shared);

impl Regs for SimRegs {
    fn read(&mut self, offset: u32) -> u32 {
        self.0.chip().register(offset)
    }
    fn write(&mut self, offset: u32, value: u32) {
        self.0.chip().set_register(offset, value);
    }
}

struct World {
    commands: Commands,
    data: Option<data::Chip>,
    ap: AccessPoint,
    /// Frames for the station's receive rings.
    to_host: VecDeque<Vec<u8>>,
    /// Data frames the station sent.
    out: Vec<Vec<u8>>,
    beacon_at: u64,
    timeout_at: u64,
    /// Packet numbers of the access point's protected frames.
    pn: u64,
    audible: bool,
    /// Commands the next start of the chip will not answer.
    mute: Vec<u32>,
    /// What the chip says its address is.
    own: Mac,
    ups: u32,
    downs: u32,
}

impl World {
    fn deliver(&mut self, replies: impl IntoIterator<Item = Air>) {
        for reply in replies {
            match reply {
                Air::Frame { bytes, decrypted } => {
                    let bytes = if decrypted {
                        self.pn += 1;
                        air::seal(&bytes, self.pn).unwrap()
                    } else {
                        bytes
                    };
                    self.commands.hear(self.ap.setup.mhz, &bytes);
                }
                Air::Eapol(bytes) => {
                    let mut frame = Vec::from(STA.0);
                    frame.extend(AP.0);
                    frame.extend([0x88, 0x8e]);
                    frame.extend(bytes);
                    self.to_host.push_back(frame);
                }
            }
        }
    }

    fn step(&mut self, shared: &Shared) {
        let mut regs = SimRegs(shared.clone());
        let mut mem = shared.clone();
        let mhz = self.ap.setup.mhz;
        self.commands.air = Some(match (self.audible, self.ap.beacon()) {
            (true, Air::Frame { bytes, .. }) => alloc::vec![(mhz, bytes)],
            _ => Vec::new(),
        });
        self.commands.run(&mut regs, &mut mem);
        for frame in core::mem::take(&mut self.commands.sent) {
            let clear = match air::heard(&frame, AP) {
                Heard::Clear(bytes) => bytes.to_vec(),
                Heard::Decrypted(bytes, _) => bytes,
                Heard::Dropped => panic!("the access point cannot read it"),
            };
            let replies = self.ap.receive_frame(&clear);
            self.deliver(replies);
        }
        let now = shared.clone().now_us() / 1000;
        if self.commands.tuned == Some(mhz) && self.audible && now >= self.beacon_at {
            self.beacon_at = now + 100;
            let beacon = self.ap.beacon();
            self.deliver([beacon]);
        }
        if now >= self.timeout_at {
            self.timeout_at = now + 500;
            let replies = self.ap.timeout();
            self.deliver(replies);
        }
        self.data_rings(shared);
    }

    /// The data rings' chip, once the host has announced its rings.
    fn data_rings(&mut self, shared: &Shared) {
        let mut mem = shared.clone();
        let registers = data::Registers(shared.0.borrow().registers());
        if self.data.is_none() {
            // Version, five rings and two statistics messages.
            if self.commands.htt.len() < 8 {
                return;
            }
            self.data = Some(learn(&self.commands.htt, registers));
            return;
        }
        let Some(chip) = &mut self.data else {
            return;
        };
        chip.regs = registers;
        chip.collect(&mut mem);
        chip.take_tx(&mut mem);
        let mut sent = Vec::new();
        while let Some(frame) = chip.tx.first().map(|f| f.bytes.clone()) {
            if !chip.complete(&mut mem, 0, false, true) {
                break;
            }
            sent.push(frame);
        }
        chip.serve_reo(&mut mem);
        for frame in sent {
            if frame[12..14] == [0x88, 0x8e] {
                let replies = self.ap.receive_eapol(&frame[14..]);
                self.deliver(replies);
            } else {
                self.out.push(frame);
            }
        }
        let Some(chip) = &mut self.data else {
            return;
        };
        while let Some(frame) = self.to_host.front() {
            let Some(buffers) = chip.write_frame(&mut mem, frame, data::good(Encap::Ethernet))
            else {
                break;
            };
            chip.route(&mut mem, 0, &buffers);
            self.to_host.pop_front();
        }
    }
}

/// The firmware rings from the messages that announce them, the others from
/// their registers.
fn learn(htt: &[Vec<u8>], registers: data::Registers) -> data::Chip {
    let word = |m: &[u8], n: usize| u32::from_le_bytes(m[4 * n..4 * n + 4].try_into().unwrap());
    let mut rings = Vec::new();
    let mut pointers = 0;
    for m in htt.iter().filter(|m| m[0] == 0xb) {
        let which = match (m[2], m[1]) {
            (5, _) => data::Which::RxRefill,
            (7, 1) => data::Which::RxdmaError(0),
            (7, 2) => data::Which::RxdmaError(1),
            _ => continue,
        };
        let entries = (word(m, 3) & 0xffff) / (word(m, 3) >> 16 & 0xff);
        rings.push((which, word(m, 1), entries));
        if which == data::Which::RxRefill {
            // The head pointer is in `hal`'s array, past the chip's words.
            let id = table::info(RingType::RxdmaBuf).first_id;
            pointers = word(m, 4) - table::RING_IDS * 4 - u32::from(id - table::FIRST_LMAC_ID) * 4;
        }
    }
    data::Chip::over(pointers, registers, &rings)
}

struct TestWire {
    world: Rc<RefCell<World>>,
}

impl Wire<Shared> for TestWire {
    type Link = Shared;

    fn up(&mut self, bus: &mut Shared, _msi: u32, _: &mut Say<'_>) -> Result<Shared, Error> {
        bus.chip().reset();
        let mut world = self.world.borrow_mut();
        world.commands = Commands::new();
        world.commands.mac = world.own;
        world.commands.mute = world.mute.clone();
        world.data = None;
        world.to_host.clear();
        world.ups += 1;
        if bus.chip().faults.link_down {
            // A link that fails cleans up after itself.
            world.downs += 1;
            return Err(Error::Timeout("link"));
        }
        Ok(bus.clone())
    }

    fn down(&mut self, _: &mut Shared, _: Shared) {
        self.world.borrow_mut().downs += 1;
    }
}

fn random(out: &mut [u8]) -> bool {
    static SEED: AtomicU64 = AtomicU64::new(12345);
    let mut x = SEED.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    for byte in out {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = (x >> 24) as u8;
    }
    true
}

struct Rig {
    radio: Radio<Shared, Shared, TestWire>,
    bus: Shared,
    world: Rc<RefCell<World>>,
    lines: Rc<RefCell<Vec<String>>>,
}

impl Rig {
    fn new(setup: Setup, faults: Faults) -> Rig {
        let images: &'static Images = Box::leak(Box::new(Images::new()));
        let board: &'static dyn Fn(u32) -> Option<&'static [u8]> = Box::leak(Box::new(move |id| {
            (id == 0xff).then_some(&images.board[..])
        }));
        let firmware = Firmware {
            amss: &images.amss,
            m3: &images.m3,
            board,
            regdb: Some(&images.regdb),
        };
        let world = Rc::new(RefCell::new(World {
            commands: Commands::new(),
            data: None,
            ap: AccessPoint::new(setup),
            to_host: VecDeque::new(),
            out: Vec::new(),
            beacon_at: 0,
            timeout_at: 0,
            pn: 0,
            audible: true,
            mute: Vec::new(),
            own: STA,
            ups: 0,
            downs: 0,
        }));
        let mut bus = Firmware_::shared(faults, &images.m3);
        let plain = bus.clone();
        let other = world.clone();
        bus.1 = Some(Rc::new(move || other.borrow_mut().step(&plain)));
        let lines = Rc::new(RefCell::new(Vec::new()));
        let said = lines.clone();
        let log: Log = Box::new(move |a| said.borrow_mut().push(alloc::format!("{a}")));
        let wire = TestWire {
            world: world.clone(),
        };
        let radio = Radio::new(bus.clone(), bus.clone(), wire, firmware, random, log);
        Rig {
            radio,
            bus,
            world,
            lines,
        }
    }

    fn joining(setup: Setup) -> Rig {
        let password = (setup.security != Security::Open).then_some(PASSWORD);
        let mut rig = Rig::new(setup, Faults::default());
        rig.on();
        rig.join(password);
        rig.wait(Status::Up, 20_000);
        rig
    }

    fn on(&mut self) {
        self.radio.turn_on(*b"DE");
        assert_eq!(
            self.radio.status(),
            Status::Idle,
            "{:#?}",
            self.lines.borrow()
        );
    }

    fn join(&mut self, password: Option<&[u8]>) {
        let password = password.map(|p| Password::new(p).unwrap());
        self.radio
            .join(Ssid::new(NAME).unwrap(), password, Security::Wpa2);
    }

    /// One turn of the main loop for each millisecond.
    fn run(&mut self, ms: u64) {
        for now in 0..ms {
            self.radio.poll(now);
            self.bus.delay_us(1000);
        }
    }

    fn wait(&mut self, wanted: Status, ms: u64) {
        for now in 0..ms {
            if self.radio.status() == wanted {
                return;
            }
            self.radio.poll(now);
            self.bus.delay_us(1000);
        }
        panic!(
            "{wanted:?} never, {:?}: {:#?}",
            self.radio.status(),
            self.lines.borrow()
        );
    }

    fn said(&self, what: &str) -> usize {
        self.lines
            .borrow()
            .iter()
            .filter(|l| l.contains(what))
            .count()
    }

    /// Data out and in over the link that is up.
    fn data_flows(&mut self, n: u8) {
        let mut out = Vec::from(AP.0);
        out.extend(STA.0);
        out.extend([0x08, 0x00]);
        out.extend([n; 60]);
        assert!(self.radio.send(&out), "{:#?}", self.lines.borrow());
        let mut back = Vec::from(STA.0);
        back.extend(AP.0);
        back.extend([0x08, 0x00]);
        back.extend([n ^ 0xff; 90]);
        self.world.borrow_mut().to_host.push_back(back.clone());
        self.run(20);
        assert_eq!(self.world.borrow().out.last(), Some(&out));
        let got: Vec<_> = core::iter::from_fn(|| self.radio.receive()).collect();
        assert_eq!(got, [back], "{:#?}", self.lines.borrow());
    }

    fn crash(&mut self) {
        self.bus.chip().crash();
        self.wait(Status::Failed("the Wi-Fi chip's firmware stopped"), 2_000);
        assert_eq!(self.radio.mac(), None);
        assert!(!self.radio.send(&[0; 60]));
        assert!(self.radio.receive().is_none() && self.radio.seen().is_empty());
        // Every call on a chip that is off is nothing.
        self.radio.scan();
        self.radio.leave();
        self.radio.poll(0);
        let world = self.world.borrow();
        assert_eq!(world.ups, world.downs);
    }
}

#[test]
fn on_scan_off_and_again() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    let bus = rig.bus.clone();
    let mut lines = Vec::new();
    let done = super::trial_restart(
        &mut rig.radio,
        *b"DE",
        &mut |us| bus.clone().delay_us(us),
        &mut |a| lines.push(alloc::format!("{a}")),
    );
    assert!(done, "{lines:#?} {:#?}", rig.lines.borrow());
    assert_eq!(rig.radio.status(), Status::Off);
    assert_eq!((rig.world.borrow().ups, rig.world.borrow().downs), (2, 2));
    assert!(lines
        .iter()
        .any(|l| l.contains("round 2: Idle, 1 networks")));
    assert_eq!(rig.said("data path ready"), 2);
}

/// As the phone's chip: it says its address is zero.
#[test]
fn a_chip_without_an_address_gets_a_new_private_one_each_time() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    let mut seen = Vec::new();
    rig.world.borrow_mut().own = Mac([0; 6]);
    for _ in 0..2 {
        assert!(rig.radio.trial_peer(*b"DE"), "{:#?}", rig.lines.borrow());
        rig.on();
        let mac = rig.radio.mac().unwrap();
        assert_eq!(mac.0[0] & 3, 2);
        seen.push(mac);
        rig.radio.turn_off();
    }
    assert_ne!(seen[0], seen[1]);
}

#[test]
fn a_scan_lists_the_network() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    assert_eq!(rig.radio.status(), Status::Off);
    rig.on();
    assert_eq!(rig.radio.mac(), Some(STA));
    rig.radio.scan();
    assert_eq!(rig.radio.status(), Status::Scanning);
    rig.wait(Status::Idle, 5_000);
    let seen = rig.radio.seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(
        (seen[0].ssid, seen[0].security, seen[0].mhz),
        (Ssid::new(NAME).unwrap(), Security::Wpa2, 5180)
    );
    assert_eq!(rig.said("scan: listening"), 1);
    assert_eq!(rig.said("scan: asking"), 1);
}

#[test]
fn joins_wpa2_and_data_flows_both_ways() {
    let mut rig = Rig::joining(Setup::default());
    assert!(rig.world.borrow().ap.done(), "{:#?}", rig.lines.borrow());
    for n in 0..5 {
        rig.data_flows(n);
    }
    assert_eq!(rig.said("key in: Pairwise 0"), 1);
    assert_eq!(rig.said("key in: Group 1"), 1);
    // Message 4 was acknowledged before the pairwise key went in.
    let lines = rig.lines.borrow();
    let at = |what: &str| lines.iter().rposition(|l| l.contains(what)).unwrap();
    assert!(at("eapol sent") < at("key in: Pairwise"));
    assert!(at("key in: Group") < at("up"));
}

#[test]
fn joins_the_other_kinds_of_network() {
    for setup in [
        Setup {
            security: Security::Open,
            ..Setup::default()
        },
        Setup {
            security: Security::Wpa3,
            ..Setup::default()
        },
        Setup {
            pmf: true,
            mhz: 2437,
            ..Setup::default()
        },
    ] {
        let mut rig = Rig::joining(setup);
        rig.data_flows(7);
    }
}

#[test]
fn group_and_pairwise_keys_are_renewed() {
    let mut rig = Rig::joining(Setup {
        pmf: true,
        ..Setup::default()
    });
    {
        let mut world = rig.world.borrow_mut();
        let message = world.ap.group_message(true);
        world.deliver([message]);
    }
    rig.run(500);
    assert_eq!(rig.said("key in: Group 2"), 1);
    rig.data_flows(1);
    {
        let mut world = rig.world.borrow_mut();
        let message = world.ap.rekey();
        world.deliver([message]);
    }
    rig.run(500);
    assert_eq!(rig.said("key in: Pairwise 0"), 2);
    assert!(rig.world.borrow().ap.done());
    assert_eq!(rig.radio.status(), Status::Up);
    rig.data_flows(2);
}

#[test]
fn sent_away_and_back_again() {
    let mut rig = Rig::joining(Setup::default());
    {
        let mut world = rig.world.borrow_mut();
        let deauth = world.ap.frame_to(STA, 12, &[3, 0], false);
        world.deliver([deauth]);
    }
    rig.wait(Status::Joining, 500);
    assert!(!rig.radio.send(&[0; 60]));
    rig.wait(Status::Up, 20_000);
    assert_eq!(rig.said("link gone"), 1);
    rig.data_flows(3);
}

#[test]
fn an_unsigned_goodbye_is_ignored_and_a_signed_one_obeyed() {
    let mut rig = Rig::joining(Setup {
        pmf: true,
        ..Setup::default()
    });
    {
        let mut world = rig.world.borrow_mut();
        let forged = world.ap.frame_to(STA, 12, &[3, 0], false);
        world.deliver([forged]);
    }
    rig.run(300);
    assert_eq!(rig.radio.status(), Status::Up);
    {
        let mut world = rig.world.borrow_mut();
        let signed = world.ap.deauth_signed();
        world.deliver([signed]);
    }
    rig.wait(Status::Joining, 500);
    rig.wait(Status::Up, 20_000);
}

#[test]
fn leaving_and_joining_again() {
    let mut rig = Rig::joining(Setup::default());
    rig.radio.leave();
    rig.run(300);
    assert_eq!(rig.radio.status(), Status::Idle);
    // The goodbye went before the channel was left.
    assert_eq!(rig.said("sending deauthentication"), 1);
    assert_eq!(rig.said("link gone"), 1);
    rig.join(Some(PASSWORD));
    rig.wait(Status::Up, 20_000);
    rig.data_flows(4);
    rig.radio.turn_off();
    assert_eq!(rig.radio.status(), Status::Off);
    assert_eq!((rig.world.borrow().ups, rig.world.borrow().downs), (1, 1));
    rig.on();
}

#[test]
fn a_wrong_password_is_said_and_the_radio_stays_on() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    rig.on();
    rig.join(Some(b"not the password"));
    rig.wait(Status::Failed("wrong password"), 60_000);
    assert!(rig.radio.mac().is_some());
    rig.run(10_000);
    assert_eq!(rig.radio.status(), Status::Failed("wrong password"));
    rig.join(Some(PASSWORD));
    rig.wait(Status::Up, 20_000);
}

#[test]
fn a_start_that_fails_leaves_all_off() {
    // A link that does not come up, a request refused and a crash at each
    // request of the start.
    let mut faults = alloc::vec![Faults {
        link_down: true,
        ..Faults::default()
    }];
    for id in [0x20, 0x34, 0x24, 0x25, 0x23, 0x3c, 0x22] {
        faults.push(Faults {
            crash_at: Some(id),
            ..Faults::default()
        });
        faults.push(Faults {
            refuse: Some(id),
            ..Faults::default()
        });
    }
    for fault in faults {
        let mut rig = Rig::new(Setup::default(), fault);
        rig.radio.turn_on(*b"DE");
        if rig.radio.status() == Status::Idle {
            // A request this start does not make.
            continue;
        }
        assert!(matches!(rig.radio.status(), Status::Failed(_)));
        assert_eq!(rig.world.borrow().ups, rig.world.borrow().downs);
        rig.bus.chip().faults = Faults::default();
        rig.on();
    }
}

#[test]
fn a_command_never_answered_turns_the_chip_off() {
    // Init, country, peer, channel, association, key, leaving, peer removal.
    for (id, joins) in [
        (1, false),
        (0x3a001, false),
        (0x6001, true),
        (0x5003, true),
        (0x6005, true),
        (0x5009, true),
    ] {
        let mut rig = Rig::new(Setup::default(), Faults::default());
        rig.world.borrow_mut().mute = alloc::vec![id];
        rig.radio.turn_on(*b"DE");
        if joins {
            assert_eq!(rig.radio.status(), Status::Idle);
            rig.join(Some(PASSWORD));
        }
        rig.wait(Status::Failed("the Wi-Fi chip did not answer"), 30_000);
        assert_eq!(rig.world.borrow().ups, rig.world.borrow().downs);
        rig.world.borrow_mut().mute.clear();
        rig.on();
        rig.join(Some(PASSWORD));
        rig.wait(Status::Up, 20_000);
    }
}

#[test]
fn the_chip_dies_in_every_state() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    rig.on();
    rig.crash();
    rig.on();
    rig.radio.scan();
    rig.run(3);
    rig.crash();
    // At each moment of a join, until it is up.
    let mut at = 0;
    loop {
        rig.on();
        rig.join(Some(PASSWORD));
        rig.run(at);
        let up = rig.radio.status() == Status::Up;
        rig.crash();
        if up {
            break;
        }
        at += if at < 40 { 1 } else { 7 };
        assert!(at < 20_000);
    }
    // Leaving, and up again after all of that.
    rig.on();
    rig.join(Some(PASSWORD));
    rig.wait(Status::Up, 20_000);
    rig.radio.leave();
    rig.crash();
    rig.on();
    rig.join(Some(PASSWORD));
    rig.wait(Status::Up, 20_000);
    rig.data_flows(9);
}

#[test]
fn a_memory_fault_turns_the_chip_off() {
    let mut rig = Rig::joining(Setup::default());
    rig.bus.chip().fault = Some((0x402, 0x1234));
    rig.wait(
        Status::Failed("the Wi-Fi chip reached for memory it may not have"),
        100,
    );
    assert_eq!(rig.world.borrow().ups, rig.world.borrow().downs);
}

#[test]
fn nothing_secret_is_said() {
    let mut rig = Rig::joining(Setup {
        pmf: true,
        ..Setup::default()
    });
    rig.data_flows(1);
    rig.radio.turn_off();
    let text = rig.lines.borrow().join("\n") + &alloc::format!("{:?}", rig.radio);
    for secret in ["home", "correct", "02:aa", "02:55", "2, 170", "2, 85"] {
        assert!(!text.contains(secret), "{secret}: {text}");
    }
}

#[test]
fn a_country_that_is_none_is_refused() {
    let mut rig = Rig::new(Setup::default(), Faults::default());
    rig.radio.turn_on(*b"d1");
    assert!(matches!(rig.radio.status(), Status::Failed(_)));
    assert_eq!(rig.world.borrow().ups, 0);
}

#[test]
fn another_join_at_once_takes_the_old_link_down_first() {
    let mut rig = Rig::joining(Setup::default());
    rig.join(Some(PASSWORD));
    rig.wait(Status::Joining, 100);
    rig.wait(Status::Up, 30_000);
    assert_eq!(rig.said("link gone"), 1, "{:#?}", rig.lines.borrow());
    rig.data_flows(5);
    rig.radio.leave();
    rig.join(Some(PASSWORD));
    rig.wait(Status::Up, 30_000);
    assert_eq!(rig.said("link gone"), 2, "{:#?}", rig.lines.borrow());
    rig.data_flows(6);
}

/// The real chip may watch the beacons itself and pass none on. The station
/// then asks after a silence, and the answer keeps the link.
#[test]
fn a_chip_that_keeps_the_beacons_does_not_end_the_link() {
    let mut rig = Rig::joining(Setup::default());
    rig.world.borrow_mut().audible = false;
    rig.run(20_000);
    assert_eq!(rig.radio.status(), Status::Up, "{:#?}", rig.lines.borrow());
    assert!(rig.said("sending probe request") >= 3);
    rig.data_flows(8);
}
