//! A simulated chip for the command part: the copy-engine rings seen from the
//! chip's side, HTC, and a firmware that answers WMI. Addresses, names and keys
//! are made up.

use std::collections::{BTreeMap, VecDeque};
use std::vec;
use std::vec::Vec;

use wlan::{Channel, Mac};

use crate::hal::table::{self, shadow, shadow_targets};
use crate::wmi::tlv::{self, Writer, ARRAY_BYTE, ARRAY_STRUCT, ARRAY_UINT32};
use crate::wmi::{Cipher, Control, Event, Io, Key, PeerAssoc, Phy, ScanKind};
use crate::{Arena, Error, Memory, Regs};

const BASE: u32 = 0xa000_0000;
const LEN: usize = 2 << 20;

const STATION: Mac = Mac([2, 0, 0, 0, 0, 1]);
const AP: Mac = Mac([2, 0, 0, 0, 0, 2]);

pub struct Ram(Vec<u8>);

impl Ram {
    fn range(&self, at: u32, len: usize) -> core::ops::Range<usize> {
        let start = at.checked_sub(BASE).expect("below the arena") as usize;
        assert!(start + len <= self.0.len(), "beyond the arena");
        start..start + len
    }
}

impl Memory for Ram {
    fn arena(&self) -> (u32, u32) {
        (BASE, LEN as u32)
    }

    fn read(&mut self, at: u32, out: &mut [u8]) {
        let range = self.range(at, out.len());
        out.copy_from_slice(&self.0[range]);
    }

    fn write(&mut self, at: u32, data: &[u8]) {
        let range = self.range(at, data.len());
        self.0[range].copy_from_slice(data);
    }
}

#[derive(Default)]
pub struct Bar {
    map: BTreeMap<u32, u32>,
    pub asleep: bool,
}

impl Regs for Bar {
    fn read(&mut self, offset: u32) -> u32 {
        self.map.get(&offset).copied().unwrap_or(0)
    }

    fn write(&mut self, offset: u32, value: u32) {
        self.map.insert(offset, value);
    }

    fn wake(&mut self) -> bool {
        !self.asleep
    }
}

impl Bar {
    fn get(&self, offset: u32) -> u32 {
        self.map.get(&offset).copied().unwrap_or(0)
    }
}

/// How the firmware behaves.
#[derive(Default)]
pub struct Behaviour {
    /// No HTC ready.
    silent: bool,
    /// Sends a second extended service event (service 220).
    ext2: bool,
    /// Status of the ready event.
    ready_status: u32,
}

pub struct Chip {
    pub behaviour: Behaviour,
    /// Every WMI command taken, whole.
    pub commands: Vec<Vec<u8>>,
    /// HTT messages taken.
    pub htt: Vec<Vec<u8>>,
    /// Messages waiting for a buffer, by pipe.
    out: VecDeque<(u8, Vec<u8>)>,
    /// Where the chip is in each ring, in words.
    source_tail: [u32; 9],
    dest_tail: [u32; 9],
    status_head: [u32; 9],
    greeted: bool,
    country: [u8; 2],
    /// The address the ready event gives.
    pub mac: Mac,
    /// Set by the radio's tests: the beacons a scan hears, by frequency; the
    /// frames sent are kept whole; peers are mapped and HTT answers.
    pub air: Option<Vec<(u16, Vec<u8>)>>,
    pub sent: Vec<Vec<u8>>,
    /// The frequency of the started interface.
    pub tuned: Option<u16>,
    /// Commands taken and never answered.
    pub mute: Vec<u32>,
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn word(data: &[u8], n: usize) -> u32 {
    u32::from_le_bytes(data[n * 4..n * 4 + 4].try_into().unwrap())
}

fn htc(endpoint: u8, body: &[u8], trailer: &[u8]) -> Vec<u8> {
    let len = (body.len() + trailer.len()) as u16;
    let flags = if trailer.is_empty() { 0 } else { 2 };
    let mut out = vec![endpoint, flags];
    out.extend(len.to_le_bytes());
    out.extend([trailer.len() as u8, 0, 0, 0]);
    out.extend(body);
    out.extend(trailer);
    out
}

/// A WMI event with one fixed record.
fn event(id: u32, tag: u16, fields: &[u32]) -> Vec<u8> {
    let mut w = Writer::new(id);
    w.record(tag, |w| w.words(fields));
    w.finish()
}

fn mac_words(mac: Mac) -> [u32; 2] {
    let [a, b, c, d, e, f] = mac.0;
    [
        u32::from_le_bytes([a, b, c, d]),
        u32::from_le_bytes([e, f, 0, 0]),
    ]
}

/// `rules`: `(start, end, dBm, flags)`; the first `two` are the 2.4 GHz ones.
fn regulatory(alpha2: [u8; 2], two: u32, rules: &[(u32, u32, u32, u32)]) -> Vec<u8> {
    let mut w = Writer::new(0x3a001);
    w.record(609, |w| {
        let mut fixed = [0; 14];
        fixed[2] = u32::from_le_bytes([alpha2[0], alpha2[1], 0, 0]);
        fixed[12] = two;
        fixed[13] = rules.len() as u32 - two;
        w.words(&fixed);
    });
    w.record(ARRAY_STRUCT, |w| {
        for &(start, end, dbm, flags) in rules {
            w.record(610, |w| w.words(&[start | (end << 16), dbm << 16, flags]));
        }
    });
    w.finish()
}

const NO_IR: u32 = 1 << 1;
const RADAR: u32 = 1 << 3;

fn world() -> Vec<u8> {
    regulatory(
        *b"00",
        1,
        &[(2402, 2472, 20, NO_IR), (5170, 5250, 20, NO_IR)],
    )
}

fn country(alpha2: [u8; 2]) -> Vec<u8> {
    regulatory(
        alpha2,
        1,
        &[
            (2402, 2472, 30, 0),
            (5170, 5250, 23, 0),
            (5250, 5330, 23, RADAR | NO_IR),
            (5735, 5835, 30, NO_IR),
        ],
    )
}

fn beacon(mhz: u16) -> Vec<u8> {
    let mut frame = vec![0x80, 0];
    frame.resize(40, 0);
    let mut w = Writer::new(0x7001);
    w.record(44, |w| {
        let mut header = [0; 17];
        header[1] = 40; // signal above noise
        header[4] = frame.len() as u32;
        header[16] = u32::from(mhz);
        w.words(&header);
    });
    w.record(ARRAY_BYTE, |w| w.bytes(&frame));
    w.finish()
}

/// A management frame heard.
fn received(mhz: u16, frame: &[u8]) -> Vec<u8> {
    let mut w = Writer::new(0x7001);
    w.record(44, |w| {
        let mut header = [0; 17];
        header[1] = 40; // signal above noise
        header[4] = frame.len() as u32;
        header[16] = u32::from(mhz);
        w.words(&header);
    });
    w.record(ARRAY_BYTE, |w| w.bytes(frame));
    w.finish()
}

fn scan_event(kind: u32, mhz: u32) -> Vec<u8> {
    event(0x3001, 36, &[kind, 0, mhz, 0xa001, 0xa000, 0, 0, 0])
}

impl Chip {
    pub fn new() -> Chip {
        Chip {
            behaviour: Behaviour::default(),
            commands: Vec::new(),
            htt: Vec::new(),
            out: VecDeque::new(),
            source_tail: [0; 9],
            dest_tail: [0; 9],
            status_head: [0; 9],
            greeted: false,
            country: *b"00",
            mac: STATION,
            air: None,
            sent: Vec::new(),
            tuned: None,
            mute: Vec::new(),
        }
    }

    /// Queues a WMI event.
    pub fn wmi(&mut self, event: Vec<u8>) {
        self.out.push_back((2, htc(2, &event, &[])));
    }

    /// Queues raw bytes on a pipe.
    pub fn raw(&mut self, pipe: u8, message: Vec<u8>) {
        self.out.push_back((pipe, message));
    }

    pub fn run<R: Regs, M: Memory>(&mut self, bar: &mut R, ram: &mut M) {
        if !self.greeted && !self.behaviour.silent {
            self.greeted = true;
            // One credit of 2048 bytes (the host takes one anyway).
            self.out
                .push_back((2, htc(0, &words(&[1 | (4 << 16), 2048]), &[])));
        }
        for pipe in [0u8, 3, 4] {
            while let Some(message) = self.take(bar, ram, pipe) {
                self.arrived(ram, pipe, &message);
            }
        }
        while let Some((pipe, message)) = self.out.pop_front() {
            if !self.deliver(bar, ram, pipe, &message) {
                self.out.push_front((pipe, message));
                break;
            }
        }
    }

    fn pointer<R: Regs>(bar: &mut R, target: u32) -> u32 {
        let n = shadow_targets().iter().position(|&t| t == target).unwrap();
        bar.read(shadow(n as u32))
    }

    /// The next message the host put into a pipe's source ring.
    fn take<R: Regs, M: Memory>(&mut self, bar: &mut R, ram: &mut M, pipe: u8) -> Option<Vec<u8>> {
        let n = usize::from(pipe);
        let (r0, r2) = table::registers(table::RingType::CeSrc, pipe)?;
        let (base, size) = (bar.read(r0), bar.read(r0 + 4) >> 8);
        if size == 0 || self.source_tail[n] == Self::pointer(bar, r2) {
            return None;
        }
        let at = base + self.source_tail[n] * 4;
        let (buffer, len) = (ram.read32(at), ram.read32(at + 4) >> 16);
        let mut message = vec![0; len as usize];
        ram.read(buffer, &mut message);
        self.source_tail[n] = (self.source_tail[n] + 4) % size;
        let at = bar.read(r0 + 0x1c);
        ram.write32(at, self.source_tail[n]);
        Some(message)
    }

    /// Puts a message into a posted buffer. `false`: there is none.
    fn deliver<R: Regs, M: Memory>(
        &mut self,
        bar: &mut R,
        ram: &mut M,
        pipe: u8,
        message: &[u8],
    ) -> bool {
        let n = usize::from(pipe);
        let (dr0, dr2) = table::registers(table::RingType::CeDst, pipe).unwrap();
        let (sr0, _) = table::registers(table::RingType::CeDstStatus, pipe).unwrap();
        let (size, status_size) = (bar.read(dr0 + 4) >> 8, bar.read(sr0 + 4) >> 8);
        if size == 0 || self.dest_tail[n] == Self::pointer(bar, dr2) {
            return false;
        }
        let ring = bar.read(dr0);
        let buffer = ram.read32(ring + self.dest_tail[n] * 4);
        ram.write(buffer, message);
        self.dest_tail[n] = (self.dest_tail[n] + 2) % size;
        let at = bar.read(dr0 + 0x1c);
        ram.write32(at, self.dest_tail[n]);
        let entry = bar.read(sr0) + self.status_head[n] * 4;
        ram.write(entry, &words(&[(message.len() as u32) << 16, 0, 0, 0]));
        self.status_head[n] = (self.status_head[n] + 4) % status_size;
        let at = bar.read(sr0 + 0x14);
        ram.write32(at, self.status_head[n]);
        true
    }

    fn arrived<M: Memory>(&mut self, ram: &mut M, pipe: u8, message: &[u8]) {
        let endpoint = message[0];
        let len = usize::from(u16::from_le_bytes([message[2], message[3]]));
        let body = message[8..8 + len].to_vec();
        match (pipe, endpoint) {
            (0, 0) => self.control(&body),
            (4, _) => {
                // The version asked for.
                if self.air.is_some() && body == [0; 4] {
                    self.htt_say(&words(&[3 << 16]));
                }
                self.htt.push(body);
            }
            (3, _) => {
                // The credit comes back.
                let trailer = [1, 4, 0, 0, endpoint, 1, 0, 0];
                self.out.push_back((2, htc(0, &[], &trailer)));
                self.command(ram, &body);
                self.commands.push(body);
            }
            _ => panic!("message on pipe {pipe} for endpoint {endpoint}"),
        }
    }

    fn htt_say(&mut self, message: &[u8]) {
        self.out.push_back((1, htc(1, message, &[])));
    }

    /// Queues a management frame heard on `mhz`.
    pub fn hear(&mut self, mhz: u16, frame: &[u8]) {
        self.wmi(received(mhz, frame));
    }

    fn control(&mut self, body: &[u8]) {
        let first = word(body, 0);
        match first & 0xffff {
            2 => {
                let service = first >> 16;
                let endpoint = if service == 0x300 { 1 } else { 2 };
                let answer = words(&[3 | (service << 16), (endpoint << 8) | (2048 << 16)]);
                self.out.push_back((2, htc(0, &answer, &[])));
            }
            5 => self.service_ready(),
            other => panic!("control message {other}"),
        }
    }

    fn service_ready(&mut self) {
        let mut w = Writer::new(1);
        w.record(32, |w| {
            let mut fixed = [0; 16];
            fixed[9] = 2; // chains
            w.words(&fixed);
        });
        w.record(ARRAY_UINT32, |w| {
            let mut bitmap = [0u32; 32];
            // Service 76: management frames over WMI.
            bitmap[76 / 4] |= 1 << (76 % 4);
            w.words(&bitmap);
        });
        self.wmi(w.finish());
        if self.behaviour.ext2 {
            // Service 220 is in the second segment of the later event.
            let mut w = Writer::new(3);
            w.record(559, |w| w.words(&[128, 0, 0, 1 << (220 % 32), 0]));
            self.wmi(w.finish());
        }
        self.wmi(event(0x4009, 428, &[0]));
        if self.behaviour.ext2 {
            self.wmi(event(0x4022, 0, &[0]));
        }
    }

    fn command<M: Memory>(&mut self, ram: &mut M, message: &[u8]) {
        let (id, body) = tlv::split(message).unwrap();
        let first = tlv::records(body).next().unwrap().unwrap();
        let field = |n| first.word(n).unwrap();
        if self.mute.contains(&id) {
            return;
        }
        match id {
            1 => {
                let mut fixed = [0; 9];
                [fixed[6], fixed[7]] = mac_words(self.mac);
                fixed[8] = self.behaviour.ready_status;
                self.wmi(event(2, 35, &fixed));
                self.wmi(world());
            }
            0x3a001 => {
                let [a, b, ..] = field(1).to_le_bytes();
                self.country = [a, b];
                self.wmi(country(self.country));
            }
            0x3001 => {
                self.wmi(scan_event(1, 0));
                let list = tlv::find(body, ARRAY_UINT32).unwrap();
                for n in 0..list.data.len() / 4 {
                    let mhz = list.word(n).unwrap() as u16;
                    match self.air.clone() {
                        None => self.wmi(beacon(mhz)),
                        Some(air) => {
                            for (_, frame) in air.iter().filter(|a| a.0 == mhz) {
                                self.hear(mhz, frame);
                            }
                        }
                    }
                }
                self.wmi(scan_event(2, 0));
            }
            // Peer create: the firmware maps it over HTT.
            0x6001 if self.air.is_some() => {
                let (m1, m2) = (field(1), field(2));
                let map = [0x1e | 1 << 16, m1, m2 & 0xffff, 7];
                self.htt_say(&words(&map));
            }
            0x5003 | 0x5004 => {
                // The channel record follows the request; its first word is
                // the frequency.
                let channel = tlv::records(body).nth(1).unwrap().unwrap();
                self.tuned = Some(channel.word(0).unwrap() as u16);
                self.wmi(event(0x5001, 40, &[field(0), 0, 0, 0]));
            }
            0x6005 => {
                let (m1, m2) = (field(0), field(1));
                self.wmi(event(0x6006, 434, &[field(2), m1, m2]));
            }
            0x5009 => {
                let answer = [field(0), field(1), field(2), field(3), 0, 0];
                self.wmi(event(0x5003, 42, &answer));
            }
            0x7008 => {
                // The frame is where the command says.
                let mut frame = vec![0; field(5) as usize];
                ram.read(field(3), &mut frame);
                self.sent.push(frame);
                self.wmi(event(0x7006, 423, &[field(1), 0, 0, 0, 0]));
            }
            0x6002 => self.wmi(event(0x6007, 451, &[field(0), field(1), field(2)])),
            0x5006 => {
                self.tuned = None;
                self.wmi(event(0x5002, 41, &[field(0)]));
            }
            0x5002 => self.wmi(event(0x5006, 450, &[field(0)])),
            _ => {}
        }
    }
}

/// The driver and the chip together.
pub struct Bench {
    pub chip: Chip,
    pub bar: Bar,
    pub ram: Ram,
    pub control: Control,
    now: u64,
}

impl Bench {
    pub fn new(behaviour: Behaviour) -> Bench {
        let mut chip = Chip::new();
        chip.behaviour = behaviour;
        let mut bar = Bar::default();
        let mut ram = Ram(vec![0xa5; LEN]);
        let mut arena = Arena::new(&ram);
        let mut io = Io {
            regs: &mut bar,
            memory: &mut ram,
        };
        let control = Control::start(&mut io, &mut arena, 0).unwrap();
        Bench {
            chip,
            bar,
            ram,
            control,
            now: 0,
        }
    }

    pub fn ready() -> Bench {
        let mut bench = Bench::new(Behaviour::default());
        bench.run().unwrap();
        assert!(bench.control.ready());
        bench.events();
        bench
    }

    pub fn run(&mut self) -> Result<(), Error> {
        for _ in 0..40 {
            self.chip.run(&mut self.bar, &mut self.ram);
            let mut io = Io {
                regs: &mut self.bar,
                memory: &mut self.ram,
            };
            self.control.poll(&mut io, self.now)?;
            self.now += 1;
        }
        Ok(())
    }

    pub fn events(&mut self) -> Vec<Event> {
        core::iter::from_fn(|| self.control.next_event()).collect()
    }

    pub fn call<T>(
        &mut self,
        f: impl FnOnce(&mut Control, &mut Io<Bar, Ram>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut io = Io {
            regs: &mut self.bar,
            memory: &mut self.ram,
        };
        f(&mut self.control, &mut io)
    }

    fn ids(&self) -> Vec<u32> {
        self.chip
            .commands
            .iter()
            .map(|c| tlv::split(c).unwrap().0)
            .collect()
    }

    fn set_country(&mut self) {
        self.call(|c, io| c.set_country(io, *b"US")).unwrap();
        self.run().unwrap();
        self.events();
    }
}

fn frequencies(channels: &[Channel]) -> Vec<u16> {
    channels.iter().map(|c| c.mhz).collect()
}

fn scanned(bench: &Bench) -> Vec<u32> {
    let command = bench
        .chip
        .commands
        .iter()
        .rev()
        .find(|c| tlv::split(c).unwrap().0 == 0x3001)
        .unwrap();
    let list = tlv::find(tlv::split(command).unwrap().1, ARRAY_UINT32).unwrap();
    (0..list.data.len() / 4)
        .map(|n| list.word(n).unwrap())
        .collect()
}

#[test]
fn starts_up_to_ready_with_one_station_interface() {
    let mut bench = Bench::new(Behaviour::default());
    bench.run().unwrap();
    assert!(bench.control.ready());
    assert_eq!(bench.control.mac(), STATION);
    assert!(bench.control.services().has(76));
    assert!(!bench.control.services().has(77));
    // Init, both bands, the antennas, the station interface, sleeping off,
    // the channel list.
    assert_eq!(
        bench.ids(),
        [1, 0x401e, 0x4003, 0x4003, 0x5001, 0x9001, 0x3003]
    );
    let events = bench.events();
    assert!(matches!(
        events[0],
        Event::ServiceReady { rf_chains: 2, .. }
    ));
    assert_eq!(bench.control.counts, Default::default());
}

#[test]
fn waits_for_the_second_service_event_when_there_is_one() {
    let behaviour = Behaviour {
        ext2: true,
        ..Behaviour::default()
    };
    let mut bench = Bench::new(behaviour);
    bench.run().unwrap();
    assert!(bench.control.ready());
    assert!(bench.control.services().has(220));
    assert_eq!(bench.ids().iter().filter(|&&id| id == 1).count(), 1);
}

#[test]
fn a_silent_or_refusing_firmware_ends_the_start() {
    let mut bench = Bench::new(Behaviour {
        silent: true,
        ..Behaviour::default()
    });
    bench.run().unwrap();
    bench.now = 20_000;
    assert_eq!(bench.run(), Err(Error::Timeout("HTC ready")));
    assert_eq!(
        bench.call(|c, io| c.scan(io, &[], false)),
        Err(Error::State("no channel may be scanned"))
    );

    let mut bench = Bench::new(Behaviour {
        ready_status: 7,
        ..Behaviour::default()
    });
    assert_eq!(
        bench.run(),
        Err(Error::Refused {
            what: "WMI init",
            code: 7
        })
    );
}

#[test]
fn without_a_country_it_only_listens() {
    let mut bench = Bench::ready();
    let channels = bench.control.channels();
    assert!(!channels.is_empty() && channels.iter().all(|c| c.passive && !c.radar));
    assert_eq!(
        bench.call(|c, io| c.scan(io, &[], true)),
        Err(Error::State("active scan without a country"))
    );
    bench.call(|c, io| c.scan(io, &[], false)).unwrap();
    bench.run().unwrap();
    assert!(!bench.control.scanning());
    let events = bench.events();
    let heard = events
        .iter()
        .filter(|e| matches!(e, Event::Management { dbm: -55, .. }))
        .count();
    assert_eq!(heard, channels.len());
    assert!(matches!(
        events.last(),
        Some(Event::Scan {
            kind: ScanKind::Completed,
            ..
        })
    ));
    assert_eq!(
        bench.call(|c, io| c.vdev_start(io, 2412, Phy::Ht, b"x", 100, 1, false)),
        Err(Error::State("no country set"))
    );
    assert_eq!(
        bench.call(|c, io| c.set_country(io, *b"u1")),
        Err(Error::State("country code"))
    );
}

#[test]
fn a_country_opens_its_channels_and_never_radar() {
    let mut bench = Bench::ready();
    bench.set_country();
    let channels = bench.control.channels();
    let mhz = frequencies(&channels);
    assert!(mhz.contains(&2462) && mhz.contains(&5180) && mhz.contains(&5745));
    assert!(channels.iter().all(|c| !c.radar));
    assert!(!mhz.contains(&5260) && !mhz.contains(&2484) && !mhz.contains(&5500));
    let c = |f| *channels.iter().find(|c| c.mhz == f).unwrap();
    assert!(!c(2412).passive && c(5745).passive);
    assert_eq!((c(2412).max_dbm, c(5180).max_dbm), (30, 23));
    bench.call(|c, io| c.scan(io, &[2437, 5260], true)).unwrap();
    bench.run().unwrap();
    assert_eq!(scanned(&bench), [2437]);
    assert_eq!(
        bench.call(|c, io| c.vdev_start(io, 5260, Phy::Vht, b"x", 100, 1, false)),
        Err(Error::State("channel not allowed"))
    );
    // Listen-only: nothing is sent before a beacon was heard there.
    assert_eq!(
        bench.call(|c, io| c.vdev_start(io, 5745, Phy::Vht, b"x", 100, 1, false)),
        Err(Error::State("listen-only channel, no beacon heard"))
    );
    bench.call(|c, io| c.scan(io, &[5745], false)).unwrap();
    bench.run().unwrap();
    bench
        .call(|c, io| c.vdev_start(io, 5745, Phy::Vht, b"x", 100, 1, false))
        .unwrap();
}

fn assoc() -> PeerAssoc {
    PeerAssoc {
        vdev: 0,
        peer: AP,
        aid: 3,
        capability: 0x1431,
        listen_interval: 1,
        channel_mhz: 5180,
        phy: Phy::Vht,
        qos: true,
        handshake: true,
        pmf: true,
        legacy_rates: vec![12, 24, 48],
        ht_capability: 0x19ef,
        ht_ampdu: 0x17,
        ht_mcs: (0..16).collect(),
        vht: Some((0x0f8b_69b0, 0, 0xfffa, 0, 0xfffa)),
    }
}

#[test]
fn joins_and_leaves_a_network() {
    let mut bench = Bench::ready();
    bench.set_country();
    bench.call(|c, io| c.peer_create(io, AP)).unwrap();
    bench
        .call(|c, io| c.vdev_start(io, 5180, Phy::Vht, b"made up", 100, 2, true))
        .unwrap();
    bench.run().unwrap();
    assert_eq!(bench.events(), [Event::VdevStarted { vdev: 0, status: 0 }]);
    let mut auth = [0u8; 30];
    auth[0] = 0xb0;
    let id = bench.call(|c, io| c.send_management(io, &auth)).unwrap();
    bench.run().unwrap();
    assert_eq!(bench.events(), [Event::ManagementSent { id, status: 0 }]);
    assert_eq!(bench.chip.sent, [auth.to_vec()]);
    bench.call(|c, io| c.associate(io, &assoc())).unwrap();
    bench.run().unwrap();
    assert_eq!(
        bench.events(),
        [Event::PeerAssociated { vdev: 0, peer: AP }]
    );
    bench.call(|c, io| c.vdev_up(io, 3, AP)).unwrap();
    let secret = [0x5a; 16];
    bench
        .call(|c, io| {
            c.install_key(
                io,
                Key {
                    vdev: 0,
                    peer: AP,
                    index: 0,
                    pairwise: true,
                    cipher: Cipher::Ccmp,
                    data: &secret,
                    counter: 0,
                },
            )
        })
        .unwrap();
    bench.run().unwrap();
    assert_eq!(
        bench.events(),
        [Event::KeySet {
            vdev: 0,
            peer: AP,
            index: 0,
            status: 0
        }]
    );
    // The key reached the chip and is in no buffer any more.
    let sent = |c: &Vec<u8>| c.windows(16).any(|w| w == secret);
    assert!(bench.chip.commands.iter().any(sent));
    assert!(!bench.ram.0.windows(16).any(|w| w == secret));
    bench.call(|c, io| c.authorize(io, AP)).unwrap();
    bench.call(|c, io| c.leave(io, AP)).unwrap();
    bench.run().unwrap();
    assert_eq!(
        bench.events(),
        [
            Event::PeerDeleted { vdev: 0, peer: AP },
            Event::VdevStopped { vdev: 0 }
        ]
    );
    bench.call(|c, io| c.shut_down(io)).unwrap();
    bench.run().unwrap();
    assert_eq!(bench.events(), [Event::VdevDeleted { vdev: 0 }]);
    let joined = &bench.ids()[9..];
    assert_eq!(
        joined,
        [0x6001, 0x5003, 0x7008, 0x6005, 0x5005, 0x5009, 0x6004, 0x5007, 0x6002, 0x5006, 0x5002]
    );
}

#[test]
fn many_commands_go_one_credit_at_a_time_and_rings_wrap() {
    let mut bench = Bench::ready();
    for round in 0..200 {
        bench
            .call(|c, io| c.set_vdev_param(io, 34, round))
            .unwrap_or_else(|e| panic!("round {round}: {e:?}"));
        bench.run().unwrap();
    }
    assert_eq!(bench.ids().len(), 207);
    // Events too: more than either receive ring holds.
    for _ in 0..300 {
        bench.chip.wmi(scan_event(4, 2412));
        bench.run().unwrap();
        assert_eq!(bench.events().len(), 1);
    }
    for n in 0..32 {
        bench.call(|c, io| c.set_vdev_param(io, 34, n)).unwrap();
    }
    assert_eq!(
        bench.call(|c, io| {
            c.set_vdev_param(io, 34, 0)?;
            c.set_vdev_param(io, 34, 0)
        }),
        Err(Error::Full)
    );
}

#[test]
fn htt_passes_both_ways() {
    let mut bench = Bench::ready();
    bench.call(|c, io| c.htt_send(io, &[1, 2, 3, 4])).unwrap();
    bench.run().unwrap();
    assert_eq!(bench.chip.htt, [vec![1, 2, 3, 4]]);
    bench.chip.raw(1, htc(1, &[5, 6, 7, 8], &[]));
    bench.run().unwrap();
    assert_eq!(bench.control.next_htt(), Some(vec![5, 6, 7, 8]));
}

#[test]
fn hostile_events_are_counted_and_nothing_breaks() {
    let mut bench = Bench::ready();
    // Unknown; record longer than the message; missing record; bad HTC length;
    // too many rules; a frame longer than its bytes.
    bench.chip.wmi(event(0x9999, 1, &[0]));
    let mut long = event(0x3001, 36, &[0; 8]);
    long.truncate(12);
    bench.chip.wmi(long);
    bench.chip.wmi(words(&[0x5001]));
    bench.chip.raw(2, vec![2, 0, 0xff, 0x0f, 0, 0, 0, 0]);
    bench.chip.raw(2, vec![1]);
    let mut many = [(2402, 2472, 20, 0); 12];
    many[11] = (5170, 5250, 20, 0);
    bench.chip.wmi(regulatory(*b"US", 11, &many));
    let mut frame = beacon(2412);
    // The length field of the frame's header.
    frame[8 + 4 * 4] = 200;
    bench.chip.wmi(frame);
    bench.run().unwrap();
    assert_eq!(bench.events(), []);
    assert_eq!(bench.control.counts.unknown_events, 1);
    assert_eq!(bench.control.counts.malformed, 6);
    // Every cut of every event parses or fails, never panics.
    for message in [country(*b"US"), beacon(2412), scan_event(1, 0)] {
        for len in 0..message.len() {
            let _ = crate::wmi::event::parse(&message[..len]);
        }
        for at in 0..message.len() {
            let mut bent = message.clone();
            bent[at] ^= 0xff;
            let _ = crate::wmi::event::parse(&bent);
        }
    }
}

#[test]
fn a_ring_pointer_outside_the_ring_is_refused() {
    let mut bench = Bench::ready();
    let (r0, _) = table::registers(table::RingType::CeDstStatus, 2).unwrap();
    let at = bench.bar.get(r0 + 0x14);
    bench.ram.write32(at, 0x1234_5678);
    assert_eq!(
        bench.run(),
        Err(Error::Surprise {
            what: "ring pointer",
            found: 0x1234_5678
        })
    );
}

#[test]
fn a_chip_that_will_not_wake_is_said() {
    let mut bar = Bar {
        asleep: true,
        ..Bar::default()
    };
    let mut ram = Ram(vec![0; LEN]);
    let mut arena = Arena::new(&ram);
    let mut io = Io {
        regs: &mut bar,
        memory: &mut ram,
    };
    let started = Control::start(&mut io, &mut arena, 0);
    assert_eq!(started.err(), Some(Error::Timeout("chip wake")));
}

#[test]
fn record_sizes_are_those_of_the_chips_structures() {
    let lengths = |command: &[u8]| -> Vec<usize> {
        tlv::records(tlv::split(command).unwrap().1)
            .map(|r| r.unwrap().data.len())
            .collect()
    };
    use crate::wmi::cmd;
    assert_eq!(lengths(&cmd::init(2, true)), [28, 72 * 4, 0]);
    assert_eq!(lengths(&cmd::peer_assoc(&assoc()))[0], 40 * 4);
    let scan = cmd::start_scan(cmd::Scan {
        vdev: 0,
        active: true,
        frequencies: &[2412, 2437],
        mac: STATION,
        ssid: &[],
    });
    assert_eq!(lengths(&scan), [39 * 4, 8, 36, 8, 0]);
    let channel = Channel {
        mhz: 5180,
        passive: false,
        radar: false,
        max_dbm: 23,
    };
    assert_eq!(
        lengths(&cmd::scan_channel_list(&[channel], false)),
        [12, 28]
    );
    let start = cmd::vdev_start(cmd::Start {
        vdev: 0,
        channel,
        phy: Phy::Ht,
        ssid: b"made up",
        beacon_interval: 100,
        dtim: 1,
        pmf: false,
    });
    assert_eq!(lengths(&start), [26 * 4, 24, 0]);
    let key = cmd::install_key(Key {
        vdev: 0,
        peer: AP,
        index: 1,
        pairwise: false,
        cipher: Cipher::Ccmp,
        data: &[1; 16],
        counter: 5,
    });
    assert_eq!(lengths(&key), [25 * 4, 16]);
    assert_eq!(lengths(&cmd::vdev_create(0, STATION, 2)), [36, 32]);
}
