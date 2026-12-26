//! A simulated access point, and a world that carries frames between it and
//! the station and can lose, repeat and forge them. The access point shares
//! the crate's primitives, which have their own published vectors.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;

use crate::bip;
use crate::eapol::{self, info};
use crate::elements::{self, id};
use crate::frame::{self, subtype, words, Body, Category};
use crate::keys::{self, Key, Ptk};
use crate::rsn::{self, Akm, Security};
use crate::sae::{self, Sae};
use crate::station::{Abilities, Action, Input, KeyKind, Reason, Station};
use crate::testutil::random;
use crate::{Channel, Mac, Password, Ssid};

pub const AP: Mac = Mac([0x02, 0xaa, 0, 0, 0, 1]);
pub const STA: Mac = Mac([0x02, 0x55, 0, 0, 0, 2]);
pub const NAME: &[u8] = b"home";
pub const PASSWORD: &[u8] = b"correct horse";

pub fn channels() -> Vec<Channel> {
    let c = |mhz, passive, radar| Channel {
        mhz,
        passive,
        radar,
        max_dbm: 20,
    };
    let mut list: Vec<_> = (0..13).map(|i| c(2412 + 5 * i, false, false)).collect();
    list.extend([5180, 5200, 5220, 5240].map(|m| c(m, false, false)));
    list.extend([5260, 5280].map(|m| c(m, true, true)));
    list.extend([5745, 5765].map(|m| c(m, true, false)));
    list
}

/// What the access point is like.
#[derive(Clone)]
pub struct Setup {
    pub security: Security,
    pub password: &'static [u8],
    pub pmf: bool,
    pub h2e: bool,
    pub psk_sha256: bool,
    pub token: bool,
    /// Another RSN element in message 3 than in the beacon.
    pub lie_in_m3: bool,
    pub mhz: u16,
    pub dbm: i8,
}

impl Default for Setup {
    fn default() -> Self {
        Setup {
            security: Security::Wpa2,
            password: PASSWORD,
            pmf: false,
            h2e: false,
            psk_sha256: false,
            token: false,
            lie_in_m3: false,
            mhz: 5180,
            dbm: -50,
        }
    }
}

/// What goes from the access point to the station.
#[derive(Clone, Debug)]
pub enum Air {
    Frame { bytes: Vec<u8>, decrypted: bool },
    Eapol(Vec<u8>),
}

struct Peer {
    akm: Akm,
    pmk: [u8; 32],
    anonce: [u8; 32],
    snonce: [u8; 32],
    ptk: Option<Ptk>,
    /// Messages 1 to 4 as far as they went: 1 or 3 waiting, 4 done.
    step: u8,
    tries: u8,
}

pub struct AccessPoint {
    pub setup: Setup,
    random: u64,
    replay: u64,
    sae: Option<(Sae, sae::Keys)>,
    pmk: [u8; 32],
    peer: Option<Peer>,
    pub gtk: [u8; 16],
    gtk_index: u8,
    pub igtk: [u8; 16],
    pub ipn: u64,
    /// Frames the station sent, by subtype.
    pub heard: Vec<u8>,
    pub sa_queries: u32,
    pub answers_queries: bool,
    pub silent: bool,
}

fn pad(mut data: Vec<u8>) -> Vec<u8> {
    if !data.len().is_multiple_of(8) || data.len() < 16 {
        data.push(0xdd);
        while !data.len().is_multiple_of(8) || data.len() < 16 {
            data.push(0);
        }
    }
    data
}

impl AccessPoint {
    pub fn new(setup: Setup) -> Self {
        let pmk = *keys::pmk_of(setup.password, NAME);
        AccessPoint {
            setup,
            random: 1234,
            replay: 0,
            sae: None,
            pmk,
            peer: None,
            gtk: [0x61; 16],
            gtk_index: 1,
            igtk: [0x71; 16],
            ipn: 10,
            heard: Vec::new(),
            sa_queries: 0,
            answers_queries: true,
            silent: false,
        }
    }

    fn fill(&mut self) -> [u8; 32] {
        self.random += 1;
        let mut out = [0; 32];
        random(self.random)(&mut out);
        out
    }

    fn rsn(&self) -> Vec<u8> {
        let (akms, caps): (&[u8], u16) = match self.setup.security {
            Security::Open | Security::Weak => return Vec::new(),
            Security::Wpa3 => (&[8], 0xc0),
            Security::Wpa2Wpa3 => (&[2, 8], 0x80),
            Security::Enterprise => (&[1], 0),
            _ => {
                let caps = if self.setup.pmf { 0x80 } else { 0 };
                (if self.setup.psk_sha256 { &[2, 6] } else { &[2] }, caps)
            }
        };
        let mut body = words(&[1]);
        body.extend([0, 0x0f, 0xac, 4]);
        body.extend(words(&[1]));
        body.extend([0, 0x0f, 0xac, 4]);
        body.extend(words(&[akms.len() as u16]));
        akms.iter().for_each(|a| body.extend([0, 0x0f, 0xac, *a]));
        body.extend(words(&[caps]));
        let mut out = Vec::new();
        elements::put(&mut out, id::RSN, &body);
        out
    }

    fn rsnx(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if self.setup.h2e {
            elements::put(&mut out, id::RSNX, &[0x20]);
        }
        out
    }

    pub fn beacon_ies(&self) -> Vec<u8> {
        let number = crate::channel::number_of(self.setup.mhz);
        let mut ies = Vec::new();
        elements::put(&mut ies, id::SSID, NAME);
        elements::put(&mut ies, id::DS_CHANNEL, &[number]);
        elements::put(
            &mut ies,
            id::COUNTRY,
            &[b'D', b'E', b' ', 36, 4, 17, 1, 13, 15],
        );
        ies.extend(self.rsn());
        if self.setup.mhz > 4000 {
            // HT: second channel above; VHT: 80 MHz around channel 42.
            let above = if (number / 4) % 2 == 1 { 1 } else { 3 };
            elements::put(&mut ies, id::HT_OPERATION, &[number, 4 | above, 0, 0, 0, 0]);
            elements::put(&mut ies, id::VHT_OPERATION, &[1, 42, 0, 0, 0]);
        }
        ies.extend(self.rsnx());
        ies
    }

    fn capability(&self) -> u16 {
        match self.setup.security {
            Security::Open => 1,
            _ => 0x11,
        }
    }

    pub fn beacon(&self) -> Air {
        self.beacon_with(&[])
    }

    pub fn beacon_with(&self, more: &[u8]) -> Air {
        let mut body = vec![0; 8];
        body.extend(words(&[100, self.capability()]));
        body.extend(self.beacon_ies());
        body.extend(more);
        Air::Frame {
            bytes: frame::build(subtype::BEACON, Mac::BROADCAST, AP, AP, &body),
            decrypted: false,
        }
    }

    pub fn frame_to(&self, to: Mac, kind: u8, body: &[u8], decrypted: bool) -> Air {
        Air::Frame {
            bytes: frame::build(kind, to, AP, AP, body),
            decrypted,
        }
    }

    fn answer(&self, kind: u8, body: &[u8]) -> Air {
        self.frame_to(STA, kind, body, false)
    }

    pub fn deauth_signed(&mut self) -> Air {
        self.ipn += 1;
        let mut bytes = frame::build(subtype::DEAUTH, Mac::BROADCAST, AP, AP, &words(&[3]));
        bip::sign(&mut bytes, 4, &Key::new(&self.igtk).unwrap(), self.ipn);
        Air::Frame {
            bytes,
            decrypted: false,
        }
    }

    pub fn receive_frame(&mut self, bytes: &[u8]) -> Vec<Air> {
        let f = frame::parse(bytes).expect("the station builds whole frames");
        assert!(f.from == STA);
        self.heard.push(bytes[0] >> 4);
        if self.silent {
            return Vec::new();
        }
        match f.body {
            Body::ProbeRequest { .. } => vec![self.beacon()],
            Body::Auth {
                algorithm: 0,
                sequence: 1,
                ..
            } => vec![self.answer(subtype::AUTH, &words(&[0, 2, 0]))],
            Body::Auth {
                algorithm: 3,
                sequence,
                status,
                body,
            } => self.sae(sequence, status, body),
            Body::AssocRequest { ies, .. } => self.associate(ies),
            Body::Action {
                category: Category::SaQuery,
                body: &[0, a, b],
            } => {
                self.sa_queries += 1;
                if !self.answers_queries {
                    return Vec::new();
                }
                vec![self.frame_to(STA, subtype::ACTION, &[8, 1, a, b], true)]
            }
            _ => Vec::new(),
        }
    }

    fn sae(&mut self, sequence: u16, status: u16, body: &[u8]) -> Vec<Air> {
        let h2e = status == 126;
        match sequence {
            1 => {
                assert_eq!(h2e, self.setup.h2e);
                let token = b"prove you are there";
                let (scalar_at, sent) = if h2e {
                    let rest = &body[98..];
                    (2, elements::find_ext(rest, id::EXT_TOKEN_CONTAINER))
                } else if body.len() > 98 {
                    (2 + token.len(), Some(&body[2..2 + token.len()]))
                } else {
                    (2, None)
                };
                if self.setup.token && sent != Some(&token[..]) {
                    let mut reply = words(&[3, 1, 76, 19]);
                    if h2e {
                        let mut ext = vec![id::EXT_TOKEN_CONTAINER];
                        ext.extend(token);
                        elements::put(&mut reply, id::EXTENSION, &ext);
                    } else {
                        reply.extend(token);
                    }
                    return vec![self.answer(subtype::AUTH, &reply)];
                }
                let pwe = if h2e {
                    sae::pt(NAME, self.setup.password, &[]).pwe(AP, STA)
                } else {
                    sae::hunt_and_peck(AP, STA, self.setup.password).unwrap()
                };
                let mut r = random(99);
                let mine = Sae::new(pwe, &mut r).unwrap();
                let at = scalar_at;
                let Ok(keys) = mine.process(&body[at..at + 32], &body[at + 32..at + 96]) else {
                    return Vec::new();
                };
                let mut reply = words(&[3, 1, status]);
                reply.extend(mine.commit(&[]));
                self.sae = Some((mine, keys));
                vec![self.answer(subtype::AUTH, &reply)]
            }
            2 => {
                let Some((mine, keys)) = &self.sae else {
                    return Vec::new();
                };
                // Like hostapd, a wrong confirm gets no answer.
                if mine.check_confirm(keys, body).is_err() {
                    return Vec::new();
                }
                self.pmk = *keys.pmk;
                let mut reply = words(&[3, 2, 0]);
                reply.extend(mine.confirm(keys, 1));
                vec![self.answer(subtype::AUTH, &reply)]
            }
            _ => Vec::new(),
        }
    }

    fn associate(&mut self, ies: &[u8]) -> Vec<Air> {
        assert_eq!(elements::find(ies, id::SSID), Some(NAME));
        let mut reply = words(&[self.capability(), 0, 0xc001]);
        elements::put(&mut reply, id::RATES, &[0x8c]);
        let mut out = vec![self.answer(subtype::ASSOC_RESPONSE, &reply)];
        let Some(body) = elements::find(ies, id::RSN) else {
            return out;
        };
        let ours = rsn::parse(body).unwrap();
        let akm = if ours.sae {
            Akm::Sae
        } else if ours.psk_sha256 {
            Akm::PskSha256
        } else {
            Akm::Psk
        };
        self.peer = Some(Peer {
            akm,
            pmk: self.pmk,
            anonce: self.fill(),
            snonce: [0; 32],
            ptk: None,
            step: 1,
            tries: 0,
        });
        out.push(self.message_1());
        out
    }

    fn version(akm: Akm) -> u16 {
        match akm {
            Akm::Psk => 2,
            Akm::PskSha256 => 3,
            Akm::Sae => 0,
        }
    }

    fn key_frame(&mut self, bits: u16, nonce: [u8; 32], data: &[u8], mic: bool) -> Air {
        self.replay += 1;
        let peer = self.peer.as_ref().unwrap();
        let mut frame = eapol::build(&eapol::Fields {
            info: bits | Self::version(peer.akm),
            key_length: 16,
            replay: self.replay,
            nonce,
            rsc: 5,
            data,
        });
        if mic {
            let mic = keys::eapol_mic(peer.akm, &peer.ptk.as_ref().unwrap().kck, &frame);
            eapol::set_mic(&mut frame, &mic);
        }
        Air::Eapol(frame)
    }

    pub fn message_1(&mut self) -> Air {
        let nonce = self.peer.as_ref().unwrap().anonce;
        self.key_frame(info::PAIRWISE | info::ACK, nonce, &[], false)
    }

    fn group_kdes(&self) -> Vec<u8> {
        let mut data = Vec::new();
        let mut gtk = vec![0, 0x0f, 0xac, 1, self.gtk_index, 0];
        gtk.extend(self.gtk);
        elements::put(&mut data, id::VENDOR, &gtk);
        if self.pmf_in_use() {
            let mut igtk = vec![0, 0x0f, 0xac, 9, 4, 0];
            igtk.extend(&self.ipn.to_le_bytes()[..6]);
            igtk.extend(self.igtk);
            elements::put(&mut data, id::VENDOR, &igtk);
        }
        data
    }

    pub fn pmf_in_use(&self) -> bool {
        matches!(self.setup.security, Security::Wpa3 | Security::Wpa2Wpa3) || self.setup.pmf
    }

    pub fn message_3(&mut self) -> Air {
        let mut data = self.rsn();
        if self.setup.lie_in_m3 {
            let n = data.len();
            data[n - 2] ^= 0x40;
        }
        data.extend(self.rsnx());
        data.extend(self.group_kdes());
        let peer = self.peer.as_ref().unwrap();
        let (kek, anonce) = (peer.ptk.as_ref().unwrap().kek.clone(), peer.anonce);
        let wrapped = keys::wrap(&kek, &pad(data));
        let bits =
            info::PAIRWISE | info::INSTALL | info::ACK | info::MIC | info::SECURE | info::ENCRYPTED;
        self.key_frame(bits, anonce, &wrapped, true)
    }

    /// New group keys, or the same again.
    pub fn group_message(&mut self, new: bool) -> Air {
        if new {
            self.gtk_index ^= 3;
            self.gtk[0] += 1;
            self.igtk[0] += 1;
        }
        let data = self.group_kdes();
        let kek = self
            .peer
            .as_ref()
            .unwrap()
            .ptk
            .as_ref()
            .unwrap()
            .kek
            .clone();
        let wrapped = keys::wrap(&kek, &pad(data));
        let bits = info::ACK | info::MIC | info::SECURE | info::ENCRYPTED;
        self.key_frame(bits, [0; 32], &wrapped, true)
    }

    /// A new pairwise handshake over the old link.
    pub fn rekey(&mut self) -> Air {
        let anonce = self.fill();
        let peer = self.peer.as_mut().unwrap();
        peer.anonce = anonce;
        peer.step = 1;
        self.message_1()
    }

    pub fn tk(&self) -> [u8; 16] {
        *self.peer.as_ref().unwrap().ptk.as_ref().unwrap().tk.bytes()
    }

    pub fn done(&self) -> bool {
        self.peer.as_ref().is_some_and(|p| p.step == 4)
    }

    pub fn receive_eapol(&mut self, bytes: &[u8]) -> Vec<Air> {
        if self.silent {
            return Vec::new();
        }
        let f = eapol::parse(bytes).unwrap();
        let replay = self.replay;
        let Some(peer) = &mut self.peer else {
            return Vec::new();
        };
        if f.replay != replay || f.info & info::PAIRWISE == 0 {
            return Vec::new();
        }
        if peer.step == 1 && (f.info & info::SECURE == 0 || f.nonce != [0; 32]) {
            let ptk = keys::ptk(peer.akm, &peer.pmk, AP, STA, &peer.anonce, &f.nonce);
            if keys::eapol_mic(peer.akm, &ptk.kck, &f.without_mic()) != f.mic {
                return Vec::new();
            }
            assert!(elements::find(f.data, id::RSN).is_some());
            peer.snonce = f.nonce;
            peer.ptk = Some(ptk);
            peer.step = 3;
            return vec![self.message_3()];
        }
        let kck = &peer.ptk.as_ref().unwrap().kck;
        if peer.step == 3 && keys::eapol_mic(peer.akm, kck, &f.without_mic()) == f.mic {
            peer.step = 4;
        }
        Vec::new()
    }

    /// The access point's own time-outs: repeat, then send away.
    pub fn timeout(&mut self) -> Vec<Air> {
        if self.silent {
            return Vec::new();
        }
        let Some(peer) = &mut self.peer else {
            return Vec::new();
        };
        if peer.step == 4 {
            return Vec::new();
        }
        peer.tries += 1;
        match (peer.tries > 3, peer.step) {
            (true, _) => {
                self.peer = None;
                vec![self.answer(subtype::DEAUTH, &words(&[15]))]
            }
            (false, 1) => vec![self.message_1()],
            _ => vec![self.message_3()],
        }
    }
}

/// What to do with the n-th thing the access point or the station sends.
#[derive(Clone, Copy, PartialEq)]
pub enum Fate {
    Arrives,
    Lost,
    Twice,
}

pub type Random = Box<dyn FnMut(&mut [u8]) -> bool>;

pub struct World {
    pub station: Station<Random>,
    pub ap: AccessPoint,
    pub now: u64,
    queue: VecDeque<(bool, Air)>,
    /// Everything the station asked for.
    pub log: Vec<Action>,
    pub fate: Box<dyn FnMut(usize) -> Fate>,
    sent: usize,
    wake: Option<u64>,
    /// Whether scans hear the access point.
    pub audible: bool,
    /// Everything the access point sent, for tests of cut frames.
    pub from_ap: Vec<Air>,
}

impl World {
    pub fn new(setup: Setup) -> World {
        let r: Random = Box::new(random(42));
        let mut station = Station::new(STA, Abilities::default(), r);
        station.handle(
            Input::Country {
                code: Some(*b"DE"),
                channels: &channels(),
            },
            0,
        );
        World {
            station,
            ap: AccessPoint::new(setup),
            now: 0,
            queue: VecDeque::new(),
            log: Vec::new(),
            fate: Box::new(|_| Fate::Arrives),
            sent: 0,
            wake: None,
            audible: true,
            from_ap: Vec::new(),
        }
    }

    pub fn input(&mut self, input: Input<'_>) {
        let actions = self.station.handle(input, self.now);
        self.take(actions);
    }

    pub fn connect(&mut self, password: Option<&[u8]>) {
        self.input(Input::Connect {
            ssid: Ssid::new(NAME).unwrap(),
            password: password.map(|p| Password::new(p).unwrap()),
            shown: self.ap.setup.security,
        });
    }

    /// Puts something on the air towards the station (`to_station`) or away.
    fn carry(&mut self, to_station: bool, air: Air) {
        let fate = (self.fate)(self.sent);
        self.sent += 1;
        match fate {
            Fate::Lost => {}
            Fate::Arrives => self.queue.push_back((to_station, air)),
            Fate::Twice => {
                self.queue.push_back((to_station, air.clone()));
                self.queue.push_back((to_station, air));
            }
        }
    }

    pub fn send(&mut self, air: Air) {
        self.from_ap.push(air.clone());
        self.carry(true, air);
    }

    pub fn take(&mut self, actions: Vec<Action>) {
        self.wake = None;
        for action in actions {
            match &action {
                Action::Scan { .. } => {
                    if self.audible {
                        let beacon = self.ap.beacon();
                        self.from_ap.push(beacon.clone());
                        self.queue.push_back((true, beacon));
                    }
                    self.queue.push_back((true, Air::Eapol(Vec::new())));
                }
                Action::SendFrame { bytes, .. } => self.carry(
                    false,
                    Air::Frame {
                        bytes: bytes.clone(),
                        decrypted: false,
                    },
                ),
                Action::SendEapol(bytes) => self.carry(false, Air::Eapol(bytes.clone())),
                Action::WakeAt(at) => self.wake = Some(*at),
                _ => {}
            }
            self.log.push(action);
        }
    }

    pub fn step(&mut self) {
        let Some((to_station, air)) = self.queue.pop_front() else {
            return;
        };
        self.now += 1;
        let replies = match (to_station, air) {
            (true, Air::Frame { bytes, decrypted }) => {
                let (mhz, dbm) = (self.ap.setup.mhz, self.ap.setup.dbm);
                self.input(Input::Frame {
                    bytes: &bytes,
                    mhz,
                    dbm,
                    decrypted,
                });
                Vec::new()
            }
            // The mark that a scan is over.
            (true, Air::Eapol(b)) if b.is_empty() => {
                self.input(Input::ScanDone);
                Vec::new()
            }
            (true, Air::Eapol(b)) => {
                self.input(Input::Eapol {
                    from: AP,
                    bytes: &b,
                });
                Vec::new()
            }
            (false, Air::Frame { bytes, .. }) => self.ap.receive_frame(&bytes),
            (false, Air::Eapol(b)) => self.ap.receive_eapol(&b),
        };
        for reply in replies {
            self.send(reply);
        }
    }

    pub fn settle(&mut self) {
        for _ in 0..1000 {
            if self.queue.is_empty() {
                return;
            }
            self.step();
        }
        panic!("the air does not get quiet");
    }

    /// Runs on, beacons and all, for `ms`.
    pub fn run(&mut self, ms: u64) {
        let until = self.now + ms;
        while self.now < until {
            self.settle();
            self.now += 100;
            if self.audible && self.station.is_up() {
                let beacon = self.ap.beacon();
                self.queue.push_back((true, beacon));
            }
            if self.now % 500 < 101 {
                for air in self.ap.timeout() {
                    self.send(air);
                }
            }
            if self.wake.is_some_and(|w| w <= self.now) {
                self.input(Input::Tick);
            }
        }
        self.settle();
    }

    pub fn downs(&self) -> Vec<Reason> {
        self.log
            .iter()
            .filter_map(|a| match a {
                Action::Down(r) => Some(*r),
                _ => None,
            })
            .collect()
    }

    pub fn installs(&self) -> Vec<(KeyKind, [u8; 16])> {
        self.log
            .iter()
            .filter_map(|a| match a {
                Action::InstallKey { kind, key, .. } => Some((*kind, *key.bytes())),
                _ => None,
            })
            .collect()
    }

    pub fn frames_sent(&self) -> usize {
        self.log
            .iter()
            .filter(|a| matches!(a, Action::SendFrame { .. } | Action::SendEapol(_)))
            .count()
    }
}
