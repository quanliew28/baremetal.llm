// SPDX-License-Identifier: BSD-3-Clause-Clear
// The order of the steps of joining and leaving follows Linux 6.12
// drivers/net/wireless/ath/ath11k (core.c, mac.c, dp.c)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The chip while it is on. What the station asks for ([`Action`]) becomes a
//! line of [`Step`]s; each is one command or one answer to wait for, so that no
//! call waits.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use wlan::channel::{Block, Width};
use wlan::radio::{Seen, Status};
use wlan::rsn::Security;
use wlan::{Abilities, Action, Input, Key, KeyKind, Mac, Password, Reason, Ssid, Station};

use super::air::{self, Heard};
use super::{Random, Wire};
use crate::dp::desc::Encap;
use crate::dp::{self, Dp, QueueSetup, DEFAULT_ROUTING};
use crate::listen::{CANCELLED, COUNTRY_MS, RUNNING_MS, SETTLE_MS};
use crate::mhi::CrashDump;
use crate::start::{Chip, Control};
use crate::wmi::cmd::{VDEV_PARAM_NSS, VDEV_PARAM_RX_DECAP_TYPE, VDEV_PARAM_TX_ENCAP_TYPE};
use crate::wmi::control::VDEV;
use crate::wmi::{self, Cipher, Event, PeerAssoc, Phy, ScanKind};
use crate::{Arena, Bar, Bus, Error, Firmware, LinkRegs, Memory, Say};

/// Radio settings ath11k makes when the interface starts (`wmi.h`).
const PDEV_PARAMS: [(u32, u32); 5] = [
    (0x22, 1), // quality of service for protected management frames
    (0x0a, 1), // dynamic bandwidth
    (0x23, 0), // no access category of its own for ARP
    (0x8f, 1), // mesh multicast
    (0x2c, 1), // the chip may rest while nothing is asked of it
];
/// `WMI_PEER_SET_DEFAULT_ROUTING`.
const PEER_PARAM_DEFAULT_ROUTING: u32 = 0x13;
/// Keep to the DTIM of the access point: it sends broadcasts then. 1 would be
/// to ignore it (`enum wmi_dtim_policy`), and nobody could find the phone.
const VDEV_PARAM_DTIM_POLICY: u32 = 0x47;
const DTIM_STICK: u32 = 3;
/// HTT's two encapsulations are the same numbers as the interface's.
const ETHERNET: u32 = 2;

const POLL_US: u32 = 200;
/// Between two looks for frames the chip was told of and has not taken.
const REMIND_MS: u64 = 10;
const READY_MS: u64 = 60_000;
const HTT_MS: u64 = 3_000;
/// An answer the chip owes.
const ANSWER_MS: u64 = 3_000;
/// A frame the chip is to have sent; after this it is given up on.
const SENT_MS: u64 = 300;
const SCAN_MS: u64 = 25_000;
const SCAN_RETRIES: u8 = 3;
const LEAVE_MS: u64 = 1_500;
/// Steps run in one poll.
const STEPS: usize = 32;
/// Steps waiting: more than any one link needs.
const MOST_STEPS: usize = 96;
/// Frames held for `receive`; the oldest goes.
const MOST_RECEIVED: usize = 128;

pub(super) struct Hw<'a, B, M> {
    pub bus: &'a mut B,
    pub mem: &'a mut M,
    pub firmware: &'a Firmware<'static>,
    pub say: &'a mut Say<'a>,
}

impl<B: Bus, M: Memory> Hw<'_, B, M> {
    fn now_ms(&mut self) -> u64 {
        self.bus.now_us() / 1000
    }
}

/// The access point we are with or joining.
struct Link {
    bssid: Mac,
    block: Block,
    max_dbm: i8,
    interval: u16,
    aid: u16,
    secured: bool,
    pmf: bool,
    tuned: bool,
    vdev_up: bool,
    pairwise: bool,
    /// Indexes of group keys in the chip.
    group: [bool; 4],
    up: bool,
    /// Packet numbers of protected management frames.
    sent_pn: u64,
    heard_pn: u64,
    /// A join was given up once already.
    aborted: bool,
}

/// What the chip has answered since asked.
#[derive(Default)]
struct Answers {
    mapped: bool,
    started: Option<u32>,
    associated: bool,
    key: Option<(u32, u32)>,
    stopped: bool,
    deleted: bool,
    vdev_deleted: bool,
    eapol_in_flight: u32,
    frames_in_flight: u32,
    country: bool,
}

enum Step {
    Add,
    Mapped,
    Queues(VecDeque<QueueSetup>, bool),
    Tune,
    Started,
    Associate(PeerAssoc),
    Associated,
    VdevUp,
    Frame {
        bytes: Vec<u8>,
        protect: bool,
    },
    Sent,
    Eapol(Vec<u8>),
    EapolGone,
    Install {
        kind: KeyKind,
        index: u16,
        key: Key,
        rsc: u64,
    },
    Installed {
        kind: KeyKind,
        index: u16,
    },
    BlockAck {
        tid: u8,
        start: Option<(u16, u16)>,
    },
    Up,
    Restart {
        block: Block,
        max_dbm: i8,
    },
    Down,
    Remove {
        index: u16,
        pairwise: bool,
    },
    Removed {
        index: u16,
    },
    Stop,
    Stopped,
    Delete,
    Gone,
}

/// An access point cannot make the line grow without end: of block
/// acknowledgements only the last word for each TID waits, so they push no
/// other step out.
fn queue(steps: &mut VecDeque<Step>, step: Step) {
    if let Step::BlockAck { tid, .. } = step {
        let same = |s: &&mut Step| matches!(s, Step::BlockAck { tid: t, .. } if *t == tid);
        if let Some(waiting) = steps.iter_mut().find(same) {
            *waiting = step;
            return;
        }
    }
    if steps.len() < MOST_STEPS || matches!(step, Step::Down) {
        steps.push_back(step);
    }
}

impl Step {
    fn name(&self) -> &'static str {
        match self {
            Step::Add => "the peer's queues",
            Step::Mapped => "the peer map",
            Step::Started => "the channel",
            Step::Associated => "the peer's association",
            Step::EapolGone => "a handshake frame to leave",
            Step::Installed { .. } | Step::Removed { .. } => "a key",
            Step::Stopped => "leaving the channel",
            Step::Gone => "the peer's removal",
            _ => "a command",
        }
    }
}

/// One scan the station asked for: listening first, then asking on the
/// channels where that is allowed.
struct ScanJob {
    passive: Vec<u16>,
    active: Vec<u16>,
    ssid: Ssid,
    asking: bool,
    running: bool,
    not_before: u64,
    deadline: u64,
    cancels: u8,
}

pub(super) struct Running<L> {
    link: L,
    arena: Arena,
    control: Control,
    wmi: wmi::Control,
    dp: Dp,
    remind_ms: u64,
    station: Station<Random>,
    random: Random,
    steps: VecDeque<Step>,
    /// Since when the first step has been waiting.
    waiting: Option<u64>,
    stop_scan_sent: bool,
    scan: Option<ScanJob>,
    wake: Option<u64>,
    peer: Option<Link>,
    answers: Answers,
    received: VecDeque<Vec<u8>>,
    dump: Option<CrashDump>,
    /// What the next join has: a password.
    secured: bool,
    /// Why the network was given up, until taken.
    failure: Option<&'static str>,
}

/// Does one thing with the commands.
macro_rules! wmi {
    ($r:ident, $hw:ident, $io:ident => $what:expr) => {{
        let mut regs = Bar {
            bus: &mut *$hw.bus,
            link: &mut $r.link,
        };
        let $io = &mut wmi::Io {
            regs: &mut regs,
            memory: &mut *$hw.mem,
        };
        $what
    }};
}

/// Does one thing with the data path.
macro_rules! data {
    ($r:ident, $hw:ident, $io:ident => $what:expr) => {{
        let mut regs = Bar {
            bus: &mut *$hw.bus,
            link: &mut $r.link,
        };
        let $io = &mut dp::Io::new($r.wmi.hal(), &mut regs, &mut *$hw.mem);
        $what
    }};
}

/// Why there is no network, in a fixed sentence.
fn sentence(reason: Reason) -> &'static str {
    use wlan::rsn::Security;
    match reason {
        Reason::NoCountry => "set the country first",
        Reason::NotFound => "network not found",
        Reason::WrongPassword => "wrong password",
        Reason::PasswordNeeded => "this network needs a password",
        Reason::NotProtected => "the network is open, so the password was not used",
        Reason::Unsupported(Security::Enterprise) => "networks with user names are not supported",
        Reason::Unsupported(Security::Weak) => "the network's encryption is too old to be safe",
        Reason::Unsupported(_) => "this kind of network is not supported",
        Reason::Refused(_) => "the network refused",
        Reason::TooFar => "the signal is too weak; move closer",
        Reason::NoAnswer => "the network does not answer",
        Reason::BeaconLost => "the network is no longer heard",
        Reason::SentAway(_) => "the network disconnected us",
        Reason::Downgrade => "the network changed its security while joining; not trusted",
        Reason::ForbiddenChannel => "the network moved to a channel not allowed",
        Reason::NoRandom => "no random numbers",
        Reason::Left => "disconnected",
    }
}

fn abilities() -> Abilities {
    // The commands tune 20 MHz only, and VHT would promise more.
    Abilities {
        widest: Width::Mhz20,
        vht: None,
        ..Abilities::default()
    }
}

/// A new address nobody owns: locally administered, for one station.
fn private_mac(random: Random) -> Result<Mac, Error> {
    let mut mac = [0; 6];
    if !random(&mut mac) {
        return Err(Error::State("no random numbers"));
    }
    mac[0] = mac[0] & !1 | 2;
    Ok(Mac(mac))
}

/// Stops the firmware as far as it answers.
fn stop_firmware<B: Bus, M: Memory>(
    control: &mut Control,
    link: &mut impl LinkRegs,
    hw: &mut Hw<'_, B, M>,
) {
    if let Err(e) = control.mhi.stop(hw.bus, link, hw.say) {
        (hw.say)(format_args!("stopping the firmware: {e:?}"));
    }
}

/// The parts set up with the firmware.
fn boot<B: Bus, M: Memory, L: LinkRegs>(
    hw: &mut Hw<'_, B, M>,
    arena: &mut Arena,
    link: &mut L,
    control: &mut Control,
    own: Mac,
) -> Result<(wmi::Control, Dp), Error> {
    let end = hw.now_ms() + READY_MS;
    while !control.wlfw.ready() {
        control.poll(hw.bus, hw.mem, arena, link, hw.firmware, hw.say)?;
        if hw.now_ms() >= end {
            return Err(Error::Timeout("firmware ready"));
        }
        hw.bus.delay_us(500);
    }
    (hw.say)(format_args!("firmware ready"));
    let now_ms = hw.now_ms();
    let mut wmi = wmi::Control::start(
        &mut wmi::Io {
            regs: &mut Bar {
                bus: &mut *hw.bus,
                link: &mut *link,
            },
            memory: &mut *hw.mem,
        },
        arena,
        now_ms,
    )?;
    wmi.set_own_mac(own);
    let shadow = wmi.hal().shadow_targets().to_vec();
    control.run(
        &mut Chip {
            bus: &mut *hw.bus,
            mem: &mut *hw.mem,
            arena,
            link,
            firmware: hw.firmware,
        },
        &shadow,
        hw.say,
    )?;
    // The rings and the reordering registers, before the commands begin
    // (ath11k_core_start).
    let mut regs = Bar {
        bus: &mut *hw.bus,
        link: &mut *link,
    };
    let dp = Dp::new(
        dp::Config {
            encap: Encap::Ethernet,
            ..dp::Config::default()
        },
        &mut dp::Io::new(wmi.hal(), &mut regs, &mut *hw.mem),
        arena,
    )?;
    Ok((wmi, dp))
}

impl<L: LinkRegs> Running<L> {
    /// Link up and firmware loaded; on an error all is off again.
    pub fn start<B: Bus, M: Memory, W: Wire<B, Link = L>>(
        hw: &mut Hw<'_, B, M>,
        wire: &mut W,
        random: Random,
    ) -> Result<Running<L>, Error> {
        let own = private_mac(random)?;
        let mut arena = Arena::new(hw.mem);
        let msi = arena.take(4096, 4096)?;
        hw.mem.write(msi, &[0; 16]);
        let mut link = wire.up(hw.bus, msi, hw.say)?;
        let control = Control::start(
            hw.bus,
            hw.mem,
            &mut arena,
            &mut link,
            hw.firmware,
            false,
            hw.say,
        );
        let mut control = match control {
            Ok(control) => control,
            Err(e) => {
                wire.down(hw.bus, link);
                return Err(e);
            }
        };
        match boot(hw, &mut arena, &mut link, &mut control, own) {
            Ok((wmi, dp)) => Ok(Running {
                link,
                arena,
                control,
                wmi,
                dp,
                remind_ms: 0,
                station: Station::new(Mac([0; 6]), abilities(), random),
                random,
                steps: VecDeque::new(),
                waiting: None,
                stop_scan_sent: false,
                scan: None,
                wake: None,
                peer: None,
                answers: Answers::default(),
                received: VecDeque::new(),
                dump: None,
                secured: false,
                failure: None,
            }),
            Err(e) => {
                (hw.say)(format_args!("wlfw: {}", control.wlfw.progress()));
                stop_firmware(&mut control, &mut link, hw);
                wire.down(hw.bus, link);
                Err(e)
            }
        }
    }

    /// Radio ready, data path announced, the country's channels in.
    pub fn finish_start<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        country: [u8; 2],
    ) -> Result<(), Error> {
        self.until(hw, RUNNING_MS, "the radio", |r| {
            r.control.wlfw.running() && r.wmi.ready()
        })?;
        self.station = Station::new(self.wmi.mac(), abilities(), self.random);
        for (param, value) in PDEV_PARAMS {
            wmi!(self, hw, io => self.wmi.set_pdev_param(io, param, value))?;
        }
        let nss = self.wmi.rf_chains();
        for (param, value) in [
            (VDEV_PARAM_TX_ENCAP_TYPE, ETHERNET),
            (VDEV_PARAM_RX_DECAP_TYPE, ETHERNET),
            (VDEV_PARAM_NSS, nss),
        ] {
            wmi!(self, hw, io => self.wmi.set_vdev_param(io, param, value))?;
        }
        self.dp.start();
        self.until(hw, HTT_MS, "the data path", |r| r.dp.ready())?;
        (hw.say)(format_args!("data path ready"));
        let mhi = &mut self.control.mhi;
        self.dump = Some(mhi.watch_crash(hw.bus, hw.mem, &mut self.arena, &mut self.link)?);
        wmi!(self, hw, io => self.wmi.set_country(io, country))?;
        self.until(hw, COUNTRY_MS, "the country's channels", |r| {
            r.answers.country
        })?;
        // The firmware cancels a scan begun right after a new channel list.
        let end = hw.now_ms() + SETTLE_MS;
        while hw.now_ms() < end {
            self.pump(hw)?;
            hw.bus.delay_us(POLL_US);
        }
        (hw.say)(format_args!(
            "radio ready: {} channels",
            self.wmi.channels().len()
        ));
        Ok(())
    }

    fn until<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        ms: u64,
        what: &'static str,
        done: impl Fn(&Self) -> bool,
    ) -> Result<(), Error> {
        let end = hw.now_ms() + ms;
        loop {
            self.pump(hw)?;
            if done(self) {
                return Ok(());
            }
            if hw.now_ms() >= end {
                return Err(Error::Timeout(what));
            }
            hw.bus.delay_us(POLL_US);
        }
    }

    /// Everything that arrived, taken and answered.
    fn pump<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) -> Result<(), Error> {
        self.control.poll(
            hw.bus,
            hw.mem,
            &mut self.arena,
            &mut self.link,
            hw.firmware,
            hw.say,
        )?;
        let now_ms = hw.now_ms();
        wmi!(self, hw, io => self.wmi.poll(io, now_ms))?;
        if let Some((status, address)) = hw.bus.fault() {
            return Err(Error::Fault { status, address });
        }
        while let Some(event) = self.wmi.next_event() {
            self.event(hw, event);
        }
        data!(self, hw, io => self.dp.poll(io));
        if now_ms >= self.remind_ms {
            self.remind_ms = now_ms + REMIND_MS;
            data!(self, hw, io => self.dp.remind(io));
        }
        while let Some(message) = self.dp.htt_pending() {
            match wmi!(self, hw, io => self.wmi.htt_send(io, message)) {
                Ok(()) => self.dp.htt_sent(),
                Err(Error::Full) => break,
                Err(e) => return Err(e),
            }
        }
        while let Some(message) = self.wmi.next_htt() {
            self.dp.htt_receive(&message);
        }
        while let Some(event) = self.dp.next_event() {
            match event {
                dp::Event::PeerMapped => {
                    (hw.say)(format_args!("peer mapped"));
                    self.answers.mapped = true;
                }
                dp::Event::PeerUnmapped => (hw.say)(format_args!("peer unmapped")),
                dp::Event::EapolSent { acked } => {
                    (hw.say)(format_args!("eapol sent, acknowledged: {acked}"));
                    self.answers.eapol_in_flight = self.answers.eapol_in_flight.saturating_sub(1);
                }
                dp::Event::NoPacketNumber => (hw.say)(format_args!(
                    "a group frame without a readable packet number: dropped"
                )),
                dp::Event::BadVersion { major } => {
                    return Err(Error::Refused {
                        what: "HTT version",
                        code: major,
                    });
                }
            }
        }
        while let Some(frame) = self.dp.receive() {
            self.frame_in(hw, frame);
        }
        if self.dp.stats().ring_faults > 0 {
            return Err(Error::Surprise {
                what: "data ring",
                found: 0,
            });
        }
        Ok(())
    }

    fn frame_in<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, frame: dp::Frame) {
        if !frame.eapol {
            if self.peer.as_ref().is_some_and(|p| p.up) {
                if self.received.len() >= MOST_RECEIVED {
                    self.received.pop_front();
                }
                self.received.push_back(frame.ethernet);
            }
            return;
        }
        let (Some(from), Some(bytes)) = (frame.ethernet.get(6..12), frame.ethernet.get(14..))
        else {
            return;
        };
        let mut mac = [0; 6];
        mac.copy_from_slice(from);
        (hw.say)(format_args!("eapol heard, {} bytes", bytes.len()));
        self.input_at(
            hw,
            Input::Eapol {
                from: Mac(mac),
                bytes,
            },
        );
    }

    fn event<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, event: Event) {
        match event {
            Event::Management { frame, mhz, dbm } => self.management(hw, &frame.0, mhz, dbm),
            Event::Scan { kind, reason, .. } => self.scan_event(hw, kind, reason),
            Event::Channels(list) => {
                let (channels, code) = (&list.channels, list.alpha2);
                (hw.say)(format_args!(
                    "{} channels for {}{}",
                    channels.len(),
                    char::from(code[0]),
                    char::from(code[1])
                ));
                // Before a country was asked for the firmware lists the world's.
                if code != *b"00" {
                    self.answers.country = true;
                    self.input_at(
                        hw,
                        Input::Country {
                            code: Some(code),
                            channels,
                        },
                    );
                }
            }
            Event::VdevStarted { status, .. } => self.answers.started = Some(status),
            Event::VdevStopped { .. } => self.answers.stopped = true,
            Event::VdevDeleted { .. } => self.answers.vdev_deleted = true,
            Event::PeerAssociated { .. } => self.answers.associated = true,
            Event::PeerDeleted { .. } => self.answers.deleted = true,
            Event::KeySet { index, status, .. } => self.answers.key = Some((index, status)),
            Event::ManagementSent { status, .. } => {
                (hw.say)(format_args!("management frame sent, status {status}"));
                self.answers.frames_in_flight = self.answers.frames_in_flight.saturating_sub(1);
            }
            Event::PeerKickedOut { .. } => (hw.say)(format_args!("the chip gave the peer up")),
            Event::Roam { reason, .. } => (hw.say)(format_args!("roam event, reason {reason}")),
            _ => {}
        }
    }

    fn management<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        frame: &[u8],
        mhz: u16,
        dbm: i8,
    ) {
        let own = self.wmi.mac();
        let opened;
        let (bytes, decrypted) = match air::heard(frame, own) {
            Heard::Clear(bytes) => (bytes, false),
            Heard::Decrypted(bytes, pn) => {
                let Some(peer) = self.peer.as_mut().filter(|p| p.pmf && p.pairwise) else {
                    return;
                };
                // A replay.
                if pn <= peer.heard_pn {
                    return;
                }
                peer.heard_pn = pn;
                opened = bytes;
                (opened.as_slice(), true)
            }
            Heard::Dropped => return,
        };
        // What the access point answers to us, for the log: kind and codes.
        if let (Some(&kind), true) = (bytes.first(), bytes.get(4..10) == Some(&own.0[..])) {
            let word = |at: usize| {
                bytes
                    .get(at..at + 2)
                    .map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))
            };
            match kind {
                0xb0 => (hw.say)(format_args!(
                    "heard authentication, sequence {}, status {}",
                    word(26),
                    word(28)
                )),
                0x10 => (hw.say)(format_args!(
                    "heard association answer, status {}",
                    word(26)
                )),
                0xc0 => (hw.say)(format_args!("heard deauthentication, reason {}", word(24))),
                0xa0 => (hw.say)(format_args!("heard disassociation, reason {}", word(24))),
                _ => {}
            }
        }
        self.input_at(
            hw,
            Input::Frame {
                bytes,
                mhz,
                dbm,
                decrypted,
            },
        );
    }

    fn input_at<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, input: Input<'_>) {
        let now = hw.now_ms();
        let actions = self.station.handle(input, now);
        self.take(hw, actions, now);
    }

    /// As [`Running::input_at`], for the radio.
    pub fn input<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        input: Input<'_>,
    ) -> Result<(), Error> {
        self.input_at(hw, input);
        Ok(())
    }

    pub fn join<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        ssid: Ssid,
        password: Option<Password>,
        shown: Security,
    ) -> Result<(), Error> {
        self.secured = password.is_some();
        self.failure = None;
        self.input(
            hw,
            Input::Connect {
                ssid,
                password,
                shown,
            },
        )
    }

    pub fn sae_names(&self) -> &[Ssid] {
        self.station.sae_names()
    }

    pub fn remember_sae(&mut self, names: &[Ssid]) {
        self.station.remember_sae(names);
    }

    fn take<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, actions: Vec<Action>, now: u64) {
        self.wake = None;
        for action in actions {
            match action {
                Action::Scan { channels, ssid } => {
                    let passive = channels.iter().map(|c| c.mhz).collect();
                    let active = channels.iter().filter(|c| c.active).map(|c| c.mhz);
                    self.scan = Some(ScanJob {
                        passive,
                        active: active.collect(),
                        ssid,
                        asking: false,
                        running: false,
                        not_before: now,
                        deadline: 0,
                        cancels: 0,
                    });
                    self.stop_scan_sent = false;
                }
                Action::Start {
                    bssid,
                    channel,
                    max_dbm,
                    beacon_interval,
                } => {
                    (hw.say)(format_args!(
                        "joining on {} MHz, at most {max_dbm} dBm",
                        channel.primary_mhz
                    ));
                    // The station joins only after a scan, and a scan is not
                    // reported over while steps wait: no teardown is left that
                    // would act on this link.
                    self.peer = Some(Link {
                        bssid,
                        block: channel,
                        max_dbm,
                        interval: beacon_interval,
                        aid: 0,
                        secured: self.secured,
                        pmf: false,
                        tuned: false,
                        vdev_up: false,
                        pairwise: false,
                        group: [false; 4],
                        up: false,
                        sent_pn: 0,
                        heard_pn: 0,
                        aborted: false,
                    });
                    self.push(Step::Add);
                }
                Action::Associated {
                    aid,
                    capability,
                    ies,
                    protected_management,
                } => {
                    let Some(peer) = &mut self.peer else {
                        continue;
                    };
                    peer.aid = aid;
                    peer.pmf = protected_management;
                    let assoc = air::peer_assoc(
                        VDEV,
                        peer.bssid,
                        aid,
                        capability,
                        &ies,
                        peer.block.primary_mhz,
                        peer.secured,
                        protected_management,
                    );
                    self.push(Step::Associate(assoc));
                    self.push(Step::Associated);
                    self.push(Step::VdevUp);
                }
                Action::SendFrame { bytes, protect } => {
                    self.push(Step::Frame { bytes, protect });
                }
                Action::SendEapol(bytes) => self.push(Step::Eapol(bytes)),
                Action::InstallKey {
                    kind,
                    index,
                    key,
                    rsc,
                } => {
                    if kind == KeyKind::Integrity {
                        // ath11k checks these in the host, and so does the
                        // station: the chip is not given them.
                        (hw.say)(format_args!("integrity key {index} kept by the host"));
                        continue;
                    }
                    // What was sent before has left under the old key.
                    if kind == KeyKind::Pairwise {
                        self.push(Step::EapolGone);
                    }
                    self.push(Step::Install {
                        kind,
                        index,
                        key,
                        rsc,
                    });
                    self.push(Step::Installed { kind, index });
                }
                Action::BlockAck { tid, start } => self.push(Step::BlockAck { tid, start }),
                Action::SetChannel { channel, max_dbm } => self.push(Step::Restart {
                    block: channel,
                    max_dbm,
                }),
                Action::Up => self.push(Step::Up),
                Action::Down(reason) => {
                    (hw.say)(format_args!("down: {reason:?}"));
                    if reason != Reason::Left && !self.station.wants() {
                        self.failure = Some(sentence(reason));
                    }
                    if let Some(peer) = &mut self.peer {
                        peer.up = false;
                    }
                    self.received.clear();
                    self.push(Step::Down);
                }
                Action::WakeAt(at) => self.wake = Some(at),
            }
        }
    }

    fn push(&mut self, step: Step) {
        queue(&mut self.steps, step);
    }

    /// Gives up this network: a join that cannot be carried out.
    fn abort<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, why: &'static str) {
        (hw.say)(format_args!("cannot join: {why}"));
        self.steps.clear();
        self.waiting = None;
        self.input_at(hw, Input::Disconnect);
        // Its goodbye has no channel to go out on.
        self.steps.retain(|s| matches!(s, Step::Down));
        // With no goal left the station says no `Down`: the peer goes anyway,
        // and only once, if it is its teardown that cannot be done.
        if let Some(peer) = &mut self.peer {
            if !core::mem::replace(&mut peer.aborted, true) && self.steps.is_empty() {
                self.push(Step::Down);
            }
        }
        self.failure = Some(why);
    }

    /// One call of the main loop. The sentence: why a network was given up.
    pub fn poll<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
    ) -> Result<Option<&'static str>, Error> {
        // The mark on the screen is drawn again from here.
        hw.bus.delay_us(0);
        self.pump(hw)?;
        let now = hw.now_ms();
        if self.wake.is_some_and(|at| now >= at) {
            self.wake = None;
            self.input_at(hw, Input::Tick);
        }
        self.drive_scan(hw)?;
        self.drive(hw)?;
        Ok(self.failure.take())
    }

    fn drive_scan<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) -> Result<(), Error> {
        let now = hw.now_ms();
        // Not while a link is being taken down.
        let busy = !self.steps.is_empty();
        let Some(job) = &mut self.scan else {
            return Ok(());
        };
        if job.running {
            if now >= job.deadline {
                return Err(Error::Timeout("the scan"));
            }
            return Ok(());
        }
        // An older scan is still under way.
        if self.wmi.scanning() {
            if !self.stop_scan_sent {
                self.stop_scan_sent = true;
                wmi!(self, hw, io => self.wmi.stop_scan(io))?;
            }
            return Ok(());
        }
        if busy || now < job.not_before {
            return Ok(());
        }
        let frequencies = if job.asking {
            &job.active
        } else {
            &job.passive
        };
        if !frequencies.is_empty() {
            let (asking, ssid) = (job.asking, job.ssid);
            let ssid = if asking { ssid.as_bytes() } else { &[] };
            match wmi!(self, hw, io => self.wmi.scan_for(io, frequencies, asking, ssid)) {
                Ok(()) => {
                    (hw.say)(format_args!(
                        "scan: {}, {} channels",
                        if asking { "asking" } else { "listening" },
                        frequencies.len()
                    ));
                    job.running = true;
                    job.deadline = now + SCAN_MS;
                    return Ok(());
                }
                Err(Error::Full) => return Ok(()),
                Err(Error::State(why)) => (hw.say)(format_args!("scan not started: {why}")),
                Err(e) => return Err(e),
            }
        }
        self.scan = None;
        (hw.say)(format_args!(
            "scan over: {} networks",
            self.station.networks().len()
        ));
        self.input_at(hw, Input::ScanDone);
        Ok(())
    }

    fn scan_event<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        kind: ScanKind,
        reason: u32,
    ) {
        if !matches!(
            kind,
            ScanKind::Completed | ScanKind::StartFailed | ScanKind::Dequeued
        ) {
            return;
        }
        let now = hw.now_ms();
        let Some(job) = self.scan.as_mut().filter(|j| j.running) else {
            return;
        };
        job.running = false;
        if kind == ScanKind::Completed && reason == CANCELLED && job.cancels < SCAN_RETRIES {
            (hw.say)(format_args!("scan cancelled by the chip, again"));
            job.cancels += 1;
            job.not_before = now + SETTLE_MS;
        } else if job.asking {
            job.passive.clear();
            job.active.clear();
        } else {
            job.asking = true;
        }
    }

    /// Runs the steps in order until one has to wait.
    fn drive<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) -> Result<(), Error> {
        for _ in 0..STEPS {
            let Some(mut step) = self.steps.pop_front() else {
                return Ok(());
            };
            let now = hw.now_ms();
            let since = *self.waiting.get_or_insert(now);
            let done = match self.step(hw, &mut step, now - since) {
                Ok(done) => done,
                Err(Error::Full) => false,
                Err(Error::State(why)) => {
                    (hw.say)(format_args!("not possible now: {why}"));
                    self.abort(hw, "the network's channel may not be used");
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            if !done {
                if now - since >= ANSWER_MS {
                    return Err(Error::Timeout(step.name()));
                }
                self.steps.push_front(step);
                return Ok(());
            }
            self.waiting = None;
        }
        Ok(())
    }

    /// `Ok(true)`: done; else to be tried again. `waited` is in milliseconds.
    fn step<B: Bus, M: Memory>(
        &mut self,
        hw: &mut Hw<'_, B, M>,
        step: &mut Step,
        waited: u64,
    ) -> Result<bool, Error> {
        // A step for a link that is gone.
        let Some(peer) = &mut self.peer else {
            return Ok(true);
        };
        let bssid = peer.bssid;
        let answers = &mut self.answers;
        match step {
            Step::Add => {
                if self.wmi.scanning() {
                    if !self.stop_scan_sent {
                        self.stop_scan_sent = true;
                        wmi!(self, hw, io => self.wmi.stop_scan(io))?;
                    }
                    return Ok(false);
                }
                self.scan = None;
                let own = self.wmi.mac();
                let setups = data!(self, hw, io => self.dp.add_peer(io, VDEV as u8, own, bssid));
                let setups = match setups {
                    Ok(setups) => setups,
                    // The queues of the last one are still being flushed.
                    Err(Error::State(_)) => return Ok(false),
                    Err(e) => return Err(e),
                };
                *answers = Answers {
                    country: true,
                    ..Answers::default()
                };
                wmi!(self, hw, io => self.wmi.peer_create(io, bssid))?;
                // ath11k on this chip: the peer before the channel.
                for next in [
                    Step::Started,
                    Step::Tune,
                    Step::Queues(setups.into(), false),
                    Step::Mapped,
                ] {
                    self.steps.push_front(next);
                }
                Ok(true)
            }
            Step::Mapped => Ok(answers.mapped),
            Step::Queues(setups, routed) => {
                if !*routed {
                    wmi!(self, hw, io => self.wmi.set_peer_param(
                        io,
                        bssid,
                        PEER_PARAM_DEFAULT_ROUTING,
                        DEFAULT_ROUTING
                    ))?;
                    *routed = true;
                }
                while let Some(q) = setups.front() {
                    let (tid, at, window) = (q.tid, q.address as u32, q.window as u16);
                    wmi!(self, hw, io => self.wmi.reorder_queue(io, bssid, tid, at, Some(window)))?;
                    setups.pop_front();
                }
                Ok(true)
            }
            Step::Tune => {
                let (mhz, interval) = (peer.block.primary_mhz, peer.interval);
                self.wmi.limit_power(Some(peer.max_dbm));
                answers.started = None;
                wmi!(self, hw, io => self.wmi.vdev_start(io, mhz, Phy::Ht, &[], interval, 1, false))?;
                peer.tuned = true;
                Ok(true)
            }
            Step::Started => match answers.started {
                None => Ok(false),
                Some(0) => {
                    (hw.say)(format_args!("channel started"));
                    Ok(true)
                }
                Some(code) => Err(Error::Refused {
                    what: "the channel",
                    code,
                }),
            },
            Step::Associate(assoc) => {
                answers.associated = false;
                wmi!(self, hw, io => self.wmi.associate(io, assoc))?;
                Ok(true)
            }
            Step::Associated => Ok(answers.associated),
            Step::VdevUp => {
                let aid = peer.aid;
                wmi!(self, hw, io => self.wmi.vdev_up(io, aid, bssid))?;
                wmi!(self, hw, io => self.wmi.set_vdev_param(io, VDEV_PARAM_DTIM_POLICY, DTIM_STICK))?;
                peer.vdev_up = true;
                (hw.say)(format_args!("interface up, association {aid}"));
                Ok(true)
            }
            Step::Frame { bytes, protect } => {
                if !peer.tuned {
                    return Ok(true);
                }
                let sealed;
                let out = if *protect {
                    if !peer.pairwise {
                        return Ok(true);
                    }
                    peer.sent_pn += 1;
                    let Some(frame) = air::seal(bytes, peer.sent_pn) else {
                        return Ok(true);
                    };
                    sealed = frame;
                    &sealed
                } else {
                    &*bytes
                };
                match wmi!(self, hw, io => self.wmi.send_management(io, out)) {
                    Ok(_) => answers.frames_in_flight += 1,
                    Err(Error::State(why)) => {
                        (hw.say)(format_args!("frame not sent: {why}"));
                        return Ok(true);
                    }
                    Err(e) => return Err(e),
                }
                let kind = match bytes.first() {
                    Some(0x00) => "association request",
                    Some(0xb0) => "authentication",
                    Some(0xc0) => "deauthentication",
                    Some(0x40) => "probe request",
                    Some(0xd0) => "action",
                    _ => "management",
                };
                (hw.say)(format_args!("sending {kind}, {} bytes", out.len()));
                Ok(true)
            }
            Step::Sent => Ok(answers.frames_in_flight == 0 || waited >= SENT_MS),
            Step::Eapol(bytes) => {
                let mut frame = Vec::with_capacity(14 + bytes.len());
                frame.extend(bssid.0);
                frame.extend(self.wmi.mac().0);
                frame.extend([0x88, 0x8e]);
                frame.extend_from_slice(bytes);
                let encrypted = peer.pairwise;
                data!(self, hw, io => self.dp.send_eapol(io, &frame, encrypted))?;
                answers.eapol_in_flight += 1;
                Ok(true)
            }
            Step::EapolGone => Ok(answers.eapol_in_flight == 0),
            Step::Install {
                kind,
                index,
                key,
                rsc,
            } => {
                answers.key = None;
                let key = wmi::Key {
                    vdev: VDEV,
                    peer: bssid,
                    index: *index as u8,
                    pairwise: *kind == KeyKind::Pairwise,
                    cipher: Cipher::Ccmp,
                    data: key.bytes(),
                    counter: *rsc,
                };
                wmi!(self, hw, io => self.wmi.install_key(io, key))?;
                if *kind == KeyKind::Group {
                    self.dp.group_key(*index as u8, *rsc);
                }
                Ok(true)
            }
            Step::Installed { kind, index } => {
                let Some((_, status)) = answers.key.filter(|(i, _)| *i == u32::from(*index)) else {
                    return Ok(false);
                };
                if status != 0 {
                    return Err(Error::Refused {
                        what: "a key",
                        code: status,
                    });
                }
                (hw.say)(format_args!("key in: {kind:?} {index}"));
                if *kind == KeyKind::Pairwise {
                    peer.pairwise = true;
                    peer.sent_pn = 0;
                    peer.heard_pn = 0;
                    // A new key over a link that is up: the numbers start over.
                    if peer.up {
                        self.dp.keys_installed()?;
                    }
                } else if let Some(slot) = peer.group.get_mut(usize::from(*index)) {
                    *slot = true;
                }
                Ok(true)
            }
            Step::BlockAck { tid, start } => {
                let setup = match *start {
                    Some((first, window)) => self.dp.block_ack_start(*tid, first, window.into()),
                    None => self.dp.block_ack_stop(*tid),
                };
                let q = match setup {
                    Ok(q) => q,
                    Err(Error::State(why)) => {
                        (hw.say)(format_args!("block ack not set: {why}"));
                        return Ok(true);
                    }
                    Err(e) => return Err(e),
                };
                let (tid, at, window) = (q.tid, q.address as u32, q.window as u16);
                wmi!(self, hw, io => self.wmi.reorder_queue(io, bssid, tid, at, Some(window)))?;
                Ok(true)
            }
            Step::Up => {
                wmi!(self, hw, io => self.wmi.authorize(io, bssid))?;
                if peer.secured {
                    self.dp.keys_installed()?;
                }
                peer.up = true;
                (hw.say)(format_args!("up"));
                Ok(true)
            }
            Step::Restart { block, max_dbm } => {
                let (mhz, interval) = (block.primary_mhz, peer.interval);
                peer.block = *block;
                peer.max_dbm = *max_dbm;
                self.wmi.limit_power(Some(*max_dbm));
                answers.started = None;
                wmi!(self, hw, io => self.wmi.vdev_restart(io, mhz, Phy::Ht, interval))?;
                (hw.say)(format_args!("moving to {mhz} MHz"));
                self.steps.push_front(Step::VdevUp);
                self.steps.push_front(Step::Started);
                Ok(true)
            }
            Step::Down => {
                let group = peer.group;
                let mut next = alloc::vec![Step::Sent];
                if peer.pairwise {
                    next.push(Step::Remove {
                        index: 0,
                        pairwise: true,
                    });
                    next.push(Step::Removed { index: 0 });
                }
                for (index, _) in group.iter().enumerate().filter(|(_, held)| **held) {
                    let index = index as u16;
                    next.push(Step::Remove {
                        index,
                        pairwise: false,
                    });
                    next.push(Step::Removed { index });
                }
                if peer.tuned {
                    next.push(Step::Stop);
                    next.push(Step::Stopped);
                }
                next.push(Step::Delete);
                next.push(Step::Gone);
                for step in next.into_iter().rev() {
                    self.steps.push_front(step);
                }
                Ok(true)
            }
            Step::Remove { index, pairwise } => {
                answers.key = None;
                let key = wmi::Key {
                    vdev: VDEV,
                    peer: bssid,
                    index: *index as u8,
                    pairwise: *pairwise,
                    cipher: Cipher::None,
                    data: &[],
                    counter: 0,
                };
                wmi!(self, hw, io => self.wmi.install_key(io, key))?;
                Ok(true)
            }
            // The peer goes anyway.
            Step::Removed { index } => {
                Ok(answers.key.is_some_and(|(i, _)| i == u32::from(*index)) || waited >= SENT_MS)
            }
            Step::Stop => {
                answers.stopped = false;
                if peer.vdev_up {
                    wmi!(self, hw, io => self.wmi.vdev_down(io))?;
                    peer.vdev_up = false;
                }
                wmi!(self, hw, io => self.wmi.vdev_stop(io))?;
                Ok(true)
            }
            Step::Stopped => Ok(answers.stopped),
            Step::Delete => {
                self.dp.remove_peer();
                answers.deleted = false;
                wmi!(self, hw, io => self.wmi.peer_delete(io, bssid))?;
                Ok(true)
            }
            Step::Gone => {
                if !answers.deleted {
                    return Ok(false);
                }
                self.peer = None;
                self.wmi.limit_power(None);
                (hw.say)(format_args!("link gone"));
                Ok(true)
            }
        }
    }

    /// The peer of an access point that does not exist, on a real channel: the
    /// steps of a join up to its first frame, and back. Nothing is sent.
    pub fn trial<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) -> Result<(), Error> {
        let Some(channel) = self.wmi.channels().iter().find(|c| !c.radar).copied() else {
            return Err(Error::State("no channel"));
        };
        // Locally administered: nobody's.
        let bssid = Mac([0x02, 0, 0, 0, 0, 0x01]);
        self.peer = Some(Link {
            bssid,
            block: Block {
                primary_mhz: channel.mhz,
                width: Width::Mhz20,
                center_mhz: channel.mhz,
            },
            max_dbm: channel.max_dbm,
            interval: 100,
            aid: 0,
            secured: false,
            pmf: false,
            tuned: false,
            vdev_up: false,
            pairwise: false,
            group: [false; 4],
            up: false,
            sent_pn: 0,
            heard_pn: 0,
            aborted: false,
        });
        for step in [Step::Add, Step::Down] {
            self.push(step);
            while !self.steps.is_empty() {
                self.pump(hw)?;
                self.drive(hw)?;
                hw.bus.delay_us(POLL_US);
            }
        }
        Ok(())
    }

    pub fn send<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>, ethernet: &[u8]) -> bool {
        if !self.peer.as_ref().is_some_and(|p| p.up) {
            return false;
        }
        data!(self, hw, io => self.dp.send(io, ethernet)).is_ok()
    }

    pub fn receive(&mut self) -> Option<Vec<u8>> {
        self.received.pop_front()
    }

    pub fn mac(&self) -> Mac {
        self.wmi.mac()
    }

    /// `None`: nothing under way.
    pub fn status(&self) -> Option<Status> {
        if self.peer.as_ref().is_some_and(|p| p.up) {
            Some(Status::Up)
        } else if self.station.wants() {
            Some(Status::Joining)
        } else if self.scan.is_some() {
            Some(Status::Scanning)
        } else {
            None
        }
    }

    /// Strongest first, one for each name and security; hidden ones are left
    /// out.
    pub fn seen(&self) -> Vec<Seen> {
        let mut out: Vec<Seen> = Vec::new();
        for n in self.station.networks().iter().filter(|n| !n.hidden) {
            match out
                .iter_mut()
                .find(|s| s.ssid == n.ssid && s.security == n.security)
            {
                Some(s) if n.dbm > s.dbm => (s.mhz, s.dbm) = (n.mhz, n.dbm),
                Some(_) => {}
                None => out.push(Seen {
                    ssid: n.ssid,
                    security: n.security,
                    mhz: n.mhz,
                    dbm: n.dbm,
                }),
            }
        }
        out.sort_by_key(|s| -i16::from(s.dbm));
        out
    }

    /// Leaves the network and removes the interface, waiting a bounded time.
    pub fn shut_down<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) -> Result<(), Error> {
        self.scan = None;
        self.input_at(hw, Input::Disconnect);
        self.scan = None;
        let end = hw.now_ms() + LEAVE_MS;
        while !self.steps.is_empty() && hw.now_ms() < end {
            self.pump(hw)?;
            self.drive(hw)?;
            hw.bus.delay_us(POLL_US);
        }
        if self.wmi.ready() {
            self.answers.vdev_deleted = false;
            wmi!(self, hw, io => self.wmi.shut_down(io))?;
            self.until(hw, SENT_MS, "removing the interface", |r| {
                r.answers.vdev_deleted
            })?;
        }
        Ok(())
    }

    /// Where the firmware stopped, if it did by itself.
    pub fn say_crash<B: Bus, M: Memory>(&mut self, hw: &mut Hw<'_, B, M>) {
        if let Some(dump) = self.dump.take() {
            let counts = (self.wmi.counts, self.dp.stats());
            (hw.say)(format_args!(
                "crash: {counts:?}, mhi {:?}",
                self.control.mhi.counts()
            ));
            self.control
                .mhi
                .say_crash(hw.bus, hw.mem, &mut self.link, dump, hw.say);
        }
    }

    /// The firmware stopped; the link is the caller's to take down.
    pub fn stop<B: Bus, M: Memory>(mut self, hw: &mut Hw<'_, B, M>) -> L {
        stop_firmware(&mut self.control, &mut self.link, hw);
        self.link
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flood_of_block_acks_pushes_nothing_out() {
        let mut steps = VecDeque::new();
        for i in 0..10_000u16 {
            let start = Some((i, 64));
            queue(
                &mut steps,
                Step::BlockAck {
                    tid: (i % 8) as u8,
                    start,
                },
            );
        }
        queue(&mut steps, Step::Up);
        assert_eq!(steps.len(), 9);
        // The last word is the one that waits.
        assert!(matches!(
            steps.front(),
            Some(Step::BlockAck {
                tid: 0,
                start: Some((9992, _))
            })
        ));
    }
}
