// SPDX-License-Identifier: BSD-3-Clause-Clear
// The order of commands follows Linux 6.12
// drivers/net/wireless/ath/ath11k (core.c, mac.c)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The station's side of the command channel. Call [`Control::poll`] often; no
//! call waits.
//!
//! Start: HTC ready, the HTT and WMI services, setup complete, the firmware's
//! service ready, init, ready, one station interface with sleeping off. Joining
//! is one call a step; each step's answer is an [`Event`]:
//!
//! 1. [`Control::peer_create`] (then the data part waits for its HTT peer map)
//! 2. [`Control::vdev_start`] -> `VdevStarted`
//! 3. authentication and association with [`Control::send_management`]
//! 4. [`Control::associate`] -> `PeerAssociated`
//! 5. [`Control::vdev_up`], the handshake, [`Control::install_key`] -> `KeySet`
//! 6. [`Control::authorize`]
//!
//! Regulatory: without a country nothing is sent, scans only listen, and the
//! firmware's list is taken as listen-only. With one, only the channels listed
//! for it, never with radar, never with more power than listed; on a
//! listen-only channel nothing is sent before a beacon was heard there.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use wlan::{Channel, Mac};

use super::cmd::{self, Key, PeerAssoc, Phy};
use super::event::{self, Event, ScanKind, Services};
use super::reg::Regulatory;
use crate::ce::{pipes_of, service, Ce};
use crate::htc::{Htc, Received};
use crate::{Arena, Error, Hal, Memory, Regs};

/// What the calls reach the chip with.
#[allow(missing_debug_implementations)] // the caller's own parts
pub struct Io<'a, R: Regs, M: Memory> {
    pub regs: &'a mut R,
    pub memory: &'a mut M,
}

/// The firmware must answer the whole start within this.
const START_TIMEOUT_MS: u64 = 10_000;
/// The station's interface.
pub const VDEV: u32 = 0;
/// Commands waiting for a credit, events waiting for the caller.
const QUEUED_COMMANDS: usize = 32;
const QUEUED_EVENTS: usize = 128;
/// The pipe of the packet log.
const PACKET_LOG: u8 = 5;
/// Messages taken in one poll.
const POLL_BUDGET: usize = 64;
/// Management frames in flight.
const MGMT_BUFFERS: u32 = 4;
const MGMT_BUFFER: u32 = 2048;
/// Frequencies with a heard beacon that are remembered.
const HEARD: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Waiting for HTC's ready.
    Starting,
    /// Asked for the HTT service, then WMI.
    ConnectingHtt,
    ConnectingWmi,
    /// Waiting for the firmware's service ready.
    Waiting,
    /// Init sent.
    Initializing,
    /// Commands may be given.
    Ready,
}

/// Things that did not fit, counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub unknown_events: u32,
    pub malformed: u32,
    pub dropped_events: u32,
    pub refused_country: u32,
    /// Packet log messages thrown away.
    pub packet_logs: u32,
}

#[derive(Debug)]
pub struct Control {
    hal: Hal,
    ce: Ce,
    htc: Htc,
    state: State,
    started_ms: u64,
    wmi: u8,
    htt: u8,
    commands: VecDeque<Vec<u8>>,
    events: VecDeque<Event>,
    htt_messages: VecDeque<Vec<u8>>,
    services: Services,
    rf_chains: u32,
    ext_ready: bool,
    mac: Mac,
    country: Option<[u8; 2]>,
    /// The last list, as the firmware sent it.
    list: Option<Regulatory>,
    /// Frequencies a beacon was heard on.
    heard: Vec<u16>,
    /// The channel the interface is started on.
    tuned: Option<Channel>,
    mgmt: u32,
    /// Less than the list's power, if the network or its country says so.
    power_limit: Option<i8>,
    mgmt_busy: [bool; MGMT_BUFFERS as usize],
    scanning: bool,
    /// The numbers of the first events not known, for the log.
    unknown: Vec<u32>,
    pub counts: Counts,
}

impl Control {
    /// Sets up the rings and pipes. The firmware must be running already (WLFW
    /// ready) and have been told [`Hal::shadow_targets`] and the pipe tables.
    pub fn start<R: Regs, M: Memory>(
        io: &mut Io<R, M>,
        arena: &mut Arena,
        now_ms: u64,
    ) -> Result<Control, Error> {
        let hal = Hal::new(io.memory, arena)?;
        let ce = Ce::new(&hal, io.regs, io.memory, arena)?;
        let mgmt = arena.take(MGMT_BUFFERS * MGMT_BUFFER, 8)?;
        Ok(Control {
            hal,
            ce,
            htc: Htc::new(),
            state: State::Starting,
            started_ms: now_ms,
            wmi: 0,
            htt: 0,
            commands: VecDeque::new(),
            events: VecDeque::new(),
            htt_messages: VecDeque::new(),
            services: Services::default(),
            rf_chains: 2,
            ext_ready: false,
            mac: Mac([0; 6]),
            country: None,
            list: None,
            heard: Vec::new(),
            tuned: None,
            mgmt,
            power_limit: None,
            mgmt_busy: [false; MGMT_BUFFERS as usize],
            scanning: false,
            unknown: Vec::new(),
            counts: Counts::default(),
        })
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn ready(&self) -> bool {
        self.state == State::Ready
    }

    /// This station's address, from the firmware.
    pub fn mac(&self) -> Mac {
        self.mac
    }

    pub fn services(&self) -> &Services {
        &self.services
    }

    pub fn hal(&self) -> &Hal {
        &self.hal
    }

    /// The address to use if the chip has none. Before the radio is ready.
    pub fn set_own_mac(&mut self, mac: Mac) {
        self.mac = mac;
    }

    /// The numbers of the first events not known.
    pub fn unknown(&self) -> &[u32] {
        &self.unknown
    }

    /// Antennas in use, from the firmware.
    pub fn rf_chains(&self) -> u32 {
        self.rf_chains
    }

    pub fn scanning(&self) -> bool {
        self.scanning
    }

    /// The channels that may be used now.
    pub fn channels(&self) -> Vec<Channel> {
        let Some(list) = &self.list else {
            return Vec::new();
        };
        let known = self.country.is_some_and(|c| c == list.alpha2);
        list.channels
            .iter()
            .filter(|c| !c.radar)
            .map(|&c| Channel {
                passive: c.passive || !known,
                ..c
            })
            .collect()
    }

    /// The oldest event not yet taken.
    pub fn next_event(&mut self) -> Option<Event> {
        self.events.pop_front()
    }

    /// The next HTT message (for the data part).
    pub fn next_htt(&mut self) -> Option<Vec<u8>> {
        self.htt_messages.pop_front()
    }

    /// Sends an HTT message (for the data part).
    pub fn htt_send<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        body: &[u8],
    ) -> Result<(), Error> {
        if self.htt == 0 {
            return Err(Error::State("HTT not connected"));
        }
        if !self.ce.can_send(io.memory, self.htc.pipe(self.htt))? {
            return Err(Error::Full);
        }
        let message = self.htc.frame(self.htt, body)?;
        self.transmit(io, self.htt, &message)
    }

    fn transmit<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        endpoint: u8,
        message: &[u8],
    ) -> Result<(), Error> {
        let pipe = self.htc.pipe(endpoint);
        self.ce.send(
            &self.hal,
            io.regs,
            io.memory,
            pipe,
            u16::from(endpoint),
            message,
        )
    }

    fn control_message<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        message: &[u8],
    ) -> Result<(), Error> {
        let (up, _) = pipes_of(service::CONTROL).ok_or(Error::State("no control pipe"))?;
        self.ce.send(&self.hal, io.regs, io.memory, up, 0, message)
    }

    /// Takes what arrived, moves the start along and sends what waits.
    pub fn poll<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        now_ms: u64,
    ) -> Result<(), Error> {
        let mut budget = POLL_BUDGET;
        // HTT and HTC on pipe 1, WMI on pipe 2.
        for pipe in [1, 2] {
            while budget > 0 {
                let got = self.ce.receive(&self.hal, io.regs, io.memory, pipe)?;
                let Some(message) = got else {
                    break;
                };
                budget -= 1;
                self.arrived(io, &message)?;
            }
        }
        // The packet log's pipe: nothing on it is wanted, but the chip must not
        // be left waiting for room.
        while budget > 0
            && self
                .ce
                .receive(&self.hal, io.regs, io.memory, PACKET_LOG)?
                .is_some()
        {
            budget -= 1;
            self.counts.packet_logs += 1;
        }
        self.ce.reclaim(io.memory)?;
        self.flush(io)?;
        if self.state != State::Ready && now_ms.saturating_sub(self.started_ms) > START_TIMEOUT_MS {
            return Err(Error::Timeout(match self.state {
                State::Starting => "HTC ready",
                State::ConnectingHtt | State::ConnectingWmi => "HTC service",
                State::Waiting => "WMI service ready",
                _ => "WMI ready",
            }));
        }
        Ok(())
    }

    fn arrived<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        message: &[u8],
    ) -> Result<(), Error> {
        let received = match self.htc.receive(message) {
            Ok(received) => received,
            Err(Error::Malformed(_)) => {
                self.counts.malformed += 1;
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        match received {
            Received::Ready if self.state == State::Starting => {
                let message = self.htc.connect(service::HTT)?;
                self.control_message(io, &message)?;
                self.state = State::ConnectingHtt;
            }
            Received::Connected(c) if self.state == State::ConnectingHtt => {
                self.htt = c.endpoint;
                let message = self.htc.connect(service::WMI_CONTROL)?;
                self.control_message(io, &message)?;
                self.state = State::ConnectingWmi;
            }
            Received::Connected(c) if self.state == State::ConnectingWmi => {
                self.wmi = c.endpoint;
                let message = self.htc.setup_complete()?;
                self.control_message(io, &message)?;
                self.state = State::Waiting;
            }
            Received::Message { endpoint, data } if endpoint == self.wmi && self.wmi != 0 => {
                self.event(data)?;
            }
            Received::Message { endpoint, data } if endpoint == self.htt && self.htt != 0 => {
                if self.htt_messages.len() >= QUEUED_EVENTS {
                    self.htt_messages.pop_front();
                    self.counts.dropped_events += 1;
                }
                self.htt_messages.push_back(data.to_vec());
            }
            _ => {}
        }
        Ok(())
    }

    fn event(&mut self, data: &[u8]) -> Result<(), Error> {
        let event = match event::parse(data) {
            Ok(Some(event)) => event,
            Ok(None) => return Ok(()),
            Err(Error::Malformed(_)) => {
                self.counts.malformed += 1;
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        match &event {
            Event::Unknown(number) => {
                if self.unknown.len() < 16 {
                    self.unknown.push(*number);
                }
                self.counts.unknown_events += 1;
                return Ok(());
            }
            Event::ServiceReady {
                services,
                rf_chains,
            } => {
                self.services.merge(services);
                self.rf_chains = (*rf_chains).clamp(1, 4);
            }
            Event::ServicesAvailable(more) => self.services.merge(more),
            Event::ServiceReadyExt => {
                // With service 220 a second extended event follows.
                if !self.services.has(220) {
                    self.send_init()?;
                }
                self.ext_ready = true;
            }
            Event::ServiceReadyExt2 => self.send_init()?,
            Event::Ready { status, mac } => {
                if *status != 0 {
                    return Err(Error::Refused {
                        what: "WMI init",
                        code: *status,
                    });
                }
                if self.state == State::Initializing {
                    self.state = State::Ready;
                    // This phone's chip has no address of its own and says
                    // zero; the firmware stops at the first peer without one.
                    if mac.0 != [0; 6] {
                        self.mac = *mac;
                    }
                    self.queue(cmd::both_bands())?;
                    for command in cmd::antennas(self.rf_chains) {
                        self.queue(command)?;
                    }
                    self.queue(cmd::vdev_create(VDEV, self.mac, self.rf_chains))?;
                    self.queue(cmd::power_save_off(VDEV))?;
                    self.queue_channel_list()?;
                }
            }
            Event::Channels(list) => {
                if !list.ok {
                    self.counts.refused_country += 1;
                } else {
                    self.list = Some(list.clone());
                    self.heard.clear();
                    if self.state == State::Ready {
                        self.queue_channel_list()?;
                    }
                    let channels = self.channels();
                    let alpha2 = list.alpha2;
                    self.emit(Event::Channels(Regulatory {
                        ok: true,
                        alpha2,
                        channels,
                    }));
                    return Ok(());
                }
            }
            Event::Scan { kind, scan_id, .. } if *scan_id == cmd::SCAN_ID => {
                if matches!(
                    kind,
                    ScanKind::Completed | ScanKind::StartFailed | ScanKind::Dequeued
                ) {
                    self.scanning = false;
                }
            }
            Event::Management { frame, mhz, .. } => {
                // A beacon or probe response.
                let beacon = frame.0.first().is_some_and(|&b| b == 0x80 || b == 0x50);
                if beacon && !self.heard.contains(mhz) && self.heard.len() < HEARD {
                    self.heard.push(*mhz);
                }
            }
            Event::ManagementSent { id, .. } => {
                if let Some(busy) = self.mgmt_busy.get_mut(*id as usize) {
                    *busy = false;
                }
            }
            _ => {}
        }
        self.emit(event);
        Ok(())
    }

    fn emit(&mut self, event: Event) {
        if self.events.len() >= QUEUED_EVENTS {
            self.events.pop_front();
            self.counts.dropped_events += 1;
        }
        self.events.push_back(event);
    }

    fn send_init(&mut self) -> Result<(), Error> {
        if self.state == State::Waiting {
            self.queue(cmd::init(self.rf_chains, self.services.reg_cc_ext()))?;
            self.state = State::Initializing;
        }
        Ok(())
    }

    fn queue(&mut self, command: Vec<u8>) -> Result<(), Error> {
        if self.commands.len() >= QUEUED_COMMANDS {
            return Err(Error::Full);
        }
        self.commands.push_back(command);
        Ok(())
    }

    fn queue_channel_list(&mut self) -> Result<(), Error> {
        let channels = self.channels();
        if channels.is_empty() {
            return Ok(());
        }
        let command = cmd::scan_channel_list(&channels, false);
        // Only the newest list waits: events cannot fill the queue.
        self.commands.retain(|c| c.get(..4) != command.get(..4));
        self.queue(command)
    }

    /// Sends queued commands while there are credits.
    fn flush<R: Regs, M: Memory>(&mut self, io: &mut Io<R, M>) -> Result<(), Error> {
        while let Some(command) = self.commands.front() {
            if !self.ce.can_send(io.memory, self.htc.pipe(self.wmi))? {
                break;
            }
            let message = match self.htc.frame(self.wmi, command) {
                Ok(message) => message,
                Err(Error::Full) => break,
                Err(e) => return Err(e),
            };
            self.transmit(io, self.wmi, &message)?;
            wipe(message);
            if let Some(command) = self.commands.pop_front() {
                wipe(command);
            }
        }
        Ok(())
    }

    fn command<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        command: Vec<u8>,
    ) -> Result<(), Error> {
        if self.state != State::Ready {
            wipe(command);
            return Err(Error::State("firmware not ready"));
        }
        self.queue(command)?;
        self.flush(io)
    }

    /// Sets the country the user gave; the list comes back as `Channels`.
    pub fn set_country<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        alpha2: [u8; 2],
    ) -> Result<(), Error> {
        if !alpha2.iter().all(u8::is_ascii_uppercase) {
            return Err(Error::State("country code"));
        }
        self.country = Some(alpha2);
        self.command(io, cmd::set_country(alpha2))
    }

    /// Scans `frequencies` (empty: all that may be used). `active` sends probe
    /// requests, which needs a country; listening is the default to give.
    pub fn scan<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        frequencies: &[u16],
        active: bool,
    ) -> Result<(), Error> {
        self.scan_for(io, frequencies, active, &[])
    }

    /// As [`Control::scan`], asking for `ssid` by name (empty: for any).
    pub fn scan_for<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        frequencies: &[u16],
        active: bool,
        ssid: &[u8],
    ) -> Result<(), Error> {
        if active && self.country.is_none() {
            return Err(Error::State("active scan without a country"));
        }
        if self.scanning {
            return Err(Error::State("already scanning"));
        }
        let allowed: Vec<u16> = self
            .channels()
            .iter()
            .map(|c| c.mhz)
            .filter(|mhz| frequencies.is_empty() || frequencies.contains(mhz))
            .collect();
        if allowed.is_empty() {
            return Err(Error::State("no channel may be scanned"));
        }
        self.command(
            io,
            cmd::start_scan(cmd::Scan {
                vdev: VDEV,
                active,
                frequencies: &allowed,
                mac: self.mac,
                ssid,
            }),
        )?;
        self.scanning = true;
        Ok(())
    }

    pub fn stop_scan<R: Regs, M: Memory>(&mut self, io: &mut Io<R, M>) -> Result<(), Error> {
        self.command(io, cmd::stop_scan(VDEV))
    }

    /// The channel of this frequency, if this station may talk on it.
    fn usable(&self, mhz: u16) -> Result<Channel, Error> {
        if self.country.is_none() {
            return Err(Error::State("no country set"));
        }
        let listed = self.list.as_ref().map(|l| l.alpha2);
        if listed.is_some_and(|code| self.country != Some(code)) {
            return Err(Error::State("the channel list is for another country"));
        }
        let channel = self
            .channels()
            .into_iter()
            .find(|c| c.mhz == mhz)
            .ok_or(Error::State("channel not allowed"))?;
        if channel.passive && !self.heard.contains(&mhz) {
            return Err(Error::State("listen-only channel, no beacon heard"));
        }
        Ok(channel)
    }

    pub fn peer_create<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
    ) -> Result<(), Error> {
        self.command(io, cmd::peer_create(VDEV, bssid))
    }

    /// Tunes the interface to the network's channel.
    #[allow(clippy::too_many_arguments)]
    pub fn vdev_start<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        mhz: u16,
        phy: Phy,
        ssid: &[u8],
        beacon_interval: u16,
        dtim: u8,
        pmf: bool,
    ) -> Result<(), Error> {
        let channel = self.limited(self.usable(mhz)?);
        self.command(
            io,
            cmd::vdev_start(cmd::Start {
                vdev: VDEV,
                channel,
                phy,
                ssid,
                beacon_interval,
                dtim,
                pmf,
            }),
        )?;
        self.tuned = Some(channel);
        Ok(())
    }

    /// Never more power than this from the next [`Control::vdev_start`] or
    /// [`Control::vdev_restart`] on; `None`: the list's.
    pub fn limit_power(&mut self, dbm: Option<i8>) {
        self.power_limit = dbm;
    }

    fn limited(&self, mut channel: Channel) -> Channel {
        if let Some(limit) = self.power_limit {
            channel.max_dbm = channel.max_dbm.min(limit);
        }
        channel
    }

    /// The access point moved: tunes the running interface to `mhz`.
    pub fn vdev_restart<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        mhz: u16,
        phy: Phy,
        beacon_interval: u16,
    ) -> Result<(), Error> {
        let channel = self.limited(self.usable(mhz)?);
        self.command(
            io,
            cmd::vdev_restart(cmd::Start {
                vdev: VDEV,
                channel,
                phy,
                ssid: &[],
                beacon_interval,
                dtim: 1,
                pmf: false,
            }),
        )?;
        self.tuned = Some(channel);
        Ok(())
    }

    /// Sends an 802.11 management frame on the tuned channel. The answer is
    /// `ManagementSent` with the returned number.
    pub fn send_management<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        frame: &[u8],
    ) -> Result<u32, Error> {
        let mhz = self.tuned.ok_or(Error::State("interface not tuned"))?.mhz;
        self.usable(mhz)?;
        if frame.len() < 24 || frame.len() > MGMT_BUFFER as usize {
            return Err(Error::State("frame size"));
        }
        let id = self.mgmt_busy.iter().position(|&b| !b).ok_or(Error::Full)? as u32;
        let address = self.mgmt + id * MGMT_BUFFER;
        io.memory.write(address, frame);
        self.command(io, cmd::management_send(VDEV, id, mhz, address, frame))?;
        if let Some(busy) = self.mgmt_busy.get_mut(id as usize) {
            *busy = true;
        }
        Ok(id)
    }

    pub fn associate<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        assoc: &PeerAssoc,
    ) -> Result<(), Error> {
        self.command(io, cmd::peer_assoc(assoc))
    }

    pub fn vdev_up<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        aid: u16,
        bssid: Mac,
    ) -> Result<(), Error> {
        self.command(io, cmd::vdev_up(VDEV, aid, bssid))
    }

    /// Gives the firmware a key. The answer is `KeySet`.
    pub fn install_key<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        key: Key,
    ) -> Result<(), Error> {
        self.command(io, cmd::install_key(key))
    }

    pub fn authorize<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
    ) -> Result<(), Error> {
        self.command(io, cmd::peer_authorize(VDEV, bssid))
    }

    /// A receive reorder queue for one traffic class (data part).
    pub fn reorder_queue<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
        tid: u8,
        queue: u32,
        window: Option<u16>,
    ) -> Result<(), Error> {
        self.command(
            io,
            cmd::peer_reorder_queue_setup(VDEV, bssid, tid, queue, window),
        )
    }

    pub fn set_vdev_param<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        param: u32,
        value: u32,
    ) -> Result<(), Error> {
        self.command(io, cmd::vdev_set_param(VDEV, param, value))
    }

    pub fn set_pdev_param<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        param: u32,
        value: u32,
    ) -> Result<(), Error> {
        self.command(io, cmd::pdev_set_param(param, value))
    }

    pub fn set_peer_param<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
        param: u32,
        value: u32,
    ) -> Result<(), Error> {
        self.command(io, cmd::peer_set_param(VDEV, bssid, param, value))
    }

    /// Takes the interface down; [`Control::vdev_stop`] follows.
    pub fn vdev_down<R: Regs, M: Memory>(&mut self, io: &mut Io<R, M>) -> Result<(), Error> {
        self.command(io, cmd::vdev_down(VDEV))
    }

    /// Leaves the channel. The answer is `VdevStopped`.
    pub fn vdev_stop<R: Regs, M: Memory>(&mut self, io: &mut Io<R, M>) -> Result<(), Error> {
        self.tuned = None;
        self.command(io, cmd::vdev_stop(VDEV))
    }

    /// Forgets the access point. The answer is `PeerDeleted`.
    pub fn peer_delete<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
    ) -> Result<(), Error> {
        self.command(io, cmd::peer_delete(VDEV, bssid))
    }

    /// Takes the interface off the network and forgets the access point.
    pub fn leave<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<R, M>,
        bssid: Mac,
    ) -> Result<(), Error> {
        self.tuned = None;
        self.command(io, cmd::vdev_down(VDEV))?;
        self.command(io, cmd::peer_delete(VDEV, bssid))?;
        self.command(io, cmd::vdev_stop(VDEV))
    }

    /// Removes the interface before the chip is put into reset.
    pub fn shut_down<R: Regs, M: Memory>(&mut self, io: &mut Io<R, M>) -> Result<(), Error> {
        self.tuned = None;
        self.command(io, cmd::vdev_delete(VDEV))
    }
}

/// Zeroes bytes that may have held a key.
fn wipe(mut bytes: Vec<u8>) {
    bytes.fill(0);
    core::hint::black_box(&bytes);
}
