// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! The data path: Ethernet II frames out ([`Dp::send`]) and in
//! ([`Dp::receive`]), moved by [`Dp::poll`]. After `dp.c`, `dp_tx.c`,
//! `dp_rx.c`; a station with one peer, the access point.
//!
//! Order: [`Dp::new`] (rings, idle link descriptors, REO registers, empty
//! buffers), [`Dp::start`] and `poll` until [`Dp::ready`], then
//! [`Dp::add_peer`] once the peer exists, and [`Dp::keys_installed`].
//!
//! NOT RUN on the phone.

pub mod decap;
pub mod desc;
pub mod htt;
pub mod io;
mod pool;
pub mod reo;
mod replay;
mod rx;
pub mod rxdesc;
mod tx;

#[cfg(test)]
#[path = "sim/dp.rs"]
pub(crate) mod sim;
#[cfg(test)]
mod tests;

use crate::hal::{Regs, Ring, RingType, Setup};
use crate::{Arena, Error, Memory};
use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use desc::{BufAddr, Encap, LINK_DESC, RBM_IDLE_LINK};
pub use io::Io;
use pool::{Pool, BUFFER};
use reo::{Command, NON_QOS_TID, QUEUE_BYTES, TIDS};
pub use rx::{CHAIN_MAX, MSDU_MAX};
pub use tx::FRAME_MAX;
use wlan::Mac;

/// Arena the rings take, apart from the idle link ring's 8 bytes an entry.
pub const RING_BYTES: u32 = 128 * 32 + 256 * 32 + 64 * 32 // TCL, completions, returns
    + 4 * 512 * 64 + 128 * 64 + 256 * 32 // REO, exception, release
    + 64 * 40 + 128 * 104 // REO commands and status
    + 3 * 1024 * 8 + 2 * 256 * 32; // RXDMA

/// Most entries one call takes from one ring.
const BUDGET: usize = 64;

/// For `WMI_PEER_SET_DEFAULT_ROUTING`: hash steering on, REO2SW1 else.
pub const DEFAULT_ROUTING: u32 = 1 | 1 << 1;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Must match the vdev's tx encapsulation and rx decapsulation type.
    pub encap: Encap,
    /// At most 1023 of each.
    pub rx_buffers: u32,
    pub tx_buffers: u32,
    /// MSDU link descriptors for WBM's idle list.
    pub link_descriptors: u32,
    /// Largest block-ack window to accept; the station must answer ADDBA with it.
    pub max_window: u32,
    /// Frames held for `receive`; beyond that the rings wait.
    pub receive_queue: u32,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            encap: Encap::Ethernet,
            rx_buffers: 512,
            tx_buffers: 64,
            link_descriptors: 2048,
            max_window: 64,
            receive_queue: 128,
        }
    }
}

impl Config {
    /// The idle link ring holds one less than its size.
    fn idle_entries(&self) -> u32 {
        (self.link_descriptors + 1).next_power_of_two()
    }

    /// Bytes of arena for buffers, link descriptors and receive queues. The
    /// rings come on top: [`RING_BYTES`] and the idle link ring.
    pub fn arena_need(&self) -> u32 {
        let buffers =
            self.rx_buffers.min(pool::MAX_BUFFERS) + self.tx_buffers.min(pool::MAX_BUFFERS);
        // Each take may lose up to its alignment.
        buffers * BUFFER
            + self.link_descriptors * LINK_DESC
            + u32::from(TIDS) * QUEUE_BYTES
            + 3 * BUFFER
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub ethernet: Vec<u8>,
    pub eapol: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// The fate of a handshake frame.
    EapolSent {
        acked: bool,
    },
    /// The firmware mapped our peer: data may flow to it.
    PeerMapped,
    PeerUnmapped,
    /// The firmware's HTT version is not one this driver speaks.
    BadVersion {
        major: u32,
    },
    /// A group frame was dropped because the descriptor did not show its
    /// packet number. Said once.
    NoPacketNumber,
}

/// Counters only; nothing about a frame's content.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub tx_frames: u64,
    pub tx_acked: u64,
    pub tx_failed: u64,
    pub rx_frames: u64,
    pub rx_rejected: u64,
    pub rx_bad_length: u64,
    pub rx_bad_frame: u64,
    pub rx_not_done: u64,
    pub rx_unprotected: u64,
    /// Group frames taken.
    pub rx_group: u64,
    /// Group frames seen before, or older than their key.
    pub rx_replayed: u64,
    /// Group frames whose packet number could not be read.
    pub rx_no_number: u64,
    /// Cookies that name no buffer of the chip's.
    pub bad_cookie: u64,
    /// Link descriptor addresses outside the bank.
    pub bad_link: u64,
    pub reo_errors: u64,
    pub htt_unknown: u64,
    pub ring_faults: u64,
}

/// What `WMI_PEER_REORDER_QUEUE_SETUP` needs; the commands part sends it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueSetup {
    pub vdev: u8,
    pub peer: Mac,
    pub address: u64,
    pub tid: u8,
    pub window: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Queue {
    Off,
    On {
        window: u32,
    },
    /// Taken out of REO; the number of the flush whose status frees it.
    Flushing {
        number: u16,
    },
}

struct Peer {
    vdev: u8,
    own: Mac,
    bssid: Mac,
    ast_hash: u16,
    hw_peer: u16,
    id: Option<u16>,
}

struct Links {
    base: u32,
    count: u32,
}

struct All {
    tcl: Ring,
    tx_done: Ring,
    link_return: Ring,
    destination: [Ring; 4],
    exception: Ring,
    release: Ring,
    command: Ring,
    status: Ring,
    refill: Ring,
    /// Filled by the firmware; kept for their place in the set-up.
    mac: [Ring; 2],
    rxdma_error: [Ring; 2],
    /// Filled once.
    idle: Ring,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Htt {
    Idle,
    Asked,
    Ready,
    Failed,
}

pub struct Dp {
    cfg: Config,
    rings: All,
    rx: Pool,
    tx: Pool,
    tx_eapol: Vec<bool>,
    links: Links,
    queue_base: u32,
    queues: [Queue; TIDS as usize],
    peer: Option<Peer>,
    secured: bool,
    /// One for each key id a group key was installed under.
    group_replay: [Option<replay::Window>; 4],
    /// Said once: a group frame whose packet number could not be read.
    told_no_number: bool,
    htt: Htt,
    outbox: VecDeque<Vec<u8>>,
    commands: VecDeque<(Command, u64, u16, bool)>,
    number: u16,
    link_returns: VecDeque<BufAddr>,
    chains: [rx::Chain; 4],
    frames: VecDeque<Frame>,
    events: VecDeque<Event>,
    stats: Stats,
}

/// Counters and nothing of the frames.
impl core::fmt::Debug for Dp {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Dp")
            .field("ready", &self.ready())
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl Dp {
    pub fn new<R: Regs, M: Memory>(
        cfg: Config,
        io: &mut Io<'_, R, M>,
        arena: &mut Arena,
    ) -> Result<Dp, Error> {
        use RingType::*;
        let mut ring = |kind, num, mac, entries| {
            let mut setup = Setup::new(kind, num, entries);
            setup.mac = mac;
            Ring::setup(io.hal, io.regs, io.mem, arena, setup)
        };
        let rings = All {
            tcl: ring(TclData, 0, 0, 128)?,
            tx_done: ring(WbmSwRelease, 0, 0, 256)?,
            idle: ring(WbmIdleLink, 0, 0, cfg.idle_entries())?,
            link_return: ring(SwWbmRelease, 0, 0, 64)?,
            destination: [
                ring(ReoDst, 0, 0, 512)?,
                ring(ReoDst, 1, 0, 512)?,
                ring(ReoDst, 2, 0, 512)?,
                ring(ReoDst, 3, 0, 512)?,
            ],
            exception: ring(ReoException, 0, 0, 128)?,
            // ath11k's ring for buffers of rejected frames.
            release: ring(WbmSwRelease, 3, 0, 256)?,
            command: ring(ReoCmd, 0, 0, 64)?,
            status: ring(ReoStatus, 0, 0, 128)?,
            refill: ring(RxdmaBuf, 0, 0, 1024)?,
            mac: [ring(RxdmaBuf, 1, 0, 1024)?, ring(RxdmaBuf, 1, 1, 1024)?],
            rxdma_error: [ring(RxdmaDst, 0, 0, 256)?, ring(RxdmaDst, 0, 1, 256)?],
        };
        let rx = Pool::new(arena, cfg.rx_buffers)?;
        let tx = Pool::new(arena, cfg.tx_buffers)?;
        let links = Links {
            base: arena.take(cfg.link_descriptors * LINK_DESC, LINK_DESC)?,
            count: cfg.link_descriptors,
        };
        let queue_base = arena.take(u32::from(TIDS) * QUEUE_BYTES, QUEUE_BYTES)?;
        let mut dp = Dp {
            tx_eapol: vec![false; cfg.tx_buffers.min(pool::MAX_BUFFERS) as usize],
            cfg,
            rings,
            rx,
            tx,
            links,
            queue_base,
            queues: [Queue::Off; TIDS as usize],
            peer: None,
            secured: false,
            group_replay: [None; 4],
            told_no_number: false,
            htt: Htt::Idle,
            outbox: VecDeque::new(),
            commands: VecDeque::new(),
            number: 0,
            link_returns: VecDeque::new(),
            chains: Default::default(),
            frames: VecDeque::new(),
            events: VecDeque::new(),
            stats: Stats::default(),
        };
        dp.fill_idle_links(io)?;
        reo::setup_registers(io.hal, io.regs)?;
        dp.refill(io);
        Ok(dp)
    }

    fn fill_idle_links<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) -> Result<(), Error> {
        for i in 0..self.links.count {
            let entry = io.fill(&mut self.rings.idle).ok_or(Error::Full)?;
            let [a0, a1] = BufAddr {
                addr: u64::from(self.links.base + i * LINK_DESC),
                rbm: RBM_IDLE_LINK,
                cookie: 0,
            }
            .words();
            io.mem.write(entry, &desc::le::<2, 8>([a0, a1]));
        }
        io.publish(&self.rings.idle);
        Ok(())
    }

    /// Asks the firmware for its HTT version; the rings follow its answer.
    pub fn start(&mut self) {
        if self.htt == Htt::Idle {
            self.htt = Htt::Asked;
            self.outbox.push_back(htt::version_request().to_vec());
        }
    }

    /// The rings are announced (the messages may still wait in the outbox).
    pub fn ready(&self) -> bool {
        self.htt == Htt::Ready && self.outbox.is_empty()
    }

    fn announce_rings(&mut self) {
        use htt::Direction::{HardwareToHost, HostToFirmware, HostToHardware};
        let [mac0, mac1] = &self.rings.mac;
        let [error0, error1] = &self.rings.rxdma_error;
        let rings = [
            (
                &self.rings.refill,
                0,
                htt::RING_HOST_TO_FIRMWARE_BUF,
                HostToFirmware,
            ),
            (mac0, 1, htt::RING_RXDMA_BUF, HostToHardware),
            (mac1, 2, htt::RING_RXDMA_BUF, HostToHardware),
            (error0, 1, htt::RING_RXDMA_ERROR, HardwareToHost),
            (error1, 2, htt::RING_RXDMA_ERROR, HardwareToHost),
        ];
        for (ring, pdev, ring_id, direction) in rings {
            let (head, tail) = ring.pointer_addresses();
            let setup = htt::SringSetup {
                pdev,
                ring_id,
                direction,
                base: ring.base().into(),
                entries: ring.entries(),
                entry_bytes: ring.entry_bytes(),
                head_at: head.into(),
                tail_at: tail.into(),
                // Polled: no interrupt.
                msi_address: 0,
                msi_data: 0,
                low_threshold: match direction {
                    HardwareToHost => 0,
                    _ => ring.entries() >> 3,
                },
            };
            match setup.bytes() {
                Some(bytes) => self.outbox.push_back(bytes.to_vec()),
                None => self.htt = Htt::Failed,
            }
        }
        // Off, for each of the two MACs.
        for mac in 0..2u8 {
            self.outbox.push_back(htt::ppdu_stats(1 << mac, 0).to_vec());
        }
    }

    /// A message of the HTT service.
    pub fn htt_receive(&mut self, message: &[u8]) {
        let Some(event) = htt::parse(message) else {
            self.stats.htt_unknown += 1;
            return;
        };
        match event {
            htt::Event::Version { major, .. } if self.htt == Htt::Asked => {
                if major == htt::VERSION_MAJOR {
                    self.htt = Htt::Ready;
                    self.announce_rings();
                } else {
                    self.htt = Htt::Failed;
                    self.event(Event::BadVersion { major });
                }
            }
            htt::Event::PeerMap {
                vdev,
                peer,
                mac,
                ast_hash,
                hw_peer,
            } => match self.peer.as_mut() {
                Some(p) if p.vdev == vdev && p.bssid == mac => {
                    p.id = Some(peer);
                    p.ast_hash = ast_hash;
                    p.hw_peer = hw_peer;
                    self.event(Event::PeerMapped);
                }
                _ => {}
            },
            htt::Event::PeerUnmap { peer } => {
                if let Some(p) = self.peer.as_mut().filter(|p| p.id == Some(peer)) {
                    p.id = None;
                    self.event(Event::PeerUnmapped);
                }
            }
            htt::Event::Version { .. } | htt::Event::Other(_) => self.stats.htt_unknown += 1,
        }
    }

    fn event(&mut self, event: Event) {
        if self.events.len() < 16 {
            self.events.push_back(event);
        }
    }

    pub fn next_event(&mut self) -> Option<Event> {
        self.events.pop_front()
    }

    fn queue_address(&self, tid: u8) -> u32 {
        self.queue_base + u32::from(tid) * QUEUE_BYTES
    }

    fn setup_of(&self, tid: u8, window: u32) -> Result<QueueSetup, Error> {
        let peer = self.peer.as_ref().ok_or(Error::State("no peer"))?;
        Ok(QueueSetup {
            vdev: peer.vdev,
            peer: peer.bssid,
            address: self.queue_address(tid).into(),
            tid,
            window,
        })
    }

    /// The access point as a peer of our vdev: a receive queue for each TID,
    /// each to be told to the firmware.
    pub fn add_peer<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        vdev: u8,
        own: Mac,
        bssid: Mac,
    ) -> Result<Vec<QueueSetup>, Error> {
        if self.peer.is_some() {
            return Err(Error::State("a peer is set"));
        }
        if self.queues.iter().any(|q| *q != Queue::Off) {
            return Err(Error::State("queues still flushing"));
        }
        self.peer = Some(Peer {
            vdev,
            own,
            bssid,
            ast_hash: 0,
            hw_peer: 0,
            id: None,
        });
        self.secured = false;
        self.group_replay = [None; 4];
        let mut out = Vec::new();
        for tid in 0..TIDS {
            let mut bytes = [0; QUEUE_BYTES as usize];
            let len = reo::queue_descriptor(tid, 1, 0, &mut bytes);
            io.mem.write(self.queue_address(tid), &bytes[..len]);
            self.queues[usize::from(tid)] = Queue::On { window: 1 };
            out.push(self.setup_of(tid, 1)?);
        }
        Ok(out)
    }

    fn command(&mut self, command: Command, address: u64, wants_status: bool) -> u16 {
        self.number = self.number.checked_add(1).unwrap_or(1);
        self.commands
            .push_back((command, address, self.number, wants_status));
        self.number
    }

    /// The peer is gone: its queues are taken out of REO. A new peer can be
    /// added when REO has confirmed (a few polls).
    pub fn remove_peer(&mut self) {
        self.peer = None;
        self.secured = false;
        self.group_replay = [None; 4];
        for tid in 0..TIDS {
            if !matches!(self.queues[usize::from(tid)], Queue::On { .. }) {
                continue;
            }
            let address = u64::from(self.queue_address(tid));
            self.command(Command::Invalidate, address, false);
            let parts = reo::flush_addresses(address);
            let mut number = 0;
            for (i, part) in parts.into_iter().enumerate() {
                number = self.command(Command::Flush, part, i + 1 == parts.len());
            }
            self.queues[usize::from(tid)] = Queue::Flushing { number };
        }
    }

    /// A group key was installed under `index`; `counter` is the last packet
    /// number the access point had used with it.
    pub fn group_key(&mut self, index: u8, counter: u64) {
        if let Some(window) = self.group_replay.get_mut(usize::from(index)) {
            *window = Some(replay::Window::new(counter));
        }
    }

    /// The pairwise key is in the firmware: data is protected from now on and
    /// REO refuses replayed packet numbers. Again after each new pairwise key:
    /// the numbers start over.
    pub fn keys_installed(&mut self) -> Result<(), Error> {
        if self.peer.is_none() {
            return Err(Error::State("no peer"));
        }
        self.room_for_commands()?;
        self.secured = true;
        for tid in 0..TIDS {
            if matches!(self.queues[usize::from(tid)], Queue::On { .. }) {
                let address = self.queue_address(tid).into();
                self.command(Command::CheckPacketNumber, address, true);
            }
        }
        Ok(())
    }

    /// An access point must not make the queue of commands grow without end.
    /// A teardown is always taken.
    fn room_for_commands(&self) -> Result<(), Error> {
        if self.commands.len() >= 2 * TIDS as usize {
            return Err(Error::Full);
        }
        Ok(())
    }

    fn set_window(
        &mut self,
        tid: u8,
        window: u32,
        start: Option<u16>,
    ) -> Result<QueueSetup, Error> {
        if tid >= NON_QOS_TID {
            return Err(Error::State("no block ack on this TID"));
        }
        if !matches!(self.queues[usize::from(tid)], Queue::On { .. }) || self.peer.is_none() {
            return Err(Error::State("no queue"));
        }
        self.room_for_commands()?;
        self.queues[usize::from(tid)] = Queue::On { window };
        let address = self.queue_address(tid).into();
        self.command(Command::Window { window, start }, address, true);
        self.setup_of(tid, window)
    }

    /// A block-ack session the access point asked for (ADDBA). The returned
    /// window is the one to accept; tell the firmware with the setup.
    pub fn block_ack_start(
        &mut self,
        tid: u8,
        start: u16,
        window: u32,
    ) -> Result<QueueSetup, Error> {
        let window = window.clamp(1, self.cfg.max_window.clamp(1, 256));
        self.set_window(tid, window, Some(start & 0xfff))
    }

    pub fn block_ack_stop(&mut self, tid: u8) -> Result<QueueSetup, Error> {
        self.set_window(tid, 1, None)
    }

    fn send_commands<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        while let Some(&(command, address, number, wants_status)) = self.commands.front() {
            let Some(entry) = io.fill(&mut self.rings.command) else {
                break;
            };
            io.mem
                .write(entry, &command.bytes(address, number, wants_status));
            self.commands.pop_front();
            any = true;
        }
        if any {
            io.publish(&self.rings.command);
        }
    }

    fn reap_status<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        for _ in 0..BUDGET {
            let Some(entry) = io.done(&mut self.rings.status) else {
                break;
            };
            any = true;
            // After the TLV header: command number, and 0 for success.
            let info = io.mem.read32(entry.wrapping_add(4));
            let number = desc::get(info, 15, 0) as u16;
            if desc::get(info, 27, 26) != 0 {
                self.stats.reo_errors += 1;
            }
            for queue in &mut self.queues {
                if *queue == (Queue::Flushing { number }) {
                    *queue = Queue::Off;
                }
            }
        }
        if any {
            io.publish(&self.rings.status);
        }
    }

    /// The next message for the HTT service; [`Dp::htt_sent`] once it went.
    pub fn htt_pending(&self) -> Option<&[u8]> {
        self.outbox.front().map(Vec::as_slice)
    }

    pub fn htt_sent(&mut self) {
        self.outbox.pop_front();
    }

    /// Moves everything along; bounded work.
    pub fn poll<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        self.reap_tx(io);
        for ring in 0..self.rings.destination.len() {
            self.reap_destination(io, ring);
        }
        self.reap_errors(io);
        self.reap_release(io);
        self.reap_status(io);
        self.send_commands(io);
        self.return_links(io);
        self.refill(io);
        self.stats.ring_faults += u64::from(io.take_faults());
    }

    /// Every few milliseconds: a chip that rests can miss that a ring was
    /// filled, and the last frame would wait for the next one to be sent
    /// (ath11k has a timer for this, `ath11k_dp_shadow_timer_handler`).
    pub fn remind<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        io.remind(&self.rings.tcl);
        io.remind(&self.rings.command);
        self.stats.ring_faults += u64::from(io.take_faults());
    }

    pub fn receive(&mut self) -> Option<Frame> {
        self.frames.pop_front()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }
}
