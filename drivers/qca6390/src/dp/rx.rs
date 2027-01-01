// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! Receive: empty buffers out, frames back through the four REO rings, the
//! rejected ones through the exception, RXDMA error and release rings. Every
//! buffer and link descriptor that comes back is returned, whatever else is
//! wrong (`dp_rx.c`).

use super::decap::{self, ETHER_HEADER};
use super::desc::{
    self, BufAddr, Encap, Release, LINK_DESC, LINK_MSDUS, LINK_MSDU_AT, LINK_MSDU_SIZE,
    RBM_RX_REFILL,
};
use super::io::Io;
use super::pool::{Owner, BUFFER};
use super::rxdesc::{self, RxDesc, RX_DESC};
use super::{Dp, Event, Frame, BUDGET};
use crate::hal::Regs;
use crate::Memory;
use alloc::vec;
use alloc::vec::Vec;

/// An A-MSDU subframe's largest size, and the longest chain that holds it.
pub const MSDU_MAX: usize = 11454;
pub const CHAIN_MAX: usize = 8;
/// Bytes of a frame in one buffer.
const ROOM: usize = BUFFER as usize - RX_DESC;

/// Buffers of a frame that is not complete yet.
#[derive(Default)]
pub(super) struct Chain {
    buffers: Vec<u16>,
    /// Too long or broken: everything up to its last buffer goes.
    dropping: bool,
}

fn words<const N: usize>(mem: &mut impl Memory, at: u32) -> [u32; N] {
    let mut out = [0; N];
    for (i, word) in out.iter_mut().enumerate() {
        *word = mem.read32(at.wrapping_add(4 * i as u32));
    }
    out
}

impl Dp {
    /// Fills the refill ring with every free buffer.
    pub(super) fn refill<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut filled = false;
        while self.rx.count_free() > 0 {
            let Some(entry) = io.fill(&mut self.rings.refill) else {
                break;
            };
            let Some((_, address, cookie)) = self.rx.hand_out() else {
                break;
            };
            // A buffer the chip hands back unwritten must not look done.
            io.mem.write(address, &[0; RX_DESC]);
            let [a0, a1] = BufAddr {
                addr: address.into(),
                rbm: RBM_RX_REFILL,
                cookie,
            }
            .words();
            io.mem.write(entry, &desc::le::<2, 8>([a0, a1]));
            filled = true;
        }
        if filled {
            io.publish(&self.rings.refill);
        }
    }

    pub(super) fn reap_destination<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        ring: usize,
    ) {
        let mut any = false;
        for _ in 0..BUDGET {
            if self.frames.len() >= self.cfg.receive_queue as usize {
                break;
            }
            let Some(entry) = io.done(&mut self.rings.destination[ring]) else {
                break;
            };
            any = true;
            let entry = desc::reo_dest(words::<8>(io.mem, entry));
            let Some(index) = self.rx.take_back(entry.buffer.cookie) else {
                self.stats.bad_cookie += 1;
                continue;
            };
            if !entry.routed || entry.link_descriptor {
                self.stats.rx_rejected += 1;
                self.rx.release(index);
                continue;
            }
            self.chain_add(io, ring, index, entry.continuation);
        }
        if any {
            io.publish(&self.rings.destination[ring]);
        }
    }

    fn chain_add<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        ring: usize,
        index: u16,
        more: bool,
    ) {
        let chain = &mut self.chains[ring];
        if chain.dropping || (more && chain.buffers.len() + 1 >= CHAIN_MAX) {
            self.stats.rx_bad_length += u64::from(!chain.dropping);
            for held in chain.buffers.drain(..) {
                self.rx.release(held);
            }
            self.rx.release(index);
            chain.dropping = more;
            return;
        }
        chain.buffers.push(index);
        if more {
            return;
        }
        let buffers = core::mem::take(&mut chain.buffers);
        self.assemble(io, &buffers);
        for held in buffers {
            self.rx.release(held);
        }
    }

    fn descriptor<R: Regs, M: Memory>(&self, io: &mut Io<'_, R, M>, index: u16) -> RxDesc {
        let mut bytes = [0; RX_DESC];
        io.mem.read(self.rx.address(index), &mut bytes);
        rxdesc::parse(&bytes)
    }

    /// One frame from its buffers: the first says how long and in which shape,
    /// the last whether it is any good.
    pub(super) fn assemble<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>, buffers: &[u16]) {
        let (Some(&first), Some(&last)) = (buffers.first(), buffers.last()) else {
            return;
        };
        let head = self.descriptor(io, first);
        let tail = if first == last {
            head
        } else {
            self.descriptor(io, last)
        };
        if !tail.done {
            self.stats.rx_not_done += 1;
            return;
        }
        if tail.error {
            self.stats.rx_rejected += 1;
            return;
        }
        let len = head.msdu_len;
        let first_room = ROOM - tail.l3_pad;
        let whole = first_room + ROOM * (buffers.len() - 1);
        // As many buffers as the length needs, no fewer and no more.
        let least = whole.saturating_sub(ROOM);
        if len > MSDU_MAX || len > whole || (buffers.len() > 1 && len <= least) {
            self.stats.rx_bad_length += 1;
            return;
        }
        let mut data = vec![0; len];
        let mut filled = 0;
        for (i, &index) in buffers.iter().enumerate() {
            let (offset, room) = if i == 0 {
                (RX_DESC + tail.l3_pad, first_room)
            } else {
                (RX_DESC, ROOM)
            };
            let take = room.min(len - filled);
            io.mem.read(
                self.rx.address(index) + offset as u32,
                &mut data[filled..filled + take],
            );
            filled += take;
        }
        self.deliver(head, tail, data);
    }

    /// Whether a group frame is one not seen before.
    fn fresh(&mut self, number: Option<(u8, u64)>) -> bool {
        let Some((id, pn)) = number else {
            self.stats.rx_no_number += 1;
            if !core::mem::replace(&mut self.told_no_number, true) {
                self.events.push_back(Event::NoPacketNumber);
            }
            return false;
        };
        let window = self.group_replay.get_mut(usize::from(id));
        let fresh = window.and_then(Option::as_mut).is_some_and(|w| w.take(pn));
        self.stats.rx_replayed += u64::from(!fresh);
        fresh
    }

    fn deliver(&mut self, head: RxDesc, tail: RxDesc, data: Vec<u8>) {
        let decap = head.decap;
        let ethernet = if decap == Encap::Ethernet.code() {
            Some(data)
        } else if decap == Encap::NativeWifi.code() {
            decap::from_native_wifi(&data)
        } else {
            None
        };
        let Some(ethernet) = ethernet.filter(|e| e.len() >= ETHER_HEADER) else {
            self.stats.rx_bad_frame += 1;
            return;
        };
        let eapol = decap::ethertype(&ethernet) == decap::EAPOL;
        // An A-MSDU made out of an ordinary frame (CVE-2020-24588) has the
        // old LLC header where its first destination should be. The handshake
        // is for us alone.
        let ours = self.peer.as_ref().is_some_and(|p| ethernet[..6] == p.own.0);
        if ethernet[..6] == decap::SNAP || (eapol && !ours) {
            self.stats.rx_bad_frame += 1;
            return;
        }
        // With keys in place only the handshake may come in clear.
        if self.secured && !eapol && !tail.deciphered {
            self.stats.rx_unprotected += 1;
            return;
        }
        // The access point sends our own group frames back to us.
        if self
            .peer
            .as_ref()
            .is_some_and(|p| ethernet[6..12] == p.own.0)
        {
            return;
        }
        if self.secured && !eapol && tail.group && !self.fresh(head.group_pn) {
            return;
        }
        self.stats.rx_frames += 1;
        self.stats.rx_group += u64::from(tail.group);
        self.frames.push_back(Frame { ethernet, eapol });
    }

    /// Frees what a link descriptor lists and queues it for WBM.
    fn take_link<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>, link: BufAddr) {
        let offset = link.addr.wrapping_sub(self.links.base.into());
        if offset % u64::from(LINK_DESC) != 0
            || offset / u64::from(LINK_DESC) >= u64::from(self.links.count)
        {
            self.stats.bad_link += 1;
            return;
        }
        let at = link.addr as u32 + LINK_MSDU_AT;
        for i in 0..LINK_MSDUS as u32 {
            let msdu = BufAddr::parse(words::<2>(io.mem, at + i * LINK_MSDU_SIZE));
            if msdu.addr == 0 {
                break;
            }
            match self.rx.take_back(msdu.cookie) {
                Some(index) => self.rx.release(index),
                None => self.stats.bad_cookie += 1,
            }
        }
        if self.link_returns.len() < self.links.count as usize {
            self.link_returns.push_back(link);
        }
    }

    /// The REO exception ring and the RXDMA error rings: both hand link
    /// descriptors.
    pub(super) fn reap_errors<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        for _ in 0..BUDGET {
            let Some(entry) = io.done(&mut self.rings.exception) else {
                break;
            };
            any = true;
            let entry = desc::reo_dest(words::<8>(io.mem, entry));
            self.stats.rx_rejected += 1;
            if entry.link_descriptor {
                self.take_link(io, entry.buffer);
            } else {
                match self.rx.take_back(entry.buffer.cookie) {
                    Some(index) => self.rx.release(index),
                    None => self.stats.bad_cookie += 1,
                }
            }
        }
        if any {
            io.publish(&self.rings.exception);
        }
        for mac in 0..self.rings.rxdma_error.len() {
            let mut any = false;
            for _ in 0..BUDGET {
                let Some(entry) = io.done(&mut self.rings.rxdma_error[mac]) else {
                    break;
                };
                any = true;
                let link = BufAddr::parse(words::<2>(io.mem, entry));
                self.stats.rx_rejected += 1;
                self.take_link(io, link);
            }
            if any {
                io.publish(&self.rings.rxdma_error[mac]);
            }
        }
    }

    pub(super) fn reap_release<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        for _ in 0..BUDGET {
            if self.frames.len() >= self.cfg.receive_queue as usize {
                break;
            }
            let Some(entry) = io.done(&mut self.rings.release) else {
                break;
            };
            any = true;
            let (buffer, release) = desc::wbm_release(words::<3>(io.mem, entry));
            let Some(index) = self.rx.take_back(buffer.cookie) else {
                self.stats.bad_cookie += 1;
                continue;
            };
            // No queue for the TID yet (REO code 0): the frame itself is good,
            // and it may be the handshake's first message.
            if let Release::RxError {
                reo: true,
                pushed_error: true,
                code: 0,
            } = release
            {
                self.assemble(io, &[index]);
            } else {
                self.stats.rx_rejected += 1;
            }
            self.rx.release(index);
        }
        if any {
            io.publish(&self.rings.release);
        }
    }

    pub(super) fn return_links<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        while let Some(&link) = self.link_returns.front() {
            let Some(entry) = io.fill(&mut self.rings.link_return) else {
                break;
            };
            io.mem.write(entry, &desc::wbm_return_link(link));
            self.link_returns.pop_front();
            any = true;
        }
        if any {
            io.publish(&self.rings.link_return);
        }
    }

    /// Buffers the chip has, free ones, and ones held in unfinished chains.
    pub fn rx_buffers(&self) -> (usize, usize, usize) {
        (
            self.rx.count(Owner::Chip),
            self.rx.count(Owner::Free),
            self.rx.count(Owner::Held),
        )
    }
}
