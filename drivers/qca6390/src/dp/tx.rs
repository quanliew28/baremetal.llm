// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! Transmit: one TCL command for each frame, its buffer back with the WBM
//! completion (`dp_tx.c`).

use super::decap::{self, ETHER_HEADER};
use super::desc::{self, BufAddr, Encap, Release, TclData, HTT_TX_MEC_NOTIFY, RBM_TX_DONE};
use super::io::Io;
use super::pool::Owner;
use super::{Dp, Event, BUDGET};
use crate::hal::Regs;
use crate::{Error, Memory};
use alloc::vec::Vec;

/// An Ethernet II frame: header, 1500 bytes and a VLAN tag.
pub const FRAME_MAX: usize = 1518;

impl Dp {
    /// Sends an Ethernet II frame. `Error::Full`: too many in flight, poll and
    /// try again.
    pub fn send<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        frame: &[u8],
    ) -> Result<(), Error> {
        let protected = self.secured;
        self.transmit(io, frame, protected)
    }

    /// A handshake frame, in clear or encrypted. With native Wi-Fi this is the
    /// frame's protected bit. With Ethernet the firmware decides by the keys it
    /// has, as under ath11k, and `encrypted` changes nothing.
    pub fn send_eapol<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        frame: &[u8],
        encrypted: bool,
    ) -> Result<(), Error> {
        if decap::ethertype(frame) != decap::EAPOL {
            return Err(Error::Malformed("eapol"));
        }
        self.transmit(io, frame, encrypted)
    }

    fn transmit<R: Regs, M: Memory>(
        &mut self,
        io: &mut Io<'_, R, M>,
        frame: &[u8],
        protected: bool,
    ) -> Result<(), Error> {
        if !(ETHER_HEADER..=FRAME_MAX).contains(&frame.len()) {
            return Err(Error::Malformed("frame length"));
        }
        let Some(peer) = self.peer.as_ref().filter(|_| self.ready()) else {
            return Err(Error::State("data path not up"));
        };
        let (bssid, vdev) = (peer.bssid, peer.vdev);
        let (ast_hash, ast_index) = (peer.ast_hash, peer.hw_peer);
        let mut wifi = Vec::new();
        let bytes = match self.cfg.encap {
            Encap::Ethernet => frame,
            Encap::NativeWifi => {
                decap::to_native_wifi(frame, bssid, protected, &mut wifi)
                    .ok_or(Error::Malformed("frame length"))?;
                &wifi
            }
        };
        let Some((index, address, cookie)) = self.tx.hand_out() else {
            return Err(Error::Full);
        };
        let Some(entry) = io.fill(&mut self.rings.tcl) else {
            // Never seen by the chip.
            self.tx.release(index);
            return Err(Error::Full);
        };
        io.mem.write(address, bytes);
        let command = TclData {
            buffer: BufAddr {
                addr: address.into(),
                rbm: RBM_TX_DONE,
                // mac 0, pool 0: the id in bits 18:2.
                cookie: cookie << 2,
            },
            len: bytes.len() as u16,
            encap: self.cfg.encap,
            tid: 0,
            metadata: super::htt::vdev_metadata(vdev, 0),
            ast_hash,
            ast_index,
        };
        io.mem.write(entry, &command.bytes());
        io.publish(&self.rings.tcl);
        if let Some(flag) = self.tx_eapol.get_mut(usize::from(index)) {
            *flag = decap::ethertype(frame) == decap::EAPOL;
        }
        self.stats.tx_frames += 1;
        Ok(())
    }

    pub(super) fn reap_tx<R: Regs, M: Memory>(&mut self, io: &mut Io<'_, R, M>) {
        let mut any = false;
        for _ in 0..BUDGET {
            let Some(entry) = io.done(&mut self.rings.tx_done) else {
                break;
            };
            any = true;
            let words = [0, 4, 8].map(|at| io.mem.read32(entry.wrapping_add(at)));
            let (buffer, release) = desc::wbm_release(words);
            let acked = match release {
                Release::Tqm { reason } => reason == 0,
                Release::Firmware {
                    status: HTT_TX_MEC_NOTIFY,
                } => continue,
                Release::Firmware { status } => status == 0,
                Release::RxError { .. } | Release::Other => false,
            };
            let Some(index) = self.tx.take_back(buffer.cookie >> 2) else {
                self.stats.bad_cookie += 1;
                continue;
            };
            if acked {
                self.stats.tx_acked += 1;
            } else {
                self.stats.tx_failed += 1;
            }
            if self.tx_eapol.get(usize::from(index)) == Some(&true) && self.events.len() < 16 {
                self.events.push_back(Event::EapolSent { acked });
            }
            self.tx.release(index);
        }
        if any {
            io.publish(&self.rings.tx_done);
        }
    }

    /// Tx buffers the chip has, and free ones.
    pub fn tx_buffers(&self) -> (usize, usize) {
        (self.tx.count(Owner::Chip), self.tx.count(Owner::Free))
    }
}
