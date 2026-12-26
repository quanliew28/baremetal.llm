// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! Host-target messages of the data path (ath11k `dp_tx.c`, `dp_rx.c`,
//! `dp.h`). They travel over the HTC service the commands part opens.

use super::desc::{get, le, put};
use alloc::vec::Vec;
use wlan::Mac;

/// The firmware's major version ath11k accepts.
pub const VERSION_MAJOR: u32 = 3;

pub fn version_request() -> [u8; 4] {
    le([0])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    HardwareToHost = 0,
    HostToHardware = 1,
    HostToFirmware = 2,
}

/// `enum htt_srng_ring_id`.
pub const RING_RXDMA_BUF: u32 = 0;
pub const RING_HOST_TO_FIRMWARE_BUF: u32 = 5;
pub const RING_RXDMA_ERROR: u32 = 7;

#[derive(Clone, Copy, Debug)]
pub struct SringSetup {
    pub pdev: u8,
    pub ring_id: u32,
    pub direction: Direction,
    pub base: u64,
    pub entries: u32,
    pub entry_bytes: u32,
    pub head_at: u64,
    pub tail_at: u64,
    pub msi_address: u64,
    pub msi_data: u32,
    /// Entries under which the chip would interrupt for more; 0: none.
    pub low_threshold: u32,
}

impl SringSetup {
    /// 13 words. `None`: a ring whose size does not fit the message.
    pub fn bytes(&self) -> Option<[u8; 52]> {
        let words_each = self.entry_bytes / 4;
        let size = self.entries.checked_mul(words_each)?;
        if size > 0xffff || words_each > 0xff {
            return None;
        }
        let info0 = put(0xb, 7, 0)
            | put(self.pdev.into(), 15, 8)
            | put(self.ring_id, 23, 16)
            | put(self.direction as u32, 31, 24);
        let loop_count_off = u32::from(self.direction == Direction::HostToHardware) << 25;
        let info1 = put(size, 15, 0) | put(words_each, 23, 16) | loop_count_off;
        Some(le([
            info0,
            self.base as u32,
            (self.base >> 32) as u32,
            info1,
            self.head_at as u32,
            (self.head_at >> 32) as u32,
            self.tail_at as u32,
            (self.tail_at >> 32) as u32,
            self.msi_address as u32,
            (self.msi_address >> 32) as u32,
            self.msi_data,
            0,
            put(self.low_threshold, 15, 0),
        ]))
    }
}

/// Which frames and TLVs RXDMA puts into a ring. ath11k sends this only for
/// the monitor status rings, which this driver does not set up.
pub fn rx_ring_selection(
    pdev: u8,
    ring_id: u32,
    buf_size: u16,
    filters: [u32; 4],
    tlvs: u32,
) -> [u8; 28] {
    let info0 = put(0xc, 7, 0) | put(pdev.into(), 15, 8) | put(ring_id, 23, 16);
    let [f0, f1, f2, f3] = filters;
    le([info0, buf_size.into(), f0, f1, f2, f3, tlvs])
}

/// Asks for per-PPDU statistics of the given kinds; `0` turns them off.
pub fn ppdu_stats(pdev_mask: u8, tlv_mask: u16) -> [u8; 4] {
    le([put(0x11, 7, 0) | put(pdev_mask.into(), 15, 9) | put(tlv_mask.into(), 31, 16)])
}

/// What a station's tx commands carry as `cmd_num` (`ath11k_dp_vdev_tx_attach`).
pub fn vdev_metadata(vdev: u8, pdev_id: u8) -> u16 {
    (1 | put(vdev.into(), 9, 2) | put(pdev_id.into(), 11, 10)) as u16
}

/// Target-to-host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Version {
        major: u32,
        minor: u32,
    },
    PeerMap {
        vdev: u8,
        peer: u16,
        mac: Mac,
        ast_hash: u16,
        hw_peer: u16,
    },
    PeerUnmap {
        peer: u16,
    },
    /// Statistics, logs, back pressure: nothing for us.
    Other(u8),
}

pub fn parse(message: &[u8]) -> Option<Event> {
    let words: Vec<u32> = message
        .chunks_exact(4)
        .take(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let first = *words.first()?;
    let kind = get(first, 7, 0) as u8;
    Some(match kind {
        0 => Event::Version {
            major: get(first, 23, 16),
            minor: get(first, 15, 8),
        },
        // PEER_MAP (3) has no AST hash, PEER_MAP2 (0x1e) has.
        3 | 0x1e => {
            let low = words.get(1)?.to_le_bytes();
            let info1 = *words.get(2)?;
            let high = (get(info1, 15, 0) as u16).to_le_bytes();
            let (ast_hash, hw_peer) = if kind == 3 {
                (0, 0)
            } else {
                (get(*words.get(3)?, 15, 0) as u16, get(info1, 31, 16) as u16)
            };
            Event::PeerMap {
                vdev: get(first, 15, 8) as u8,
                peer: get(first, 31, 16) as u16,
                mac: Mac([low[0], low[1], low[2], low[3], high[0], high[1]]),
                ast_hash,
                hw_peer,
            }
        }
        4 | 0x1f => Event::PeerUnmap {
            peer: get(first, 31, 16) as u16,
        },
        other => Event::Other(other),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_host_says() {
        assert_eq!(version_request(), [0; 4]);
        assert_eq!(ppdu_stats(1, 0), [0x11, 2, 0, 0]);
        assert_eq!(vdev_metadata(1, 0), 5);
        let setup = SringSetup {
            pdev: 1,
            ring_id: RING_RXDMA_ERROR,
            direction: Direction::HardwareToHost,
            base: 0x1_2000_0000,
            entries: 256,
            entry_bytes: 32,
            head_at: 0x100,
            tail_at: 0x104,
            msi_address: 0,
            msi_data: 0,
            low_threshold: 0,
        };
        let bytes = setup.bytes().unwrap();
        assert_eq!(bytes[..4], [0xb, 1, 7, 0]);
        assert_eq!(bytes[4..12], [0, 0, 0, 0x20, 1, 0, 0, 0]);
        assert_eq!(bytes[12..16], (2048u32 | 8 << 16).to_le_bytes());
        assert!(SringSetup {
            entries: 1 << 20,
            ..setup
        }
        .bytes()
        .is_none());
        assert_eq!(
            rx_ring_selection(1, 0, 2048, [0; 4], 0)[..4],
            [0xc, 1, 0, 0]
        );
    }

    #[test]
    fn what_the_firmware_says() {
        let version = (3u32 << 16 | 7 << 8).to_le_bytes();
        assert_eq!(parse(&version), Some(Event::Version { major: 3, minor: 7 }));
        let map = le::<4, 16>([0x1e | 1 << 8 | 9 << 16, 0x4433_2211, 0x6655 | 3 << 16, 7]);
        assert_eq!(
            parse(&map),
            Some(Event::PeerMap {
                vdev: 1,
                peer: 9,
                mac: Mac([0x11, 0x22, 0x33, 0x44, 0x55, 0x66]),
                ast_hash: 7,
                hw_peer: 3
            })
        );
        assert_eq!(parse(&map[..8]), None);
        assert_eq!(parse(&[1, 2]), None);
        assert_eq!(parse(&[4, 0, 9, 0]), Some(Event::PeerUnmap { peer: 9 }));
        assert_eq!(parse(&[0x1d, 0, 0, 0]), Some(Event::Other(0x1d)));
    }
}
