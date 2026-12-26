// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! Descriptor words as the chip reads and writes them (ath11k `hal_desc.h`,
//! `hal_tx.c`, `hal_rx.c`). Every value from the chip is only ever masked out
//! here; whoever uses it checks it.

/// Bits `hi..=lo` of `word`.
pub const fn get(word: u32, hi: u32, lo: u32) -> u32 {
    (word >> lo) & (u32::MAX >> (31 - (hi - lo)))
}

/// `value` cut to the width of `hi..=lo`, in place.
pub const fn put(value: u32, hi: u32, lo: u32) -> u32 {
    (value & (u32::MAX >> (31 - (hi - lo)))) << lo
}

/// Return buffer managers.
pub const RBM_IDLE_LINK: u32 = 1;
pub const RBM_TX_DONE: u32 = 3;
pub const RBM_RX_REFILL: u32 = 4;

/// TLV tags of the ring entries that carry one.
pub const TLV_TCL_DATA_CMD: u32 = 324;
pub const TLV_REO_FLUSH_CACHE: u32 = 308;
pub const TLV_REO_UPDATE_RX_QUEUE: u32 = 419;

pub const fn tlv(tag: u32, len: u32) -> u32 {
    put(tag, 9, 1) | put(len, 25, 10)
}

/// A buffer's address with who it goes back to and the host's own cookie.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufAddr {
    pub addr: u64,
    pub rbm: u32,
    pub cookie: u32,
}

impl BufAddr {
    pub fn words(self) -> [u32; 2] {
        let info1 =
            put((self.addr >> 32) as u32, 7, 0) | put(self.rbm, 10, 8) | put(self.cookie, 31, 11);
        [self.addr as u32, info1]
    }

    pub fn parse(words: [u32; 2]) -> BufAddr {
        BufAddr {
            addr: u64::from(words[0]) | u64::from(get(words[1], 7, 0)) << 32,
            rbm: get(words[1], 10, 8),
            cookie: get(words[1], 31, 11),
        }
    }
}

/// How a frame's bytes are given to the chip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Encap {
    /// An Ethernet II frame; the firmware makes 802.11 of it.
    #[default]
    Ethernet,
    /// An 802.11 data frame without QoS field; ath11k's default.
    NativeWifi,
}

impl Encap {
    /// `enum hal_tcl_encap_type`, the same numbers the decap field uses.
    pub const fn code(self) -> u32 {
        match self {
            Encap::NativeWifi => 1,
            Encap::Ethernet => 2,
        }
    }
}

/// One TCL data command: TLV header and seven words.
pub const TCL_ENTRY: usize = 32;

#[derive(Clone, Copy, Debug)]
pub struct TclData {
    pub buffer: BufAddr,
    pub len: u16,
    pub encap: Encap,
    pub tid: u8,
    /// The vdev's metadata, see `htt::vdev_metadata`.
    pub metadata: u16,
    pub ast_hash: u16,
    pub ast_index: u16,
}

impl TclData {
    pub fn bytes(&self) -> [u8; TCL_ENTRY] {
        let [a0, a1] = self.buffer.words();
        // Station without peer map v2: address Y search, default type.
        let info0 =
            put(self.encap.code(), 3, 2) | put(2, 15, 14) | put(self.metadata.into(), 31, 16);
        let info1 = put(self.len.into(), 15, 0);
        let info2 = 1 << 21 | put(self.tid.into(), 25, 22);
        let info3 = put(self.ast_index.into(), 25, 6) | put(self.ast_hash.into(), 29, 26);
        le([
            tlv(TLV_TCL_DATA_CMD, 28),
            a0,
            a1,
            info0,
            info1,
            info2,
            info3,
            0,
        ])
    }
}

/// Words as the bytes the chip reads.
pub fn le<const W: usize, const B: usize>(words: [u32; W]) -> [u8; B] {
    let mut out = [0; B];
    for (to, word) in out.chunks_exact_mut(4).zip(words) {
        to.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// WBM release ring entry: a buffer (tx done, rx error) or a link descriptor.
pub const WBM_ENTRY: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// The queue manager is done with a tx frame; reason 0 is acknowledged.
    Tqm {
        reason: u32,
    },
    /// The firmware completed it; the HTT status lies over the words.
    Firmware {
        status: u32,
    },
    /// A receive error from RXDMA or REO, with the REO's code if it was REO.
    RxError {
        reo: bool,
        pushed_error: bool,
        code: u32,
    },
    Other,
}

pub fn wbm_release(words: [u32; 3]) -> (BufAddr, Release) {
    let [a0, a1, info0] = words;
    let release = match get(info0, 2, 0) {
        0 => Release::Tqm {
            reason: get(info0, 16, 13),
        },
        1 => Release::RxError {
            reo: false,
            pushed_error: get(info0, 18, 17) == 0,
            code: get(info0, 23, 19),
        },
        2 => Release::RxError {
            reo: true,
            pushed_error: get(info0, 25, 24) == 0,
            code: get(info0, 30, 26),
        },
        3 => Release::Firmware {
            status: get(info0, 12, 9),
        },
        _ => Release::Other,
    };
    (BufAddr::parse([a0, a1]), release)
}

/// HTT completion status 5 (MEC notify) is not about a buffer of ours.
pub const HTT_TX_MEC_NOTIFY: u32 = 5;

/// Gives a link descriptor back to WBM's idle list.
pub fn wbm_return_link(link: BufAddr) -> [u8; WBM_ENTRY] {
    let [a0, a1] = link.words();
    // Source software (4), action put-in-idle (0), an MSDU link (1).
    let info0 = put(4, 2, 0) | put(1, 8, 6);
    le([a0, a1, info0, 0, 0, 0, 0, 0])
}

/// REO destination ring entry, 16 words; the first seven are read.
pub const REO_DEST_ENTRY: usize = 64;

#[derive(Clone, Copy, Debug)]
pub struct ReoDest {
    pub buffer: BufAddr,
    pub msdu_count: u32,
    pub peer_id: u16,
    pub first_msdu: bool,
    pub last_msdu: bool,
    pub continuation: bool,
    /// The buffer is an MSDU link descriptor, not a frame's buffer.
    pub link_descriptor: bool,
    /// The REO routed it (not an error).
    pub routed: bool,
    pub error: u32,
    pub tid: u32,
}

pub fn reo_dest(w: [u32; 8]) -> ReoDest {
    let msdu = w[4];
    let info0 = w[7];
    ReoDest {
        buffer: BufAddr::parse([w[0], w[1]]),
        msdu_count: get(w[2], 7, 0),
        peer_id: get(w[3], 15, 0) as u16,
        first_msdu: msdu & 1 != 0,
        last_msdu: msdu & 2 != 0,
        continuation: msdu & 4 != 0,
        link_descriptor: info0 & 1 << 8 != 0,
        routed: get(info0, 10, 9) == 1,
        error: get(info0, 15, 11),
        tid: get(info0, 31, 16),
    }
}

/// An MSDU link descriptor (`hal_rx_msdu_link`): 128 bytes, up to six frames.
pub const LINK_DESC: u32 = 128;
pub const LINK_MSDUS: usize = 6;
/// Where the first of the six begins: two address words and two info words each.
pub const LINK_MSDU_AT: u32 = 32;
pub const LINK_MSDU_SIZE: u32 = 16;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_go_where_ath11k_puts_them() {
        assert_eq!(get(0xdead_beef, 31, 0), 0xdead_beef);
        let addr = BufAddr {
            addr: 0x12_3456_7800,
            rbm: 4,
            cookie: 0x1f_ffff,
        };
        assert_eq!(addr.words(), [0x3456_7800, 0x12 | 4 << 8 | 0x1f_ffff << 11]);
        assert_eq!(BufAddr::parse(addr.words()), addr);
        assert_eq!(tlv(TLV_TCL_DATA_CMD, 28), 324 << 1 | 28 << 10);
        let cmd = TclData {
            buffer: BufAddr {
                addr: 0x4000_0000,
                rbm: RBM_TX_DONE,
                cookie: 5,
            },
            len: 60,
            encap: Encap::Ethernet,
            tid: 0,
            metadata: 5,
            ast_hash: 0,
            ast_index: 0,
        }
        .bytes();
        assert_eq!(cmd[12..16], (2u32 << 2 | 2 << 14 | 5 << 16).to_le_bytes());
        assert_eq!(cmd[16..20], 60u32.to_le_bytes());
    }

    #[test]
    fn a_release_says_who_released_it() {
        assert_eq!(
            wbm_release([0, 0, 3 | 2 << 9]).1,
            Release::Firmware { status: 2 }
        );
        assert_eq!(wbm_release([0, 0, 1 << 13]).1, Release::Tqm { reason: 1 });
        assert_eq!(
            wbm_release([0, 0, 2 | 7 << 26]).1,
            Release::RxError {
                reo: true,
                pushed_error: true,
                code: 7
            }
        );
    }
}
