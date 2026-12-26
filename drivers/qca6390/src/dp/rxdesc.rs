// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! The receive descriptor RXDMA writes before a frame (`rx_desc.h`,
//! `struct hal_rx_desc_ipq8074`): the layout ath11k uses for QCA6390 hw2.0.

use super::desc::get;

/// The descriptor's length; the frame's padding and bytes follow.
pub const RX_DESC: usize = 384;

const MSDU_END_INFO2: usize = 24;
const ATTENTION_INFO1: usize = 80;
const ATTENTION_INFO2: usize = 84;
const MSDU_START_INFO1: usize = 96;
const MSDU_START_INFO2: usize = 100;
const MPDU_START_INFO1: usize = 140;
/// The 802.11 header as it came in, and what followed it
/// (`rx_desc.h`, `hdr_status`): the last 120 bytes.
const HDR_STATUS: usize = 264;

/// Attention bits that mean the frame must not be used: A-MSDU error,
/// fragment, overflow, length, MPDU length, MIC, decryption, not decrypted,
/// frame check.
const BAD: u32 = 1 << 12 | 1 << 13 | 1 << 16 | 1 << 17 | 0x1f << 27;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RxDesc {
    pub msdu_len: usize,
    pub l3_pad: usize,
    pub decap: u32,
    /// The hardware has finished writing.
    pub done: bool,
    pub error: bool,
    pub group: bool,
    /// Came protected and was deciphered without complaint.
    pub deciphered: bool,
    /// Key id and CCMP packet number of a group-addressed frame, from the
    /// CCMP header behind the 802.11 header. That is where ath11k takes it
    /// from: the hardware checks no group numbers (`dp_rx.c`,
    /// `ath11k_dp_rx_h_undecap_eth`).
    pub group_pn: Option<(u8, u64)>,
}

fn word(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .and_then(|b| b.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

fn group_pn(header: &[u8]) -> Option<(u8, u64)> {
    let control = u16::from_le_bytes([*header.first()?, *header.get(1)?]);
    // Version 0, data, protected, and to a group of stations.
    if control & 0x000f != 0x0008 || control & 0x4000 == 0 || header.get(4)? & 1 == 0 {
        return None;
    }
    let mut at = 24;
    if control & 0x0300 == 0x0300 {
        at += 6;
    }
    if control & 0x0080 != 0 {
        at += if control & 0x8000 != 0 { 6 } else { 2 };
    }
    let ccmp = header.get(at..at + 8)?;
    // The extended IV bit: every CCMP header has it.
    if ccmp[3] & 0x20 == 0 {
        return None;
    }
    let pn = [ccmp[0], ccmp[1], ccmp[4], ccmp[5], ccmp[6], ccmp[7], 0, 0];
    Some((ccmp[3] >> 6, u64::from_le_bytes(pn)))
}

/// Fields of the descriptor at the start of `bytes` (missing ones are zero).
/// In a chain only the last buffer's `l3_pad` and attention fields are valid,
/// and only the first one's length and decap.
pub fn parse(bytes: &[u8]) -> RxDesc {
    let attention1 = word(bytes, ATTENTION_INFO1);
    let attention2 = word(bytes, ATTENTION_INFO2);
    let protected = word(bytes, MPDU_START_INFO1) & 1 << 18 != 0;
    RxDesc {
        msdu_len: get(word(bytes, MSDU_START_INFO1), 13, 0) as usize,
        l3_pad: get(word(bytes, MSDU_END_INFO2), 27, 26) as usize,
        decap: get(word(bytes, MSDU_START_INFO2), 9, 8),
        done: attention2 & 1 << 31 != 0,
        error: attention1 & BAD != 0,
        group: attention1 & 1 << 2 != 0,
        deciphered: protected && get(attention2, 12, 10) == 0,
        group_pn: bytes.get(HDR_STATUS..RX_DESC).and_then(group_pn),
    }
}

/// For the simulated chip: a descriptor that parses back to `desc`.
#[cfg(test)]
pub fn build(desc: &RxDesc) -> [u8; RX_DESC] {
    let mut out = [0; RX_DESC];
    let mut set = |at: usize, value: u32| out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    set(MSDU_START_INFO1, desc.msdu_len as u32);
    set(MSDU_END_INFO2, (desc.l3_pad as u32) << 26);
    set(MSDU_START_INFO2, desc.decap << 8);
    set(
        ATTENTION_INFO1,
        u32::from(desc.error) << 29 | u32::from(desc.group) << 2,
    );
    set(
        ATTENTION_INFO2,
        u32::from(desc.done) << 31 | u32::from(!desc.deciphered) << 10,
    );
    set(MPDU_START_INFO1, u32::from(desc.deciphered) << 18);
    if let Some((id, pn)) = desc.group_pn {
        let pn = pn.to_le_bytes();
        let header = &mut out[HDR_STATUS..];
        header[..5].copy_from_slice(&[0x08, 0x42, 0, 0, 0xff]);
        header[24..32].copy_from_slice(&[
            pn[0],
            pn[1],
            0,
            0x20 | id << 6,
            pn[2],
            pn[3],
            pn[4],
            pn[5],
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_descriptor_read_back() {
        let desc = RxDesc {
            msdu_len: 1500,
            l3_pad: 2,
            decap: 2,
            done: true,
            error: false,
            group: true,
            deciphered: true,
            group_pn: Some((2, 0x0605_0403_0201)),
        };
        assert_eq!(parse(&build(&desc)), desc);
        assert!(!parse(&[]).done);
        assert_eq!(parse(&[0xff; 100]).msdu_len, 0x3fff);
    }
}
