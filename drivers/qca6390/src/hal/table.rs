// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (hal.c, hal.h, hw.c)
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The rings of this chip: their ids, entry sizes, register blocks and which
//! of them have a shadow register.

use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingType {
    ReoDst,
    ReoException,
    ReoReinject,
    ReoCmd,
    ReoStatus,
    TclData,
    TclCmd,
    TclStatus,
    CeSrc,
    CeDst,
    CeDstStatus,
    WbmIdleLink,
    SwWbmRelease,
    WbmSwRelease,
    RxdmaBuf,
    RxdmaDst,
    RxdmaMonitorBuf,
    RxdmaMonitorStatus,
    RxdmaMonitorDst,
    RxdmaMonitorDesc,
    RxdmaDirBuf,
}

use RingType::*;

/// In the order shadow registers are handed out.
pub const ALL: [RingType; 21] = [
    ReoDst,
    ReoException,
    ReoReinject,
    ReoCmd,
    ReoStatus,
    TclData,
    TclCmd,
    TclStatus,
    CeSrc,
    CeDst,
    CeDstStatus,
    WbmIdleLink,
    SwWbmRelease,
    WbmSwRelease,
    RxdmaBuf,
    RxdmaDst,
    RxdmaMonitorBuf,
    RxdmaMonitorStatus,
    RxdmaMonitorDst,
    RxdmaMonitorDesc,
    RxdmaDirBuf,
];

/// Which way entries go: `Source` rings are filled by the host and read by the
/// chip (CE destination rings too: the host puts empty buffers in them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Source,
    Destination,
}

#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub first_id: u8,
    pub rings: u8,
    /// In 32-bit words.
    pub entry: u32,
    pub direction: Direction,
    /// Set up by the firmware (through HTT), not by registers.
    pub lmac: bool,
    /// Largest ring in words.
    pub max_words: u32,
}

/// Ids of the rings of one MAC, for `lmac` rings.
pub const IDS_PER_MAC: u8 = 15;
pub const FIRST_LMAC_ID: u8 = 128;
pub const MACS: u8 = 3;
/// Words in the array the chip writes ring pointers into.
pub const RING_IDS: u32 = 127 + MACS as u32 * IDS_PER_MAC as u32;
pub const LMAC_RINGS: u32 = MACS as u32 * IDS_PER_MAC as u32;

pub fn info(kind: RingType) -> Info {
    use Direction::{Destination as D, Source as S};
    let (first_id, rings, entry, direction, lmac, max_words) = match kind {
        ReoDst => (0, 4, 16, D, false, 0xf_ffff),
        ReoException => (4, 1, 16, D, false, 0xf_ffff),
        ReoReinject => (5, 1, 8, S, false, 0xffff),
        ReoCmd => (8, 1, 10, S, false, 0xffff),
        ReoStatus => (9, 1, 26, D, false, 0xffff),
        TclData => (16, 3, 8, S, false, 0xf_ffff),
        TclCmd => (24, 1, 8, S, false, 0xf_ffff),
        TclStatus => (25, 1, 9, D, false, 0xffff),
        CeSrc => (32, 12, 4, S, false, 0xffff),
        CeDst => (56, 12, 2, S, false, 0xffff),
        CeDstStatus => (80, 12, 4, D, false, 0xffff),
        WbmIdleLink => (104, 1, 2, S, false, 0xffff),
        SwWbmRelease => (105, 1, 8, S, false, 0xffff),
        WbmSwRelease => (106, 5, 8, D, false, 0xf_ffff),
        RxdmaBuf => (128, 2, 2, S, true, 0xffff),
        RxdmaDst => (133, 1, 8, D, true, 0xffff),
        RxdmaMonitorBuf => (130, 1, 2, S, true, 0xffff),
        RxdmaMonitorStatus => (131, 1, 2, S, true, 0xffff),
        RxdmaMonitorDst => (134, 1, 8, D, true, 0xffff),
        RxdmaMonitorDesc => (135, 1, 2, S, true, 0xffff),
        RxdmaDirBuf => (136, 1, 2, S, true, 0xffff),
    };
    Info {
        first_id,
        rings,
        entry,
        direction,
        lmac,
        max_words,
    }
}

const REO: u32 = 0x00a3_8000;
const TCL: u32 = 0x00a4_4000;
const WBM: u32 = 0x00a3_4000;
const CE0_SRC: u32 = 0x00a0_0000;
const CE0_DST: u32 = 0x00a0_1000;
const CE_STRIDE: u32 = 0x2000;

/// Register blocks by BAR offset: configuration (R0) and head/tail pointers
/// (R2, the head; the tail is four bytes on). `None` for rings the firmware sets
/// up and ring numbers that do not exist.
pub fn registers(kind: RingType, num: u8) -> Option<(u32, u32)> {
    let info = info(kind);
    if info.lmac || num >= info.rings {
        return None;
    }
    let n = u32::from(num);
    Some(match kind {
        ReoDst => (REO + 0x244 + n * 0x58, REO + 0x3030 + n * 8),
        ReoException => (REO + 0x3a4, REO + 0x3050),
        ReoReinject => (REO + 0x1ec, REO + 0x3028),
        ReoCmd => (REO + 0x194, REO + 0x3020),
        ReoStatus => (REO + 0x4ac, REO + 0x3068),
        TclData => (TCL + 0x684 + n * 0x58, TCL + 0x2000 + n * 8),
        TclCmd => (TCL + 0x78c, TCL + 0x2018),
        TclStatus => (TCL + 0x894, TCL + 0x2030),
        CeSrc => (CE0_SRC + n * CE_STRIDE, CE0_SRC + 0x400 + n * CE_STRIDE),
        CeDst => (CE0_DST + n * CE_STRIDE, CE0_DST + 0x400 + n * CE_STRIDE),
        CeDstStatus => (
            CE0_DST + 0x58 + n * CE_STRIDE,
            CE0_DST + 0x408 + n * CE_STRIDE,
        ),
        WbmIdleLink => (WBM + 0x860, WBM + 0x30b0),
        SwWbmRelease => (WBM + 0x1d8, WBM + 0x3018),
        WbmSwRelease => (WBM + 0x910 + n * 0x58, WBM + 0x30c0 + n * 8),
        _ => return None,
    })
}

/// Where shadow register `n` is in the BAR.
pub const fn shadow(n: u32) -> u32 {
    0x8fc + 4 * n
}

pub const SHADOW_REGISTERS: usize = 36;

/// The copy engines this host uses: `(source ring, destination ring)`.
pub const CE_RINGS: [(bool, bool); 9] = [
    (true, false),
    (false, true),
    (false, true),
    (true, false),
    (true, false),
    (false, true),
    (false, false),
    (true, false),
    (false, false),
];

/// The registers the shadow ones stand for, in order. The firmware is told
/// this list before it starts (WLFW, `shadow_reg_v2`); the host then writes
/// ring pointers to `shadow(index)`.
pub fn shadow_targets() -> Vec<u32> {
    let mut out = Vec::new();
    let mut push = |kind: RingType, num: u8| {
        if let Some((_, pointers)) = registers(kind, num) {
            let tail = info(kind).direction == Direction::Destination;
            out.push(pointers + if tail { 4 } else { 0 });
        }
    };
    for kind in ALL {
        if matches!(kind, CeSrc | CeDst | CeDstStatus) || info(kind).lmac {
            continue;
        }
        for num in 0..info(kind).rings {
            push(kind, num);
        }
    }
    for (num, (source, destination)) in (0u8..).zip(CE_RINGS) {
        if source {
            push(CeSrc, num);
        }
        if destination {
            push(CeDst, num);
            push(CeDstStatus, num);
        }
    }
    out
}
