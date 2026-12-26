// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported in part from Linux ath11k:
// Copyright (c) 2018-2021 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.

//! The receive queues in memory (`hal_rx_reo_queue`) and the commands the
//! host gives REO about them (`hal_rx.c`, `hal_tx.c`), plus REO's set-up
//! registers (`ath11k_hw_ipq8074_reo_setup`).

use super::desc::{le, put, tlv, TLV_REO_FLUSH_CACHE, TLV_REO_UPDATE_RX_QUEUE};
use crate::hal::{Hal, Regs};
use crate::Error;

/// TIDs 0..=15 carry QoS data; 16 the rest.
pub const TIDS: u8 = 17;
pub const NON_QOS_TID: u8 = 16;
/// A queue and three extensions: enough for a window of 256.
pub const QUEUE_BYTES: u32 = 512;
/// One descriptor of a queue, and the unit a cache flush works on.
const PART: u32 = 128;

/// Access category: best effort 0, background 1, video 2, voice 3.
const fn access_category(tid: u8) -> u32 {
    match tid {
        1 | 2 => 1,
        4 | 5 => 2,
        6 | 7 => 3,
        _ => 0,
    }
}

/// Owner REO (4), type, and ath11k's debug pattern.
const fn header(kind: u32, magic: u32) -> u32 {
    put(4, 3, 0) | put(kind, 7, 4) | put(magic, 31, 8)
}

/// The queue of one TID, without packet number check until there is a key.
/// Returns how many bytes of `out` it is.
pub fn queue_descriptor(tid: u8, window: u32, start: u16, out: &mut [u8; 512]) -> usize {
    out.fill(0);
    let qos = tid != NON_QOS_TID;
    let mut window = window.max(1);
    if window == 1 && qos {
        window = 2;
    }
    let retry = u32::from(window == 1) << 8;
    let info0 = 1 // valid
        | put(1, 2, 1)
        | put(access_category(tid), 6, 5)
        | retry
        | put(window - 1, 18, 11)
        | 1 << 25; // ignore the A-MPDU flag
    let words: [u32; 4] = [
        header(8, 0x00dd_beef),
        tid.into(),
        info0,
        put(start.into(), 12, 1),
    ];
    let mut put_word = |at: usize, word: u32| out[at..at + 4].copy_from_slice(&word.to_le_bytes());
    for (i, word) in words.into_iter().enumerate() {
        put_word(i * 4, word);
    }
    if !qos {
        return PART as usize;
    }
    for (i, magic) in [0x00ad_beef, 0x00bd_beef, 0x00cd_beef]
        .into_iter()
        .enumerate()
    {
        put_word(PART as usize * (i + 1), header(9, magic));
    }
    out.len()
}

/// A TLV and nine words.
pub const COMMAND: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command {
    /// The reorder window and the sequence number it starts at.
    Window { window: u32, start: Option<u16> },
    /// Check 48-bit packet numbers from now on (unicast replay).
    CheckPacketNumber,
    /// The queue is not valid any more.
    Invalidate,
    /// Drop the queue's part at this address from REO's cache.
    Flush,
}

impl Command {
    pub fn bytes(self, address: u64, number: u16, wants_status: bool) -> [u8; COMMAND] {
        let head = u32::from(number) | u32::from(wants_status) << 16;
        let low = address as u32;
        let high = put((address >> 32) as u32, 7, 0);
        let (tag, info0, info1, info2) = match self {
            // Update bits: window 18, SSN 26.
            Command::Window { window, start } => {
                let window = window.max(2);
                let ssn = u32::from(start.is_some()) << 26;
                (
                    TLV_REO_UPDATE_RX_QUEUE,
                    1 << 18 | ssn,
                    0,
                    put(window - 1, 7, 0) | put(start.unwrap_or(0).into(), 22, 11),
                )
            }
            // PN check 19, PN size 23, start-valid 25, PN valid 29, PN 30;
            // size 1 is 48 bits.
            Command::CheckPacketNumber => (
                TLV_REO_UPDATE_RX_QUEUE,
                1 << 19 | 1 << 23 | 1 << 25 | 1 << 29 | 1 << 30,
                1 << 27,
                put(1, 9, 8) | 1,
            ),
            Command::Invalidate => (TLV_REO_UPDATE_RX_QUEUE, 1 << 9, 0, 0),
            Command::Flush => (TLV_REO_FLUSH_CACHE, 0, 0, 0),
        };
        le([
            tlv(tag, 36),
            head,
            low,
            high | info0,
            info1,
            info2,
            0,
            0,
            0,
            0,
        ])
    }
}

/// The flushes that remove a queue of `QUEUE_BYTES` from the cache: the
/// extensions from the last one down, then the queue itself.
pub fn flush_addresses(queue: u64) -> [u64; 4] {
    let part = u64::from(PART);
    [queue + 3 * part, queue + 2 * part, queue + part, queue]
}

const REO: u32 = 0x00a3_8000;
const GENERAL_ENABLE: u32 = REO;
const DEST_RING_CONTROL: u32 = REO + 0x4;
/// QCA6390's aging threshold registers.
const AGING_THRESHOLD: u32 = REO + 0x50c;
/// 40 ms.
const AGING_US: u32 = 40_000;
/// Which of REO2SW 1..4 each of eight hash values goes to, three bits each.
const HASH_MAP: u32 = 1 | 2 << 3 | 3 << 6 | 4 << 9 | 1 << 12 | 2 << 15 | 3 << 18 | 4 << 21;

/// Fragments to the exception path's ring, aging on, frames spread over the
/// four destination rings.
pub fn setup_registers(hal: &Hal, registers: &mut impl Regs) -> Result<(), Error> {
    let mut value = hal.read(registers, GENERAL_ENABLE)?;
    value &= !put(7, 25, 23);
    value |= 1 << 2 | 1 << 3;
    hal.write(registers, GENERAL_ENABLE, value)?;
    for i in 0..4 {
        hal.write(registers, AGING_THRESHOLD + 4 * i, AGING_US)?;
    }
    for i in 0..4 {
        hal.write(registers, DEST_RING_CONTROL + 4 * i, put(HASH_MAP, 31, 8))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queue_of_a_qos_and_of_the_other_tid() {
        let mut bytes = [0; 512];
        assert_eq!(queue_descriptor(6, 1, 0, &mut bytes), 512);
        let info0 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(info0, 1 | 1 << 1 | 3 << 5 | 1 << 11 | 1 << 25);
        assert_eq!(bytes[128] & 0xf, 4);
        assert_eq!(queue_descriptor(16, 1, 0, &mut bytes), 128);
        let info0 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(info0, 1 | 1 << 1 | 1 << 8 | 1 << 25);
    }

    #[test]
    fn a_command() {
        let bytes = Command::Window {
            window: 64,
            start: Some(100),
        }
        .bytes(0x4000_0200, 7, true);
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!(word(0), 419 << 1 | 36 << 10);
        assert_eq!(word(1), 7 | 1 << 16);
        assert_eq!((word(2), word(3)), (0x4000_0200, 1 << 18 | 1 << 26));
        assert_eq!(word(5), 63 | 100 << 11);
    }
}
