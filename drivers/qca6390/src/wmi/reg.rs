// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (wmi.c, wmi.h, reg.c)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! The firmware's list of what may be used in a country, turned into channels.
//! Only 2.4 and 5 GHz, 20 MHz wide. Nothing outside the rules is made up, and
//! anything that needs radar watching is marked so and never used.

use alloc::vec::Vec;

use wlan::Channel;

use super::tlv::{records, Record, ARRAY_STRUCT};
use crate::Error;

const CC_EVENT: u16 = 609;
const CC_EXT_EVENT: u16 = 938;
/// Most rules of one band the firmware may send (ath11k `MAX_REG_RULES`).
const MAX_RULES: u32 = 10;

const NO_IR: u32 = 1 << 1;
const RADAR: u32 = 1 << 3;

const CHANNELS_2: [u16; 14] = [
    2412, 2417, 2422, 2427, 2432, 2437, 2442, 2447, 2452, 2457, 2462, 2467, 2472, 2484,
];
const CHANNELS_5: [u16; 25] = [
    5180, 5200, 5220, 5240, 5260, 5280, 5300, 5320, 5500, 5520, 5540, 5560, 5580, 5600, 5620, 5640,
    5660, 5680, 5700, 5720, 5745, 5765, 5785, 5805, 5825,
];

/// Radar has to be watched for here whatever the rules say.
fn radar_band(mhz: u16) -> bool {
    (5250..=5730).contains(&mhz)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Regulatory {
    /// Whether the firmware accepted the request.
    pub ok: bool,
    /// The country the list is for.
    pub alpha2: [u8; 2],
    pub channels: Vec<Channel>,
}

/// `body`: the records of a `REG_CHAN_LIST_CC` or `_EXT` event.
pub(super) fn parse(body: &[u8], extended: bool) -> Result<Regulatory, Error> {
    let tag = if extended { CC_EXT_EVENT } else { CC_EVENT };
    let mut fixed: Option<Record> = None;
    let mut rules: Option<Record> = None;
    for record in records(body) {
        let record = record?;
        if record.tag == tag && fixed.is_none() {
            fixed = Some(record);
        } else if record.tag == ARRAY_STRUCT && rules.is_none() {
            rules = Some(record);
        }
    }
    let fixed = fixed.ok_or(Error::Malformed("regulatory event"))?;
    let status = fixed.word(0)?;
    let [a, b, ..] = fixed.word(2)?.to_le_bytes();
    let two = fixed.word(12)?;
    let five = fixed.word(13)?;
    if two > MAX_RULES || five > MAX_RULES {
        return Err(Error::Malformed("regulatory rules"));
    }
    let mut channels = Vec::new();
    if status == 0 {
        let rules = rules.ok_or(Error::Malformed("regulatory rules"))?;
        let mut left = two + five;
        for rule in records(rules.data) {
            if left == 0 {
                break;
            }
            left -= 1;
            let rule = rule?;
            apply(&mut channels, rule.word(0)?, rule.word(1)?, rule.word(2)?);
        }
        if left != 0 {
            return Err(Error::Malformed("regulatory rules"));
        }
        channels.sort();
    }
    Ok(Regulatory {
        ok: status == 0,
        alpha2: [a, b],
        channels,
    })
}

/// The channels that lie wholly inside one rule.
fn apply(channels: &mut Vec<Channel>, frequencies: u32, power: u32, flags: u32) {
    let (start, end) = (frequencies & 0xffff, frequencies >> 16);
    let max_dbm = ((power >> 16) & 0xff).min(i8::MAX as u32) as i8;
    let flags = flags & 0xffff;
    for &mhz in CHANNELS_2.iter().chain(&CHANNELS_5) {
        let middle = u32::from(mhz);
        if middle < start + 10 || middle + 10 > end {
            continue;
        }
        let channel = Channel {
            mhz,
            passive: flags & NO_IR != 0,
            radar: flags & RADAR != 0 || radar_band(mhz),
            max_dbm,
        };
        match channels.iter_mut().find(|c| c.mhz == mhz) {
            // Two rules for one channel: the stricter wins.
            Some(c) => {
                c.passive |= channel.passive;
                c.radar |= channel.radar;
                c.max_dbm = c.max_dbm.min(channel.max_dbm);
            }
            None => channels.push(channel),
        }
    }
}
