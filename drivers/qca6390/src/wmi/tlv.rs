// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (wmi.c, wmi.h)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! WMI's records: a word of tag and length, then that many bytes. Reading
//! checks every length.

use alloc::vec::Vec;

use crate::Error;

pub const ARRAY_UINT32: u16 = 16;
pub const ARRAY_BYTE: u16 = 17;
pub const ARRAY_STRUCT: u16 = 18;
pub const ARRAY_FIXED_STRUCT: u16 = 19;

/// A command: its number, then records.
///
/// Not `Debug`: it may hold a key.
#[allow(missing_debug_implementations)]
pub struct Writer(Vec<u8>);

impl Writer {
    pub fn new(command: u32) -> Writer {
        let mut out = Vec::with_capacity(256);
        out.extend((command & 0x00ff_ffff).to_le_bytes());
        Writer(out)
    }

    /// One record; `body` writes its contents.
    pub fn record(&mut self, tag: u16, body: impl FnOnce(&mut Writer)) {
        let at = self.0.len();
        self.0.extend([0; 4]);
        body(self);
        let len = (self.0.len() - at - 4) as u32;
        let header = (u32::from(tag) << 16) | (len & 0xffff);
        if let Some(slot) = self.0.get_mut(at..at + 4) {
            slot.copy_from_slice(&header.to_le_bytes());
        }
    }

    pub fn word(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }

    pub fn words(&mut self, values: &[u32]) {
        for &value in values {
            self.word(value);
        }
    }

    /// Bytes, filled up to a whole number of words.
    pub fn bytes(&mut self, data: &[u8]) {
        self.0.extend_from_slice(data);
        let padded = self.0.len().next_multiple_of(4);
        self.0.resize(padded, 0);
    }

    /// A hardware address as the chip has it: six bytes and two of nothing.
    pub fn mac(&mut self, mac: wlan::Mac) {
        self.bytes(&mac.0);
    }

    pub fn finish(self) -> Vec<u8> {
        self.0
    }
}

/// A record's contents.
#[derive(Clone, Copy)]
#[allow(missing_debug_implementations)] // it may be a frame
pub struct Record<'a> {
    pub tag: u16,
    pub data: &'a [u8],
}

impl Record<'_> {
    /// Word `n` of the record; a record too short reads as an error.
    pub fn word(&self, n: usize) -> Result<u32, Error> {
        n.checked_mul(4)
            .and_then(|at| self.data.get(at..at.checked_add(4)?))
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(Error::Malformed("WMI record too short"))
    }

    pub fn mac(&self, n: usize) -> Result<wlan::Mac, Error> {
        let mut mac = [0; 6];
        let (first, second) = (self.word(n)?, self.word(n + 1)?);
        let bytes = first.to_le_bytes().into_iter().chain(second.to_le_bytes());
        for (out, byte) in mac.iter_mut().zip(bytes) {
            *out = byte;
        }
        Ok(wlan::Mac(mac))
    }
}

/// The records of an event, one after another.
pub fn records(mut data: &[u8]) -> impl Iterator<Item = Result<Record<'_>, Error>> {
    core::iter::from_fn(move || {
        if data.is_empty() {
            return None;
        }
        let split = data.split_at_checked(4).and_then(|(header, rest)| {
            let header = u32::from_le_bytes(header.try_into().ok()?);
            let len = (header & 0xffff) as usize;
            let (body, rest) = rest.split_at_checked(len)?;
            Some(((header >> 16) as u16, body, rest))
        });
        let Some((tag, body, rest)) = split else {
            data = &[];
            return Some(Err(Error::Malformed("WMI record length")));
        };
        data = rest;
        Some(Ok(Record { tag, data: body }))
    })
}

/// The command or event number and the records of a message.
pub fn split(message: &[u8]) -> Result<(u32, &[u8]), Error> {
    let (header, rest) = message
        .split_at_checked(4)
        .ok_or(Error::Malformed("WMI header"))?;
    let header = header
        .try_into()
        .map_err(|_| Error::Malformed("WMI header"))?;
    Ok((u32::from_le_bytes(header) & 0x00ff_ffff, rest))
}

/// The first record with a tag, after all of them were found well formed.
pub fn find<'a>(body: &'a [u8], tag: u16) -> Result<Record<'a>, Error> {
    let mut found = None;
    for record in records(body) {
        let record = record?;
        if record.tag == tag && found.is_none() {
            found = Some(record);
        }
    }
    found.ok_or(Error::Malformed("WMI record missing"))
}
