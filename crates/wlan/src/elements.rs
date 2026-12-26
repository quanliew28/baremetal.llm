//! Information elements (IEEE 802.11 9.4.2).

use alloc::vec::Vec;

use crate::wire::Reader;

pub mod id {
    pub const SSID: u8 = 0;
    pub const RATES: u8 = 1;
    pub const DS_CHANNEL: u8 = 3;
    pub const TIM: u8 = 5;
    pub const COUNTRY: u8 = 7;
    pub const POWER_CONSTRAINT: u8 = 32;
    pub const POWER_CAPABILITY: u8 = 33;
    pub const SUPPORTED_CHANNELS: u8 = 36;
    pub const CHANNEL_SWITCH: u8 = 37;
    pub const HT_CAPABILITIES: u8 = 45;
    pub const RSN: u8 = 48;
    pub const EXTENDED_RATES: u8 = 50;
    pub const HT_OPERATION: u8 = 61;
    pub const MME: u8 = 76;
    pub const EXTENDED_CAPABILITIES: u8 = 127;
    pub const VHT_CAPABILITIES: u8 = 191;
    pub const VHT_OPERATION: u8 = 192;
    pub const VENDOR: u8 = 221;
    pub const RSNX: u8 = 244;
    pub const EXTENSION: u8 = 255;

    pub const EXT_HE_CAPABILITIES: u8 = 35;
    pub const EXT_HE_OPERATION: u8 = 36;
    pub const EXT_TOKEN_CONTAINER: u8 = 93;
}

/// Each element in turn. Stops at the first whose length does not fit, and
/// says so through [`well_formed`].
pub fn each(bytes: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    let mut reader = Reader::new(bytes);
    core::iter::from_fn(move || {
        let id = reader.u8()?;
        let len = reader.u8()?;
        Some((id, reader.take(len.into())?))
    })
}

pub(crate) fn well_formed(bytes: &[u8]) -> bool {
    let mut reader = Reader::new(bytes);
    while !reader.is_empty() {
        let ok = reader.u8().is_some()
            && reader
                .u8()
                .is_some_and(|len| reader.take(len.into()).is_some());
        if !ok {
            return false;
        }
    }
    true
}

pub fn find(bytes: &[u8], want: u8) -> Option<&[u8]> {
    each(bytes).find(|(id, _)| *id == want).map(|(_, v)| v)
}

/// The element with its identifier and length, as it was sent.
pub(crate) fn find_whole(bytes: &[u8], want: u8) -> Option<Vec<u8>> {
    find(bytes, want).map(|body| {
        let mut out = Vec::with_capacity(body.len() + 2);
        put(&mut out, want, body);
        out
    })
}

pub fn find_ext(bytes: &[u8], want: u8) -> Option<&[u8]> {
    each(bytes)
        .filter(|(i, _)| *i == id::EXTENSION)
        .find_map(|(_, v)| match v.split_first() {
            Some((&e, body)) if e == want => Some(body),
            _ => None,
        })
}

/// A vendor element by its maker and type, without those four bytes.
pub fn find_vendor(bytes: &[u8], tag: [u8; 4]) -> Option<&[u8]> {
    each(bytes)
        .filter(|(i, _)| *i == id::VENDOR)
        .find_map(|(_, v)| v.strip_prefix(&tag[..]))
}

pub const WMM: [u8; 4] = [0x00, 0x50, 0xf2, 0x02];
pub(crate) const WPA1: [u8; 4] = [0x00, 0x50, 0xf2, 0x01];

/// Appends an element; a body over 255 bytes is cut (ours never are).
pub(crate) fn put(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    let len = u8::try_from(body.len()).unwrap_or(u8::MAX);
    out.push(id);
    out.push(len);
    out.extend(body.iter().take(len.into()));
}

/// The most power the country element allows on a channel, by its number.
pub(crate) fn country_limit(body: &[u8], number: u8) -> Option<i8> {
    let mut reader = Reader::new(body.get(3..)?);
    loop {
        let [first, count, dbm] = reader.array::<3>()?;
        // 201 and up are operating triplets, not channels.
        if first >= 201 {
            continue;
        }
        // 2.4 GHz numbers follow each other, the others go in fours.
        let step = if first <= 14 { 1 } else { 4 };
        let last = u16::from(first) + u16::from(count.saturating_sub(1)) * step;
        let n = u16::from(number);
        if n >= first.into() && n <= last && (n - u16::from(first)) % step == 0 {
            return Some(dbm as i8);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelSwitch {
    /// Stop sending until the switch.
    pub quiet: bool,
    pub number: u8,
    /// Beacons left before the switch.
    pub count: u8,
}

pub(crate) fn channel_switch(body: &[u8]) -> Option<ChannelSwitch> {
    let [mode, number, count]: [u8; 3] = body.try_into().ok()?;
    Some(ChannelSwitch {
        quiet: mode == 1,
        number,
        count,
    })
}

/// What one of the four queues may do (WMM).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Queue {
    pub aifsn: u8,
    pub admission: bool,
    pub ecw_min: u8,
    pub ecw_max: u8,
    pub txop_32us: u16,
}

/// Best effort, background, video, voice. From the WMM parameter element.
pub fn wmm_queues(body: &[u8]) -> Option<[Queue; 4]> {
    let mut reader = Reader::new(body);
    let subtype = reader.u8()?;
    let _version = reader.u8()?;
    let _info = reader.array::<2>()?;
    if subtype != 1 {
        return None;
    }
    let mut queues = [Queue::default(); 4];
    for _ in 0..4 {
        let aci = reader.u8()?;
        let ecw = reader.u8()?;
        let txop_32us = reader.le16()?;
        let slot = queues.get_mut(usize::from((aci >> 5) & 3))?;
        *slot = Queue {
            aifsn: aci & 15,
            admission: aci & 16 != 0,
            ecw_min: ecw & 15,
            ecw_max: ecw >> 4,
            txop_32us,
        };
    }
    Some(queues)
}
