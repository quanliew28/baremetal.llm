//! The frames we send that carry elements.

use alloc::vec::Vec;

use crate::channel::{number_of, Width};
use crate::elements::{self, id};
use crate::frame::{self, subtype, words};
use crate::networks::Ssid;
use crate::{Channel, Mac};

/// What the chip can do, as the access point is to be told.
#[derive(Clone, Debug)]
pub struct Abilities {
    pub widest: Width,
    /// Body of the HT capabilities element.
    pub ht: Option<[u8; 26]>,
    /// Body of the VHT capabilities element, used on 5 GHz.
    pub vht: Option<[u8; 12]>,
    /// HE capabilities element after its extension number.
    pub he: Option<Vec<u8>>,
}

impl Default for Abilities {
    /// One stream of HT and VHT up to 80 MHz: what every access point takes.
    fn default() -> Self {
        let mut ht = [0; 26];
        // 40 MHz, no static power save, short guard intervals.
        ht[0] = 0x6e;
        // A-MPDU up to 64 KiB, 4 us apart.
        ht[2] = 0x17;
        ht[3] = 0xff;
        // Short guard interval at 80 MHz; MCS 0 to 9, one stream.
        let vht = [0x20, 0, 0x80, 0x03, 0xfe, 0xff, 0, 0, 0xfe, 0xff, 0, 0];
        Abilities {
            widest: Width::Mhz80,
            ht: Some(ht),
            vht: Some(vht),
            he: None,
        }
    }
}

/// Basic rates have the top bit set.
const RATES_2: [u8; 8] = [0x82, 0x84, 0x8b, 0x96, 0x0c, 0x12, 0x18, 0x24];
const EXTENDED_2: [u8; 4] = [0x30, 0x48, 0x60, 0x6c];
const RATES_5: [u8; 8] = [0x8c, 0x12, 0x98, 0x24, 0xb0, 0x48, 0x60, 0x6c];
/// WMM information element: we use its four queues, no power save.
const WMM_INFO: [u8; 7] = [0x00, 0x50, 0xf2, 0x02, 0x00, 0x01, 0x00];

fn rates(out: &mut Vec<u8>, five: bool) {
    if five {
        elements::put(out, id::RATES, &RATES_5);
    } else {
        elements::put(out, id::RATES, &RATES_2);
        elements::put(out, id::EXTENDED_RATES, &EXTENDED_2);
    }
}

/// A probe request for `ssid` (empty: for any), if the glue has to build one.
pub fn probe_request(own: Mac, ssid: &Ssid, five: bool) -> Vec<u8> {
    let mut body = Vec::new();
    elements::put(&mut body, id::SSID, ssid.as_bytes());
    rates(&mut body, five);
    let all = Mac::BROADCAST;
    frame::build(subtype::PROBE_REQUEST, all, own, all, &body)
}

pub(super) struct Association<'a> {
    pub ssid: &'a Ssid,
    pub mhz: u16,
    pub ap_capability: u16,
    pub secured: bool,
    /// The RSN element and its extension.
    pub security: &'a [u8],
    pub max_dbm: i8,
    pub channels: &'a [Channel],
}

/// The body of the association request.
pub(super) fn association(abilities: &Abilities, a: &Association<'_>) -> Vec<u8> {
    let five = a.mhz > 4000;
    // ESS, short preamble and slot; privacy and spectrum management as needed.
    let spectrum = a.ap_capability & 0x100 != 0;
    let mut capability = 0x0421u16;
    capability |= if a.secured { 0x10 } else { 0 };
    capability |= if spectrum { 0x100 } else { 0 };
    let listen_interval = 1;
    let mut body = words(&[capability, listen_interval]);
    elements::put(&mut body, id::SSID, a.ssid.as_bytes());
    rates(&mut body, five);
    if spectrum {
        elements::put(
            &mut body,
            id::POWER_CAPABILITY,
            &[0, a.max_dbm.max(0) as u8],
        );
        let supported: Vec<u8> = a
            .channels
            .iter()
            .filter(|c| !c.radar && (c.mhz > 4000) == five)
            .take(100)
            .flat_map(|c| [number_of(c.mhz), 1])
            .collect();
        elements::put(&mut body, id::SUPPORTED_CHANNELS, &supported);
    }
    body.extend(a.security);
    if let Some(mut ht) = abilities.ht {
        if abilities.widest == Width::Mhz20 {
            ht[0] &= !0x42;
        }
        elements::put(&mut body, id::HT_CAPABILITIES, &ht);
        if let (true, Some(vht)) = (five, abilities.vht) {
            elements::put(&mut body, id::VHT_CAPABILITIES, &vht);
        }
        if let Some(he) = &abilities.he {
            let mut ext = alloc::vec![id::EXT_HE_CAPABILITIES];
            ext.extend(he);
            elements::put(&mut body, id::EXTENSION, &ext);
        }
        elements::put(&mut body, id::VENDOR, &WMM_INFO);
    }
    body
}
