//! Management frames (9.3.3): checked parsing and building.

use alloc::vec::Vec;

use crate::wire::Reader;
use crate::Mac;

pub(crate) mod subtype {
    pub const ASSOC_REQUEST: u8 = 0;
    pub const ASSOC_RESPONSE: u8 = 1;
    pub const PROBE_REQUEST: u8 = 4;
    pub const PROBE_RESPONSE: u8 = 5;
    pub const BEACON: u8 = 8;
    pub const DISASSOC: u8 = 10;
    pub const AUTH: u8 = 11;
    pub const DEAUTH: u8 = 12;
    pub const ACTION: u8 = 13;
}

pub(crate) const PROTECTED: u8 = 0x40;
const ORDER: u8 = 0x80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Category {
    BlockAck,
    SaQuery,
    Other(u8),
}

/// The bytes of a management frame taken apart. `body` is what follows the
/// fixed fields named for the kind. Some fields only an access point reads.
#[allow(dead_code)]
pub(crate) enum Body<'a> {
    Beacon {
        interval: u16,
        capability: u16,
        ies: &'a [u8],
    },
    ProbeRequest {
        ies: &'a [u8],
    },
    Auth {
        algorithm: u16,
        sequence: u16,
        status: u16,
        body: &'a [u8],
    },
    AssocRequest {
        capability: u16,
        ies: &'a [u8],
    },
    AssocResponse {
        capability: u16,
        status: u16,
        aid: u16,
        ies: &'a [u8],
    },
    Deauth {
        reason: u16,
        disassoc: bool,
    },
    Action {
        category: Category,
        body: &'a [u8],
    },
}

pub(crate) struct Frame<'a> {
    pub flags: u8,
    pub to: Mac,
    pub from: Mac,
    pub bssid: Mac,
    pub body: Body<'a>,
}

impl Frame<'_> {
    pub fn protected(&self) -> bool {
        self.flags & PROTECTED != 0
    }
}

/// `None` for anything that is not a whole management frame of a known kind.
pub(crate) fn parse(bytes: &[u8]) -> Option<Frame<'_>> {
    let mut r = Reader::new(bytes);
    let [control, flags] = r.array::<2>()?;
    // Version 0, type management.
    if control & 0x0f != 0 {
        return None;
    }
    let _duration = r.le16()?;
    let to = Mac(r.array()?);
    let from = Mac(r.array()?);
    let bssid = Mac(r.array()?);
    let sequence = r.le16()?;
    // Fragments are not put together.
    if flags & 0x04 != 0 || sequence & 0x0f != 0 {
        return None;
    }
    if flags & ORDER != 0 {
        r.take(4)?;
    }
    let body = match control >> 4 {
        subtype::BEACON | subtype::PROBE_RESPONSE => {
            r.take(8)?;
            Body::Beacon {
                interval: r.le16()?,
                capability: r.le16()?,
                ies: r.rest(),
            }
        }
        subtype::PROBE_REQUEST => Body::ProbeRequest { ies: r.rest() },
        subtype::AUTH => Body::Auth {
            algorithm: r.le16()?,
            sequence: r.le16()?,
            status: r.le16()?,
            body: r.rest(),
        },
        subtype::ASSOC_REQUEST => {
            let capability = r.le16()?;
            let _listen = r.le16()?;
            Body::AssocRequest {
                capability,
                ies: r.rest(),
            }
        }
        subtype::ASSOC_RESPONSE => Body::AssocResponse {
            capability: r.le16()?,
            status: r.le16()?,
            aid: r.le16()? & 0x3fff,
            ies: r.rest(),
        },
        kind @ (subtype::DEAUTH | subtype::DISASSOC) => Body::Deauth {
            reason: r.le16()?,
            disassoc: kind == subtype::DISASSOC,
        },
        subtype::ACTION => Body::Action {
            category: match r.u8()? {
                3 => Category::BlockAck,
                8 => Category::SaQuery,
                other => Category::Other(other),
            },
            body: r.rest(),
        },
        _ => return None,
    };
    Some(Frame {
        flags,
        to,
        from,
        bssid,
        body,
    })
}

/// The header and then `body`. Duration and sequence are left to the chip.
pub(crate) fn build(kind: u8, to: Mac, from: Mac, bssid: Mac, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + body.len());
    out.extend([kind << 4, 0, 0, 0]);
    out.extend(to.0);
    out.extend(from.0);
    out.extend(bssid.0);
    out.extend([0, 0]);
    out.extend(body);
    out
}

pub(crate) fn words(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
