// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (wmi.c, wmi.h)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! Every event this station reads, parsed from bytes. What it does not know is
//! counted by the caller, not an error.

use alloc::vec::Vec;

use wlan::Mac;

use super::reg::{self, Regulatory};
use super::tlv::{find, records, split, Record, ARRAY_BYTE, ARRAY_UINT32};
use crate::Error;

/// The last service number this host reads (ath11k `WMI_MAX_EXT2_SERVICE`).
const SERVICES: usize = 384;

/// What the firmware can, as bits.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Services([u32; SERVICES / 32]);

impl core::fmt::Debug for Services {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let count: u32 = self.0.iter().map(|w| w.count_ones()).sum();
        write!(f, "{count} services")
    }
}

impl Services {
    pub fn has(&self, n: usize) -> bool {
        self.0.get(n / 32).is_some_and(|w| w & (1 << (n % 32)) != 0)
    }

    fn set(&mut self, n: usize) {
        if let Some(w) = self.0.get_mut(n / 32) {
            *w |= 1 << (n % 32);
        }
    }

    pub fn merge(&mut self, other: &Services) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a |= b;
        }
    }

    /// The regulatory list may come as the extended event.
    pub fn reg_cc_ext(&self) -> bool {
        self.has(281)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanKind {
    Started,
    Completed,
    OnChannel,
    OffChannel,
    Dequeued,
    Preempted,
    StartFailed,
    Other(u32),
}

/// A management frame. Its contents are not shown.
#[derive(Clone, PartialEq, Eq)]
pub struct Frame(pub Vec<u8>);

impl core::fmt::Debug for Frame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "frame of {} bytes", self.0.len())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    ServiceReady {
        services: Services,
        rf_chains: u32,
    },
    /// More services, after `ServiceReady`.
    ServicesAvailable(Services),
    ServiceReadyExt,
    ServiceReadyExt2,
    /// The firmware takes commands. `status` 0 is good.
    Ready {
        status: u32,
        mac: Mac,
    },
    Channels(Regulatory),
    Scan {
        kind: ScanKind,
        reason: u32,
        mhz: u32,
        scan_id: u32,
        vdev: u32,
    },
    /// A management frame heard.
    Management {
        frame: Frame,
        mhz: u16,
        dbm: i8,
    },
    /// What became of a frame this host sent; 0 is acknowledged.
    ManagementSent {
        id: u32,
        status: u32,
    },
    VdevStarted {
        vdev: u32,
        status: u32,
    },
    VdevStopped {
        vdev: u32,
    },
    VdevDeleted {
        vdev: u32,
    },
    PeerAssociated {
        vdev: u32,
        peer: Mac,
    },
    PeerDeleted {
        vdev: u32,
        peer: Mac,
    },
    /// The firmware gave up on the peer.
    PeerKickedOut {
        peer: Mac,
    },
    KeySet {
        vdev: u32,
        peer: Mac,
        index: u32,
        status: u32,
    },
    /// The firmware lost beacons or wants to move.
    Roam {
        vdev: u32,
        reason: u32,
    },
    /// Not one of the above.
    Unknown(u32),
}

mod id {
    pub const SERVICE_READY: u32 = 0x0001;
    pub const READY: u32 = 0x0002;
    pub const SERVICE_AVAILABLE: u32 = 0x0003;
    pub const SCAN: u32 = 0x3001;
    pub const SERVICE_READY_EXT: u32 = 0x4009;
    pub const SERVICE_READY_EXT2: u32 = 0x4022;
    pub const VDEV_START_RESPONSE: u32 = 0x5001;
    pub const VDEV_STOPPED: u32 = 0x5002;
    pub const VDEV_INSTALL_KEY_COMPLETE: u32 = 0x5003;
    pub const VDEV_DELETE_RESPONSE: u32 = 0x5006;
    pub const PEER_STA_KICKOUT: u32 = 0x6001;
    pub const PEER_ASSOC_CONF: u32 = 0x6006;
    pub const PEER_DELETE_RESPONSE: u32 = 0x6007;
    pub const MGMT_RX: u32 = 0x7001;
    pub const MGMT_TX_COMPLETION: u32 = 0x7006;
    pub const ROAM: u32 = 0xb001;
    pub const REG_CHAN_LIST_CC: u32 = 0x3a001;
    pub const REG_CHAN_LIST_CC_EXT: u32 = 0x3a003;
}

mod tag {
    pub const SERVICE_READY: u16 = 32;
    pub const READY: u16 = 35;
    pub const SCAN: u16 = 36;
    pub const VDEV_START_RESPONSE: u16 = 40;
    pub const VDEV_STOPPED: u16 = 41;
    pub const VDEV_INSTALL_KEY_COMPLETE: u16 = 42;
    pub const PEER_STA_KICKOUT: u16 = 43;
    pub const MGMT_RX: u16 = 44;
    pub const ROAM: u16 = 48;
    pub const MGMT_TX_COMPL: u16 = 423;
    pub const PEER_ASSOC_CONF: u16 = 434;
    pub const VDEV_DELETE_RESPONSE: u16 = 450;
    pub const PEER_DELETE_RESPONSE: u16 = 451;
    pub const SERVICE_AVAILABLE: u16 = 559;
}

/// Management frames with a bad checksum are not frames, nor are those the
/// chip could not decrypt or found to fail their integrity check.
const RX_BAD: u32 = 0x1 | 0x8 | 0x10 | 0x20;
/// ath11k's assumption of the noise floor.
const NOISE_DBM: i32 = -95;

/// `None`: a frame that is to be dropped.
pub fn parse(message: &[u8]) -> Result<Option<Event>, Error> {
    let (number, body) = split(message)?;
    let event = match number {
        id::SERVICE_READY => service_ready(body)?,
        id::SERVICE_AVAILABLE => service_available(body)?,
        id::SERVICE_READY_EXT => Event::ServiceReadyExt,
        id::SERVICE_READY_EXT2 => Event::ServiceReadyExt2,
        id::READY => ready(body)?,
        id::REG_CHAN_LIST_CC => Event::Channels(reg::parse(body, false)?),
        id::REG_CHAN_LIST_CC_EXT => Event::Channels(reg::parse(body, true)?),
        id::SCAN => scan(body)?,
        id::MGMT_RX => return management(body),
        id::MGMT_TX_COMPLETION => {
            let r = find(body, tag::MGMT_TX_COMPL)?;
            Event::ManagementSent {
                id: r.word(0)?,
                status: r.word(1)?,
            }
        }
        id::VDEV_START_RESPONSE => {
            // vdev, requestor, start or restart, status.
            let r = find(body, tag::VDEV_START_RESPONSE)?;
            Event::VdevStarted {
                vdev: r.word(0)?,
                status: r.word(3)?,
            }
        }
        id::VDEV_STOPPED => Event::VdevStopped {
            vdev: find(body, tag::VDEV_STOPPED)?.word(0)?,
        },
        id::VDEV_DELETE_RESPONSE => Event::VdevDeleted {
            vdev: find(body, tag::VDEV_DELETE_RESPONSE)?.word(0)?,
        },
        id::PEER_ASSOC_CONF => {
            let r = find(body, tag::PEER_ASSOC_CONF)?;
            Event::PeerAssociated {
                vdev: r.word(0)?,
                peer: r.mac(1)?,
            }
        }
        id::PEER_DELETE_RESPONSE => {
            let r = find(body, tag::PEER_DELETE_RESPONSE)?;
            Event::PeerDeleted {
                vdev: r.word(0)?,
                peer: r.mac(1)?,
            }
        }
        id::PEER_STA_KICKOUT => Event::PeerKickedOut {
            peer: find(body, tag::PEER_STA_KICKOUT)?.mac(0)?,
        },
        id::VDEV_INSTALL_KEY_COMPLETE => {
            // vdev, address (2), index, flags, status.
            let r = find(body, tag::VDEV_INSTALL_KEY_COMPLETE)?;
            Event::KeySet {
                vdev: r.word(0)?,
                peer: r.mac(1)?,
                index: r.word(3)?,
                status: r.word(5)?,
            }
        }
        id::ROAM => {
            let r = find(body, tag::ROAM)?;
            Event::Roam {
                vdev: r.word(0)?,
                reason: r.word(1)?,
            }
        }
        other => Event::Unknown(other),
    };
    Ok(Some(event))
}

fn service_ready(body: &[u8]) -> Result<Event, Error> {
    let mut fixed: Option<Record> = None;
    let mut bitmap: Option<Record> = None;
    for record in records(body) {
        let record = record?;
        if record.tag == tag::SERVICE_READY && fixed.is_none() {
            fixed = Some(record);
        } else if record.tag == ARRAY_UINT32 && bitmap.is_none() {
            bitmap = Some(record);
        }
    }
    let (Some(fixed), Some(bitmap)) = (fixed, bitmap) else {
        return Err(Error::Malformed("service ready"));
    };
    // Build (1), interface version (6), PHY, fragment entries, chains.
    let rf_chains = fixed.word(9)?;
    // The first 128 services, four to a word.
    let mut services = Services::default();
    for n in 0..128 {
        if bitmap.word(n / 4)? & (1 << (n % 4)) != 0 {
            services.set(n);
        }
    }
    Ok(Event::ServiceReady {
        services,
        rf_chains,
    })
}

fn service_available(body: &[u8]) -> Result<Event, Error> {
    let mut services = Services::default();
    for record in records(body) {
        let record = record?;
        // Services 128 to 255 are in the fixed record after a word of offset,
        // 256 to 383 in an array.
        let (first, from) = match record.tag {
            tag::SERVICE_AVAILABLE => (1, 128),
            ARRAY_UINT32 => (0, 256),
            _ => continue,
        };
        for n in 0..128 {
            if record.word(first + n / 32)? & (1 << (n % 32)) != 0 {
                services.set(from + n);
            }
        }
    }
    Ok(Event::ServicesAvailable(services))
}

fn ready(body: &[u8]) -> Result<Event, Error> {
    // Interface version (6), address (2), status.
    let r = find(body, tag::READY)?;
    Ok(Event::Ready {
        mac: r.mac(6)?,
        status: r.word(8)?,
    })
}

fn scan(body: &[u8]) -> Result<Event, Error> {
    let r = find(body, tag::SCAN)?;
    let kind = match r.word(0)? {
        0x01 => ScanKind::Started,
        0x02 => ScanKind::Completed,
        0x04 => ScanKind::OnChannel,
        0x08 => ScanKind::OffChannel,
        0x10 => ScanKind::Dequeued,
        0x20 => ScanKind::Preempted,
        0x40 => ScanKind::StartFailed,
        other => ScanKind::Other(other),
    };
    Ok(Event::Scan {
        kind,
        reason: r.word(1)?,
        mhz: r.word(2)?,
        scan_id: r.word(4)?,
        vdev: r.word(5)?,
    })
}

fn management(body: &[u8]) -> Result<Option<Event>, Error> {
    let mut header: Option<Record> = None;
    let mut bytes: Option<Record> = None;
    for record in records(body) {
        let record = record?;
        if record.tag == tag::MGMT_RX && header.is_none() {
            header = Some(record);
        } else if record.tag == ARRAY_BYTE && bytes.is_none() {
            bytes = Some(record);
        }
    }
    let (Some(header), Some(bytes)) = (header, bytes) else {
        return Err(Error::Malformed("management frame"));
    };
    // channel, snr, rate, mode, length, status, four chains, flags, rssi,
    // time (3), pdev, frequency.
    let channel = header.word(0)?;
    let snr = header.word(1)? as i32;
    let len = header.word(4)? as usize;
    let status = header.word(5)?;
    if status & RX_BAD != 0 {
        return Ok(None);
    }
    let frame = bytes
        .data
        .get(..len)
        .ok_or(Error::Malformed("management frame length"))?;
    let mhz = match header.word(16).unwrap_or(0) {
        0 => match channel {
            1..=13 => 2407 + 5 * channel,
            14 => 2484,
            36..=177 => 5000 + 5 * channel,
            _ => 0,
        },
        mhz => mhz,
    };
    Ok(Some(Event::Management {
        frame: Frame(frame.to_vec()),
        mhz: mhz.min(u32::from(u16::MAX)) as u16,
        dbm: snr.saturating_add(NOISE_DBM).clamp(-128, 127) as i8,
    }))
}
