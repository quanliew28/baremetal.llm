// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (wmi.c, wmi.h, hw.c,
// mac.c)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! Every command this station sends, each a plain function giving bytes. No
//! access-point, monitor, spectral, sleep or debug commands.
//!
//! The record layouts are written out in the order of ath11k's structures.

use alloc::vec::Vec;

use wlan::{Channel, Mac};

use super::tlv::{Writer, ARRAY_BYTE, ARRAY_FIXED_STRUCT, ARRAY_STRUCT, ARRAY_UINT32};

/// The one radio of this chip.
const PDEV: u32 = 0;
/// Marks this host's scans; the events carry it back.
pub const SCAN_ID: u32 = 0xa000;

mod id {
    pub const INIT: u32 = 0x0001;
    pub const START_SCAN: u32 = 0x3001;
    pub const STOP_SCAN: u32 = 0x3002;
    pub const SCAN_CHAN_LIST: u32 = 0x3003;
    pub const PDEV_SET_PARAM: u32 = 0x4003;
    pub const PDEV_SET_HW_MODE: u32 = 0x401e;
    pub const VDEV_CREATE: u32 = 0x5001;
    pub const VDEV_DELETE: u32 = 0x5002;
    pub const VDEV_START: u32 = 0x5003;
    pub const VDEV_RESTART: u32 = 0x5004;
    pub const VDEV_UP: u32 = 0x5005;
    pub const VDEV_STOP: u32 = 0x5006;
    pub const VDEV_DOWN: u32 = 0x5007;
    pub const VDEV_SET_PARAM: u32 = 0x5008;
    pub const VDEV_INSTALL_KEY: u32 = 0x5009;
    pub const PEER_CREATE: u32 = 0x6001;
    pub const PEER_DELETE: u32 = 0x6002;
    pub const PEER_SET_PARAM: u32 = 0x6004;
    pub const PEER_ASSOC: u32 = 0x6005;
    pub const PEER_REORDER_QUEUE_SETUP: u32 = 0x6013;
    pub const MGMT_TX_SEND: u32 = 0x7008;
    pub const STA_POWERSAVE_MODE: u32 = 0x9001;
    pub const SET_CURRENT_COUNTRY: u32 = 0x3a001;
}

mod tag {
    pub const INIT: u16 = 74;
    pub const RESOURCE_CONFIG: u16 = 75;
    pub const START_SCAN: u16 = 77;
    pub const STOP_SCAN: u16 = 78;
    pub const SCAN_CHAN_LIST: u16 = 79;
    pub const CHANNEL: u16 = 80;
    pub const PDEV_SET_PARAM: u16 = 82;
    pub const VDEV_CREATE: u16 = 86;
    pub const VDEV_DELETE: u16 = 87;
    pub const VDEV_START: u16 = 88;
    pub const VDEV_UP: u16 = 92;
    pub const VDEV_STOP: u16 = 93;
    pub const VDEV_DOWN: u16 = 94;
    pub const VDEV_SET_PARAM: u16 = 95;
    pub const VDEV_INSTALL_KEY: u16 = 96;
    pub const PEER_CREATE: u16 = 97;
    pub const PEER_DELETE: u16 = 98;
    pub const PEER_SET_PARAM: u16 = 100;
    pub const PEER_ASSOC: u16 = 101;
    pub const VHT_RATE_SET: u16 = 102;
    pub const STA_POWERSAVE_MODE: u16 = 108;
    pub const VDEV_TXRX_STREAMS: u16 = 411;
    pub const MGMT_TX_SEND: u16 = 422;
    pub const PDEV_SET_HW_MODE: u16 = 515;
    pub const REORDER_QUEUE_SETUP: u16 = 549;
    pub const SET_CURRENT_COUNTRY: u16 = 607;
}

/// Parameters set with `vdev_set_param`, for the data part.
pub const VDEV_PARAM_TX_ENCAP_TYPE: u32 = 48;
pub const VDEV_PARAM_NSS: u32 = 34;
pub const VDEV_PARAM_RX_DECAP_TYPE: u32 = 91;
/// Peer parameter: the port is open (the handshake is done).
const PEER_PARAM_AUTHORIZE: u32 = 3;

/// The radio mode, always 20 MHz wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phy {
    Legacy,
    Ht,
    Vht,
}

impl Phy {
    fn mode(self, mhz: u16) -> u32 {
        let five = mhz > 4000;
        match self {
            Phy::Legacy if five => 0,
            Phy::Legacy => 1,
            Phy::Ht if five => 4,
            Phy::Ht => 5,
            Phy::Vht if five => 8,
            Phy::Vht => 11,
        }
    }
}

const PASSIVE: u32 = 1 << 7;
const DFS: u32 = 1 << 10;
const ALLOW_HT: u32 = 1 << 11;
const ALLOW_VHT: u32 = 1 << 12;

/// The channel record. Power is given in half dBm and never above the list's.
fn channel(out: &mut Writer, channel: Channel, phy: Phy) {
    let power = u32::from(channel.max_dbm.max(0).unsigned_abs()) * 2;
    let power = power.min(0xff);
    let mut info = phy.mode(channel.mhz);
    if channel.passive {
        info |= PASSIVE;
    }
    if channel.radar {
        info |= DFS;
    }
    info |= match phy {
        Phy::Legacy => 0,
        Phy::Ht => ALLOW_HT,
        Phy::Vht => ALLOW_HT | ALLOW_VHT,
    };
    let mhz = u32::from(channel.mhz);
    out.record(tag::CHANNEL, |out| {
        // Frequency, centres, flags, then minimum, maximum and regulatory
        // power with the class, then antenna gain and transmit power.
        out.words(&[mhz, mhz, 0, info]);
        out.word((power << 8) | (power << 16));
        out.word(power << 8);
    });
}

/// The firmware's resources, ath11k's values for this chip.
pub fn init(rf_chains: u32, reg_cc_ext: bool) -> Vec<u8> {
    let chains = (1u32 << rf_chains.clamp(1, 4)) - 1;
    // Words of `wmi_resource_config` after its header, by their number.
    let mut config = [0u32; 72];
    let set: [(usize, u32); 31] = [
        (0, 3),       // vdevs
        (1, 16),      // peers
        (2, 3),       // offload peers
        (3, 3),       // offload reorder buffers
        (4, 2),       // keys of a peer
        (5, 32),      // TIDs
        (6, 16),      // address table skid limit
        (7, chains),  // transmit chains
        (8, chains),  // receive chains
        (9, 100),     // receive timeout, BK
        (10, 100),    // BE
        (11, 100),    // VI
        (12, 40),     // VO
        (13, 1),      // decapsulation: native Wi-Fi
        (14, 4),      // pending scans
        (15, 3),      // beacon-miss offload vdevs
        (16, 3),      // roaming offload vdevs
        (17, 8),      // roaming offload profiles
        (21, 1024),   // transmit debug log
        (27, 2),      // group-key offload vdevs
        (28, 0x400),  // MSDU descriptors
        (29, 0xa),    // fragment entries
        (30, 1),      // TDLS vdevs
        (31, 8),      // TDLS table
        (32, 2),      // beacon offload vdevs
        (33, 0x20),   // multicast filters
        (34, 0x16),   // wake filters
        (43, 1 << 5), // flag1: 64-bit channel information
        (53, 1),      // pdev ids are used
        (67, 1 << 9), // flags2: next DTIM count
        (68, u32::from(reg_cc_ext) << 4),
    ];
    for (at, value) in set {
        if let Some(slot) = config.get_mut(at) {
            *slot = value;
        }
    }
    let mut out = Writer::new(id::INIT);
    out.record(tag::INIT, |out| {
        // The host's interface version and the number of memory chunks: none,
        // this chip takes its memory over WLFW.
        out.words(&[0; 7]);
    });
    out.record(tag::RESOURCE_CONFIG, |out| out.words(&config));
    out.record(ARRAY_STRUCT, |_| {});
    out.finish()
}

pub fn pdev_set_param(param: u32, value: u32) -> Vec<u8> {
    let mut out = Writer::new(id::PDEV_SET_PARAM);
    out.record(tag::PDEV_SET_PARAM, |out| out.words(&[PDEV, param, value]));
    out.finish()
}

/// One radio for each band at once, as this chip is always run. Without it the
/// firmware scans and hears nothing.
pub fn both_bands() -> Vec<u8> {
    const DBS: u32 = 1;
    let mut out = Writer::new(id::PDEV_SET_HW_MODE);
    out.record(tag::PDEV_SET_HW_MODE, |out| out.words(&[PDEV, DBS, 0]));
    out.finish()
}

/// The antennas used to send and to receive, one bit each.
pub fn antennas(rf_chains: u32) -> [Vec<u8>; 2] {
    const TX_CHAIN_MASK: u32 = 1;
    const RX_CHAIN_MASK: u32 = 2;
    let mask = (1u32 << rf_chains.clamp(1, 4)) - 1;
    [TX_CHAIN_MASK, RX_CHAIN_MASK].map(|param| pdev_set_param(param, mask))
}

/// Channels the scanner may use, from the firmware's own list.
pub fn scan_channel_list(channels: &[Channel], append: bool) -> Vec<u8> {
    let mut out = Writer::new(id::SCAN_CHAN_LIST);
    out.record(tag::SCAN_CHAN_LIST, |out| {
        out.words(&[channels.len() as u32, u32::from(append), PDEV]);
    });
    out.record(ARRAY_STRUCT, |out| {
        for &c in channels {
            channel(out, c, Phy::Vht);
        }
    });
    out.finish()
}

/// How one scan is run.
#[derive(Clone, Copy)]
pub struct Scan<'a> {
    pub vdev: u32,
    /// Sends probe requests; else only listens.
    pub active: bool,
    pub frequencies: &'a [u16],
    /// This station's address, for probe requests.
    pub mac: Mac,
    /// Asked for by name in the probe requests; empty: any network.
    pub ssid: &'a [u8],
}

/// The name asked for is not shown.
impl core::fmt::Debug for Scan<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Scan({} channels, {})",
            self.frequencies.len(),
            self.active
        )
    }
}

const SCAN_PASSIVE: u32 = 0x1;
const SCAN_ADD_BROADCAST_PROBE: u32 = 0x2;
const SCAN_ADD_CCK: u32 = 0x4;
const SCAN_ADD_OFDM: u32 = 0x8;
const SCAN_CHANNEL_STATS: u32 = 0x10;
/// Events asked for: started, completed, on channel, off channel, dequeued,
/// start failed.
const SCAN_EVENTS: u32 = 0x5f;

pub fn start_scan(scan: Scan) -> Vec<u8> {
    let flags = SCAN_CHANNEL_STATS
        | if scan.active {
            SCAN_ADD_BROADCAST_PROBE | SCAN_ADD_CCK | SCAN_ADD_OFDM
        } else {
            SCAN_PASSIVE
        };
    let ssids = usize::from(scan.active);
    let mut out = Writer::new(id::START_SCAN);
    out.record(tag::START_SCAN, |out| {
        out.words(&[
            SCAN_ID,
            SCAN_ID + 1,
            scan.vdev,
            1, // priority: low
            SCAN_EVENTS,
            50,  // dwell, active
            150, // dwell, passive
            50,  // rest, minimum
            500, // rest, maximum
            0,   // probe repeat
            0,   // probe spacing
            0,   // idle
            20_000,
            5, // probe delay
            flags,
            0, // burst
            scan.frequencies.len() as u32,
            1, // BSSIDs
            ssids as u32,
            0, // extra elements
            0, // probes
        ]);
        out.mac(scan.mac);
        out.mac(Mac([0; 6]));
        // Element bitmap, vendor OUIs, extended flags, 2.4 and 6 GHz dwells,
        // start offset.
        out.words(&[0; 8]);
        out.words(&[0; 6]);
    });
    out.record(ARRAY_UINT32, |out| {
        for &f in scan.frequencies {
            out.word(u32::from(f));
        }
    });
    out.record(ARRAY_FIXED_STRUCT, |out| {
        // The network asked for: its length and eight words of name. Empty is
        // the wildcard.
        for _ in 0..ssids {
            let ssid = scan.ssid.get(..32).unwrap_or(scan.ssid);
            let mut name = [0u8; 32];
            for (to, &byte) in name.iter_mut().zip(ssid) {
                *to = byte;
            }
            out.word(ssid.len() as u32);
            out.bytes(&name);
        }
    });
    out.record(ARRAY_FIXED_STRUCT, |out| out.mac(Mac::BROADCAST));
    out.record(ARRAY_BYTE, |_| {});
    out.finish()
}

pub fn stop_scan(vdev: u32) -> Vec<u8> {
    let mut out = Writer::new(id::STOP_SCAN);
    // Requester, scan, "this one", vdev, radio.
    out.record(tag::STOP_SCAN, |out| {
        out.words(&[SCAN_ID, SCAN_ID, 0, vdev, PDEV]);
    });
    out.finish()
}

/// A station interface.
pub fn vdev_create(vdev: u32, mac: Mac, rf_chains: u32) -> Vec<u8> {
    const STATION: u32 = 2;
    let mut out = Writer::new(id::VDEV_CREATE);
    out.record(tag::VDEV_CREATE, |out| {
        out.words(&[vdev, STATION, 0]);
        out.mac(mac);
        out.words(&[2, PDEV, 0, 0]);
    });
    out.record(ARRAY_STRUCT, |out| {
        for band in 0..2 {
            out.record(tag::VDEV_TXRX_STREAMS, |out| {
                out.words(&[band, rf_chains, rf_chains]);
            });
        }
    });
    out.finish()
}

fn vdev_only(command: u32, tag: u16, vdev: u32) -> Vec<u8> {
    let mut out = Writer::new(command);
    out.record(tag, |out| out.word(vdev));
    out.finish()
}

pub fn vdev_delete(vdev: u32) -> Vec<u8> {
    vdev_only(id::VDEV_DELETE, tag::VDEV_DELETE, vdev)
}

pub fn vdev_stop(vdev: u32) -> Vec<u8> {
    vdev_only(id::VDEV_STOP, tag::VDEV_STOP, vdev)
}

pub fn vdev_down(vdev: u32) -> Vec<u8> {
    vdev_only(id::VDEV_DOWN, tag::VDEV_DOWN, vdev)
}

/// What the interface is tuned to before joining.
#[derive(Clone, Copy)]
pub struct Start<'a> {
    pub vdev: u32,
    pub channel: Channel,
    pub phy: Phy,
    /// The network's name, at most 32 bytes.
    pub ssid: &'a [u8],
    pub beacon_interval: u16,
    pub dtim: u8,
    /// Protected management frames.
    pub pmf: bool,
}

/// The name is not shown.
impl core::fmt::Debug for Start<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Start")
            .field("vdev", &self.vdev)
            .field("channel", &self.channel)
            .field("phy", &self.phy)
            .finish_non_exhaustive()
    }
}

pub fn vdev_start(start: Start) -> Vec<u8> {
    start_request(id::VDEV_START, start)
}

/// The same request for an interface already up, on another channel.
pub fn vdev_restart(start: Start) -> Vec<u8> {
    start_request(id::VDEV_RESTART, start)
}

fn start_request(command: u32, start: Start) -> Vec<u8> {
    const PMF: u32 = 1 << 1;
    const LDPC_RX: u32 = 1 << 3;
    let ssid = start.ssid.get(..32).unwrap_or(start.ssid);
    let mut name = [0u8; 32];
    for (out, &byte) in name.iter_mut().zip(ssid) {
        *out = byte;
    }
    let mut out = Writer::new(command);
    out.record(tag::VDEV_START, |out| {
        out.words(&[
            start.vdev,
            0, // requestor
            u32::from(start.beacon_interval),
            u32::from(start.dtim),
            if start.pmf { PMF | LDPC_RX } else { LDPC_RX },
        ]);
        out.word(ssid.len() as u32);
        out.bytes(&name);
        // Beacon rate and power, absences, hardware acknowledgement, streams,
        // HE, radar wait, domain, rate floor, two multiple-BSSID words.
        out.words(&[0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0]);
    });
    channel(&mut out, start.channel, start.phy);
    out.record(ARRAY_STRUCT, |_| {});
    out.finish()
}

pub fn vdev_up(vdev: u32, aid: u16, bssid: Mac) -> Vec<u8> {
    let mut out = Writer::new(id::VDEV_UP);
    out.record(tag::VDEV_UP, |out| {
        out.words(&[vdev, u32::from(aid)]);
        out.mac(bssid);
        out.mac(Mac([0; 6]));
        out.words(&[0, 0]);
    });
    out.finish()
}

pub fn vdev_set_param(vdev: u32, param: u32, value: u32) -> Vec<u8> {
    let mut out = Writer::new(id::VDEV_SET_PARAM);
    out.record(tag::VDEV_SET_PARAM, |out| out.words(&[vdev, param, value]));
    out.finish()
}

/// Sleeping off: the chip stays awake for every beacon.
pub fn power_save_off(vdev: u32) -> Vec<u8> {
    let mut out = Writer::new(id::STA_POWERSAVE_MODE);
    out.record(tag::STA_POWERSAVE_MODE, |out| out.words(&[vdev, 0]));
    out.finish()
}

pub fn set_country(alpha2: [u8; 2]) -> Vec<u8> {
    let [a, b] = alpha2;
    let mut out = Writer::new(id::SET_CURRENT_COUNTRY);
    out.record(tag::SET_CURRENT_COUNTRY, |out| {
        out.words(&[PDEV, u32::from_le_bytes([a, b, 0, 0])]);
    });
    out.finish()
}

pub fn peer_create(vdev: u32, peer: Mac) -> Vec<u8> {
    let mut out = Writer::new(id::PEER_CREATE);
    out.record(tag::PEER_CREATE, |out| {
        out.word(vdev);
        out.mac(peer);
        out.word(0); // an ordinary peer
    });
    out.finish()
}

pub fn peer_delete(vdev: u32, peer: Mac) -> Vec<u8> {
    let mut out = Writer::new(id::PEER_DELETE);
    out.record(tag::PEER_DELETE, |out| {
        out.word(vdev);
        out.mac(peer);
    });
    out.finish()
}

/// What the access point said it can, after association.
#[derive(Clone, Debug)]
pub struct PeerAssoc {
    pub vdev: u32,
    pub peer: Mac,
    pub aid: u16,
    pub capability: u16,
    pub listen_interval: u16,
    pub channel_mhz: u16,
    pub phy: Phy,
    /// Quality of service (WMM).
    pub qos: bool,
    /// A four-way handshake follows, so the port stays closed.
    pub handshake: bool,
    pub pmf: bool,
    /// In units of 500 kbit/s, at most 12 of them are used.
    pub legacy_rates: Vec<u8>,
    /// The HT capability field, when the access point has HT.
    pub ht_capability: u16,
    /// A-MPDU parameters byte of the HT element.
    pub ht_ampdu: u8,
    /// MCS indexes the access point receives.
    pub ht_mcs: Vec<u8>,
    /// VHT capability and supported-MCS words, when it has VHT.
    pub vht: Option<(u32, u16, u16, u16, u16)>,
}

const PEER_AUTH: u32 = 0x1;
const PEER_QOS: u32 = 0x2;
const PEER_NEED_PTK: u32 = 0x4;
const PEER_HT: u32 = 0x1000;
const PEER_STBC: u32 = 0x8000;
const PEER_LDPC: u32 = 0x1_0000;
const PEER_VHT: u32 = 0x0200_0000;
const PEER_PMF: u32 = 0x0800_0000;

pub fn peer_assoc(assoc: &PeerAssoc) -> Vec<u8> {
    let ht = assoc.phy != Phy::Legacy && !assoc.ht_mcs.is_empty();
    let vht = assoc.vht.filter(|_| assoc.phy == Phy::Vht);
    let legacy: Vec<u8> = assoc.legacy_rates.iter().copied().take(12).collect();
    let ht_rates: Vec<u8> = if ht {
        assoc.ht_mcs.iter().copied().take(32).collect()
    } else {
        Vec::new()
    };
    let mut flags = 0;
    if assoc.qos {
        flags |= PEER_QOS;
        if ht {
            flags |= PEER_HT;
            if assoc.ht_capability & 0x0001 != 0 {
                flags |= PEER_LDPC;
            }
            if assoc.ht_capability & 0x0300 != 0 {
                flags |= PEER_STBC;
            }
        }
        if vht.is_some() {
            flags |= PEER_VHT;
        }
    }
    flags |= if assoc.handshake {
        PEER_NEED_PTK
    } else {
        PEER_AUTH
    };
    if assoc.pmf {
        flags |= PEER_PMF;
    }
    let nss: u32 = if ht_rates.iter().any(|&m| m >= 8) {
        2
    } else {
        1
    };
    // Rate capability flags of the firmware's rate control.
    let mut rate_caps = 0;
    if ht {
        rate_caps |= 0x08;
        if nss == 2 {
            rate_caps |= 0x01;
        }
    }
    // A-MPDU length exponent and density, as ath11k computes them.
    let max_mpdu = if ht {
        (1u32 << (13 + u32::from(assoc.ht_ampdu & 3))) - 1
    } else {
        0
    };
    let density = if ht {
        match (assoc.ht_ampdu >> 2) & 7 {
            0 => 0,
            1..=3 => 1,
            4 => 2,
            5 => 4,
            6 => 8,
            _ => 16,
        }
    } else {
        0
    };
    // Short guard intervals off: the default guard interval is left alone.
    let ht_caps = if ht {
        u32::from(assoc.ht_capability & !0x0060)
    } else {
        0
    };
    let (vht_caps, vht_sets) =
        vht.map_or((0, [0; 4]), |(caps, rx_rate, rx_set, tx_rate, tx_set)| {
            (
                caps,
                [
                    u32::from(rx_rate),
                    u32::from(rx_set),
                    u32::from(tx_rate),
                    u32::from(tx_set),
                ],
            )
        });
    let mut out = Writer::new(id::PEER_ASSOC);
    out.record(tag::PEER_ASSOC, |out| {
        out.mac(assoc.peer);
        out.words(&[
            assoc.vdev,
            1, // a new association
            u32::from(assoc.aid),
            flags,
            u32::from(assoc.capability),
            u32::from(assoc.listen_interval),
            ht_caps,
            max_mpdu,
            density,
            rate_caps,
            nss,
            vht_caps,
            assoc.phy.mode(assoc.channel_mhz),
            0,
            0,
            legacy.len() as u32,
            ht_rates.len() as u32,
            0, // bandwidth override
        ]);
        // HE: thresholds (10), capabilities, operation, PHY (3), MCS count,
        // extensions, internal, rate floor, 6 GHz.
        out.words(&[0; 10]);
        out.words(&[0; 10]);
    });
    out.record(ARRAY_BYTE, |out| out.bytes(&legacy));
    out.record(ARRAY_BYTE, |out| out.bytes(&ht_rates));
    out.record(tag::VHT_RATE_SET, |out| {
        out.words(&vht_sets);
        out.word(0);
    });
    out.record(ARRAY_STRUCT, |_| {});
    out.finish()
}

/// The access point's port opened.
pub fn peer_authorize(vdev: u32, peer: Mac) -> Vec<u8> {
    peer_set_param(vdev, peer, PEER_PARAM_AUTHORIZE, 1)
}

pub fn peer_set_param(vdev: u32, peer: Mac, param: u32, value: u32) -> Vec<u8> {
    let mut out = Writer::new(id::PEER_SET_PARAM);
    out.record(tag::PEER_SET_PARAM, |out| {
        out.word(vdev);
        out.mac(peer);
        out.words(&[param, value]);
    });
    out.finish()
}

/// A receive reorder queue of the data part, in the arena.
pub fn peer_reorder_queue_setup(
    vdev: u32,
    peer: Mac,
    tid: u8,
    queue: u32,
    window: Option<u16>,
) -> Vec<u8> {
    let mut out = Writer::new(id::PEER_REORDER_QUEUE_SETUP);
    out.record(tag::REORDER_QUEUE_SETUP, |out| {
        out.word(vdev);
        out.mac(peer);
        out.words(&[
            u32::from(tid),
            queue,
            0,
            u32::from(tid),
            u32::from(window.is_some()),
            u32::from(window.unwrap_or(0)),
        ]);
    });
    out.finish()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cipher {
    /// Removes a key.
    None,
    /// AES-CCM, for data.
    Ccmp,
    /// For protected management frames (IGTK).
    Cmac,
}

impl Cipher {
    fn code(self) -> u32 {
        match self {
            Cipher::None => 0,
            Cipher::Ccmp => 4,
            Cipher::Cmac => 7,
        }
    }
}

/// A key to install. The bytes are not shown and the caller wipes them.
#[derive(Clone, Copy)]
pub struct Key<'a> {
    pub vdev: u32,
    pub peer: Mac,
    pub index: u8,
    /// For one station, not the group.
    pub pairwise: bool,
    pub cipher: Cipher,
    pub data: &'a [u8],
    /// The receive counter the access point gave with a group key.
    pub counter: u64,
}

impl core::fmt::Debug for Key<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Key")
            .field("index", &self.index)
            .field("pairwise", &self.pairwise)
            .field("cipher", &self.cipher)
            .finish_non_exhaustive()
    }
}

pub fn install_key(key: Key) -> Vec<u8> {
    let data = key.data.get(..32).unwrap_or(key.data);
    let mut out = Writer::new(id::VDEV_INSTALL_KEY);
    out.record(tag::VDEV_INSTALL_KEY, |out| {
        out.word(key.vdev);
        out.mac(key.peer);
        out.words(&[
            u32::from(key.index),
            u32::from(!key.pairwise),
            key.cipher.code(),
            key.counter as u32,
            (key.counter >> 32) as u32,
        ]);
        // Global and transmit counters, the two WPI counters.
        out.words(&[0; 4]);
        out.words(&[0; 8]);
        out.words(&[data.len() as u32, 0, 0, 0, 0]);
    });
    out.record(ARRAY_BYTE, |out| out.bytes(data));
    out.finish()
}

/// Bytes of a management frame copied into the command itself.
pub const MGMT_INLINE: usize = 64;

/// Sends a management frame that is in the arena at `address`.
pub fn management_send(vdev: u32, id: u32, mhz: u16, address: u32, frame: &[u8]) -> Vec<u8> {
    let inline = frame.get(..MGMT_INLINE).unwrap_or(frame);
    let mut out = Writer::new(self::id::MGMT_TX_SEND);
    out.record(tag::MGMT_TX_SEND, |out| {
        out.words(&[
            vdev,
            id,
            u32::from(mhz),
            address,
            0,
            frame.len() as u32,
            inline.len() as u32,
            0, // no transmit parameters
        ]);
    });
    out.record(ARRAY_BYTE, |out| out.bytes(inline));
    out.finish()
}
