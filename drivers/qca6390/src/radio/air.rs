//! What passes between the station's frames and the chip's: protected
//! management frames, and what an association answer says the chip is to know.

use alloc::vec::Vec;

use wlan::elements::{self, id};
use wlan::Mac;

use crate::wmi::{PeerAssoc, Phy};

const HEADER: usize = 24;
const CCMP_HEADER: usize = 8;
const MIC: usize = 8;
const PROTECTED: u8 = 0x40;
/// The header carries HT control.
const ORDER: u8 = 0x80;
/// Key id 0, with the extended number.
const EXT_IV: u8 = 0x20;

/// A management frame the chip is to encrypt with the pairwise key, number
/// `pn`: the protected bit, the CCMP header and room for the check (ath11k
/// leaves the encryption itself to the firmware).
pub(super) fn seal(frame: &[u8], pn: u64) -> Option<Vec<u8>> {
    let (header, body) = frame.split_at_checked(HEADER)?;
    let mut out = Vec::with_capacity(frame.len() + CCMP_HEADER + MIC);
    out.extend_from_slice(header);
    *out.get_mut(1)? |= PROTECTED;
    let [a, b, c, d, e, f, ..] = pn.to_le_bytes();
    out.extend([a, b, 0, EXT_IV, c, d, e, f]);
    out.extend_from_slice(body);
    out.resize(out.len() + MIC, 0);
    Some(out)
}

/// What a frame heard is for the station.
pub(super) enum Heard<'a> {
    Clear(&'a [u8]),
    /// Decrypted by the chip and our own: what encryption added is taken off,
    /// with its packet number.
    Decrypted(Vec<u8>, u64),
    /// Protected, and not for us to read.
    Dropped,
}

/// Sorts out a management frame from the chip. The chip reports only those
/// whose decryption and check held (`wmi::event`); it decrypts no group
/// frames, and leaves the CCMP header and the check in place.
pub(super) fn heard(frame: &[u8], own: Mac) -> Heard<'_> {
    let Some(&flags) = frame.get(1) else {
        return Heard::Dropped;
    };
    if flags & PROTECTED == 0 {
        return Heard::Clear(frame);
    }
    let start = if flags & ORDER != 0 {
        HEADER + 4
    } else {
        HEADER
    };
    let to_us = frame.get(4..10) == Some(&own.0[..]);
    let ccmp = frame.get(start..start + CCMP_HEADER);
    let body = frame
        .len()
        .checked_sub(MIC)
        .and_then(|end| frame.get(start + CCMP_HEADER..end));
    let (true, Some(ccmp), Some(body)) = (to_us, ccmp, body) else {
        return Heard::Dropped;
    };
    let &[a, b, _, flag, c, d, e, f] = ccmp else {
        return Heard::Dropped;
    };
    if flag & EXT_IV == 0 {
        return Heard::Dropped;
    }
    let pn = u64::from_le_bytes([a, b, c, d, e, f, 0, 0]);
    let mut out = Vec::with_capacity(start + body.len());
    out.extend_from_slice(frame.get(..start).unwrap_or_default());
    if let Some(flags) = out.get_mut(1) {
        *flags &= !PROTECTED;
    }
    out.extend_from_slice(body);
    Heard::Decrypted(out, pn)
}

/// Rates above this are not rates (the values that name a BSS membership).
const HIGHEST_RATE: u8 = 108;
/// Indexes of the two streams the chip has.
const HT_MCS: usize = 16;

/// What `WMI_PEER_ASSOC` needs from the access point's answer. 20 MHz: HT
/// only, no VHT.
#[allow(clippy::too_many_arguments)]
pub(super) fn peer_assoc(
    vdev: u32,
    bssid: Mac,
    aid: u16,
    capability: u16,
    ies: &[u8],
    mhz: u16,
    secured: bool,
    pmf: bool,
) -> PeerAssoc {
    let rates = [id::RATES, id::EXTENDED_RATES]
        .into_iter()
        .filter_map(|id| elements::find(ies, id))
        .flatten()
        .map(|&r| r & 0x7f)
        .filter(|&r| r != 0 && r <= HIGHEST_RATE)
        // The CCK rates are marked.
        .map(|r| match r {
            2 | 4 | 11 | 22 => r | 0x80,
            _ => r,
        })
        .take(12)
        .collect();
    let ht = elements::find(ies, id::HT_CAPABILITIES).filter(|b| b.len() >= 13);
    let ht_capability = ht
        .and_then(|b| b.get(..2))
        .and_then(|b| b.try_into().ok())
        .map_or(0, u16::from_le_bytes);
    let ht_ampdu = ht.and_then(|b| b.get(2)).copied().unwrap_or(0);
    let ht_mcs: Vec<u8> = ht
        .and_then(|b| b.get(3..13))
        .map(|bits| {
            (0..HT_MCS)
                .filter(|&n| bits.get(n / 8).is_some_and(|b| b & (1 << (n % 8)) != 0))
                .map(|n| n as u8)
                .collect()
        })
        .unwrap_or_default();
    let phy = if ht_mcs.is_empty() {
        Phy::Legacy
    } else {
        Phy::Ht
    };
    PeerAssoc {
        vdev,
        peer: bssid,
        aid,
        capability,
        listen_interval: 1,
        channel_mhz: mhz,
        phy,
        qos: phy == Phy::Ht || elements::find_vendor(ies, elements::WMM).is_some(),
        handshake: secured,
        pmf,
        legacy_rates: rates,
        ht_capability,
        ht_ampdu,
        ht_mcs,
        vht: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OWN: Mac = Mac([2, 0, 0, 0, 0, 1]);

    fn frame() -> Vec<u8> {
        let mut f = alloc::vec![0xc0, 0, 0, 0];
        f.extend(OWN.0);
        f.extend([2; 12]);
        f.extend([0, 0, 3, 0]);
        f
    }

    #[test]
    fn sealed_and_opened() {
        let clear = frame();
        let sealed = seal(&clear, 0x0605_0403_0201).unwrap();
        assert_eq!(sealed.len(), clear.len() + 16);
        assert_eq!(sealed[1], PROTECTED);
        assert_eq!(sealed[24..32], [1, 2, 0, 0x20, 3, 4, 5, 6]);
        // To somebody else: the chip did not decrypt it for us.
        let mut theirs = sealed.clone();
        theirs[4] = 0xff;
        assert!(matches!(heard(&theirs, OWN), Heard::Dropped));
        match heard(&sealed, OWN) {
            Heard::Decrypted(out, pn) => assert_eq!((out, pn), (clear.clone(), 0x0605_0403_0201)),
            _ => panic!(),
        }
        for len in 0..sealed.len() {
            let _ = heard(&sealed[..len], OWN);
        }
        assert!(matches!(heard(&clear, OWN), Heard::Clear(_)));
        assert!(seal(&clear[..10], 1).is_none());
    }

    #[test]
    fn what_an_answer_says() {
        let mut ies = Vec::new();
        for (id, body) in [
            (id::RATES, &[0x82u8, 0x84, 0x8b, 0x96, 0x24, 0xff][..]),
            (id::EXTENDED_RATES, &[0x30, 0x6c]),
        ] {
            ies.push(id);
            ies.push(body.len() as u8);
            ies.extend(body);
        }
        let mut ht = [0u8; 26];
        ht[..5].copy_from_slice(&[0xef, 0x19, 0x17, 0xff, 0x01]);
        ies.extend([id::HT_CAPABILITIES, 26]);
        ies.extend(ht);
        let a = peer_assoc(0, OWN, 3, 0x431, &ies, 5180, true, false);
        assert_eq!(a.legacy_rates, [0x82, 0x84, 0x8b, 0x96, 0x24, 0x30, 0x6c]);
        assert_eq!((a.ht_capability, a.ht_ampdu), (0x19ef, 0x17));
        assert_eq!(a.ht_mcs, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(a.phy == Phy::Ht && a.qos && a.handshake && a.vht.is_none());
        // Nothing but the basics: and a cut element is not read.
        let a = peer_assoc(0, OWN, 3, 0, &[1, 1, 0x8c, 45, 2, 1, 1], 2412, false, false);
        assert!(a.phy == Phy::Legacy && !a.qos && !a.handshake && a.ht_mcs.is_empty());
    }
}
