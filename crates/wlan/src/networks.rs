//! The networks heard: bounded, one entry to an address.

use alloc::vec::Vec;

use crate::channel;
use crate::elements::{self, id};
use crate::rsn::{self, Security};
use crate::Mac;

pub const MOST_NETWORKS: usize = 64;
/// The longest set of elements kept from one beacon.
const MOST_IES: usize = 1024;
/// An entry not heard for this long gives way first.
const STALE_MS: u64 = 30_000;
/// How much weaker a 5 GHz network may be and still be chosen.
const FIVE_GHZ_BONUS_DB: i16 = 15;

/// A network's name: up to 32 bytes of anything. Never shown by `Debug`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Ssid {
    len: u8,
    bytes: [u8; 32],
}

impl Ssid {
    pub fn new(name: &[u8]) -> Option<Ssid> {
        let mut bytes = [0; 32];
        bytes.get_mut(..name.len())?.copy_from_slice(name);
        Some(Ssid {
            len: name.len() as u8,
            bytes,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.bytes.get(..self.len.into()).unwrap_or_default()
    }

    /// Sent as nothing, or as zeros.
    pub fn is_hidden(&self) -> bool {
        self.as_bytes().iter().all(|b| *b == 0)
    }
}

impl core::fmt::Debug for Ssid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Ssid({} bytes)", self.len)
    }
}

#[derive(Clone)]
pub struct Network {
    pub bssid: Mac,
    pub ssid: Ssid,
    pub hidden: bool,
    pub security: Security,
    pub mhz: u16,
    pub dbm: i8,
    pub heard_ms: u64,
    pub(crate) interval: u16,
    pub(crate) capability: u16,
    /// From the beacon or the probe response last heard.
    pub(crate) ies: Vec<u8>,
}

impl core::fmt::Debug for Network {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Network({:?} {:?} {} MHz {} dBm)",
            self.bssid, self.security, self.mhz, self.dbm
        )
    }
}

impl Network {
    fn score(&self) -> i16 {
        i16::from(self.dbm)
            + if self.mhz > 4000 {
                FIVE_GHZ_BONUS_DB
            } else {
                0
            }
    }
}

#[derive(Debug, Default)]
pub struct Networks {
    list: Vec<Network>,
}

impl Networks {
    pub fn iter(&self) -> impl Iterator<Item = &Network> {
        self.list.iter()
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn clear(&mut self) {
        self.list.clear();
    }

    #[cfg(test)]
    pub(crate) fn get(&self, bssid: Mac) -> Option<&Network> {
        self.list.iter().find(|n| n.bssid == bssid)
    }

    /// The best network of this name, leaving out those in `avoid`.
    pub(crate) fn best(
        &self,
        ssid: &Ssid,
        since_ms: u64,
        mut wanted: impl FnMut(&Network) -> bool,
    ) -> Option<&Network> {
        self.list
            .iter()
            .filter(|n| n.ssid == *ssid && n.heard_ms >= since_ms && wanted(n))
            .max_by_key(|n| n.score())
    }

    /// Takes in one beacon or probe response heard on `mhz`. `sought` is the
    /// name of the hidden network asked for, which a probe response gives.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn heard(
        &mut self,
        bssid: Mac,
        interval: u16,
        capability: u16,
        ies: &[u8],
        mhz: u16,
        dbm: i8,
        now_ms: u64,
    ) {
        // Only access points of an infrastructure network, not group addresses.
        if capability & 1 == 0 || bssid.0[0] & 1 != 0 || ies.len() > MOST_IES {
            return;
        }
        if !elements::well_formed(ies) {
            return;
        }
        let Some(ssid) = elements::find(ies, id::SSID).and_then(Ssid::new) else {
            return;
        };
        // A neighbouring channel leaks in; the element says the true one.
        let said = elements::find(ies, id::DS_CHANNEL)
            .and_then(|b| b.first().copied())
            .or_else(|| elements::find(ies, id::HT_OPERATION).and_then(|b| b.first().copied()));
        let mhz = said
            .and_then(|n| channel::mhz_of(n, mhz > 4000))
            .unwrap_or(mhz);
        let mut entry = Network {
            bssid,
            ssid,
            hidden: ssid.is_hidden(),
            security: rsn::security(capability & 0x10 != 0, ies),
            mhz,
            dbm,
            heard_ms: now_ms,
            interval,
            capability,
            ies: ies.to_vec(),
        };
        if let Some(old) = self.list.iter_mut().find(|n| n.bssid == bssid) {
            // A hidden network's beacon must not wipe the name a probe gave.
            if entry.hidden && !old.ssid.is_hidden() {
                entry.ssid = old.ssid;
                entry.hidden = true;
            } else {
                entry.hidden |= old.hidden;
            }
            *old = entry;
            return;
        }
        if self.list.len() < MOST_NETWORKS {
            self.list.push(entry);
            return;
        }
        let worst = self.list.iter_mut().min_by_key(|n| {
            let fresh = now_ms.saturating_sub(n.heard_ms) < STALE_MS;
            (fresh, n.score(), n.heard_ms)
        });
        if let Some(worst) = worst {
            let stale = now_ms.saturating_sub(worst.heard_ms) >= STALE_MS;
            if stale || entry.score() > worst.score() {
                *worst = entry;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ies(name: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        elements::put(&mut out, id::SSID, name);
        out
    }

    fn mac(i: u16) -> Mac {
        let [a, b] = i.to_be_bytes();
        Mac([2, 0, 0, 0, a, b])
    }

    #[test]
    fn the_list_is_bounded_and_keeps_the_strong_and_new() {
        let mut list = Networks::default();
        for i in 0..200 {
            list.heard(mac(i), 100, 1, &ies(b"a"), 2412, -80, 0);
        }
        assert_eq!(list.len(), MOST_NETWORKS);
        list.heard(mac(1000), 100, 1, &ies(b"a"), 2412, -40, 1);
        assert!(list.get(mac(1000)).is_some());
        list.heard(mac(1001), 100, 1, &ies(b"a"), 2412, -95, 2);
        assert!(list.get(mac(1001)).is_none());
        list.heard(mac(1002), 100, 1, &ies(b"a"), 2412, -95, STALE_MS + 5);
        assert!(list.get(mac(1002)).is_some());
        assert_eq!(list.len(), MOST_NETWORKS);
    }

    #[test]
    fn five_ghz_wins_by_fifteen_db_and_not_more() {
        let mut list = Networks::default();
        let name = Ssid::new(b"a").unwrap();
        list.heard(mac(1), 100, 1, &ies(b"a"), 2412, -50, 0);
        list.heard(mac(2), 100, 1, &ies(b"a"), 5180, -64, 0);
        assert_eq!(list.best(&name, 0, |_| true).unwrap().bssid, mac(2));
        list.heard(mac(2), 100, 1, &ies(b"a"), 5180, -66, 0);
        assert_eq!(list.best(&name, 0, |_| true).unwrap().bssid, mac(1));
    }

    #[test]
    fn hidden_names_and_odd_bytes() {
        let mut list = Networks::default();
        list.heard(mac(1), 100, 1, &ies(&[0, 0, 0]), 2412, -50, 0);
        assert!(list.get(mac(1)).unwrap().hidden);
        list.heard(mac(1), 100, 1, &ies(&[0xff, 0, 7]), 2412, -50, 1);
        list.heard(mac(1), 100, 1, &ies(&[]), 2412, -50, 2);
        let n = list.get(mac(1)).unwrap();
        assert_eq!((n.hidden, n.ssid.as_bytes()), (true, &[0xff, 0, 7][..]));
        list.heard(mac(2), 100, 1, &ies(&[1; 33]), 2412, -50, 0);
        list.heard(mac(3), 100, 1, &[0, 9, 1], 2412, -50, 0);
        assert_eq!(list.len(), 1);
    }
}
