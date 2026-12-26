//! The RSN element (9.4.2.24): what a network asks of those who join.

use alloc::vec::Vec;

use crate::elements::{self, id};
use crate::wire::Reader;

const OUI: [u8; 3] = [0x00, 0x0f, 0xac];
pub(crate) const CIPHER_CCMP: u8 = 4;
pub(crate) const CIPHER_BIP_CMAC: u8 = 6;

/// The ways of agreeing on a key that are known here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Akm {
    Psk,
    PskSha256,
    Sae,
}

impl Akm {
    pub(crate) fn selector(self) -> u8 {
        match self {
            Akm::Psk => 2,
            Akm::PskSha256 => 6,
            Akm::Sae => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rsn {
    pub group_ccmp: bool,
    pub pairwise_ccmp: bool,
    pub psk: bool,
    pub psk_sha256: bool,
    pub sae: bool,
    pub enterprise: bool,
    pub mfp_capable: bool,
    pub mfp_required: bool,
    pub group_mgmt_bip: bool,
}

fn suite(reader: &mut Reader<'_>) -> Option<Option<u8>> {
    let [a, b, c, kind] = reader.array::<4>()?;
    Some(([a, b, c] == OUI).then_some(kind))
}

/// The body of an RSN element. Fields after the version may be left out from
/// the end, then the standard's defaults hold.
pub(crate) fn parse(body: &[u8]) -> Option<Rsn> {
    let mut r = Reader::new(body);
    if r.le16()? != 1 {
        return None;
    }
    let mut rsn = Rsn {
        group_ccmp: true,
        pairwise_ccmp: true,
        enterprise: true,
        group_mgmt_bip: true,
        ..Rsn::default()
    };
    if r.is_empty() {
        return Some(rsn);
    }
    rsn.group_ccmp = suite(&mut r)? == Some(CIPHER_CCMP);
    if r.is_empty() {
        return Some(rsn);
    }
    rsn.pairwise_ccmp = false;
    for _ in 0..r.le16()? {
        rsn.pairwise_ccmp |= suite(&mut r)? == Some(CIPHER_CCMP);
    }
    if r.is_empty() {
        return Some(rsn);
    }
    rsn.enterprise = false;
    for _ in 0..r.le16()? {
        match suite(&mut r)? {
            Some(2) => rsn.psk = true,
            Some(6) => rsn.psk_sha256 = true,
            Some(8) => rsn.sae = true,
            Some(1 | 3 | 5 | 11..=17) => rsn.enterprise = true,
            _ => {}
        }
    }
    if r.is_empty() {
        return Some(rsn);
    }
    let caps = r.le16()?;
    rsn.mfp_required = caps & 0x40 != 0;
    rsn.mfp_capable = caps & 0x80 != 0;
    if r.is_empty() {
        return Some(rsn);
    }
    for _ in 0..r.le16()? {
        r.take(16)?;
    }
    if r.is_empty() {
        return Some(rsn);
    }
    rsn.group_mgmt_bip = suite(&mut r)? == Some(CIPHER_BIP_CMAC);
    Some(rsn)
}

/// How a network is protected, as a person would be told.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Security {
    Open,
    Wpa2,
    Wpa3,
    /// Both WPA2 and WPA3 with the same password.
    Wpa2Wpa3,
    /// A user name is asked for: not supported.
    Enterprise,
    /// WEP, TKIP or the first WPA: refused.
    Weak,
    Unsupported,
}

pub(crate) fn security(privacy: bool, ies: &[u8]) -> Security {
    let Some(body) = elements::find(ies, id::RSN) else {
        return match privacy || elements::find_vendor(ies, elements::WPA1).is_some() {
            true => Security::Weak,
            false => Security::Open,
        };
    };
    let Some(rsn) = parse(body) else {
        return Security::Unsupported;
    };
    if !rsn.group_ccmp || !rsn.pairwise_ccmp {
        return Security::Weak;
    }
    // Management frame protection with a cipher we do not have.
    let bip = rsn.group_mgmt_bip;
    let wpa3 = rsn.sae && rsn.mfp_capable && bip;
    let wpa2 = (rsn.psk || rsn.psk_sha256) && (bip || !rsn.mfp_required);
    match (wpa2, wpa3) {
        (true, true) => Security::Wpa2Wpa3,
        (true, false) => Security::Wpa2,
        (false, true) => Security::Wpa3,
        _ if rsn.enterprise => Security::Enterprise,
        _ => Security::Unsupported,
    }
}

/// Our own RSN element, as sent in the association request and message 2.
pub(crate) fn element(akm: Akm, pmf: bool, pmf_required: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend(1u16.to_le_bytes());
    for count in [None, Some(1u16), Some(1)].into_iter().enumerate() {
        let (i, count) = count;
        if let Some(n) = count {
            body.extend(n.to_le_bytes());
        }
        body.extend(OUI);
        body.push(if i == 2 { akm.selector() } else { CIPHER_CCMP });
    }
    let caps: u16 = if pmf { 0x80 } else { 0 } | if pmf_required { 0x40 } else { 0 };
    body.extend(caps.to_le_bytes());
    if pmf {
        body.extend(0u16.to_le_bytes());
        body.extend(OUI);
        body.push(CIPHER_BIP_CMAC);
    }
    let mut out = Vec::new();
    elements::put(&mut out, id::RSN, &body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_we_send_is_read_back() {
        let ie = element(Akm::Sae, true, true);
        let rsn = parse(&ie[2..]).unwrap();
        assert!(rsn.sae && rsn.mfp_capable && rsn.mfp_required && !rsn.psk);
        assert_eq!(security(true, &ie), Security::Wpa3);
        assert_eq!(
            security(true, &element(Akm::Psk, false, false)),
            Security::Wpa2
        );
    }

    #[test]
    fn weak_and_enterprise_are_named() {
        assert_eq!(security(true, &[]), Security::Weak);
        assert_eq!(security(false, &[]), Security::Open);
        let mut tkip = element(Akm::Psk, false, false);
        tkip[7] = 2;
        assert_eq!(security(true, &tkip), Security::Weak);
        let mut eap = element(Akm::Psk, false, false);
        let at = 2 + 2 + 4 + 6 + 2 + 3;
        eap[at] = 1;
        assert_eq!(security(true, &eap), Security::Enterprise);
        assert_eq!(security(true, &[48, 1, 1]), Security::Unsupported);
    }

    #[test]
    fn every_cut_of_the_element_is_answered() {
        let ie = element(Akm::Sae, true, true);
        for n in 0..ie.len() - 2 {
            let _ = parse(&ie[2..2 + n]);
        }
    }
}
