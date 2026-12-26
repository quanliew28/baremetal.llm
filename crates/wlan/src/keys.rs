//! Key derivation, message checks and key wrapping (IEEE 802.11 clause 12),
//! all from the RustCrypto crates.

use alloc::vec;
use alloc::vec::Vec;

use aes::Aes128;
use cmac::Cmac;
use hmac::{Hmac, Mac as _};
use sha1::Sha1;
use sha2::Sha256;
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use crate::rsn::Akm;
use crate::Mac;

/// A 128-bit key as the chip takes it. Wiped when dropped.
#[derive(Clone, PartialEq, Eq)]
pub struct Key([u8; 16]);

impl Key {
    pub(crate) fn new(bytes: &[u8]) -> Option<Key> {
        bytes.try_into().ok().map(Key)
    }

    pub fn bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

impl Drop for Key {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl core::fmt::Debug for Key {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Key(..)")
    }
}

pub(crate) fn hmac_sha1(key: &[u8], parts: &[&[u8]]) -> Zeroizing<[u8; 20]> {
    // HMAC takes keys of any length.
    let mut out = Zeroizing::new([0; 20]);
    if let Ok(mut mac) = Hmac::<Sha1>::new_from_slice(key) {
        parts.iter().for_each(|p| mac.update(p));
        out.copy_from_slice(&mac.finalize().into_bytes());
    }
    out
}

pub(crate) fn hmac_sha256(key: &[u8], parts: &[&[u8]]) -> Zeroizing<[u8; 32]> {
    let mut out = Zeroizing::new([0; 32]);
    if let Ok(mut mac) = Hmac::<Sha256>::new_from_slice(key) {
        parts.iter().for_each(|p| mac.update(p));
        out.copy_from_slice(&mac.finalize().into_bytes());
    }
    out
}

/// PRF of 12.7.1.2, with HMAC-SHA1.
pub(crate) fn prf_sha1(key: &[u8], label: &str, context: &[u8], out: &mut [u8]) {
    for (i, chunk) in out.chunks_mut(20).enumerate() {
        let block = hmac_sha1(key, &[label.as_bytes(), &[0], context, &[i as u8]]);
        chunk.copy_from_slice(block.get(..chunk.len()).unwrap_or_default());
    }
}

/// KDF of 12.7.1.6.2, with HMAC-SHA256.
pub(crate) fn kdf_sha256(key: &[u8], label: &str, context: &[u8], out: &mut [u8]) {
    let bits = (out.len() as u16).wrapping_mul(8).to_le_bytes();
    for (i, chunk) in out.chunks_mut(32).enumerate() {
        let n = (i as u16 + 1).to_le_bytes();
        let block = hmac_sha256(key, &[&n, label.as_bytes(), context, &bits]);
        chunk.copy_from_slice(block.get(..chunk.len()).unwrap_or_default());
    }
}

/// PSK of a passphrase (J.4): PBKDF2-HMAC-SHA1, 4096 rounds.
pub(crate) fn pmk_of(passphrase: &[u8], ssid: &[u8]) -> Zeroizing<[u8; 32]> {
    let mut out = Zeroizing::new([0; 32]);
    pbkdf2::pbkdf2_hmac::<Sha1>(passphrase, ssid, 4096, &mut *out);
    out
}

/// The pairwise key, cut in three.
pub(crate) struct Ptk {
    pub kck: Key,
    pub kek: Key,
    pub tk: Key,
}

pub(crate) fn ptk(
    akm: Akm,
    pmk: &[u8; 32],
    ap: Mac,
    own: Mac,
    anonce: &[u8; 32],
    snonce: &[u8; 32],
) -> Ptk {
    let mut context = [0; 76];
    let parts: [&[u8]; 4] = [
        &ap.min(own).0,
        &ap.max(own).0,
        anonce.min(snonce),
        anonce.max(snonce),
    ];
    let mut at = context.iter_mut();
    for byte in parts.into_iter().flatten() {
        if let Some(slot) = at.next() {
            *slot = *byte;
        }
    }
    let mut out = Zeroizing::new([0; 48]);
    let label = "Pairwise key expansion";
    match akm {
        Akm::Psk => prf_sha1(pmk, label, &context, &mut *out),
        Akm::PskSha256 | Akm::Sae => kdf_sha256(pmk, label, &context, &mut *out),
    }
    let cut = |from: usize| {
        let mut key = [0; 16];
        key.copy_from_slice(out.get(from..from + 16).unwrap_or(&[0; 16]));
        Key(key)
    };
    Ptk {
        kck: cut(0),
        kek: cut(16),
        tk: cut(32),
    }
}

pub(crate) fn cmac(key: &Key, parts: &[&[u8]]) -> [u8; 16] {
    let mut out = [0; 16];
    if let Ok(mut mac) = <Cmac<Aes128> as cmac::Mac>::new_from_slice(&key.0) {
        parts.iter().for_each(|p| cmac::Mac::update(&mut mac, p));
        out.copy_from_slice(&cmac::Mac::finalize(mac).into_bytes());
    }
    out
}

/// The MIC of an EAPOL-Key frame whose MIC field is zero.
pub(crate) fn eapol_mic(akm: Akm, kck: &Key, frame: &[u8]) -> [u8; 16] {
    match akm {
        Akm::Psk => {
            let mut out = [0; 16];
            let full = hmac_sha1(&kck.0, &[frame]);
            out.copy_from_slice(full.get(..16).unwrap_or(&[0; 16]));
            out
        }
        Akm::PskSha256 | Akm::Sae => cmac(kck, &[frame]),
    }
}

pub(crate) fn same(a: &[u8], b: &[u8]) -> bool {
    a.ct_eq(b).into()
}

/// AES key unwrap (RFC 3394). `None` if the check value is wrong.
pub(crate) fn unwrap(kek: &Key, wrapped: &[u8]) -> Option<Zeroizing<Vec<u8>>> {
    if wrapped.len() < 24 || !wrapped.len().is_multiple_of(8) {
        return None;
    }
    let mut out = Zeroizing::new(vec![0; wrapped.len() - 8]);
    let kek = aes_kw::KekAes128::from(kek.0);
    kek.unwrap(wrapped, &mut out).ok()?;
    Some(out)
}

/// Only the test access point wraps.
#[cfg(any(test, feature = "sim"))]
pub(crate) fn wrap(kek: &Key, plain: &[u8]) -> Vec<u8> {
    let mut out = vec![0; plain.len() + 8];
    aes_kw::KekAes128::from(kek.0)
        .wrap(plain, &mut out)
        .unwrap();
    out
}

#[cfg(test)]
mod tests;
