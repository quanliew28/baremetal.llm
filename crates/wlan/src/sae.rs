//! SAE, the password exchange of WPA3 (IEEE 802.11 12.4), group 19 (NIST
//! P-256) only. Both ways of finding the password element take the same time
//! whatever the password: hunting and pecking always makes all its rounds.

use alloc::vec::Vec;

use p256::elliptic_curve::array::Array;
use p256::elliptic_curve::consts::U48;
use p256::elliptic_curve::ops::Reduce;
use p256::elliptic_curve::point::{AffineCoordinates, DecompressPoint};
use p256::elliptic_curve::sec1::{FromSec1Point, ToSec1Point};
use p256::elliptic_curve::subtle::{Choice, ConditionallySelectable};
use p256::elliptic_curve::{Field, Group, PrimeField};
use p256::hash2curve::MapToCurve;
use p256::{AffinePoint, FieldBytes, NistP256, ProjectivePoint, Scalar, Sec1Point, U256};
use zeroize::{Zeroize, Zeroizing};

use crate::keys::{hmac_sha256, kdf_sha256, same};
use crate::Mac;

pub(crate) const GROUP: u16 = 19;
/// Rounds of hunting and pecking: 40, as the standard asks at least.
const ROUNDS: u8 = 40;
const PRIME: [u8; 32] = [
    0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
];
const ORDER: U256 =
    U256::from_be_hex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551");

/// Anything that makes the exchange stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaeError {
    /// The peer's numbers are not allowed.
    Invalid,
    /// Its check value is wrong: most often the password.
    Confirm,
    /// No password element was found, or no random number.
    Unlucky,
}

/// The password element: a point only those who know the password can find.
pub(crate) struct Pwe(ProjectivePoint);

/// Both addresses, the larger first.
fn addresses(a: Mac, b: Mac) -> [u8; 12] {
    let mut out = [0; 12];
    let (head, tail) = out.split_at_mut(6);
    head.copy_from_slice(&a.max(b).0);
    tail.copy_from_slice(&a.min(b).0);
    out
}

/// Whether `a` is a smaller number than `b`, in the same time for any two.
fn less(a: &[u8; 32], b: &[u8; 32]) -> Choice {
    let mut borrow = 0u16;
    for (x, y) in a.iter().zip(b).rev() {
        borrow = (u16::from(*x).wrapping_sub(u16::from(*y) + borrow) >> 8) & 1;
    }
    Choice::from(borrow as u8)
}

pub(crate) fn hunt_and_peck(own: Mac, peer: Mac, password: &[u8]) -> Result<Pwe, SaeError> {
    let key = addresses(own, peer);
    let mut found = Choice::from(0);
    let mut point = AffinePoint::IDENTITY;
    for counter in 1..=ROUNDS {
        let seed = hmac_sha256(&key, &[password, &[counter]]);
        let mut value = Zeroizing::new([0; 32]);
        kdf_sha256(&*seed, "SAE Hunting and Pecking", &PRIME, &mut *value);
        let below = less(&value, &PRIME);
        let odd = Choice::from(seed[31] & 1);
        let x = FieldBytes::from(*value);
        let candidate = AffinePoint::decompress(&x, odd);
        let good = below & candidate.is_some();
        let take = good & !found;
        point.conditional_assign(&candidate.unwrap_or(AffinePoint::IDENTITY), take);
        found |= good;
    }
    if !bool::from(found) {
        return Err(SaeError::Unlucky);
    }
    Ok(Pwe(point.into()))
}

/// The secret element of hash-to-element, the same for every access point of
/// a network: PT.
pub(crate) struct Pt(ProjectivePoint);

pub(crate) fn pt(ssid: &[u8], password: &[u8], identifier: &[u8]) -> Pt {
    type Element = <NistP256 as MapToCurve>::FieldElement;
    let seed = hmac_sha256(ssid, &[password, identifier]);
    let half = |label: &str| {
        // HKDF-Expand to 48 bytes, which is then reduced modulo the prime.
        let first = hmac_sha256(&*seed, &[label.as_bytes(), &[1]]);
        let second = hmac_sha256(&*seed, &[&*first, label.as_bytes(), &[2]]);
        let mut okm = Array::<u8, U48>::default();
        for (out, byte) in okm.iter_mut().zip(first.iter().chain(second.iter())) {
            *out = *byte;
        }
        let u = Element::reduce(&okm);
        okm.as_mut_slice().zeroize();
        NistP256::map_to_curve(u)
    };
    Pt(half("SAE Hash to Element u1 P1") + half("SAE Hash to Element u2 P2"))
}

impl Pt {
    pub fn pwe(&self, own: Mac, peer: Mac) -> Pwe {
        let hash = hmac_sha256(&[0; 32], &[&addresses(own, peer)]);
        // val = hash mod (r - 1) + 1. The hash is less than twice r - 1.
        let less_one = ORDER.wrapping_sub(&U256::ONE);
        let mut value = U256::from_be_slice(&*hash);
        let (reduced, borrow) =
            value.borrowing_sub(&less_one, p256::elliptic_curve::bigint::Limb::ZERO);
        let keep = Choice::from((borrow.0 & 1) as u8);
        value = U256::conditional_select(&reduced, &value, keep).wrapping_add(&U256::ONE);
        let bytes = p256::elliptic_curve::bigint::Encoding::to_be_bytes(&value);
        let scalar = Scalar::from_repr(bytes.into()).unwrap_or(Scalar::ONE);
        Pwe(self.0 * scalar)
    }
}

fn scalar_from(bytes: &[u8]) -> Option<Scalar> {
    let repr = FieldBytes::from(<[u8; 32]>::try_from(bytes).ok()?);
    Option::from(Scalar::from_repr(repr))
}

/// A random number from 2 to r - 1.
fn draw(random: &mut dyn FnMut(&mut [u8]) -> bool) -> Result<Scalar, SaeError> {
    // Out of range once in 2^32 tries.
    for _ in 0..8 {
        let mut bytes = Zeroizing::new([0; 32]);
        if !random(&mut *bytes) {
            break;
        }
        if let Some(s) = scalar_from(&*bytes) {
            if !bool::from(s.is_zero()) && s != Scalar::ONE {
                return Ok(s);
            }
        }
    }
    Err(SaeError::Unlucky)
}

fn element_bytes(point: &ProjectivePoint) -> [u8; 64] {
    let encoded = point.to_affine().to_sec1_point(false);
    let mut out = [0; 64];
    // The identity encodes as one byte; it is never sent.
    if let Some(xy) = encoded.as_bytes().get(1..65) {
        out.copy_from_slice(xy);
    }
    out
}

/// A point of the curve from x and y; never the identity.
fn element_from(xy: &[u8]) -> Option<ProjectivePoint> {
    let (x, y) = (xy.get(..32)?, xy.get(32..64)?);
    let encoded = Sec1Point::from_affine_coordinates(
        &FieldBytes::from(<[u8; 32]>::try_from(x).ok()?),
        &FieldBytes::from(<[u8; 32]>::try_from(y).ok()?),
        false,
    );
    let point: Option<AffinePoint> = AffinePoint::from_sec1_point(&encoded).into();
    Some(point?.into())
}

/// What both sides hold after the commit messages.
pub(crate) struct Keys {
    kck: Zeroizing<[u8; 32]>,
    pub pmk: Zeroizing<[u8; 32]>,
    pub pmkid: [u8; 16],
    peer_scalar: [u8; 32],
    peer_element: [u8; 64],
}

/// Our side of one exchange.
pub(crate) struct Sae {
    pwe: Pwe,
    rand: Scalar,
    pub scalar: [u8; 32],
    pub element: [u8; 64],
}

impl Drop for Sae {
    fn drop(&mut self) {
        self.rand.zeroize();
        self.pwe.0.zeroize();
    }
}

impl Sae {
    pub fn new(pwe: Pwe, random: &mut dyn FnMut(&mut [u8]) -> bool) -> Result<Sae, SaeError> {
        for _ in 0..4 {
            let rand = draw(random)?;
            let mask = draw(random)?;
            if let Some(sae) = Sae::with(Pwe(pwe.0), rand, mask) {
                return Ok(sae);
            }
        }
        Err(SaeError::Unlucky)
    }

    fn with(pwe: Pwe, rand: Scalar, mask: Scalar) -> Option<Sae> {
        let sum = rand + mask;
        if bool::from(sum.is_zero()) || sum == Scalar::ONE {
            return None;
        }
        Some(Sae {
            element: element_bytes(&-(pwe.0 * mask)),
            scalar: sum.to_repr().into(),
            pwe,
            rand,
        })
    }

    /// The group, the scalar and the element, as a commit message carries
    /// them. A token goes between group and scalar with hunting and pecking.
    pub fn commit(&self, token: &[u8]) -> Vec<u8> {
        let mut out = GROUP.to_le_bytes().to_vec();
        out.extend(token);
        out.extend(self.scalar);
        out.extend(self.element);
        out
    }

    /// The peer's scalar and element. `rejected` is the salt of
    /// hash-to-element: empty, since only one group is offered.
    pub fn process(&self, scalar: &[u8], element: &[u8]) -> Result<Keys, SaeError> {
        let peer = scalar_from(scalar).ok_or(SaeError::Invalid)?;
        if bool::from(peer.is_zero()) || peer == Scalar::ONE {
            return Err(SaeError::Invalid);
        }
        let point = element_from(element).ok_or(SaeError::Invalid)?;
        // Our own message sent back to us.
        if same(scalar, &self.scalar) && same(element, &self.element) {
            return Err(SaeError::Invalid);
        }
        let shared = (self.pwe.0 * peer + point) * self.rand;
        if bool::from(shared.is_identity()) {
            return Err(SaeError::Invalid);
        }
        let k = Zeroizing::new(<[u8; 32]>::from(shared.to_affine().x()));
        let seed = hmac_sha256(&[0; 32], &[&*k]);
        let own = scalar_from(&self.scalar).ok_or(SaeError::Invalid)?;
        let context: [u8; 32] = (own + peer).to_repr().into();
        let mut both = Zeroizing::new([0; 64]);
        kdf_sha256(&*seed, "SAE KCK and PMK", &context, &mut *both);
        let mut keys = Keys {
            kck: Zeroizing::new([0; 32]),
            pmk: Zeroizing::new([0; 32]),
            pmkid: [0; 16],
            peer_scalar: [0; 32],
            peer_element: [0; 64],
        };
        let (kck, pmk) = both.split_at(32);
        keys.kck.copy_from_slice(kck);
        keys.pmk.copy_from_slice(pmk);
        keys.pmkid
            .copy_from_slice(context.get(..16).unwrap_or(&[0; 16]));
        keys.peer_scalar.copy_from_slice(scalar);
        keys.peer_element.copy_from_slice(element);
        Ok(keys)
    }

    fn check(
        keys: &Keys,
        counter: &[u8],
        first: (&[u8], &[u8]),
        second: (&[u8], &[u8]),
    ) -> Zeroizing<[u8; 32]> {
        hmac_sha256(&*keys.kck, &[counter, first.0, first.1, second.0, second.1])
    }

    /// The body of our confirm message.
    pub fn confirm(&self, keys: &Keys, send_confirm: u16) -> Vec<u8> {
        let counter = send_confirm.to_le_bytes();
        let value = Sae::check(
            keys,
            &counter,
            (&self.scalar, &self.element),
            (&keys.peer_scalar, &keys.peer_element),
        );
        let mut out = counter.to_vec();
        out.extend(*value);
        out
    }

    pub fn check_confirm(&self, keys: &Keys, body: &[u8]) -> Result<(), SaeError> {
        let (counter, value) = body.split_at_checked(2).ok_or(SaeError::Invalid)?;
        let value = value.get(..32).ok_or(SaeError::Invalid)?;
        let want = Sae::check(
            keys,
            counter,
            (&keys.peer_scalar, &keys.peer_element),
            (&self.scalar, &self.element),
        );
        same(value, &*want).then_some(()).ok_or(SaeError::Confirm)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod vectors;
