use super::vectors as v;
use super::*;
use crate::testutil::{bytes, hex, random};

const A: Mac = Mac([0x4d, 0x3f, 0x2f, 0xff, 0xe3, 0x87]);
const B: Mac = Mac([0xa5, 0xd8, 0xaa, 0x95, 0x8e, 0x3c]);

#[test]
fn hunting_and_pecking_annex_j10() {
    let pwe = hunt_and_peck(A, B, b"mekmitasdigoat").unwrap();
    let rand = scalar_from(&bytes(v::LOCAL_RAND)).unwrap();
    let mask = scalar_from(&bytes(v::LOCAL_MASK)).unwrap();
    let sae = Sae::with(pwe, rand, mask).unwrap();
    assert_eq!(sae.commit(&[]), bytes(v::LOCAL_COMMIT));
    let peer = bytes(v::PEER_COMMIT);
    let keys = sae.process(&peer[2..34], &peer[34..98]).unwrap();
    assert_eq!(*keys.kck, *hex(v::KCK));
    assert_eq!(*keys.pmk, *hex(v::PMK));
    assert_eq!(keys.pmkid, *hex(v::PMKID));
}

#[test]
fn hash_to_element_annex_j10() {
    let own = Mac([0x00, 0x09, 0x5b, 0x66, 0xec, 0x1e]);
    let peer = Mac([0x00, 0x0b, 0x6b, 0xd9, 0x02, 0x46]);
    let pwe = pt(b"byteme", b"mekmitasdigoat", b"psk4internet").pwe(own, peer);
    let want = [bytes(v::PWE_19_X), bytes(v::PWE_19_Y)].concat();
    assert_eq!(element_bytes(&pwe.0).to_vec(), want);
}

#[test]
fn two_sides_agree_and_a_wrong_password_does_not() {
    let mut r = random(7);
    fn side(password: &[u8], own: Mac, peer: Mac, r: &mut dyn FnMut(&mut [u8]) -> bool) -> Sae {
        Sae::new(hunt_and_peck(own, peer, password).unwrap(), r).unwrap()
    }
    for (other, ok) in [(&b"password1"[..], true), (b"password2", false)] {
        let a = side(b"password1", A, B, &mut r);
        let b = side(other, B, A, &mut r);
        let ka = a.process(&b.scalar, &b.element).unwrap();
        let kb = b.process(&a.scalar, &a.element).unwrap();
        assert_eq!(a.check_confirm(&ka, &b.confirm(&kb, 1)).is_ok(), ok);
        assert_eq!(*ka.pmk == *kb.pmk, ok);
    }
}

#[test]
fn what_is_not_allowed_is_refused() {
    let mut r = random(9);
    let a = Sae::new(hunt_and_peck(A, B, b"password1").unwrap(), &mut r).unwrap();
    let good = Sae::new(hunt_and_peck(B, A, b"password1").unwrap(), &mut r).unwrap();
    let refused = |s: &[u8], e: &[u8]| matches!(a.process(s, e), Err(SaeError::Invalid));
    assert!(refused(&a.scalar, &a.element), "reflection");
    assert!(refused(&[0; 32], &good.element));
    assert!(refused(&[0xff; 32], &good.element));
    let mut one = [0; 32];
    one[31] = 1;
    assert!(refused(&one, &good.element));
    let mut off = good.element;
    off[63] ^= 1;
    assert!(refused(&good.scalar, &off));
    assert!(refused(&good.scalar, &[0; 64]));
    assert!(refused(&good.scalar[..31], &good.element));
    assert!(refused(&good.scalar, &good.element[..63]));
    let mut none = |_: &mut [u8]| false;
    assert!(Sae::new(hunt_and_peck(A, B, b"x").unwrap(), &mut none).is_err());
}

#[test]
fn the_comparison_is_right() {
    let mut below = PRIME;
    below[31] -= 1;
    assert!(bool::from(less(&below, &PRIME)));
    assert!(!bool::from(less(&PRIME, &PRIME)));
    assert!(!bool::from(less(&[0xff; 32], &PRIME)));
    assert!(bool::from(less(&[0; 32], &PRIME)));
}
