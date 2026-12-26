//! Published vectors: IEEE 802.11 annex J (PSK, PRF), RFC 3394, RFC 4493.

use super::*;
use crate::testutil::hex;

#[test]
fn passphrase_to_psk_annex_j() {
    assert_eq!(
        *pmk_of(b"password", b"IEEE"),
        *hex("f42c6fc52df0ebef9ebb4b90b38a5f902e83fe1b135a70e23aed762e9710a12e")
    );
    assert_eq!(
        *pmk_of(b"ThisIsAPassword", b"ThisIsASSID"),
        *hex("0dc0d6eb90555ed6419756b9a15ec3e3209b63df707dd508d14581f8982721af")
    );
    assert_eq!(
        *pmk_of(
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            b"ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ"
        ),
        *hex("becb93866bb8c3832cb777c2f559807c8c59afcb6eae734885001300a981cc62")
    );
}

#[test]
fn prf_annex_j() {
    let cases: [(&[u8], &[u8], &str); 3] = [
        (&[0x0b; 20], b"Hi There", "bcd4c650b30b9684951829e0d75f9d54b862175ed9f00606e17d8da35402ffee75df78c3d31e0f889f012120c0862beb67753e7439ae242edb8373698356cf5a"),
        (b"Jefe", b"what do ya want for nothing?", "51f4de5b33f249adf81aeb713a3c20f4fe631446fabdfa58244759ae58ef9009a99abf4eac2ca5fa87e692c440eb40023e7babb206d61de7b92f41529092b8fc"),
        (&[0xaa; 20], &[0xdd; 50], "e1ac546ec4cb636f9976487be5c86be17a0252ca5d8d8df12cfb0473525249ce9dd8d177ead710bc9b590547239107aef7b4abd43d87f0a68f1cbd9e2b6f7607"),
    ];
    for (key, data, want) in cases {
        let mut got = [0; 64];
        prf_sha1(key, "prefix", data, &mut got);
        assert_eq!(got[..], hex::<64>(want)[..]);
    }
}

#[test]
fn key_wrap_rfc_3394() {
    let kek = Key(*hex("000102030405060708090a0b0c0d0e0f"));
    let plain = hex::<16>("00112233445566778899aabbccddeeff");
    let wrapped = hex::<24>("1fa68b0a8112b447aef34bd8fb5a7b829d3e862371d2cfe5");
    assert_eq!(wrap(&kek, &*plain), *wrapped);
    assert_eq!(unwrap(&kek, &*wrapped).unwrap()[..], plain[..]);
    let mut bad = *wrapped;
    bad[3] ^= 1;
    assert!(unwrap(&kek, &bad).is_none());
    assert!(unwrap(&kek, &wrapped[..16]).is_none());
    assert!(unwrap(&kek, &wrapped[..23]).is_none());
}

#[test]
fn cmac_rfc_4493() {
    let key = Key(*hex("2b7e151628aed2a6abf7158809cf4f3c"));
    let block = hex::<16>("6bc1bee22e409f96e93d7e117393172a");
    assert_eq!(cmac(&key, &[]), *hex("bb1d6929e95937287fa37d129b756746"));
    assert_eq!(
        cmac(&key, &[&*block]),
        *hex("070a16b46b4d4144f79bdd9dd04a287c")
    );
}
