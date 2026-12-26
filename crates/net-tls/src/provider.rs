//! What `rustls` is given: `ring` for ciphers, hashes and signature checks,
//! `x25519-dalek` for the key exchange, and the caller's random bytes.
//!
//! `ring`'s own key exchange and generator cannot take bytes from the caller,
//! so neither is used. `rustls` wants `'static` objects, so a connection's
//! bytes are lent to them through `POOL` for the length of one call.

use alloc::boxed::Box;
use alloc::vec;

use rustls::crypto::{
    ActiveKeyExchange, CryptoProvider, GetRandomFailed, KeyProvider, SecureRandom, SharedSecret,
    SupportedKxGroup, WebPkiSupportedAlgorithms,
};
use rustls::pki_types::PrivateKeyDer;
use rustls::sign::SigningKey;
use rustls::{NamedGroup, PeerMisbehaved, SignatureScheme};
use spin_mutex::Mutex;
use webpki::ring::{
    ECDSA_P256_SHA256, ECDSA_P256_SHA384, ECDSA_P384_SHA256, ECDSA_P384_SHA384, ED25519,
    RSA_PKCS1_2048_8192_SHA256, RSA_PKCS1_2048_8192_SHA256_ABSENT_PARAMS,
    RSA_PKCS1_2048_8192_SHA384, RSA_PKCS1_2048_8192_SHA384_ABSENT_PARAMS,
    RSA_PKCS1_2048_8192_SHA512, RSA_PKCS1_2048_8192_SHA512_ABSENT_PARAMS,
    RSA_PSS_2048_8192_SHA256_LEGACY_KEY, RSA_PSS_2048_8192_SHA384_LEGACY_KEY,
    RSA_PSS_2048_8192_SHA512_LEGACY_KEY,
};
use x25519_dalek::{PublicKey, StaticSecret};
use zeroize::Zeroize;

/// Random bytes drawn from the caller for one connection. A handshake with a
/// retry uses about 130.
pub const RANDOM_POOL: usize = 256;

/// The caller's generator: on the phone, the hardware one.
pub trait Random {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoRandom;

/// A connection's unused random bytes. Each is handed out once, then erased.
pub(crate) struct Pool {
    bytes: [u8; RANDOM_POOL],
    used: usize,
}

impl Pool {
    pub(crate) const EMPTY: Pool = Pool {
        bytes: [0; RANDOM_POOL],
        used: RANDOM_POOL,
    };

    pub(crate) fn draw(random: &mut dyn Random) -> Result<Pool, NoRandom> {
        let mut pool = Pool::EMPTY;
        random.fill(&mut pool.bytes)?;
        pool.used = 0;
        Ok(pool)
    }

    fn take(&mut self, out: &mut [u8]) -> Result<(), GetRandomFailed> {
        let end = self.used.checked_add(out.len()).ok_or(GetRandomFailed)?;
        let from = self.bytes.get_mut(self.used..end).ok_or(GetRandomFailed)?;
        out.copy_from_slice(from);
        from.zeroize();
        self.used = end;
        Ok(())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.bytes.zeroize();
    }
}

static GATE: Mutex<()> = Mutex::new(());
static POOL: Mutex<Pool> = Mutex::new(Pool::EMPTY);

/// Run `work`, a call into `rustls`, with this connection's random bytes.
pub(crate) fn with_pool<T>(pool: &mut Pool, work: impl FnOnce() -> T) -> T {
    let _gate = GATE.lock();
    core::mem::swap(pool, &mut POOL.lock());
    let result = work();
    core::mem::swap(pool, &mut POOL.lock());
    result
}

pub(crate) fn provider() -> CryptoProvider {
    CryptoProvider {
        cipher_suites: rustls::crypto::ring::DEFAULT_CIPHER_SUITES.to_vec(),
        kx_groups: vec![&X25519],
        signature_verification_algorithms: SIGNATURES,
        secure_random: &Pooled,
        key_provider: &NoClientKeys,
    }
}

/// The list in `rustls`'s `ring` provider. Taking it from there would link
/// that provider's generator, which a bare target does not have.
static SIGNATURES: WebPkiSupportedAlgorithms = WebPkiSupportedAlgorithms {
    all: &[
        ECDSA_P256_SHA256,
        ECDSA_P256_SHA384,
        ECDSA_P384_SHA256,
        ECDSA_P384_SHA384,
        ED25519,
        RSA_PSS_2048_8192_SHA256_LEGACY_KEY,
        RSA_PSS_2048_8192_SHA384_LEGACY_KEY,
        RSA_PSS_2048_8192_SHA512_LEGACY_KEY,
        RSA_PKCS1_2048_8192_SHA256,
        RSA_PKCS1_2048_8192_SHA384,
        RSA_PKCS1_2048_8192_SHA512,
        RSA_PKCS1_2048_8192_SHA256_ABSENT_PARAMS,
        RSA_PKCS1_2048_8192_SHA384_ABSENT_PARAMS,
        RSA_PKCS1_2048_8192_SHA512_ABSENT_PARAMS,
    ],
    mapping: &[
        // In TLS 1.2 the scheme does not fix the curve.
        (
            SignatureScheme::ECDSA_NISTP384_SHA384,
            &[ECDSA_P384_SHA384, ECDSA_P256_SHA384] as &[_],
        ),
        (
            SignatureScheme::ECDSA_NISTP256_SHA256,
            &[ECDSA_P256_SHA256, ECDSA_P384_SHA256],
        ),
        (SignatureScheme::ED25519, &[ED25519]),
        (
            SignatureScheme::RSA_PSS_SHA512,
            &[RSA_PSS_2048_8192_SHA512_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PSS_SHA384,
            &[RSA_PSS_2048_8192_SHA384_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PSS_SHA256,
            &[RSA_PSS_2048_8192_SHA256_LEGACY_KEY],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA512,
            &[RSA_PKCS1_2048_8192_SHA512],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA384,
            &[RSA_PKCS1_2048_8192_SHA384],
        ),
        (
            SignatureScheme::RSA_PKCS1_SHA256,
            &[RSA_PKCS1_2048_8192_SHA256],
        ),
    ],
};

#[derive(Debug)]
struct Pooled;

impl SecureRandom for Pooled {
    fn fill(&self, out: &mut [u8]) -> Result<(), GetRandomFailed> {
        POOL.lock().take(out)
    }
}

/// We never authenticate as a client.
#[derive(Debug)]
struct NoClientKeys;

impl KeyProvider for NoClientKeys {
    fn load_private_key(
        &self,
        _: PrivateKeyDer<'static>,
    ) -> Result<alloc::sync::Arc<dyn SigningKey>, rustls::Error> {
        Err(rustls::Error::General(
            "client keys are not supported".into(),
        ))
    }
}

#[derive(Debug)]
struct X25519Group;

static X25519: X25519Group = X25519Group;

impl SupportedKxGroup for X25519Group {
    fn start(&self) -> Result<Box<dyn ActiveKeyExchange>, rustls::Error> {
        let mut bytes = [0; 32];
        POOL.lock().take(&mut bytes)?;
        let secret = StaticSecret::from(bytes);
        bytes.zeroize();
        let public = PublicKey::from(&secret);
        Ok(Box::new(Exchange { secret, public }))
    }

    fn name(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

struct Exchange {
    secret: StaticSecret,
    public: PublicKey,
}

impl ActiveKeyExchange for Exchange {
    fn complete(self: Box<Self>, peer: &[u8]) -> Result<SharedSecret, rustls::Error> {
        let bad = || rustls::Error::from(PeerMisbehaved::InvalidKeyShare);
        let peer: [u8; 32] = peer.try_into().map_err(|_| bad())?;
        let shared = self.secret.diffie_hellman(&PublicKey::from(peer));
        // RFC 8446 7.4.2: refuse a key that forces a known secret.
        if !shared.was_contributory() {
            return Err(bad());
        }
        Ok(SharedSecret::from(&shared.as_bytes()[..]))
    }

    fn pub_key(&self) -> &[u8] {
        self.public.as_bytes()
    }

    fn group(&self) -> NamedGroup {
        NamedGroup::X25519
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    struct Counting;
    impl Random for Counting {
        fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom> {
            for (i, byte) in out.iter_mut().enumerate() {
                *byte = i as u8;
            }
            Ok(())
        }
    }

    #[test]
    fn each_byte_is_handed_out_once() {
        let mut pool = Pool::draw(&mut Counting).unwrap();
        let (mut a, mut b) = ([0; 4], [0; 4]);
        pool.take(&mut a).unwrap();
        pool.take(&mut b).unwrap();
        assert_eq!((a, b), ([0, 1, 2, 3], [4, 5, 6, 7]));
        assert_eq!(pool.bytes[..8], [0; 8]);
        let mut rest: Vec<u8> = vec![0; RANDOM_POOL - 7];
        assert!(pool.take(&mut rest).is_err());
    }

    #[test]
    fn a_key_that_forces_the_secret_is_refused() {
        let mut pool = Pool::draw(&mut Counting).unwrap();
        let exchange = with_pool(&mut pool, || X25519.start()).unwrap();
        assert!(exchange.complete(&[0; 32]).is_err());
    }
}
