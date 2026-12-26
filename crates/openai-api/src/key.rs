//! API keys. A key is shown when it is made; only its SHA-256 is kept.

use alloc::string::String;

use file_share::sha256::Sha256;

use crate::error::ApiError;

/// Random bytes a key is made from.
pub const KEY_BYTES: usize = 24;
pub const MAX_KEYS: usize = 4;
const PREFIX: &str = "bml-";

/// What a key may do. One does not include another.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scopes(pub u8);

impl Scopes {
    pub const INFERENCE: Self = Self(1);
    pub const FILES: Self = Self(2);
    pub const ADMIN: Self = Self(4);

    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn allows(self, wanted: Self) -> bool {
        self.0 & wanted.0 == wanted.0
    }
}

/// A new key as text, to be shown once and then dropped.
pub struct Secret(String);

impl Secret {
    pub fn reveal(&self) -> &str {
        &self.0
    }
}

impl core::fmt::Debug for Secret {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Secret(..)")
    }
}

#[derive(Clone, Copy)]
pub struct ApiKey {
    digest: [u8; 32],
    scopes: Scopes,
}

impl core::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "ApiKey({:?})", self.scopes)
    }
}

fn digest(text: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(text);
    hash.finish()
}

/// Every byte is looked at, wherever the first difference is.
fn same(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let differ = a.iter().zip(b).fold(0, |all, (x, y)| all | (x ^ y));
    core::hint::black_box(differ) == 0
}

impl ApiKey {
    /// `random` must come from a real random source.
    pub fn new(random: [u8; KEY_BYTES], scopes: Scopes) -> (Secret, Self) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut text = String::from(PREFIX);
        for b in random {
            text.push(char::from(HEX[usize::from(b >> 4)]));
            text.push(char::from(HEX[usize::from(b & 15)]));
        }
        let digest = digest(text.as_bytes());
        (Secret(text), Self { digest, scopes })
    }

    /// A kept key read back.
    pub fn from_stored(digest: [u8; 32], scopes: Scopes) -> Self {
        Self { digest, scopes }
    }

    /// What to keep.
    pub fn stored(&self) -> ([u8; 32], Scopes) {
        (self.digest, self.scopes)
    }
}

/// The keys of the server. None at first: nothing is let in.
#[derive(Debug, Default)]
pub struct Keys {
    slots: [Option<ApiKey>; MAX_KEYS],
}

impl Keys {
    pub fn new() -> Self {
        Self::default()
    }

    /// The slot it went to. `None`: all are taken.
    pub fn add(&mut self, key: ApiKey) -> Option<usize> {
        let at = self.slots.iter().position(Option::is_none)?;
        self.slots[at] = Some(key);
        Some(at)
    }

    pub fn get(&self, slot: usize) -> Option<&ApiKey> {
        self.slots.get(slot)?.as_ref()
    }

    pub fn revoke(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            *s = None;
        }
    }

    /// A new key in the place of one, with its scopes. The old one is dead.
    pub fn rotate(&mut self, slot: usize, random: [u8; KEY_BYTES]) -> Option<Secret> {
        let old = self.slots.get_mut(slot)?.as_mut()?;
        let (secret, key) = ApiKey::new(random, old.scopes);
        *old = key;
        Some(secret)
    }

    /// `authorization` is the header's value: `Bearer <key>`.
    pub fn check(&self, authorization: Option<&str>, wanted: Scopes) -> Result<(), ApiError> {
        let token = authorization
            .and_then(|a| a.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| token.trim())
            .ok_or(ApiError::UNAUTHORIZED)?;
        let given = digest(token.as_bytes());
        let mut found = None;
        for key in self.slots.iter().flatten() {
            if same(&key.digest, &given) {
                found = Some(key.scopes);
            }
        }
        match found {
            Some(scopes) if scopes.allows(wanted) => Ok(()),
            Some(_) => Err(ApiError::FORBIDDEN),
            None => Err(ApiError::UNAUTHORIZED),
        }
    }
}
