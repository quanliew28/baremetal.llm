//! What a Wi-Fi station must know about 802.11, without any hardware: frames,
//! the list of networks, joining one, and the WPA2 handshake. State machines
//! only: the caller brings frames and the time and does what they answer.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod bip;
pub mod channel;
mod eapol;
pub mod elements;
mod frame;
mod keys;
pub mod networks;
mod password;
pub mod radio;
pub mod rsn;
mod sae;
#[cfg(any(test, feature = "sim"))]
#[allow(missing_debug_implementations, missing_docs)]
pub mod sim;
pub mod station;
mod supplicant;
#[cfg(any(test, feature = "sim"))]
mod testutil;
mod wire;

pub use keys::Key;
pub use networks::{Network, Networks, Ssid};
pub use password::{BadPassword, Password};
pub use station::{Abilities, Action, Input, KeyKind, Reason, Station};

/// A hardware address.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Mac(pub [u8; 6]);

impl Mac {
    pub const BROADCAST: Mac = Mac([0xff; 6]);
}

/// Shows the maker's half only: a whole address names one device.
impl core::fmt::Debug for Mac {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let [a, b, c, ..] = self.0;
        write!(f, "{a:02x}:{b:02x}:{c:02x}:..")
    }
}

/// A channel by its middle frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Channel {
    pub mhz: u16,
    /// Listen only: no request may be sent before a beacon was heard.
    pub passive: bool,
    /// Radar has to be watched for: not used at all.
    pub radar: bool,
    pub max_dbm: i8,
}
