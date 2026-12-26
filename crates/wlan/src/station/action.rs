//! What goes into the station and what it asks to have done.

use alloc::vec::Vec;

use crate::channel::Block;
use crate::keys::Key;
use crate::networks::Ssid;
use crate::password::Password;
use crate::rsn::Security;
use crate::{Channel, Mac};

pub enum Input<'a> {
    /// The channels the firmware lists, and the country they are for. Without
    /// a country nothing is ever sent.
    Country {
        code: Option<[u8; 2]>,
        channels: &'a [Channel],
    },
    /// Look for networks.
    Scan,
    /// The scan asked for is over.
    ScanDone,
    /// Join this network and stay with it. Without a password only an open
    /// network is joined.
    Connect {
        ssid: Ssid,
        password: Option<Password>,
        /// The security the person saw when they chose the network.
        shown: Security,
    },
    Disconnect,
    /// A management frame, from its first byte, without the frame check.
    /// `decrypted`: the chip has decrypted it and found it sound, and has
    /// taken off what encryption added.
    Frame {
        bytes: &'a [u8],
        mhz: u16,
        dbm: i8,
        decrypted: bool,
    },
    /// An EAPOL frame (Ethernet type 0x888e) without the Ethernet header.
    Eapol {
        from: Mac,
        bytes: &'a [u8],
    },
    /// Time has passed; see [`Action::WakeAt`].
    Tick,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScanChannel {
    pub mhz: u16,
    /// Probe requests may be sent.
    pub active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyKind {
    /// For frames to and from the access point alone.
    Pairwise,
    /// For what the access point sends to all.
    Group,
    /// Signs group management frames. The station checks these itself too.
    Integrity,
}

/// In the order to be done.
pub enum Action {
    /// Then say [`Input::ScanDone`]. `ssid` is to be asked for by name.
    Scan {
        channels: Vec<ScanChannel>,
        ssid: Ssid,
    },
    /// Go to this channel and tell the chip about this access point.
    Start {
        bssid: Mac,
        channel: Block,
        max_dbm: i8,
        beacon_interval: u16,
    },
    /// The access point took us in. `ies` are those of its answer.
    Associated {
        aid: u16,
        capability: u16,
        ies: Vec<u8>,
        protected_management: bool,
    },
    /// A management frame. `protect`: the chip encrypts it with the pairwise key.
    SendFrame { bytes: Vec<u8>, protect: bool },
    /// An EAPOL frame for the access point, encrypted if a pairwise key is in.
    SendEapol(Vec<u8>),
    InstallKey {
        kind: KeyKind,
        index: u16,
        key: Key,
        /// The receive packet number to start from.
        rsc: u64,
    },
    /// Set up (`Some`: first number and window) or take down a block
    /// acknowledgement the access point sends to us on.
    BlockAck { tid: u8, start: Option<(u16, u16)> },
    /// The access point moved.
    SetChannel { channel: Block, max_dbm: i8 },
    /// Data may flow.
    Up,
    /// The link is gone or was never made: forget the access point and keys.
    Down(Reason),
    /// Call [`super::Station::handle`] with [`Input::Tick`] at this time.
    WakeAt(u64),
}

/// Frames hold names and addresses: only their lengths are shown.
impl core::fmt::Debug for Input<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Input::Country { code, channels } => {
                write!(f, "Country({code:?}, {} channels)", channels.len())
            }
            Input::Scan => f.write_str("Scan"),
            Input::ScanDone => f.write_str("ScanDone"),
            Input::Connect {
                ssid,
                password,
                shown,
            } => write!(f, "Connect({ssid:?}, {password:?}, {shown:?})"),
            Input::Disconnect => f.write_str("Disconnect"),
            Input::Frame {
                bytes,
                mhz,
                dbm,
                decrypted,
            } => write!(
                f,
                "Frame({} bytes, {mhz} MHz, {dbm} dBm, {decrypted})",
                bytes.len()
            ),
            Input::Eapol { bytes, .. } => write!(f, "Eapol({} bytes)", bytes.len()),
            Input::Tick => f.write_str("Tick"),
        }
    }
}

impl core::fmt::Debug for Action {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Action::Scan { channels, ssid } => {
                write!(f, "Scan({} channels, {ssid:?})", channels.len())
            }
            Action::Start {
                bssid,
                channel,
                max_dbm,
                ..
            } => write!(f, "Start({bssid:?}, {channel:?}, {max_dbm} dBm)"),
            Action::Associated { aid, .. } => write!(f, "Associated({aid})"),
            Action::SendFrame { bytes, protect } => {
                write!(f, "SendFrame({} bytes, {protect})", bytes.len())
            }
            Action::SendEapol(bytes) => write!(f, "SendEapol({} bytes)", bytes.len()),
            Action::InstallKey { kind, index, .. } => write!(f, "InstallKey({kind:?} {index})"),
            Action::BlockAck { tid, start } => write!(f, "BlockAck({tid}, {start:?})"),
            Action::SetChannel { channel, max_dbm } => {
                write!(f, "SetChannel({channel:?}, {max_dbm} dBm)")
            }
            Action::Up => f.write_str("Up"),
            Action::Down(reason) => write!(f, "Down({reason:?})"),
            Action::WakeAt(at) => write!(f, "WakeAt({at})"),
        }
    }
}

/// Why there is no link, in words a person can be given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    NoCountry,
    NotFound,
    WrongPassword,
    PasswordNeeded,
    /// A password was given and the network is open: perhaps not yours.
    NotProtected,
    Unsupported(Security),
    /// The access point said no, with this status.
    Refused(u16),
    TooFar,
    NoAnswer,
    BeaconLost,
    /// The access point sent us away, with this reason.
    SentAway(u16),
    /// The network offers something else than it advertised.
    Downgrade,
    ForbiddenChannel,
    NoRandom,
    /// By request.
    Left,
}

impl core::fmt::Display for Reason {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Reason::NoCountry => f.write_str("set the country first"),
            Reason::NotFound => f.write_str("network not found"),
            Reason::WrongPassword => f.write_str("wrong password"),
            Reason::PasswordNeeded => f.write_str("this network needs a password"),
            Reason::NotProtected => {
                f.write_str("the network is open, so the password was not used")
            }
            Reason::Unsupported(Security::Enterprise) => {
                f.write_str("networks with user names are not supported")
            }
            Reason::Unsupported(Security::Weak) => {
                f.write_str("the network's encryption is too old to be safe")
            }
            Reason::Unsupported(_) => f.write_str("this kind of network is not supported"),
            Reason::Refused(status) => write!(f, "the network refused (status {status})"),
            Reason::TooFar => f.write_str("the signal is too weak; move closer"),
            Reason::NoAnswer => f.write_str("the network does not answer"),
            Reason::BeaconLost => f.write_str("the network is no longer heard"),
            Reason::SentAway(code) => write!(f, "the network disconnected us (reason {code})"),
            Reason::Downgrade => {
                f.write_str("the network changed its security while joining; not trusted")
            }
            Reason::ForbiddenChannel => f.write_str("the network moved to a channel not allowed"),
            Reason::NoRandom => f.write_str("no random numbers"),
            Reason::Left => f.write_str("disconnected"),
        }
    }
}
