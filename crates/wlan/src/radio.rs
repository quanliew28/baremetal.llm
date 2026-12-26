//! The radio, as the rest of the system sees it (`docs/wifi/CONTRACTS.md`).

use alloc::vec::Vec;

use crate::rsn::Security;
use crate::{Mac, Password, Ssid};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Off,
    Starting,
    Idle,
    Scanning,
    Joining,
    Up,
    /// A sentence for a person.
    Failed(&'static str),
}

/// One network heard. `Debug` shows no name ([`Ssid`] hides it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seen {
    pub ssid: Ssid,
    pub security: Security,
    pub mhz: u16,
    pub dbm: i8,
}

pub trait Radio {
    fn status(&self) -> Status;
    fn mac(&self) -> Option<Mac>;
    fn turn_on(&mut self, country: [u8; 2]);
    fn turn_off(&mut self);
    fn scan(&mut self);
    /// Strongest first, one for each name and security.
    fn seen(&self) -> Vec<Seen>;
    /// `shown`: the security of the entry of [`Radio::seen`] the person chose.
    /// Nothing weaker than WPA3 is joined for a network shown as WPA3.
    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security);
    fn leave(&mut self);
    /// Bounded work, called from the main loop.
    fn poll(&mut self, now_ms: u64);
    /// An Ethernet II frame. `false`: not now.
    fn send(&mut self, ethernet: &[u8]) -> bool;
    /// An Ethernet II frame; the handshake's frames never come out here.
    fn receive(&mut self) -> Option<Vec<u8>>;
}
