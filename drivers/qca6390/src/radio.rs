//! The whole station as one object ([`wlan::radio::Radio`]): the link, the
//! firmware, the commands, the data path and the station's state machine.
//! `docs/wifi/RADIO.md` has the order and the limits.
//!
//! The radio keeps its own time from [`Bus::now_us`].
//!
//! NOT RUN on the phone.

mod air;
mod run;
#[cfg(test)]
mod tests;

use alloc::boxed::Box;
use alloc::vec::Vec;

use wlan::radio::{Seen, Status};
use wlan::rsn::Security;
use wlan::{Input, Mac, Password, Ssid};

use crate::pcie::{Link, Stage};
use crate::{Bus, Error, Firmware, LinkRegs, Memory, Say};

use run::{Hw, Running};

/// Random bytes for keys and numbers; `false` if there are none.
pub type Random = fn(&mut [u8]) -> bool;
/// Where the radio's lines go. No name, address or key is ever in one.
pub type Log = Box<Say<'static>>;

/// How the chip is powered and its link brought up and down.
pub trait Wire<B: Bus> {
    type Link: LinkRegs;
    /// The link up with the chip a bus master; `msi` is a word of the arena
    /// for its message-signalled interrupt.
    fn up(&mut self, bus: &mut B, msi: u32, say: &mut Say<'_>) -> Result<Self::Link, Error>;
    /// The chip in reset and off, the arena wiped.
    fn down(&mut self, bus: &mut B, link: Self::Link);
}

/// The phone's PCIe link.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pcie;

impl<B: Bus> Wire<B> for Pcie {
    type Link = Link;

    fn up(&mut self, bus: &mut B, msi: u32, say: &mut Say<'_>) -> Result<Link, Error> {
        let mut link = Link::bring(bus, Stage::Bar, say)?;
        if let Err(e) = link.master(bus, msi, say) {
            link.stop(bus);
            return Err(e);
        }
        Ok(link)
    }

    fn down(&mut self, bus: &mut B, mut link: Link) {
        link.stop(bus);
    }
}

pub struct Radio<B: Bus, M: Memory, W: Wire<B>> {
    bus: B,
    mem: M,
    wire: W,
    firmware: Firmware<'static>,
    random: Random,
    say: Log,
    /// The chip, while it is on.
    running: Option<Box<Running<W::Link>>>,
    /// Why the chip is off or the network not joined.
    failed: Option<&'static str>,
    /// Names joined with WPA3 since power-on, kept while the radio is off.
    sae_names: Vec<Ssid>,
}

/// Only the status: the rest holds names and addresses.
impl<B: Bus, M: Memory, W: Wire<B>> core::fmt::Debug for Radio<B, M, W> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Radio({:?})", wlan::radio::Radio::status(self))
    }
}

/// What a chip's error means to a person.
fn sentence(error: Error) -> &'static str {
    match error {
        Error::FirmwareGone => "the Wi-Fi chip's firmware stopped",
        Error::Fault { .. } => "the Wi-Fi chip reached for memory it may not have",
        Error::Timeout(_) => "the Wi-Fi chip did not answer",
        Error::Refused { .. } => "the Wi-Fi chip refused a request",
        Error::NotConfined => "the Wi-Fi chip could not be confined to its memory",
        Error::Supply(_) => "a power supply of the Wi-Fi chip was refused",
        Error::ArenaFull => "there is not enough memory for Wi-Fi",
        _ => "the Wi-Fi chip answered something unexpected",
    }
}

impl<B: Bus, M: Memory, W: Wire<B>> Radio<B, M, W> {
    /// Nothing is touched before [`wlan::radio::Radio::turn_on`].
    pub fn new(
        bus: B,
        mem: M,
        wire: W,
        firmware: Firmware<'static>,
        random: Random,
        say: Log,
    ) -> Self {
        Radio {
            bus,
            mem,
            wire,
            firmware,
            random,
            say,
            running: None,
            failed: None,
            sae_names: Vec::new(),
        }
    }

    /// `bmllm.wifi_step=7`: on, a peer that does not exist, off.
    pub fn trial_peer(&mut self, country: [u8; 2]) -> bool {
        wlan::radio::Radio::turn_on(self, country);
        let good = self.with(|r, hw| r.trial(hw)).is_some();
        wlan::radio::Radio::turn_off(self);
        good
    }

    /// Runs `what` on the chip if it is on. An error takes everything down.
    fn with<T>(
        &mut self,
        what: impl FnOnce(&mut Running<W::Link>, &mut Hw<'_, B, M>) -> Result<T, Error>,
    ) -> Option<T> {
        let running = self.running.as_mut()?;
        let mut hw = Hw {
            bus: &mut self.bus,
            mem: &mut self.mem,
            firmware: &self.firmware,
            say: &mut *self.say,
        };
        match what(running, &mut hw) {
            Ok(value) => Some(value),
            Err(error) => {
                if error == Error::FirmwareGone {
                    running.say_crash(&mut hw);
                }
                (self.say)(format_args!("{error:?}; turning off"));
                if let Some((status, address)) = self.bus.fault() {
                    (self.say)(format_args!("SMMU fault {status:#x} at {address:#x}"));
                }
                self.failed = Some(sentence(error));
                self.power_off();
                None
            }
        }
    }

    /// The chip reset and off, in this order: firmware, link, arena.
    fn power_off(&mut self) {
        let Some(running) = self.running.take() else {
            return;
        };
        self.sae_names = running.sae_names().to_vec();
        let link = running.stop(&mut Hw {
            bus: &mut self.bus,
            mem: &mut self.mem,
            firmware: &self.firmware,
            say: &mut *self.say,
        });
        self.wire.down(&mut self.bus, link);
        (self.say)(format_args!("off"));
    }

    /// The time the radio keeps.
    fn now_ms(&mut self) -> u64 {
        self.bus.now_us() / 1000
    }
}

impl<B: Bus, M: Memory, W: Wire<B>> wlan::radio::Radio for Radio<B, M, W> {
    fn status(&self) -> Status {
        match &self.running {
            None => self.failed.map_or(Status::Off, Status::Failed),
            Some(running) => running
                .status()
                .unwrap_or_else(|| self.failed.map_or(Status::Idle, Status::Failed)),
        }
    }

    fn mac(&self) -> Option<Mac> {
        self.running.as_ref().map(|r| r.mac())
    }

    fn turn_on(&mut self, country: [u8; 2]) {
        if self.running.is_some() {
            return;
        }
        self.failed = None;
        if !country.iter().all(u8::is_ascii_uppercase) {
            self.failed = Some("the country code is not two capital letters");
            return;
        }
        let begun = self.now_ms();
        (self.say)(format_args!("turning on"));
        let started = Running::start(
            &mut Hw {
                bus: &mut self.bus,
                mem: &mut self.mem,
                firmware: &self.firmware,
                say: &mut *self.say,
            },
            &mut self.wire,
            self.random,
        );
        match started {
            Ok(running) => self.running = Some(Box::new(running)),
            Err(error) => {
                (self.say)(format_args!("start failed: {error:?}"));
                self.failed = Some(sentence(error));
                return;
            }
        }
        if self.with(|r, hw| r.finish_start(hw, country)).is_some() {
            if let Some(running) = &mut self.running {
                running.remember_sae(&self.sae_names);
            }
            let ms = self.now_ms() - begun;
            (self.say)(format_args!("on after {ms} ms"));
        }
    }

    fn turn_off(&mut self) {
        self.failed = None;
        if self.running.is_none() {
            return;
        }
        // Ignored: an error here takes the chip down anyway.
        let _ = self.with(|r, hw| r.shut_down(hw));
        self.failed = None;
        self.power_off();
    }

    fn scan(&mut self) {
        self.failed = None;
        self.with(|r, hw| r.input(hw, Input::Scan));
    }

    fn seen(&self) -> Vec<Seen> {
        self.running.as_ref().map(|r| r.seen()).unwrap_or_default()
    }

    fn join(&mut self, ssid: Ssid, password: Option<Password>, shown: Security) {
        if self.running.is_none() {
            return;
        }
        self.failed = None;
        self.with(|r, hw| r.join(hw, ssid, password, shown));
    }

    fn leave(&mut self) {
        self.failed = None;
        self.with(|r, hw| r.input(hw, Input::Disconnect));
    }

    fn poll(&mut self, _now_ms: u64) {
        let failed = self.with(|r, hw| r.poll(hw));
        if let Some(Some(why)) = failed {
            self.failed = Some(why);
        }
    }

    fn send(&mut self, ethernet: &[u8]) -> bool {
        self.with(|r, hw| Ok(r.send(hw, ethernet))).unwrap_or(false)
    }

    fn receive(&mut self) -> Option<Vec<u8>> {
        self.running.as_mut()?.receive()
    }
}

/// `bmllm.wifi_step=6`: on, one scan, off, and all of it again, to show that
/// the chip starts a second time. Nothing is joined.
pub fn trial_restart(
    radio: &mut impl wlan::radio::Radio,
    country: [u8; 2],
    delay_us: &mut dyn FnMut(u32),
    say: &mut Say<'_>,
) -> bool {
    const POLLS: u32 = 60_000;
    let mut now_ms = 0;
    for round in 1..=2 {
        say(format_args!("round {round}: turning on"));
        radio.turn_on(country);
        if radio.status() != Status::Idle {
            say(format_args!("round {round} failed: {:?}", radio.status()));
            return false;
        }
        radio.scan();
        for _ in 0..POLLS {
            radio.poll(now_ms);
            delay_us(500);
            now_ms += 1;
            if radio.status() != Status::Scanning {
                break;
            }
        }
        let seen = radio.seen().len();
        say(format_args!(
            "round {round}: {:?}, {seen} networks",
            radio.status()
        ));
        let good = radio.status() == Status::Idle;
        radio.turn_off();
        if !good || radio.status() != Status::Off {
            say(format_args!("round {round} failed: {:?}", radio.status()));
            return false;
        }
    }
    say(format_args!("both rounds done"));
    true
}
