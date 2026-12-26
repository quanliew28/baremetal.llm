//! The station: looks for a network, joins it and stays. A state machine
//! that never waits: it is given what happens and the time, and answers with
//! what to do.

mod action;
mod join;
mod link;
mod request;

use alloc::boxed::Box;
use alloc::vec::Vec;

pub use action::{Action, Input, KeyKind, Reason, ScanChannel};
pub use request::{probe_request, Abilities};

use crate::channel;
use crate::elements::{self, id};
use crate::frame::{self, Body};
use crate::networks::{Network, Networks, Ssid};
use crate::password::Password;
use crate::rsn::{self, Akm, Security};
use crate::{Channel, Mac};
use join::Session;

/// Signal below which a failure is put down to distance.
const WEAK_DBM: i8 = -80;
/// Signal below which joining is not tried.
const HOPELESS_DBM: i8 = -88;
/// A scan that does not say it is over. Longer than the radio's own limit
/// (25 s) and a teardown before it, so the radio always speaks first.
const SCAN_MS: u64 = 60_000;
/// Waits between attempts.
const BACKOFF_MS: [u64; 6] = [1_000, 2_000, 4_000, 8_000, 16_000, 30_000];
/// After so many wrong passwords in a row, no more is tried.
const WRONG_PASSWORD_TRIES: u32 = 3;
/// Names remembered to have been joined with WPA3; the oldest goes.
const MOST_SAE_NAMES: usize = 16;

pub(crate) type Actions = Vec<Action>;

struct Goal {
    ssid: Ssid,
    password: Option<Password>,
    /// What the person was shown when they chose it.
    shown: Security,
}

enum State {
    Idle,
    Scanning { since: u64, deadline: u64 },
    Waiting { until: u64 },
    Joining(Box<Session>),
}

/// `R` gives random bytes, and says `false` if it cannot.
pub struct Station<R> {
    own: Mac,
    random: R,
    abilities: Abilities,
    country: Option<[u8; 2]>,
    channels: Vec<Channel>,
    networks: Networks,
    goal: Option<Goal>,
    state: State,
    failures: u32,
    wrong_passwords: u32,
    /// Joined with WPA3 once: never again with less.
    sae_names: Vec<Ssid>,
}

impl<R> core::fmt::Debug for Station<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Station({} networks)", self.networks.len())
    }
}

impl<R: FnMut(&mut [u8]) -> bool> Station<R> {
    pub fn new(own: Mac, abilities: Abilities, random: R) -> Self {
        Station {
            own,
            random,
            abilities,
            country: None,
            channels: Vec::new(),
            networks: Networks::default(),
            goal: None,
            state: State::Idle,
            failures: 0,
            wrong_passwords: 0,
            sae_names: Vec::new(),
        }
    }

    pub fn networks(&self) -> &Networks {
        &self.networks
    }

    pub fn is_up(&self) -> bool {
        matches!(&self.state, State::Joining(s) if s.is_up())
    }

    /// Whether a network is still being sought or held: no failure has
    /// ended the wish.
    pub fn wants(&self) -> bool {
        self.goal.is_some()
    }

    /// The names joined with WPA3, for the next station of this power-on.
    pub fn sae_names(&self) -> &[Ssid] {
        &self.sae_names
    }

    pub fn remember_sae(&mut self, names: &[Ssid]) {
        for &name in names {
            if self.sae_names.contains(&name) {
                continue;
            }
            if self.sae_names.len() >= MOST_SAE_NAMES {
                self.sae_names.remove(0);
            }
            self.sae_names.push(name);
        }
    }

    /// Never waits. `now_ms` must not go backwards.
    pub fn handle(&mut self, input: Input<'_>, now_ms: u64) -> Vec<Action> {
        let mut out = Vec::new();
        match input {
            Input::Country { code, channels } => self.set_country(code, channels, &mut out),
            Input::Scan => {
                if matches!(self.state, State::Idle | State::Waiting { .. }) {
                    self.scan(now_ms, &mut out);
                }
            }
            Input::ScanDone => {
                if matches!(self.state, State::Scanning { .. }) {
                    self.scanned(now_ms, &mut out);
                }
            }
            Input::Connect {
                ssid,
                password,
                shown,
            } => {
                self.leave(&mut out);
                self.failures = 0;
                self.wrong_passwords = 0;
                if self.country.is_none() {
                    out.push(Action::Down(Reason::NoCountry));
                } else {
                    self.goal = Some(Goal {
                        ssid,
                        password,
                        shown,
                    });
                    self.scan(now_ms, &mut out);
                }
            }
            Input::Disconnect => self.leave(&mut out),
            Input::Frame {
                bytes,
                mhz,
                dbm,
                decrypted,
            } => self.frame(bytes, mhz, dbm, decrypted, now_ms, &mut out),
            Input::Eapol { from, bytes } => self.eapol(from, bytes, now_ms, &mut out),
            Input::Tick => self.tick(now_ms, &mut out),
        }
        if let Some(at) = self.next_wake() {
            out.push(Action::WakeAt(at));
        }
        out
    }

    fn next_wake(&self) -> Option<u64> {
        match &self.state {
            State::Idle => None,
            State::Scanning { deadline, .. } => Some(*deadline),
            State::Waiting { until } => Some(*until),
            State::Joining(s) => s.next_wake(),
        }
    }

    fn set_country(&mut self, code: Option<[u8; 2]>, channels: &[Channel], out: &mut Actions) {
        self.country = code;
        let old = core::mem::replace(
            &mut self.channels,
            channels.iter().copied().take(128).collect(),
        );
        let forbidden = match &self.state {
            State::Joining(s) => {
                code.is_none()
                    || !s.allowed(&self.channels)
                    || s.listen_only(&self.channels) && !s.listen_only(&old)
            }
            _ => false,
        };
        // Nothing more may be sent there.
        if forbidden {
            self.state = State::Idle;
            self.goal = None;
            out.push(Action::Down(Reason::ForbiddenChannel));
        } else if let State::Joining(session) = &mut self.state {
            session.relimit(&self.channels, out);
        }
    }

    /// Leaves the network and forgets the wish to be in one.
    fn leave(&mut self, out: &mut Actions) {
        if let State::Joining(session) = &self.state {
            session.goodbye(self.own, out);
        }
        if self.goal.take().is_some() || matches!(self.state, State::Joining(_)) {
            out.push(Action::Down(Reason::Left));
        }
        self.state = State::Idle;
    }

    fn scan(&mut self, now: u64, out: &mut Actions) {
        let transmit = self.country.is_some();
        let channels = self
            .channels
            .iter()
            .filter(|c| !c.radar)
            .map(|c| ScanChannel {
                mhz: c.mhz,
                active: transmit && !c.passive,
            })
            .collect();
        // An empty name asks for any network.
        let ssid = self.goal.as_ref().map(|g| g.ssid).unwrap_or_default();
        out.push(Action::Scan { channels, ssid });
        self.state = State::Scanning {
            since: now,
            deadline: now.saturating_add(SCAN_MS),
        };
    }

    /// Picks an access point and begins to join.
    fn scanned(&mut self, now: u64, out: &mut Actions) {
        let State::Scanning { since, .. } = self.state else {
            return;
        };
        self.state = State::Idle;
        let Some(goal) = &self.goal else { return };
        if self.country.is_none() {
            return self.fail(Reason::NoCountry, now, out);
        }
        let used_sae = self.sae_names.contains(&goal.ssid);
        match choose(&self.networks, goal, used_sae, since, &self.channels) {
            Ok((network, akm)) if network.dbm >= HOPELESS_DBM => {
                let session = Session::start(
                    self.own,
                    &self.abilities,
                    &self.channels,
                    network,
                    akm,
                    goal.password.as_ref(),
                    &mut self.random,
                    now,
                    out,
                );
                match session {
                    Ok(s) => self.state = State::Joining(Box::new(s)),
                    Err(reason) => self.fail(reason, now, out),
                }
            }
            Ok(_) => self.fail(Reason::TooFar, now, out),
            Err(reason) => self.fail(reason, now, out),
        }
    }

    /// Reports why there is no link and decides whether to try again.
    fn fail(&mut self, reason: Reason, now: u64, out: &mut Actions) {
        out.push(Action::Down(reason));
        if reason == Reason::WrongPassword {
            self.wrong_passwords += 1;
        }
        let hopeless = matches!(
            reason,
            Reason::PasswordNeeded
                | Reason::NotProtected
                | Reason::Unsupported(_)
                | Reason::NoRandom
                | Reason::NoCountry
        ) || self.wrong_passwords >= WRONG_PASSWORD_TRIES;
        if hopeless || self.goal.is_none() {
            self.goal = None;
            self.state = State::Idle;
            return;
        }
        let step = usize::try_from(self.failures).unwrap_or(usize::MAX);
        let wait = BACKOFF_MS.get(step).or(BACKOFF_MS.last()).copied();
        self.failures = self.failures.saturating_add(1);
        self.state = State::Waiting {
            until: now.saturating_add(wait.unwrap_or(30_000)),
        };
    }

    fn frame(
        &mut self,
        bytes: &[u8],
        mhz: u16,
        dbm: i8,
        decrypted: bool,
        now: u64,
        out: &mut Actions,
    ) {
        let Some(f) = frame::parse(bytes) else { return };
        // What is still encrypted says nothing.
        if f.protected() && !decrypted {
            return;
        }
        if let Body::Beacon {
            interval,
            capability,
            ies,
            ..
        } = f.body
        {
            self.networks
                .heard(f.bssid, interval, capability, ies, mhz, dbm, now);
        }
        if f.from != f.bssid || (f.to != self.own && f.to != Mac::BROADCAST) {
            return;
        }
        let State::Joining(session) = &mut self.state else {
            return;
        };
        if f.bssid != session.bssid() {
            return;
        }
        session.signal(dbm);
        let mut ctx = join::Context {
            own: self.own,
            abilities: &self.abilities,
            channels: &self.channels,
            random: &mut self.random,
            now,
            out,
        };
        let result = session.frame(&mut ctx, &f, bytes, decrypted);
        self.after(result, now, out);
    }

    fn eapol(&mut self, from: Mac, bytes: &[u8], now: u64, out: &mut Actions) {
        let State::Joining(session) = &mut self.state else {
            return;
        };
        if from != session.bssid() {
            return;
        }
        let result = session.eapol(bytes, &mut self.random, now, out);
        self.after(result, now, out);
    }

    fn tick(&mut self, now: u64, out: &mut Actions) {
        match &mut self.state {
            State::Idle => {}
            State::Scanning { deadline, .. } => {
                if now >= *deadline {
                    self.scanned(now, out);
                }
            }
            State::Waiting { until } => {
                if now >= *until {
                    self.scan(now, out);
                }
            }
            State::Joining(session) => {
                let mut ctx = join::Context {
                    own: self.own,
                    abilities: &self.abilities,
                    channels: &self.channels,
                    random: &mut self.random,
                    now,
                    out,
                };
                let result = session.tick(&mut ctx);
                self.after(result, now, out);
            }
        }
    }

    fn after(&mut self, result: Result<(), join::End>, now: u64, out: &mut Actions) {
        match result {
            Ok(()) => {
                if let (State::Joining(s), Some(goal)) = (&self.state, &self.goal) {
                    if s.is_up() {
                        let (name, sae) = (goal.ssid, s.akm() == Some(Akm::Sae));
                        self.failures = 0;
                        self.wrong_passwords = 0;
                        if sae {
                            self.remember_sae(&[name]);
                        }
                    }
                }
            }
            Err(end) => {
                if let (State::Joining(s), true) = (&self.state, end.say_goodbye) {
                    s.goodbye(self.own, out);
                }
                let weak = matches!(&self.state, State::Joining(s) if s.dbm() < WEAK_DBM);
                let reason = match end.reason {
                    Reason::WrongPassword | Reason::NoAnswer if weak => Reason::TooFar,
                    other => other,
                };
                self.fail(reason, now, out);
            }
        }
    }
}

/// The access point to join and how to agree on a key with it.
fn choose<'a>(
    networks: &'a Networks,
    goal: &Goal,
    used_sae: bool,
    since: u64,
    channels: &[Channel],
) -> Result<(&'a Network, Option<Akm>), Reason> {
    let phrase = goal.password.as_ref().map(|p| p.raw_key().is_none());
    // Nothing less than WPA3, whatever a louder access point offers.
    let strict = used_sae || goal.shown == Security::Wpa3;
    let way = |n: &Network| -> Result<Option<Akm>, Reason> {
        let rsn = elements::find(&n.ies, id::RSN).and_then(rsn::parse);
        let rsn = rsn.unwrap_or_default();
        let wpa2 = if rsn.psk_sha256 && rsn.mfp_capable && rsn.group_mgmt_bip {
            Akm::PskSha256
        } else if rsn.psk {
            Akm::Psk
        } else {
            Akm::PskSha256
        };
        match (n.security, phrase) {
            (Security::Open | Security::Wpa2, _) if strict => Err(Reason::Downgrade),
            (Security::Open, None) => Ok(None),
            (Security::Open, Some(_)) => Err(Reason::NotProtected),
            (Security::Enterprise | Security::Weak | Security::Unsupported, _) => {
                Err(Reason::Unsupported(n.security))
            }
            (_, None) => Err(Reason::PasswordNeeded),
            (Security::Wpa3, Some(true)) | (Security::Wpa2Wpa3, Some(true)) => Ok(Some(Akm::Sae)),
            (Security::Wpa3, Some(false)) => Err(Reason::PasswordNeeded),
            (Security::Wpa2Wpa3, Some(false)) if strict => Err(Reason::Downgrade),
            (Security::Wpa2 | Security::Wpa2Wpa3, Some(_)) => Ok(Some(wpa2)),
        }
    };
    let listed = |n: &Network| channel::allowed(channels, n.mhz).is_some();
    // WPA3 where it is offered, though another access point is louder.
    let sae = networks.best(&goal.ssid, since, |n| {
        listed(n) && n.dbm >= HOPELESS_DBM && way(n) == Ok(Some(Akm::Sae))
    });
    let usable = sae.or_else(|| networks.best(&goal.ssid, since, |n| listed(n) && way(n).is_ok()));
    if let Some(n) = usable {
        return way(n).map(|akm| (n, akm));
    }
    match networks.best(&goal.ssid, since, listed) {
        Some(n) => Err(way(n).err().unwrap_or(Reason::NotFound)),
        None => Err(Reason::NotFound),
    }
}

#[cfg(test)]
mod tests;
