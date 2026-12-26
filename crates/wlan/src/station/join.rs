//! One attempt with one access point: authenticate, associate, handshake, and
//! then the link for as long as it lasts.

use alloc::vec::Vec;

use zeroize::Zeroizing;

use super::link::Link;
use super::request::{self, Abilities, Association};
use super::{Action, Actions, KeyKind, Reason};
use crate::channel::{self, Block};
use crate::elements::{self, id};
use crate::frame::{self, subtype, words, Body, Frame};
use crate::keys;
use crate::networks::{Network, Ssid};
use crate::password::Password;
use crate::rsn::{self, Akm};
use crate::sae::{self, Sae, SaeError};
use crate::supplicant::{Config, HandshakeError, Out, Supplicant};
use crate::{Channel, Mac};

const AUTH_MS: u64 = 1_000;
/// An access point may be slow to compute its side of SAE.
const SAE_MS: u64 = 2_000;
const ASSOC_MS: u64 = 1_000;
const HANDSHAKE_MS: u64 = 6_000;
/// Sendings of one request.
const TRIES: u8 = 3;
/// New anti-clogging tokens taken in one attempt.
const MOST_TOKENS: u8 = 3;
/// The most an anti-clogging token may be.
const MOST_TOKEN: usize = 200;

const ALGORITHM_OPEN: u16 = 0;
const ALGORITHM_SAE: u16 = 3;
const STATUS_SUCCESS: u16 = 0;
const STATUS_TOKEN_REQUIRED: u16 = 76;
const STATUS_UNSUPPORTED_GROUP: u16 = 77;
const STATUS_HASH_TO_ELEMENT: u16 = 126;
/// The capability in the RSN extension element that asks for hash-to-element.
const RSNX_HASH_TO_ELEMENT: u8 = 0x20;

/// Why the attempt is over.
pub(super) struct End {
    pub reason: Reason,
    /// Tell the access point.
    pub say_goodbye: bool,
}

fn end(reason: Reason) -> End {
    End {
        reason,
        say_goodbye: false,
    }
}

fn abort(reason: Reason) -> End {
    End {
        reason,
        say_goodbye: true,
    }
}

impl From<SaeError> for Reason {
    fn from(e: SaeError) -> Reason {
        match e {
            SaeError::Confirm => Reason::WrongPassword,
            SaeError::Unlucky => Reason::NoRandom,
            SaeError::Invalid => Reason::NoAnswer,
        }
    }
}

pub(super) struct Context<'a> {
    pub own: Mac,
    pub abilities: &'a Abilities,
    pub channels: &'a [Channel],
    pub random: &'a mut dyn FnMut(&mut [u8]) -> bool,
    pub now: u64,
    pub out: &'a mut Actions,
}

struct SaeState {
    sae: Sae,
    hash_to_element: bool,
    token: Vec<u8>,
    tokens: u8,
    keys: Option<sae::Keys>,
    /// The scalar and element the keys came from.
    theirs: Vec<u8>,
    send_confirm: u16,
}

enum Phase {
    Auth,
    Assoc,
    Handshake,
    Up(Link),
}

pub(super) struct Session {
    bssid: Mac,
    ssid: Ssid,
    akm: Option<Akm>,
    pmf: bool,
    block: Block,
    max_dbm: i8,
    interval: u16,
    ap_capability: u16,
    ap_rsn: Vec<u8>,
    ap_rsnx: Option<Vec<u8>>,
    /// Our RSN element and its extension.
    security: Vec<u8>,
    pmk: Option<Zeroizing<[u8; 32]>>,
    sae: Option<SaeState>,
    phase: Phase,
    supplicant: Option<Supplicant>,
    integrity: [Option<crate::bip::GroupKey>; 2],
    tries: u8,
    deadline: u64,
    dbm: i8,
}

/// The 20 MHz channels a block is made of.
fn parts(block: &Block) -> impl Iterator<Item = u16> {
    let count = match block.width {
        channel::Width::Mhz20 => 1u16,
        channel::Width::Mhz40 => 2,
        channel::Width::Mhz80 => 4,
    };
    let low = block.center_mhz.saturating_sub(10 * (count - 1));
    (0..count).map(move |i| low + 20 * i)
}

fn block_power(block: &Block, channels: &[Channel]) -> i8 {
    parts(block)
        .filter_map(|mhz| channel::allowed(channels, mhz))
        .map(|c| c.max_dbm)
        .min()
        .unwrap_or(0)
}

/// The most power on this channel: the firmware's list, and less if the
/// network says so.
fn power(ies: &[u8], channel: Channel) -> i8 {
    let number = channel::number_of(channel.mhz);
    let said = elements::find(ies, id::COUNTRY)
        .and_then(|c| elements::country_limit(c, number))
        .unwrap_or(channel.max_dbm);
    let less = elements::find(ies, id::POWER_CONSTRAINT)
        .and_then(|b| b.first().copied())
        .unwrap_or(0);
    let said = said.saturating_sub(less.min(30) as i8);
    channel.max_dbm.min(said)
}

impl Session {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        own: Mac,
        abilities: &Abilities,
        channels: &[Channel],
        network: &Network,
        akm: Option<Akm>,
        password: Option<&Password>,
        random: &mut dyn FnMut(&mut [u8]) -> bool,
        now: u64,
        out: &mut Actions,
    ) -> Result<Session, Reason> {
        let listed = channel::allowed(channels, network.mhz).ok_or(Reason::ForbiddenChannel)?;
        let ies = &network.ies;
        let rsn = elements::find(ies, id::RSN).and_then(rsn::parse);
        let ap = rsn.unwrap_or_default();
        let pmf = akm.is_some() && ap.mfp_capable && ap.group_mgmt_bip;
        let ap_rsnx = elements::find(ies, id::RSNX).map(<[u8]>::to_vec);
        let hash_to_element = akm == Some(Akm::Sae)
            && ap_rsnx
                .as_ref()
                .and_then(|x| x.first())
                .is_some_and(|b| b & RSNX_HASH_TO_ELEMENT != 0);
        let mut security = Vec::new();
        if let Some(akm) = akm {
            security = rsn::element(akm, pmf, akm == Akm::Sae);
            if hash_to_element {
                elements::put(&mut security, id::RSNX, &[RSNX_HASH_TO_ELEMENT]);
            }
        }
        let password_key = match (akm, password) {
            (Some(Akm::Psk | Akm::PskSha256), Some(p)) => Some(
                p.raw_key()
                    .unwrap_or_else(|| keys::pmk_of(p.bytes(), network.ssid.as_bytes())),
            ),
            _ => None,
        };
        let sae = match (akm, password) {
            (Some(Akm::Sae), Some(p)) => {
                let pwe = if hash_to_element {
                    sae::pt(network.ssid.as_bytes(), p.bytes(), &[]).pwe(own, network.bssid)
                } else {
                    sae::hunt_and_peck(own, network.bssid, p.bytes())?
                };
                Some(SaeState {
                    sae: Sae::new(pwe, random)?,
                    hash_to_element,
                    token: Vec::new(),
                    tokens: 0,
                    keys: None,
                    theirs: Vec::new(),
                    send_confirm: 0,
                })
            }
            _ => None,
        };
        let block = channel::block(ies, network.mhz, abilities.widest, channels);
        // The least any part of the block may have.
        let max_dbm = block_power(&block, channels).min(power(ies, listed));
        let mut session = Session {
            bssid: network.bssid,
            ssid: network.ssid,
            akm,
            pmf,
            block,
            max_dbm,
            interval: network.interval.clamp(20, 1_000),
            ap_capability: network.capability,
            ap_rsn: elements::find_whole(ies, id::RSN).unwrap_or_default(),
            ap_rsnx,
            security,
            pmk: password_key,
            sae,
            phase: Phase::Auth,
            supplicant: None,
            integrity: [None, None],
            tries: 0,
            deadline: 0,
            dbm: network.dbm,
        };
        out.push(Action::Start {
            bssid: session.bssid,
            channel: session.block,
            max_dbm,
            beacon_interval: session.interval,
        });
        session.send_auth(own, now, out);
        Ok(session)
    }

    pub fn bssid(&self) -> Mac {
        self.bssid
    }

    pub fn akm(&self) -> Option<Akm> {
        self.akm
    }

    pub fn dbm(&self) -> i8 {
        self.dbm
    }

    pub fn signal(&mut self, dbm: i8) {
        self.dbm = dbm;
    }

    pub fn is_up(&self) -> bool {
        matches!(self.phase, Phase::Up(_))
    }

    /// Whether every part of the channel in use is still listed.
    pub fn allowed(&self, channels: &[Channel]) -> bool {
        parts(&self.block).all(|mhz| channel::allowed(channels, mhz).is_some())
    }

    /// Whether the channel we are on may only be listened on.
    pub fn listen_only(&self, channels: &[Channel]) -> bool {
        channel::allowed(channels, self.block.primary_mhz).is_some_and(|c| c.passive)
    }

    /// Lowers the power if a new list asks for it.
    pub fn relimit(&mut self, channels: &[Channel], out: &mut Actions) {
        let limit = block_power(&self.block, channels);
        if limit < self.max_dbm {
            self.max_dbm = limit;
            out.push(Action::SetChannel {
                channel: self.block,
                max_dbm: limit,
            });
        }
    }

    pub fn next_wake(&self) -> Option<u64> {
        match &self.phase {
            Phase::Up(link) => Some(link.next_wake()),
            _ => Some(self.deadline),
        }
    }

    /// Whether frames to the access point are now encrypted.
    fn protecting(&self) -> bool {
        self.pmf && self.supplicant.as_ref().is_some_and(Supplicant::done)
    }

    pub fn goodbye(&self, own: Mac, out: &mut Actions) {
        // Reason 3: the station is leaving.
        let bytes = frame::build(subtype::DEAUTH, self.bssid, own, self.bssid, &words(&[3]));
        out.push(Action::SendFrame {
            bytes,
            protect: self.protecting(),
        });
    }

    fn send(&self, kind: u8, own: Mac, body: &[u8], out: &mut Actions) {
        out.push(Action::SendFrame {
            bytes: frame::build(kind, self.bssid, own, self.bssid, body),
            protect: false,
        });
    }

    /// The request of the authentication step we are in.
    fn send_auth(&mut self, own: Mac, now: u64, out: &mut Actions) {
        self.tries = self.tries.saturating_add(1);
        let (body, wait) = match &mut self.sae {
            None => (words(&[ALGORITHM_OPEN, 1, STATUS_SUCCESS]), AUTH_MS),
            Some(s) => {
                if let Some(keys) = &s.keys {
                    s.send_confirm = s.send_confirm.saturating_add(1);
                    let mut body = words(&[ALGORITHM_SAE, 2, STATUS_SUCCESS]);
                    body.extend(s.sae.confirm(keys, s.send_confirm));
                    (body, SAE_MS)
                } else {
                    let status = if s.hash_to_element {
                        STATUS_HASH_TO_ELEMENT
                    } else {
                        STATUS_SUCCESS
                    };
                    let mut body = words(&[ALGORITHM_SAE, 1, status]);
                    // The token goes before the numbers, or in an element after.
                    if s.hash_to_element {
                        body.extend(s.sae.commit(&[]));
                        if !s.token.is_empty() {
                            let mut ext = alloc::vec![id::EXT_TOKEN_CONTAINER];
                            ext.extend(&s.token);
                            elements::put(&mut body, id::EXTENSION, &ext);
                        }
                    } else {
                        body.extend(s.sae.commit(&s.token));
                    }
                    (body, SAE_MS)
                }
            }
        };
        self.deadline = now.saturating_add(wait);
        self.send(subtype::AUTH, own, &body, out);
    }

    fn send_assoc(&mut self, ctx: &mut Context<'_>) {
        self.tries = self.tries.saturating_add(1);
        self.deadline = ctx.now.saturating_add(ASSOC_MS);
        let body = request::association(
            ctx.abilities,
            &Association {
                ssid: &self.ssid,
                mhz: self.block.primary_mhz,
                ap_capability: self.ap_capability,
                secured: self.akm.is_some(),
                security: &self.security,
                max_dbm: self.max_dbm,
                channels: ctx.channels,
            },
        );
        self.send(subtype::ASSOC_REQUEST, ctx.own, &body, ctx.out);
    }

    fn associate(&mut self, ctx: &mut Context<'_>) {
        self.phase = Phase::Assoc;
        self.tries = 0;
        self.send_assoc(ctx);
    }

    pub fn frame(
        &mut self,
        ctx: &mut Context<'_>,
        f: &Frame<'_>,
        bytes: &[u8],
        decrypted: bool,
    ) -> Result<(), End> {
        match &f.body {
            Body::Deauth { reason, .. } => return self.deauth(ctx, f, bytes, decrypted, *reason),
            Body::Auth {
                algorithm,
                sequence,
                status,
                body,
            } if matches!(self.phase, Phase::Auth) && f.to == ctx.own => {
                return self.auth(ctx, *algorithm, *sequence, *status, body);
            }
            Body::AssocResponse {
                capability,
                status,
                aid,
                ies,
            } if matches!(self.phase, Phase::Assoc) && f.to == ctx.own => {
                if *status != STATUS_SUCCESS {
                    return Err(end(Reason::Refused(*status)));
                }
                if *aid == 0 || *aid > 2007 || !elements::well_formed(ies) {
                    return Ok(());
                }
                self.associated(ctx, *aid, *capability, ies)?;
            }
            Body::Beacon { ies, .. } => {
                if let Phase::Up(link) = &mut self.phase {
                    link.beacon(ctx.now);
                    return self.switch_announced(ctx, ies);
                }
            }
            Body::Action { category, body } if f.to == ctx.own => {
                // With protection, these count only if they were encrypted.
                if self.pmf && !decrypted {
                    return Ok(());
                }
                let associated = matches!(self.phase, Phase::Handshake | Phase::Up(_));
                if associated {
                    let link = match &mut self.phase {
                        Phase::Up(link) => Some(link),
                        _ => None,
                    };
                    super::link::action(ctx, self.bssid, self.pmf, link, *category, body);
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn deauth(
        &mut self,
        ctx: &mut Context<'_>,
        f: &Frame<'_>,
        bytes: &[u8],
        decrypted: bool,
        reason: u16,
    ) -> Result<(), End> {
        if self.protecting() {
            let signed = if f.to == ctx.own {
                decrypted
            } else {
                crate::bip::check(&mut self.integrity, bytes)
            };
            if !signed {
                // Reasons 6 and 7: the access point says it does not know us.
                // Ask it, protected, whether that is so.
                if let (Phase::Up(link), 6 | 7, true) = (&mut self.phase, reason, f.to == ctx.own) {
                    link.doubt(ctx, self.bssid, reason);
                }
                return Ok(());
            }
        }
        // With a password, an access point that drops us in the handshake
        // after our message 2 did not accept it.
        let refused_key = self
            .supplicant
            .as_ref()
            .is_some_and(Supplicant::waiting_for_m3);
        Err(end(if refused_key {
            Reason::WrongPassword
        } else {
            Reason::SentAway(reason)
        }))
    }

    fn auth(
        &mut self,
        ctx: &mut Context<'_>,
        algorithm: u16,
        sequence: u16,
        status: u16,
        body: &[u8],
    ) -> Result<(), End> {
        let Some(s) = &mut self.sae else {
            if algorithm == ALGORITHM_OPEN && sequence == 2 {
                if status != STATUS_SUCCESS {
                    return Err(end(Reason::Refused(status)));
                }
                self.associate(ctx);
            }
            return Ok(());
        };
        if algorithm != ALGORITHM_SAE {
            return Ok(());
        }
        match sequence {
            1 if status == STATUS_TOKEN_REQUIRED && s.keys.is_none() => {
                // Group, then the token as it is or in its element.
                let Some(rest) = body.get(2..) else {
                    return Ok(());
                };
                let token = if s.hash_to_element {
                    elements::find_ext(rest, id::EXT_TOKEN_CONTAINER)
                } else {
                    Some(rest)
                };
                match token {
                    Some(t)
                        if !t.is_empty()
                            && t.len() <= MOST_TOKEN
                            && t != s.token
                            && s.tokens < MOST_TOKENS =>
                    {
                        s.tokens += 1;
                        s.token = t.to_vec();
                        self.tries = 0;
                        self.send_auth(ctx.own, ctx.now, ctx.out);
                    }
                    _ => {}
                }
            }
            1 if status == STATUS_UNSUPPORTED_GROUP => {
                return Err(end(Reason::Refused(status)));
            }
            1 if status == STATUS_SUCCESS || status == STATUS_HASH_TO_ELEMENT => {
                if (status == STATUS_HASH_TO_ELEMENT) != s.hash_to_element {
                    return Ok(());
                }
                // Its commit again: our confirm was lost. Anybody can send
                // one, so it neither gains time nor more than the tries.
                if s.keys.is_some() {
                    if body.get(2..98) == Some(&s.theirs[..]) && self.tries < TRIES {
                        let deadline = self.deadline;
                        self.send_auth(ctx.own, ctx.now, ctx.out);
                        self.deadline = deadline;
                    }
                    return Ok(());
                }
                let (Some(group), Some(scalar), Some(element)) =
                    (body.get(..2), body.get(2..34), body.get(34..98))
                else {
                    return Ok(());
                };
                if group != sae::GROUP.to_le_bytes() {
                    return Ok(());
                }
                // Numbers that are not allowed come from who knows whom.
                if let Ok(keys) = s.sae.process(scalar, element) {
                    s.keys = Some(keys);
                    s.theirs = [scalar, element].concat();
                    self.tries = 0;
                    self.send_auth(ctx.own, ctx.now, ctx.out);
                }
            }
            2 => {
                let Some(keys) = &s.keys else { return Ok(()) };
                if status != STATUS_SUCCESS {
                    return Err(end(Reason::WrongPassword));
                }
                // A wrong one may be forged: the real one can still come,
                // and if none does, that is the answer.
                if s.sae.check_confirm(keys, body).is_err() {
                    return Ok(());
                }
                self.pmk = Some(keys.pmk.clone());
                self.associate(ctx);
            }
            // Refusals of a commit; the token case is above.
            1 if s.keys.is_none() => return Err(end(Reason::Refused(status))),
            _ => {}
        }
        Ok(())
    }

    fn associated(
        &mut self,
        ctx: &mut Context<'_>,
        aid: u16,
        capability: u16,
        ies: &[u8],
    ) -> Result<(), End> {
        ctx.out.push(Action::Associated {
            aid,
            capability,
            ies: ies.to_vec(),
            protected_management: self.pmf,
        });
        let Some(akm) = self.akm else {
            self.up(ctx.now, ctx.out);
            return Ok(());
        };
        let Some(pmk) = self.pmk.take() else {
            return Err(abort(Reason::PasswordNeeded));
        };
        // SAE is over: its secrets are not needed any more.
        self.sae = None;
        self.supplicant = Some(Supplicant::new(Config {
            akm,
            pmf: self.pmf,
            pmk,
            ap: self.bssid,
            own: ctx.own,
            ap_rsn: self.ap_rsn.clone(),
            ap_rsnx: self.ap_rsnx.clone(),
            own_elements: self.security.clone(),
        }));
        self.phase = Phase::Handshake;
        self.deadline = ctx.now.saturating_add(HANDSHAKE_MS);
        Ok(())
    }

    fn up(&mut self, now: u64, out: &mut Actions) {
        self.phase = Phase::Up(Link::new(now, self.interval));
        out.push(Action::Up);
    }

    pub fn eapol(
        &mut self,
        bytes: &[u8],
        random: &mut dyn FnMut(&mut [u8]) -> bool,
        now: u64,
        out: &mut Actions,
    ) -> Result<(), End> {
        if !matches!(self.phase, Phase::Handshake | Phase::Up(_)) {
            return Ok(());
        }
        let Some(supplicant) = &mut self.supplicant else {
            return Ok(());
        };
        let results = supplicant.handle(bytes, random).map_err(|e| {
            abort(match e {
                HandshakeError::Downgrade => Reason::Downgrade,
                HandshakeError::NoRandom => Reason::NoRandom,
            })
        })?;
        let mut complete = false;
        for result in results {
            out.push(match result {
                Out::Send(frame) => Action::SendEapol(frame),
                Out::Pairwise(key) => Action::InstallKey {
                    kind: KeyKind::Pairwise,
                    index: 0,
                    key,
                    rsc: 0,
                },
                Out::Group { index, key, rsc } => Action::InstallKey {
                    kind: KeyKind::Group,
                    index: index.into(),
                    key,
                    rsc,
                },
                Out::Integrity { index, key, ipn } => {
                    if let Some(slot) = self.integrity.get_mut(usize::from(index & 1)) {
                        *slot = Some(crate::bip::GroupKey {
                            index,
                            key: key.clone(),
                            ipn,
                        });
                    }
                    Action::InstallKey {
                        kind: KeyKind::Integrity,
                        index,
                        key,
                        rsc: ipn,
                    }
                }
                Out::Complete => {
                    complete = true;
                    continue;
                }
            });
        }
        if complete {
            self.up(now, out);
        }
        Ok(())
    }

    /// The access point says in its beacon that it will move.
    fn switch_announced(&mut self, ctx: &mut Context<'_>, ies: &[u8]) -> Result<(), End> {
        let Some(csa) = elements::find(ies, id::CHANNEL_SWITCH).and_then(elements::channel_switch)
        else {
            return Ok(());
        };
        let five = self.block.primary_mhz > 4000;
        let target =
            channel::mhz_of(csa.number, five).and_then(|mhz| channel::allowed(ctx.channels, mhz));
        let Some(target) = target else {
            return Err(abort(Reason::ForbiddenChannel));
        };
        if target.mhz == self.block.primary_mhz {
            return Ok(());
        }
        // With what the network says about power there.
        let target = Channel {
            max_dbm: power(ies, target),
            ..target
        };
        if let Phase::Up(link) = &mut self.phase {
            link.switch_at(target, csa.count, ctx.now);
        }
        self.switch_due(ctx);
        Ok(())
    }

    fn switch_due(&mut self, ctx: &mut Context<'_>) {
        let Phase::Up(link) = &mut self.phase else {
            return;
        };
        let Some(target) = link.switch_due(ctx.now) else {
            return;
        };
        // The width is not known there: 20 MHz always works.
        self.block = Block {
            primary_mhz: target.mhz,
            width: channel::Width::Mhz20,
            center_mhz: target.mhz,
        };
        self.max_dbm = self.max_dbm.min(target.max_dbm);
        ctx.out.push(Action::SetChannel {
            channel: self.block,
            max_dbm: self.max_dbm,
        });
        // Beacons are not signed: with management protection the access
        // point has to answer on the new channel, or the link ends.
        if self.pmf {
            link.confirm_move(ctx, self.bssid);
        }
    }

    pub fn tick(&mut self, ctx: &mut Context<'_>) -> Result<(), End> {
        if let Phase::Up(_) = self.phase {
            self.switch_due(ctx);
            let Phase::Up(link) = &mut self.phase else {
                return Ok(());
            };
            // A channel that may only be listened on gets no probe either.
            let may_probe =
                channel::allowed(ctx.channels, self.block.primary_mhz).is_some_and(|c| !c.passive);
            return link.tick(ctx, self.bssid, &self.ssid, may_probe);
        }
        if ctx.now < self.deadline {
            return Ok(());
        }
        match self.phase {
            Phase::Auth if self.tries < TRIES => self.send_auth(ctx.own, ctx.now, ctx.out),
            Phase::Assoc if self.tries < TRIES => self.send_assoc(ctx),
            Phase::Auth => {
                // Its commit came and its confirm never did: the password.
                let confirming = self.sae.as_ref().is_some_and(|s| s.keys.is_some());
                return Err(abort(if confirming {
                    Reason::WrongPassword
                } else {
                    Reason::NoAnswer
                }));
            }
            Phase::Handshake => {
                let refused = self
                    .supplicant
                    .as_ref()
                    .is_some_and(Supplicant::waiting_for_m3);
                return Err(abort(if refused {
                    Reason::WrongPassword
                } else {
                    Reason::NoAnswer
                }));
            }
            _ => return Err(abort(Reason::NoAnswer)),
        }
        Ok(())
    }
}
