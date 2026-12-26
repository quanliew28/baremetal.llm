//! Our side of the four-way handshake and the group key handshake (12.7.6,
//! 12.7.7). A frame that does not prove itself changes nothing, and no key is
//! ever installed a second time.

use alloc::vec::Vec;

use zeroize::Zeroizing;

use crate::eapol::{self, info, KeyFrame};
use crate::elements::{self, id};
use crate::keys::{self, Key, Ptk};
use crate::rsn::Akm;
use crate::Mac;

const KDE: [u8; 3] = [0x00, 0x0f, 0xac];
const KDE_GTK: u8 = 1;
const KDE_IGTK: u8 = 9;

pub(crate) enum Out {
    /// An EAPOL frame for the access point.
    Send(Vec<u8>),
    Pairwise(Key),
    Group {
        index: u8,
        key: Key,
        rsc: u64,
    },
    Integrity {
        index: u16,
        key: Key,
        ipn: u64,
    },
    /// The handshake is over for the first time.
    Complete,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HandshakeError {
    /// What the access point offers now is not what it advertised.
    Downgrade,
    NoRandom,
}

pub(crate) struct Config {
    pub akm: Akm,
    pub pmf: bool,
    pub pmk: Zeroizing<[u8; 32]>,
    pub ap: Mac,
    pub own: Mac,
    /// Elements of the beacon: the RSN element and the extension, if any.
    pub ap_rsn: Vec<u8>,
    pub ap_rsnx: Option<Vec<u8>>,
    /// What our association request said, sent again in message 2.
    pub own_elements: Vec<u8>,
}

struct Installed {
    ptk: Ptk,
    anonce: [u8; 32],
}

pub(crate) struct Supplicant {
    config: Config,
    /// Kept until message 3 proves itself, so that a forged message 1
    /// cannot put the two sides out of step.
    snonce: Option<[u8; 32]>,
    installed: Option<Installed>,
    /// The highest counter of a frame whose MIC was right.
    replay: Option<u64>,
    group: [Option<Key>; 4],
    integrity: [Option<Key>; 2],
    sent_m2: bool,
}

/// The group keys found in a key data field.
struct Keys {
    group: Option<(u8, Key)>,
    integrity: Option<(u16, Key, u64)>,
}

fn group_keys(data: &[u8]) -> Keys {
    let mut found = Keys {
        group: None,
        integrity: None,
    };
    for (kind, body) in elements::each(data) {
        let Some(&[a, b, c, which]) = body.get(..4) else {
            continue;
        };
        let value = body.get(4..).unwrap_or_default();
        if kind != id::VENDOR || [a, b, c] != KDE {
            continue;
        }
        if which == KDE_GTK && value.len() == 18 {
            let index = value.first().map_or(0, |b| b & 3);
            found.group = value.get(2..).and_then(Key::new).map(|key| (index, key));
        } else if which == KDE_IGTK && value.len() == 24 {
            if let (Some(&[low, high]), Some(ipn), Some(key)) = (
                value.get(..2),
                value.get(2..8),
                value.get(8..).and_then(Key::new),
            ) {
                let mut counter = [0; 8];
                counter.iter_mut().zip(ipn).for_each(|(o, b)| *o = *b);
                let index = u16::from_le_bytes([low, high]);
                found.integrity = Some((index, key, u64::from_le_bytes(counter)));
            }
        }
    }
    found
}

impl Supplicant {
    pub fn new(config: Config) -> Self {
        Supplicant {
            config,
            snonce: None,
            installed: None,
            replay: None,
            group: [None, None, None, None],
            integrity: [None, None],
            sent_m2: false,
        }
    }

    pub fn done(&self) -> bool {
        self.installed.is_some()
    }

    /// Message 2 went out and message 3 has not come: the point where a wrong
    /// password shows.
    pub fn waiting_for_m3(&self) -> bool {
        self.sent_m2 && !self.done()
    }

    fn version(&self) -> u16 {
        match self.config.akm {
            Akm::Psk => 2,
            Akm::PskSha256 => 3,
            Akm::Sae => 0,
        }
    }

    pub fn handle(
        &mut self,
        frame: &[u8],
        random: &mut dyn FnMut(&mut [u8]) -> bool,
    ) -> Result<Vec<Out>, HandshakeError> {
        let mut out = Vec::new();
        let Some(f) = eapol::parse(frame) else {
            return Ok(out);
        };
        let ignored = f.info & info::VERSION != self.version()
            || f.info & (info::ERROR | info::REQUEST) != 0
            || f.info & info::ACK == 0
            || self.replay.is_some_and(|last| f.replay <= last);
        if ignored {
            return Ok(out);
        }
        match (f.info & info::PAIRWISE != 0, f.info & info::MIC != 0) {
            (true, false) => self.message_1(&f, random, &mut out)?,
            (true, true) => self.message_3(&f, &mut out)?,
            (false, true) => self.group_1(&f, &mut out),
            (false, false) => {}
        }
        Ok(out)
    }

    fn message_1(
        &mut self,
        f: &KeyFrame<'_>,
        random: &mut dyn FnMut(&mut [u8]) -> bool,
        out: &mut Vec<Out>,
    ) -> Result<(), HandshakeError> {
        let snonce = match self.snonce {
            Some(n) => n,
            None => {
                let mut n = [0; 32];
                if !random(&mut n) {
                    return Err(HandshakeError::NoRandom);
                }
                *self.snonce.insert(n)
            }
        };
        let c = &self.config;
        let ptk = keys::ptk(c.akm, &c.pmk, c.ap, c.own, &f.nonce, &snonce);
        let secure = if self.done() { info::SECURE } else { 0 };
        out.push(Out::Send(self.reply(
            &ptk.kck,
            info::PAIRWISE | secure,
            f.replay,
            snonce,
            &self.config.own_elements,
        )));
        self.sent_m2 = true;
        Ok(())
    }

    fn reply(&self, kck: &Key, bits: u16, replay: u64, nonce: [u8; 32], data: &[u8]) -> Vec<u8> {
        let mut frame = eapol::build(&eapol::Fields {
            info: bits | info::MIC | self.version(),
            key_length: 0,
            replay,
            nonce,
            rsc: 0,
            data,
        });
        let mic = keys::eapol_mic(self.config.akm, kck, &frame);
        eapol::set_mic(&mut frame, &mic);
        frame
    }

    fn proven(&self, kck: &Key, f: &KeyFrame<'_>) -> bool {
        keys::same(
            &keys::eapol_mic(self.config.akm, kck, &f.without_mic()),
            &f.mic,
        )
    }

    fn message_3(&mut self, f: &KeyFrame<'_>, out: &mut Vec<Out>) -> Result<(), HandshakeError> {
        let needed = info::INSTALL | info::SECURE | info::ENCRYPTED;
        if f.info & needed != needed {
            return Ok(());
        }
        let again = self.installed.as_ref().filter(|i| i.anonce == f.nonce);
        let fresh = match (again, self.snonce) {
            (Some(_), _) => None,
            (None, Some(snonce)) => {
                let c = &self.config;
                Some(keys::ptk(c.akm, &c.pmk, c.ap, c.own, &f.nonce, &snonce))
            }
            (None, None) => return Ok(()),
        };
        let Some(ptk) = fresh.as_ref().or(again.map(|i| &i.ptk)) else {
            return Ok(());
        };
        if !self.proven(&ptk.kck, f) {
            return Ok(());
        }
        let Some(data) = keys::unwrap(&ptk.kek, f.data) else {
            return Ok(());
        };
        self.replay = Some(f.replay);
        let rsn = elements::find(&data, id::RSN);
        let rsnx = elements::find(&data, id::RSNX);
        if rsn != elements::find(&self.config.ap_rsn, id::RSN)
            || rsnx != self.config.ap_rsnx.as_deref()
        {
            return Err(HandshakeError::Downgrade);
        }
        let found = group_keys(&data);
        // A message without the keys it must carry is not answered.
        if found.group.is_none() || (self.config.pmf && found.integrity.is_none()) {
            return Ok(());
        }
        // Message 4 goes out before the new key is in the chip.
        out.push(Out::Send(self.reply(
            &ptk.kck,
            info::PAIRWISE | info::SECURE,
            f.replay,
            [0; 32],
            &[],
        )));
        let first = self.installed.is_none();
        if let Some(ptk) = fresh {
            out.push(Out::Pairwise(ptk.tk.clone()));
            self.installed = Some(Installed {
                ptk,
                anonce: f.nonce,
            });
            self.snonce = None;
        }
        self.install(found, f.rsc, out);
        if first {
            out.push(Out::Complete);
        }
        Ok(())
    }

    fn group_1(&mut self, f: &KeyFrame<'_>, out: &mut Vec<Out>) {
        let needed = info::SECURE | info::ENCRYPTED;
        let Some(installed) = &self.installed else {
            return;
        };
        if f.info & needed != needed || !self.proven(&installed.ptk.kck, f) {
            return;
        }
        let Some(data) = keys::unwrap(&installed.ptk.kek, f.data) else {
            return;
        };
        let found = group_keys(&data);
        if found.group.is_none() {
            return;
        }
        out.push(Out::Send(self.reply(
            &installed.ptk.kck,
            info::SECURE,
            f.replay,
            [0; 32],
            &[],
        )));
        self.replay = Some(f.replay);
        self.install(found, f.rsc, out);
    }

    /// Hands over the keys that are not in the chip already.
    fn install(&mut self, found: Keys, rsc: u64, out: &mut Vec<Out>) {
        if let Some((index, key)) = found.group {
            if !self.group.iter().flatten().any(|k| *k == key) {
                if let Some(slot) = self.group.get_mut(usize::from(index)) {
                    *slot = Some(key.clone());
                    out.push(Out::Group { index, key, rsc });
                }
            }
        }
        if let Some((index, key, ipn)) = found.integrity.filter(|_| self.config.pmf) {
            if !self.integrity.iter().flatten().any(|k| *k == key) {
                // Key numbers 4 and 5.
                let slot = usize::from(index).checked_sub(4);
                if let Some(slot) = slot.and_then(|i| self.integrity.get_mut(i)) {
                    *slot = Some(key.clone());
                    out.push(Out::Integrity { index, key, ipn });
                }
            }
        }
    }
}
