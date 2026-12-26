//! The link while it is up: is the access point still there, its questions,
//! block acknowledgements and channel switches.

use super::join::{Context, End};
use super::request::probe_request;
use super::{Action, Reason};
use crate::frame::{self, subtype, words, Category};
use crate::networks::Ssid;
use crate::{Channel, Mac};

/// Beacons missed before the access point is asked whether it is there.
const MISSED_BEACONS: u64 = 10;
const LEAST_SILENCE_MS: u64 = 3_000;
const PROBE_MS: u64 = 1_000;
const QUERY_MS: u64 = 500;
const QUERY_TRIES: u8 = 4;
/// Forged frames must not make us ask without end.
const QUERY_PAUSE_MS: u64 = 10_000;
/// Frames the access point may send before an acknowledgement.
const WINDOW: u16 = 64;

struct Query {
    id: [u8; 2],
    /// Why the link is over if it stays unanswered.
    reason: Reason,
    tries: u8,
    deadline: u64,
}

pub(super) struct Link {
    interval: u16,
    silence_ms: u64,
    heard: u64,
    probed: Option<u64>,
    query: Option<Query>,
    query_after: u64,
    switch: Option<(Channel, u64)>,
}

impl Link {
    pub fn new(now: u64, interval: u16) -> Link {
        Link {
            interval,
            silence_ms: (u64::from(interval) * MISSED_BEACONS).max(LEAST_SILENCE_MS),
            heard: now,
            probed: None,
            query: None,
            query_after: 0,
            switch: None,
        }
    }

    pub fn beacon(&mut self, now: u64) {
        self.heard = now;
        self.probed = None;
    }

    /// Switch after `count` more beacons. Time units are 1024 us.
    pub fn switch_at(&mut self, target: Channel, count: u8, now: u64) {
        let ms = u64::from(count) * u64::from(self.interval) * 1024 / 1000;
        let at = now.saturating_add(ms);
        // A later announcement of the same move does not put it off.
        let kept = self.switch.filter(|(c, t)| *c == target && *t <= at);
        self.switch = kept.or(Some((target, at)));
    }

    pub fn switch_due(&mut self, now: u64) -> Option<Channel> {
        let (target, at) = self.switch?;
        if now < at {
            return None;
        }
        self.switch = None;
        self.heard = now;
        Some(target)
    }

    pub fn next_wake(&self) -> u64 {
        let silence = match self.probed {
            Some(at) => at.saturating_add(PROBE_MS),
            None => self.heard.saturating_add(self.silence_ms),
        };
        let query = self.query.as_ref().map(|q| q.deadline);
        let switch = self.switch.map(|(_, at)| at);
        [query, switch]
            .into_iter()
            .flatten()
            .fold(silence, u64::min)
    }

    /// Asks a protected question (SA Query) after an unsigned claim that we
    /// are not associated.
    pub fn doubt(&mut self, ctx: &mut Context<'_>, bssid: Mac, reason: u16) {
        if self.query.is_some() || ctx.now < self.query_after {
            return;
        }
        self.query_after = ctx.now.saturating_add(QUERY_PAUSE_MS);
        self.ask(ctx, bssid, Reason::SentAway(reason));
    }

    /// After a move that an unsigned beacon asked for: is it really there?
    pub fn confirm_move(&mut self, ctx: &mut Context<'_>, bssid: Mac) {
        self.ask(ctx, bssid, Reason::BeaconLost);
    }

    fn ask(&mut self, ctx: &mut Context<'_>, bssid: Mac, reason: Reason) {
        let mut id = [0; 2];
        if !(ctx.random)(&mut id) {
            return;
        }
        self.query = Some(Query {
            id,
            reason,
            tries: 1,
            deadline: ctx.now.saturating_add(QUERY_MS),
        });
        send_query(ctx, bssid, 0, id);
    }

    pub fn tick(
        &mut self,
        ctx: &mut Context<'_>,
        bssid: Mac,
        ssid: &Ssid,
        may_probe: bool,
    ) -> Result<(), End> {
        let lost = |reason| End {
            reason,
            say_goodbye: false,
        };
        if let Some(q) = &mut self.query {
            if ctx.now >= q.deadline {
                if q.tries >= QUERY_TRIES {
                    return Err(lost(q.reason));
                }
                q.tries += 1;
                q.deadline = ctx.now.saturating_add(QUERY_MS);
                send_query(ctx, bssid, 0, q.id);
            }
        }
        match self.probed {
            Some(at) if ctx.now >= at.saturating_add(PROBE_MS) => {
                return Err(lost(Reason::BeaconLost));
            }
            None if ctx.now >= self.heard.saturating_add(self.silence_ms) => {
                if !may_probe {
                    return Err(lost(Reason::BeaconLost));
                }
                self.probed = Some(ctx.now);
                let mut bytes = probe_request(ctx.own, ssid, false);
                // To this access point only.
                if let Some(to) = bytes.get_mut(4..10) {
                    to.copy_from_slice(&bssid.0);
                }
                if let Some(at) = bytes.get_mut(16..22) {
                    at.copy_from_slice(&bssid.0);
                }
                ctx.out.push(Action::SendFrame {
                    bytes,
                    protect: false,
                });
            }
            _ => {}
        }
        Ok(())
    }
}

fn send_action(ctx: &mut Context<'_>, bssid: Mac, body: &[u8], protect: bool) {
    let bytes = frame::build(subtype::ACTION, bssid, ctx.own, bssid, body);
    ctx.out.push(Action::SendFrame { bytes, protect });
}

/// SA Query: category 8, request 0 or response 1, the transaction.
fn send_query(ctx: &mut Context<'_>, bssid: Mac, action: u8, id: [u8; 2]) {
    send_action(ctx, bssid, &[8, action, id[0], id[1]], true);
}

/// An action frame from our access point. The caller has checked that it was
/// protected if it has to be.
pub(super) fn action(
    ctx: &mut Context<'_>,
    bssid: Mac,
    pmf: bool,
    link: Option<&mut Link>,
    category: Category,
    body: &[u8],
) {
    match (category, body) {
        (Category::SaQuery, &[0, a, b, ..]) if pmf && link.is_some() => {
            send_query(ctx, bssid, 1, [a, b]);
        }
        (Category::SaQuery, &[1, a, b, ..]) => {
            if let Some(link) = link {
                if link.query.as_ref().is_some_and(|q| q.id == [a, b]) {
                    link.query = None;
                    link.heard = ctx.now;
                }
            }
        }
        // ADDBA request: token, parameters, timeout, first number.
        (Category::BlockAck, &[0, token, p0, p1, t0, t1, s0, s1, ..]) => {
            let asked = u16::from_le_bytes([p0, p1]);
            let tid = ((asked >> 2) & 15) as u8;
            // Immediate acknowledgement, and the eight ordinary queues.
            if asked & 2 == 0 || tid > 7 {
                return;
            }
            let window = match asked >> 6 {
                0 => WINDOW,
                n => n.min(WINDOW),
            };
            let ssn = u16::from_le_bytes([s0, s1]) >> 4;
            ctx.out.push(Action::BlockAck {
                tid,
                start: Some((ssn, window)),
            });
            let granted = 2 | (u16::from(tid) << 2) | (window << 6);
            let timeout = u16::from_le_bytes([t0, t1]);
            let mut answer = alloc::vec![3, 1, token];
            answer.extend(words(&[0, granted, timeout]));
            send_action(ctx, bssid, &answer, pmf);
        }
        // DELBA from the side that sends the data.
        (Category::BlockAck, &[2, p0, p1, ..]) => {
            let params = u16::from_le_bytes([p0, p1]);
            let tid = (params >> 12) as u8;
            if params & 0x800 != 0 && tid <= 7 {
                ctx.out.push(Action::BlockAck { tid, start: None });
            }
        }
        _ => {}
    }
}
