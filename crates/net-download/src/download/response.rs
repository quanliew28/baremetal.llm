//! What the server's answers mean.

use super::{keep_start, Download, Kind, Notice, Offer, Reason, State, Why, RECORD_STEP};
use crate::record::unhex;
use alloc::string::String;
use file_share::Volume;
use net_http::redirect::is_redirect;
use net_http::{Error, Exchange, Head, Protocol, Watch};

/// The strong `ETag`, else `Last-Modified`, else nothing.
fn identity(head: &Head) -> &str {
    head.strong_etag()
        .or_else(|| head.header("last-modified"))
        .filter(|v| v.len() <= 256)
        .unwrap_or("")
}

/// What Hugging Face says of a file it keeps elsewhere.
fn linked(head: &Head, offer: &mut Offer) {
    let size = head.header("x-linked-size").and_then(|v| v.parse().ok());
    let tag = head.header("x-linked-etag").map(|t| t.trim_matches('"'));
    let sha256 = tag
        .filter(|t| !t.bytes().any(|b| b.is_ascii_uppercase()))
        .and_then(unhex);
    if size.is_some() {
        offer.size = size;
        offer.sha256 = sha256;
    }
}

impl Download {
    pub(super) fn head(&mut self, volume: &mut dyn Volume, now: u64) {
        let Some(link) = self.link.as_mut() else {
            return;
        };
        let Some(head) = link.exchange.head() else {
            return;
        };
        let status = head.status;
        let own = self
            .url
            .as_ref()
            .is_some_and(|u| u.same_origin(&link.request.url));
        if own && matches!(link.kind, Kind::Probe) {
            linked(head, &mut self.offer);
        }
        if is_redirect(status) {
            let next = link
                .redirects
                .follow(&link.request, head)
                .and_then(|request| Ok((Exchange::new(&request)?, request)));
            match next {
                Ok((exchange, request)) => {
                    self.next_id = self.next_id.wrapping_add(1);
                    link.id = self.next_id;
                    link.exchange = exchange;
                    link.request = request;
                    link.watch = Some(Watch::new(self.timeouts, now));
                }
                Err(error) => self.fail(Reason::Http(error)),
            }
            return;
        }
        let after = head.retry_after_ms(None);
        match (status, matches!(link.kind, Kind::Probe)) {
            (200 | 206, true) => self.probed(volume, now),
            (200 | 206, false) => self.answered(volume, now),
            (401 | 403, _) if own => self.fail(Reason::Gated(status)),
            (416, false) => self.again(volume, Why::Changed, now),
            _ => self.lost_after(volume, Error::Status(status), after, now),
        }
    }

    /// The answer to the question of size and identity.
    fn probed(&mut self, volume: &mut dyn Volume, now: u64) {
        let Some(head) = self.link.as_ref().and_then(|l| l.exchange.head()) else {
            return;
        };
        let (size, ranges) = if head.status == 206 {
            (head.content_range().and_then(|r| r.total), true)
        } else {
            (head.length().ok().flatten(), false)
        };
        let identity = String::from(identity(head));
        self.link = None;
        let Some(size) = size else {
            return self.fail(Reason::NoSize);
        };
        if self.offer.size.is_some_and(|offered| offered != size) {
            return self.fail(Reason::WrongSize);
        }
        if let Some(sha256) = self.offer.sha256 {
            match self.wanted {
                Some((wanted, origin)) if origin != super::Origin::SameServer => {
                    if wanted != sha256 {
                        return self.fail(Reason::Conflict);
                    }
                }
                _ => self.wanted = Some((sha256, super::Origin::SameServer)),
            }
        }
        self.size = Some(size);
        self.identity = identity;
        self.ranges = ranges;
        self.ready(volume, now);
    }

    /// The head of an answer that carries the file or the rest of it.
    fn answered(&mut self, volume: &mut dyn Volume, now: u64) {
        let Some(link) = self.link.as_ref() else {
            return;
        };
        let (Some(head), Kind::Body { from, .. }) = (link.exchange.head(), &link.kind) else {
            return;
        };
        let from = *from;
        let size = self.size.unwrap_or(0);
        let seen = identity(head);
        let same = seen.is_empty() || seen == self.identity;
        let length = head.length().ok().flatten();
        let range = head.content_range();
        if head.status == 206 {
            let Some(range) = range.filter(|_| from > 0) else {
                return self.broke(volume, Error::Protocol(Protocol::BadRange), now);
            };
            if range.total != Some(size) || !same {
                return self.again(volume, Why::Changed, now);
            }
            let end = range.end.saturating_add(1);
            if range.start != from || length.is_some_and(|l| l != end - from) {
                return self.again(volume, Why::Unverified, now);
            }
            self.expect(from, end);
            return;
        }
        // All of it, from the first byte: never appended.
        if length.is_some_and(|l| l != size) || seen != self.identity {
            return self.again(volume, Why::Changed, now);
        }
        if from > 0 {
            self.ranges = false;
            self.start_over(volume, Why::NoRange);
            if !self.active() || !self.ensure_write(volume) {
                return;
            }
        }
        self.expect(0, size);
    }

    fn expect(&mut self, from: u64, end: u64) {
        if let Some(link) = self.link.as_mut() {
            link.kind = Kind::Body { from, end };
        }
    }

    /// Throws away what is there and asks anew.
    fn again(&mut self, volume: &mut dyn Volume, why: Why, now: u64) {
        self.link = None;
        self.start_over(volume, why);
        if self.active() {
            self.auto = true;
            self.ask(now);
        }
    }

    pub(super) fn start_over(&mut self, volume: &mut dyn Volume, why: Why) {
        self.discard(volume);
        self.notice = Some(Notice::StartedOver(why));
        self.restarts += 1;
        if self.restarts > super::MAX_RESTARTS {
            self.fail(Reason::Unstable);
        }
    }

    pub(super) fn body(&mut self, volume: &mut dyn Volume, piece: &[u8], now: u64) {
        let Some(link) = self.link.as_ref() else {
            return;
        };
        let Kind::Body { end, .. } = link.kind else {
            // The probe's one byte.
            return;
        };
        if self.state != State::Loading {
            return;
        }
        let Some(partial) = self.partial.as_mut() else {
            return;
        };
        let at = partial.hashed;
        if piece.len() as u64 > end.saturating_sub(at) {
            return self.broke(volume, Error::Protocol(Protocol::BadRange), now);
        }
        if let Err(error) = volume.write_at(partial.write, at, piece) {
            self.save(volume);
            return self.fail(Reason::File(error));
        }
        partial.hash.update(piece);
        partial.hashed += piece.len() as u64;
        keep_start(&mut partial.start, at, piece);
        let (hashed, start) = (partial.hashed, partial.start);
        self.retry.reset();
        self.rate.note(now, hashed);
        if at < 8 && !self.looks_right(&start, hashed) {
            self.discard(volume);
            return self.fail(Reason::NotGguf);
        }
        if hashed - self.recorded >= RECORD_STEP {
            self.save(volume);
        }
    }

    /// The end of a response.
    pub(super) fn end(&mut self, volume: &mut dyn Volume, now: u64) {
        let Some(link) = self.link.as_ref() else {
            return;
        };
        let Kind::Body { from, end } = link.kind else {
            return;
        };
        let done = self.partial.as_ref().map_or(0, |p| p.hashed);
        if done < end || done <= from && end > 0 {
            return self.broke(volume, Error::Interrupted, now);
        }
        self.link = None;
        if Some(done) == self.size {
            self.finish(volume);
        } else {
            // A server that sends a part at a time: ask for the next.
            self.save(volume);
            if self.can_resume() {
                self.connect(now, Some(done));
            } else {
                self.fail(Reason::Http(Error::Interrupted));
            }
        }
    }

    /// A GGUF file must begin like one, version 2 or 3.
    pub(super) fn looks_right(&self, start: &[u8; 8], have: u64) -> bool {
        let gguf = self
            .job
            .target
            .get(self.job.target.len().saturating_sub(5)..)
            .is_some_and(|end| end.eq_ignore_ascii_case(".gguf"));
        if !gguf || have < 8 {
            return true;
        }
        let version = u32::from_le_bytes([start[4], start[5], start[6], start[7]]);
        start.starts_with(b"GGUF") && matches!(version, 2 | 3)
    }
}
