//! How long to wait, and when to try again, by the caller's clock.

use crate::request::Method;
use crate::{Error, Phase};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timeouts {
    pub connect_ms: u64,
    pub first_byte_ms: u64,
    /// Between bytes, either way.
    pub idle_ms: u64,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            connect_ms: 15_000,
            first_byte_ms: 30_000,
            idle_ms: 30_000,
        }
    }
}

/// The timer of one exchange.
#[derive(Clone, Copy, Debug)]
pub struct Watch {
    timeouts: Timeouts,
    phase: Phase,
    since: u64,
}

impl Watch {
    /// The connection is being opened.
    pub fn new(timeouts: Timeouts, now_ms: u64) -> Self {
        Self {
            timeouts,
            phase: Phase::Connect,
            since: now_ms,
        }
    }

    pub fn connected(&mut self, now_ms: u64) {
        (self.phase, self.since) = (Phase::FirstByte, now_ms);
    }

    /// Bytes arrived.
    pub fn received(&mut self, now_ms: u64) {
        (self.phase, self.since) = (Phase::Between, now_ms);
    }

    /// Bytes of the request left: the wait for the answer starts over.
    pub fn sent(&mut self, now_ms: u64) {
        self.since = now_ms;
    }

    pub fn check(&self, now_ms: u64) -> Result<(), Error> {
        let limit = match self.phase {
            Phase::Connect => self.timeouts.connect_ms,
            Phase::FirstByte => self.timeouts.first_byte_ms,
            Phase::Between => self.timeouts.idle_ms,
        };
        if now_ms.saturating_sub(self.since) >= limit {
            return Err(Error::Timeout(self.phase));
        }
        Ok(())
    }
}

/// Bounded, with pauses that double.
#[derive(Clone, Copy, Debug)]
pub struct Retry {
    pub attempts: u32,
    pub base_ms: u64,
    pub max_ms: u64,
    /// The most a server's `Retry-After` can ask for.
    pub after_cap_ms: u64,
    used: u32,
}

impl Default for Retry {
    fn default() -> Self {
        Self {
            attempts: 5,
            base_ms: 1000,
            max_ms: 30_000,
            after_cap_ms: 120_000,
            used: 0,
        }
    }
}

/// Whether the same request could go better later.
pub fn passing(error: &Error) -> bool {
    matches!(
        error,
        Error::Name
            | Error::Refused
            | Error::Timeout(_)
            | Error::NoNetwork
            | Error::Interrupted
            | Error::Status(408 | 429 | 500 | 502 | 503 | 504)
    )
}

impl Retry {
    /// Progress was made: the count starts over.
    pub fn reset(&mut self) {
        self.used = 0;
    }

    /// The pause before the next try, or `None`: give up.
    pub fn next(&mut self, method: Method, error: &Error, after_ms: Option<u64>) -> Option<u64> {
        if !method.repeatable() || !passing(error) || self.used >= self.attempts {
            return None;
        }
        let grown = self
            .base_ms
            .saturating_mul(1u64 << self.used.min(32))
            .min(self.max_ms);
        self.used += 1;
        Some(match after_ms {
            Some(after) => grown.max(after.min(self.after_cap_ms)),
            None => grown,
        })
    }
}

#[cfg(test)]
mod tests;
