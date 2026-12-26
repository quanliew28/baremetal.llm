//! Speed over the last seconds.

const SAMPLES: usize = 8;
const EVERY_MS: u64 = 1000;
const WINDOW_MS: u64 = 5000;

/// Times and byte counts, one a second.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rate {
    ring: [(u64, u64); SAMPLES],
    len: usize,
}

impl Rate {
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn note(&mut self, now: u64, bytes: u64) {
        let last = self.ring[..self.len].last();
        if last.is_some_and(|&(t, _)| now < t.saturating_add(EVERY_MS)) {
            return;
        }
        if self.len == SAMPLES {
            self.ring.rotate_left(1);
            self.len -= 1;
        }
        self.ring[self.len] = (now, bytes);
        self.len += 1;
    }

    /// Bytes a second; `None` until there is a second to judge by.
    pub fn per_second(&self, now: u64, bytes: u64) -> Option<u64> {
        let &(since, then) = self.ring[..self.len]
            .iter()
            .find(|(t, _)| now.saturating_sub(*t) <= WINDOW_MS)?;
        let span = now.saturating_sub(since);
        (span >= EVERY_MS).then(|| bytes.saturating_sub(then).saturating_mul(1000) / span)
    }
}
