//! A bounded ring of mono samples, allocated once.

use alloc::vec::Vec;

/// The most samples a ring holds: a minute at 48 kHz.
pub const MAX_CAPACITY: usize = 60 * 48_000;
/// Breaks in the sound remembered until they are read.
pub const MARKS: usize = 8;

/// What happens to samples that do not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Live sound: the oldest samples make room.
    DropOldest,
    /// A recording: the new samples are not taken.
    Refuse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingError {
    BadSize,
    NoMemory,
}

pub struct Ring {
    data: Vec<f32>,
    rate: u32,
    policy: Policy,
    /// Position of the next sample read, counted since the start.
    read: u64,
    written: u64,
    /// A position and the time its sample arrived.
    anchor: Option<(u64, u64)>,
    marks: [u64; MARKS],
    marked: usize,
    overruns: u64,
    underruns: u64,
    gaps: u64,
}

impl core::fmt::Debug for Ring {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Ring")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .field("overruns", &self.overruns)
            .field("underruns", &self.underruns)
            .field("gaps", &self.gaps)
            .finish_non_exhaustive()
    }
}

impl Ring {
    /// `capacity` in samples, 1 to [`MAX_CAPACITY`]; `rate` is not zero.
    pub fn new(capacity: usize, rate: u32, policy: Policy) -> Result<Self, RingError> {
        if capacity == 0 || capacity > MAX_CAPACITY || rate == 0 {
            return Err(RingError::BadSize);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(capacity)
            .map_err(|_| RingError::NoMemory)?;
        data.resize(capacity, 0.0);
        Ok(Self {
            data,
            rate,
            policy,
            read: 0,
            written: 0,
            anchor: None,
            marks: [0; MARKS],
            marked: 0,
            overruns: 0,
            underruns: 0,
            gaps: 0,
        })
    }

    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    pub fn len(&self) -> usize {
        (self.written - self.read) as usize
    }

    pub fn is_empty(&self) -> bool {
        self.written == self.read
    }

    pub fn free(&self) -> usize {
        self.capacity() - self.len()
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Position of the next sample read.
    pub fn read_position(&self) -> u64 {
        self.read
    }

    /// Position the next sample written will have.
    pub fn write_position(&self) -> u64 {
        self.written
    }

    /// Samples dropped or refused.
    pub fn overruns(&self) -> u64 {
        self.overruns
    }

    /// Reads that asked for more than there was.
    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    /// Breaks marked since the start.
    pub fn gaps(&self) -> u64 {
        self.gaps
    }

    /// Takes `samples` that arrived at `now_ms`. Says how many are now in.
    pub fn push(&mut self, samples: &[f32], now_ms: u64) -> usize {
        let taken = match self.policy {
            Policy::Refuse => &samples[..samples.len().min(self.free())],
            Policy::DropOldest => samples,
        };
        self.overruns += (samples.len() - taken.len()) as u64;
        if taken.is_empty() {
            return 0;
        }
        self.anchor = Some((self.written, now_ms));
        let capacity = self.capacity();
        // Only the last `capacity` samples can stay.
        let skipped = taken.len().saturating_sub(capacity);
        let kept = &taken[skipped..];
        let at = ((self.written + skipped as u64) % capacity as u64) as usize;
        let first = kept.len().min(capacity - at);
        self.data[at..at + first].copy_from_slice(&kept[..first]);
        self.data[..kept.len() - first].copy_from_slice(&kept[first..]);
        self.written += taken.len() as u64;
        let lost = (self.written - self.read).saturating_sub(capacity as u64);
        if lost > 0 {
            self.overruns += lost;
            self.read += lost;
        }
        kept.len()
    }

    /// Fills the front of `out`; says how much of it.
    pub fn pop(&mut self, out: &mut [f32]) -> usize {
        let count = out.len().min(self.len());
        if count < out.len() {
            self.underruns += 1;
        }
        let at = (self.read % self.capacity() as u64) as usize;
        let first = count.min(self.capacity() - at);
        out[..first].copy_from_slice(&self.data[at..at + first]);
        out[first..count].copy_from_slice(&self.data[..count - first]);
        self.read += count as u64;
        count
    }

    /// Drops everything before `position`, as far as there are samples.
    pub fn skip_to(&mut self, position: u64) {
        self.read = position.clamp(self.read, self.written);
    }

    /// The sound before the next sample written does not join what follows.
    pub fn mark_gap(&mut self) {
        self.gaps += 1;
        if self.marked == MARKS {
            self.marks.copy_within(1.., 0);
            self.marked -= 1;
        }
        self.marks[self.marked] = self.written;
        self.marked += 1;
    }

    /// The earliest break not yet taken.
    pub fn next_gap(&self) -> Option<u64> {
        self.marks[..self.marked].first().copied()
    }

    /// Whether there was a break at or before `position`; forgets those.
    pub fn take_gaps(&mut self, position: u64) -> bool {
        let count = self.marks[..self.marked]
            .iter()
            .take_while(|&&mark| mark <= position)
            .count();
        self.marks.copy_within(count..self.marked, 0);
        self.marked -= count;
        count > 0
    }

    /// When the sample at `position` arrived, going by the rate from the last push.
    pub fn time_ms(&self, position: u64) -> Option<u64> {
        let (at, ms) = self.anchor?;
        let off = |samples: u64| samples.saturating_mul(1000) / u64::from(self.rate);
        Some(if position >= at {
            ms.saturating_add(off(position - at))
        } else {
            ms.saturating_sub(off(at - position))
        })
    }

    /// Empties it and wipes the samples. Positions and counts go on.
    pub fn clear(&mut self) {
        self.data.fill(0.0);
        self.read = self.written;
        self.anchor = None;
        self.marked = 0;
    }
}
