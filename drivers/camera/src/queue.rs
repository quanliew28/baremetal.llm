//! A bounded queue of frames that drops the oldest.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

/// Frames held at most.
pub const DEPTH: usize = 2;

pub struct Queue {
    frames: VecDeque<Vec<u8>>,
    dropped: u64,
}

impl core::fmt::Debug for Queue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "Queue({} held, {} dropped)",
            self.frames.len(),
            self.dropped
        )
    }
}

impl Default for Queue {
    fn default() -> Self {
        Self {
            frames: VecDeque::with_capacity(DEPTH),
            dropped: 0,
        }
    }
}

impl Queue {
    /// Takes a buffer to fill: the oldest one if the queue is full.
    pub fn spare(&mut self) -> Vec<u8> {
        if self.frames.len() < DEPTH {
            return Vec::new();
        }
        self.dropped += 1;
        self.frames.pop_front().unwrap_or_default()
    }

    pub fn push(&mut self, frame: Vec<u8>) {
        if self.frames.len() == DEPTH {
            self.frames.pop_front();
            self.dropped += 1;
        }
        self.frames.push_back(frame);
    }

    /// The newest frame; older ones are dropped with it.
    pub fn latest(&mut self) -> Option<Vec<u8>> {
        let newest = self.frames.pop_back()?;
        self.dropped += self.frames.len() as u64;
        self.frames.clear();
        Some(newest)
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}
