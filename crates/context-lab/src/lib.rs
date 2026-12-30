//! Workloads, scoring and reports for the long-context lab (no_std + alloc).
//!
//! The workloads are our own. They are not RULER, LongBench or any other
//! published set, and their numbers cannot be compared with those.
//! See `docs/CONTEXT-BENCHMARKS.md`.
#![no_std]
#![deny(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod json;
pub mod report;
pub mod score;
pub mod workload;

/// Said in every output.
pub const DISCLAIMER: &str =
    "Workloads of this project, not RULER or LongBench; not comparable with published scores.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabError {
    /// The text could not be tokenized.
    Tokenize,
    AllocFailed,
    /// The length cannot hold the evidence, or is over [`workload::MAX_LENGTH`].
    Length,
}

impl core::fmt::Display for LabError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Tokenize => "cannot tokenize the workload",
            Self::AllocFailed => "out of memory",
            Self::Length => "the length cannot hold this workload",
        })
    }
}

/// splitmix64: the same seed gives the same workload on every machine.
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Below `n`; 0 when `n` is 0.
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }
}
