//! Changing the sample rate: a windowed-sinc polyphase filter, and straight
//! lines between samples as the reference.

use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use crate::RATES;

/// Zero crossings of the sinc on each side.
const HALF: u64 = 32;
/// The cutoff as a part of the lower Nyquist frequency.
const ROLLOFF: f64 = 0.92;
/// Shape of the Kaiser window.
const BETA: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Sinc,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResampleError {
    Unsupported,
    NoMemory,
}

pub struct Resampler {
    /// The rates divided by what they share: `up` out for every `down` in.
    up: u64,
    down: u64,
    taps: usize,
    /// `[phase][tap]`, `up` phases.
    table: Vec<f32>,
    /// The last `taps` samples, twice over, so that they are always in a row.
    history: Vec<f32>,
    taken: u64,
    given: u64,
}

impl core::fmt::Debug for Resampler {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Resampler")
            .field("up", &self.up)
            .field("down", &self.down)
            .field("taps", &self.taps)
            .finish_non_exhaustive()
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// `sin` by its series, after bringing `x` to within pi of zero.
fn sin(x: f64) -> f64 {
    let turns = x / TAU;
    let x = x - (turns + if turns < 0.0 { -0.5 } else { 0.5 }) as i64 as f64 * TAU;
    let (x2, mut term, mut sum) = (x * x, x, x);
    for k in 1..14 {
        term *= -x2 / f64::from(2 * k * (2 * k + 1));
        sum += term;
    }
    sum
}

/// The Bessel function I0 of the root of `square`.
fn bessel(square: f64) -> f64 {
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..40 {
        term *= square / 4.0 / f64::from(k * k);
        sum += term;
    }
    sum
}

/// Whether sound at `from` can be made into `to`.
pub fn supported(from: u32, to: u32) -> bool {
    (RATES.contains(&from) && (to == 16_000 || to == from)) || (from, to) == (24_000, 48_000)
}

impl Resampler {
    /// Any of [`RATES`] to 16 kHz, 24 to 48 kHz, or a rate to itself.
    pub fn new(from: u32, to: u32, method: Method) -> Result<Self, ResampleError> {
        if !supported(from, to) {
            return Err(ResampleError::Unsupported);
        }
        let shared = gcd(u64::from(from), u64::from(to));
        let (up, down) = (u64::from(to) / shared, u64::from(from) / shared);
        // Copying needs one tap; a filter going down needs more of them.
        let taps = match method {
            _ if from == to => 1,
            Method::Linear => 2,
            Method::Sinc => 2 * (HALF * down.max(up)).div_ceil(up) as usize,
        };
        let mut table = Vec::new();
        table
            .try_reserve_exact(up as usize * taps)
            .map_err(|_| ResampleError::NoMemory)?;
        let cutoff = ROLLOFF * (up as f64 / down as f64).min(1.0);
        for phase in 0..up {
            let part = phase as f64 / up as f64;
            match method {
                _ if from == to => table.push(1.0),
                Method::Linear => table.extend([(1.0 - part) as f32, part as f32]),
                Method::Sinc => sinc_phase(&mut table, taps, part, cutoff),
            }
        }
        let mut history = Vec::new();
        history
            .try_reserve_exact(2 * taps)
            .map_err(|_| ResampleError::NoMemory)?;
        history.resize(2 * taps, 0.0);
        Ok(Self {
            up,
            down,
            taps,
            table,
            history,
            taken: 0,
            given: 0,
        })
    }

    /// Input samples that must follow a sample before its output comes.
    pub fn latency(&self) -> usize {
        self.taps / 2
    }

    /// Bytes of the table and the history.
    pub fn memory(&self) -> usize {
        (self.table.len() + self.history.len()) * size_of::<f32>()
    }

    /// Outputs that `input` samples make in all, after `finish`.
    pub fn output_len(&self, input: u64) -> u64 {
        input.saturating_mul(self.up).div_ceil(self.down)
    }

    /// Takes a piece of any size and gives `out` what it completes.
    pub fn process(&mut self, input: &[f32], mut out: impl FnMut(f32)) {
        for &sample in input {
            self.push(sample, u64::MAX, &mut out);
            self.taken += 1;
        }
    }

    /// The input has ended: gives the rest and starts afresh.
    pub fn finish(&mut self, mut out: impl FnMut(f32)) {
        let end = self.output_len(self.taken);
        while self.given < end {
            self.push(0.0, end, &mut out);
            self.taken += 1;
        }
        self.reset();
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
        self.taken = 0;
        self.given = 0;
    }

    fn push(&mut self, sample: f32, end: u64, out: &mut impl FnMut(f32)) {
        let taps = self.taps;
        let slot = (self.taken % taps as u64) as usize;
        self.history[slot] = sample;
        self.history[slot + taps] = sample;
        let window = &self.history[slot + 1..slot + 1 + taps];
        // Output `n` sits at input `n * down / up`, in the middle of its taps.
        while self.given < end && self.given * self.down / self.up + taps as u64 / 2 <= self.taken {
            let phase = (self.given * self.down % self.up) as usize;
            let row = &self.table[phase * taps..(phase + 1) * taps];
            out(row.iter().zip(window).map(|(a, b)| a * b).sum());
            self.given += 1;
        }
    }
}

/// The taps of one phase, scaled so that a constant stays as it is.
fn sinc_phase(table: &mut Vec<f32>, taps: usize, part: f64, cutoff: f64) {
    let half = taps as f64 / 2.0;
    let start = table.len();
    let mut sum = 0.0;
    let value = |tap: usize| {
        // How far this tap's sample is from the output.
        let at = tap as f64 - (half - 1.0) - part;
        let inside = 1.0 - (at / half) * (at / half);
        if inside < 0.0 {
            return 0.0;
        }
        let x = PI * cutoff * at;
        let sinc = if x.abs() < 1e-9 { 1.0 } else { sin(x) / x };
        sinc * bessel(BETA * BETA * inside)
    };
    for tap in 0..taps {
        sum += value(tap);
    }
    for tap in 0..taps {
        table.push((value(tap) / sum) as f32);
    }
    debug_assert_eq!(table.len() - start, taps);
}
