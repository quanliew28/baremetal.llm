//! Signals made from nothing: no recordings.
#![allow(dead_code)]

use std::f64::consts::TAU;

pub fn tone(rate: u32, hz: f64, amplitude: f64, count: usize) -> Vec<f32> {
    (0..count)
        .map(|n| (amplitude * (TAU * hz * n as f64 / f64::from(rate)).sin()) as f32)
        .collect()
}

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Even noise from -`amplitude` to `amplitude`.
    pub fn noise(&mut self, amplitude: f32, count: usize) -> Vec<f32> {
        (0..count)
            .map(|_| ((self.next() % 20_001) as f32 / 10_000.0 - 1.0) * amplitude)
            .collect()
    }
}
