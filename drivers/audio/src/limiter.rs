//! What is allowed out to the loudspeaker. There is no setter for any of it:
//! a caller can give quieter sound, never louder or longer.
//!
//! High-pass (2nd order, 500 Hz) against cone travel, then a gain that only
//! holds the mean power down, then a hard clip of the peaks.

/// The highest sample: -12 dBFS.
pub const PEAK: i16 = 8_231;
/// The highest mean square over a block: -20 dBFS rms.
pub const MEAN_SQUARE: f32 = 3_277.0 * 3_277.0;
/// Samples of a block, 10 ms at 48 kHz.
pub const BLOCK: usize = 480;

/// Butterworth high-pass at 500 Hz for 48 kHz.
const B0: f32 = 0.954_774;
/// Exactly twice `B0`, so that a constant comes out as nothing.
const B1: f32 = -2.0 * B0;
const A1: f32 = -1.907_5;
const A2: f32 = 0.911_596;

#[derive(Debug, Default)]
pub struct Limiter {
    x: [f32; 2],
    y: [f32; 2],
    /// Below 1 after loud sound; comes back slowly.
    gain: f32,
}

impl Limiter {
    pub fn new() -> Self {
        Self {
            gain: 1.0,
            ..Self::default()
        }
    }

    /// Changes at most [`BLOCK`] samples in place; the rest is silenced.
    pub fn block(&mut self, samples: &mut [i16]) {
        let (head, tail) = samples.split_at_mut(samples.len().min(BLOCK));
        tail.fill(0);
        if head.is_empty() {
            return;
        }
        let mut filtered = [0.0f32; BLOCK];
        let mut square = 0.0;
        for (out, &s) in filtered.iter_mut().zip(head.iter()) {
            let x = f32::from(s);
            let y = B0 * x + B1 * self.x[0] + B0 * self.x[1] - A1 * self.y[0] - A2 * self.y[1];
            self.x = [x, self.x[0]];
            self.y = [y, self.y[0]];
            *out = y;
            square += y * y;
        }
        let mean = square / head.len() as f32;
        // Down at once, up by a tenth a block: the power stays at or below the limit.
        let wanted = if mean > MEAN_SQUARE {
            sqrt(MEAN_SQUARE / mean)
        } else {
            1.0
        };
        self.gain = if wanted < self.gain {
            wanted
        } else {
            (self.gain * 1.1).min(wanted)
        };
        for (out, &y) in head.iter_mut().zip(&filtered) {
            *out = (y * self.gain).clamp(-f32::from(PEAK), f32::from(PEAK)) as i16;
        }
    }
}

/// Newton's way, for values in 0..=1; there is no libm here.
fn sqrt(v: f32) -> f32 {
    let mut r = 1.0;
    for _ in 0..20 {
        r = 0.5 * (r + v / r);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    fn wave(amplitude: f32, hz: f32, samples: usize) -> Vec<i16> {
        (0..samples)
            .map(|n| {
                (amplitude * (2.0 * core::f32::consts::PI * hz * n as f32 / 48_000.0).sin()) as i16
            })
            .collect()
    }

    fn run(input: &[i16]) -> Vec<i16> {
        let mut limiter = Limiter::new();
        let mut out = input.to_vec();
        for block in out.chunks_mut(BLOCK) {
            limiter.block(block);
        }
        out
    }

    fn rms(samples: &[i16]) -> f32 {
        let sum: f32 = samples.iter().map(|&s| f32::from(s) * f32::from(s)).sum();
        (sum / samples.len() as f32).sqrt()
    }

    #[test]
    fn full_scale_comes_out_under_the_peak_and_the_power() {
        let out = run(&wave(32_767.0, 2_000.0, 48_000));
        assert!(out.iter().all(|&s| s.unsigned_abs() <= PEAK as u16));
        assert!(rms(&out[4_800..]) <= MEAN_SQUARE.sqrt() * 1.01);
    }

    #[test]
    fn a_square_wave_and_a_step_stay_under_the_peak() {
        let square: Vec<i16> = (0..9_600)
            .map(|n| if n / 24 % 2 == 0 { i16::MAX } else { i16::MIN })
            .collect();
        assert!(run(&square)
            .iter()
            .all(|&s| s.unsigned_abs() <= PEAK as u16));
    }

    #[test]
    fn low_sound_and_a_constant_are_taken_out() {
        let low = run(&wave(3_000.0, 50.0, 48_000));
        assert!(rms(&low[4_800..]) < 40.0);
        let constant = run(&[20_000; 48_000]);
        assert!(constant[4_800..].iter().all(|&s| s.unsigned_abs() < 4));
    }

    #[test]
    fn quiet_speech_band_passes_nearly_unchanged() {
        let input = wave(1_000.0, 2_000.0, 48_000);
        let out = run(&input);
        assert!((rms(&out[4_800..]) / rms(&input[4_800..]) - 1.0).abs() < 0.03);
    }

    #[test]
    fn more_than_a_block_is_silenced() {
        let mut long = [5_000i16; BLOCK + 8];
        Limiter::new().block(&mut long);
        assert_eq!(&long[BLOCK..], &[0; 8]);
    }
}
