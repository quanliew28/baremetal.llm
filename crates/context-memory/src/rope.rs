//! Rotary positions at any distance. The angle is reduced in `f64` before its
//! sine is taken, so position ten million is as exact as position ten.

use alloc::vec::Vec;

use crate::{try_vec, ContextError};

/// Which dimensions make a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairLayout {
    /// `(2i, 2i + 1)`.
    Interleaved,
    /// `(i, i + dims / 2)`.
    Halves,
}

/// Rotary frequencies of one attention layer.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeSpec {
    pub layout: PairLayout,
    /// Radians per position, one per rotated pair. Dimensions past
    /// `2 * freqs.len()` pass through.
    pub freqs: Vec<f64>,
}

impl RopeSpec {
    /// `freq[i] = step^i`, divided by `divisors[i]` where given.
    pub fn geometric(
        layout: PairLayout,
        dims: usize,
        step: f64,
        divisors: &[f32],
    ) -> Result<Self, ContextError> {
        if !dims.is_multiple_of(2) || !step.is_finite() || step <= 0.0 {
            return Err(ContextError::Invalid("rope frequencies"));
        }
        let mut freqs: Vec<f64> = try_vec(dims / 2)?;
        let mut f = 1.0f64;
        for (i, slot) in freqs.iter_mut().enumerate() {
            *slot = f / divisors.get(i).map_or(1.0, |d| f64::from(*d));
            f *= step;
        }
        Ok(Self { layout, freqs })
    }

    pub fn dims(&self) -> usize {
        self.freqs.len() * 2
    }

    /// Fills `cos` and `sin` (one per pair) for a turn by `pos` positions,
    /// which may be negative or fractional.
    pub fn turn(&self, pos: f64, cos: &mut [f32], sin: &mut [f32]) {
        for ((f, c), s) in self.freqs.iter().zip(cos).zip(sin) {
            let (sn, cs) = sin_cos(pos * f);
            *c = cs as f32;
            *s = sn as f32;
        }
    }

    /// Turns one head's vector in place.
    pub fn apply(&self, v: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = self.freqs.len();
        for i in 0..half {
            let (a, b) = match self.layout {
                PairLayout::Interleaved => (2 * i, 2 * i + 1),
                PairLayout::Halves => (i, i + half),
            };
            let (x, y) = (v[a], v[b]);
            v[a] = x * cos[i] - y * sin[i];
            v[b] = x * sin[i] + y * cos[i];
        }
    }
}

/// Sine and cosine of any finite angle, to about 1e-15 plus the rounding of
/// the reduction (`|x| * 1e-16`).
pub fn sin_cos(x: f64) -> (f64, f64) {
    const TAU: f64 = core::f64::consts::TAU;
    const QUARTER: f64 = core::f64::consts::FRAC_PI_2;
    if !x.is_finite() {
        return (0.0, 1.0);
    }
    let r = x % TAU;
    let q = r / QUARTER;
    let n = (if q >= 0.0 { q + 0.5 } else { q - 0.5 }) as i64;
    let t = r - n as f64 * QUARTER;
    let t2 = t * t;
    // Taylor series; |t| <= pi/4 leaves the next terms under 1e-16.
    let (mut s, mut c) = (0.0f64, 0.0f64);
    let mut k = 9i32;
    while k >= 1 {
        let d = f64::from(2 * k);
        s = (1.0 + s) * (-t2 / (d * (d + 1.0)));
        c = (1.0 + c) * (-t2 / (d * (d - 1.0)));
        k -= 1;
    }
    let (s, c) = (t * (1.0 + s), 1.0 + c);
    match n.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sin_cos_matches_std_near_and_far() {
        for i in -20_000i32..20_000 {
            let x = f64::from(i) * 0.37 + f64::from(i % 7) * 1e5;
            let (s, c) = sin_cos(x);
            assert!(
                (s - x.sin()).abs() < 1e-9 && (c - x.cos()).abs() < 1e-9,
                "{x}"
            );
        }
        assert_eq!(sin_cos(f64::NAN), (0.0, 1.0));
    }

    #[test]
    fn turning_back_undoes_a_turn_and_turns_add_up() {
        for layout in [PairLayout::Interleaved, PairLayout::Halves] {
            let r = RopeSpec::geometric(layout, 8, 0.1, &[]).unwrap();
            let v: Vec<f32> = (0..10).map(|i| i as f32 - 4.5).collect();
            let (mut c, mut s) = ([0f32; 4], [0f32; 4]);
            let turned = |v: &[f32], p: f64, c: &mut [f32], s: &mut [f32]| {
                let mut v = v.to_vec();
                r.turn(p, c, s);
                r.apply(&mut v, c, s);
                v
            };
            let far = turned(&v, 9_000_000.0, &mut c, &mut s);
            let back = turned(&far, -9_000_000.0, &mut c, &mut s);
            let steps = turned(
                &turned(&v, 8_999_000.0, &mut c, &mut s),
                1000.0,
                &mut c,
                &mut s,
            );
            for i in 0..10 {
                assert!((back[i] - v[i]).abs() < 1e-5);
                assert!((steps[i] - far[i]).abs() < 1e-5);
            }
            assert_eq!(&far[8..], &v[8..]);
        }
    }
}
