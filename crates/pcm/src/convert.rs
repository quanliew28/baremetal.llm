//! Between 16-bit and float samples, stereo to mono, gain.

/// The most gain given: 24 dB.
pub const MAX_GAIN: f32 = 16.0;

pub fn to_f32(sample: i16) -> f32 {
    f32::from(sample) / 32768.0
}

/// Rounds half away from zero and saturates. Not a number is silence.
pub fn to_i16(sample: f32) -> i16 {
    let scaled = sample * 32768.0;
    let half = if scaled < 0.0 { -0.5 } else { 0.5 };
    // A float to int cast saturates, and takes NaN to 0.
    if scaled.is_nan() {
        0
    } else {
        (scaled + half) as i16
    }
}

/// Converts as many samples as both slices hold.
pub fn i16_to_f32(from: &[i16], to: &mut [f32]) -> usize {
    for (out, &s) in to.iter_mut().zip(from) {
        *out = to_f32(s);
    }
    from.len().min(to.len())
}

/// Converts as many samples as both slices hold.
pub fn f32_to_i16(from: &[f32], to: &mut [i16]) -> usize {
    for (out, &s) in to.iter_mut().zip(from) {
        *out = to_i16(s);
    }
    from.len().min(to.len())
}

/// Averages left and right of interleaved pairs. Says how many pairs.
pub fn stereo_to_mono(from: &[f32], to: &mut [f32]) -> usize {
    for (out, pair) in to.iter_mut().zip(from.chunks_exact(2)) {
        *out = 0.5 * (pair[0] + pair[1]);
    }
    (from.len() / 2).min(to.len())
}

/// Multiplies by `gain`, held to 0..=[`MAX_GAIN`], and clips at full scale.
pub fn apply_gain(samples: &mut [f32], gain: f32) {
    let gain = if gain.is_nan() {
        1.0
    } else {
        gain.clamp(0.0, MAX_GAIN)
    };
    for s in samples {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}
