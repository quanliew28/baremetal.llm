mod common;

use common::{tone, Random};
use pcm::resample::{supported, Method, ResampleError, Resampler};
use pcm::RATES;
use std::f64::consts::TAU;

const PAIRS: [(u32, u32); 6] = [
    (48_000, 16_000),
    (44_100, 16_000),
    (24_000, 16_000),
    (22_050, 16_000),
    (8_000, 16_000),
    (24_000, 48_000),
];

fn run(r: &mut Resampler, input: &[f32], mut size: impl FnMut() -> usize) -> Vec<f32> {
    let mut out = Vec::new();
    let mut rest = input;
    while !rest.is_empty() {
        let n = size().min(rest.len());
        r.process(&rest[..n], |s| out.push(s));
        rest = &rest[n..];
    }
    r.finish(|s| out.push(s));
    out
}

fn once(from: u32, to: u32, method: Method, input: &[f32]) -> Vec<f32> {
    let mut r = Resampler::new(from, to, method).unwrap();
    run(&mut r, input, || usize::MAX)
}

/// The middle, away from the ends.
fn middle(s: &[f32]) -> &[f32] {
    &s[s.len() / 8..s.len() - s.len() / 8]
}

fn rms(s: &[f32]) -> f64 {
    (s.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / s.len() as f64).sqrt()
}

/// Amplitude of the part of `s` at `hz`.
fn at(s: &[f32], rate: u32, hz: f64) -> f64 {
    let (mut re, mut im) = (0.0, 0.0);
    // A window keeps other tones out.
    for (n, &x) in s.iter().enumerate() {
        let w = 0.5 - 0.5 * (TAU * n as f64 / s.len() as f64).cos();
        let phase = TAU * hz * n as f64 / f64::from(rate);
        re += w * f64::from(x) * phase.cos();
        im += w * f64::from(x) * phase.sin();
    }
    4.0 * re.hypot(im) / s.len() as f64
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.max(1e-12).log10()
}

/// Gain in dB of a tone of `hz` going through.
fn gain(from: u32, to: u32, method: Method, hz: f64) -> f64 {
    let out = once(from, to, method, &tone(from, hz, 0.5, from as usize / 4));
    db(rms(middle(&out)) / (0.5 / 2f64.sqrt()))
}

#[test]
fn pairs() {
    assert!(RATES
        .iter()
        .all(|&r| supported(r, 16_000) && supported(r, r)));
    for (from, to) in [(16_000, 48_000), (48_000, 24_000), (11_025, 16_000), (0, 0)] {
        assert_eq!(
            Resampler::new(from, to, Method::Sinc).err(),
            Some(ResampleError::Unsupported)
        );
    }
}

#[test]
fn counts_are_exact() {
    for (from, to) in PAIRS {
        for method in [Method::Sinc, Method::Linear] {
            let mut r = Resampler::new(from, to, method).unwrap();
            let lengths = (0..60).chain([from as usize, from as usize + 1, 12_345]);
            for n in lengths {
                let want = (n as u64 * u64::from(to)).div_ceil(u64::from(from));
                assert_eq!(r.output_len(n as u64), want);
                let got = run(&mut r, &vec![0.25; n], || 7);
                assert_eq!(got.len() as u64, want, "{from} {to} {n}");
            }
        }
    }
}

#[test]
fn pieces_of_every_size() {
    let mut random = Random(5);
    for (from, to) in PAIRS {
        let input = random.noise(0.5, 3_000);
        for method in [Method::Sinc, Method::Linear] {
            let whole = once(from, to, method, &input);
            let mut r = Resampler::new(from, to, method).unwrap();
            for size in (1..40).chain([97, 441, 1000, 2999]) {
                assert_eq!(run(&mut r, &input, || size), whole, "{from} {size}");
            }
            for _ in 0..20 {
                let got = run(&mut r, &input, || (random.next() % 300) as usize);
                assert_eq!(got, whole);
            }
        }
    }
}

#[test]
fn a_rate_to_itself_copies() {
    let input = Random(9).noise(1.0, 1_000);
    for rate in RATES {
        assert_eq!(once(rate, rate, Method::Sinc, &input), input);
    }
}

#[test]
fn silence_constant_impulse() {
    for (from, to) in PAIRS {
        let silence = once(from, to, Method::Sinc, &vec![0.0; 2_000]);
        assert!(silence.iter().all(|&s| s == 0.0));
        let flat = once(from, to, Method::Sinc, &vec![0.5; 4_000]);
        assert!(middle(&flat).iter().all(|s| (s - 0.5).abs() < 1e-4));
        // An impulse comes out at its own time, with the gain of the rates.
        let mut input = vec![0.0; 2_000];
        input[1_000] = 1.0;
        let out = once(from, to, Method::Sinc, &input);
        let peak = (0..out.len())
            .max_by(|&a, &b| out[a].abs().total_cmp(&out[b].abs()))
            .unwrap();
        let want = 1_000.0 * f64::from(to) / f64::from(from);
        assert!((peak as f64 - want).abs() <= 1.0, "{from} {peak} {want}");
        let sum: f64 = out.iter().map(|&s| f64::from(s)).sum();
        let ratio = f64::from(to) / f64::from(from);
        assert!((sum / ratio - 1.0).abs() < 1e-3, "{from} {sum}");
    }
}

#[test]
fn several_tones_keep_their_levels() {
    let mut input = tone(48_000, 300.0, 0.3, 48_000);
    for (hz, amplitude) in [(1_700.0, 0.2), (5_100.0, 0.1), (11_000.0, 0.2)] {
        for (s, t) in input.iter_mut().zip(tone(48_000, hz, amplitude, 48_000)) {
            *s += t;
        }
    }
    let out = once(48_000, 16_000, Method::Sinc, &input);
    let out = middle(&out);
    for (hz, amplitude) in [(300.0, 0.3), (1_700.0, 0.2), (5_100.0, 0.1)] {
        assert!(db(at(out, 16_000, hz) / amplitude).abs() < 0.05, "{hz}");
    }
    // 11 kHz would fold to 5 kHz.
    assert!(db(at(out, 16_000, 5_000.0) / 0.2) < -75.0);
}

#[test]
fn frequency_response_and_aliasing() {
    for (from, to) in PAIRS {
        let nyquist = f64::from(from.min(to)) / 2.0;
        let mut flat: f64 = 0.0;
        for step in 1..=40 {
            let hz = nyquist * 0.83 * f64::from(step) / 40.0;
            flat = flat.max(gain(from, to, Method::Sinc, hz).abs());
        }
        // Above the output's Nyquist frequency a tone must go; going up,
        // the image of a tone must.
        let mut worst: f64 = -200.0;
        if from > to {
            for step in 0..=40 {
                let low = f64::from(to) / 2.0 * 1.01;
                let hz = low + (f64::from(from) / 2.0 * 0.99 - low) * f64::from(step) / 40.0;
                worst = worst.max(gain(from, to, Method::Sinc, hz));
            }
        } else {
            for step in 1..=40 {
                let hz = nyquist * 0.83 * f64::from(step) / 40.0;
                let out = once(
                    from,
                    to,
                    Method::Sinc,
                    &tone(from, hz, 0.5, from as usize / 4),
                );
                let image = at(middle(&out), to, f64::from(from) - hz);
                worst = worst.max(db(image / 0.5));
            }
        }
        let edge = gain(from, to, Method::Sinc, nyquist * 0.92);
        println!(
            "sinc {from}->{to}: ripple to {:.0} Hz {flat:.4} dB, at {:.0} Hz {edge:.2} dB, \
             worst alias or image {worst:.1} dB",
            nyquist * 0.83,
            nyquist * 0.92
        );
        assert!(flat < 0.05, "{from} {flat}");
        assert!(worst < -75.0, "{from} {worst}");
    }
}

#[test]
fn linear_for_comparison() {
    for hz in [1_000.0, 4_000.0, 7_000.0, 9_000.0, 15_000.0] {
        println!(
            "linear 48000->16000 at {hz} Hz: {:.2} dB; 44100->16000: {:.2} dB",
            gain(48_000, 16_000, Method::Linear, hz),
            gain(44_100, 16_000, Method::Linear, hz)
        );
    }
    for hz in [1_000.0, 2_000.0, 3_500.0] {
        let out = once(8_000, 16_000, Method::Linear, &tone(8_000, hz, 0.5, 8_000));
        let image = at(middle(&out), 16_000, 8_000.0 - hz);
        println!(
            "linear 8000->16000 at {hz} Hz: {:.2} dB, image {:.1} dB",
            db(at(middle(&out), 16_000, hz) / 0.5),
            db(image / 0.5)
        );
    }
    // It does not take out what folds back.
    assert!(gain(48_000, 16_000, Method::Linear, 15_000.0) > -1.0);
}

#[test]
fn a_sweep() {
    // 100 Hz to 20 kHz in two seconds.
    let (rate, count) = (48_000.0, 96_000);
    let slope = (20_000.0 - 100.0) / 2.0;
    let input: Vec<f32> = (0..count)
        .map(|n| {
            let t = n as f64 / rate;
            (0.5 * (TAU * (100.0 * t + 0.5 * slope * t * t)).sin()) as f32
        })
        .collect();
    let out = once(48_000, 16_000, Method::Sinc, &input);
    let level = |from_hz: f64, to_hz: f64| {
        let index = |hz: f64| ((hz - 100.0) / slope * 16_000.0) as usize;
        rms(&out[index(from_hz)..index(to_hz)]) / (0.5 / 2f64.sqrt())
    };
    assert!(db(level(200.0, 6_000.0)).abs() < 0.05);
    assert!(db(level(8_200.0, 19_800.0)) < -70.0);
}

#[test]
fn extremes_do_not_panic() {
    let input = [f32::NAN, f32::INFINITY, f32::MAX, -f32::MAX, 0.0];
    for (from, to) in PAIRS {
        once(from, to, Method::Sinc, &input.repeat(100));
    }
}

/// A figure of the host it runs on, not of the phone:
/// `cargo test -p pcm --release --test resample -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn cost() {
    for (from, to) in PAIRS {
        let input = Random(1).noise(0.5, from as usize * 10);
        for method in [Method::Sinc, Method::Linear] {
            let mut r = Resampler::new(from, to, method).unwrap();
            let mut best = f64::MAX;
            for _ in 0..7 {
                let start = std::time::Instant::now();
                let mut sum = 0.0;
                for block in input.chunks(from as usize / 50) {
                    r.process(block, |s| sum += s);
                }
                r.finish(|s| sum += s);
                std::hint::black_box(sum);
                best = best.min(start.elapsed().as_secs_f64() / 10.0);
            }
            println!(
                "{from}->{to} {method:?}: {:.3} ms per second of sound, {} bytes, latency {:.2} ms",
                best * 1e3,
                r.memory(),
                r.latency() as f64 * 1e3 / f64::from(from)
            );
        }
    }
}
