mod common;

use common::{tone, Random};
use pcm::vad::{ConfigError, Event, Vad, VadConfig};

const RATE: u32 = 16_000;

fn ms(n: u64) -> u64 {
    n * u64::from(RATE) / 1000
}

fn amplitude(dbfs: f32) -> f32 {
    10f32.powf(dbfs / 20.0)
}

/// Noise at `noise` dBFS with bursts `(start ms, length ms, dBFS)` of a tone.
fn scene(length: u64, noise: f32, bursts: &[(u64, u64, f32)]) -> Vec<f32> {
    let mut out = Random(21).noise(amplitude(noise) * 3f32.sqrt(), ms(length) as usize);
    for &(start, len, level) in bursts {
        let peak = f64::from(amplitude(level)) * 2f64.sqrt();
        let burst = tone(RATE, 440.0, peak, ms(len) as usize);
        for (s, t) in out[ms(start) as usize..].iter_mut().zip(burst) {
            *s += t;
        }
    }
    out
}

fn run(config: VadConfig, sound: &[f32], size: usize) -> Vec<Event> {
    let mut vad = Vad::new(RATE, config).unwrap();
    let mut events = Vec::new();
    for piece in sound.chunks(size) {
        vad.push(piece, |e| events.push(e));
    }
    events
}

fn frames(frame_ms: u32) -> VadConfig {
    VadConfig {
        frame_ms,
        silence_timeout_ms: 0,
        ..VadConfig::default()
    }
}

fn one_utterance(events: &[Event], start: u64, end: u64) {
    let [Event::SpeechStart(a), Event::SpeechEnd(b)] = events else {
        panic!("{events:?}");
    };
    // The pre-roll and post-roll, to within two frames.
    assert!(a.abs_diff(ms(start - 300)) <= ms(80), "{a}");
    assert!(b.abs_diff(ms(end + 200)) <= ms(80), "{b}");
}

#[test]
fn bursts_in_noise_at_several_levels() {
    for frame_ms in [10, 20, 40] {
        for (noise, level) in [
            (-70.0, -40.0),
            (-60.0, -20.0),
            (-50.0, -30.0),
            (-40.0, -25.0),
            (-30.0, -15.0),
        ] {
            let sound = scene(4_000, noise, &[(1_000, 800, level)]);
            one_utterance(&run(frames(frame_ms), &sound, 333), 1_000, 1_800);
        }
    }
}

#[test]
fn too_quiet_or_too_close_to_the_noise() {
    for (noise, level) in [(-90.0, -55.0), (-30.0, -27.0)] {
        let sound = scene(4_000, noise, &[(1_000, 800, level)]);
        assert_eq!(run(frames(20), &sound, 512), [], "{noise} {level}");
    }
}

#[test]
fn two_turns_and_a_short_pause() {
    let sound = scene(
        7_000,
        -60.0,
        // The pause of 300 ms stays inside the first utterance.
        &[
            (1_000, 500, -20.0),
            (1_800, 500, -20.0),
            (4_500, 600, -20.0),
        ],
    );
    let events = run(frames(20), &sound, 160);
    assert_eq!(events.len(), 4, "{events:?}");
    one_utterance(&events[..2], 1_000, 2_300);
    one_utterance(&events[2..], 4_500, 5_100);
}

#[test]
fn keyboard_and_short_bursts_are_nothing() {
    for frame_ms in [10, 20, 40] {
        // Clicks of 5 ms, five a second.
        let clicks: Vec<_> = (0..20).map(|n| (500 + n * 200, 5, -10.0)).collect();
        let sound = scene(5_000, -60.0, &clicks);
        assert_eq!(run(frames(frame_ms), &sound, 480), []);
        let sound = scene(3_000, -60.0, &[(1_000, 40, -15.0)]);
        assert_eq!(run(frames(frame_ms), &sound, 480), []);
    }
}

#[test]
fn keys_after_speech_do_not_hold_it_open() {
    let mut bursts = vec![(1_000, 600, -20.0)];
    bursts.extend((0..20).map(|n| (1_800 + n * 200, 5, -10.0)));
    let events = run(frames(20), &scene(6_000, -60.0, &bursts), 480);
    let [Event::SpeechStart(_), Event::SpeechEnd(end)] = events[..] else {
        panic!("{events:?}");
    };
    assert!(end < ms(2_000), "{end}");
}

#[test]
fn long_silence_is_told_once() {
    let config = VadConfig {
        silence_timeout_ms: 2_000,
        ..VadConfig::default()
    };
    let sound = scene(30_000, -55.0, &[]);
    assert_eq!(run(config, &sound, 1_000), [Event::Silence]);
    // And again after speech.
    let sound = scene(10_000, -55.0, &[(3_000, 500, -20.0)]);
    let events = run(config, &sound, 1_000);
    assert!(matches!(
        events[..],
        [
            Event::Silence,
            Event::SpeechStart(_),
            Event::SpeechEnd(_),
            Event::Silence
        ]
    ));
    assert_eq!(run(config, &vec![0.0; 100_000], 7), [Event::Silence]);
}

#[test]
fn a_noise_that_stays_is_cut_once() {
    let config = VadConfig {
        max_utterance_ms: 3_000,
        ..frames(20)
    };
    let sound = scene(20_000, -60.0, &[(1_000, 19_000, -20.0)]);
    let events = run(config, &sound, 320);
    let [Event::SpeechStart(start), Event::TooLong(end)] = events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(end - start, ms(3_000));
}

#[test]
fn a_pre_roll_does_not_reach_into_the_last_utterance() {
    let config = VadConfig {
        pre_roll_ms: 5_000,
        ..frames(20)
    };
    let sound = scene(6_000, -60.0, &[(500, 500, -20.0), (2_500, 500, -20.0)]);
    let events = run(config, &sound, 100);
    let [Event::SpeechStart(0), Event::SpeechEnd(end), Event::SpeechStart(next), Event::SpeechEnd(_)] =
        events[..]
    else {
        panic!("{events:?}");
    };
    assert_eq!(next, end);
}

#[test]
fn pieces_and_reset() {
    let sound = scene(5_000, -55.0, &[(800, 700, -25.0), (3_000, 300, -20.0)]);
    let whole = run(VadConfig::default(), &sound, usize::MAX);
    for size in [1, 3, 319, 320, 321, 5_000] {
        assert_eq!(run(VadConfig::default(), &sound, size), whole);
    }
    let mut vad = Vad::new(RATE, VadConfig::default()).unwrap();
    for _ in 0..2 {
        let mut events = Vec::new();
        vad.push(&sound, |e| events.push(e));
        assert_eq!(events, whole);
        vad.reset();
    }
    vad.push(&[f32::NAN, f32::INFINITY].repeat(5_000), |_| {});
}

#[test]
fn configurations_are_checked() {
    let d = VadConfig::default();
    let bad = [
        (VadConfig { frame_ms: 30, ..d }, ConfigError::Frame),
        (
            VadConfig {
                stop_ratio: 0.5,
                ..d
            },
            ConfigError::Ratio,
        ),
        (
            VadConfig {
                start_ratio: f32::NAN,
                ..d
            },
            ConfigError::Ratio,
        ),
        (
            VadConfig {
                min_power: 0.0,
                ..d
            },
            ConfigError::Ratio,
        ),
        (
            VadConfig {
                max_utterance_ms: 60_001,
                ..d
            },
            ConfigError::Time,
        ),
        (
            VadConfig {
                post_roll_ms: 800,
                ..d
            },
            ConfigError::Time,
        ),
        (
            VadConfig {
                pre_roll_ms: 10_001,
                ..d
            },
            ConfigError::Time,
        ),
    ];
    for (config, error) in bad {
        assert_eq!(Vad::new(RATE, config).err(), Some(error));
    }
    assert_eq!(Vad::new(11_025, d).err(), Some(ConfigError::Rate));
}

/// The two sounds the repository already has, 16 kHz i16, between silences.
#[test]
fn the_repository_speech_files() {
    for name in ["france", "platform"] {
        let path = format!(
            "{}/../tui/tests/data/{name}.pcm",
            env!("CARGO_MANIFEST_DIR")
        );
        // Public exports omit the two licensed system voices. Exercise
        // the same PCM decoding and timing assertions with synthetic bursts.
        let bytes = match std::fs::read(path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let length = if name == "france" { 900 } else { 1_600 };
                scene(
                    length,
                    -65.0,
                    &[(0, 400, -24.0), (500, length - 500, -18.0)],
                )
                .into_iter()
                .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
                .collect()
            }
            Err(e) => panic!("reading {name}: {e}"),
        };
        let mut sound = scene(1_000, -70.0, &[]);
        sound.extend(
            bytes
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0),
        );
        let end = sound.len() as u64;
        sound.extend(scene(2_000, -70.0, &[]));
        let events = run(frames(20), &sound, 320);
        println!("{name}: speech from {} to {end}: {events:?}", ms(1_000));
        assert!(matches!(
            events[..],
            [Event::SpeechStart(_), .., Event::SpeechEnd(_)]
        ));
        let (Some(Event::SpeechStart(first)), Some(Event::SpeechEnd(last))) =
            (events.first(), events.last())
        else {
            unreachable!();
        };
        assert!(*first <= ms(1_100) && *last + ms(400) >= end && *last <= end + ms(300));
    }
}
