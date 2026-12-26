//! A voice conversation with the real model: speech in pieces while the reply
//! is written, stopping it, and what the first sound waits for. HOST TESTED;
//! needs the model files; skipped in debug builds. The long ones:
//! `cargo test -p tui --release --test lfm3_voice -- --ignored --nocapture`

mod common;

use std::time::Instant;

use common::lfm3::{clip, engine, Still};
use platform_hosted::HostClock;
use tui::engine::{Engine, EngineError, EngineStep, Media, StepSignal, WAV_HEAD};

const THREADS: usize = 4;

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// The reply, when its first token came and when it was whole.
fn reply(engine: &mut dyn Engine) -> (String, f64, f64) {
    let began = Instant::now();
    let (mut text, mut first) = (String::new(), None);
    loop {
        match engine.step(0) {
            EngineStep::Token(t) => {
                first.get_or_insert_with(|| ms(began));
                text.push_str(&t);
            }
            EngineStep::Done => return (text, first.unwrap_or(0.0), ms(began)),
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
}

fn speech(engine: &mut dyn Engine, text: &str) {
    let began = Instant::now();
    engine.speak(text).unwrap();
    let mut steps = Vec::new();
    loop {
        let before = Instant::now();
        let step = engine.step(0);
        steps.push(ms(before));
        match step {
            EngineStep::Done => break,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
    let total = ms(began);
    let seconds = (engine.spoken().unwrap().wav.len() - 44) as f64 / 48_000.0;
    // The prompt, the frames, and the last: the frame that ends and the sound.
    let frames = &steps[1..steps.len() - 1];
    let each = frames.iter().sum::<f64>() / frames.len().max(1) as f64;
    println!(
        "speech of {:3} bytes: {seconds:.2} s of sound in {total:.0} ms ({:.2} of its length); prompt {:.0} ms, \
         {} frames of {each:.1} ms, sound {:.0} ms",
        text.len(),
        total / 1e3 / seconds,
        steps[0],
        frames.len(),
        steps[steps.len() - 1],
    );
}

#[test]
#[ignore = "a measurement"]
fn what_the_first_sound_waits_for() {
    let Some(mut engine) = engine(THREADS, HostClock::new()) else {
        return;
    };
    let asked = [
        ("france.pcm", "Answer what is said."),
        ("platform.pcm", "Write down exactly what is said."),
    ];
    for (name, prompt) in asked {
        let Some(samples) = clip(name) else { continue };
        let length = samples.len() as f64 / 16_000.0;
        engine.reset();
        engine.start_with(Media::Sound(samples), prompt, 0).unwrap();
        let (text, first, whole) = reply(&mut engine);
        println!(
            "{name} ({length:.1} s): encoding {:.0} ms, first token {first:.0} ms, whole reply {whole:.0} ms: {text:?}",
            engine.picture_ns().unwrap_or(0) as f64 / 1e6
        );
    }
    engine.reset();
    engine
        .start("Tell me about the Moon in three short sentences.", 0)
        .unwrap();
    let (text, first, whole) = reply(&mut engine);
    println!("text: first token {first:.0} ms, whole reply {whole:.0} ms: {text:?}");
    let first_sentence = text.split_inclusive('.').next().unwrap().to_string();
    // The first use reads the voice.
    speech(&mut engine, "Hello.");
    speech(&mut engine, &first_sentence);
    speech(&mut engine, &text);
    speech(&mut engine, "Yes.");
    for prompt in [
        "Tell me about the Moon in three short sentences.",
        "Give me five short tips for sleeping well, one sentence each.",
    ] {
        in_pieces(&mut engine, prompt);
    }
}

/// When each sentence's sound is there, and the pauses in playing them as they come.
fn in_pieces(engine: &mut dyn Engine, prompt: &str) {
    engine.reset();
    let began = Instant::now();
    engine.start(prompt, 0).unwrap();
    engine.speak_along("").unwrap();
    let (mut pieces, mut samples, mut written) = (Vec::new(), 0, None);
    loop {
        let step = engine.step(0);
        let now = engine
            .spoken()
            .map_or(0, |t| (t.wav.len().saturating_sub(WAV_HEAD)) / 2);
        if now > samples {
            pieces.push((ms(began) / 1e3, (now - samples) as f64 / 24_000.0));
            samples = now;
        }
        if step == EngineStep::Done {
            written.get_or_insert_with(|| ms(began) / 1e3);
            if !engine.speak_resume() {
                break;
            }
        }
        assert!(!matches!(step, EngineStep::Error(_)));
    }
    let (mut end, mut pauses) = (0.0f64, 0.0);
    for (i, &(ready, length)) in pieces.iter().enumerate() {
        if i > 0 {
            pauses += (ready - end).max(0.0);
        }
        end = end.max(ready) + length;
    }
    let shown: Vec<String> = pieces
        .iter()
        .map(|(ready, length)| format!("{ready:.1} s ({length:.1} s long)"))
        .collect();
    println!(
        "{prompt:?}: pieces ready at {}; all made at {:.1} s; reply written at {:.1} s; \
         playing ends at {end:.1} s with {pauses:.2} s of pauses",
        shown.join(", "),
        pieces.last().map_or(0.0, |p| p.0),
        written.unwrap_or(0.0),
    );
}

const TWO: &str = "Say exactly this: The sun is warm. The sea is blue.";
const THREE: &str = "Tell me about the Moon in three short sentences.";

fn wav(engine: &dyn Engine) -> Vec<u8> {
    engine.spoken().map_or_else(Vec::new, |t| t.wav.to_vec())
}

/// Steps to the end. Gives the reply's text, and the sound after each step in
/// which it grew, with that step's number; what was there stays as it was.
fn drain(engine: &mut dyn Engine, grown: &mut Vec<(usize, Vec<u8>)>) -> String {
    let mut text = String::new();
    for step in 0..100_000 {
        let next = engine.step(0);
        let now = wav(engine);
        let before = grown.last().map_or(&[][..], |g| &g.1);
        if now.len() > before.len() {
            if !before.is_empty() {
                // All but the two lengths in the head.
                assert_eq!(now[WAV_HEAD..before.len()], before[WAV_HEAD..]);
            }
            grown.push((step, now));
        }
        match next {
            EngineStep::Token(t) => text.push_str(&t),
            EngineStep::Done => return text,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
    panic!("no end");
}

/// Writes a reply and says it as it comes, then says what is left.
fn say_along(engine: &mut dyn Engine, prompt: &str) -> (String, Vec<(usize, Vec<u8>)>) {
    engine.reset();
    engine.start(prompt, 0).unwrap();
    engine.speak_along("").unwrap();
    let mut grown = Vec::new();
    let text = drain(engine, &mut grown);
    if engine.spoken().unwrap().more {
        assert!(engine.speak_resume());
        assert!(!engine.speak_resume(), "once");
        drain(engine, &mut grown);
    }
    let spoken = engine.spoken().unwrap();
    assert!(!spoken.more && !spoken.cut);
    (text, grown)
}

fn sentences(text: &str) -> usize {
    let mut count = 0;
    let mut splitter = pcm::sentence::Splitter::default();
    splitter.push(text, |_| count += 1);
    splitter.finish(|_| count += 1);
    count
}

#[test]
fn a_reply_is_said_in_pieces_while_it_is_written() {
    let Some(mut engine) = engine(THREADS, Still) else {
        return;
    };
    engine.start(THREE, 0).unwrap();
    let (alone, _, _) = reply(&mut engine);
    let count = sentences(&alone);
    assert!(count >= 2, "{alone:?}");

    let (text, grown) = say_along(&mut engine, THREE);
    // Speaking between the tokens does not change the reply.
    assert_eq!(text, alone);
    // Each sentence once.
    assert_eq!(grown.len(), count, "{text:?}");
    let along = grown.last().unwrap().1.clone();
    // The first is there before the reply is whole: it takes fewer steps.
    assert!(grown[0].0 > 0);

    // Said after it is written, sentence by sentence: the same bytes.
    engine.speak(&text).unwrap();
    let mut after = Vec::new();
    drain(&mut engine, &mut after);
    assert_eq!(after.last().unwrap().1, along);
    assert_eq!(engine.take_spoken().unwrap(), along);
    assert!(engine.spoken().is_none());
    let seconds = (along.len() - WAV_HEAD) as f64 / 48_000.0;
    println!("{count} sentences, {seconds:.2} s of sound: {text:?}");

    // What the model hears in it, two of every three samples.
    let pairs = along[WAV_HEAD..].chunks_exact(2);
    let said: Vec<i16> = pairs.map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let slower = said
        .chunks_exact(3)
        .flat_map(|s| [s[0], ((i32::from(s[1]) + i32::from(s[2])) / 2) as i16]);
    engine.reset();
    engine
        .start_with(
            Media::Sound(slower.collect()),
            "Write down exactly what is said.",
            0,
        )
        .unwrap();
    let (heard, _, _) = reply(&mut engine);
    println!("heard back: {heard:?}");
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect()
    };
    let heard = words(&heard);
    let found = words(&text).iter().filter(|w| heard.contains(w)).count();
    assert!(found * 10 >= words(&text).len() * 8, "{heard:?}");
}

/// Nothing is there, and nothing more comes.
fn silent(engine: &mut dyn Engine) {
    assert!(engine.spoken().is_none());
    assert!(!engine.speak_resume());
    assert_eq!(engine.step(0), EngineStep::Idle);
    assert!(engine.spoken().is_none());
}

/// Steps and ends the reply after `steps` of them; `false`: it ended first.
fn stop_after(engine: &mut dyn Engine, steps: usize) -> bool {
    for _ in 0..steps {
        match engine.step(0) {
            EngineStep::Done if engine.spoken().is_some_and(|t| t.more) => {
                assert!(engine.speak_resume());
            }
            EngineStep::Done => return false,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
    true
}

#[test]
#[ignore = "takes minutes"]
fn stopped_at_every_step() {
    let Some(mut engine) = engine(THREADS, Still) else {
        return;
    };
    let (_, grown) = say_along(&mut engine, TWO);
    let whole = grown.last().unwrap().1.clone();
    let mut steps = 0;
    loop {
        engine.reset();
        engine.start(TWO, 0).unwrap();
        engine.speak_along("").unwrap();
        if !stop_after(&mut engine, steps) {
            break;
        }
        engine.cancel();
        silent(&mut engine);
        steps += 1;
    }
    println!("cancelled after each of {steps} steps");
    // The safety stop and the stop button, between the layers of a step.
    for at in (0..steps).step_by(7) {
        for signal in [StepSignal::Stop, StepSignal::Abort] {
            engine.reset();
            engine.start(TWO, 0).unwrap();
            engine.speak_along("").unwrap();
            if !stop_after(&mut engine, at) {
                continue;
            }
            let step = engine.step_signalled(0, &mut || signal);
            engine.cancel();
            assert!(!matches!(step, EngineStep::Token(_)), "{step:?}");
            silent(&mut engine);
        }
    }
    // And all is as before.
    let (_, again) = say_along(&mut engine, TWO);
    assert_eq!(again.last().unwrap().1, whole);
}

#[test]
#[ignore = "takes minutes"]
fn a_second_question_in_the_middle() {
    let Some(mut engine) = engine(THREADS, Still) else {
        return;
    };
    let (_, grown) = say_along(&mut engine, TWO);
    let other = grown.last().unwrap().1.clone();
    // Stopped with some of the first reply made.
    engine.reset();
    engine.start(THREE, 0).unwrap();
    engine.speak_along("").unwrap();
    while wav(&engine).is_empty() {
        engine.step(0);
    }
    let first = engine.spoken().unwrap().id;
    engine.cancel();
    silent(&mut engine);
    engine.start(TWO, 0).unwrap();
    assert!(engine.spoken().is_none(), "nothing of the old reply");
    engine.speak_along("").unwrap();
    assert_ne!(engine.spoken().unwrap().id, first);
    drain(&mut engine, &mut Vec::new());
    // Asked again without saying the rest of the reply before.
    engine.reset();
    engine.start(THREE, 0).unwrap();
    engine.speak_along("").unwrap();
    drain(&mut engine, &mut Vec::new());
    assert!(engine.spoken().unwrap().more);
    engine.start(TWO, 0).unwrap();
    silent_of_speech(&mut engine);
    // While what is left is being said, nothing else is begun.
    let (_, _) = say_along(&mut engine, TWO);
    assert_eq!(wav(&engine), other);
    engine.speak("One. Two.").unwrap();
    assert_eq!(engine.start(TWO, 0), Err(EngineError::Busy));
    engine.cancel();
    silent(&mut engine);
}

/// A new turn has begun and has no sound.
fn silent_of_speech(engine: &mut dyn Engine) {
    assert!(engine.spoken().is_none() && !engine.speak_resume());
    drain(engine, &mut Vec::new());
    assert!(engine.spoken().is_none());
}

#[test]
#[ignore = "takes minutes"]
fn nothing_is_left_after_100_turns() {
    let Some(mut engine) = engine(THREADS, Still) else {
        return;
    };
    let mut seen = None;
    for turn in 0..100 {
        let (_, grown) = say_along(&mut engine, TWO);
        let sound = engine.take_spoken().unwrap();
        assert_eq!(sound, grown.last().unwrap().1);
        silent(&mut engine);
        let stats = engine.stats();
        let now = (
            sound.len(),
            stats.context_used,
            stats.engine_memory_bytes,
            stats.kv_cache_bytes,
            stats.scratch_bytes,
        );
        assert_eq!(*seen.get_or_insert(now), now, "turn {turn}");
    }
    println!("100 turns, each {:?}", seen.unwrap());
}
