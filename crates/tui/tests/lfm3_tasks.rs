//! Writing down, translating and reading, as prompts to the model: what it
//! really gives. HOST TESTED; needs the model files; skipped in debug builds.
//! The survey, with the synthetic voices' clips if there are any:
//! `BMLLM_SAY_DIR=<dir> cargo test -p tui --release --features cjk --test lfm3_tasks -- --ignored --nocapture`

mod common;

use common::lfm3::{clip, engine, Still};
use tui::engine::{Engine, EngineStep, Media, Picture};
use tui::render::font::glyph;

/// The prompts the companion page sends.
const WRITE_DOWN: &str = "Write down exactly what is said.";
const TO_ENGLISH: &str = "Translate what is said into English.";
const TO_CHINESE: &str = "Translate what is said into Chinese.";
const TO_MALAY: &str = "Translate what is said into Malay.";
const READ: &str = "Read the text in this picture.";

fn ask(engine: &mut dyn Engine, media: Option<Media>, prompt: &str) -> String {
    match media {
        Some(media) => {
            engine.reset();
            engine.start_with(media, prompt, 0).unwrap();
        }
        None => engine.start(prompt, 0).unwrap(),
    }
    let mut text = String::new();
    loop {
        match engine.step(0) {
            EngineStep::Token(t) => text.push_str(&t),
            EngineStep::Done => return text,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
}

/// Lines of black text on white, in the interface's own font, twice its size.
fn sign(lines: &[&str]) -> Picture {
    const SCALE: usize = 2;
    // As wide as the longest line.
    let wide = |line: &&str| -> usize {
        let cells = line.chars().map(|c| {
            let g = glyph(c).bitmap;
            g.width as usize * (SCALE * 32 / g.height.max(1) as usize)
        });
        cells.sum()
    };
    let width = 40 + lines.iter().map(wide).max().unwrap_or(0).max(600);
    let height = 40 + lines.len() * 32 * SCALE;
    let mut rgb = vec![255u8; width * height * 3];
    for (row, line) in lines.iter().enumerate() {
        let mut left = 20;
        for ch in line.chars() {
            let g = glyph(ch).bitmap;
            // The CJK glyphs are smaller than the others.
            let scale = SCALE * 32 / g.height.max(1) as usize;
            for y in 0..g.height as usize * scale {
                for x in 0..g.width as usize * scale {
                    if g.pixel((x / scale) as u32, (y / scale) as u32) {
                        let at = ((20 + row * 32 * SCALE + y) * width + left + x) * 3;
                        if left + x < width && at + 3 <= rgb.len() {
                            rgb[at..at + 3].fill(0);
                        }
                    }
                }
            }
            left += g.width as usize * scale;
        }
    }
    Picture { width, height, rgb }
}

/// The samples of a WAV file made by macOS `say`.
fn said(name: &str) -> Option<Vec<i16>> {
    let dir = std::env::var("BMLLM_SAY_DIR").ok()?;
    let wav = std::fs::read(format!("{dir}/{name}.wav")).ok()?;
    let at = wav.windows(4).position(|w| w == b"data")? + 8;
    let pairs = wav[at..].chunks_exact(2);
    Some(pairs.map(|b| i16::from_le_bytes([b[0], b[1]])).collect())
}

/// What is right today stays right.
#[test]
fn a_clip_is_written_down_and_a_sign_is_read() {
    let Some(mut engine) = engine(4, Still) else {
        return;
    };
    if let Some(samples) = clip("platform.pcm") {
        let text = ask(&mut engine, Some(Media::Sound(samples)), WRITE_DOWN);
        assert!(text.contains("half past nine"), "{text:?}");
    }
    let text = ask(
        &mut engine,
        Some(Media::Picture(sign(&[
            "PLATFORM 4",
            "Trains to the airport",
        ]))),
        READ,
    );
    assert!(
        text.to_uppercase().contains("PLATFORM 4") && text.contains("airport"),
        "{text:?}"
    );
}

#[test]
#[ignore = "a survey"]
fn what_the_model_gives() {
    let Some(mut engine) = engine(4, Still) else {
        return;
    };
    let sounds = [
        ("platform", clip("platform.pcm")),
        ("france", clip("france.pcm")),
        ("say en", said("en")),
        ("say zh", said("zh")),
        ("say ms", said("ms")),
        ("say mixed", said("mix")),
    ];
    for (name, samples) in sounds {
        let Some(samples) = samples else { continue };
        for prompt in [WRITE_DOWN, TO_ENGLISH, TO_CHINESE, TO_MALAY] {
            let text = ask(&mut engine, Some(Media::Sound(samples.clone())), prompt);
            println!("SOUND {name} | {prompt} | {text:?}");
        }
        // The same after it was answered, without sending the sound again.
        let text = ask(
            &mut engine,
            Some(Media::Sound(samples)),
            "Answer what is said.",
        );
        println!("SOUND {name} | answer | {text:?}");
        for prompt in [WRITE_DOWN, TO_CHINESE] {
            let text = ask(&mut engine, None, prompt);
            println!("SOUND {name} | follow-up: {prompt} | {text:?}");
        }
    }
    let signs: [&[&str]; 5] = [
        &["PLATFORM 4", "Trains to the airport"],
        &["Invoice 20931", "Total: RM 1,284.50", "Due 7 March 2027"],
        &["Dilarang merokok di kawasan ini.", "Sila beratur di sini."],
        &[
            "The quick brown fox jumps over",
            "the lazy dog near the river bank",
            "while 37 birds watch in silence.",
        ],
        &["请勿吸烟", "出口在左边"],
    ];
    for lines in signs {
        for prompt in [READ, "Translate the text in this picture into English."] {
            let text = ask(&mut engine, Some(Media::Picture(sign(lines))), prompt);
            println!("PICTURE {lines:?} | {prompt} | {text:?}");
        }
    }
}
