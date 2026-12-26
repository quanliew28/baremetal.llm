mod common;

use common::Random;
use pcm::sentence::{Splitter, MIN_PIECE};

fn pieces(longest: usize, text: &str, mut size: impl FnMut() -> usize) -> Vec<String> {
    let mut splitter = Splitter::new(longest);
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut at = size().clamp(1, rest.len());
        while !rest.is_char_boundary(at) {
            at += 1;
        }
        splitter.push(&rest[..at], |p| out.push(p.to_string()));
        rest = &rest[at..];
    }
    splitter.finish(|p| out.push(p.to_string()));
    out
}

fn check(text: &str, want: &[&str]) {
    for size in 1..=text.len() {
        assert_eq!(pieces(200, text, || size), want, "size {size}");
    }
}

#[test]
fn english() {
    check(
        "Hello there. How are you? I am fine! Good; bye.",
        &[
            "Hello there.",
            "How are you?",
            "I am fine!",
            "Good;",
            "bye.",
        ],
    );
    check("Pi is 3.14 today.", &["Pi is 3.14 today."]);
    check(
        "Dr. Lee and J. Smith met, e.g. on Jalan St. Mary. So did I. Yes.",
        &[
            "Dr. Lee and J. Smith met, e.g. on Jalan St. Mary.",
            "So did I.",
            "Yes.",
        ],
    );
    check(
        "He said \"Stop.\" Then... he left?! (Really.) End",
        &[
            "He said \"Stop.\"",
            "Then...",
            "he left?!",
            "(Really.)",
            "End",
        ],
    );
    check(
        "1. Apples\n2. Pears\n\n- Figs",
        &["1. Apples", "2. Pears", "- Figs"],
    );
    check("It was 1999. Then", &["It was 1999.", "Then"]);
}

#[test]
fn malay() {
    check(
        "En. Ahmad tinggal di Jln. Ampang. Harganya RM3.50 sahaja. Terima kasih!",
        &[
            "En. Ahmad tinggal di Jln. Ampang.",
            "Harganya RM3.50 sahaja.",
            "Terima kasih!",
        ],
    );
}

#[test]
fn chinese() {
    check(
        "你好。今天天气很好！你呢？他说：“走吧。”好；圆周率是3.14。",
        &[
            "你好。",
            "今天天气很好！",
            "你呢？",
            "他说：“走吧。”",
            "好；",
            "圆周率是3.14。",
        ],
    );
}

#[test]
fn pieces_come_while_the_text_grows() {
    let mut splitter = Splitter::default();
    let mut out = Vec::new();
    splitter.push("One. Tw", |p| out.push(p.to_string()));
    assert_eq!(out, ["One."]);
    splitter.push("o. ", |p| out.push(p.to_string()));
    assert_eq!(out, ["One.", "Two."]);
    splitter.push("...  ", |_| panic!("nothing to say"));
    splitter.reset();
    splitter.finish(|_| panic!("nothing left"));
}

#[test]
fn a_long_piece_is_cut() {
    assert_eq!(
        pieces(20, "one two three, four five six seven eight", || 3),
        ["one two three,", "four five six seven", "eight"]
    );
    assert_eq!(
        pieces(20, "costs 1,000,000 ringgit in all", || 1),
        ["costs 1,000,000", "ringgit in all"]
    );
    let long = "天".repeat(50);
    let got = pieces(20, &long, || 7);
    assert_eq!(
        got.iter().map(|p| p.chars().count()).collect::<Vec<_>>(),
        [20, 20, 10]
    );
    assert_eq!(got.concat(), long);
}

#[test]
fn any_text_is_bounded_and_whole() {
    let alphabet: Vec<char> = "ab 1.,;:!?\n。，“”\"'é天…)(".chars().collect();
    let mut random = Random(13);
    for _ in 0..3_000 {
        let length = random.next() % 200;
        let text: String = (0..length)
            .map(|_| alphabet[random.next() as usize % alphabet.len()])
            .collect();
        let got = pieces(0, &text, || (random.next() % 9) as usize);
        assert!(
            got.iter().all(|p| p.chars().count() <= MIN_PIECE),
            "{text:?}"
        );
        assert_eq!(got, pieces(0, &text, || usize::MAX), "{text:?}");
        // Nothing to be said is lost.
        let letters = |s: &str| {
            s.chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>()
        };
        assert_eq!(letters(&got.concat()), letters(&text));
    }
}
