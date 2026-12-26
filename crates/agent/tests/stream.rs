use agent::call::{parse_bytes, Reply, MAX_REPLY};
use agent::stream::Stream;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

const CALL: &str = "<tool_call>\n<function=a.b>\n<parameter=s>\né€ </tool_call>\n</parameter>\n</function>\n</tool_call>";

fn samples() -> Vec<Vec<u8>> {
    let mut all: Vec<Vec<u8>> = [
        "Plain answer with é and €.",
        "Look: <tool_c is no call",
        "{\"tool\":\"a\",\"arguments\":{\"s\":\"}{\\\"\"}}",
        "{\"a\":1}",
        "```json\n{\"tool\":\"a\"}\n```",
        "```sh\nls\n```",
        "thought </think>\n{\"tool\":\"a\"}",
        "{x </think> fine",
        "<function=a>",
        "<think>x</think> hello <",
        "  \n ",
        "",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    for text in [
        CALL.to_string(),
        format!("Sure.\n{CALL}\n{CALL}"),
        format!("{CALL} trailing words"),
        format!("{CALL}\n<tool_call>\n<function="),
        format!("{CALL}\n<tool_call>\nnonsense</tool_call>"),
        format!("{CALL}\n").repeat(5),
    ] {
        all.push(text.into_bytes());
    }
    all.push(b"bad \xff\xf0\x28 bytes \xe2\x82".to_vec());
    all
}

/// Feeds the pieces and checks what holds after each.
fn feed(bytes: &[u8], mut next: impl FnMut() -> usize) -> (Reply, String) {
    let mut stream = Stream::new();
    let mut shown = String::new();
    let mut at = 0;
    while at < bytes.len() {
        let end = bytes.len().min(at + next().max(1));
        shown += &stream.push(&bytes[at..end]);
        at = end;
        assert_eq!(stream.shown(), shown.len());
        let so_far = parse_bytes(&bytes[..end]);
        if stream.call_complete() {
            assert!(matches!(so_far, Reply::Calls(_)), "{so_far:?}");
        }
    }
    let reply = stream.finish();
    match &reply {
        Reply::Answer(answer) => assert!(answer.starts_with(&shown), "{answer:?} {shown:?}"),
        _ => assert!(!shown.contains("<tool_call>"), "{shown:?}"),
    }
    (reply, shown)
}

#[test]
fn every_split_gives_the_reply_of_the_whole() {
    let mut random = Random(7);
    for bytes in samples() {
        let whole = parse_bytes(&bytes);
        for size in 1..=13 {
            assert_eq!(feed(&bytes, || size).0, whole);
        }
        for cut in 0..bytes.len() {
            let mut first = true;
            let split = feed(&bytes, || {
                if core::mem::take(&mut first) {
                    cut
                } else {
                    bytes.len()
                }
            });
            assert_eq!(split.0, whole);
            assert_eq!(feed(&bytes[..cut], || 1).0, parse_bytes(&bytes[..cut]));
        }
        for _ in 0..50 {
            assert_eq!(feed(&bytes, || 1 + random.below(9)).0, whole);
        }
    }
}

#[test]
fn answer_text_is_not_held_without_need() {
    let mut stream = Stream::new();
    assert_eq!(stream.push(b"Hello "), "Hello ");
    assert_eq!(stream.push(b"a < b, <tool"), "a < b, ");
    assert_eq!(stream.push(b"box \xc3"), "<toolbox ");
    assert_eq!(stream.push(b"\xa9"), "é");
    let mut held = Stream::new();
    assert_eq!(held.push(b"{\"to"), "");
    assert_eq!(held.push(b"ol\":\"a\"}"), "");
    assert!(held.call_complete());
    let mut thought = Stream::new();
    assert_eq!(thought.push(b"why</think>"), "why</think>");
    assert_eq!(thought.push(b"{\"tool\":"), "");
}

#[test]
fn says_when_to_stop() {
    let mut stream = Stream::new();
    for b in CALL.bytes() {
        assert!(!stream.call_complete() && !stream.done());
        stream.push(&[b]);
    }
    assert!(stream.call_complete() && !stream.done());
    stream.push(b"\n<tool_");
    assert!(!stream.call_complete());
    stream.push(b"x");
    assert!(stream.call_complete() && stream.done());

    let mut broken = Stream::new();
    broken.push(b"<tool_call>\nno</tool_call>");
    assert!(broken.done() && !broken.call_complete());
}

#[test]
fn memory_is_bounded() {
    let mut stream = Stream::new();
    let piece = [b'a'; 1000];
    let mut shown = 0;
    for _ in 0..1000 {
        shown += stream.push(&piece).len();
    }
    assert!(shown <= MAX_REPLY && stream.done());
    assert!(matches!(stream.finish(), Reply::Faulty(_)));
}

#[test]
fn random_damage() {
    let mut random = Random(0x1234_5678_9abc_def1);
    let samples = samples();
    let scraps: [&[u8]; 8] = [
        b"<tool_call>",
        b"</tool_call>",
        b"</parameter>\n",
        b"</think>",
        b"{",
        b"}",
        b"\"",
        b"\xe2",
    ];
    for _ in 0..100_000 {
        let mut bytes = samples[random.below(samples.len())].clone();
        for _ in 0..1 + random.below(4) {
            let at = random.below(bytes.len() + 1);
            match random.below(4) {
                0 => bytes.truncate(at),
                1 => bytes.insert(at, random.below(256) as u8),
                2 => {
                    let scrap = scraps[random.below(scraps.len())];
                    bytes.splice(at..at, scrap.iter().copied());
                }
                _ => {
                    if at < bytes.len() {
                        bytes.remove(at);
                    }
                }
            }
        }
        let size = 1 + random.below(40);
        assert_eq!(
            feed(&bytes, || size).0,
            parse_bytes(&bytes),
            "{:?}",
            String::from_utf8_lossy(&bytes)
        );
    }
}

#[test]
fn a_call_in_reasoning_does_not_stop_the_reply() {
    let mut stream = Stream::new();
    stream.push(b"<think>maybe <tool_call>\n<function=a>\n</function>\n</tool_call>");
    assert!(!stream.call_complete() && !stream.done());
    stream.push(b"</think>");
    assert!(!stream.call_complete());
    let mut answered = stream.clone();
    answered.push(b"No.");
    assert!(matches!(answered.finish(), Reply::Answer(_)));
    stream.push(b"<tool_call>\n<function=b>\n</function>\n</tool_call>");
    assert!(stream.call_complete());
    match stream.finish() {
        Reply::Calls(calls) => assert!(calls.len() == 1 && calls[0].name == "b"),
        other => panic!("{other:?}"),
    }
}
