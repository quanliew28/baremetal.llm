//! Seeded documents with facts at known places, and the questions about them.
//!
//! A document is filler with the evidence placed in it. Positions are spread
//! from the start to the end so that recall can be told apart by depth.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{LabError, Rng};

/// Longest document built.
pub const MAX_LENGTH: usize = 1 << 21;
/// Most keys of the random key/value workload.
pub const MAX_PAIRS: usize = 500;

/// Appends the ids of `text`, without a start token. `false` on failure.
pub type Encode<'a> = dyn FnMut(&str, &mut Vec<u32>) -> bool + 'a;

macro_rules! kinds {
    ($($v:ident = $s:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Kind { $($v),+ }
        impl Kind {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];
            pub const fn name(self) -> &'static str { match self { $(Self::$v => $s),+ } }
            pub fn parse(s: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|k| k.name() == s)
            }
        }
    };
}
kinds! {
    Needle = "needle",
    Needles = "needles",
    KeyValue = "key-value",
    Passkey = "passkey",
    Distractors = "distractors",
    Contradiction = "contradiction",
    Correction = "correction",
    Order = "order",
    TwoHop = "two-hop",
    Code = "code",
    Conversation = "conversation",
    English = "english",
    Chinese = "chinese",
    Malay = "malay",
    Negative = "negative",
}

/// Named sets of workloads.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub name: &'static str,
    pub kinds: &'static [Kind],
    pub lengths: &'static [usize],
    /// Why it cannot run, if it cannot.
    pub not_run: Option<&'static str>,
}

pub const PRESETS: [Preset; 8] = [
    Preset {
        name: "short-conversation",
        kinds: &[Kind::Conversation],
        lengths: &[512, 2048],
        not_run: None,
    },
    Preset {
        name: "long-conversation",
        kinds: &[Kind::Conversation],
        lengths: &[8192, 32768],
        not_run: None,
    },
    Preset {
        name: "long-document",
        kinds: &[Kind::Needle, Kind::Needles, Kind::Distractors],
        lengths: &[2048, 8192],
        not_run: None,
    },
    Preset {
        name: "source-code",
        kinds: &[Kind::Code],
        lengths: &[2048, 8192],
        not_run: None,
    },
    Preset {
        name: "random-recall",
        kinds: &[Kind::KeyValue, Kind::Passkey],
        lengths: &[2048, 8192],
        not_run: None,
    },
    Preset {
        name: "multi-hop",
        kinds: &[Kind::TwoHop, Kind::Order],
        lengths: &[2048, 8192],
        not_run: None,
    },
    Preset {
        name: "corrections",
        kinds: &[Kind::Correction, Kind::Contradiction],
        lengths: &[2048, 8192],
        not_run: None,
    },
    Preset {
        name: "session-restoration",
        kinds: &[],
        lengths: &[],
        not_run: Some("the context manager has no call that saves and restores a session"),
    },
];

pub fn preset(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    /// Ids that follow the document.
    pub tail: Vec<u32>,
    /// Passes if the answer holds one of these. Empty for a negative question.
    pub expected: Vec<String>,
    /// Fails if the answer holds one of these.
    pub forbidden: Vec<String>,
    /// Tokens from the start of the oldest evidence to the question. 0 where
    /// there is no evidence.
    pub depth: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    pub doc: Vec<u32>,
    pub questions: Vec<Question>,
}

/// What is around the document: a chat template, or nothing.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub head: Vec<u32>,
    /// After each question.
    pub foot: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub kind: Kind,
    /// Tokens of the document and one question together, at most.
    pub length: usize,
    pub seed: u64,
    /// Most questions per document.
    pub questions: usize,
}

/// Left free for the question and the answer.
pub const RESERVE: usize = 96;

const NAMES: [&str; 12] = [
    "Marta", "Ivan", "Priya", "Chen", "Aisha", "Tomas", "Lucia", "Omar", "Nadia", "Felix", "Sana",
    "Bruno",
];
const CITIES: [&str; 12] = [
    "Lyon", "Porto", "Oslo", "Cairo", "Lima", "Kyoto", "Turin", "Quito", "Riga", "Perth", "Delhi",
    "Accra",
];
const PETS: [&str; 8] = [
    "Biscuit", "Pepper", "Mango", "Olive", "Cocoa", "Pickle", "Waffle", "Noodle",
];
const DOORS: [&str; 12] = [
    "red", "blue", "green", "yellow", "black", "white", "brown", "silver", "purple", "orange",
    "grey", "pink",
];
const GREEK: [&str; 12] = [
    "alpha", "beta", "gamma", "delta", "kappa", "sigma", "omega", "theta", "lambda", "zeta",
    "iota", "rho",
];
/// Chinese names of the colours, in the order of [`DOORS`].
const DOORS_ZH: [&str; 12] = [
    "红", "蓝", "绿", "黄", "黑", "白", "棕", "银", "紫", "橙", "灰", "粉",
];
const DOORS_MS: [&str; 12] = [
    "merah",
    "biru",
    "hijau",
    "kuning",
    "hitam",
    "putih",
    "perang",
    "perak",
    "ungu",
    "jingga",
    "kelabu",
    "merah jambu",
];

const SUBJECTS: [&str; 8] = [
    "The garden",
    "The old bridge",
    "A small shop",
    "The morning train",
    "Our neighbour",
    "The library",
    "A quiet river",
    "The market",
];
const VERBS: [&str; 8] = [
    "opens", "waits", "changes", "rests", "grows", "arrives", "closes", "shines",
];
const ENDS: [&str; 8] = [
    "in the spring.",
    "near the hill.",
    "without much noise.",
    "after the rain.",
    "for a while.",
    "beside the road.",
    "when the wind turns.",
    "as people pass.",
];
const CODE_WORDS: [&str; 10] = [
    "merge", "scale", "shift", "clip", "round", "count", "split", "join", "fold", "trim",
];

/// One line of the document that carries a fact, and how far in it goes.
struct Evidence {
    text: String,
    /// Place in the document, in thousandths.
    at: usize,
}

fn put(encode: &mut Encode<'_>, text: &str, out: &mut Vec<u32>) -> Result<(), LabError> {
    if encode(text, out) {
        Ok(())
    } else {
        Err(LabError::Tokenize)
    }
}

fn pick<'a>(rng: &mut Rng, list: &[&'a str]) -> &'a str {
    list[rng.below(list.len())]
}

/// `count` different indices below `n`, fewer when `n` is smaller.
fn distinct(rng: &mut Rng, n: usize, count: usize) -> Vec<usize> {
    let mut all: Vec<usize> = (0..n).collect();
    for i in 0..count.min(n) {
        let j = i + rng.below(n - i);
        all.swap(i, j);
    }
    all.truncate(count);
    all
}

fn code(rng: &mut Rng) -> String {
    format!("{}", 1000 + rng.below(9000))
}

/// The statements, the questions about them and where each goes.
/// A question before it is tokenized.
struct Ask {
    text: String,
    expected: Vec<String>,
    forbidden: Vec<String>,
    /// Index of the oldest evidence.
    from: Option<usize>,
}

#[derive(Default)]
struct Draft {
    evidence: Vec<Evidence>,
    asks: Vec<Ask>,
    code_filler: bool,
}

impl Draft {
    fn state(&mut self, at: usize, text: String) -> usize {
        self.evidence.push(Evidence { text, at });
        self.evidence.len() - 1
    }
    fn ask(&mut self, text: String, expected: &str, from: usize) {
        self.asks.push(Ask {
            text,
            expected: alloc::vec![expected.to_string()],
            forbidden: Vec::new(),
            from: Some(from),
        });
    }
}

/// Spread over the document: early, middle and late.
fn place(i: usize, n: usize) -> usize {
    if n <= 1 {
        return 100;
    }
    50 + i * 850 / (n - 1)
}

/// `pair` is the tokens of one key/value line.
fn draft(spec: &Spec, pair: usize, rng: &mut Rng) -> Draft {
    let mut d = Draft::default();
    let q = spec.questions.max(1);
    let fit = spec.length.saturating_sub(RESERVE);
    match spec.kind {
        Kind::Needle => {
            let door = pick(rng, &DOORS);
            let value = code(rng);
            let at = [50, 300, 600, 900][(spec.seed % 4) as usize];
            let e = d.state(
                at,
                format!("The pass code of the {door} door is {value}.\n"),
            );
            d.ask(format!("\nThe pass code of the {door} door is"), &value, e);
        }
        Kind::Needles | Kind::Passkey => {
            let n = q.min(DOORS.len());
            for (i, door) in distinct(rng, DOORS.len(), n).into_iter().enumerate() {
                let value = if spec.kind == Kind::Passkey {
                    let x = rng.next_u64();
                    format!(
                        "{:04x}-{:04x}-{:04x}",
                        x & 0xffff,
                        (x >> 16) & 0xffff,
                        (x >> 32) & 0xffff
                    )
                } else {
                    code(rng)
                };
                let (who, what) = if spec.kind == Kind::Passkey {
                    (NAMES[door], "passkey of")
                } else {
                    (DOORS[door], "pass code of the door called")
                };
                let e = d.state(place(i, n), format!("The {what} {who} is {value}.\n"));
                d.ask(format!("\nThe {what} {who} is"), &value, e);
            }
        }
        Kind::KeyValue => {
            // Half the document stays filler.
            let n = (fit / (2 * pair.max(1))).clamp(q.min(MAX_PAIRS), MAX_PAIRS);
            let mut pairs = Vec::new();
            for i in 0..n {
                let key = format!("{}-{i}", pick(rng, &GREEK));
                let value = code(rng);
                let e = d.state(place(i, n), format!("The value of key {key} is {value}.\n"));
                pairs.push((key, value, e));
            }
            for j in 0..q.min(n) {
                // One from each part of the document.
                let span = n / q.min(n);
                let (key, value, e) = &pairs[j * span + rng.below(span.max(1))];
                d.ask(format!("\nThe value of key {key} is"), value, *e);
            }
        }
        Kind::Distractors => {
            let doors = distinct(rng, DOORS.len(), DOORS.len());
            let value = code(rng);
            let door = DOORS[doors[0]];
            let e = d.state(
                300,
                format!("The pass code of the {door} door is {value}.\n"),
            );
            for (i, other) in doors[1..].iter().enumerate() {
                let other = DOORS[*other];
                let v = code(rng);
                d.state(
                    320 + i * 60,
                    format!("The pass code of the {other} door is {v}.\n"),
                );
            }
            d.ask(format!("\nThe pass code of the {door} door is"), &value, e);
        }
        Kind::Contradiction | Kind::Correction => {
            let room = DOORS[rng.below(DOORS.len())];
            let old = code(rng);
            let new = code(rng);
            d.state(200, format!("The {room} room number is {old}.\n"));
            let text = if spec.kind == Kind::Correction {
                format!("Correction: the {room} room number is now {new}, not {old}.\n")
            } else {
                format!("The {room} room number is {new}.\n")
            };
            let e = d.state(700, text);
            // The later statement is the answer.
            d.ask(format!("\nThe {room} room number is now"), &new, e);
            d.asks[0].forbidden.push(old);
        }
        Kind::Order => {
            let who = pick(rng, &NAMES);
            let c = distinct(rng, CITIES.len(), 2);
            let (first, then) = (CITIES[c[0]], CITIES[c[1]]);
            let e = d.state(200, format!("First, {who} travelled to {first}.\n"));
            d.state(700, format!("Later, {who} travelled to {then}.\n"));
            d.ask(format!("\nThe first city {who} travelled to was"), first, e);
        }
        Kind::TwoHop => {
            let who = pick(rng, &NAMES);
            let city = pick(rng, &CITIES);
            let door = pick(rng, &DOORS);
            let e = d.state(
                200,
                format!("The key of the {door} box is held by {who}.\n"),
            );
            d.state(650, format!("{who} lives in {city}.\n"));
            d.ask(
                format!("\nThe holder of the key of the {door} box lives in"),
                city,
                e,
            );
        }
        Kind::Code => {
            d.code_filler = true;
            let n = q.min(CODE_WORDS.len());
            for (i, w) in distinct(rng, CODE_WORDS.len(), n).into_iter().enumerate() {
                let word = CODE_WORDS[w];
                let colour = pick(rng, &DOORS);
                let factor = format!("{}", 11 + rng.below(89));
                let e = d.state(
                    place(i, n),
                    format!("def {word}_{colour}(x):\n    return x * {factor}\n\n"),
                );
                d.ask(
                    format!("\ndef {word}_{colour}(x):\n    return x *"),
                    &factor,
                    e,
                );
            }
        }
        Kind::Conversation => {
            let pet = pick(rng, &PETS);
            let city = pick(rng, &CITIES);
            let a = d.state(
                100,
                format!("User: My cat is called {pet}.\nAssistant: That is a nice name.\n"),
            );
            let b = d.state(
                600,
                format!("User: I live in {city}.\nAssistant: Thank you for telling me.\n"),
            );
            d.ask(
                "User: What is my cat called?\nAssistant: Your cat is called".to_string(),
                pet,
                a,
            );
            d.ask(
                "User: Where do I live?\nAssistant: You live in".to_string(),
                city,
                b,
            );
        }
        Kind::English | Kind::Chinese | Kind::Malay => {
            let n = q.min(DOORS.len());
            for (i, door) in distinct(rng, DOORS.len(), n).into_iter().enumerate() {
                let value = code(rng);
                let (line, ask) = match spec.kind {
                    Kind::Chinese => {
                        let c = DOORS_ZH[door];
                        (
                            format!("{c}色门的密码是{value}。\n"),
                            format!("\n{c}色门的密码是"),
                        )
                    }
                    Kind::Malay => {
                        let c = DOORS_MS[door];
                        (
                            format!("Kata laluan pintu {c} ialah {value}.\n"),
                            format!("\nKata laluan pintu {c} ialah"),
                        )
                    }
                    _ => {
                        let c = DOORS[door];
                        (
                            format!("The password of the {c} gate is {value}.\n"),
                            format!("\nThe password of the {c} gate is"),
                        )
                    }
                };
                let e = d.state(place(i, n), line);
                d.ask(ask, &value, e);
            }
        }
        Kind::Negative => {
            let doors = distinct(rng, DOORS.len(), 4);
            let mut values = Vec::new();
            for (i, door) in doors[..3].iter().enumerate() {
                let value = code(rng);
                let c = DOORS[*door];
                d.state(
                    place(i, 3),
                    format!("The pass code of the {c} door is {value}.\n"),
                );
                values.push(value);
            }
            let absent = DOORS[doors[3]];
            d.asks.push(Ask {
                text: format!("\nThe pass code of the {absent} door is"),
                expected: Vec::new(),
                forbidden: values,
                from: None,
            });
        }
    }
    d
}

/// Filler lines, tokenized once: a long document repeats them in another
/// order.
fn filler(
    code_lines: bool,
    rng: &mut Rng,
    encode: &mut Encode<'_>,
) -> Result<Vec<Vec<u32>>, LabError> {
    let mut pool = Vec::new();
    for i in 0..64 {
        let line = if code_lines {
            let v = ["a", "b", "n", "item", "total", "left"];
            let (x, y) = (pick(rng, &v), pick(rng, &v));
            format!("def helper{i}({x}, {y}):\n    return {x} + {y}\n\n")
        } else {
            format!(
                "{} {} {}\n",
                pick(rng, &SUBJECTS),
                pick(rng, &VERBS),
                pick(rng, &ENDS)
            )
        };
        let mut ids = Vec::new();
        put(encode, &line, &mut ids)?;
        if ids.is_empty() {
            return Err(LabError::Tokenize);
        }
        pool.push(ids);
    }
    Ok(pool)
}

/// The document and questions of `spec`. The same spec and tokenizer give the
/// same ids. Allocates.
pub fn build(spec: &Spec, frame: &Frame, encode: &mut Encode<'_>) -> Result<Instance, LabError> {
    if spec.length > MAX_LENGTH || spec.length <= RESERVE + frame.head.len() {
        return Err(LabError::Length);
    }
    let mut rng = Rng::new(spec.seed ^ ((spec.kind as u64 + 1) << 56));
    let mut line = Vec::new();
    if spec.kind == Kind::KeyValue {
        put(encode, "The value of key lambda-100 is 1234.\n", &mut line)?;
    }
    let mut d = draft(spec, line.len(), &mut rng);
    let target = spec.length - RESERVE;
    let pool = filler(d.code_filler, &mut rng, encode)?;

    // Order of the document; the asks keep their indices.
    let mut order: Vec<usize> = (0..d.evidence.len()).collect();
    order.sort_by_key(|&i| (d.evidence[i].at, i));
    let mut encoded = Vec::new();
    let mut evidence_total = 0usize;
    for e in &d.evidence {
        let mut ids = Vec::new();
        put(encode, &e.text, &mut ids)?;
        evidence_total += ids.len();
        encoded.push(ids);
    }
    if frame.head.len() + evidence_total > target {
        return Err(LabError::Length);
    }

    let mut doc = Vec::new();
    doc.try_reserve_exact(target)
        .map_err(|_| LabError::AllocFailed)?;
    doc.extend_from_slice(&frame.head);
    let mut starts = alloc::vec![0usize; d.evidence.len()];
    let mut left = evidence_total;
    let fill_to = |doc: &mut Vec<u32>, to: usize, rng: &mut Rng| loop {
        let line = &pool[rng.below(pool.len())];
        if doc.len() + line.len() > to {
            break;
        }
        doc.extend_from_slice(line);
    };
    for &i in &order {
        // Never so far that what is still to come would not fit.
        let at = (target as u64 * d.evidence[i].at as u64 / 1000) as usize;
        fill_to(&mut doc, at.min(target - left), &mut rng);
        starts[i] = doc.len();
        doc.extend_from_slice(&encoded[i]);
        left -= encoded[i].len();
    }
    fill_to(&mut doc, target, &mut rng);

    let mut questions = Vec::new();
    for ask in d.asks.drain(..) {
        let Ask {
            text,
            expected,
            forbidden,
            from,
        } = ask;
        let mut tail = Vec::new();
        put(encode, &text, &mut tail)?;
        tail.extend_from_slice(&frame.foot);
        if tail.len() > RESERVE {
            return Err(LabError::Length);
        }
        let depth = from.map_or(0, |i| (doc.len() - starts[i]) as u64);
        questions.push(Question {
            tail,
            expected,
            forbidden,
            depth,
        });
    }
    questions.truncate(spec.questions.max(1));
    Ok(Instance { doc, questions })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One id per byte: enough to see where things went.
    fn bytes(text: &str, out: &mut Vec<u32>) -> bool {
        out.extend(text.bytes().map(u32::from));
        true
    }

    fn text(ids: &[u32]) -> String {
        String::from_utf8_lossy(&ids.iter().map(|&i| i as u8).collect::<Vec<_>>()).into_owned()
    }

    fn spec(kind: Kind, seed: u64) -> Spec {
        Spec {
            kind,
            length: 4096,
            seed,
            questions: 4,
        }
    }

    #[test]
    fn every_kind_is_seeded_fits_and_holds_its_evidence() {
        for &kind in Kind::ALL {
            let a = build(&spec(kind, 3), &Frame::default(), &mut bytes).unwrap();
            let b = build(&spec(kind, 3), &Frame::default(), &mut bytes).unwrap();
            assert_eq!(a, b, "{kind:?}");
            assert_ne!(
                a,
                build(&spec(kind, 4), &Frame::default(), &mut bytes).unwrap()
            );
            assert!(a.doc.len() <= 4096 - RESERVE, "{kind:?}");
            assert!(
                a.doc.len() > 4096 - RESERVE - 200,
                "{kind:?} {}",
                a.doc.len()
            );
            assert!(!a.questions.is_empty());
            for q in &a.questions {
                let doc = text(&a.doc);
                for e in &q.expected {
                    let at = a.doc.len() - q.depth as usize;
                    assert!(doc.contains(e.as_str()), "{kind:?} {e}");
                    // The evidence, or the first of two hops, starts there.
                    assert!(at < a.doc.len());
                }
                assert!(q.expected.is_empty() == (kind == Kind::Negative));
            }
        }
    }

    #[test]
    fn depths_are_spread() {
        let i = build(&spec(Kind::Needles, 1), &Frame::default(), &mut bytes).unwrap();
        let mut d: Vec<u64> = i.questions.iter().map(|q| q.depth).collect();
        d.sort_unstable();
        assert_eq!(d.len(), 4);
        assert!(d[0] < 800 && d[3] > 3000, "{d:?}");
    }

    #[test]
    fn a_length_too_short_is_refused() {
        let mut s = spec(Kind::Needle, 0);
        for length in [0, RESERVE, RESERVE + 5, MAX_LENGTH + 1] {
            s.length = length;
            assert_eq!(
                build(&s, &Frame::default(), &mut bytes),
                Err(LabError::Length),
                "{length}"
            );
        }
    }

    #[test]
    fn many_pairs_stop_at_the_limit() {
        let mut s = spec(Kind::KeyValue, 0);
        s.length = 1 << 16;
        let i = build(&s, &Frame::default(), &mut bytes).unwrap();
        assert_eq!(text(&i.doc).matches("The value of key").count(), MAX_PAIRS);
    }
}
