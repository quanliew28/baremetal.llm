use agent::call::{parse_bytes, Reply};
use agent::grammar::{ByteSet, Grammar, Refused, Rule};
use agent::json;
use agent::policy::Caps;
use agent::schema::{check, Field, Kind};
use agent::tools::{Effect, ToolSpec};

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

const fn field(name: &'static str, kind: Kind, required: bool) -> Field {
    Field {
        name,
        kind,
        required,
        about: "x",
    }
}

const FIELDS: &[Field] = &[
    field("code", Kind::Text(24), true),
    field(
        "count",
        Kind::Int {
            min: -20,
            max: 3000,
        },
        false,
    ),
    field("ratio", Kind::Number, false),
    field("on", Kind::Bool, false),
    field("colour", Kind::Choice(&["red", "green \"dark\""]), true),
    field("note", Kind::Text(6), false),
];

/// The XML form cannot quote, so its choices are plain words.
const XML_FIELDS: &[Field] = &[
    field("code", Kind::Text(24), true),
    field("count", Kind::Int { min: 10, max: 3000 }, false),
    field("ratio", Kind::Number, false),
    field("on", Kind::Bool, false),
    field("colour", Kind::Choice(&["red", "redder"]), true),
    field("co", Kind::Int { min: -9, max: -3 }, false),
];

const fn tool(name: &'static str, input: &'static [Field]) -> ToolSpec {
    ToolSpec {
        name,
        about: "x",
        input,
        output: &[],
        needs: Caps::NONE,
        effect: Effect::Reads,
        budget_ns: 1,
        repeatable: true,
    }
}

const TOOLS: &[ToolSpec] = &[
    tool("app.edit", XML_FIELDS),
    tool("app.edition", &[]),
    tool("system.stats", &[field("name", Kind::Text(0), false)]),
];

/// Bytes worth trying as a whole, so that the walk gets somewhere.
const PIECES: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "\n<tool_call>\n<function=",
    "app.edit",
    ">\n",
    "<parameter=",
    "code",
    "colour",
    "count",
    "\n</parameter>\n",
    "</parameter>",
    "</function>\n</tool_call>",
    "</think>",
    "<function=",
    "```json\n",
    "{",
    "}",
    ", ",
    "\"",
    ":",
    "true",
    "red",
    "-",
    "12",
    ".",
    "\n",
    "é",
    "€",
    "😀",
    "\\n",
];

/// Writes a random allowed reply.
fn walk(grammar: &Grammar, random: &mut Random) -> Vec<u8> {
    let mut grammar = grammar.clone();
    let mut out = Vec::new();
    loop {
        if grammar.may_end() && (grammar.must_end() || random.below(6) == 0) {
            return out;
        }
        let piece = PIECES[random.below(PIECES.len())].as_bytes();
        if random.below(2) == 0 && grammar.allows(piece) {
            grammar.accept(piece);
            out.extend_from_slice(piece);
            continue;
        }
        let allowed: Vec<u8> = (0..=255).filter(|&b| grammar.allows(&[b])).collect();
        if allowed.is_empty() {
            assert!(
                grammar.may_end(),
                "stuck after {}",
                String::from_utf8_lossy(&out)
            );
            return out;
        }
        let b = allowed[random.below(allowed.len())];
        grammar.accept(&[b]);
        out.push(b);
    }
}

fn utf8(bytes: &[u8]) -> &str {
    core::str::from_utf8(bytes).expect("a grammar gives UTF-8")
}

/// Every reply is calls of these tools with arguments that pass, or, where
/// allowed, an answer.
fn calls_hold(allow_answer: bool, limit: usize, rounds: usize, seed: u64) {
    let grammar = Grammar::call(TOOLS, allow_answer)
        .unwrap()
        .limit(limit)
        .unwrap();
    let mut random = Random(seed);
    let (mut calls, mut answers) = (0, 0);
    for _ in 0..rounds {
        let reply = walk(&grammar, &mut random);
        assert!(reply.len() <= limit);
        match parse_bytes(utf8(&reply).as_bytes()) {
            Reply::Calls(list) => {
                calls += 1;
                for call in list {
                    let tool = TOOLS.iter().find(|t| t.name == call.name).unwrap();
                    check(tool.input, &call.input)
                        .unwrap_or_else(|e| panic!("{e}: {}", utf8(&reply)));
                }
            }
            Reply::Answer(_) => {
                assert!(allow_answer, "{:?}", utf8(&reply));
                answers += 1;
            }
            Reply::Faulty(fault) => panic!("{}: {:?}", fault.text, utf8(&reply)),
        }
    }
    assert!(calls > rounds / 20, "{calls}");
    assert!(!allow_answer || answers > rounds / 20, "{answers}");
}

#[test]
fn random_calls_are_valid() {
    calls_hold(false, 600, 600, 3);
}

#[test]
fn random_calls_under_a_tight_limit_are_valid() {
    calls_hold(false, 100, 600, 4);
}

#[test]
fn random_replies_with_answers_are_valid() {
    calls_hold(true, 300, 1500, 5);
}

#[test]
fn random_json_is_valid() {
    let base = Grammar::json(FIELDS).unwrap();
    let mut random = Random(11);
    for limit in [60, 90, 400] {
        let grammar = base.clone().limit(limit).unwrap();
        for _ in 0..700 {
            let reply = walk(&grammar, &mut random);
            assert!(reply.len() <= limit);
            let value = json::parse(&reply).unwrap_or_else(|e| panic!("{e:?} {}", utf8(&reply)));
            check(FIELDS, &value).unwrap_or_else(|e| panic!("{e}: {}", utf8(&reply)));
        }
    }
}

fn whole(grammar: &Grammar, text: &str) -> bool {
    let mut g = grammar.clone();
    let fits = g.allows(text.as_bytes());
    g.accept(text.as_bytes());
    fits && g.may_end()
}

#[test]
fn choice() {
    let g = Grammar::choice(&["yes", "no", "not now", "né"]).unwrap();
    for word in ["yes", "no", "not now", "né"] {
        assert!(whole(&g, word), "{word}");
    }
    for word in ["", "y", "nope", "yess", "not"] {
        assert!(!whole(&g, word), "{word}");
    }
    let mut after = g.clone();
    after.accept(b"no");
    assert!(after.may_end() && !after.must_end());
    after.accept(b"t now");
    assert!(after.must_end());
    assert_eq!(Grammar::choice(&[]).unwrap_err(), Refused::Impossible);
}

#[test]
fn a_call_takes_exactly_the_tools() {
    let g = Grammar::call(TOOLS, false).unwrap();
    let call = |body: &str| format!("<tool_call>\n<function={body}</function>\n</tool_call>");
    let edit = |count: &str| {
        call(&format!(
            "app.edit>\n<parameter=code>\nx\n</parameter>\n<parameter=count>\n{count}\n</parameter>\n<parameter=colour>\nred\n</parameter>\n"
        ))
    };
    assert!(whole(&g, &call("app.edition>\n")));
    assert!(whole(&g, &edit("10")));
    assert!(whole(&g, &edit("3000")));
    for count in ["9", "3001", "010", "1e2", "-10"] {
        assert!(!whole(&g, &edit(count)), "{count}");
    }
    assert!(!whole(&g, &call("app.other>\n")));
    assert!(!whole(&g, "hello"));
    // A required parameter cannot be left out.
    assert!(!whole(
        &g,
        &call("app.edit>\n<parameter=colour>\nred\n</parameter>\n")
    ));
    let text = |value: &str| {
        call(&format!(
            "app.edit>\n<parameter=code>\n{value}\n</parameter>\n<parameter=colour>\nredder\n</parameter>\n"
        ))
    };
    assert!(whole(&g, &text(&"a".repeat(24))));
    assert!(!whole(&g, &text(&"a".repeat(25))));
    assert!(whole(&g, &text("</parameter> x\n</par")));
    // The closing line ends the value; what follows must be the next tag.
    assert!(!whole(&g, &text("a\n</parameter>\nb")));
    let four = vec![call("app.edition>\n"); 4].join("\n");
    assert!(whole(&g, &four));
    assert!(!g.allows(format!("{four}\n").as_bytes()));
}

#[test]
fn an_answer_cannot_look_like_another_call() {
    let g = Grammar::call(TOOLS, true).unwrap();
    for ok in [
        "Yes.",
        "a {b}",
        "```sh\nls\n```",
        "<b>",
        " x",
        "t </think> ok",
        "{\"to\": 1}",
        "<think><tool_call> or not?</think> No.",
    ] {
        assert!(whole(&g, ok), "{ok}");
    }
    for no in [
        "{\"tool\"",
        " \n{ \"name\"",
        "```json {\"tool\"",
        "```\n{\n\"tool\"",
        "<function=",
        "t</think>\n{\"tool\"",
        "<think>a</think><function=",
    ] {
        assert!(!g.allows(no.as_bytes()), "{no}");
    }
    assert!(!g.allows(b"\xff"));
    assert!(!g.may_end());
    assert!(!g.allows(b"ok <tool_call> oops"));
}

#[test]
fn rules_hold_a_model_to_named_edits() {
    let letter = ByteSet::range(b'a', b'z');
    let name = Rule::repeat(Rule::Class(letter), 1, 8);
    let line = Rule::Alternative(vec![
        Rule::Sequence(vec![
            Rule::literal("set "),
            name.clone(),
            Rule::literal(" = "),
            Rule::until("\n", 12),
        ]),
        Rule::Sequence(vec![
            Rule::literal("remove "),
            name,
            Rule::optional(Rule::literal(" now")),
            Rule::literal("\n"),
        ]),
    ]);
    let edits = Rule::Sequence(vec![Rule::repeat(line, 1, 3), Rule::literal("end")]);
    let g = Grammar::from_rule(&edits, 80).unwrap();
    assert!(whole(&g, "set ab = 1 + é\nremove c now\nremove d\nend"));
    for no in [
        "end",
        "set  = 1\nend",
        "set abcdefghi = 1\nend",
        "set a = 1234567890123\nend",
        "remove a later\nend",
        "remove a\nremove a\nremove a\nremove a\nend",
    ] {
        assert!(!whole(&g, no), "{no}");
    }
    let mut random = Random(21);
    let tight = Grammar::from_rule(&edits, 16).unwrap();
    for grammar in [&g, &tight] {
        for _ in 0..300 {
            let reply = walk(grammar, &mut random);
            assert!(utf8(&reply).ends_with("end"), "{:?}", utf8(&reply));
        }
    }
}

#[test]
fn long_runs_and_the_length_limit() {
    let many = Rule::Sequence(vec![
        Rule::repeat(Rule::Class(ByteSet::of("ab")), 2, 5000),
        Rule::literal("."),
    ]);
    let mut g = Grammar::from_rule(&many, 6000).unwrap();
    assert!(!g.allows(b"a."));
    assert!(whole(&g, &format!("{}.", "a".repeat(5000))));
    assert!(!g.allows("a".repeat(5001).as_bytes()));
    g = g.limit(4).unwrap();
    assert!(g.allows(b"abb."));
    assert!(!g.allows(b"abba"));
    assert_eq!(g.limit(2).unwrap_err(), Refused::Impossible);
}

#[test]
fn too_much_is_refused_when_built() {
    let a = || Rule::Class(ByteSet::of("a"));
    let mut deep = a();
    for _ in 0..40 {
        deep = Rule::optional(deep);
    }
    let cases = [
        (deep, Refused::TooComplex),
        (
            Rule::Sequence(vec![Rule::repeat(a(), 0, 1 << 30), Rule::literal("a")]),
            Refused::Ambiguous,
        ),
        (
            Rule::repeat(Rule::literal("ab"), 0, 1 << 30),
            Refused::TooComplex,
        ),
        (
            Rule::repeat(Rule::repeat(Rule::Sequence(vec![]), 1000, 1000), 1000, 1000),
            Refused::TooComplex,
        ),
        (
            Rule::Alternative(vec![Rule::until(";", 9), Rule::literal("x")]),
            Refused::Ambiguous,
        ),
        (Rule::Class(ByteSet::default()), Refused::Impossible),
    ];
    for (rule, why) in cases {
        let got = Grammar::from_rule(&rule, 100).map(|_| ());
        assert_eq!(got, Err(why), "{rule:?}");
    }
    let twice = [TOOLS[1], TOOLS[1]];
    assert_eq!(Grammar::call(&twice, false).unwrap_err(), Refused::BadName);
}

#[test]
fn every_prefix_of_a_call_can_be_finished() {
    let g = Grammar::call(TOOLS, false).unwrap().limit(400).unwrap();
    let mut random = Random(31);
    for _ in 0..60 {
        let reply = walk(&g, &mut random);
        let mut at = g.clone();
        for (i, &b) in reply.iter().enumerate() {
            assert!(at.allows(&reply[i..]));
            at.accept(&[b]);
        }
        assert!(at.may_end());
    }
}

/// The largest tool list: sixteen tools of sixteen optional parameters.
#[test]
fn a_full_tool_list_fits() {
    const NAMES: [&str; 16] = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p",
    ];
    let fields: &'static [Field] = Vec::leak(
        NAMES
            .iter()
            .map(|n| field(n, Kind::Number, false))
            .collect(),
    );
    let tools: Vec<ToolSpec> = NAMES.iter().map(|n| tool(n, fields)).collect();
    let g = Grammar::call(&tools, true).unwrap();
    assert!(g.allows(b"<tool_call>\n<function=p>\n<parameter=p>\n1.5\n</parameter>\n"));
}

#[test]
fn the_default_allows_everything() {
    let mut g = Grammar::default();
    g.accept(b"\xff");
    assert!(g.allows(b"anything") && g.may_end() && !g.must_end());
}
