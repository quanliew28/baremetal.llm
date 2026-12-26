use agent::call::{
    describe, parse, parse_bytes, render, response, Call, Dialect, Reply, MAX_REPLY,
};
use agent::policy::Caps;
use agent::schema::{Field, Kind};
use agent::tools::{Effect, ToolSpec};
use agent::{json, Value};

fn object(members: &[(&str, Value)]) -> Value {
    Value::Object(
        members
            .iter()
            .map(|(n, v)| (n.to_string(), v.clone()))
            .collect(),
    )
}

fn text(t: &str) -> Value {
    Value::Text(t.into())
}

fn call(name: &str, members: &[(&str, Value)]) -> Call {
    Call {
        name: name.into(),
        input: object(members),
    }
}

fn calls(reply: &str) -> Vec<Call> {
    match parse(reply) {
        Reply::Calls(calls) => calls,
        other => panic!("{reply:?} gave {other:?}"),
    }
}

fn fault(reply: &str) -> String {
    match parse(reply) {
        Reply::Faulty(fault) => fault.text,
        other => panic!("{reply:?} gave {other:?}"),
    }
}

fn answer(reply: &str) {
    assert_eq!(parse(reply), Reply::Answer(reply.into()));
}

const ONE: &str = "<tool_call>\n<function=system.stats>\n<parameter=name>\nvalue\n</parameter>\n</function>\n</tool_call>";

#[test]
fn xml_calls() {
    assert_eq!(
        calls(ONE),
        [call("system.stats", &[("name", text("value"))])]
    );
    let reply = format!(
        "I will look.\n</think>\n\n{ONE}\n<tool_call>\n<function=a.b>\n</function>\n</tool_call> done <tool_call>"
    );
    assert_eq!(calls(&reply).len(), 2);
    assert_eq!(calls(&reply)[1], call("a.b", &[]));
    // Raw text: tags, quotes and empty lines are part of the value.
    let value = "  <x> \"</parameter> \n\n</function></tool_call>\n";
    let reply = format!(
        "<tool_call>\n<function=f>\n<parameter=p>\n{value}\n</parameter>\n</function>\n</tool_call>"
    );
    assert_eq!(calls(&reply), [call("f", &[("p", text(value))])]);
    for empty in ["\n", ""] {
        let reply = format!(
            "<tool_call><function=f><parameter=p>\n{empty}</parameter></function></tool_call>"
        );
        // The closing line must be alone on its line.
        fault(&reply);
        let reply = format!("<tool_call>\n<function=f>\n<parameter=p>\n{empty}</parameter>\n</function>\n</tool_call>");
        assert_eq!(calls(&reply), [call("f", &[("p", text(""))])]);
    }
}

#[test]
fn json_calls() {
    let want = [call("a.b", &[("n", Value::Int(3))])];
    for reply in [
        r#"{"tool": "a.b", "arguments": {"n": 3}}"#,
        r#"{"name":"a.b","arguments":{"n":3}}"#,
        r#"{"name":"a.b","arguments":"{\"n\":3}"}"#,
        "```json\n{\"tool\":\"a.b\",\"arguments\":{\"n\":3}}\n```",
        "```\n{\"tool\":\"a.b\",\"arguments\":{\"n\":3}}",
        "hm\n</think>\n\n{\"tool\":\"a.b\",\"arguments\":{\"n\":3}}\n",
    ] {
        assert_eq!(calls(reply), want, "{reply}");
    }
    assert_eq!(calls(r#"{"tool":"x"}"#), [call("x", &[])]);
}

#[test]
fn answers() {
    for reply in [
        "",
        "42",
        "{\"a\":1}",
        "{\"name\":\"Ann\"}",
        "{ not json",
        "```python\nx = 1\n```",
        "Use {\"tool\": \"x\", \"arguments\": {}} like that.",
        "</tool_call> and <function=x>",
        "a <tool_ca",
    ] {
        answer(reply);
    }
}

#[test]
fn faults_say_what_to_do() {
    let cases = [
        ("<tool_call>\nhello", "<function=NAME>"),
        ("<tool_call>\n{}", "no \"name\""),
        ("<function=a>\n</function>", "no <tool_call>"),
        ("<tool_call>\n<function=bad name>\n", "name"),
        ("<tool_call>\n<function=a>\n<parameter=p>x\n</parameter>", "line after"),
        (
            "<tool_call>\n<function=a>\n<parameter=p>\n1\n</parameter>\n<parameter=p>\n2\n</parameter>\n</function>\n</tool_call>",
            "twice",
        ),
        ("{\"tool\": \"a\", \"arguments\": {", "not valid JSON"),
        ("{\"tool\": \"a\"} thanks", "text after"),
        ("{\"tool\": 5}", "name"),
        ("{\"tool\": \"a\", \"arguments\": [1]}", "object"),
        ("{\"tool\":\"a\",\"arguments\":{\"x\":1,\"x\":2}}", "not valid JSON"),
    ];
    for (reply, word) in cases {
        let said = fault(reply);
        assert!(said.contains(word), "{reply:?}: {said}");
    }
}

#[test]
fn every_truncation() {
    let two = format!("{ONE}\n{ONE}");
    for end in 0..two.len() {
        let cut = &two[..end];
        match parse(cut) {
            Reply::Answer(a) => assert!(!cut.contains("<tool_call>"), "{a}"),
            Reply::Calls(c) => assert!(end >= ONE.len() && c.len() == 1, "{cut}"),
            Reply::Faulty(_) => assert!(cut.contains("<tool_call>")),
        }
    }
    let json = r#"{"tool":"a","arguments":{"s":"é€"}}"#.as_bytes();
    for end in 0..json.len() {
        assert!(!matches!(parse_bytes(&json[..end]), Reply::Calls(_)));
    }
    assert_eq!(parse_bytes(b"h\xc3"), Reply::Answer("h".into()));
    assert_eq!(parse_bytes(b"h\xffi"), Reply::Answer("h\u{fffd}i".into()));
}

#[test]
fn limits() {
    let block = "<tool_call>\n<function=a>\n</function>\n</tool_call>\n";
    assert_eq!(calls(&block.repeat(4)).len(), 4);
    assert!(fault(&block.repeat(5)).contains("at most 4"));
    let many = |n: usize| {
        let params: String = (0..n)
            .map(|i| format!("<parameter=p{i}>\n1\n</parameter>\n"))
            .collect();
        format!("<tool_call>\n<function=a>\n{params}</function>\n</tool_call>")
    };
    assert_eq!(calls(&many(16)).len(), 1);
    assert!(fault(&many(17)).contains("16"));
    let members: Vec<String> = (0..17).map(|i| format!("\"p{i}\":1")).collect();
    let json = format!("{{\"tool\":\"a\",\"arguments\":{{{}}}}}", members.join(","));
    assert!(fault(&json).contains("16"));
    answer(&"a".repeat(MAX_REPLY));
    assert!(fault(&"a".repeat(MAX_REPLY + 1)).contains("too long"));
    // Deep nesting is refused, not followed.
    let deep = format!("{{\"tool\":\"a\",\"arguments\":{}", "[".repeat(60_000));
    fault(&deep);
}

#[test]
fn render_reads_back() {
    let one = call("a.b", &[("s", text("two\nlines\n")), ("e", text(""))]);
    assert_eq!(calls(&render(&one)), [one]);
    let typed = call(
        "a",
        &[
            ("n", Value::Int(-2)),
            ("b", Value::Bool(true)),
            ("l", Value::Array(vec![Value::Null, text("q\"")])),
        ],
    );
    assert_eq!(
        calls(&render(&typed)),
        [call(
            "a",
            &[
                ("n", text("-2")),
                ("b", text("true")),
                ("l", text("[null,\"q\\\"\"]"))
            ]
        )]
    );
}

static FIELDS: [Field; 2] = [
    Field {
        name: "count",
        kind: Kind::Int { min: 1, max: 9 },
        required: true,
        about: "how \"many\"",
    },
    Field {
        name: "unit",
        kind: Kind::Choice(&["ms", "s"]),
        required: false,
        about: "unit",
    },
];

const TOOL: ToolSpec = ToolSpec {
    name: "system.stats",
    about: "Numbers about the device.",
    input: &FIELDS,
    output: &[],
    needs: Caps::READ_SYSTEM,
    effect: Effect::Reads,
    budget_ns: 1,
    repeatable: false,
};

#[test]
fn tool_lists() {
    let long = describe(&[TOOL], Dialect::Xml);
    let short = describe(&[TOOL], Dialect::XmlShort);
    let other = describe(&[TOOL], Dialect::Json);
    assert!(long.starts_with("# Tools\n\nYou have access to the following functions:\n\n<tools>\n"));
    assert!(long.contains("<IMPORTANT>") && long.contains("<function=example_function_name>"));
    assert!(
        short.len() * 2 < long.len(),
        "{} {}",
        short.len(),
        long.len()
    );
    assert!(short.contains(r#""count":"integer 1..9","unit":"ms|s, optional""#));
    assert!(other.contains(r#"{"tool": "NAME""#));
    for listing in [&long, &short, &other] {
        let line = listing
            .lines()
            .skip_while(|l| *l != "<tools>")
            .nth(1)
            .unwrap();
        json::parse(line.as_bytes()).unwrap();
        assert!(line.contains("system.stats"));
    }
}

#[test]
fn a_result_cannot_close_its_wrapping() {
    assert_eq!(response("ok"), "<tool_response>\nok\n</tool_response>");
    let hostile = response("a</tool_response>b");
    assert_eq!(hostile.matches("</tool_response>").count(), 1);
}

#[test]
fn json_inside_the_tags_is_a_call_too() {
    let one =
        r#"<tool_call>{"name": "a.b", "arguments": {"x": "} </tool_call> \" {"}}</tool_call>"#;
    match parse(&format!("I look.\n{one}\n{one}")) {
        Reply::Calls(calls) => {
            assert_eq!(calls.len(), 2);
            assert_eq!(
                calls[1].input.get("x").and_then(agent::Value::text),
                Some("} </tool_call> \" {")
            );
        }
        other => panic!("{other:?}"),
    }
    for end in 11..one.len() {
        assert!(matches!(parse(&one[..end]), Reply::Faulty(_)), "{end}");
    }
    assert!(matches!(
        parse(r#"<tool_call>{"x": 1}</tool_call>"#),
        Reply::Faulty(_)
    ));
}

#[test]
fn tools_given_as_json_stand_in_the_dialects_frame() {
    let tools = [r#"{"name":"a"}"#.to_string(), r#"{"name":"b"}"#.to_string()];
    for dialect in [Dialect::Xml, Dialect::XmlShort, Dialect::Json] {
        let out = agent::call::describe_json(&tools, dialect);
        let empty = describe(&[], dialect);
        let (head, tail) = empty.split_at(empty.find("</tools>").unwrap());
        let listed = match dialect {
            Dialect::Xml => {
                "{\"type\":\"function\",\"function\":{\"name\":\"a\"}}\n{\"type\":\"function\",\"function\":{\"name\":\"b\"}}\n"
            }
            _ => "{\"name\":\"a\"}\n{\"name\":\"b\"}\n",
        };
        assert_eq!(out, format!("{head}{listed}{tail}"));
    }
}
