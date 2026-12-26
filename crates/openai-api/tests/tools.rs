//! Tool calls on the wire, with a stand-in for the platform's model side.

mod common;

use common::Random;
use openai_api::error::ApiError;
use openai_api::json::{self, Value};
use openai_api::reply::{Finish, Kind, Reply, Usage};
use openai_api::request::{self, ChatRequest, Role};
use openai_api::tools::*;

/// A call is `<call>name {arguments}</call>`, after any words.
struct Model {
    force: bool,
}

impl Tooling for Model {
    fn describe(&self, tools: &[Tool]) -> String {
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        format!("TOOLS {}", names.join(" "))
    }

    fn call(&self, name: &str, arguments: &Value) -> String {
        let mut out = format!("<call>{name} ");
        json::write(&mut out, arguments);
        out + "</call>"
    }

    fn result(&self, content: &str) -> String {
        format!("<result>{content}</result>")
    }

    fn can_force(&self) -> bool {
        self.force
    }
}

const PLAIN: Model = Model { force: false };
const FORCING: Model = Model { force: true };

#[derive(Default)]
struct Reader {
    text: String,
    shown: usize,
    pending: Vec<u8>,
}

impl ReplyReader for Reader {
    fn push(&mut self, piece: &[u8]) -> String {
        self.pending.extend_from_slice(piece);
        let whole = match std::str::from_utf8(&self.pending) {
            Ok(t) => t.len(),
            Err(e) => e.valid_up_to(),
        };
        self.text
            .push_str(std::str::from_utf8(&self.pending[..whole]).unwrap());
        self.pending.drain(..whole);
        let end = match self.text.find("<call>") {
            Some(at) => at,
            None => {
                let held = (1..6)
                    .rev()
                    .find(|&n| self.text.ends_with(&"<call>"[..n]))
                    .unwrap_or(0);
                self.text.len() - held
            }
        };
        let out = self.text[self.shown..end.max(self.shown)].to_string();
        self.shown += out.len();
        out
    }

    fn enough(&self) -> bool {
        self.text.ends_with("</call>")
    }

    fn finish(&mut self) -> Read {
        let Some((_, mut rest)) = self.text.split_once("<call>") else {
            return Read::Answer(self.text.clone());
        };
        let mut calls = Vec::new();
        loop {
            let Some((one, after)) = rest.split_once("</call>") else {
                return Read::Faulty;
            };
            let Some((name, arguments)) = one.split_once(' ') else {
                return Read::Faulty;
            };
            let Ok(arguments) = json::parse(arguments.as_bytes()) else {
                return Read::Faulty;
            };
            calls.push(MadeCall {
                name: name.into(),
                arguments,
            });
            match after.trim_start().strip_prefix("<call>") {
                Some(next) => rest = next,
                None => return Read::Calls(calls),
            }
        }
    }
}

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"metric":{"anyOf":[{"type":"boolean"},{"type":"null"}]}},"required":["city"],"additionalProperties":false},"strict":false}}"#;
const CLOCK: &str = r#"{"type":"function","function":{"name":"clock"}}"#;

fn ask(extra: &str) -> Result<ChatRequest, ApiError> {
    let body = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],"tools":[{WEATHER},{CLOCK}]{extra}}}"#
    );
    request::chat(body.as_bytes())
}

const USAGE: Usage = Usage {
    prompt: 7,
    completion: 3,
};

fn answer(request: &ChatRequest, pieces: &[&[u8]], finish: Finish) -> String {
    let mut r = Reply::new(Kind::Chat, 4, 9, "m", &request.params);
    r.read_calls(&request.tool_use, Box::new(Reader::default()));
    let mut out = Vec::new();
    r.start(&mut out);
    for piece in pieces {
        if !r.push(piece, &mut out) {
            break;
        }
    }
    r.finish(finish, USAGE, &mut out);
    String::from_utf8(out).unwrap()
}

/// What a client has at the end: content, calls and finish_reason.
#[derive(Debug, Default, PartialEq)]
struct Got {
    content: String,
    /// id, name, arguments.
    calls: Vec<(String, String, String)>,
    finish: String,
}

fn list(value: Option<&Value>) -> &[Value] {
    match value {
        Some(Value::Array(a)) => a,
        _ => &[],
    }
}

fn str_of<'a>(value: &'a Value, path: &[&str]) -> Option<&'a str> {
    path.iter().try_fold(value, |v, n| v.get(n))?.text()
}

fn read_whole(body: &str) -> Got {
    let v = json::parse(body.as_bytes()).unwrap();
    let choice = &list(v.get("choices"))[0];
    let message = choice.get("message").unwrap();
    let calls = list(message.get("tool_calls"))
        .iter()
        .map(|c| {
            assert_eq!(str_of(c, &["type"]), Some("function"));
            let of = |p: &[&str]| str_of(c, p).unwrap().to_string();
            (
                of(&["id"]),
                of(&["function", "name"]),
                of(&["function", "arguments"]),
            )
        })
        .collect();
    Got {
        content: str_of(message, &["content"]).unwrap_or_default().into(),
        calls,
        finish: str_of(choice, &["finish_reason"]).unwrap().into(),
    }
}

/// As the official libraries put a stream together.
fn read_stream(events: &str) -> Got {
    let mut got = Got::default();
    let data: Vec<&str> = events
        .split_terminator("\n\n")
        .map(|e| e.strip_prefix("data: ").unwrap())
        .collect();
    assert_eq!(data.last(), Some(&"[DONE]"));
    for event in &data[..data.len() - 1] {
        let v = json::parse(event.as_bytes()).unwrap();
        let Some(choice) = list(v.get("choices")).first() else {
            continue;
        };
        if let Some(finish) = str_of(choice, &["finish_reason"]) {
            got.finish = finish.into();
        }
        let delta = choice.get("delta").unwrap();
        got.content
            .push_str(str_of(delta, &["content"]).unwrap_or_default());
        for c in list(delta.get("tool_calls")) {
            let Some(Value::Int(index)) = c.get("index") else {
                panic!("no index")
            };
            let index = *index as usize;
            if index == got.calls.len() {
                assert_eq!(str_of(c, &["type"]), Some("function"));
                got.calls.push((
                    str_of(c, &["id"]).unwrap().into(),
                    str_of(c, &["function", "name"]).unwrap().into(),
                    String::new(),
                ));
            }
            got.calls[index]
                .2
                .push_str(str_of(c, &["function", "arguments"]).unwrap());
        }
    }
    got
}

/// Both ways, which must agree; the model's text cut at every byte.
fn both(extra: &str, text: &str, finish: Finish) -> Got {
    let whole = ask(extra).unwrap();
    let stream = ask(&format!(r#","stream":true{extra}"#)).unwrap();
    let bytes = text.as_bytes();
    let want = read_whole(&answer(&whole, &[bytes], finish));
    let same = |pieces: &[&[u8]]| {
        assert_eq!(read_whole(&answer(&whole, pieces, finish)), want);
        let mut got = read_stream(&answer(&stream, pieces, finish));
        // A stream has said its words already; a whole answer drops blanks.
        if !got.calls.is_empty() && got.content.trim().is_empty() {
            got.content.clear();
        }
        assert_eq!(got, want);
    };
    for at in 0..=bytes.len() {
        same(&[&bytes[..at], &bytes[at..]]);
    }
    let single: Vec<&[u8]> = bytes.chunks(1).collect();
    same(&single);
    want
}

fn call(n: usize, name: &str, arguments: &str) -> (String, String, String) {
    (format!("call_4_{n}"), name.into(), arguments.into())
}

#[test]
fn a_call_with_typed_arguments() {
    let got = both(
        "",
        r#"Let me look 雨. <call>get_weather {"city":"Ipoh \"x\"","days":"3","metric":"true"}</call>"#,
        Finish::Stop,
    );
    assert_eq!(got.content, "Let me look 雨. ");
    assert_eq!(
        got.calls,
        [call(
            0,
            "get_weather",
            r#"{"city":"Ipoh \"x\"","days":3,"metric":true}"#
        )]
    );
    assert_eq!(got.finish, "tool_calls");
}

#[test]
fn a_text_that_does_not_spell_the_type_stays() {
    let got = both(
        "",
        r#"<call>get_weather {"city":"12","days":"many"}</call>"#,
        Finish::Stop,
    );
    assert_eq!(got.calls[0].2, r#"{"city":"12","days":"many"}"#);
    assert_eq!(got.content, "");
}

#[test]
fn several_calls_and_only_one_if_asked() {
    let text = r#"<call>clock {}</call><call>get_weather {"city":"a"}</call>"#;
    // The stand-in says "enough" at the end of a call, so the whole text is
    // one piece here.
    let go = |extra| {
        read_whole(&answer(
            &ask(extra).unwrap(),
            &[text.as_bytes()],
            Finish::Stop,
        ))
    };
    assert_eq!(
        go("").calls,
        [
            call(0, "clock", "{}"),
            call(1, "get_weather", r#"{"city":"a"}"#)
        ]
    );
    assert_eq!(
        go(r#","parallel_tool_calls":false"#).calls,
        [call(0, "clock", "{}")]
    );
    let stream = go_stream(text);
    assert_eq!(stream.calls.len(), 2);
}

fn go_stream(text: &str) -> Got {
    let r = ask(r#","stream":true"#).unwrap();
    read_stream(&answer(&r, &[text.as_bytes()], Finish::Stop))
}

#[test]
fn a_faulty_call_comes_as_text() {
    for text in [
        "<call>clock {bad</call>",
        "<call>clock {}",
        "<call>nothing_here {}</call>",
        "<call>clock [1]</call>",
        "Sure. <call>clock",
        "no call, only <ca",
        "a < b",
    ] {
        let got = both("", text, Finish::Stop);
        assert_eq!(got.content, text);
        assert!(got.calls.is_empty());
        assert_eq!(got.finish, "stop", "{text}");
    }
    let got = both("", "<call>get_weather {\"ci", Finish::Length);
    assert_eq!((got.finish.as_str(), got.calls.len()), ("length", 0));
    let many = "<call>clock {}</call>".repeat(MAX_CALLS + 1);
    let r = ask("").unwrap();
    let got = read_whole(&answer(&r, &[many.as_bytes()], Finish::Stop));
    assert!(got.calls.is_empty() && got.content == many);
}

#[test]
fn a_named_function_must_be_the_one_called() {
    let named = r#","tool_choice":{"type":"function","function":{"name":"clock"}}"#;
    assert_eq!(
        both(named, "<call>clock {}</call>", Finish::Stop)
            .calls
            .len(),
        1
    );
    let other = r#"<call>get_weather {"city":"a"}</call>"#;
    let got = both(named, other, Finish::Stop);
    assert!(got.calls.is_empty() && got.content == other);
}

#[test]
fn a_tool_as_the_templates_list_it() {
    let r = ask("").unwrap();
    let mut out = String::new();
    r.tool_use.tools[1].write_json(&mut out);
    assert_eq!(
        out,
        r#"{"name":"clock","description":"","parameters":{"type":"object","properties":{}}}"#
    );
    out.clear();
    r.tool_use.tools[0].write_json(&mut out);
    let v = json::parse(out.as_bytes()).unwrap();
    assert_eq!(
        str_of(&v, &["parameters", "properties", "days", "type"]),
        Some("integer")
    );
}

#[test]
fn choice_none_is_a_plain_chat() {
    let r = ask(r#","tool_choice":"none""#).unwrap();
    assert!(!r.tool_use.offered() && r.tool_use.plain());
    assert_eq!(r.turns().unwrap().system, None);
    assert_eq!(r.turns_with(&PLAIN).unwrap().system, None);
    let got = read_whole(&answer(&r, &[b"<call>clock {}</call>"], Finish::Stop));
    assert!(got.calls.is_empty());
    assert_eq!(got.content, "<call>clock {}</call>");
}

#[test]
fn a_stop_sequence_cuts_before_the_call_is_read() {
    let got = both(r#","stop":"END""#, "<call>clock {}END</call>", Finish::Stop);
    assert_eq!(got.content, "<call>clock {}");
    assert!(got.calls.is_empty());
}

#[test]
fn exact_bytes() {
    let r = ask("").unwrap();
    assert_eq!(
        answer(&r, &[br#"<call>clock {"a":"b"}</call>"#], Finish::Stop),
        concat!(
            r#"{"id":"chatcmpl-4","object":"chat.completion","created":9,"model":"m","#,
            r#""choices":[{"index":0,"message":{"role":"assistant","content":null,"#,
            r#""tool_calls":[{"id":"call_4_0","type":"function","function":{"name":"clock","arguments":"{\"a\":\"b\"}"}}]},"#,
            r#""logprobs":null,"finish_reason":"tool_calls"}],"#,
            r#""usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}"#
        )
    );
    let r = ask(r#","stream":true"#).unwrap();
    let head = r#"data: {"id":"chatcmpl-4","object":"chat.completion.chunk","created":9,"model":"m","choices":[{"index":0,"delta":"#;
    let end = |finish: &str| format!(r#","logprobs":null,"finish_reason":{finish}}}]}}"#);
    let expected: String = [
        (r#"{"role":"assistant","content":""}"#, "null"),
        (
            r#"{"tool_calls":[{"index":0,"id":"call_4_0","type":"function","function":{"name":"clock","arguments":""}}]}"#,
            "null",
        ),
        (
            r#"{"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}"#,
            "null",
        ),
        ("{}", r#""tool_calls""#),
    ]
    .iter()
    .map(|(delta, finish)| format!("{head}{delta}{}\n\n", end(finish)))
    .collect();
    assert_eq!(
        answer(&r, &[b"<call>clock {}</call>"], Finish::Stop),
        expected + "data: [DONE]\n\n"
    );
}

/// The second request of a loop, as `openai-python` sends it after
/// `message.model_dump()`, and as `openai-node` sends it.
#[test]
fn the_second_request_of_the_official_clients() {
    for assistant in [
        r#"{"content":null,"refusal":null,"role":"assistant","annotations":[],"audio":null,"function_call":null,"tool_calls":[{"id":"call_4_0","function":{"arguments":"{\"city\":\"Ipoh\"}","name":"get_weather","parsed_arguments":null},"type":"function","index":0}],"parsed":null}"#,
        r#"{"role":"assistant","tool_calls":[{"id":"call_4_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Ipoh\"}"}}]}"#,
    ] {
        let body = format!(
            r#"{{"messages":[{{"role":"system","content":"Short."}},{{"role":"user","content":"Weather?"}},{assistant},{{"role":"tool","tool_call_id":"call_4_0","content":[{{"type":"text","text":"rain"}}]}}],"model":"m","tool_choice":"auto","tools":[{WEATHER}]}}"#
        );
        let r = request::chat(body.as_bytes()).unwrap();
        assert_eq!(r.messages[3].role, Role::Tool);
        assert_eq!(r.tool_use.answers(3), Some("call_4_0"));
        assert_eq!(r.tool_use.calls_of(2)[0].name, "get_weather");
        assert_eq!(r.turns().unwrap_err(), ApiError::unsupported("tools"));
        let turns = r.turns_with(&PLAIN).unwrap();
        assert_eq!(turns.system.as_deref(), Some("TOOLS get_weather\n\nShort."));
        assert_eq!(
            turns.history,
            [(
                "Weather?".to_string(),
                r#"<call>get_weather {"city":"Ipoh"}</call>"#.to_string()
            )]
        );
        assert_eq!(turns.last, "<result>rain</result>");
        let shown = format!("{r:?} {turns:?}");
        assert!(!shown.contains("Ipoh") && !shown.contains("rain"));
    }
}

#[test]
fn several_results_and_what_follows() {
    let calls = r#"{"role":"assistant","content":"Both.","tool_calls":[{"id":"a","type":"function","function":{"name":"x","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"y","arguments":"{}"}}]}"#;
    let body = format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":"q"}},{calls},{{"role":"tool","tool_call_id":"b","content":"2"}},{{"role":"tool","tool_call_id":"a","content":"1"}},{{"role":"user","content":"and?"}}]}}"#
    );
    // No tools this time: the history still has its calls.
    let r = request::chat(body.as_bytes()).unwrap();
    assert!(!r.tool_use.plain() && r.turns().is_err());
    let turns = r.turns_with(&PLAIN).unwrap();
    assert_eq!(turns.system, None);
    assert_eq!(
        turns.history[0].1,
        "Both.\n<call>x {}</call>\n<call>y {}</call>"
    );
    assert_eq!(turns.last, "<result>2</result>\n<result>1</result>\nand?");
}

#[test]
fn turns_without_tools_are_the_same_both_ways() {
    let r = request::chat(
        br#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}]}"#,
    )
    .unwrap();
    let (old, new) = (r.turns().unwrap(), r.turns_with(&PLAIN).unwrap());
    assert_eq!(old.system, new.system);
    assert_eq!(old.history, [("a", "b")]);
    assert_eq!(new.history, [("a".to_string(), "b".to_string())]);
    assert_eq!(old.last, new.last);
}

#[test]
fn what_cannot_be_forced_is_refused() {
    for extra in [
        r#","tool_choice":"required""#,
        r#","tool_choice":{"type":"function","function":{"name":"clock"}}"#,
    ] {
        let r = ask(extra).unwrap();
        let e = r.turns_with(&PLAIN).unwrap_err();
        assert_eq!((e.status, e.param), (400, Some("tool_choice")));
        assert!(r.turns_with(&FORCING).is_ok());
        assert!(r.turns().is_err());
    }
}

#[test]
fn malformed_tools_and_choices() {
    let go = |extra: &str| {
        let body =
            format!(r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}]{extra}}}"#);
        request::chat(body.as_bytes())
    };
    let function = |f: &str| format!(r#","tools":[{{"type":"function","function":{f}}}]"#);
    let mut bad = vec![
        r#","tools":{}"#.to_string(),
        r#","tools":[1]"#.into(),
        r#","tools":[{}]"#.into(),
        r#","tools":[{"type":"function"}]"#.into(),
        r#","tools":[{"function":{"name":"a"}}]"#.into(),
        r#","tools":[{"type":"custom","custom":{"name":"a"}}]"#.into(),
        format!(r#","tools":[{CLOCK},{CLOCK}]"#),
    ];
    for f in [
        "{}",
        r#"{"name":""}"#,
        r#"{"name":"a b"}"#,
        r#"{"name":1}"#,
        r#"{"name":"a","description":1}"#,
        r#"{"name":"a","parameters":[]}"#,
        r#"{"name":"a","parameters":{"type":"string"}}"#,
        r#"{"name":"a","parameters":{"properties":[]}}"#,
        r#"{"name":"a","parameters":{"properties":{"p":1}}}"#,
        r#"{"name":"a","parameters":{"required":[1]}}"#,
        r#"{"name":"a","strict":true}"#,
        r#"{"name":"a","more":1}"#,
    ] {
        bad.push(function(f));
    }
    for extra in &bad {
        let e = go(extra).unwrap_err();
        assert_eq!((e.status, e.param), (400, Some("tools")), "{extra}");
    }
    for extra in [
        r#""auto""#,
        r#""required""#,
        r#""any""#,
        "1",
        r#"{"type":"function"}"#,
        r#"{"type":"function","function":{"name":"clock"}}"#,
    ] {
        let e = go(&format!(r#","tool_choice":{extra}"#)).unwrap_err();
        assert_eq!(e.param, Some("tool_choice"), "{extra}");
    }
    for extra in [
        r#""any""#,
        r#"{"type":"function","function":{"name":"other"}}"#,
        r#"{"type":"function","function":{"name":"clock","x":1}}"#,
        r#"{"type":"allowed_tools","allowed_tools":{}}"#,
    ] {
        let e = ask(&format!(r#","tool_choice":{extra}"#)).unwrap_err();
        assert_eq!(e.param, Some("tool_choice"), "{extra}");
    }
    let e = ask(r#","parallel_tool_calls":1"#).unwrap_err();
    assert_eq!(e.param, Some("parallel_tool_calls"));
    // Without tools it says nothing.
    assert!(go(r#","parallel_tool_calls":1"#).is_ok());
    assert!(go(r#","functions":[{"name":"a"}]"#).is_err());
}

#[test]
fn malformed_tool_messages() {
    let user = r#"{"role":"user","content":"q"}"#;
    let calls = |c: &str| format!(r#"{{"role":"assistant","content":null,"tool_calls":[{c}]}}"#);
    let good = r#"{"id":"a","type":"function","function":{"name":"x","arguments":"{}"}}"#;
    let result = r#"{"role":"tool","tool_call_id":"a","content":"r"}"#;
    let go = |messages: &[&str]| {
        let body = format!(r#"{{"model":"m","messages":[{}]}}"#, messages.join(","));
        request::chat(body.as_bytes())
    };
    assert!(go(&[user, &calls(good), result]).is_ok());
    let asked = calls(good);
    let bad: Vec<Vec<&str>> = vec![
        vec![user, result],
        vec![user, &asked],
        vec![user, &asked, user],
        vec![user, &asked, result, result],
        vec![
            user,
            &asked,
            r#"{"role":"tool","tool_call_id":"b","content":"r"}"#,
        ],
        vec![user, &asked, r#"{"role":"tool","content":"r"}"#],
        vec![user, &asked, r#"{"role":"tool","tool_call_id":"a"}"#],
        vec![
            user,
            &asked,
            r#"{"role":"tool","tool_call_id":"a","content":null}"#,
        ],
        vec![r#"{"role":"user","content":"q","tool_call_id":"a"}"#],
        vec![r#"{"role":"assistant","content":null}"#],
        vec![r#"{"role":"assistant","content":null,"tool_calls":[]}"#],
    ];
    for messages in &bad {
        assert_eq!(
            go(messages).unwrap_err().param,
            Some("messages"),
            "{messages:?}"
        );
    }
    for one in [
        "1",
        r#"{"id":"a","type":"function"}"#,
        r#"{"id":"","type":"function","function":{"name":"x","arguments":"{}"}}"#,
        r#"{"id":"a","type":"custom","function":{"name":"x","arguments":"{}"}}"#,
        r#"{"id":"a","type":"function","function":{"name":"x"}}"#,
        r#"{"id":"a","type":"function","function":{"name":"x","arguments":{}}}"#,
        r#"{"id":"a","type":"function","function":{"name":"x","arguments":"[]"}}"#,
        r#"{"id":"a","type":"function","function":{"name":"x","arguments":"{"}}"#,
        r#"{"id":"a","type":"function","function":{"name":"x y","arguments":"{}"}}"#,
    ] {
        let e = go(&[user, &calls(one), result]).unwrap_err();
        assert_eq!(e.param, Some("messages"), "{one}");
    }
    let twice = calls(&format!("{good},{good}"));
    assert!(go(&[user, &twice, result]).is_err());
}

#[test]
fn limits() {
    let one = |name: String, more: String| {
        format!(r#"{{"type":"function","function":{{"name":"{name}"{more}}}}}"#)
    };
    let go = |tools: &[String]| {
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"x"}}],"tools":[{}]}}"#,
            tools.join(",")
        );
        request::chat(body.as_bytes())
    };
    let many = |n| -> Vec<String> { (0..n).map(|i| one(format!("f{i}"), "".into())).collect() };
    assert!(go(&many(MAX_TOOLS)).is_ok());
    assert!(go(&many(MAX_TOOLS + 1)).is_err());
    let name = |n| [one("a".repeat(n), "".into())];
    assert!(go(&name(MAX_TOOL_NAME)).is_ok() && go(&name(MAX_TOOL_NAME + 1)).is_err());
    let described = |n, i: usize| {
        one(
            format!("d{i}"),
            format!(r#","description":"{}""#, "a".repeat(n)),
        )
    };
    assert!(go(&[described(MAX_DESCRIPTION, 0)]).is_ok());
    assert!(go(&[described(MAX_DESCRIPTION + 1, 0)]).is_err());
    let all: Vec<String> = (0..9).map(|i| described(MAX_DESCRIPTION, i)).collect();
    assert!(go(&all).is_err());
    let schema = |s: String| [one("a".into(), format!(r#","parameters":{s}"#))];
    let deep = |n: usize| format!("{{\"x\":{}{}}}", "[".repeat(n), "]".repeat(n));
    assert!(go(&schema(deep(MAX_SCHEMA_DEPTH - 1))).is_ok());
    assert!(go(&schema(deep(MAX_SCHEMA_DEPTH))).is_err());
    let long = |n| schema(format!(r#"{{"x":"{}"}}"#, "a".repeat(n)));
    assert!(go(&long(MAX_SCHEMA - 8)).is_ok());
    assert!(go(&long(MAX_SCHEMA - 7)).is_err());
}

#[test]
fn damage_never_panics() {
    let good = format!(
        r#"{{"model":"m","tools":[{CLOCK}],"tool_choice":"auto","messages":[{{"role":"user","content":"q"}},{{"role":"assistant","tool_calls":[{{"id":"a","type":"function","function":{{"name":"clock","arguments":"{{}}"}}}}]}},{{"role":"tool","tool_call_id":"a","content":"r"}}]}}"#
    );
    let good = good.as_bytes();
    assert!(request::chat(good).is_ok());
    for at in 0..good.len() {
        let _ = request::chat(&good[..at]);
        for byte in 0..=255 {
            let mut body = good.to_vec();
            body[at] = byte;
            if let Ok(r) = request::chat(&body) {
                let _ = r.turns_with(&PLAIN);
            }
        }
    }
    let parts: [&[u8]; 8] = [
        b"<call>",
        b"</call>",
        b"clock ",
        b"{}",
        b"\"",
        b"<ca",
        "é".as_bytes(),
        b" ",
    ];
    let mut random = Random(7);
    let r = ask(r#","stream":true,"stop":"é""#).unwrap();
    for _ in 0..20_000 {
        let text = random.bytes(&parts, 20);
        let pieces: Vec<&[u8]> = text.chunks(1 + random.below(5)).collect();
        // Every event is read as JSON.
        read_stream(&answer(&r, &pieces, Finish::Stop));
    }
}
