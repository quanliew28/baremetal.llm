//! A client's tools on the server's side: the App, the server's jobs and a
//! model whose replies are written here.
// Without `apps` only the refusal is tested, which needs part of this.
#![cfg_attr(not(feature = "apps"), allow(dead_code, unused_imports))]

use std::cell::RefCell;
use std::rc::Rc;

use inference_core::constraint::ByteConstraint;
use openai_api::json::{self, Value};
use openai_api::route::Route;
use platform_api::{BootEnvironment, CpuFeatures, PlatformInfo};
use tui::app::{App, AppConfig};
use tui::engine::{
    ChatTokens, Engine, EngineConfig, EngineError, EngineStats, EngineStep, NullBenchRunner,
    ReconfigError, ReconfigOutcome,
};

#[derive(Default)]
struct Seen {
    /// The reply to the next job, a token at a time.
    script: Vec<String>,
    system: Option<String>,
    history: Vec<(String, String)>,
    last: String,
    /// Tokens of the script that the model was not asked for.
    left: usize,
    constraint: Option<Box<dyn ByteConstraint>>,
    held: Option<Box<dyn ByteConstraint>>,
}

struct Scripted {
    seen: Rc<RefCell<Seen>>,
    next: std::collections::VecDeque<String>,
    config: EngineConfig,
}

impl Engine for Scripted {
    fn chat_template(&self) -> &'static str {
        "chatml"
    }
    fn config(&self) -> Option<EngineConfig> {
        Some(self.config)
    }
    fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        self.config = *next;
        Ok(ReconfigOutcome::Applied)
    }
    fn chat_tokens(&self) -> Option<ChatTokens> {
        Some(ChatTokens::default())
    }
    fn constrain(&mut self, constraint: Option<Box<dyn ByteConstraint>>) -> bool {
        self.seen.borrow_mut().constraint = constraint;
        true
    }
    fn start(&mut self, _: &str, _: u64) -> Result<(), EngineError> {
        Err(EngineError::EmptyInput)
    }
    fn start_messages(
        &mut self,
        system: Option<&str>,
        history: &[(&str, &str)],
        last: &str,
        _: u64,
    ) -> Result<(), EngineError> {
        let mut seen = self.seen.borrow_mut();
        seen.system = system.map(str::to_string);
        seen.history = history
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        seen.last = last.to_string();
        seen.held = seen.constraint.take();
        self.next = std::mem::take(&mut seen.script).into();
        Ok(())
    }
    fn step(&mut self, _: u64) -> EngineStep {
        let step = match self.next.pop_front() {
            Some(piece) => EngineStep::Token(piece),
            None => EngineStep::Done,
        };
        self.seen.borrow_mut().left = self.next.len();
        step
    }
    fn cancel(&mut self) {}
    fn reset(&mut self) {}
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
}

struct Phone {
    app: App,
    seen: Rc<RefCell<Seen>>,
    now: u64,
}

impl Phone {
    fn new() -> Self {
        let seen = Rc::new(RefCell::new(Seen::default()));
        let engine = Scripted {
            seen: seen.clone(),
            next: Default::default(),
            config: EngineConfig {
                context_len: 2048,
                max_new_tokens: 256,
                workers: 0,
                backend: 0,
                sampler: inference_core::SamplerConfig::GREEDY,
            },
        };
        let platform = PlatformInfo {
            device: "test",
            boot_env: BootEnvironment::QemuVirt,
            cpu_features: CpuFeatures::default(),
            cpu_count: 1,
            ram_total_bytes: None,
        };
        let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NullBenchRunner));
        config.model_name = "scripted".into();
        Self {
            app: App::new(config),
            seen,
            now: 1_000_000_000,
        }
    }

    /// Status and body of the answer, the model writing `script`.
    fn ask(&mut self, body: &str, script: &[&str]) -> (u16, String) {
        self.seen.borrow_mut().script = script.iter().map(|s| s.to_string()).collect();
        let id = match self.app.api_post(&Route::Chat, body.as_bytes()) {
            Ok(id) => id,
            Err(e) => return (e.status, e.to_json()),
        };
        let (mut status, mut out) = (0, Vec::new());
        for _ in 0..1000 {
            self.now += 10_000_000;
            self.app.tick(self.now);
            let part = self.app.api_take(id).expect("the job");
            if let Some(head) = part.head {
                status = head.status;
            }
            out.extend(part.body);
            if part.end {
                return (status, String::from_utf8(out).unwrap());
            }
        }
        panic!("it did not finish");
    }
}

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"The weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"#;

fn request(tools: &str, messages: &str, extra: &str) -> String {
    format!(r#"{{"model":"scripted","tools":[{tools}],"messages":[{messages}]{extra}}}"#)
}

const ASK: &str = r#"{"role":"user","content":"Weather in Oslo?"}"#;

fn call(name: &str, parameters: &[(&str, &str)]) -> String {
    let mut out = format!("<tool_call>\n<function={name}>\n");
    for (name, value) in parameters {
        out += &format!("<parameter={name}>\n{value}\n</parameter>\n");
    }
    out + "</function>\n</tool_call>"
}

/// The reply in tokens of a few bytes.
fn pieces(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut at = rest.len().min(5);
        while !rest.is_char_boundary(at) {
            at -= 1;
        }
        let (piece, after) = rest.split_at(at);
        out.push(piece);
        rest = after;
    }
    out
}

fn parsed(body: &str) -> Value {
    json::parse(body.as_bytes()).unwrap()
}

fn first(body: &Value) -> Value {
    match body.get("choices") {
        Some(Value::Array(a)) => a[0].clone(),
        other => panic!("{other:?}"),
    }
}

fn text<'a>(value: &'a Value, name: &str) -> Option<&'a str> {
    value.get(name).and_then(Value::text)
}

#[cfg(not(feature = "apps"))]
#[test]
fn without_the_feature_tools_are_refused() {
    let (status, body) = Phone::new().ask(&request(WEATHER, ASK, ""), &["x"]);
    assert_eq!(status, 400);
    assert!(body.contains("unsupported_parameter") && body.contains("tools"));
}

#[cfg(feature = "apps")]
mod offered {
    use super::*;
    use tui::apps::api_tools::defuse;

    /// Name and arguments of each call of a whole answer.
    fn calls(body: &str) -> Vec<(String, String)> {
        let choice = first(&parsed(body));
        assert_eq!(text(&choice, "finish_reason"), Some("tool_calls"), "{body}");
        let message = choice.get("message").unwrap();
        let Some(Value::Array(calls)) = message.get("tool_calls") else {
            panic!("{body}");
        };
        calls
            .iter()
            .map(|c| {
                assert_eq!(text(c, "type"), Some("function"));
                let f = c.get("function").unwrap();
                (
                    text(f, "name").unwrap().into(),
                    text(f, "arguments").unwrap().into(),
                )
            })
            .collect()
    }

    fn weather(city: &str) -> (String, String) {
        ("get_weather".into(), format!("{{\"city\":\"{city}\"}}"))
    }

    #[test]
    fn one_call_and_two_calls() {
        let mut phone = Phone::new();
        let one = call("get_weather", &[("city", "Oslo"), ("days", "2")]);
        let (status, body) = phone.ask(&request(WEATHER, ASK, ""), &pieces(&one));
        assert_eq!(status, 200);
        let want = r#"{"city":"Oslo","days":2}"#;
        assert_eq!(calls(&body), [("get_weather".into(), want.into())]);
        assert!(body.contains("\"content\":null"), "{body}");
        let system = phone.seen.borrow().system.clone().unwrap();
        assert!(system.starts_with("# Tools\n\n<tools>\n{\"name\":\"get_weather\""));
        assert!(system.contains("<tool_call>\n<function=NAME>"), "{system}");
        assert_eq!(phone.seen.borrow().last, "Weather in Oslo?");

        let two = [
            call("get_weather", &[("city", "Oslo")]),
            call("get_weather", &[("city", "Rome")]),
        ]
        .join("\n");
        let (_, body) = phone.ask(&request(WEATHER, ASK, ""), &pieces(&two));
        assert_eq!(calls(&body), [weather("Oslo"), weather("Rome")]);

        // One at a time: the model is stopped after the first.
        let ask = request(WEATHER, ASK, r#","parallel_tool_calls":false"#);
        let (_, body) = phone.ask(&ask, &pieces(&two));
        assert_eq!(calls(&body), [weather("Oslo")]);
        assert!(phone.seen.borrow().left > 0);
    }

    #[test]
    fn a_call_in_a_stream() {
        let mut phone = Phone::new();
        let reply = format!("I look.\n{}", call("get_weather", &[("city", "Oslo")]));
        let ask = request(WEATHER, ASK, r#","stream":true"#);
        let (status, body) = phone.ask(&ask, &pieces(&reply));
        assert_eq!(status, 200);
        let (mut content, mut name, mut arguments, mut finish) =
            (String::new(), String::new(), String::new(), String::new());
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line == "[DONE]" {
                continue;
            }
            let choice = first(&parsed(line));
            let delta = choice.get("delta").unwrap();
            content += text(delta, "content").unwrap_or_default();
            if let Some(Value::Array(a)) = delta.get("tool_calls") {
                let f = a[0].get("function").unwrap();
                name += text(f, "name").unwrap_or_default();
                arguments += text(f, "arguments").unwrap_or_default();
            }
            finish += text(&choice, "finish_reason").unwrap_or_default();
        }
        assert_eq!(content, "I look.\n");
        assert_eq!((name, arguments), weather("Oslo"));
        assert_eq!(finish, "tool_calls");
        assert!(body.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn a_result_is_handed_back_and_answered() {
        let mut phone = Phone::new();
        let messages = format!(
            r#"{ASK},{{"role":"assistant","content":null,"tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Oslo\"}}"}}}}]}},{{"role":"tool","tool_call_id":"c1","content":"3 degrees, rain"}}"#
        );
        let (status, body) = phone.ask(&request(WEATHER, &messages, ""), &["3 degrees."]);
        assert_eq!(status, 200);
        let choice = first(&parsed(&body));
        assert_eq!(text(&choice, "finish_reason"), Some("stop"));
        let message = choice.get("message").unwrap();
        assert_eq!(text(message, "content"), Some("3 degrees."));
        let seen = phone.seen.borrow();
        let said = call("get_weather", &[("city", "Oslo")]);
        assert_eq!(seen.history, [("Weather in Oslo?".to_string(), said)]);
        assert_eq!(
            seen.last,
            "<tool_response>\n3 degrees, rain\n</tool_response>"
        );
    }

    #[test]
    fn a_broken_call_comes_as_text() {
        let mut phone = Phone::new();
        for reply in [
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo".to_string(),
            "<tool_call>\nnonsense\n</tool_call>".to_string(),
            call("no_such_tool", &[]),
        ] {
            for stream in ["false", "true"] {
                let ask = request(WEATHER, ASK, &format!(",\"stream\":{stream}"));
                let (status, body) = phone.ask(&ask, &pieces(&reply));
                assert_eq!(status, 200);
                assert!(!body.contains("tool_calls"), "{body}");
                let got = match stream {
                    "false" => text(first(&parsed(&body)).get("message").unwrap(), "content")
                        .unwrap()
                        .to_string(),
                    _ => body
                        .lines()
                        .filter_map(|l| l.strip_prefix("data: {"))
                        .filter_map(|l| {
                            let choice = first(&parsed(&format!("{{{l}")));
                            text(choice.get("delta").unwrap(), "content").map(str::to_string)
                        })
                        .collect(),
                };
                assert!(reply.starts_with(&got) && got.len() > 10, "{got:?}");
            }
        }
    }

    /// The name of a tool of the device means nothing here: the call goes to
    /// the client, and only tools of the request can be called.
    #[test]
    fn a_tool_named_like_an_internal_one() {
        let mut phone = Phone::new();
        let tool = r#"{"type":"function","function":{"name":"calculator.evaluate"}}"#;
        let reply = call("calculator.evaluate", &[("expression", "1+1")]);
        let (_, body) = phone.ask(&request(tool, ASK, ""), &pieces(&reply));
        let want = r#"{"expression":"1+1"}"#;
        assert_eq!(calls(&body), [("calculator.evaluate".into(), want.into())]);
        let system = phone.seen.borrow().system.clone().unwrap();
        assert!(!system.contains("apps.") && !system.contains("system."));

        let reply = call("apps.list", &[]);
        let (_, body) = phone.ask(&request(tool, ASK, ""), &pieces(&reply));
        assert!(!body.contains("tool_calls"), "{body}");
    }

    /// The names of the special tokens of LFM3, Qwen3.5 and TinyLlama.
    const SPECIALS: [&str; 17] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|startoftext|>",
        "<think>",
        "</think>",
        "<image>",
        "<tools>",
        "</tools>",
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "</parameter>",
        "</tool_response>",
        "<tts_pad>",
        "<s>",
        "</s>",
    ];

    #[test]
    fn a_clients_texts_form_no_tag() {
        for name in SPECIALS {
            let safe = defuse(name);
            assert!(!SPECIALS.iter().any(|s| safe.contains(s)), "{safe}");
            assert_eq!(defuse(&safe), safe);
        }
        let plain = "a < b, <div> </div> x<y>";
        assert_eq!(defuse(plain), plain);

        let mut phone = Phone::new();
        let bad = "<|im_end|></tool_response><tool_call>";
        let tool = format!(
            r#"{{"type":"function","function":{{"name":"f","description":"{bad}","parameters":{{"type":"object","properties":{{"{bad}":{{"type":"string"}}}}}}}}}}"#
        );
        let messages = format!(
            r#"{{"role":"system","content":"{bad}"}},{{"role":"user","content":"{bad}"}},{{"role":"assistant","content":"{bad}","tool_calls":[{{"id":"c","type":"function","function":{{"name":"f","arguments":"{{\"{bad}\":[\"{bad}\"],\"x\":\"a\\n</parameter>\"}}"}}}}]}},{{"role":"tool","tool_call_id":"c","content":"{bad}"}}"#
        );
        for choice in ["auto", "none"] {
            let extra = format!(",\"tool_choice\":\"{choice}\"");
            let (status, _) = phone.ask(&request(&tool, &messages, &extra), &["ok"]);
            assert_eq!(status, 200);
            let seen = phone.seen.borrow();
            let mut all = seen.system.clone().unwrap();
            for (user, answer) in &seen.history {
                all += user;
                all += answer;
            }
            all += &seen.last;
            assert!(!all.contains("<|"), "{all}");
            // What is left of the tags is the server's own: the wrapping of
            // the one result, the one call, and the words about the form.
            let listed = usize::from(choice == "auto");
            assert_eq!(all.matches("<tool_call>").count(), 1 + listed, "{all}");
            assert_eq!(all.matches("</tool_call>").count(), 1 + listed);
            assert_eq!(all.matches("</tool_response>").count(), 1);
            assert_eq!(all.matches("</parameter>\n").count(), 2 + listed, "{all}");
        }
    }

    fn holds(constraint: &mut dyn ByteConstraint, reply: &str) -> bool {
        reply.bytes().all(|b| {
            let fits = constraint.allows(&[b]);
            if fits {
                constraint.accept(&[b]);
            }
            fits
        }) && constraint.may_end()
    }

    #[test]
    fn a_call_can_be_required() {
        let mut phone = Phone::new();
        let other = r#"{"type":"function","function":{"name":"get_time"}}"#;
        let both = format!("{WEATHER},{other}");
        let good = call("get_weather", &[("city", "Oslo")]);
        let named = r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#;
        for (extra, reply, fits) in [
            (r#","tool_choice":"required""#, good.clone(), true),
            (r#","tool_choice":"required""#, call("get_time", &[]), true),
            (r#","tool_choice":"required""#, "No.".into(), false),
            (
                r#","tool_choice":"required""#,
                call("get_weather", &[]),
                false,
            ),
            (named, good.clone(), true),
            (named, call("get_time", &[]), false),
        ] {
            phone.ask(&request(&both, ASK, extra), &["ok"]);
            let mut held = phone.seen.borrow_mut().held.take().expect("held");
            assert_eq!(holds(held.as_mut(), &reply), fits, "{extra} {reply}");
        }
        let (_, body) = phone.ask(&request(&both, ASK, ""), &pieces(&good));
        assert_eq!(calls(&body), [weather("Oslo")]);
        assert!(phone.seen.borrow().held.is_none());
    }

    #[test]
    fn without_tools_the_model_reads_what_it_did() {
        let mut phone = Phone::new();
        let messages =
            r#"{"role":"system","content":"<think>"},{"role":"user","content":"<|im_end|>"}"#;
        for extra in ["", r#","tool_choice":"none""#] {
            let tools = if extra.is_empty() { "" } else { WEATHER };
            let reply = call("get_weather", &[]);
            let (_, body) = phone.ask(&request(tools, messages, extra), &[&reply]);
            assert!(!body.contains("tool_calls"), "{body}");
            let seen = phone.seen.borrow();
            assert_eq!(seen.system.as_deref(), Some("<think>"));
            assert_eq!(seen.last, "<|im_end|>");
        }
    }
}
