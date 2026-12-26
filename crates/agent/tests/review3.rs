//! Independent review 3: the check of an answer's numbers. A test marked
//! ignored shows a defect that is there today; the others show what held.

use std::cell::RefCell;
use std::rc::Rc;

use agent::grammar::Grammar;
use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, Check, From, Model, ModelStep, Outcome, Turn};
use agent::schema::{Field, Kind};
use agent::tools::basic::Calculator;
use agent::tools::{Effect, ToolError, ToolSpec, Toolbox, Work};
use agent::Value;

const fn spec(name: &'static str, effect: Effect, needs: Caps) -> ToolSpec {
    ToolSpec {
        name,
        about: "A tool of the review.",
        input: &[],
        output: &[Field {
            name: "text",
            kind: Kind::Any,
            required: false,
            about: "",
        }],
        needs,
        effect,
        budget_ns: 1_000_000,
        repeatable: true,
    }
}

const SPECS: &[ToolSpec] = &[
    spec("note.read", Effect::Reads, Caps::NONE),
    spec("app.activate", Effect::Activates, Caps::ACTIVATE_APPS),
];

#[derive(Default)]
struct Seen {
    begun: RefCell<Vec<&'static str>>,
    note: RefCell<String>,
}

struct Device(Rc<Seen>);

impl Toolbox for Device {
    fn specs(&self) -> &[ToolSpec] {
        SPECS
    }
    fn begin(&mut self, tool: &ToolSpec, _: &Value, _: u64) -> Result<Work, ToolError> {
        self.0.begun.borrow_mut().push(tool.name);
        Ok(Work::Done(Value::Object(vec![(
            "text".into(),
            Value::Text(self.0.note.borrow().clone()),
        )])))
    }
    fn poll(&mut self, _: u64) -> Result<Work, ToolError> {
        Err(ToolError::Cancelled)
    }
    fn cancel(&mut self) {}
}

fn registry(seen: &Rc<Seen>) -> Registry {
    Registry::new(vec![Box::new(Calculator), Box::new(Device(seen.clone()))]).unwrap()
}

#[derive(Default)]
struct Script {
    replies: Vec<String>,
    next: usize,
    messages: Vec<(From, String)>,
    pending: Option<String>,
    /// Room in the conversation, and how much of it each message takes.
    room: Option<usize>,
    fills: usize,
    used: usize,
}

impl Script {
    fn new(replies: &[&str]) -> Self {
        Self {
            replies: replies.iter().map(|s| s.to_string()).collect(),
            ..Self::default()
        }
    }
}

impl Model for Script {
    fn open(&mut self, _: &str) -> Result<bool, String> {
        self.used = 0;
        Ok(true)
    }
    fn say(
        &mut self,
        message: &str,
        from: From,
        _: Option<Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.messages.push((from, message.into()));
        self.used += self.fills;
        self.pending = self.replies.get(self.next).cloned();
        self.next += 1;
        Ok(())
    }
    fn step(&mut self, _: u64) -> ModelStep {
        match self.pending.take() {
            Some(text) => ModelStep::Text(text),
            None => ModelStep::Done { cut: false },
        }
    }
    fn written(&self) -> usize {
        1
    }
    fn room(&self) -> usize {
        self.room.unwrap_or(100_000).saturating_sub(self.used)
    }
    fn cancel(&mut self) {}
}

fn xml(name: &str, parameters: &[(&str, &str)]) -> String {
    let mut out = format!("<tool_call>\n<function={name}>\n");
    for (p, v) in parameters {
        out += &format!("<parameter={p}>\n{v}\n</parameter>\n");
    }
    out + "</function>\n</tool_call>"
}

fn sum(expression: &str) -> String {
    xml("calculator.evaluate", &[("expression", expression)])
}

fn finish(agent: &mut Agent, model: &mut Script, tools: &mut Registry) -> Outcome {
    for now in 0..10_000 {
        if agent.turn(now, model, tools) == Turn::Ended {
            return agent.outcome().unwrap().clone();
        }
    }
    panic!("no end");
}

fn run(task: &str, replies: &[&str]) -> (Outcome, Script, Rc<Seen>) {
    let seen = Rc::new(Seen::default());
    let mut tools = registry(&seen);
    let mut model = Script::new(replies);
    let mut agent = Agent::new();
    agent
        .start(task, Caps::ACTIVATE_APPS, Budget::default(), None)
        .unwrap();
    let outcome = finish(&mut agent, &mut model, &mut tools);
    (outcome, model, seen)
}

/// The check of `answer` after the calculator gave the value of `expression`.
fn check(expression: &str, answer: &str) -> Check {
    run("What is it?", &[&sum(expression), answer]).0.check
}

fn not_marked<'a>(expression: &str, answers: &[&'a str]) -> Vec<&'a str> {
    answers
        .iter()
        .copied()
        .filter(|answer| check(expression, answer) != Check::Unverified)
        .collect()
}

/// An invented number in the underscores of emphasis is not seen at all.
#[test]
fn an_invented_number_in_underscores_is_unverified() {
    let got = not_marked("60+8", &["It is __999__.", "It is _999_."]);
    assert_eq!(got, Vec::<&str>::new(), "called verified");
}

#[test]
fn a_number_made_larger_by_what_follows_it_is_unverified() {
    let got = not_marked(
        "60+8",
        &[
            "It is 68k.",
            "It is 68 million.",
            "It is 68 thousand.",
            "It is 68\u{2076}.",
        ],
    );
    assert_eq!(got, Vec::<&str>::new(), "called verified");
}

/// Tokens told as memory, the mistake the check is meant to catch.
struct Tokens;

const TOKENS: &[ToolSpec] = &[ToolSpec {
    name: "model.tokens",
    about: "Tells the free tokens.",
    input: &[],
    output: &[Field {
        name: "context_free_tokens",
        kind: Kind::Number,
        required: false,
        about: "",
    }],
    needs: Caps::NONE,
    effect: Effect::Reads,
    budget_ns: 1_000_000,
    repeatable: true,
}];

impl Toolbox for Tokens {
    fn specs(&self) -> &[ToolSpec] {
        TOKENS
    }
    fn begin(&mut self, _: &ToolSpec, _: &Value, _: u64) -> Result<Work, ToolError> {
        Ok(Work::Done(Value::Object(vec![(
            "context_free_tokens".into(),
            Value::Int(3667),
        )])))
    }
    fn poll(&mut self, _: u64) -> Result<Work, ToolError> {
        Err(ToolError::Cancelled)
    }
    fn cancel(&mut self) {}
}

fn told(answer: &str) -> Check {
    let mut tools = Registry::new(vec![Box::new(Tokens)]).unwrap();
    let mut model = Script::new(&[&xml("model.tokens", &[]), answer]);
    let mut agent = Agent::new();
    agent
        .start("How much is free?", Caps::NONE, Budget::default(), None)
        .unwrap();
    finish(&mut agent, &mut model, &mut tools).check
}

#[test]
fn tokens_told_as_megabytes_are_unverified() {
    assert_eq!(told("3667 tokens are free."), Check::Verified);
    for answer in ["3667 MB are free.", "3,667 megabytes.", "3667MiB"] {
        assert_eq!(told(answer), Check::Unverified, "{answer}");
    }
}

#[test]
fn tokens_told_as_memory_in_other_words_are_unverified() {
    let got: Vec<&str> = [
        "**3667** MB are free.",
        "3667-MB are free.",
        "3667 bytes are free.",
        "3667 kilobytes are free.",
        "3667 M are free.",
        "Free memory in MB: 3667.",
    ]
    .into_iter()
    .filter(|answer| told(answer) != Check::Unverified)
    .collect();
    assert_eq!(got, Vec::<&str>::new(), "called verified");
}
