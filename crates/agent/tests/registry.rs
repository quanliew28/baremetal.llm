//! Finding, checking and running tools, and the calculator.

use std::cell::Cell;
use std::rc::Rc;

use agent::json;
use agent::policy::Caps;
use agent::registry::{Duplicate, Registry};
use agent::schema::{Field, Kind};
use agent::tools::basic::{evaluate, Calculator, MAX_EXPRESSION, MAX_NESTING};
use agent::tools::{Effect, ToolError, ToolSpec, Toolbox, Work};
use agent::Value;

const SPEC: ToolSpec = ToolSpec {
    name: "note.write",
    about: "Writes a note.",
    input: &[Field {
        name: "text",
        kind: Kind::Text(8),
        required: true,
        about: "",
    }],
    output: &[Field {
        name: "length",
        kind: Kind::Number,
        required: true,
        about: "",
    }],
    needs: Caps::WRITE_MEMORY,
    effect: Effect::Drafts,
    budget_ns: 100,
    repeatable: false,
};

#[derive(Default)]
struct Counts {
    begun: Cell<u32>,
    cancelled: Cell<u32>,
}

struct Note {
    specs: [ToolSpec; 1],
    counts: Rc<Counts>,
    wrong: bool,
    waits: bool,
}

impl Note {
    fn new(counts: &Rc<Counts>) -> Self {
        Self {
            specs: [SPEC],
            counts: counts.clone(),
            wrong: false,
            waits: false,
        }
    }
    fn done(&self) -> Work {
        let value = match self.wrong {
            true => Value::Text("no".into()),
            false => Value::Int(3),
        };
        Work::Done(Value::Object(vec![("length".into(), value)]))
    }
}

impl Toolbox for Note {
    fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }
    fn begin(&mut self, _: &ToolSpec, _: &Value, _: u64) -> Result<Work, ToolError> {
        self.counts.begun.set(self.counts.begun.get() + 1);
        Ok(match self.waits {
            true => Work::Running,
            false => self.done(),
        })
    }
    fn poll(&mut self, now_ns: u64) -> Result<Work, ToolError> {
        Ok(match now_ns >= 50 {
            true => self.done(),
            false => Work::Running,
        })
    }
    fn cancel(&mut self) {
        self.counts.cancelled.set(self.counts.cancelled.get() + 1);
    }
}

fn input(text: &str) -> Value {
    json::parse(text.as_bytes()).unwrap()
}

#[test]
fn name_then_arguments_then_capability_then_the_call() {
    let counts = Rc::new(Counts::default());
    let mut r = Registry::new(vec![Box::new(Note::new(&counts))]).unwrap();
    let bad = input(r#"{"text":"far too long to write"}"#);
    let good = input(r#"{"text":"hi"}"#);
    assert!(matches!(
        r.call("note.read", &bad, Caps::NONE, 0),
        Err(ToolError::UnknownTool)
    ));
    assert!(matches!(
        r.call("note.write", &bad, Caps::NONE, 0),
        Err(ToolError::BadArgument(_))
    ));
    assert!(matches!(
        r.call("note.write", &good, Caps::READ_MEMORY, 0),
        Err(ToolError::Denied(Caps::WRITE_MEMORY))
    ));
    assert_eq!(counts.begun.get(), 0);
    assert!(matches!(
        r.call("note.write", &good, Caps::WRITE_MEMORY, 0),
        Ok(Work::Done(_))
    ));
    assert_eq!(counts.begun.get(), 1);
}

#[test]
fn a_name_is_offered_by_one_toolbox_only() {
    let counts = Rc::new(Counts::default());
    let twice = Registry::new(vec![
        Box::new(Note::new(&counts)),
        Box::new(Calculator),
        Box::new(Note::new(&counts)),
    ]);
    assert_eq!(twice.unwrap_err(), Duplicate("note.write"));
}

#[test]
fn the_time_of_a_running_call_is_kept() {
    let counts = Rc::new(Counts::default());
    let mut note = Note::new(&counts);
    note.waits = true;
    let mut r = Registry::new(vec![Box::new(note)]).unwrap();
    let good = input(r#"{"text":"hi"}"#);
    let caps = Caps::WRITE_MEMORY;
    assert!(matches!(
        r.call("note.write", &good, caps, 0),
        Ok(Work::Running)
    ));
    assert!(matches!(r.poll(10), Ok(Work::Running)));
    assert!(matches!(r.poll(60), Ok(Work::Done(_))));
    assert!(matches!(r.poll(61), Err(ToolError::Cancelled)));

    r.call("note.write", &good, caps, 0).unwrap();
    assert!(matches!(r.poll(101), Err(ToolError::TimedOut)));
    assert_eq!(counts.cancelled.get(), 1);

    r.call("note.write", &good, caps, 0).unwrap();
    r.postpone(1_000);
    assert!(matches!(r.poll(1_000), Ok(Work::Done(_))));
}

#[cfg(debug_assertions)]
#[test]
fn a_result_that_is_not_as_declared_is_an_error() {
    let counts = Rc::new(Counts::default());
    let mut note = Note::new(&counts);
    note.wrong = true;
    let mut r = Registry::new(vec![Box::new(note)]).unwrap();
    let result = r.call(
        "note.write",
        &input(r#"{"text":"hi"}"#),
        Caps::WRITE_MEMORY,
        0,
    );
    assert!(matches!(result, Err(ToolError::Failed(_))));
}

#[test]
fn the_nearest_name_and_the_texts() {
    let names = ["calculator.evaluate", "device.read", "app.install"];
    let near = |n| Registry::nearest(n, names.iter().copied());
    assert_eq!(near("device.raed"), Some("device.read"));
    assert_eq!(near("apps.install"), Some("app.install"));
    assert!(near(&"x".repeat(100_000)).is_some());

    let value = input(r#"{"a":[1,2.5,true,null,"<q\"\n"],"b":{}}"#);
    assert_eq!(
        Registry::result_text(&value, 100),
        r#"{"a":[1,2.5,true,null,"\u003cq\"\n"],"b":{}}"#
    );
    let long = Value::Array(vec![Value::Text("é".repeat(100)); 1_000]);
    for limit in 0..40 {
        let text = Registry::result_text(&long, limit);
        assert!(text.len() <= limit, "{limit}: {text}");
    }
    assert!(Registry::result_text(&long, 30).ends_with("…[cut]"));
    let error = ToolError::Failed("é".repeat(100));
    assert!(Registry::error_text(&error, None, 20).len() <= 20);
}

fn value(text: &str) -> Value {
    evaluate(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

#[test]
fn whole_numbers_are_exact() {
    for (text, n) in [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("2^3^2", 512),
        ("-2^2", -4),
        ("(-2)^2", 4),
        ("2*-3", -6),
        ("--3", 3),
        ("+4-+1", 3),
        ("7%3", 1),
        ("-7%3", 2),
        ("12/4/3", 1),
        ("10-2-3", 5),
        ("sqrt(144)+1", 13),
        ("sqrt(sqrt(16))*2", 4),
        ("99999999999*99999999999", 9_999_999_999_800_000_000_001),
        ("1^99999999999", 1),
        ("(-1)^99999999999", -1),
        ("0^0", 1),
        ("170141183460469231731687303715884105727-1", i128::MAX - 1),
    ] {
        assert_eq!(value(text), Value::Int(n), "{text}");
    }
}

#[test]
fn fractions_are_numbers_with_a_point() {
    for (text, n) in [
        ("7/2", 3.5),
        ("0.5*4", 2.0),
        ("2^-2", 0.25),
        ("2^-2*3", 0.75),
        ("sqrt(2)", std::f64::consts::SQRT_2),
        ("9^0.5", 3.0),
        ("sqrt(0.0)", 0.0),
        ("sqrt(10000000000000000000000.0)", 1e11),
        ("5.5%2", 1.5),
    ] {
        match value(text) {
            Value::Float(got) => assert!((got - n).abs() <= n.abs() * 1e-15, "{text}: {got}"),
            Value::Int(got) => assert_eq!(got as f64, n, "{text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}

#[test]
fn what_has_no_value_says_why() {
    for (text, why) in [
        ("", "too early"),
        ("1+", "too early"),
        ("1/0", "division by zero"),
        ("1%(2-2)", "division by zero"),
        ("2^200", "too big"),
        ("170141183460469231731687303715884105727+1", "too big"),
        ("999999999999999999999999999999999999999999", "too big"),
        ("10.0^999", "too big"),
        ("sqrt(-1)", "negative"),
        ("sqrt 4", "brackets"),
        ("2^0.3", "whole-number"),
        ("(1", "not closed"),
        ("1)", "not opened"),
        ("1 2", "unexpected '2'"),
        ("é", "unexpected 'é'"),
        ("1..2", "not a number"),
        ("x", "unexpected"),
    ] {
        let error = evaluate(text).unwrap_err();
        assert!(error.contains(why), "{text}: {error}");
    }
    assert!(evaluate(&"1".repeat(MAX_EXPRESSION + 1)).is_err());
    let deep = |n| format!("{}1{}", "(".repeat(n), ")".repeat(n));
    assert_eq!(value(&deep(MAX_NESTING)), Value::Int(1));
    assert!(evaluate(&deep(MAX_NESTING + 1)).is_err());
}

#[test]
fn no_expression_panics() {
    let parts = [
        "1",
        "0",
        "9999999999999999999999",
        "+",
        "-",
        "*",
        "/",
        "%",
        "^",
        "(",
        ")",
        "sqrt",
        ".",
        " ",
        "é",
    ];
    let mut seed = 0x1234_5678_u64;
    for _ in 0..50_000 {
        let mut text = String::new();
        for _ in 0..seed % 24 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            text.push_str(parts[(seed % parts.len() as u64) as usize]);
        }
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let _ = evaluate(&text);
    }
}
