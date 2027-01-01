//! The builder with scripted models, and the catalogue it begins with.

use std::rc::Rc;

use agent::grammar::Grammar;
use agent::run::{From, Model, ModelStep};
use app_host::builder::{Builder, Limits, Made, Progress};
use app_host::catalogue::TEMPLATES;
use app_host::trial::trial;
use applang::edit::{apply, parse_edits};
use applang::parser::parse;
use applang::print::print;

/// Says the given replies, if the grammar lets it.
struct Script {
    replies: Vec<&'static str>,
    heard: Vec<String>,
    next: usize,
    pending: Option<&'static str>,
    held: bool,
}

impl Script {
    fn new(replies: &[&'static str]) -> Self {
        Self {
            replies: replies.to_vec(),
            heard: Vec::new(),
            next: 0,
            pending: None,
            held: true,
        }
    }
}

impl Model for Script {
    fn open(&mut self, _: &str) -> Result<bool, String> {
        Ok(true)
    }
    fn say(
        &mut self,
        message: &str,
        _: From,
        grammar: Option<Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.heard.push(message.into());
        let reply = *self.replies.get(self.next).ok_or("no more replies")?;
        self.next += 1;
        let mut grammar = grammar.ok_or("no grammar")?;
        let fits = grammar.allows(reply.as_bytes()) && {
            grammar.accept(reply.as_bytes());
            grammar.may_end()
        };
        assert_eq!(fits, self.held, "{reply:?} to {message}");
        self.pending = Some(reply);
        Ok(())
    }
    fn step(&mut self, _: u64) -> ModelStep {
        match self.pending.take() {
            Some(text) => ModelStep::Text(text.into()),
            None => ModelStep::Done { cut: false },
        }
    }
    fn written(&self) -> usize {
        10
    }
    fn room(&self) -> usize {
        10_000
    }
    fn cancel(&mut self) {}
}

fn finish(mut builder: Builder, model: &mut Script) -> Progress {
    for now in 0..1_000 {
        match builder.turn(now, model) {
            Progress::Working => {}
            end => return end,
        }
    }
    panic!("no end")
}

fn done(progress: Progress) -> (String, Made) {
    match progress {
        Progress::Done { source, made } => (source, made),
        other => panic!("{other:?}"),
    }
}

fn passes(source: &str) {
    let program = applang::compile::compile(source).unwrap_or_else(|e| panic!("{}", e[0]));
    let uses = program.uses.clone();
    let report = trial(&Rc::new(program), &uses, Default::default(), &[]);
    assert!(report.passed(), "{:?}\n{source}", report.first_failure);
    assert!(report.tested.own_passed > 0);
}

#[test]
fn every_template_and_every_feature_works_alone_and_with_the_others() {
    for t in TEMPLATES {
        let parsed = parse(t.source);
        assert!(parsed.diagnostics.is_empty(), "{}", t.id);
        passes(t.source);
        let mut all = parsed.app.clone();
        for f in t.features {
            let edits = parse_edits(f.edits).unwrap_or_else(|d| panic!("{} {}: {d}", t.id, f.id));
            let alone = apply(&parsed.app, &edits).unwrap_or_else(|d| panic!("{}: {d}", f.id));
            passes(&print(&alone));
            all = apply(&all, &edits).unwrap_or_else(|d| panic!("{}: {d}", f.id));
        }
        passes(&print(&all));
    }
}

#[test]
fn a_new_app_from_a_template_a_feature_and_an_edit() {
    let mut model = Script::new(&[
        "calculator",
        "scientific",
        "button-size",
        "large",
        "new-text",
        "top \"Sums\"",
    ]);
    let builder = Builder::create(
        "a scientific calculator with large buttons and a title",
        TEMPLATES,
        Limits::default(),
    );
    let (source, made) = done(finish(builder.unwrap(), &mut model));
    passes(&source);
    assert_eq!(made.template, Some("calculator"));
    assert_eq!(made.features, ["scientific"]);
    assert_eq!(made.changes, ["button-size large"]);
    assert_eq!(made.edits.len(), 1);
    assert!(source.contains("sqrt(") && source.contains("text(\"Sums\")"));
    // A feature that is in is not offered again.
    assert!(model.heard[1].contains("scientific:") && !model.heard[2].contains("scientific:"));
}

fn counter(request: &str) -> Builder {
    let counter = TEMPLATES.iter().find(|t| t.id == "counter").unwrap();
    let limits = Limits::default();
    Builder::change(request, counter.source, Some("counter"), TEMPLATES, limits).unwrap()
}

#[test]
fn what_does_not_compile_is_refused_and_said() {
    let mut model = Script::new(&[
        "new-button",
        "\"Set to 7!\"",
        "count = cuont\n",
        "count = 7\n",
        "nothing",
    ]);
    let (source, made) = done(finish(counter("a button to set it to 7"), &mut model));
    passes(&source);
    assert_eq!(made.refused, 1);
    assert_eq!(made.edits, ["new-button \"Set to 7!\": count = 7"]);
    assert!(model.heard[3].contains("did not work") && model.heard[3].contains("cuont"));
    assert!(
        source.contains("button(\"Set to 7!\", on_set_to_7_)"),
        "{source}"
    );
}

#[test]
fn every_kind_of_change() {
    let cases: [(&[&str], &str); 6] = [
        (&["rename", "\"Laps 2\""], "app \"Laps 2\""),
        (&["start-value", "count = 100\n"], "state count = 100"),
        (&["button-color", "green"], "color=\"good\""),
        (&["text-size", "small"], "text(count, size=\"small\")"),
        (&["remove-part", "3"], "row:\n        button(\"+\""),
        (
            &["change-part", "4", "button(\"Up\", more)\n"],
            "button(\"Up\", more)",
        ),
    ];
    for (replies, wanted) in cases {
        let replies: Vec<&'static str> = replies
            .iter()
            .map(|r| &*String::leak(r.to_string()))
            .chain(["nothing"])
            .collect();
        let (source, made) = done(finish(counter("x"), &mut Script::new(&replies)));
        assert!(source.contains(wanted), "{wanted}\n{source}");
        assert_eq!(made.count(), 1);
    }
}

#[test]
fn it_ends_whatever_the_model_does() {
    // What was asked for is done: the same change is not made again.
    let again: Vec<&str> = ["new-text", "top \"a\""].repeat(20);
    let (_, made) = done(finish(counter("x"), &mut Script::new(&again)));
    assert_eq!(made.count(), 1);
    // Three things asked for, three made.
    let mut model = Script::new(&["new-text", "top \"a\"", "reset", "goal"]);
    let (_, made) = done(finish(
        counter("a title, a reset button and a goal"),
        &mut model,
    ));
    assert_eq!((made.features.len(), made.count()), (2, 3));
    assert!(!model.heard[2].contains("button-color") || model.heard[2].contains("reset:"));
    // Nothing more than the app to begin with was asked for.
    let builder = Builder::create("Make me a calculator.", TEMPLATES, Limits::default());
    let (_, made) = done(finish(builder.unwrap(), &mut Script::new(&["calculator"])));
    assert_eq!((made.replies, made.count()), (1, 0));
    // A kind that never works is not offered again.
    let mut broken = vec!["start-value"];
    broken.extend(["count = nothing_known\n"; 4]);
    broken.extend(["change-part", "1"]);
    broken.extend(["text(nope)\n"; 4]);
    broken.extend(["rename", "\"B\"", "nothing"]);
    let mut model = Script::new(&broken);
    let (_, made) = done(finish(counter("x"), &mut model));
    assert_eq!((made.refused, made.count()), (8, 1));
    assert!(!model.heard[5].contains("start-value"));
}

#[test]
fn the_apps_own_tests_hold_after_every_change() {
    // A new start value makes the counter's old test wrong: dropped and said.
    let mut model = Script::new(&["start-value", "count = 100\n"]);
    let (source, made) = done(finish(counter("start at 100"), &mut model));
    assert_eq!(made.tests_dropped, ["counts"]);
    assert!(!source.contains("test \"counts\""));
    // Any other change that breaks it is refused.
    let mut model = Script::new(&["change-part", "4", "button(\"+\", less)\n", "text(1)\n"]);
    model.held = true;
    let mut builder = counter("x");
    for now in 0..12 {
        if model.next < 4 {
            builder.turn(now, &mut model);
        }
        if model.heard.len() == 4 {
            break;
        }
        if model.next == 3 && model.heard.len() == 3 && builder.made().refused == 1 {
            break;
        }
    }
    assert_eq!((builder.made().refused, builder.made().count()), (1, 0));
}

/// Labels and words cannot leave their text.
#[test]
fn quotes_and_line_ends_are_not_let_through() {
    for reply in ["\"a\\\"", "\"a\"b\"", "\"a\nb\"", "\"\"", "\" a\""] {
        let mut model = Script::new(&["rename", reply]);
        model.held = true;
        let mut builder = counter("x");
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for now in 0..8 {
                builder.turn(now, &mut model);
            }
        }));
        assert!(refused.is_err(), "{reply:?}");
    }
}

#[test]
fn explicit_changes_are_scoped_and_counted() {
    let (source, made) = done(finish(
        counter("Make the + button huge and green."),
        &mut Script::new(&[]),
    ));
    assert_eq!((made.replies, made.count()), (0, 2));
    assert!(
        source.contains("button(\"+\", more, size=\"huge\", color=\"good\")"),
        "{source}"
    );
    assert!(source.contains("button(\"-\", less, size=\"large\")"));
    passes(&source);
    let (source, _) = done(finish(
        counter("Please rename the app to My Tally."),
        &mut Script::new(&[]),
    ));
    assert!(source.contains("app \"My Tally\""));
    for command in [
        "make buttons red and green",
        "make the missing button red",
        "rename app to X\"\nuses network",
    ] {
        let mut script = Script::new(&[]);
        assert!(matches!(
            finish(counter(command), &mut script),
            Progress::Failed { .. }
        ));
        assert!(!script.heard.is_empty());
    }
}

const PLAN: &str = "expect state crates 0\ntap Pack\nexpect state crates 6\nEND";
const ORIGINAL:&str="app \"Crates\"\nstate crates = 0\nview:\n    text(crates)\n    button(\"Pack\", pack)\non pack():\n    crates += 6\nEND";

fn original() -> Builder {
    Builder::requested(
        "original: Pack six at a time",
        TEMPLATES,
        Limits::default().freedom,
    )
    .unwrap()
}

#[test]
fn synthesis_repairs_compiler_and_runtime_failures_against_a_fixed_plan() {
    let broken = "app \"Crates\"\nstate crates = 0\nview:\n    text(missing_name)\nEND";
    let wrong="app \"Crates\"\nstate crates = 0\nview:\n    text(crates)\n    button(\"Pack\", pack)\non pack():\n    crates += 1\nEND";
    let mut script = Script::new(&[PLAN, broken, wrong, ORIGINAL]);
    let (source, made) = done(finish(original(), &mut script));
    assert_eq!(made.template, None);
    assert_eq!((made.refused, made.replies), (2, 4));
    assert!(script.heard[2].contains("missing_name"));
    assert!(
        script.heard[3].contains("planned transition"),
        "{}",
        script.heard[3]
    );
    assert!(script.heard[3].contains("expect state crates 6"));
    assert_eq!(source, ORIGINAL.trim_end_matches("END"));
    let mut store = persist::RamStore::new(1 << 20);
    let mut manager = app_host::manager::Manager::start(&mut store, Default::default()).unwrap();
    manager
        .install_new(&source, app_host::model::Origin::Model, "", &[])
        .unwrap();
}

#[test]
fn original_rejects_vacuous_plan_permissions_and_repeated_failure() {
    let bad = "expect state n 0\ntap Pack\nexpect state n 0\nEND";
    let net="app \"Net\"\nuses network\nstate crates = 0\nview:\n    text(crates)\n    button(\"Pack\", pack)\non pack():\n    crates += 6\nEND";
    let mut model = Script::new(&[bad, PLAN, net, net, net, net, ORIGINAL]);
    let Progress::Failed { why, made } = finish(original(), &mut model) else {
        panic!("accepted")
    };
    assert!(why.contains("permission"), "{why}");
    assert_eq!((made.refused, made.replies), (5, 6));
    let mut limits = Limits::default();
    limits.freedom.edits = false;
    assert!(Builder::requested("original: Demo", TEMPLATES, limits.freedom).is_err());
}

#[test]
fn cancellation_during_source_generation_is_terminal() {
    let mut script = Script::new(&[PLAN, ORIGINAL]);
    let mut b = original();
    for i in 0..4 {
        assert_eq!(b.turn(i, &mut script), Progress::Working);
    }
    b.cancel(&mut script);
    assert!(matches!(b.turn(5,&mut script),Progress::Failed{why,..} if why=="cancelled"));
}

#[test]
fn owner_can_freeze_a_transition_in_the_request() {
    let request="original: Pack six at a time | check: expect state crates 0 | tap Pack | expect state crates 6";
    let mut script = Script::new(&[ORIGINAL]);
    let builder = Builder::requested(request, TEMPLATES, Limits::default().freedom).unwrap();
    let (_, made) = done(finish(builder, &mut script));
    assert_eq!(made.replies, 1);
    assert_eq!(made.plan.as_deref(), PLAN.strip_suffix("\nEND"));
    assert!(Builder::requested(
        &request.replace("tap Pack", "tick 42"),
        TEMPLATES,
        Limits::default().freedom
    )
    .is_err());
}

#[test]
fn counter_checks_both_controls_and_repairs_reversed_changes() {
    let request = "original: Show crates starting at 0. Pack adds 6 and Ship removes 4.";
    let builder = Builder::requested(request, TEMPLATES, Limits::default().freedom).unwrap();
    let mut script = Script::new(&["Pack +6\nShip +4\nEND", "Pack +6\nShip -4\nEND"]);
    let (source, made) = done(finish(builder, &mut script));
    assert!(source.contains("crates -= 4"));
    assert_eq!(made.refused, 1);
    assert!(made.plan.unwrap().contains("expect state crates -4"));
    let explicit =
        format!("{request} | check: expect state crates 0 | tap Pack | expect state crates 6");
    let builder = Builder::requested(&explicit, TEMPLATES, Limits::default().freedom).unwrap();
    let (_, made) = done(finish(builder, &mut Script::new(&[ORIGINAL])));
    assert_eq!(made.plan.as_deref(), PLAN.strip_suffix("\nEND"));
}
