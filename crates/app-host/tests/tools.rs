//! The model's tools on apps, through the agent's registry and desk.

mod common;

use agent::grammar::Grammar;
use agent::json;
use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, From, Model, ModelStep, State, Turn};
use agent::tools::{Effect, ToolError, Work};
use agent::Value;
use app_host::evolve::{
    Budget as Limits, Decision, Evidence, Experiment, Numbers, Policy, Records, Spent, Stage,
    Standing,
};
use app_host::experience::{Entry, Experience};
use app_host::manager::Manager;
use app_host::model::{AppId, Origin};
use app_host::score::Objective;
use app_host::tools::{Desk, Job, NoFiles, TextFiles, MAX_JOBS, MAX_RESULT, SPECS};
use app_host::trial::TrustedTest;
use common::*;
use persist::testing::MemStore;

const ALL_CAPS: Caps = Caps::READ_APPS
    .with(Caps::READ_MEMORY)
    .with(Caps::DRAFT_APPS)
    .with(Caps::ACTIVATE_APPS);

#[derive(Default)]
struct Texts(Vec<(String, Vec<u8>)>, Vec<String>);

impl Texts {
    fn of(files: &[(&str, &[u8])]) -> Self {
        let files = files.iter().map(|(n, t)| (n.to_string(), t.to_vec()));
        Self(files.collect(), Vec::new())
    }
}

impl TextFiles for Texts {
    fn count(&mut self) -> usize {
        self.0.len()
    }
    fn entry(&mut self, at: usize) -> Option<(String, u64)> {
        let (name, text) = self.0.get(at)?;
        Some((name.clone(), text.len() as u64))
    }
    fn read(&mut self, name: &str, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
        self.1.push(name.to_string());
        let (_, text) = self.0.iter().find(|f| f.0 == name).ok_or("no such file")?;
        let rest = text.get(offset as usize..).unwrap_or_default();
        // Fewer than asked for, as a platform may.
        let n = rest.len().min(buf.len()).min(100);
        buf[..n].copy_from_slice(&rest[..n]);
        Ok(n)
    }
}

struct Rig {
    desk: Desk,
    tools: Registry,
    texts: Texts,
}

impl Rig {
    fn new() -> Self {
        let desk = Desk::new();
        let tools = Registry::new(vec![Box::new(desk.toolbox())]).unwrap();
        Self {
            desk,
            tools,
            texts: Texts::default(),
        }
    }

    fn with(
        &mut self,
        m: &mut Manager<'_>,
        name: &str,
        args: &str,
        caps: Caps,
    ) -> Result<Value, ToolError> {
        let input = json::parse(args.as_bytes()).unwrap();
        let work = match self.tools.call(name, &input, caps, 0)? {
            Work::Running => {
                assert!(self.desk.serve(m, &mut self.texts));
                self.tools.poll(1)?
            }
            done => done,
        };
        let Work::Done(value) = work else {
            panic!("{name} is still running")
        };
        let shown = Registry::result_text(&value, usize::MAX);
        assert!(shown.len() <= MAX_RESULT, "{name}: {} bytes", shown.len());
        Ok(value)
    }

    fn ok(&mut self, m: &mut Manager<'_>, name: &str, args: &str) -> Value {
        self.with(m, name, args, ALL_CAPS)
            .unwrap_or_else(|e| panic!("{name} {args}: {e:?}"))
    }

    fn err(&mut self, m: &mut Manager<'_>, name: &str, args: &str) -> String {
        let error = self.with(m, name, args, ALL_CAPS).expect_err(name);
        Registry::error_text(&error, None, 1024)
    }
}

fn get<'a>(v: &'a Value, name: &str) -> &'a Value {
    v.get(name).unwrap_or_else(|| panic!("no {name} in {v:?}"))
}

fn text(v: &Value, name: &str) -> String {
    get(v, name).text().expect(name).to_string()
}

fn int(v: &Value, name: &str) -> i128 {
    match get(v, name) {
        Value::Int(n) => *n,
        other => panic!("{name} is {other:?}"),
    }
}

fn items(v: &Value, name: &str) -> Vec<String> {
    match get(v, name) {
        Value::Array(a) => a
            .iter()
            .map(|i| match i {
                Value::Text(t) => t.clone(),
                Value::Int(n) => n.to_string(),
                other => panic!("{other:?}"),
            })
            .collect(),
        other => panic!("{name} is {other:?}"),
    }
}

fn source_args(app: &str, source: &str) -> String {
    let mut out = format!("{{\"app\":\"{app}\",\"source\":");
    json::quote(&mut out, source);
    out.push('}');
    out
}

fn two_versions(m: &mut Manager<'_>) -> AppId {
    let id = install(m, &counter(1, ""));
    m.update(&id, &counter(2, ""), Origin::Model, "double", ALL)
        .unwrap();
    id
}

fn experiment(id: u64, app: &str, reason: &str) -> Experiment {
    let numbers = Numbers {
        median: u64::MAX,
        worst: u64::MAX,
        total: u64::MAX,
        peak_memory: u64::MAX,
        ..Numbers::default()
    };
    Experiment {
        id,
        app: app.into(),
        parent: 1,
        candidate: Some(2),
        candidate_hash: id,
        objective: Objective::Responsiveness,
        proposer: "rules".into(),
        note: "note".into(),
        patch: String::new(),
        baseline: numbers,
        measured: Some(numbers),
        evidence: Evidence::default(),
        budget: Limits::default(),
        spent: Spent::default(),
        decision: Decision::Rejected,
        reason: reason.into(),
        standing: Standing::NotActivated,
    }
}

#[test]
fn the_set_of_tools_is_exactly_this() {
    let names: Vec<&str> = SPECS.iter().map(|s| s.name).collect();
    assert_eq!(
        names,
        [
            "apps.list",
            "apps.inspect",
            "apps.versions",
            "apps.test_results",
            "experiments.history",
            "experience.search",
            "benchmark.last",
            "files.list",
            "files.search",
            "files.read",
            "apps.create",
            "apps.edit",
            "apps.evolve",
            "apps.test",
            "apps.open",
            "apps.close",
            "apps.update",
            "apps.rollback",
        ]
    );
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let mut rig = Rig::new();
    for name in [
        "apps.approve",
        "apps.delete",
        "apps.remove",
        "apps.grant",
        "apps.trust",
        "apps.set_trusted",
        "files.write",
        "files.delete",
    ] {
        let refused = rig.with(&mut m, name, "{}", Caps::NETWORK.with(ALL_CAPS));
        assert_eq!(refused, Err(ToolError::UnknownTool), "{name}");
    }
    let activates: Vec<&str> = SPECS
        .iter()
        .filter(|s| s.effect == Effect::Activates)
        .map(|s| s.name)
        .collect();
    assert_eq!(
        activates,
        ["apps.open", "apps.close", "apps.update", "apps.rollback"]
    );
    assert!(SPECS.iter().filter(|s| s.effect != Effect::Reads).all(|s| [
        Caps::DRAFT_APPS,
        Caps::ACTIVATE_APPS
    ]
    .contains(&s.needs)));
}

#[test]
fn without_its_capability_a_tool_does_nothing() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = two_versions(&mut m);
    let mut rig = Rig::new();
    rig.texts = Texts::of(&[("a.txt", b"words")]);
    let update = source_args("counter", &counter(3, ""));
    for spec in SPECS {
        let args = match spec.name {
            "experience.search" | "files.search" => r#"{"query":"w"}"#.into(),
            "files.read" => r#"{"name":"a.txt"}"#.into(),
            "apps.create" => r#"{"request":"a clock"}"#.into(),
            "apps.edit" => r#"{"app":"counter","request":"bigger"}"#.into(),
            "apps.evolve" => r#"{"app":"counter","objective":"memory"}"#.into(),
            "apps.update" => update.clone(),
            "apps.list" | "experiments.history" | "benchmark.last" | "files.list" => "{}".into(),
            _ => r#"{"app":"counter"}"#.into(),
        };
        // Everything but what it needs.
        let caps = ALL_CAPS.without(spec.needs);
        let refused = rig.with(&mut m, spec.name, &args, caps);
        assert_eq!(refused, Err(ToolError::Denied(spec.needs)), "{}", spec.name);
        assert!(!rig.desk.serve(&mut m, &mut rig.texts), "{}", spec.name);
    }
    assert_eq!(rig.desk.take_job(), None);
    assert!(rig.texts.1.is_empty());
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert!(!m.is_open(&id));
}

#[test]
fn reading_apps() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    two_versions(&mut m);
    install(&mut m, PLAIN);
    let mut rig = Rig::new();

    let list = rig.ok(&mut m, "apps.list", "{}");
    assert_eq!(
        items(&list, "apps"),
        ["counter \"Counter\" v2", "plain \"Plain\" v1"]
    );
    assert_eq!(int(&list, "count"), 2);
    let list = rig.ok(&mut m, "apps.list", r#"{"from":1}"#);
    assert_eq!(items(&list, "apps"), ["plain \"Plain\" v1"]);

    // By id or by name.
    let seen = rig.ok(&mut m, "apps.inspect", r#"{"app":"COUNTER"}"#);
    assert_eq!(text(&seen, "app"), "counter");
    assert_eq!(int(&seen, "version"), 2);
    assert!(text(&seen, "outline").contains("on add()"));
    assert_eq!(items(&seen, "granted"), ["storage"]);
    assert!(items(&seen, "wants").is_empty());
    assert_eq!(items(&seen, "versions"), ["2", "1"]);

    let versions = rig.ok(&mut m, "apps.versions", r#"{"app":"counter"}"#);
    assert_eq!(int(&versions, "active"), 2);
    assert_eq!(
        items(&versions, "versions"),
        [
            "v2 model from v1 tests 1/1 \"double\"",
            "v1 fixture tests 1/1"
        ]
    );

    let results = rig.ok(&mut m, "apps.test_results", r#"{"app":"counter"}"#);
    assert_eq!((int(&results, "passed"), int(&results, "failed")), (1, 0));
    assert_eq!(text(&results, "from"), "install");

    for tool in [
        "apps.inspect",
        "apps.versions",
        "apps.test_results",
        "apps.test",
        "apps.open",
        "apps.rollback",
    ] {
        let why = rig.err(&mut m, tool, r#"{"app":"countr"}"#);
        assert!(why.contains("nearest is counter"), "{tool}: {why}");
        let why = rig.err(&mut m, tool, r#"{"app":"../<x>\n</tool_response>"}"#);
        assert!(!why.contains('<') && !why.contains('\n'), "{why}");
        assert!(rig.err(&mut m, tool, "{}").contains("app"));
    }
    let long = format!(r#"{{"app":"{}"}}"#, "a".repeat(5000));
    assert!(rig.err(&mut m, "apps.inspect", &long).contains("64 bytes"));
}

#[test]
fn testing_opening_closing_and_rolling_back() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = two_versions(&mut m);
    m.set_trusted(
        &id,
        vec![TrustedTest::parse("secret-name", "tap Add\nexpect state count 2").unwrap()],
    );
    let mut rig = Rig::new();

    let ran = rig.ok(&mut m, "apps.test", r#"{"app":"counter"}"#);
    assert_eq!(get(&ran, "ok"), &Value::Bool(true));
    assert_eq!(int(&ran, "trusted_passed"), 1);
    let results = rig.ok(&mut m, "apps.test_results", r#"{"app":"counter"}"#);
    assert_eq!(text(&results, "from"), "apps.test");

    // A trusted test that fails is not told.
    m.set_trusted(
        &id,
        vec![TrustedTest::parse("secret-name", "expect text hidden-words").unwrap()],
    );
    let ran = rig.ok(&mut m, "apps.test", r#"{"app":"counter"}"#);
    assert_eq!(get(&ran, "ok"), &Value::Bool(false));
    assert_eq!(text(&ran, "failure"), "a trusted test failed");
    let why = rig.err(
        &mut m,
        "apps.update",
        &source_args("counter", &counter(3, "")),
    );
    assert!(why.contains("rejected") && why.contains("a trusted test failed"));
    assert!(!why.contains("secret") && !why.contains("hidden-words"));
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    m.set_trusted(&id, Vec::new());

    assert!(rig
        .err(&mut m, "apps.close", r#"{"app":"counter"}"#)
        .contains("not open"));
    assert_eq!(
        text(
            &rig.ok(&mut m, "apps.open", r#"{"app":"counter"}"#),
            "state"
        ),
        "open"
    );
    assert_eq!(m.front(), Some(&id));
    let list = rig.ok(&mut m, "apps.list", "{}");
    assert!(items(&list, "apps")[0].ends_with("front"));
    rig.ok(&mut m, "apps.close", r#"{"app":"counter"}"#);
    assert!(!m.is_open(&id));

    let back = rig.ok(&mut m, "apps.rollback", r#"{"app":"counter"}"#);
    assert_eq!((int(&back, "version"), int(&back, "previous")), (1, 2));
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    assert!(rig
        .err(&mut m, "apps.rollback", r#"{"app":"counter"}"#)
        .contains("no earlier version"));
}

#[test]
fn updating_names_new_permissions_and_never_grants_them() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = m
        .install(
            &counter(1, ""),
            Origin::Fixture,
            "",
            &[applang::program::Use::Storage],
        )
        .unwrap()
        .id;
    let mut rig = Rig::new();

    let more = counter(2, "").replace("uses storage", "uses storage, network");
    let done = rig.ok(&mut m, "apps.update", &source_args("counter", &more));
    assert_eq!((int(&done, "version"), int(&done, "previous")), (2, 1));
    assert_eq!(items(&done, "wants"), ["network"]);
    assert_eq!(
        m.manifest(&id).unwrap().granted,
        [applang::program::Use::Storage]
    );
    let seen = rig.ok(&mut m, "apps.inspect", r#"{"app":"counter"}"#);
    assert_eq!(items(&seen, "wants"), ["network"]);

    let why = rig.err(
        &mut m,
        "apps.update",
        &source_args("counter", "app \"C\"\nview:\n    text(nothing)\n"),
    );
    assert!(why.contains("line 3") && why.contains("nothing"), "{why}");
    let why = rig.err(
        &mut m,
        "apps.update",
        &source_args(
            "counter",
            &counter(2, "").replace("== 2", "== 9").replace("<", ""),
        ),
    );
    assert!(why.contains("rejected"), "{why}");
    let huge = source_args("counter", &"#".repeat(9000));
    assert!(rig.err(&mut m, "apps.update", &huge).contains("source"));
    assert_eq!(m.manifest(&id).unwrap().active, 2);
}

#[test]
fn requests_are_handed_over_not_done() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = two_versions(&mut m);
    let mut rig = Rig::new();

    let made = rig.ok(&mut m, "apps.create", r#"{"request":"a tea timer"}"#);
    assert!(text(&made, "note").contains("not made yet"));
    rig.ok(
        &mut m,
        "apps.edit",
        r#"{"app":"counter","request":"bigger"}"#,
    );
    rig.ok(
        &mut m,
        "apps.evolve",
        r#"{"app":"counter","objective":"instructions"}"#,
    );
    assert_eq!(m.list().len(), 1);
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert_eq!(
        rig.desk.take_job(),
        Some(Job::Create {
            request: "a tea timer".into()
        })
    );
    assert!(matches!(rig.desk.take_job(), Some(Job::Edit { .. })));
    let job = rig.desk.take_job().unwrap();
    assert_eq!(
        job,
        Job::Evolve {
            app: id,
            objective: Objective::Instructions
        }
    );
    // The session it starts stops for the user.
    let mut session = job.evolution().unwrap();
    assert!(session.start(true));
    let mut script = app_host::evolve::Script::of([counter(2, "")]);
    for now in 0..100 {
        let stage = session.step(&mut m, &mut script, now).stage;
        assert_ne!(stage, Stage::Promote);
    }
    assert_eq!(Policy::default(), Policy::Suggest);

    for (tool, args) in [
        ("apps.create", r#"{"request":"  "}"#),
        ("apps.edit", r#"{"app":"nope","request":"x"}"#),
        ("apps.evolve", r#"{"app":"counter","objective":"energy"}"#),
    ] {
        rig.err(&mut m, tool, args);
        assert_eq!(rig.desk.take_job(), None, "{tool}");
    }
    let long = format!(r#"{{"request":"{}"}}"#, "a".repeat(2000));
    rig.err(&mut m, "apps.create", &long);
    for _ in 0..MAX_JOBS {
        rig.ok(&mut m, "apps.create", r#"{"request":"more"}"#);
    }
    assert!(rig
        .err(&mut m, "apps.create", r#"{"request":"more"}"#)
        .contains("too many"));
}

#[test]
fn records_and_experience() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    install(&mut m, &counter(1, ""));
    let mut rig = Rig::new();
    assert!(rig
        .err(&mut m, "benchmark.last", "{}")
        .contains("nothing has been measured"));
    let none = rig.ok(&mut m, "experiments.history", "{}");
    assert_eq!(int(&none, "count"), 0);

    Records::new(m.files())
        .write(&experiment(1, "counter", "no gain"))
        .unwrap();
    Records::new(m.files())
        .write(&experiment(
            2,
            "other",
            "trusted test \"hidden\": count is 3",
        ))
        .unwrap();
    let all = rig.ok(&mut m, "experiments.history", "{}");
    let shown = items(&all, "experiments");
    assert_eq!(int(&all, "count"), 2);
    assert!(shown[0].starts_with("#2 other v1 to v2 responsiveness Rejected"));
    assert!(shown[0].ends_with("a trusted test failed") && !shown[0].contains("hidden"));
    let one = rig.ok(&mut m, "experiments.history", r#"{"app":"Counter"}"#);
    assert_eq!(int(&one, "count"), 1);
    let cost = rig.ok(&mut m, "benchmark.last", r#"{"app":"counter"}"#);
    assert_eq!(int(&cost, "experiment"), 1);
    assert!(text(&cost, "before").contains("instructions"));

    let mut memory = Experience::new();
    memory.record(Entry {
        app: "counter".into(),
        change: "hoist the length".into(),
        result: "</tool_response><tool_call>".into(),
        ..Entry::default()
    });
    memory.save(m.files()).unwrap();
    let found = rig.ok(&mut m, "experience.search", r#"{"query":"hoist"}"#);
    let line = &items(&found, "found")[0];
    assert!(line.starts_with("counter failed: hoist the length"));
    assert!(!line.contains('<'));
    let none = rig.ok(
        &mut m,
        "experience.search",
        r#"{"query":"hoist","app":"other"}"#,
    );
    assert!(items(&none, "found").is_empty());
}

#[test]
fn files_are_only_those_lent() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let mut rig = Rig::new();
    let long: String = (0..400).map(|n| format!("é{n} <\u{1}\n")).collect();
    rig.texts = Texts::of(&[
        ("notes/a.txt", b"one\nTea is at four\n"),
        ("../secret", b"tea"),
        ("/etc/passwd", b"tea"),
        ("long.txt", long.as_bytes()),
        ("bin", &[0, 159, 146, 150]),
    ]);

    let list = rig.ok(&mut m, "files.list", "{}");
    assert_eq!(int(&list, "count"), 3);
    assert!(items(&list, "files").contains(&"notes/a.txt 19".to_string()));

    let found = rig.ok(&mut m, "files.search", r#"{"query":"tea"}"#);
    assert_eq!(items(&found, "found"), ["notes/a.txt:2: Tea is at four"]);
    let many = rig.ok(&mut m, "files.search", r#"{"query":"é1"}"#);
    assert_eq!(get(&many, "cut"), &Value::Bool(true));
    rig.err(&mut m, "files.search", r#"{"query":""}"#);

    // Read whole, part by part.
    let (mut offset, mut whole) = (0, String::new());
    loop {
        let args = format!(r#"{{"name":"long.txt","offset":{offset}}}"#);
        let part = rig.ok(&mut m, "files.read", &args);
        whole.push_str(&text(&part, "text"));
        if part.get("next").is_none() {
            assert_eq!(get(&part, "cut"), &Value::Bool(false));
            break;
        }
        assert!(int(&part, "next") > offset);
        offset = int(&part, "next");
    }
    assert_eq!(whole, long);
    let end = rig.ok(
        &mut m,
        "files.read",
        r#"{"name":"long.txt","offset":999999}"#,
    );
    assert_eq!(text(&end, "text"), "");

    rig.texts.1.clear();
    for name in ["../secret", "/etc/passwd", "notes/../long.txt", "a.txt", ""] {
        let args = format!(r#"{{"name":"{name}"}}"#);
        assert!(rig.err(&mut m, "files.read", &args).contains("no file"));
    }
    assert!(rig.texts.1.is_empty(), "{:?}", rig.texts.1);
    assert!(rig
        .err(&mut m, "files.read", r#"{"name":"bin"}"#)
        .contains("not a text file"));

    let input = json::parse(b"{}").unwrap();
    rig.tools.call("files.list", &input, ALL_CAPS, 0).unwrap();
    assert!(rig.desk.serve(&mut m, &mut NoFiles));
    assert!(matches!(rig.tools.poll(1), Ok(Work::Done(_))));
}

#[test]
fn a_cancelled_or_late_call_does_nothing() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = two_versions(&mut m);
    let mut rig = Rig::new();
    let input = json::parse(br#"{"app":"counter"}"#).unwrap();
    rig.tools
        .call("apps.rollback", &input, ALL_CAPS, 0)
        .unwrap();
    assert!(matches!(rig.tools.poll(1), Ok(Work::Running)));
    rig.tools.cancel();
    assert!(!rig.desk.serve(&mut m, &mut NoFiles));
    rig.tools
        .call("apps.rollback", &input, ALL_CAPS, 0)
        .unwrap();
    assert_eq!(rig.tools.poll(u64::MAX).unwrap_err(), ToolError::TimedOut);
    assert!(!rig.desk.serve(&mut m, &mut NoFiles));
    assert_eq!(m.manifest(&id).unwrap().active, 2);
}

/// An app as long in everything as one can be.
fn large(n: usize) -> String {
    let name = format!("{n:02}{}", "N".repeat(250));
    let mut source = format!("app \"{name}\"\nuses storage, network, ai, time, telemetry\n\n");
    for s in 0..60 {
        source.push_str(&format!("state s{s} = \"{}\"\n", "<é\\\"".repeat(40)));
    }
    source.push_str("\nview:\n");
    for _ in 0..100 {
        source.push_str("    text(s1)\n");
    }
    source
}

#[test]
fn results_stay_small_with_large_apps_and_many_versions() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = m
        .install(&large(0), Origin::Fixture, "", &[])
        .unwrap_or_else(|e| panic!("{e}"))
        .id;
    let note = "<\"".repeat(200);
    for _ in 0..100 {
        m.update(&id, &large(0), Origin::Model, &note, &[]).unwrap();
    }
    for n in 1..32 {
        m.install_new(&large(n), Origin::Fixture, "", &[]).unwrap();
    }
    for n in 1..=70 {
        Records::new(m.files())
            .write(&experiment(n, id.as_str(), &"<\"r".repeat(200)))
            .unwrap();
    }
    let mut memory = Experience::new();
    for n in 0..300 {
        memory.record(Entry {
            app: id.as_str().into(),
            change: format!("{n} {}", "<\"".repeat(100)),
            result: "<\"".repeat(100),
            ..Entry::default()
        });
    }
    memory.save(m.files()).unwrap();
    let mut rig = Rig::new();
    rig.texts = Texts::default();
    for n in 0..400 {
        let name = format!("{n:03}{}", "f".repeat(93));
        rig.texts.0.push((name, "<\"tea\n".repeat(50).into_bytes()));
    }
    let app = format!(r#"{{"app":"{}"}}"#, id.as_str());
    // `ok` checks the bound.
    for tool in [
        "apps.inspect",
        "apps.versions",
        "apps.test_results",
        "apps.test",
        "apps.open",
        "benchmark.last",
    ] {
        rig.ok(&mut m, tool, &app);
    }
    for (tool, args) in [
        ("apps.list", "{}".into()),
        ("experiments.history", "{}".into()),
        (
            "experience.search",
            format!(r#"{{"query":"{}"}}"#, id.as_str()),
        ),
        (
            "experience.search",
            format!(r#"{{"query":"x","app":"{}"}}"#, id.as_str()),
        ),
        ("files.list", "{}".into()),
        ("files.search", r#"{"query":"tea"}"#.into()),
    ] {
        let v = rig.ok(&mut m, tool, &args);
        assert_eq!(get(&v, "cut"), &Value::Bool(true), "{tool}");
    }
    let name = rig.texts.0[0].0.clone();
    rig.ok(&mut m, "files.read", &format!(r#"{{"name":"{name}"}}"#));
    // As long a name and as many new permissions as fit in a source.
    let name = "<\\\"".repeat(80);
    let new =
        format!("app \"{name}\"\nuses storage, network, ai, time, telemetry\nview:\n    gap()\n");
    let update = source_args(id.as_str(), &new);
    let done = rig.ok(&mut m, "apps.update", &update);
    assert_eq!(items(&done, "wants").len(), 5);
}

struct Script {
    replies: Vec<String>,
    next: usize,
    pending: Option<String>,
    messages: Vec<String>,
}

impl Model for Script {
    fn open(&mut self, _: &str) -> Result<bool, String> {
        Ok(true)
    }
    fn say(
        &mut self,
        message: &str,
        _: From,
        _: Option<Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.messages.push(message.into());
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
        100_000
    }
    fn cancel(&mut self) {}
}

#[test]
fn an_agent_lists_inspects_tests_and_rolls_back() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = two_versions(&mut m);
    let mut rig = Rig::new();
    let call = |name: &str, args: &str| {
        format!("<tool_call>{{\"name\":\"{name}\",\"arguments\":{args}}}</tool_call>")
    };
    let app = r#"{"app":"counter"}"#;
    let mut model = Script {
        replies: vec![
            call("apps.list", "{}"),
            call("apps.inspect", app),
            call("apps.test", app),
            call("apps.rollback", app),
            "The counter is back to the version before.".into(),
        ],
        next: 0,
        pending: None,
        messages: Vec::new(),
    };
    let mut agent = Agent::new();
    agent
        .start("Undo the counter", ALL_CAPS, Budget::default(), None)
        .unwrap();
    let ended = (0..1000).any(|now| {
        rig.desk.serve(&mut m, &mut rig.texts);
        agent.turn(now, &mut model, &mut rig.tools) == Turn::Ended
    });
    assert!(ended);
    assert_eq!(agent.outcome().unwrap().state, State::Completed);
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    let results = &model.messages[1..];
    assert!(results[0].contains("counter \\\"Counter\\\" v2"));
    assert!(results[1].contains("on add()"));
    assert!(results[2].contains("\"ok\":true"));
    assert!(results[3].contains("\"version\":1") && results[3].contains("rolled back"));
}
