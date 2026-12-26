//! Saved workflows: made from a run, kept, and run again without a model.

mod common;

use agent::grammar::Grammar;
use agent::history::History;
use agent::json;
use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, From, Model, ModelStep, State, Turn as AgentTurn};
use agent::system::{Facts, Memory, System};
use agent::tools::basic::Calculator;
use agent::Value;
use app_host::manager::Manager;
use app_host::tools::{Desk, NoFiles};
use app_host::workflow::*;
use common::*;
use persist::testing::MemStore;
use std::cell::RefCell;
use std::rc::Rc;
use storage_api::FileStore;

const CAPS: Caps = Caps::READ_SYSTEM
    .with(Caps::READ_APPS)
    .with(Caps::ACTIVATE_APPS);

fn facts(free: u64) -> Facts {
    Facts {
        memory: Memory {
            free: Some(free),
            total: Some(8_000_000_000),
            ..Memory::default()
        },
        ..Facts::default()
    }
}

struct Rig {
    desk: Desk,
    facts: Rc<RefCell<Facts>>,
    tools: Registry,
}

impl Rig {
    fn new() -> Self {
        let desk = Desk::new();
        let facts = Rc::new(RefCell::new(facts(3_000_000_000)));
        let tools = Registry::new(vec![
            Box::new(Calculator),
            Box::new(System(facts.clone())),
            Box::new(desk.toolbox()),
        ])
        .unwrap();
        Self { desk, facts, tools }
    }

    /// Runs to the end, confirming whatever asks; the number of steps taken.
    fn finish(&mut self, m: &mut Manager<'_>, runner: &mut Runner) -> usize {
        for turn in 0..200 {
            match runner.step(turn as u64 * 1_000_000, &mut self.tools) {
                Turn::Ended => return turn,
                Turn::Confirm => assert!(runner.confirm()),
                Turn::Working => {
                    self.desk.serve(m, &mut NoFiles);
                }
            }
        }
        panic!("the run does not end");
    }
}

/// Answers with the replies it was given.
struct Scripted(std::vec::IntoIter<&'static str>, Option<&'static str>);

impl Model for Scripted {
    fn dialect(&self) -> agent::call::Dialect {
        agent::call::Dialect::Json
    }
    fn open(&mut self, _: &str) -> Result<bool, String> {
        Ok(true)
    }
    fn say(
        &mut self,
        _: &str,
        _: From,
        _: Option<Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.1 = self.0.next();
        Ok(())
    }
    fn step(&mut self, _: u64) -> ModelStep {
        match self.1.take() {
            Some(reply) => ModelStep::Text(reply.into()),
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

const REPLIES: [&str; 5] = [
    r#"{"tool":"calculator.evaluate","arguments":{"expression":"2+3"}}"#,
    r#"{"tool":"system.memory","arguments":{}}"#,
    r#"{"tool":"apps.list","arguments":{}}"#,
    r#"{"tool":"calculator.evaluate","arguments":{"expression":"3000"}}"#,
    "Done.",
];

fn agent_run(rig: &mut Rig, m: &mut Manager<'_>) -> History {
    let mut model = Scripted(REPLIES.to_vec().into_iter(), None);
    let mut agent = Agent::new();
    agent
        .start("look around", CAPS, Budget::default(), None)
        .unwrap();
    for turn in 0..200 {
        if agent.turn(turn, &mut model, &mut rig.tools) == AgentTurn::Ended {
            assert_eq!(agent.state(), State::Completed);
            return agent.history();
        }
        rig.desk.serve(m, &mut NoFiles);
    }
    panic!("the agent does not end");
}

fn made(m: &mut Manager<'_>) -> Made {
    let mut rig = Rig::new();
    let history = agent_run(&mut rig, m);
    from_history("look", &history, &rig.tools).unwrap()
}

fn value(text: &str) -> Value {
    json::parse(text.as_bytes()).unwrap()
}

fn text(t: &str) -> Value {
    Value::Text(t.into())
}

#[test]
fn a_run_is_made_saved_read_and_run_again_with_other_inputs() {
    let (mut apps, mut disk) = (MemStore::default(), MemStore::default());
    let mut m = Manager::start(&mut apps, config()).unwrap();
    install(&mut m, PLAIN);
    let Made {
        mut workflow,
        notes,
    } = made(&mut m);

    let tools: Vec<&str> = workflow.steps.iter().map(|s| s.tool.as_str()).collect();
    assert_eq!(
        tools,
        [
            "calculator.evaluate",
            "system.memory",
            "apps.list",
            "calculator.evaluate"
        ]
    );
    assert_eq!(workflow.may, Caps::READ_SYSTEM.with(Caps::READ_APPS));
    assert_eq!(
        workflow.steps[0].args,
        [("expression".into(), Source::Fixed(text("2+3")))]
    );
    let linked = Source::Field {
        step: 1,
        path: "free_mb".into(),
    };
    assert_eq!(workflow.steps[3].args, [("expression".into(), linked)]);
    assert!(
        notes.iter().any(|n| n.contains("fixed at \"2+3\"")),
        "{notes:?}"
    );
    assert!(
        notes.iter().any(|n| n.contains("free_mb of step 2")),
        "{notes:?}"
    );

    workflow.ask(0, "expression", "sum").unwrap();
    assert_eq!(save(&mut disk, &mut workflow), Ok(1));
    assert_eq!(save(&mut disk, &mut workflow), Ok(2));

    // Another store object over the same medium, and no model.
    let mut disk = disk.clone();
    assert_eq!(list(&mut disk).unwrap(), ["look"]);
    let read = load(&mut disk, "look").unwrap();
    assert_eq!(read, workflow);

    let mut rig = Rig::new();
    *rig.facts.borrow_mut() = facts(1_234_000_000);
    let mut runner = Runner::start(&read, &[("sum", text("40+2"))], CAPS, &rig.tools).unwrap();
    rig.finish(&mut m, &mut runner);
    let record = runner.record();
    assert_eq!(record.end, Some(End::Finished));
    assert_eq!(record.version, 2);
    assert!(record
        .steps
        .iter()
        .all(|s| s.did == Did::Done && s.tries == 1));
    assert_eq!(record.steps[0].note, r#"{"value":42}"#);
    assert!(record.steps[2].note.contains("plain"));
    assert_eq!(record.steps[3].args, r#"{"expression":"1234"}"#);
    assert_eq!(record.steps[3].note, r#"{"value":1234}"#);

    remove(&mut disk, "look").unwrap();
    assert_eq!(load(&mut disk, "look"), Err(StoreError::NotFound));
    assert_eq!(remove(&mut disk, "look"), Err(StoreError::NotFound));
}

#[test]
fn a_record_that_lost_something_makes_nothing_in_silence() {
    let rig = Rig::new();
    let record = |step, call: &str, result: &str, ok| agent::history::Record {
        step,
        call: call.into(),
        result: result.into(),
        ok,
        ..Default::default()
    };
    let mut history = History::default();
    history.records = vec![record(1, "system.memory {}", r#"{"free_mb":7"#, true)];
    let make = |h: &History| from_history("x", h, &rig.tools).map(|m| (m.workflow, m.notes));
    assert_eq!(make(&history).unwrap_err(), MakeError::Unfinished);
    history.ended = true;

    // A cut result: said, and nothing is linked to it.
    let call = r#"calculator.evaluate {"expression":"7"}"#;
    history
        .records
        .push(record(2, call, r#"{"value":7}"#, true));
    history
        .records
        .push(record(3, "calculator.evaluate {}", "error", false));
    let (flow, notes) = make(&history).unwrap();
    assert_eq!(flow.steps.len(), 2);
    assert_eq!(flow.steps[1].args[0].1, Source::Fixed(text("7")));
    assert!(notes.iter().any(|n| n.contains("not known whole")));
    assert!(notes
        .iter()
        .any(|n| n.contains("call 3") && n.contains("left out")));

    let cut = "calculator.evaluate {\"expression\":\"1+1+1…[cut]";
    history.records.push(record(4, cut, r#"{"value":3}"#, true));
    assert_eq!(make(&history).unwrap_err(), MakeError::Cut(4));

    history.records = vec![record(1, "no.such {}", "error", false)];
    assert_eq!(make(&history).unwrap_err(), MakeError::NothingDone);
    history.records = (0..agent::history::MAX_RECORDS)
        .map(|i| record(i as u16 + 5, "system.memory {}", "{}", true))
        .collect();
    assert_eq!(make(&history).unwrap_err(), MakeError::Forgotten);
    history.records.iter_mut().for_each(|r| r.step = 1);
    assert_eq!(make(&history).unwrap_err(), MakeError::TooManySteps);
}

const HAND: &str = r#"workflow 1
# written by hand
name by-hand
may read-system read-apps activate-apps
limit 30
input wanted
step system.memory
stop-if free_mb below 100
step calculator.evaluate
arg expression input wanted
when 1 free_mb above 2000
retry 2
step apps.open
arg app fixed "plain"
when 2 value is 4
confirm
step apps.list
stop
step system.memory
end
"#;

fn hand() -> Workflow {
    Workflow::parse(HAND).unwrap()
}

#[test]
fn the_text_form_is_read_back_and_nothing_else_is_taken() {
    let flow = hand();
    assert_eq!(Workflow::parse(&flow.write()), Ok(flow.clone()));
    assert!(flow.steps[3].last && flow.steps[2].confirm);
    assert_eq!(flow.steps[1].retries, 2);

    let mut odd = flow.clone();
    let strange = value(r#"{"a":["\n\"<x>\u0001",-1,2.0,1e300,true,null]}"#);
    odd.steps[0].args = vec![("x".into(), Source::Fixed(strange))];
    assert_eq!(Workflow::parse(&odd.write()), Ok(odd));

    for (from, to) in [
        ("workflow 1", "workflow 2"),
        ("name by-hand", "name ../x"),
        ("name by-hand", "name by-hand\nname other"),
        ("may read-system", "may everything read-system"),
        ("limit 30", "limit 0"),
        ("limit 30", "limit 601"),
        ("retry 2", "retry 4"),
        ("retry 2", "retry 2\nretry 2"),
        ("retry 2", "shell rm"),
        ("input wanted\n", ""),
        ("when 1 free_mb", "when 2 free_mb"),
        ("when 1 free_mb", "when 0 free_mb"),
        ("above 2000", "above"),
        ("above 2000", "near 2000"),
        ("fixed \"plain\"", "from 3 value"),
        ("fixed \"plain\"", "from 1 a..b"),
        ("fixed \"plain\"", "fixed plain"),
        ("confirm", "confirm now"),
        ("end\n", ""),
        ("end\n", "end\nstep apps.list\n"),
        ("step system.memory\nstop-if", "stop-if"),
    ] {
        let text = HAND.replacen(from, to, 1);
        assert_ne!(text, HAND, "{from}");
        assert!(Workflow::parse(&text).is_err(), "{from} -> {to}");
    }
    let many = format!(
        "{}{}end\n",
        "workflow 1\nname a\nmay\n",
        "step a.b\n".repeat(17)
    );
    assert!(Workflow::parse(&many).is_err());
    assert!(Workflow::parse(&"#\n".repeat(MAX_TEXT)).is_err());
    let deep = format!("fixed {}{}", "[".repeat(3000), "]".repeat(3000));
    assert!(Workflow::parse(&HAND.replace("fixed \"plain\"", &deep)).is_err());
    // Cut anywhere, or with a character changed: an answer, never a panic.
    for at in 0..HAND.len() {
        let _ = Workflow::parse(&HAND[..at]);
        for c in ['9', ' ', '"', '\n', 'é'] {
            let mut text = HAND.to_string();
            text.replace_range(at..at + 1, &c.to_string());
            let _ = Workflow::parse(&text);
        }
    }
}

#[test]
fn damaged_and_newer_records_are_said_and_left() {
    let mut disk = MemStore::default();
    let mut flow = hand();
    save(&mut disk, &mut flow).unwrap();
    let files: Vec<String> = disk
        .list("workflow")
        .unwrap()
        .into_iter()
        .map(|e| format!("workflow/{}", e.name))
        .collect();
    for file in &files {
        disk.write_atomic(file, b"not a record").unwrap();
    }
    assert!(matches!(
        load(&mut disk, "by-hand"),
        Err(StoreError::Damaged(_))
    ));
    assert!(matches!(
        save(&mut disk, &mut flow),
        Err(StoreError::Damaged(_))
    ));
    assert_eq!(flow.version, 1);
    assert_eq!(load(&mut disk, "../apps"), Err(StoreError::NotFound));
    remove(&mut disk, "by-hand").unwrap();
    assert_eq!(save(&mut disk, &mut flow), Ok(1));
    for n in 1..MAX_WORKFLOWS {
        flow.name = format!("w{n}");
        save(&mut disk, &mut flow).unwrap();
    }
    flow.name = "one-more".into();
    assert_eq!(save(&mut disk, &mut flow), Err(StoreError::Full));
}

#[test]
fn nothing_starts_without_what_it_needs() {
    let rig = Rig::new();
    let flow = hand();
    let good = [("wanted", text("2+2"))];
    let start = |flow: &Workflow, inputs: &[(&str, Value)], caps| {
        Runner::start(flow, inputs, caps, &rig.tools).map(|_| ())
    };
    assert_eq!(start(&flow, &good, CAPS), Ok(()));
    assert_eq!(
        start(&flow, &good, CAPS.without(Caps::ACTIVATE_APPS)),
        Err(StartError::Denied(Caps::ACTIVATE_APPS))
    );
    // Granting more than the workflow's own record says gives it no more.
    let mut narrow = flow.clone();
    narrow.may = Caps::READ_SYSTEM;
    assert_eq!(
        start(&narrow, &good, CAPS),
        Err(StartError::Denied(
            Caps::READ_APPS.with(Caps::ACTIVATE_APPS)
        ))
    );
    for inputs in [
        &[][..],
        &[("other", text("1"))],
        &[good[0].clone(), good[0].clone()],
        &[("wanted", text(&"9".repeat(MAX_VALUE)))],
    ] {
        assert!(matches!(
            start(&flow, inputs, CAPS),
            Err(StartError::Input(_))
        ));
    }
    let mut unknown = flow.clone();
    unknown.steps[0].tool = "files.write".into();
    assert!(matches!(
        start(&unknown, &good, CAPS),
        Err(StartError::Unknown { step: 1, .. })
    ));
}

#[test]
fn conditions_stops_confirmation_and_retries() {
    let mut apps = MemStore::default();
    let mut m = Manager::start(&mut apps, config()).unwrap();
    let id = install(&mut m, PLAIN);
    let mut rig = Rig::new();
    let run = |rig: &mut Rig, m: &mut Manager<'_>, flow: &Workflow, sum: &str| {
        let mut runner = Runner::start(flow, &[("wanted", text(sum))], CAPS, &rig.tools).unwrap();
        rig.finish(m, &mut runner);
        runner.record().clone()
    };
    let did = |r: &RunRecord| r.steps.iter().map(|s| s.did).collect::<Vec<_>>();

    // The condition of the third step does not hold.
    let record = run(&mut rig, &mut m, &hand(), "2+3");
    assert_eq!(
        did(&record),
        [Did::Done, Did::Done, Did::Skipped, Did::Done]
    );
    assert_eq!(record.end, Some(End::Stopped { step: 4 }));
    assert!(!m.is_open(&id));

    *rig.facts.borrow_mut() = facts(50_000_000);
    let record = run(&mut rig, &mut m, &hand(), "2+2");
    assert_eq!(record.end, Some(End::Stopped { step: 1 }));

    // A bad expression fails on every try.
    *rig.facts.borrow_mut() = facts(3_000_000_000);
    let record = run(&mut rig, &mut m, &hand(), "2+");
    assert_eq!(record.steps[1].tries, 3);
    assert_eq!(record.steps[1].did, Did::Failed);
    assert!(matches!(record.end, Some(End::Failed { step: 2, .. })));

    // Asked each time, and nothing happens before the answer.
    let mut flow = hand();
    flow.steps[2].args[0].1 = Source::Fixed(text("nothing"));
    flow.steps[2].retries = 1;
    // A tool that changes what the user runs asks without being told to.
    flow.steps[2].confirm = false;
    let mut runner = Runner::start(&flow, &[("wanted", text("2+2"))], CAPS, &rig.tools).unwrap();
    let mut asked = 0;
    for turn in 0..50 {
        match runner.step(turn, &mut rig.tools) {
            Turn::Confirm => {
                asked += 1;
                let (step, tool, args) = runner.pending().unwrap();
                assert_eq!((step, tool), (3, "apps.open"));
                assert_eq!(args.get("app"), Some(&text("nothing")));
                // Waiting for the user costs no time.
                let later = turn + 1_000_000_000_000;
                assert_eq!(runner.step(later, &mut rig.tools), Turn::Confirm);
                assert!(!rig.desk.serve(&mut m, &mut NoFiles));
                assert!(runner.confirm() && !runner.confirm());
            }
            Turn::Working => {
                rig.desk.serve(&mut m, &mut NoFiles);
            }
            Turn::Ended => break,
        }
    }
    assert_eq!(asked, 2);
    assert!(matches!(
        runner.record().end,
        Some(End::Failed { step: 3, .. })
    ));

    let mut runner = Runner::start(&hand(), &[("wanted", text("2+2"))], CAPS, &rig.tools).unwrap();
    while runner.step(0, &mut rig.tools) != Turn::Confirm {}
    assert!(runner.refuse() && !runner.refuse() && !runner.confirm());
    assert_eq!(runner.record().end, Some(End::Refused { step: 3 }));
    assert_eq!(runner.step(1, &mut rig.tools), Turn::Ended);
    assert!(!rig.desk.serve(&mut m, &mut NoFiles));
    assert!(!m.is_open(&id));

    // Allowed, it opens.
    let record = run(&mut rig, &mut m, &hand(), "2+2");
    assert_eq!(record.steps[2].did, Did::Done);
    assert!(m.is_open(&id));
}

#[test]
fn a_run_is_cancelled_at_any_step_and_ends_by_its_time() {
    let mut apps = MemStore::default();
    let mut m = Manager::start(&mut apps, config()).unwrap();
    let id = install(&mut m, PLAIN);
    let inputs = [("wanted", text("2+2"))];
    let mut rig = Rig::new();
    let mut whole = Runner::start(&hand(), &inputs, CAPS, &rig.tools).unwrap();
    let turns = rig.finish(&mut m, &mut whole);
    assert!(turns >= 6, "{turns}");

    for after in 0..turns {
        m.close(&id);
        let mut rig = Rig::new();
        let mut runner = Runner::start(&hand(), &inputs, CAPS, &rig.tools).unwrap();
        for turn in 0..after {
            match runner.step(turn as u64, &mut rig.tools) {
                Turn::Confirm => assert!(runner.confirm()),
                Turn::Working if turn + 1 < after => {
                    rig.desk.serve(&mut m, &mut NoFiles);
                }
                _ => {}
            }
        }
        let was_open = m.is_open(&id);
        runner.cancel(&mut rig.tools);
        assert!(!rig.desk.serve(&mut m, &mut NoFiles), "after {after}");
        assert_eq!(m.is_open(&id), was_open);
        assert_eq!(runner.step(99, &mut rig.tools), Turn::Ended);
        let record = runner.record();
        if record.end != whole.record().end {
            assert!(
                matches!(record.end, Some(End::Cancelled { .. })),
                "{record:?}"
            );
        }
        let done = record.steps.iter().filter(|s| s.did != Did::Cancelled);
        assert!(done.zip(&whole.record().steps).all(|(a, b)| a.did == b.did));
    }

    // A platform that never serves the call.
    let mut flow = hand();
    flow.steps.truncate(1);
    flow.steps[0].stop = None;
    flow.steps[0].tool = "apps.list".into();
    flow.seconds = 2;
    let mut runner = Runner::start(&flow, &inputs, CAPS, &rig.tools).unwrap();
    assert_eq!(runner.step(0, &mut rig.tools), Turn::Working);
    assert_eq!(runner.step(3_000_000_000, &mut rig.tools), Turn::Ended);
    assert_eq!(runner.record().end, Some(End::TimeUp { step: 1 }));
    assert!(!rig.desk.serve(&mut m, &mut NoFiles));
}
