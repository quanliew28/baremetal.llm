//! Independent review 3: saved workflows against damaged and hostile input.
//! All of this held.

mod common;

use agent::policy::Caps;
use agent::registry::Registry;
use agent::system::{Facts, System};
use agent::tools::basic::Calculator;
use app_host::tools::Desk;
use app_host::workflow::*;
use persist::testing::MemStore;
use std::cell::RefCell;
use std::rc::Rc;
use storage_api::FileStore;

const TEXT: &str = "workflow 1\nname check\nversion 2\nmay read-system read-apps activate-apps\n\
    limit 60\ninput sum\nstep calculator.evaluate\narg expression input sum\nstep system.memory\n\
    stop-if free_mb below 100\nstep calculator.evaluate\narg expression from 2 free_mb\n\
    when 1 value above 10\nretry 2\nstep apps.open\narg app fixed \"notes\"\nconfirm\nend\n";

fn tools() -> Registry {
    Registry::new(vec![
        Box::new(Calculator),
        Box::new(System(Rc::new(RefCell::new(Facts::default())))),
        Box::new(Desk::new().toolbox()),
    ])
    .unwrap()
}

/// What parses is within every bound and reads back as it is written.
fn holds(text: &str) {
    if let Ok(flow) = Workflow::parse(text) {
        flow.check().unwrap();
        assert_eq!(Workflow::parse(&flow.write()).unwrap(), flow, "{text:?}");
    }
}

#[test]
fn changed_and_hostile_texts_are_refused_or_read_back() {
    holds(TEXT);
    let bytes = TEXT.as_bytes();
    let mut seed = 3u64;
    let mut next = |n: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) as usize % n
    };
    for _ in 0..20_000 {
        let mut changed = bytes.to_vec();
        for _ in 0..1 + next(4) {
            let at = next(changed.len());
            match next(4) {
                0 => changed[at] = next(128) as u8,
                1 => drop(changed.remove(at)),
                2 => changed.insert(at, b"\n\"[{ 9e.-"[next(9)]),
                _ => {
                    let from = next(changed.len());
                    let piece: Vec<u8> = changed[from..].iter().take(next(60)).copied().collect();
                    changed.splice(at..at, piece);
                }
            }
        }
        if let Ok(text) = std::str::from_utf8(&changed) {
            holds(text);
        }
    }
    for value in [
        "[".repeat(8000),
        "{\"a\":".repeat(2000),
        "1e999".into(),
        "-1e999".into(),
        "99999999999999999999999999999999999999999".into(),
        "\"\\u2028\\r\"".into(),
        "1e300".into(),
    ] {
        holds(&TEXT.replace("\"notes\"", &value));
    }
    holds(&TEXT.replace("limit 60", "limit 4294967295"));
    holds(&TEXT.replace("version 2", "version 4294967295"));
}

#[test]
fn a_changed_record_is_not_run_as_another_workflow() {
    let mut files = MemStore::default();
    let mut flow = Workflow::parse(TEXT).unwrap();
    save(&mut files, &mut flow).unwrap();
    let names: Vec<String> = files
        .list("workflow")
        .unwrap()
        .into_iter()
        .map(|e| format!("workflow/{}", e.name))
        .collect();
    assert_eq!(names.len(), 1);
    let whole = files.read_all(&names[0]).unwrap();
    for at in 0..whole.len() {
        let mut changed = whole.clone();
        changed[at] ^= 1;
        files.write_atomic(&names[0], &changed).unwrap();
        if let Ok(read) = load(&mut files, "check") {
            assert_eq!(read, flow, "byte {at}");
        }
    }
}

#[test]
fn a_start_is_refused_without_what_the_steps_need() {
    let tools = tools();
    let flow = Workflow::parse(TEXT).unwrap();
    let inputs = [("sum", agent::Value::Text("1+1".into()))];
    let all = Caps::READ_SYSTEM
        .with(Caps::READ_APPS)
        .with(Caps::ACTIVATE_APPS);
    assert!(Runner::start(&flow, &inputs, all, &tools).is_ok());
    let denied = Runner::start(&flow, &inputs, Caps::READ_SYSTEM, &tools);
    assert!(matches!(denied, Err(StartError::Denied(_))));
    let narrowed = Workflow::parse(&TEXT.replace(" activate-apps", "")).unwrap();
    let denied = Runner::start(&narrowed, &inputs, all, &tools);
    assert!(matches!(denied, Err(StartError::Denied(_))));
}

#[test]
fn every_try_of_a_step_that_activates_is_asked_for() {
    let text = "workflow 1\nname again\nmay activate-apps\nstep apps.open\n\
                arg app fixed \"none\"\nretry 3\nend\n";
    let flow = Workflow::parse(text).unwrap();
    let desk = Desk::new();
    let mut tools = Registry::new(vec![Box::new(desk.toolbox())]).unwrap();
    let mut files = MemStore::default();
    let mut manager = app_host::manager::Manager::start(&mut files, common::config()).unwrap();
    let mut runner = Runner::start(&flow, &[], Caps::ACTIVATE_APPS, &tools).unwrap();
    let mut asked = 0;
    for turn in 0..100u64 {
        match runner.step(turn * 1_000_000, &mut tools) {
            Turn::Ended => break,
            Turn::Confirm => {
                asked += 1;
                assert!(runner.confirm());
                assert!(!runner.confirm(), "one yes is one try");
            }
            Turn::Working => {
                desk.serve(&mut manager, &mut app_host::tools::NoFiles);
            }
        }
    }
    assert_eq!(asked, 4);
    assert!(matches!(runner.record().end, Some(End::Failed { .. })));
}
