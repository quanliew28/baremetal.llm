mod common;

use app_host::manager::{Config, Error, Manager, Notice, MAX_OPEN, MAX_QUEUE};
use app_host::model::{AppId, Origin};
use app_host::store::Quotas;
use app_host::trial::{trial, TrustedTest};
use applang::vm::Limits;
use applang::{compile, Value};
use common::*;
use persist::RamStore;
use std::rc::Rc;

fn ram() -> RamStore {
    RamStore::new(32 << 20)
}

#[test]
fn an_app_is_installed_used_left_and_found_again() {
    let mut files = ram();
    let id;
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        let installed = m
            .install(&counter(1, ""), Origin::User, "first", ALL)
            .unwrap();
        id = installed.id.clone();
        assert_eq!(id.as_str(), "counter");
        assert_eq!(installed.trial.tested.own_passed, 1);
        assert!(installed.trial.spent > 0 && installed.trial.bytecode_size > 0);
        m.open(&id).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        clock.tap(&mut m, "Add");
        clock.tap(&mut m, "Add");
        assert_eq!(count(&m, &id), 2);
        assert!(!m.view().is_empty());
        m.to_back();
        assert!(m.front().is_none());
        // In the back it gets no turns.
        assert!(!m.tap("Add"));
        clock.settle(&mut m);
        m.to_front(&id).unwrap();
        clock.settle(&mut m);
        assert_eq!(count(&m, &id), 2);
        m.close(&id);
        assert!(!m.is_open(&id));
    }
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.list().len(), 1);
    assert!(m.front().is_none() && !m.is_open(&id));
    m.open(&id).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id), 2);
    assert_eq!(m.versions(&id).unwrap()[0].note, "first");
    m.remove(&id).unwrap();
    assert!(m.list().is_empty());
    assert!(matches!(m.open(&id), Err(Error::NotFound)));
}

#[test]
fn the_same_name_is_a_new_version_or_a_numbered_app() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    let second = m.install(&counter(2, ""), Origin::Model, "", ALL).unwrap();
    assert_eq!((second.id.clone(), second.version), (id.clone(), 2));
    let other = m
        .install_new(&counter(1, ""), Origin::Model, "", ALL)
        .unwrap();
    assert_eq!(other.id.as_str(), "counter-2");
    assert_eq!(m.list().len(), 2);
}

#[test]
fn sources_that_fail_change_nothing() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    let broken = m.update(&id, "app \"x\"\nnonsense(", Origin::Model, "", ALL);
    assert!(matches!(broken, Err(Error::Compile(_))));
    let wrong = counter(2, "").replace("count == 2", "count == 3");
    let failed = m.update(&id, &wrong, Origin::Model, "", ALL);
    assert!(matches!(failed, Err(Error::Rejected(t)) if t.tested.own_failed == 1));
    // A trusted test the app knows nothing of.
    let hidden = TrustedTest::parse("one", "tap Add\nexpect state count 1").unwrap();
    m.set_trusted(&id, vec![hidden]);
    let failed = m.update(&id, &counter(2, ""), Origin::Model, "", ALL);
    assert!(matches!(failed, Err(Error::Rejected(t)) if t.tested.trusted_failed == 1));
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.active, manifest.versions.len()), (1, 1));
}

#[test]
fn states_are_carried_by_name_and_kind_and_migrated() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(
        &mut m,
        &counter(1, "state name = \"a\"\nstate gone = 5\nstate turned = 1\n"),
    );
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    let next = counter(
        2,
        "state name = \"z\"\nstate turned = \"text\"\nstate added = 7\nstate doubled = 0\n\n\
         fn migrate(old):\n    return {\"doubled\": old[\"count\"] * 2 + old[\"gone\"]}\n",
    );
    m.update(&id, &next, Origin::Model, "", ALL).unwrap();
    clock.settle(&mut m);
    let state = |m: &Manager, name: &str| m.state(&id, name).cloned();
    assert_eq!(state(&m, "count"), Some(Value::Int(1)));
    assert_eq!(state(&m, "name"), Some(Value::text("a")));
    assert_eq!(state(&m, "turned"), Some(Value::text("text")));
    assert_eq!(state(&m, "added"), Some(Value::Int(7)));
    assert_eq!(state(&m, "doubled"), Some(Value::Int(7)));
    assert_eq!(state(&m, "gone"), None);
    // Back to the version before, with its states of before.
    assert_eq!(m.take_back(&id).unwrap(), 1);
    clock.settle(&mut m);
    assert_eq!(state(&m, "gone"), Some(Value::Int(5)));
    assert_eq!(state(&m, "turned"), Some(Value::Int(1)));
}

#[test]
fn a_bad_migrate_rejects_the_candidate() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    for bad in [
        "fn migrate(old):\n    return 3\n",
        "fn migrate(old):\n    return {\"nothing\": 1}\n",
        "fn migrate(old):\n    return {\"count\": old[\"missing\"]}\n",
        "fn migrate(old):\n    while true:\n        pass\n    return {}\n",
    ] {
        let result = m.update(&id, &counter(2, bad), Origin::Model, "", ALL);
        assert!(
            matches!(result, Err(Error::Rejected(_))),
            "{bad}: {result:?}"
        );
    }
    clock.settle(&mut m);
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    assert_eq!(count(&m, &id), 1);
}

#[test]
fn a_new_version_is_kept_after_twenty_events() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    assert!(m.manifest(&id).unwrap().probation);
    clock.settle(&mut m);
    let mut notices = Vec::new();
    for _ in 0..19 {
        notices.extend(clock.tap(&mut m, "Add"));
    }
    assert_eq!(m.manifest(&id).unwrap().good, None);
    notices.extend(clock.tap(&mut m, "Add"));
    assert!(notices.contains(&Notice::Committed {
        id: id.clone(),
        version: 1
    }));
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.good, manifest.probation), (Some(1), false));
}

#[test]
fn a_new_version_is_kept_after_a_minute_in_front() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, PLAIN);
    m.open(&id).unwrap();
    for n in 0..59 {
        m.turn(n * 1_000_000_000, 1 << 20, &mut Quiet);
    }
    assert_eq!(m.manifest(&id).unwrap().good, None);
    for n in 59..62 {
        m.turn(n * 1_000_000_000, 1 << 20, &mut Quiet);
    }
    assert_eq!(m.manifest(&id).unwrap().good, Some(1));
}

#[test]
fn a_thousand_opens_and_closes() {
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    let mut clock = Clock::default();
    for _ in 0..1000 {
        m.open(&id).unwrap();
        clock.turn(&mut m);
        m.close(&id);
    }
    assert_eq!(m.memory(), 0);
    assert_eq!(m.manifest(&id).unwrap().failures, 0);
}

#[test]
fn at_most_four_apps_are_open_and_their_memory_is_bounded() {
    let mut files = ram();
    let config = Config {
        total_memory: 1 << 20,
        ..Config::default()
    };
    let mut m = Manager::start(&mut files, config).unwrap();
    let mut ids = Vec::new();
    for _ in 0..MAX_OPEN + 2 {
        ids.push(
            m.install_new(&counter(1, ""), Origin::Fixture, "", ALL)
                .unwrap()
                .id,
        );
    }
    let mut clock = Clock::default();
    for id in &ids {
        m.open(id).unwrap();
        clock.turn(&mut m);
    }
    let open = ids.iter().filter(|id| m.is_open(id)).count();
    assert_eq!(open, MAX_OPEN);
    assert!(!m.is_open(&ids[0]) && !m.is_open(&ids[1]));
    assert!(m.memory() <= 1 << 20);
}

#[test]
fn events_wait_in_a_bounded_queue_that_keeps_the_users() {
    let ticking = format!("{PLAIN}\non tick():\n    pass\n");
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &ticking);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..MAX_QUEUE {
        assert!(m.tap("Add"));
    }
    // Full of the user's: no more, and none of them is lost to a tick.
    assert!(!m.tap("Add"));
    for _ in 0..3 {
        clock.turn(&mut m);
    }
    assert_eq!(m.state(&id, "n"), Some(&Value::Int(MAX_QUEUE as i64)));
}

#[test]
fn input_reaches_the_bound_state_in_order() {
    let source = r#"app "Note"
state draft = ""
state saved = ""
view:
    input(draft)
    button("Save", save)
on save():
    saved = draft
"#;
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, source);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    assert!(m.enter(0, Value::text("milk")));
    assert!(m.tap("Save"));
    clock.settle(&mut m);
    assert_eq!(m.state(&id, "saved"), Some(&Value::text("milk")));
}

#[test]
fn a_long_entry_is_given_a_slice_at_a_time() {
    let source = r#"app "Slow"
state n = 0
view:
    button("Go", go)
on go():
    while n < 1000:
        n += 1
"#;
    let mut files = ram();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, source);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    assert!(m.tap("Go"));
    m.turn(clock.0, 100, &mut Quiet);
    assert!(m.usage().unwrap().0 <= 120);
    for n in 0..1000 {
        m.turn(clock.0 + n, 100, &mut Quiet);
    }
    assert_eq!(m.state(&id, "n"), Some(&Value::Int(1000)));
}

#[test]
fn quotas_are_kept() {
    let mut files = ram();
    let config = Config {
        quotas: Quotas {
            max_apps: 2,
            max_versions: 3,
            ..Quotas::default()
        },
        ..Config::default()
    };
    let mut m = Manager::start(&mut files, config).unwrap();
    let id = install(&mut m, &counter(1, ""));
    for step in 2..8 {
        m.update(&id, &counter(step, ""), Origin::Model, "", ALL)
            .unwrap();
    }
    assert_eq!(m.manifest(&id).unwrap().versions, [5, 6, 7]);
    install(&mut m, PLAIN);
    assert!(matches!(
        m.install_new(PLAIN, Origin::User, "", ALL),
        Err(Error::Full(_))
    ));
    let small = Config {
        quotas: Quotas {
            version_bytes: 64,
            ..Quotas::default()
        },
        ..Config::default()
    };
    let mut other = ram();
    let mut m = Manager::start(&mut other, small).unwrap();
    assert!(matches!(
        m.install(PLAIN, Origin::User, "", ALL),
        Err(Error::Full(_))
    ));
    let tight = Config {
        quotas: Quotas {
            total_bytes: 100,
            ..Quotas::default()
        },
        ..Config::default()
    };
    let mut other = ram();
    let mut m = Manager::start(&mut other, tight).unwrap();
    assert!(matches!(
        m.install(PLAIN, Origin::User, "", ALL),
        Err(Error::Full(_))
    ));
    assert!(m.list().is_empty());
}

#[test]
fn a_trial_is_the_same_every_time_and_stops_what_never_ends() {
    let program = Rc::new(compile(&counter(1, "")).unwrap());
    let tests = [TrustedTest::parse(
        "t",
        "# comment\ntap Add\ntick 3\nclock 2.5\nexpect state count 1\nexpect text 1\n\
         expect button Add\nexpect no-trap\n",
    )
    .unwrap()];
    let first = trial(&program, ALL, Limits::default(), &tests);
    assert_eq!(first, trial(&program, ALL, Limits::default(), &tests));
    assert!(first.passed(), "{first:?}");
    assert!(first.spent > 0 && first.peak_memory > 0 && first.widgets == 2);
    let endless = "app \"E\"\nstate n = 0\nview:\n    button(\"Go\", go)\non go():\n    while true:\n        n += 1\n";
    let program = Rc::new(compile(endless).unwrap());
    let go = [TrustedTest::parse("go", "tap Go").unwrap()];
    let report = trial(&program, ALL, Limits::default(), &go);
    assert!(report.first_failure.unwrap().contains("OutOfFuel"));
    for bad in [
        "dance",
        "expect",
        "tick 100000",
        "enter x {",
        "expect state x",
    ] {
        assert!(TrustedTest::parse("b", bad).is_err(), "{bad}");
    }
}

#[test]
fn a_taken_back_app_keeps_working_after_a_restart() {
    let mut files = ram();
    let id: AppId;
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        id = install(&mut m, &counter(1, ""));
        m.update(&id, &counter(2, ""), Origin::Model, "", ALL)
            .unwrap();
        assert_eq!(m.take_back(&id).unwrap(), 1);
        m.activate(&id, 2).unwrap();
        assert_eq!(m.manifest(&id).unwrap().active, 2);
        assert_eq!(m.take_back(&id).unwrap(), 1);
    }
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    assert_eq!(count(&m, &id), 1);
}
