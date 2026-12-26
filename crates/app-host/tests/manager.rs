//! Which version is gone back to, what the owner granted, when a version
//! counts as proven and how long trying one may take.

mod common;

use app_host::manager::{Config, Error, Manager};
use app_host::model::{AppId, Origin, MAX_FAILURES};
use app_host::trial::{trial, TrustedTest, TEST_FUEL};
use applang::program::Use;
use applang::vm::Limits;
use applang::{compile, Value};
use common::*;
use persist::testing::MemStore;
use std::rc::Rc;

fn prove(m: &mut Manager<'_>, id: &AppId, clock: &mut Clock) {
    m.open(id).unwrap();
    clock.settle(m);
    for _ in 0..20 {
        clock.tap(m, "Add");
    }
    let manifest = m.manifest(id).unwrap();
    assert_eq!(manifest.good, Some(manifest.active));
}

/// A counter with a button that traps.
fn booming(step: u32) -> String {
    counter(step, "").replace(
        "button(\"Add\", add)",
        "button(\"Add\", add)\n    button(\"Boom\", boom)",
    ) + "\non boom():\n    count = 1 / 0\n"
}

fn update(m: &mut Manager<'_>, id: &AppId, source: &str, granted: &[Use]) {
    m.update(id, source, Origin::Model, "", granted).unwrap();
}

#[test]
fn a_version_that_failed_is_no_way_back_also_after_a_restart() {
    let mut files = MemStore::default();
    let id;
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        let mut clock = Clock::default();
        id = install(&mut m, &booming(1));
        m.open(&id).unwrap();
        clock.settle(&mut m);
        // Version 1 has failed and never proved itself.
        clock.tap(&mut m, "Boom");
        update(&mut m, &id, &counter(2, ""), ALL);
        assert_eq!(m.previous(&id), None);
        assert!(matches!(m.take_back(&id), Err(Error::NotFound)));
        assert_eq!(m.manifest(&id).unwrap().active, 2);
    }
    let m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.previous(&id), None);
}

#[test]
fn a_failing_update_goes_back_to_a_new_version_that_never_failed() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    clock.tap(&mut m, "Add");
    assert_eq!(m.manifest(&id).unwrap().good, None);
    update(&mut m, &id, &booming(2), ALL);
    clock.settle(&mut m);
    for _ in 0..MAX_FAILURES {
        clock.tap(&mut m, "Boom");
    }
    clock.settle(&mut m);
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.active, manifest.good), (1, None));
    assert!(manifest.probation && !manifest.quarantined);
    assert_eq!(count(&m, &id), 2);
    let failed = m.details(&id, 2).unwrap().health.unwrap();
    assert!(failed.taken_back && !failed.proven);
    assert_eq!(failed.failures, u32::from(MAX_FAILURES));
    assert_eq!(m.previous(&id), None);
    drop(m);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    m.open(&id).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id), 2);
}

#[test]
fn a_proven_version_is_preferred_to_a_nearer_one_that_never_was() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    prove(&mut m, &id, &mut clock);
    update(&mut m, &id, &counter(2, ""), ALL);
    update(&mut m, &id, &counter(3, ""), ALL);
    assert_eq!(m.take_back(&id).unwrap(), 1);
    drop(m);
    let m = Manager::start(&mut files, config()).unwrap();
    // 3 was taken back; 2 was never started and never failed.
    assert_eq!(m.previous(&id), None);
}

#[test]
fn going_back_to_an_untried_version_leaves_it_to_prove_itself() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    update(&mut m, &id, &counter(2, ""), ALL);
    m.open(&id).unwrap();
    clock.settle(&mut m);
    assert_eq!(m.take_back(&id).unwrap(), 1);
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.good, manifest.probation), (None, true));
    clock.settle(&mut m);
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    assert_eq!(m.manifest(&id).unwrap().good, Some(1));
}

#[test]
fn a_grant_outlives_a_version_that_does_not_ask_and_the_states_return() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    prove(&mut m, &id, &mut clock);
    let bare = counter(1, "").replace("uses storage\n", "");
    update(&mut m, &id, &bare, &[]);
    assert_eq!(m.manifest(&id).unwrap().granted, [Use::Storage]);
    drop(m);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.take_back(&id).unwrap(), 1);
    m.open(&id).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id), 20);
}

#[test]
fn a_new_version_gets_no_use_that_was_not_granted() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    let more = counter(1, "").replace("uses storage", "uses storage, network");
    update(&mut m, &id, &more, &[Use::Storage]);
    assert_eq!(m.manifest(&id).unwrap().granted, [Use::Storage]);
    // Refused for a use it asks for: that one is taken away.
    update(&mut m, &id, &counter(1, ""), &[]);
    assert!(m.manifest(&id).unwrap().granted.is_empty());
}

#[test]
fn a_view_that_keeps_failing_in_probation_is_taken_back() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    prove(&mut m, &id, &mut clock);
    let broken = counter(1, "").replace("text(str(count))", "text(str(1 / (21 - count)))");
    update(&mut m, &id, &broken, ALL);
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    assert_eq!(m.manifest(&id).unwrap().failures, 1);
    for _ in 0..40 {
        clock.turn(&mut m);
    }
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.active, manifest.good), (1, Some(1)));
    clock.settle(&mut m);
    assert!(m.details(&id, 2).unwrap().health.unwrap().taken_back);
}

#[test]
fn an_answer_is_no_event_of_the_user_and_a_press_is() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let source = "app \"Asker\"\nuses ai\nstate n = 0\nview:\n    button(\"Add\", answer)\n\
                  on answer(text):\n    n += 1\n";
    let id = install(&mut m, source);
    m.open(&id).unwrap();
    clock.settle(&mut m);
    for _ in 0..30 {
        assert!(m.deliver(&id, "answer", "hello"));
        clock.settle(&mut m);
    }
    assert_eq!(m.manifest(&id).unwrap().good, None);
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    assert_eq!(m.manifest(&id).unwrap().good, Some(1));
    assert_eq!(m.state(&id, "n"), Some(&Value::Int(50)));
}

#[test]
fn failures_far_apart_do_not_add_up_but_failures_in_a_row_do() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &booming(1));
    prove(&mut m, &id, &mut clock);
    m.close(&id);
    for _ in 0..2 * MAX_FAILURES {
        m.open(&id).unwrap();
        clock.settle(&mut m);
        clock.tap(&mut m, "Boom");
        // A session with a fault does not clear the count.
        clock.tap(&mut m, "Add");
        m.close(&id);
        assert_eq!(m.manifest(&id).unwrap().failures, 1);
        m.open(&id).unwrap();
        clock.settle(&mut m);
        clock.tap(&mut m, "Add");
        m.to_back();
        assert_eq!(m.manifest(&id).unwrap().failures, 0);
        m.close(&id);
    }
    for _ in 0..MAX_FAILURES {
        m.open(&id).unwrap();
        clock.settle(&mut m);
        clock.tap(&mut m, "Boom");
        m.close(&id);
    }
    assert!(m.manifest(&id).unwrap().quarantined);
}

/// `tests` tests that each turn a loop `turns` times.
fn slow(tests: usize, turns: u32) -> String {
    let mut source = format!(
        "app \"Slow\"\nstate n = 0\nfn work():\n    i = 0\n    while i < {turns}:\n        \
         i += 1\n    return i\nview:\n    text(n)\n"
    );
    for t in 0..tests {
        source += &format!("test \"t{t}\":\n    n = work()\n");
    }
    source
}

fn refusal(error: Error) -> String {
    match error {
        Error::Rejected(trial) => {
            assert!(!trial.passed() && trial.tested.own_passed < 240);
            assert!(trial.spent <= TEST_FUEL + 200_000, "{}", trial.spent);
            trial.first_failure.unwrap()
        }
        other => panic!("{other}"),
    }
}

#[test]
fn tests_that_are_slow_together_are_refused_and_change_nothing() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let many = slow(240, 150_000);
    let why = refusal(m.install(&many, Origin::User, "", &[]).unwrap_err());
    assert!(why.contains("together take more than 3000000"), "{why}");
    assert!(m.list().is_empty());
    let id = install(&mut m, &slow(1, 10));
    let why = refusal(m.update(&id, &many, Origin::User, "", &[]).unwrap_err());
    assert!(why.contains("together"), "{why}");
    assert_eq!(m.manifest(&id).unwrap().versions, [1]);
    // The same bound for a trial on its own and for trusted tests.
    let program = Rc::new(compile(&many).unwrap());
    let report = trial(&program, &[], Limits::default(), &[]);
    assert!(report.first_failure.unwrap().contains("together"));
    let go = "app \"Go\"\nstate n = 0\nview:\n    button(\"Go\", go)\n\
              on go():\n    i = 0\n    while i < 150000:\n        i += 1\n";
    let id = install(&mut m, go);
    let tap = TrustedTest::parse("taps", &"tap Go\n".repeat(200)).unwrap();
    m.set_trusted(&id, vec![tap]);
    let why = refusal(m.update(&id, go, Origin::User, "", &[]).unwrap_err());
    assert!(why.starts_with("trusted test \"taps\""), "{why}");
}

#[test]
fn the_limit_is_the_configs() {
    let mut files = MemStore::default();
    let small = Config {
        test_fuel: 1000,
        ..config()
    };
    let mut m = Manager::start(&mut files, small).unwrap();
    let refused = m.install(&slow(1, 1000), Origin::User, "", &[]);
    assert!(matches!(refused, Err(Error::Rejected(t))
        if t.first_failure.as_deref().is_some_and(|w| w.contains("more than 1000 "))));
    m.install(&slow(1, 10), Origin::User, "", &[]).unwrap();
}

#[test]
fn a_migrate_that_is_slow_counts_too() {
    let mut files = MemStore::default();
    let small = Config {
        test_fuel: 100_000,
        ..config()
    };
    let mut m = Manager::start(&mut files, small).unwrap();
    let mut clock = Clock::default();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    let slow = counter(
        1,
        "fn migrate(old):\n    i = 0\n    while i < 100000:\n        i += 1\n    return {}\n",
    );
    let refused = m.update(&id, &slow, Origin::Model, "", ALL);
    assert!(matches!(refused, Err(Error::Rejected(t))
        if t.first_failure.as_deref().is_some_and(|w| w.starts_with("migrate: the tests"))));
}
