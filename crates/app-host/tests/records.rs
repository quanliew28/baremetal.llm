//! What is kept beside the apps: trusted tests, what a version was made with
//! and what happened to it. And records written before there were such.

mod common;

use app_host::manager::{Config, Error, Manager, Notice};
use app_host::model::{AppId, Origin, Version};
use app_host::store::{AppStore, StoreError};
use app_host::trial::{Step, TrustedTest};
use applang::program::Use;
use applang::Value;
use common::*;
use persist::testing::MemStore;
use storage_api::FileStore;

fn id() -> AppId {
    AppId::new("counter").unwrap()
}

fn every_step() -> TrustedTest {
    TrustedTest {
        name: "every step".into(),
        steps: vec![
            Step::Tap("Add".into()),
            Step::Enter("s".into(), Value::list(vec![Value::Int(-1), Value::None])),
            Step::Tick(5),
            Step::Clock(12.5),
            Step::Answer("yes".into()),
            Step::Fetched(String::new()),
            Step::StateIs("s".into(), Value::Float(0.5)),
            Step::TextVisible("é".into()),
            Step::ButtonThere("Add".into()),
            Step::NoTrap,
        ],
    }
}

fn adds_one() -> TrustedTest {
    TrustedTest::parse("adds one", "tap Add\nexpect state count 1").unwrap()
}

fn damage(files: &mut MemStore, path: &str) {
    let mut data = files.read_all(path).unwrap();
    let at = data.len() / 2;
    data[at] ^= 1;
    files.write_atomic(path, &data).unwrap();
}

#[test]
fn trusted_tests_are_kept_over_a_restart() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    // Also before the app is there, and across a rejected install.
    m.save_trusted(&id(), vec![adds_one()]).unwrap();
    let wrong = m.install(&counter(2, ""), Origin::Model, "", ALL);
    assert!(matches!(wrong, Err(Error::Rejected(t)) if t.tested.trusted_failed == 1));
    m.save_trusted(&AppId::new("other").unwrap(), vec![every_step()])
        .unwrap();
    drop(m);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.trusted_of(&id()), [adds_one()]);
    assert_eq!(m.trusted_of(&AppId::new("other").unwrap()), [every_step()]);
    install(&mut m, &counter(1, ""));
    let wrong = m.update(&id(), &counter(2, ""), Origin::Model, "", ALL);
    assert!(matches!(wrong, Err(Error::Rejected(_))));
    // Removing the app removes them.
    m.remove(&id()).unwrap();
    drop(m);
    let m = Manager::start(&mut files, config()).unwrap();
    assert!(m.trusted_of(&id()).is_empty());
    assert!(m.unverified(&id()).is_none());
}

#[test]
fn damaged_trusted_tests_stop_automatic_changes() {
    let mut files = MemStore::default();
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        install(&mut m, &counter(1, ""));
        m.save_trusted(&id(), vec![adds_one()]).unwrap();
    }
    damage(&mut files, "trusted/counter.g0");
    damage(&mut files, "trusted/counter.g1");
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.unverified(&id()).unwrap().contains("damaged"));
    assert!(m.repairs().iter().any(|r| r.contains("trusted tests")));
    assert!(m.trusted_of(&id()).is_empty());
    let evolved = m.update(&id(), &counter(1, ""), Origin::Evolution, "", ALL);
    assert!(matches!(evolved, Err(Error::Damaged(why)) if why.contains("not verified")));
    assert_eq!(m.manifest(&id()).unwrap().active, 1);
    // The owner may still change it, and setting the tests again ends it.
    m.update(&id(), &counter(1, ""), Origin::User, "", ALL)
        .unwrap();
    m.save_trusted(&id(), vec![adds_one()]).unwrap();
    assert!(m.unverified(&id()).is_none());
    m.update(&id(), &counter(1, ""), Origin::Evolution, "", ALL)
        .unwrap();
}

#[test]
fn a_failure_to_save_trusted_tests_is_told() {
    let mut files = MemStore::default();
    install(
        &mut Manager::start(&mut files, config()).unwrap(),
        &counter(1, ""),
    );
    files.set_read_only(true);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.save_trusted(&id(), vec![adds_one()]).is_err());
    m.set_trusted(&id(), vec![adds_one()]);
    let notices = Clock::default().turn(&mut m).notices;
    assert!(matches!(&notices[..], [Notice::SaveFailed { why, .. }] if why.contains("trusted")));
    assert_eq!(m.trusted_of(&id()), [adds_one()]);
}

#[test]
fn too_many_or_too_large_trusted_tests_are_refused() {
    let mut files = MemStore::default();
    let mut store = AppStore::new(&mut files);
    let many = vec![adds_one(); 65];
    assert!(matches!(
        store.write_trusted(&id(), &many),
        Err(StoreError::Full(_))
    ));
    let large = TrustedTest {
        name: "n".into(),
        steps: vec![Step::Answer("x".repeat(70_000))],
    };
    assert!(matches!(
        store.write_trusted(&id(), &[large]),
        Err(StoreError::Full(_))
    ));
    assert_eq!(store.read_trusted(&id()), Ok(None));
}

#[test]
fn a_version_carries_what_it_was_made_with_and_what_happened_to_it() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    install(&mut m, &counter(1, ""));
    m.open(&id()).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    let first = m.details(&id(), 1).unwrap();
    assert_eq!(first.facts.as_ref().unwrap().created, None);
    assert!(first.health.unwrap().proven);

    m.set_time(Some(1_800_000_000));
    let bad = counter(2, "").replace(
        "button(\"Add\", add)",
        "button(\"Add\", add)\n    button(\"Boom\", boom)",
    ) + "\non boom():\n    count = 1 / 0\n";
    m.update(&id(), &bad, Origin::Model, "faster", ALL).unwrap();
    m.link_experiment(&id(), 2, 7).unwrap();
    clock.settle(&mut m);
    clock.tap(&mut m, "Boom");
    let two = m.details(&id(), 2).unwrap();
    let facts = two.facts.unwrap();
    assert_eq!(facts.created, Some(1_800_000_000));
    assert_eq!(facts.permissions, [Use::Storage]);
    assert_eq!(two.asks, [Use::Storage]);
    assert_eq!(facts.fuel, m.limits().fuel);
    assert!(facts.spent > 0 && facts.peak_memory > 0 && facts.widgets >= 3);
    assert_ne!(two.code_hash, first.code_hash);
    let health = two.health.unwrap();
    assert_eq!(
        (health.activations, health.activated, health.replaced),
        (1, Some(1_800_000_000), Some(1))
    );
    assert_eq!(
        (health.failures, health.proven, health.experiment),
        (1, false, Some(7))
    );

    m.take_back(&id()).unwrap();
    drop(m);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.details(&id(), 2).unwrap().health.unwrap().taken_back);
    let back = m.details(&id(), 1).unwrap().health.unwrap();
    assert_eq!((back.activations, back.replaced), (2, Some(2)));
}

#[test]
fn a_damaged_record_of_health_stops_nothing() {
    let mut files = MemStore::default();
    install(
        &mut Manager::start(&mut files, config()).unwrap(),
        &counter(1, ""),
    );
    damage(&mut files, "health/counter.g0");
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.details(&id(), 1).unwrap().health.is_none());
    m.update(&id(), &counter(2, ""), Origin::Model, "", ALL)
        .unwrap();
    assert!(m.details(&id(), 2).unwrap().health.is_some());
}

/// Written by the first format: a counter installed, used 20 times and
/// replaced by one that adds 2.
fn format_one() -> MemStore {
    let mut files = MemStore::default();
    files.create_dir_all("apps").unwrap();
    files.create_dir_all("apps/counter").unwrap();
    for line in include_str!("data/format1.txt").lines() {
        let mut parts = line.split('"');
        let (name, hex) = (parts.nth(1).unwrap(), parts.nth(1).unwrap());
        let data: Vec<u8> = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
            .collect();
        files
            .write_atomic(&format!("apps/counter/{name}"), &data)
            .unwrap();
    }
    files
}

#[test]
fn records_of_the_first_format_are_read() {
    let mut files = format_one();
    let mut m = Manager::start(&mut files, Config::default()).unwrap();
    assert!(m.damaged().is_empty() && m.repairs().is_empty());
    let manifest = m.manifest(&id()).unwrap();
    assert_eq!(
        (manifest.active, manifest.versions.as_slice()),
        (2, &[1, 2][..])
    );
    let Version {
        note,
        origin,
        parent,
        ..
    } = m.version(&id(), 2).unwrap();
    assert_eq!(
        (note.as_str(), origin, parent),
        ("twice", Origin::Model, Some(1))
    );
    let old = m.details(&id(), 2).unwrap();
    assert!(old.facts.is_none());
    // Left on probation: the start counted that.
    assert_eq!(old.health.unwrap().failures, 1);
    assert_eq!(old.asks, [Use::Storage]);
    m.open(&id()).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    assert_eq!(count(&m, &id()), 20);
    m.update(&id(), &counter(3, ""), Origin::Model, "", ALL)
        .unwrap();
    assert!(m.details(&id(), 3).unwrap().facts.is_some());
    assert_eq!(m.take_back(&id()).unwrap(), 1);
}
