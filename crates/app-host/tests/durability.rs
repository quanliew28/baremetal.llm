//! Cuts, damage and injected failures: the apps are the old or the new ones.

mod common;

use app_host::manager::{Activation, Config, Error, Faults, Manager, ACTIVATIONS};
use app_host::model::{AppId, Origin, MAX_FAILURES};
use app_host::store::AppStore;
use app_host::trial::TrustedTest;
use applang::Value;
use common::*;
use persist::testing::{CrashOutcome, MemStore};
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

fn id() -> AppId {
    AppId::new("counter").unwrap()
}

/// What must be true of the app after any interruption: it opens, its active
/// version is one of the two, and it counts on with that version's step.
fn check(files: &mut dyn FileStore, expect: &[Option<u32>], why: &str) {
    let mut m = Manager::start(files, config()).unwrap();
    assert!(m.damaged().is_empty(), "{why}: {:?}", m.damaged());
    let active = m.manifest(&id()).ok().map(|m| m.active);
    assert!(expect.contains(&active), "{why}: {active:?}");
    let Some(active) = active else {
        return;
    };
    m.open(&id()).unwrap_or_else(|e| panic!("{why}: {e}"));
    let mut clock = Clock::default();
    clock.settle(&mut m);
    assert!(m.fault().is_none(), "{why}: {:?}", m.fault());
    let before = count(&m, &id());
    // The states of a proven version are never lost: from the fixtures
    // that have them, at least those.
    if why.starts_with("kept ") {
        assert!(before >= 20, "{why}: count {before}");
    }
    clock.tap(&mut m, "Add");
    let step = count(&m, &id()) - before;
    assert_eq!(step, i64::from(active), "{why}");
    // Recovery is done once; a second start finds nothing to do.
    drop(m);
    let again = Manager::start(files, config()).unwrap();
    assert!(again.repairs().is_empty(), "{why}: {:?}", again.repairs());
}

/// Version 1 installed, used until it is kept, the count at 1 per tap.
fn used() -> MemStore {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    assert_eq!(m.manifest(&id).unwrap().good, Some(1));
    m.close(&id);
    files
}

/// Versions 1 and 2, version 2 not yet proven.
fn replaced() -> MemStore {
    let mut files = used();
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.update(&id(), &counter(2, ""), Origin::Model, "", ALL)
        .unwrap();
    files
}

/// Runs `act` on a copy of `from`, cut at every single write in turn.
fn cut_everywhere(
    name: &str,
    from: &MemStore,
    expect: &[Option<u32>],
    act: impl Fn(&mut Manager<'_>),
) {
    let mut cuts = 0;
    for outcome in [CrashOutcome::Old, CrashOutcome::New] {
        for nth in 1.. {
            let mut files = from.clone();
            let mut m = Manager::start(&mut files, config()).unwrap();
            drop(m);
            files.crash_at(nth, outcome);
            m = match Manager::start(&mut files, config()) {
                Ok(m) => m,
                Err(_) => {
                    files.reboot();
                    check(&mut files, expect, name);
                    continue;
                }
            };
            act(&mut m);
            drop(m);
            let done = files.mutations() < nth;
            files.reboot();
            check(
                &mut files,
                expect,
                &format!("{name}: cut {nth} {outcome:?}"),
            );
            if done {
                break;
            }
            cuts += 1;
        }
    }
    assert!(cuts > 2, "{name}: only {cuts} cuts");
}

#[test]
fn a_cut_during_install_leaves_no_app_or_the_app() {
    cut_everywhere("install", &MemStore::default(), &[None, Some(1)], |m| {
        let _ = m.install(&counter(1, ""), Origin::Fixture, "", ALL);
    });
}

#[test]
fn a_cut_during_replacement_leaves_the_old_or_the_new() {
    cut_everywhere("kept update", &used(), &[Some(1), Some(2)], |m| {
        let _ = m.open(&id());
        Clock::default().settle(m);
        let _ = m.update(&id(), &counter(2, ""), Origin::Model, "", ALL);
    });
}

#[test]
fn a_cut_during_take_back_and_activate_leaves_the_old_or_the_new() {
    cut_everywhere("kept take back", &replaced(), &[Some(1), Some(2)], |m| {
        let _ = m.take_back(&id());
    });
    let mut files = replaced();
    Manager::start(&mut files, config())
        .unwrap()
        .take_back(&id())
        .unwrap();
    cut_everywhere("kept activate", &files, &[Some(1), Some(2)], |m| {
        let _ = m.activate(&id(), 2);
    });
}

#[test]
fn a_cut_during_removal_leaves_the_app_or_nothing() {
    cut_everywhere("remove", &replaced(), &[None, Some(2)], |m| {
        let _ = m.remove(&id());
    });
}

#[test]
fn a_cut_while_states_are_saved_and_a_version_is_kept() {
    cut_everywhere("kept save", &used(), &[Some(1)], |m| {
        if m.open(&id()).is_ok() {
            let mut clock = Clock::default();
            clock.settle(m);
            for _ in 0..22 {
                m.tap("Add");
                clock.settle(m);
            }
            m.close(&id());
        }
    });
}

/// A medium without atomic writes: the cut write is left half done.
struct Torn {
    inner: MemStore,
    left: usize,
}

impl FileStore for Torn {
    fn info(&mut self) -> StoreInfo {
        self.inner.info()
    }
    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.inner.list(dir)
    }
    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.inner.size(path)
    }
    fn read_at(&mut self, path: &str, at: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.inner.read_at(path, at, buf)
    }
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        match self.left {
            0 => Err(StorageError::Device("off")),
            1 => {
                self.left = 0;
                self.inner.write_atomic(path, &data[..data.len() / 2])?;
                Err(StorageError::Device("cut"))
            }
            _ => {
                self.left -= 1;
                self.inner.write_atomic(path, data)
            }
        }
    }
    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        if self.left == 0 {
            return Err(StorageError::Device("off"));
        }
        self.inner.remove(path)
    }
    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        self.inner.create_dir_all(dir)
    }
}

#[test]
fn a_torn_write_leaves_the_old_or_the_new() {
    for (from, expect) in [
        (MemStore::default(), [None, Some(1)]),
        (used(), [Some(1), Some(2)]),
    ] {
        for nth in 1..20 {
            let mut torn = Torn {
                inner: from.clone(),
                left: nth,
            };
            if let Ok(mut m) = Manager::start(&mut torn, config()) {
                let step = if expect[0].is_none() { 1 } else { 2 };
                let _ = m.install(&counter(step, ""), Origin::Fixture, "", ALL);
            }
            check(&mut torn.inner, &expect, &format!("torn write {nth}"));
        }
    }
}

fn damage(files: &mut MemStore, path: &str) {
    let mut data = files.read_all(path).unwrap();
    let at = data.len() / 2;
    data[at] ^= 1;
    files.write_atomic(path, &data).unwrap();
}

#[test]
fn either_copy_of_the_manifest_may_be_damaged() {
    for copy in ["apps/counter/m.g0", "apps/counter/m.g1"] {
        let mut files = replaced();
        damage(&mut files, copy);
        check(&mut files, &[Some(2)], copy);
    }
}

#[test]
fn with_both_copies_damaged_the_app_is_listed_and_kept() {
    let mut files = replaced();
    damage(&mut files, "apps/counter/m.g0");
    damage(&mut files, "apps/counter/m.g1");
    let files_before = files.list("apps/counter").unwrap().len();
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.list().is_empty());
    assert_eq!(m.damaged()[0].id, id());
    // Its id is not given away, and it can be removed.
    let other = install(&mut m, &counter(1, ""));
    assert_eq!(other.as_str(), "counter-2");
    drop(m);
    assert_eq!(files.list("apps/counter").unwrap().len(), files_before);
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.remove(&id()).unwrap();
    assert!(m.damaged().is_empty());
}

#[test]
fn a_damaged_or_missing_version_is_fallen_back_from() {
    // Version 1 is the good one, 2 is active and breaks.
    let mut files = used();
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        m.open(&id()).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        m.update(&id(), &counter(2, ""), Origin::Model, "", ALL)
            .unwrap();
    }
    let mut broken = files.clone();
    damage(&mut broken, "apps/counter/v2.g0");
    let m = Manager::start(&mut broken, config()).unwrap();
    assert_eq!(m.manifest(&id()).unwrap().active, 1);
    assert!(m.repairs().iter().any(|r| r.contains("version 2")));
    drop(m);
    check(&mut broken, &[Some(1)], "damaged");
    let mut gone = files.clone();
    gone.remove("apps/counter/v2.g0").unwrap();
    check(&mut gone, &[Some(1)], "missing");
    // No good one left: the newest whole one.
    let mut no_good = files.clone();
    damage(&mut no_good, "apps/counter/v1.g0");
    check(&mut no_good, &[Some(2)], "good damaged");
    // None at all: listed, never dropped.
    damage(&mut files, "apps/counter/v1.g0");
    damage(&mut files, "apps/counter/v2.g0");
    let m = Manager::start(&mut files, config()).unwrap();
    assert!(m.list().is_empty());
    assert_eq!(m.damaged()[0].id, id());
}

#[test]
fn damaged_states_start_the_app_anew() {
    let mut files = used();
    damage(&mut files, "apps/counter/d1.g0");
    let _ = files.remove("apps/counter/d1.g1");
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.open(&id()).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id()), 0);
}

#[test]
fn recover_removes_what_nothing_names() {
    let mut files = used();
    files.write_atomic("apps/counter/v9.g0", b"left").unwrap();
    files.write_atomic("apps/counter/d9.g0", b"left").unwrap();
    let mut store = AppStore::new(&mut files);
    let found = store.recover().unwrap();
    assert_eq!(found.apps.len(), 1);
    assert_eq!(found.apps[0].next, 10);
    assert!(files.size("apps/counter/v9.g0").is_err());
    assert!(files.size("apps/counter/d9.g0").is_err());
}

struct At(Activation);

impl Faults for At {
    fn at(&mut self, step: Activation) -> bool {
        step == self.0
    }
}

#[test]
fn a_failure_at_every_step_leaves_the_old_or_the_new() {
    use Activation as A;
    let before_the_manifest = [
        A::Compile,
        A::Trial,
        A::Migrate,
        A::Health,
        A::WriteVersion,
        A::WriteStates,
        A::WriteManifest,
    ];
    for step in ACTIVATIONS {
        // A new app.
        let mut files = MemStore::default();
        let mut m = Manager::start(&mut files, config()).unwrap();
        m.set_faults(Box::new(At(step)));
        let _ = m.install(&counter(1, ""), Origin::Fixture, "", ALL);
        drop(m);
        check(&mut files, &[None, Some(1)], &format!("install {step:?}"));

        // A replacement of a running app.
        let mut files = used();
        let mut m = Manager::start(&mut files, config()).unwrap();
        m.open(&id()).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        m.set_faults(Box::new(At(step)));
        let result = m.update(&id(), &counter(2, ""), Origin::Model, "", ALL);
        let old = before_the_manifest.contains(&step);
        if old {
            assert!(matches!(result, Err(Error::Injected(s)) if s == step));
        }
        let active = m.manifest(&id()).unwrap().active;
        assert_eq!(active, if old { 1 } else { 2 }, "{step:?}");
        // What still runs goes on with the version the manifest names.
        if m.is_open(&id()) {
            m.to_front(&id()).unwrap();
            clock.settle(&mut m);
            let n = count(&m, &id());
            clock.tap(&mut m, "Add");
            assert_eq!(count(&m, &id()) - n, i64::from(active), "{step:?}");
        }
        let _ = m.take_back(&id());
        drop(m);
        check(&mut files, &[Some(1), Some(2)], &format!("update {step:?}"));
    }
}

#[test]
fn a_hundred_replacements_keep_the_states_and_the_files_bounded() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    let mut total = 0;
    for n in 0..100u32 {
        let step = 1 + n % 3;
        m.update(&id, &counter(step, ""), Origin::Model, "", ALL)
            .unwrap();
        clock.settle(&mut m);
        clock.tap(&mut m, "Add");
        total += i64::from(step);
        assert_eq!(count(&m, &id), total);
    }
    assert!(m.manifest(&id).unwrap().versions.len() <= 6);
    drop(m);
    assert!(files.list("apps/counter").unwrap().len() <= 12);
}

#[test]
fn a_read_only_or_full_medium_changes_nothing() {
    let mut files = used();
    files.set_read_only(true);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m
        .update(&id(), &counter(2, ""), Origin::Model, "", ALL)
        .is_err());
    m.open(&id()).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id()), 20);
    drop(m);
    files.set_read_only(false);
    files.set_capacity(Some(16));
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(matches!(
        m.update(&id(), &counter(2, ""), Origin::Model, "", ALL),
        Err(Error::Full(_))
    ));
    assert_eq!(m.manifest(&id()).unwrap().active, 1);
}

fn fragile() -> AppId {
    AppId::new("fragile").unwrap()
}

#[test]
fn a_trap_keeps_the_states_and_is_counted() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, FRAGILE);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    clock.tap(&mut m, "Break");
    assert!(m.fault().unwrap().contains("DivideByZero"));
    assert_eq!(m.state(&id, "n"), Some(&Value::Int(1)));
    assert_eq!(m.manifest(&id).unwrap().failures, 1);
    clock.tap(&mut m, "Add");
    assert_eq!(m.state(&id, "n"), Some(&Value::Int(2)));
}

#[test]
fn a_new_version_that_fails_is_taken_back_with_its_states_of_before() {
    let mut files = used();
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.open(&id()).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    let bad = counter(2, "").replace(
        "button(\"Add\", add)",
        "button(\"Add\", add)\n    button(\"Boom\", boom)",
    ) + "\non boom():\n    count = 1 / 0\n";
    m.update(&id(), &bad, Origin::Model, "", ALL).unwrap();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    assert_eq!(count(&m, &id()), 22);
    for _ in 0..MAX_FAILURES {
        clock.tap(&mut m, "Boom");
    }
    let manifest = m.manifest(&id()).unwrap();
    assert_eq!((manifest.active, manifest.probation), (1, false));
    assert!(m.trouble(&id()).unwrap().contains("taken back"));
    clock.settle(&mut m);
    assert_eq!(count(&m, &id()), 20);
}

/// Starts over and over, as after crashes. Returns how often the app ran.
fn restarts(source: &str, taps: &[&str]) -> usize {
    let mut files = MemStore::default();
    let id = install(&mut Manager::start(&mut files, config()).unwrap(), source);
    let mut ran = 0;
    for _ in 0..20 {
        let mut m = Manager::start(&mut files, config()).unwrap();
        // Nothing is started by the manager itself.
        assert!(m.front().is_none() && !m.is_open(&id));
        match m.open(&id) {
            Ok(()) => ran += 1,
            Err(Error::Quarantined(why)) => {
                assert!(!why.is_empty());
                continue;
            }
            Err(other) => panic!("{other}"),
        }
        let mut clock = Clock::default();
        clock.settle(&mut m);
        for tap in taps {
            m.tap(tap);
            clock.settle(&mut m);
        }
    }
    let m = Manager::start(&mut files, config()).unwrap();
    assert!(m.manifest(&id).unwrap().quarantined);
    ran
}

#[test]
fn an_app_that_traps_in_init_view_or_tick_cannot_loop() {
    // Passes the check, whose clock starts at zero; fails on the device's.
    let init = "app \"Fragile\"\nuses time\nstate n = 1 / (1 - floor(min(now() / 100, 1)))\nview:\n    text(str(n))\n";
    let view =
        "app \"Fragile\"\nuses time\nview:\n    text(str(1 / (1 - floor(min(now() / 100, 1)))))\n";
    let tick = "app \"Fragile\"\nuses time\nstate n = 0\nview:\n    text(str(n))\non tick():\n    n = 1 / (1 - floor(min(now() / 100, 1)))\n";
    for source in [init, view, tick] {
        let mut files = MemStore::default();
        let id = install(&mut Manager::start(&mut files, config()).unwrap(), source);
        let mut ran = 0;
        for _ in 0..20 {
            let mut m = Manager::start(&mut files, config()).unwrap();
            if m.open(&id).is_err() {
                continue;
            }
            ran += 1;
            for n in 0..10 {
                m.turn(n * 100_000_000, 1 << 20, &mut Late);
            }
        }
        assert!(
            ran <= usize::from(MAX_FAILURES),
            "{source}: ran {ran} times"
        );
        let m = Manager::start(&mut files, config()).unwrap();
        assert!(m.manifest(&id).unwrap().quarantined, "{source}");
    }
}

/// The device's clock is long past the test's.
struct Late;

impl applang::vm::Host for Late {
    fn call(&mut self, _: applang::builtins::HostCall, _: &[Value]) -> Result<Value, String> {
        Ok(Value::Int(1000))
    }
}

#[test]
fn restarts_before_a_version_proves_itself_count_against_it() {
    assert!(restarts(PLAIN.replace("Plain", "Fragile").as_str(), &[]) <= 3);
}

#[test]
fn a_quarantined_app_starts_only_when_asked_and_can_recover() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, FRAGILE);
    assert_eq!(id, fragile());
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..MAX_FAILURES {
        clock.tap(&mut m, "Break");
    }
    assert!(m.manifest(&id).unwrap().quarantined);
    m.close(&id);
    assert!(matches!(m.open(&id), Err(Error::Quarantined(_))));
    m.open_anyway(&id).unwrap();
    clock.settle(&mut m);
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    let manifest = m.manifest(&id).unwrap();
    assert!(!manifest.quarantined && manifest.good == Some(1));
}

#[test]
fn start_takes_back_a_version_found_on_probation_too_often() {
    let mut files = used();
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        m.open(&id()).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        m.update(&id(), &counter(2, ""), Origin::Model, "", ALL)
            .unwrap();
    }
    for _ in 0..MAX_FAILURES {
        Manager::start(&mut files, Config::default()).unwrap();
    }
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(m.manifest(&id()).unwrap().active, 1);
    m.open(&id()).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id()), 20);
}

#[test]
fn a_failure_when_probation_begins_or_ends_is_harmless() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.set_faults(Box::new(At(Activation::Probation)));
    assert!(matches!(m.open(&id), Err(Error::Injected(_))));
    assert!(!m.is_open(&id) && !m.manifest(&id).unwrap().probation);
    m.set_faults(Box::new(At(Activation::Committed)));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..25 {
        clock.tap(&mut m, "Add");
    }
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.good, manifest.probation), (None, true));
    assert_eq!(count(&m, &id), 25);
}

#[test]
fn a_read_only_medium_that_needs_repair_still_starts() {
    let mut files = used();
    files.write_atomic("apps/counter/v9.g0", b"left").unwrap();
    files.set_read_only(true);
    let mut m = Manager::start(&mut files, config()).unwrap();
    assert!(m.repairs().iter().any(|r| r.contains("could not")));
    m.open(&id()).unwrap();
    Clock::default().settle(&mut m);
    assert_eq!(count(&m, &id()), 20);
}

#[test]
fn quotas_beyond_the_format_are_brought_down() {
    let mut files = MemStore::default();
    let mut config = config();
    config.quotas.max_versions = 1000;
    let mut m = Manager::start(&mut files, config).unwrap();
    let id = install(&mut m, &counter(1, ""));
    for _ in 0..10 {
        m.update(&id, &counter(1, ""), Origin::Model, "", ALL)
            .unwrap();
    }
    drop(m);
    let m = Manager::start(&mut files, config).unwrap();
    assert!(m.repairs().is_empty(), "{:?}", m.repairs());
    assert_eq!(m.manifest(&id).unwrap().versions, [6, 7, 8, 9, 10, 11]);
}

fn check_test(name: &str) -> TrustedTest {
    TrustedTest::parse(name, "tap Add\nexpect no-trap\nenter count 3\ntick 2").unwrap()
}

/// Versions 1 to 3, each proven, in a store that keeps three and has room for
/// no fourth unless the oldest goes first.
fn crowded() -> (MemStore, Config) {
    let mut files = used();
    let mut config = config();
    config.quotas.max_versions = 3;
    {
        let mut m = Manager::start(&mut files, config).unwrap();
        m.open(&id()).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        for step in [2, 3] {
            m.update(&id(), &counter(step, ""), Origin::Model, "", ALL)
                .unwrap();
            clock.settle(&mut m);
            for _ in 0..20 {
                clock.tap(&mut m, "Add");
            }
            assert_eq!(m.manifest(&id()).unwrap().good, Some(step));
        }
        m.close(&id());
    }
    let used = AppStore::new(&mut files).usage().unwrap();
    config.quotas.total_bytes = used + 300;
    assert!(files.size("apps/counter/v1.g0").unwrap() > 300);
    (files, config)
}

/// The running version and the one to go back to are whole.
fn whole(files: &mut dyn FileStore, config: Config, why: &str) {
    let mut m = Manager::start(files, config).unwrap();
    let active = m.manifest(&id()).unwrap().active;
    let back = m.previous(&id()).unwrap_or_else(|| panic!("{why}"));
    assert!(active >= 3 && back >= 2, "{why}: {active} {back}");
    for n in [active, back] {
        m.version(&id(), n).unwrap_or_else(|e| panic!("{why}: {e}"));
    }
}

#[test]
fn an_update_that_fits_only_after_pruning_succeeds_at_every_cut() {
    let (files, config) = crowded();
    let update = |m: &mut Manager<'_>| m.update(&id(), &counter(4, ""), Origin::Model, "", ALL);
    let mut ok = files.clone();
    let mut m = Manager::start(&mut ok, config).unwrap();
    update(&mut m).unwrap();
    assert_eq!(m.manifest(&id()).unwrap().versions, [2, 3, 4]);
    drop(m);
    whole(&mut ok, config, "uncut");

    for outcome in [CrashOutcome::Old, CrashOutcome::New] {
        for nth in 1.. {
            let mut cut = files.clone();
            cut.crash_at(nth, outcome);
            if let Ok(mut m) = Manager::start(&mut cut, config) {
                let _ = update(&mut m);
            }
            let done = cut.mutations() < nth;
            cut.reboot();
            whole(&mut cut, config, &format!("cut {nth} {outcome:?}"));
            check(&mut cut, &[Some(3), Some(4)], "kept prune");
            if done {
                break;
            }
        }
    }
}

#[test]
fn an_update_that_cannot_fit_drops_no_version() {
    let (mut files, mut config) = crowded();
    config.quotas.total_bytes = AppStore::new(&mut files).usage().unwrap() - 2000;
    let mut m = Manager::start(&mut files, config).unwrap();
    let result = m.update(&id(), &counter(4, ""), Origin::Model, "", ALL);
    assert!(matches!(result, Err(Error::Full(_))));
    assert_eq!(m.manifest(&id()).unwrap().versions, [1, 2, 3]);
}

/// Saved trusted tests are exactly `before` or `after`, and readable.
fn trusted_is(files: &mut dyn FileStore, before: &[TrustedTest], after: &[TrustedTest], why: &str) {
    let m = Manager::start(files, config()).unwrap();
    assert!(m.unverified(&id()).is_none(), "{why}");
    let held = m.trusted_of(&id());
    assert!(held == before || held == after, "{why}: {held:?}");
}

fn with_trusted() -> MemStore {
    let mut files = replaced();
    Manager::start(&mut files, config())
        .unwrap()
        .save_trusted(&id(), vec![check_test("one")])
        .unwrap();
    files
}

#[test]
fn a_cut_while_trusted_tests_are_set_leaves_the_old_or_the_new() {
    let (one, two) = ([check_test("one")], [check_test("two")]);
    for (from, before) in [(replaced(), &[][..]), (with_trusted(), &one[..])] {
        for outcome in [CrashOutcome::Old, CrashOutcome::New] {
            for nth in 1.. {
                let mut files = from.clone();
                files.crash_at(nth, outcome);
                let mut saved = false;
                if let Ok(mut m) = Manager::start(&mut files, config()) {
                    saved = m.save_trusted(&id(), two.to_vec()).is_ok();
                }
                let done = files.mutations() < nth;
                files.reboot();
                let why = format!("cut {nth} {outcome:?}");
                // A first save cut short leaves a half that is not trusted.
                let half = {
                    let m = Manager::start(&mut files, config()).unwrap();
                    m.unverified(&id()).is_some()
                };
                assert!(!half, "{why}");
                trusted_is(&mut files, before, &two, &why);
                if saved {
                    trusted_is(&mut files, &two, &two, &why);
                }
                if done {
                    break;
                }
            }
        }
    }
}

#[test]
fn a_cut_while_all_states_are_saved() {
    cut_everywhere("kept save all", &used(), &[Some(1)], |m| {
        if m.open(&id()).is_ok() {
            let mut clock = Clock::default();
            clock.settle(m);
            // No turn follows, so only `save_all` writes these.
            m.tap("Add");
            m.turn(clock.0 + 1, 1 << 20, &mut Quiet);
            m.save_all();
        }
    });
}

type Act = fn(&mut Manager<'_>);

#[test]
fn a_torn_write_in_any_operation_leaves_one_whole_version() {
    let cases: [(&str, MemStore, &[Option<u32>], Act); 7] = [
        ("install", MemStore::default(), &[None, Some(1)], |m| {
            let _ = m.install(&counter(1, ""), Origin::Fixture, "", ALL);
        }),
        ("update", used(), &[Some(1), Some(2)], |m| {
            let _ = m.update(&id(), &counter(2, ""), Origin::Model, "", ALL);
        }),
        ("take back", replaced(), &[Some(1), Some(2)], |m| {
            let _ = m.take_back(&id());
        }),
        ("activate", replaced(), &[Some(1), Some(2)], |m| {
            let _ = m.activate(&id(), 1);
        }),
        ("trusted", with_trusted(), &[Some(2)], |m| {
            let _ = m.save_trusted(&id(), vec![check_test("two")]);
        }),
        ("remove", with_trusted(), &[None, Some(2)], |m| {
            let _ = m.remove(&id());
        }),
        ("save all", used(), &[Some(1)], |m| {
            if m.open(&id()).is_ok() {
                Clock::default().settle(m);
                m.tap("Add");
                Clock(1 << 40).settle(m);
                m.save_all();
            }
        }),
    ];
    for (name, from, expect, act) in cases {
        for nth in 1.. {
            let mut torn = Torn {
                inner: from.clone(),
                left: nth,
            };
            if let Ok(mut m) = Manager::start(&mut torn, config()) {
                act(&mut m);
            }
            let done = torn.left > 0;
            check(&mut torn.inner, expect, &format!("{name} torn at {nth}"));
            if done {
                assert!(nth > 1, "{name} wrote nothing");
                break;
            }
        }
    }
}

fn every_file(files: &mut MemStore) -> Vec<String> {
    let mut out = Vec::new();
    for dir in ["apps/counter", "trusted", "health"] {
        for entry in files.list(dir).unwrap() {
            out.push(format!("{dir}/{}", entry.name));
        }
    }
    out
}

#[test]
fn one_flipped_bit_in_any_file_offers_nothing_damaged() {
    let mut files = with_trusted();
    let tests = [check_test("one")];
    let paths = every_file(&mut files);
    assert!(paths.len() >= 8, "{paths:?}");
    for path in paths {
        let data = files.read_all(&path).unwrap();
        for at in 0..data.len() {
            let mut bad = files.clone();
            let mut flipped = data.clone();
            flipped[at] ^= 1 << (at % 8);
            bad.write_atomic(&path, &flipped).unwrap();
            let why = format!("{path} at {at}");
            let mut m = Manager::start(&mut bad, config()).unwrap();
            assert!(m.damaged().is_empty(), "{why}");
            let active = m.manifest(&id()).unwrap().active;
            assert_eq!(active, if path.ends_with("v2.g0") { 1 } else { 2 }, "{why}");
            assert_eq!(m.trusted_of(&id()), tests, "{why}");
            assert!(m.unverified(&id()).is_none(), "{why}");
            m.open(&id()).unwrap_or_else(|e| panic!("{why}: {e}"));
            let mut clock = Clock::default();
            clock.settle(&mut m);
            let before = count(&m, &id());
            assert!(before == 20 || before == 0, "{why}: {before}");
            clock.tap(&mut m, "Add");
            assert_eq!(count(&m, &id()) - before, i64::from(active), "{why}");
        }
    }
}
