//! A store that fails or loses power at every write of every operation, and
//! new versions that fail while on probation.

mod common;

use app_host::evolve::{reconcile, Decision, Evolution, Policy, Records, Script, Stage, Standing};
use app_host::experience::{Entry, Experience};
use app_host::manager::{Config, Manager, Notice};
use app_host::model::{AppId, Origin, MAX_FAILURES};
use app_host::score::Objective;
use app_host::store::AppStore;
use app_host::trial::TrustedTest;
use applang::parser::parse;
use applang::print::print;
use applang::vm::Limits;
use applang::Value;
use common::*;
use persist::testing::MemStore;
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};

const SLOW: &str = include_str!("apps/slow.tap");
/// What one tap of either form of the slow app adds.
const SLOW_STEP: i64 = 995_000;

// ---- the store that fails ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Power is lost at the n-th change, before or after it reaches storage.
    Cut { applied: bool },
    /// The n-th change alone reports an error, having happened or not.
    Once { applied: bool },
    /// Every change from the n-th on fails; reads go on.
    ReadOnlyAfter,
    /// The n-th change finds the medium full.
    Full,
}

const MODES: [Mode; 6] = [
    Mode::Cut { applied: false },
    Mode::Cut { applied: true },
    Mode::Once { applied: false },
    Mode::Once { applied: true },
    Mode::ReadOnlyAfter,
    Mode::Full,
];

/// Counts the changes (writes, removals, directories made) and fails one.
struct Failing {
    inner: MemStore,
    nth: usize,
    mode: Mode,
    changes: usize,
}

impl Failing {
    fn new(inner: MemStore, nth: usize, mode: Mode) -> Self {
        Self {
            inner,
            nth,
            mode,
            changes: 0,
        }
    }

    fn dead(&self) -> bool {
        matches!(self.mode, Mode::Cut { .. }) && self.changes >= self.nth
    }

    fn up(&self) -> Result<(), StorageError> {
        if self.dead() {
            Err(StorageError::Device("power is off"))
        } else {
            Ok(())
        }
    }

    fn change(
        &mut self,
        apply: impl FnOnce(&mut MemStore) -> Result<(), StorageError>,
    ) -> Result<(), StorageError> {
        self.up()?;
        self.changes += 1;
        let error = Err(StorageError::Device("a failure on purpose"));
        match self.mode {
            _ if self.changes < self.nth => apply(&mut self.inner),
            Mode::ReadOnlyAfter => error,
            _ if self.changes > self.nth => apply(&mut self.inner),
            Mode::Cut { applied } | Mode::Once { applied } => {
                if applied {
                    apply(&mut self.inner)?;
                }
                error
            }
            Mode::Full => Err(StorageError::QuotaExceeded),
        }
    }
}

impl FileStore for Failing {
    fn info(&mut self) -> StoreInfo {
        self.inner.info()
    }
    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        self.up()?;
        self.inner.list(dir)
    }
    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        self.up()?;
        self.inner.size(path)
    }
    fn read_at(&mut self, path: &str, at: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        self.up()?;
        self.inner.read_at(path, at, buf)
    }
    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        self.change(|s| s.write_atomic(path, data))
    }
    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        self.up()?;
        // Removing what is not there changes nothing.
        self.inner.size(path)?;
        self.change(|s| s.remove(path))
    }
    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        self.change(|s| s.create_dir_all(dir))
    }
}

// ---- what must hold afterwards ----

/// What the one app may be after an interruption.
struct Expect {
    id: &'static str,
    /// The active version may be one of these; `None`: no app at all.
    active: &'static [Option<u32>],
    /// The source of version n is the (n-1)-th, in its printed form.
    sources: Vec<String>,
    /// The state that counts, how much one tap of version n adds, and the
    /// least it may hold.
    state: &'static str,
    steps: Vec<i64>,
    least: i64,
    /// Whether the trusted tests must still be there when there is no app.
    trusted_outlives: bool,
    /// Version 2 fails at "Add" once the count passes 20.
    bad_second: bool,
}

fn canonical(source: &str) -> String {
    let parsed = parse(source);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    print(&parsed.app)
}

fn counters(active: &'static [Option<u32>], least: i64) -> Expect {
    Expect {
        id: "counter",
        active,
        sources: vec![counter(1, ""), counter(2, "")],
        state: "count",
        steps: vec![1, 2],
        least,
        trusted_outlives: false,
        bad_second: false,
    }
}

fn trusted() -> TrustedTest {
    TrustedTest::parse("has add", "tap Add\nexpect button Add\nexpect no-trap").unwrap()
}

fn number(m: &Manager<'_>, id: &AppId, state: &str) -> i64 {
    match m.state(id, state) {
        Some(Value::Int(n)) => *n,
        other => panic!("{state} is {other:?}"),
    }
}

fn records_hold(m: &mut Manager<'_>, why: &str) {
    let (all, bad) = Records::new(m.files()).list().unwrap();
    assert!(bad.is_empty(), "{why}: {bad:?}");
    for r in all {
        if r.decision == Decision::Promoted {
            assert!(r.measured.is_some(), "{why}: promoted unmeasured");
            let t = r.evidence.tested;
            assert!(t.all_passed() && t.trusted_passed == 1, "{why}: {t:?}");
            assert!(r.candidate.is_some(), "{why}");
        } else {
            assert_eq!(r.candidate, None, "{why}: {:?} made a version", r.decision);
        }
    }
    assert_eq!(Experience::load(m.files()).1, None, "{why}");
}

/// Recovers on a store that works again and holds the app to `expect`.
fn recovered(mut files: MemStore, expect: &Expect, why: &str) {
    let id = AppId::new(expect.id).unwrap();
    let mut m = Manager::start(&mut files, config()).unwrap_or_else(|e| panic!("{why}: {e}"));
    assert!(m.damaged().is_empty(), "{why}: {:?}", m.damaged());
    assert!(m.unverified(&id).is_none(), "{why}");
    let manifest = m.manifest(&id).ok().cloned();
    let active = manifest.as_ref().map(|m| m.active);
    assert!(expect.active.contains(&active), "{why}: active {active:?}");
    records_hold(&mut m, why);
    let Some(manifest) = manifest else {
        assert!(m.list().is_empty(), "{why}");
        let left = m.files().list(&format!("apps/{}", id.as_str()));
        assert!(left.map_or(true, |l| l.is_empty()), "{why}: files stay");
        let held = m.trusted_of(&id);
        if expect.trusted_outlives {
            assert_eq!(held, [trusted()], "{why}");
        } else {
            assert!(held.is_empty(), "{why}: tests of a removed app");
        }
        // The same name can be installed again, as itself.
        let again = m.install(&expect.sources[0], Origin::Fixture, "", ALL);
        assert_eq!(again.unwrap().id, id, "{why}");
        return;
    };
    assert_eq!(m.trusted_of(&id), [trusted()], "{why}");
    let active = manifest.active;
    assert!(manifest.versions.contains(&active), "{why}");
    assert!(
        manifest.good.is_none_or(|g| manifest.versions.contains(&g)),
        "{why}"
    );
    assert!(!manifest.quarantined, "{why}");
    for &n in &manifest.versions {
        let v = m
            .version(&id, n)
            .unwrap_or_else(|e| panic!("{why}: v{n}: {e}"));
        assert!(n < manifest.next, "{why}");
        let t = v.tested;
        assert!(t.all_passed() && t.trusted_passed == 1, "{why}: v{n} {t:?}");
        let want = &expect.sources[n as usize - 1];
        assert_eq!(canonical(&v.source), canonical(want), "{why}: v{n}");
    }

    m.open(&id).unwrap_or_else(|e| panic!("{why}: {e}"));
    let mut clock = Clock::default();
    let notices = clock.settle(&mut m);
    assert!(m.fault().is_none(), "{why}: {:?} {notices:?}", m.fault());
    let before = number(&m, &id, expect.state);
    assert!(before >= expect.least, "{why}: {before}");
    if expect.bad_second && active == 2 && before > 20 {
        // Still the bad one: use must end with the one before.
        for _ in 0..MAX_FAILURES {
            if m.manifest(&id).unwrap().active == 2 {
                clock.tap(&mut m, "Add");
            }
        }
        assert_eq!(m.manifest(&id).unwrap().active, 1, "{why}");
        clock.settle(&mut m);
        assert_eq!(number(&m, &id, expect.state), 20, "{why}");
        return;
    }
    clock.tap(&mut m, "Add");
    assert!(m.fault().is_none(), "{why}: {:?}", m.fault());
    assert_eq!(
        number(&m, &id, expect.state) - before,
        expect.steps[active as usize - 1],
        "{why}: not version {active}'s code"
    );
    m.close(&id);
    // It still takes a change.
    let source = m.version(&id, active).unwrap().source;
    m.update(&id, &source, Origin::User, "", ALL)
        .unwrap_or_else(|e| panic!("{why}: a change after recovery: {e}"));
    drop(m);
    let again = Manager::start(&mut files, config()).unwrap();
    assert!(again.repairs().is_empty(), "{why}: {:?}", again.repairs());
}

/// Runs `act` on copies of `from`, failing each change in turn, in every way.
fn everywhere(name: &str, from: &MemStore, expect: &Expect, act: impl Fn(&mut Manager<'_>)) {
    in_modes(&MODES, name, from, expect, act);
}

fn in_modes(
    modes: &[Mode],
    name: &str,
    from: &MemStore,
    expect: &Expect,
    act: impl Fn(&mut Manager<'_>),
) {
    for &mode in modes {
        let mut failed = 0;
        for nth in 1.. {
            let mut files = Failing::new(from.clone(), nth, mode);
            if let Ok(mut m) = Manager::start(&mut files, config()) {
                act(&mut m);
            }
            let reached = files.changes >= nth;
            recovered(files.inner, expect, &format!("{name}, {mode:?} at {nth}"));
            if !reached {
                break;
            }
            failed += 1;
        }
        assert!(failed > 0, "{name}: {mode:?} never failed anything");
        println!("{name}, {mode:?}: {failed} changes failed one at a time");
    }
}

// ---- where the operations start ----

/// The trusted tests saved, no app yet.
fn empty() -> MemStore {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.save_trusted(&AppId::new("counter").unwrap(), vec![trusted()])
        .unwrap();
    files
}

/// `source` installed with trusted tests, tapped `taps` times and closed.
/// From 20 taps on version 1 is proven.
fn used(source: &str, taps: u32) -> MemStore {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, source);
    // Saved after the install, and held against every later version.
    m.save_trusted(&id, vec![trusted()]).unwrap();
    // Version 1 is tried again, so that it records the tests too.
    m.remove(&id).unwrap();
    m.save_trusted(&id, vec![trusted()]).unwrap();
    install(&mut m, source);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    for _ in 0..taps {
        clock.tap(&mut m, "Add");
    }
    assert_eq!(m.manifest(&id).unwrap().good, (taps >= 20).then_some(1));
    m.close(&id);
    files
}

fn counter_id() -> AppId {
    AppId::new("counter").unwrap()
}

/// Version 1 proven with a count of 20, version 2 not yet started.
fn replaced(second: &str) -> MemStore {
    let mut files = used(&counter(1, ""), 20);
    let mut m = Manager::start(&mut files, config()).unwrap();
    m.update(&counter_id(), second, Origin::Model, "", ALL)
        .unwrap();
    files
}

fn running(m: &mut Manager<'_>, id: &AppId) -> Option<Clock> {
    m.open(id).ok()?;
    let mut clock = Clock::default();
    clock.settle(m);
    Some(clock)
}

fn press(m: &mut Manager<'_>, clock: &mut Clock, label: &str, times: u32) {
    for _ in 0..times {
        // A store that fails may have left nothing to press.
        if m.tap(label) {
            clock.settle(m);
        }
    }
}

// ---- every change of every operation ----

#[test]
fn a_first_install() {
    let mut expect = counters(&[None, Some(1)], 0);
    expect.trusted_outlives = true;
    everywhere("install", &empty(), &expect, |m| {
        let _ = m.install(&counter(1, ""), Origin::Fixture, "", ALL);
    });
}

#[test]
fn an_update_of_a_running_app() {
    let expect = counters(&[Some(1), Some(2)], 20);
    everywhere("update", &used(&counter(1, ""), 20), &expect, |m| {
        if let Some(mut clock) = running(m, &counter_id()) {
            let _ = m.update(&counter_id(), &counter(2, ""), Origin::Model, "", ALL);
            clock.settle(m);
            press(m, &mut clock, "Add", 1);
        }
    });
}

#[test]
fn the_commit_that_ends_probation() {
    let expect = counters(&[Some(2)], 20);
    everywhere("commit", &replaced(&counter(2, "")), &expect, |m| {
        if let Some(mut clock) = running(m, &counter_id()) {
            press(m, &mut clock, "Add", 21);
        }
    });
}

#[test]
fn a_take_back_by_the_user() {
    let expect = counters(&[Some(1), Some(2)], 20);
    everywhere("take back", &replaced(&counter(2, "")), &expect, |m| {
        if let Some(mut clock) = running(m, &counter_id()) {
            let _ = m.take_back(&counter_id());
            clock.settle(m);
            press(m, &mut clock, "Add", 1);
        }
    });
}

/// Version 2 of the counter, which fails at "Add" once the count passes 20.
fn failing(body: &str) -> String {
    counter(2, "").replace(
        "on add():\n",
        &format!("on add():\n    if count > 20:\n{body}"),
    )
}

/// Uses a version 2 that fails until the manager gives up on it.
fn automatic_take_back(modes: &[Mode]) {
    let bad = failing("        count = 1 / 0\n");
    let mut expect = counters(&[Some(1), Some(2)], 20);
    expect.sources[1] = bad.clone();
    expect.bad_second = true;
    in_modes(
        modes,
        "automatic take back",
        &replaced(&bad),
        &expect,
        |m| {
            if let Some(mut clock) = running(m, &counter_id()) {
                press(m, &mut clock, "Add", 1 + u32::from(MAX_FAILURES));
            }
        },
    );
}

#[test]
fn a_take_back_by_the_manager_with_the_power_cut() {
    automatic_take_back(&[
        Mode::Cut { applied: false },
        Mode::Cut { applied: true },
        Mode::ReadOnlyAfter,
    ]);
}

fn fast() -> String {
    SLOW.replace(
        "    for i in range(50):\n        total += weight()",
        "    w = weight()\n    for i in range(50):\n        total += w",
    )
}

fn slow_id() -> AppId {
    AppId::new("slow").unwrap()
}

fn evolving(name: &str, policy: Policy) {
    let wrong = SLOW.replace("total += weight()", "total += 1");
    let expect = Expect {
        id: "slow",
        active: &[Some(1), Some(2)],
        sources: vec![SLOW.to_string(), fast()],
        state: "total",
        steps: vec![SLOW_STEP, SLOW_STEP],
        least: 20 * SLOW_STEP,
        trusted_outlives: false,
        bad_second: false,
    };
    everywhere(name, &used(SLOW, 20), &expect, |m| {
        let mut e = Evolution::new(slow_id(), Objective::Instructions, policy);
        assert!(e.start(true));
        // The first is wrong and must never become a version.
        let mut p = Script::of([wrong.clone(), fast()]);
        for turn in 0..60 {
            if e.step(m, &mut p, turn).stage == Stage::Waiting {
                e.approve();
            }
        }
        assert_eq!(e.progress().stage, Stage::Finished, "{:?}", e.progress());
    });
}

#[test]
fn a_promotion_by_evolution() {
    evolving("auto promotion", Policy::AutoPromote);
}

#[test]
fn a_promotion_the_user_approves() {
    evolving("approved promotion", Policy::Suggest);
}

#[test]
fn a_removal() {
    let expect = counters(&[None, Some(2)], 20);
    everywhere("remove", &replaced(&counter(2, "")), &expect, |m| {
        if running(m, &counter_id()).is_some() {
            let _ = m.remove(&counter_id());
        }
    });
}

fn memory(change: &str) -> Entry {
    Entry {
        app: String::from("counter"),
        change: String::from(change),
        result: String::from("measured"),
        ..Entry::default()
    }
}

#[test]
fn the_saving_of_experience() {
    for held in [0, 1, 2] {
        let mut from = used(&counter(1, ""), 20);
        for n in 0..held {
            let (mut experience, _) = Experience::load(&mut from);
            experience.record(memory(&format!("old {n}")));
            experience.save(&mut from).unwrap();
        }
        for mode in MODES {
            for nth in 1.. {
                let mut files = Failing::new(from.clone(), nth, mode);
                let (mut experience, _) = Experience::load(&mut files);
                experience.record(memory("new"));
                let saved = experience.save(&mut files).is_ok();
                let why = format!("{held} held, {mode:?} at {nth}");
                let mut after = files.inner.clone();
                let (read, wrong) = Experience::load(&mut after);
                assert_eq!(wrong, None, "{why}");
                let changes: Vec<&str> = read.entries().iter().map(|e| &*e.change).collect();
                let old: Vec<String> = (0..held).map(|n| format!("old {n}")).collect();
                let mut new = old.clone();
                new.push(String::from("new"));
                assert!(changes == old || changes == new, "{why}: {changes:?}");
                assert!(!saved || changes == new, "{why}: reported saved");
                recovered(files.inner, &counters(&[Some(1)], 20), &why);
                if files.changes < nth {
                    break;
                }
            }
        }
    }
}

// ---- new versions that fail while on probation ----

fn small() -> Config {
    Config {
        limits: Limits {
            memory: 64 << 10,
            ..Limits::default()
        },
        ..Config::default()
    }
}

/// Puts `bad` over the proven counter, uses it until the manager gives up on
/// it, and checks that version 1 is back with its count, also after a restart.
fn taken_back(bad: &str, fault: &str) {
    let mut files = used(&counter(1, ""), 20);
    let id = counter_id();
    {
        let mut m = Manager::start(&mut files, small()).unwrap();
        let mut clock = running(&mut m, &id).unwrap();
        m.update(&id, bad, Origin::Model, "", ALL).unwrap();
        clock.settle(&mut m);
        assert!(m.manifest(&id).unwrap().probation);
        let mut notices = Vec::new();
        let mut faults = Vec::new();
        for _ in 0..8 {
            if m.manifest(&id).unwrap().active == 1 {
                break;
            }
            notices.extend(clock.tap(&mut m, "Add"));
            faults.extend(m.fault().map(String::from));
        }
        assert!(faults.iter().any(|f| f.contains(fault)), "{faults:?}");
        let trapped = notices
            .iter()
            .filter(|n| matches!(n, Notice::Trapped { .. }))
            .count();
        assert_eq!(trapped, usize::from(MAX_FAILURES), "{notices:?}");
        assert!(
            notices
                .iter()
                .any(|n| matches!(n, Notice::TakenBack { version: 1, .. })),
            "{notices:?}"
        );
        let manifest = m.manifest(&id).unwrap();
        assert_eq!((manifest.active, manifest.good), (1, Some(1)));
        assert!(!manifest.probation && !manifest.quarantined);
        assert!(m.trouble(&id).unwrap().contains("taken back"));
        clock.settle(&mut m);
        assert_eq!(count(&m, &id), 20, "the state of before is back");
        clock.tap(&mut m, "Add");
        assert_eq!(count(&m, &id), 21);
        m.close(&id);
    }
    let mut m = Manager::start(&mut files, small()).unwrap();
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    let health = m.details(&id, 2).unwrap().health.unwrap();
    assert!(health.taken_back && !health.proven, "{health:?}");
    assert_eq!(health.failures, u32::from(MAX_FAILURES));
    running(&mut m, &id).unwrap();
    assert_eq!(count(&m, &id), 21);
}

#[test]
fn a_version_that_traps_is_taken_back() {
    taken_back(&failing("        count = 1 / 0\n"), "DivideByZero");
}

#[test]
fn a_version_that_never_ends_is_taken_back() {
    let bad = failing("        while true:\n            pass\n");
    taken_back(&bad, "OutOfFuel");
}

#[test]
fn a_version_that_outgrows_its_memory_is_taken_back() {
    let block = "0123456789".repeat(100);
    let bad = failing(&format!(
        "        big = []\n        while true:\n            big = append(big, \"{block}\" + str(len(big)))\n"
    ));
    taken_back(&bad, "OutOfMemory");
}

#[test]
fn a_version_whose_view_fails_is_taken_back() {
    let bad = counter(2, "").replace(
        "    text(str(count))\n",
        "    text(str(count))\n    if count > 20:\n        text(str(1 / 0))\n",
    );
    taken_back(&bad, "DivideByZero");
}

#[test]
fn a_migration_that_spoils_the_state_is_taken_back() {
    // It passes the tests and the health check, and fails at the first use.
    let bad = counter(2, "\nfn migrate(old):\n    return {\"count\": \"many\"}\n");
    taken_back(&bad, "Type");
}

#[test]
fn a_migration_that_fails_changes_nothing() {
    let mut files = used(&counter(1, ""), 20);
    let id = counter_id();
    {
        let mut m = Manager::start(&mut files, config()).unwrap();
        let mut clock = running(&mut m, &id).unwrap();
        let bad = counter(2, "\nfn migrate(old):\n    return {\"count\": 1 / 0}\n");
        assert!(m.update(&id, &bad, Origin::Model, "", ALL).is_err());
        clock.settle(&mut m);
        assert_eq!(count(&m, &id), 20);
        m.close(&id);
    }
    let mut m = Manager::start(&mut files, config()).unwrap();
    let manifest = m.manifest(&id).unwrap();
    assert_eq!((manifest.active, manifest.versions.len()), (1, 1));
    running(&mut m, &id).unwrap();
    assert_eq!(count(&m, &id), 20);
}

#[test]
fn an_evolved_version_that_failed_is_not_promoted_again() {
    // Better by the measure and right in every test, and wrong after more use
    // than the tests and the workload make.
    let limit = 21 * SLOW_STEP;
    let bad = fast().replace(
        "    w = weight()\n",
        &format!("    if total > {limit}:\n        total = 1 / 0\n    w = weight()\n"),
    );
    let mut files = used(SLOW, 20);
    let id = slow_id();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let session = |m: &mut Manager<'_>| {
        let mut e = Evolution::new(id.clone(), Objective::Instructions, Policy::AutoPromote);
        assert!(e.start(true));
        let mut p = Script::of([bad.clone()]);
        for turn in 0..40 {
            e.step(m, &mut p, turn);
        }
        assert_eq!(e.progress().stage, Stage::Finished);
        e.progress().clone()
    };
    assert_eq!(session(&mut m).promoted, 1);
    let mut clock = running(&mut m, &id).unwrap();
    // Two taps work, the next three trap.
    press(&mut m, &mut clock, "Add", 2 + u32::from(MAX_FAILURES));
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    assert_eq!(number(&m, &id, "total"), 20 * SLOW_STEP);
    reconcile(&mut m, "", "").unwrap();
    let (all, _) = Records::new(m.files()).list().unwrap();
    assert_eq!(all[0].standing, Standing::TakenBack);
    drop(m);

    let mut m = Manager::start(&mut files, config()).unwrap();
    assert_eq!(session(&mut m).promoted, 0);
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    assert_eq!(m.manifest(&id).unwrap().versions, [1, 2]);
    let (all, _) = Records::new(m.files()).list().unwrap();
    let last = all.last().unwrap();
    assert_eq!(last.decision, Decision::Rejected);
    assert!(last.reason.starts_with("known to fail"), "{}", last.reason);
    let usage = AppStore::new(m.files()).usage().unwrap();
    assert!(usage < 64 * 1024, "{usage}");
}

// One change that fails while the version before is being put back leaves the
// bad version in place and quarantined, though the one before is proven.
#[test]
fn a_single_failed_write_does_not_stop_the_take_back() {
    automatic_take_back(&[
        Mode::Once { applied: false },
        Mode::Once { applied: true },
        Mode::Full,
    ]);
}
