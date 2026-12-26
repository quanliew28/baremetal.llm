//! Many updates, openings, reloads and evolution sessions: the states live on,
//! and neither the medium nor the heap grows. The heap is counted per thread,
//! so the tests run side by side.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;

use app_host::evolve::{Evolution, Policy, Records, Script, Stage, KEPT, KEPT_HISTORY};
use app_host::experience::{Experience, MAX_BYTES, MAX_ENTRIES};
use app_host::manager::Manager;
use app_host::model::{AppId, Origin, MAX_VERSIONS};
use app_host::score::Objective;
use app_host::store::AppStore;
use applang::Value;
use common::*;
use persist::testing::MemStore;
use storage_api::FileStore;

struct Counting;

thread_local! {
    // Bytes this thread has allocated and not freed. A test stays on its
    // thread, and nothing it measures crosses to another.
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn count_bytes(bytes: isize) {
    // Nothing is counted while the thread is torn down.
    let _ = LIVE.try_with(|live| live.set(live.get() + bytes));
}

fn live() -> isize {
    LIVE.with(Cell::get)
}

// SAFETY: passes every request on to the system allocator unchanged and only
// counts the sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_bytes(layout.size() as isize);
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count_bytes(-(layout.size() as isize));
        // SAFETY: the pointer came from `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn updates(m: &mut Manager<'_>, id: &AppId, clock: &mut Clock, n: u32) {
    for _ in 0..n {
        let before = count(m, id);
        m.update(id, &counter(1, ""), Origin::Model, "", ALL)
            .unwrap();
        clock.settle(m);
        assert_eq!(count(m, id), before, "the state was lost");
        clock.tap(m, "Add");
        assert_eq!(count(m, id), before + 1);
    }
}

fn openings(m: &mut Manager<'_>, id: &AppId, clock: &mut Clock, n: u32) {
    let expect = count(m, id);
    for at in 0..n {
        m.close(id);
        assert!(!m.is_open(id));
        m.open(id).unwrap();
        clock.settle(m);
        assert_eq!(count(m, id), expect, "after opening {at}");
    }
}

fn used(m: &mut Manager<'_>) -> u64 {
    let quotas = app_host::store::Quotas::default();
    AppStore::with_quotas(m.files(), quotas).usage().unwrap()
}

#[test]
fn a_hundred_updates_and_a_thousand_openings_leave_nothing_behind() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    // Enough for the kept versions and every buffer to reach their size.
    updates(&mut m, &id, &mut clock, 20);
    openings(&mut m, &id, &mut clock, 5);
    let medium = used(&mut m);
    let heap = live();

    updates(&mut m, &id, &mut clock, 100);
    openings(&mut m, &id, &mut clock, 1000);

    assert_eq!(count(&m, &id), 120);
    let now = live();
    assert!(now <= heap + 4096, "heap {heap} -> {now}");
    let after = used(&mut m);
    assert!(after <= medium + 64, "medium {medium} -> {after}");
    assert_eq!(m.manifest(&id).unwrap().versions.len(), 6);
}

/// A counter whose step, states and conversion differ from reload to reload.
fn variant(n: u32) -> String {
    let step = 1 + n % 3;
    let extra = match n % 4 {
        0 => String::new(),
        1 => "state note = \"a note\"\n".to_string(),
        2 => "state seen = [1, 2, 3]\n".to_string(),
        _ => "\nfn migrate(old):\n    return {\"count\": old[\"count\"] + 1}\n".to_string(),
    };
    counter(step, &extra)
}

fn files_of(files: &mut dyn FileStore, dir: &str) -> Vec<String> {
    files
        .list(dir)
        .unwrap()
        .into_iter()
        .map(|e| e.name)
        .collect()
}

#[test]
fn a_hundred_reloads_of_changing_code_keep_the_state() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &variant(0));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    let mut expected = 0i64;
    let mut warm = (0, 0);
    for n in 1..=124u32 {
        m.update(&id, &variant(n), Origin::Model, "", ALL).unwrap();
        clock.settle(&mut m);
        expected += i64::from(n % 4 == 3);
        assert_eq!(count(&m, &id), expected, "reload {n} lost the state");
        clock.tap(&mut m, "Add");
        expected += i64::from(1 + n % 3);
        assert_eq!(count(&m, &id), expected, "reload {n} runs other code");
        assert!(m.is_open(&id) && m.fault().is_none(), "reload {n}");
        assert!(m.manifest(&id).unwrap().versions.len() <= MAX_VERSIONS);
        // Past the first 24, so that the kept versions are of every kind.
        if n == 24 {
            warm = (live() - store_bytes(&mut m), used(&mut m));
        }
    }
    let heap = live() - store_bytes(&mut m);
    assert!(heap <= warm.0 + 4096, "heap {} -> {heap}", warm.0);
    let medium = used(&mut m);
    assert!(medium <= warm.1 + 256, "medium {} -> {medium}", warm.1);
    let versions: BTreeSet<String> = files_of(m.files(), "apps/counter")
        .iter()
        .filter(|name| name.starts_with('v'))
        .map(|name| name.split('.').next().unwrap().to_string())
        .collect();
    assert_eq!(versions.len(), MAX_VERSIONS, "{versions:?}");
}

/// Bytes of the files in the app's directory, which the heap count includes.
fn store_bytes(m: &mut Manager<'_>) -> isize {
    let entries = m.files().list("apps/counter").unwrap();
    entries.iter().map(|e| e.size as isize).sum()
}

const SLOW: &str = include_str!("apps/slow.tap");
const STEP: i64 = 995_000;

/// A faster form of the slow app; `name` tells candidates apart.
fn faster(name: &str) -> String {
    SLOW.replace(
        "    for i in range(50):\n        total += weight()",
        &format!("    {name} = weight()\n    for i in range(50):\n        total += {name}"),
    )
}

#[derive(Default, Debug)]
struct Outcomes {
    promoted: u32,
    rejected: u32,
    declined: u32,
    cancelled: BTreeSet<String>,
}

/// One session of the slow app, of a kind chosen by `n`, to its end.
fn session(m: &mut Manager<'_>, id: &AppId, n: u32, seen: &mut Outcomes) {
    let kind = n % 5;
    let (policy, candidate) = match kind {
        0 => (Policy::AutoPromote, faster("w")),
        1 => (Policy::Suggest, faster("w")),
        2 if n % 10 == 2 => (
            Policy::AutoPromote,
            SLOW.replace("total += weight()", "total += 1"),
        ),
        2 => (
            Policy::AutoPromote,
            "app \"Slow\"\nview:\n    (".to_string(),
        ),
        3 => (Policy::Suggest, faster("d")),
        _ => (Policy::Suggest, faster("w")),
    };
    // Sessions of the last kind stop one turn later each time.
    let cancel_at = (kind == 4).then_some(n / 5 % 10);
    let mut e = Evolution::new(id.clone(), Objective::Instructions, policy);
    assert!(e.start(true));
    let mut p = Script::of([candidate]);
    for turn in 0..40 {
        if cancel_at == Some(turn) {
            if e.progress().stage != Stage::Finished {
                seen.cancelled.insert(format!("{:?}", e.progress().stage));
            }
            e.cancel();
            break;
        }
        // The answer is a turn of its own, so that a cancel can come between
        // the question, the answer and the next piece of work.
        if e.progress().stage == Stage::Waiting {
            if kind == 3 {
                seen.declined += u32::from(e.decline());
            } else {
                assert!(e.approve());
            }
            continue;
        }
        e.step(m, &mut p, u64::from(turn));
    }
    assert_eq!(
        e.progress().stage,
        Stage::Finished,
        "{n}: {:?}",
        e.progress()
    );
    seen.promoted += e.progress().promoted;
    seen.rejected += e.progress().rejected;
}

// A hundred sessions, in two halves that run side by side.
#[test]
fn evolution_sessions_leave_nothing_behind_first_fifty() {
    evolution_sessions(0);
}

#[test]
fn evolution_sessions_leave_nothing_behind_second_fifty() {
    evolution_sessions(50);
}

/// Fifty sessions from number `first` on, every stage cancelled once.
fn evolution_sessions(first: u32) {
    let before = live();
    let mut seen = Outcomes::default();
    let mut total = 0;
    {
        let mut files = MemStore::default();
        let mut held = Vec::new();
        let id = install(&mut Manager::start(&mut files, config()).unwrap(), SLOW);
        for sessions in [first..first + 15, first + 15..first + 50] {
            let mut m = Manager::start(&mut files, config()).unwrap();
            m.open(&id).unwrap();
            let mut clock = Clock::default();
            clock.settle(&mut m);
            for n in sessions {
                session(&mut m, &id, n, &mut seen);
                // Back to the slow form, keeping the state.
                let active = m.manifest(&id).unwrap().active;
                if m.version(&id, active).unwrap().origin == Origin::Evolution {
                    m.update(&id, SLOW, Origin::User, "", ALL).unwrap();
                }
                clock.settle(&mut m);
                clock.tap(&mut m, "Add");
                total += STEP;
                assert_eq!(m.state(&id, "total"), Some(&Value::Int(total)), "{n}");
                assert!(m.manifest(&id).unwrap().versions.len() <= MAX_VERSIONS);
            }
            let records = Records::new(m.files()).ids().unwrap().len();
            assert!(records <= KEPT + KEPT_HISTORY, "{records}");
            let (experience, wrong) = Experience::load(m.files());
            assert!(wrong.is_none() && experience.len() <= MAX_ENTRIES);
            assert!(used(&mut m) < 64 * 1024, "apps {}", used(&mut m));
            drop(experience);
            let with = live();
            drop(m);
            held.push(with - live());
        }
        assert!(held[1] <= held[0] + 4096, "the manager holds {held:?}");
        let bytes: u64 = ["evolve", "experience"]
            .iter()
            .flat_map(|d| files.list(d).unwrap())
            .map(|e| e.size)
            .sum();
        // Records of at most 8 KiB each, and the two copies of the memory.
        assert!(bytes <= ((KEPT + KEPT_HISTORY) * 8 * 1024 + 2 * MAX_BYTES) as u64);
        assert!(bytes < 512 * 1024, "{bytes}");
    }
    assert!(seen.promoted >= 20 && seen.rejected >= 15, "{seen:?}");
    assert!(seen.declined >= 1, "{seen:?}");
    let stages = [
        "Observe",
        "Hypothesis",
        "Generate",
        "Compile",
        "Validate",
        "Measure",
        "Compare",
        "Waiting",
        "Promote",
        "Record",
    ];
    for stage in stages {
        assert!(
            seen.cancelled.contains(stage),
            "never cancelled in {stage}: {seen:?}"
        );
    }
    let names = std::mem::take(&mut seen.cancelled);
    drop(names);
    let after = live();
    assert!(after <= before + 4096, "leaked: {before} -> {after}");
}

// Found by the `tap_source` fuzzer: the brackets of a call with a block are
// not printed, and what is printed does not parse.
#[test]
fn a_call_with_a_block_prints_as_it_reads() {
    let source = "app \"A\"\nview:\n    go():\n        tap(\"x\")\n";
    let parsed = applang::parser::parse(source);
    assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
    let printed = applang::print::print(&parsed.app);
    let again = applang::parser::parse(&printed);
    assert!(
        again.diagnostics.is_empty(),
        "{printed}{:?}",
        again.diagnostics
    );
}
