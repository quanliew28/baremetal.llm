//! The engine: policies, limits, records, what is learned, cuts and damage.

mod common;

use app_host::evolve::{
    candidate_hash, reconcile, Budget, Decision, Evolution, Policy, Proposer, Records, Request,
    Rules, Script, Stage, Standing, Step,
};
use app_host::experience::Experience;
use app_host::manager::Manager;
use app_host::model::{AppId, Origin};
use app_host::score::Objective;
use app_host::trial::TrustedTest;
use common::*;
use persist::testing::{CrashOutcome, MemStore};
use storage_api::FileStore;

const SLOW: &str = include_str!("apps/slow.tap");
const BROKEN: &str = include_str!("apps/broken.tap");

fn fast() -> String {
    SLOW.replace(
        "    for i in range(50):\n        total += weight()",
        "    w = weight()\n    for i in range(50):\n        total += w",
    )
}

fn wrong() -> String {
    SLOW.replace("total += weight()", "total += 1")
}

fn fixed() -> String {
    BROKEN.replace("    n = 100 / n", "    if n != 0:\n        n = 100 / n")
}

/// Turns until the session ends or waits. The stages passed.
fn drive(e: &mut Evolution, m: &mut Manager<'_>, p: &mut dyn Proposer) -> Vec<Stage> {
    let mut stages = Vec::new();
    for turn in 0..2000u64 {
        let progress = e.step(m, p, turn * 1_000_000);
        stages.push(progress.stage);
        if matches!(progress.stage, Stage::Finished | Stage::Waiting) {
            return stages;
        }
    }
    panic!("it does not end: {:?}", e.progress());
}

fn session(id: &AppId, objective: Objective, policy: Policy) -> Evolution {
    let mut e = Evolution::new(id.clone(), objective, policy);
    e.set_context("host", "none");
    assert!(e.start(true));
    e
}

fn records(files: &mut dyn FileStore) -> Vec<app_host::evolve::Experiment> {
    let (all, bad) = Records::new(files).list().unwrap();
    assert!(bad.is_empty(), "{bad:?}");
    all
}

fn files_in(files: &mut dyn FileStore, dir: &str) -> usize {
    files.list(dir).map_or(0, |e| e.len())
}

#[test]
fn rules_make_a_slow_app_faster_and_it_is_promoted() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");

    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Rules::default());
    assert!(e.progress().promoted >= 1, "{:?}", e.progress());
    let manifest = m.manifest(&id).unwrap().clone();
    assert!(manifest.active > 1 && manifest.probation);
    let version = m.version(&id, manifest.active).unwrap();
    assert_eq!(version.origin, Origin::Evolution);
    assert!(version.tested.all_passed() && version.tested.own_passed == 1);

    // The state carries over and the app counts as before.
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    assert!(m.fault().is_none());
    assert_eq!(m.state(&id, "total"), Some(&applang::Value::Int(1_990_000)));
    let (spent, _) = m.usage().unwrap();
    assert!(spent < 2_000, "{spent}");

    let all = records(m.files());
    let best = all
        .iter()
        .find(|r| r.decision == Decision::Promoted)
        .unwrap();
    let after = best.measured.unwrap();
    println!(
        "instructions {} -> {}, worst event {} -> {}, median {} -> {}",
        best.baseline.total,
        after.total,
        best.baseline.worst,
        after.worst,
        best.baseline.median,
        after.median
    );
    assert!(best.baseline.total > 100_000);
    assert!(after.total * 10 < best.baseline.total);
    assert!(after.worst * 20 < best.baseline.worst);
    assert!(
        best.patch.contains("+ ") && best.patch.contains('-'),
        "{}",
        best.patch
    );
    assert_eq!(best.standing, Standing::Probation);

    // Proven by use, then built upon or not: the record follows.
    for _ in 0..20 {
        clock.tap(&mut m, "Add");
    }
    reconcile(&mut m, "host", "none").unwrap();
    let all = records(m.files());
    let best = all.iter().find(|r| r.id == best.id).unwrap();
    assert_eq!(best.standing, Standing::Proven);
}

#[test]
fn a_suggestion_waits_and_the_user_decides() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    assert_eq!(Policy::default(), Policy::Suggest);

    let mut e = session(&id, Objective::Instructions, Policy::Suggest);
    let mut p = Script::of([fast()]);
    drive(&mut e, &mut m, &mut p);
    assert_eq!(e.progress().stage, Stage::Waiting);
    assert_eq!(e.proposal().unwrap().decision, Decision::Proposed);
    assert_eq!(
        m.manifest(&id).unwrap().active,
        1,
        "nothing before the user says"
    );
    assert!(e.approve());
    drive(&mut e, &mut m, &mut p);
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert_eq!(records(m.files())[0].decision, Decision::Promoted);

    // Declined: left alone, and not offered again.
    m.take_back(&id).unwrap();
    let other = fast().replace("w = weight()", "v = weight()\n    w = v");
    let mut e = session(&id, Objective::Instructions, Policy::Suggest);
    let mut p = Script::of([other.clone()]);
    drive(&mut e, &mut m, &mut p);
    assert!(e.decline());
    drive(&mut e, &mut m, &mut p);
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    let mut e = session(&id, Objective::Instructions, Policy::Suggest);
    drive(&mut e, &mut m, &mut Script::of([other]));
    assert_eq!(e.progress().stage, Stage::Finished);
    assert!(records(m.files())
        .last()
        .unwrap()
        .reason
        .starts_with("known to fail"));
}

#[test]
fn an_app_changed_while_a_proposal_waits_is_left_alone() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::Suggest);
    let mut p = Script::of([fast()]);
    drive(&mut e, &mut m, &mut p);
    let mine = SLOW.replace("str(total)", "\"sum \" + str(total)");
    m.update(&id, &mine, Origin::User, "", ALL).unwrap();
    e.approve();
    drive(&mut e, &mut m, &mut p);
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert_eq!(m.version(&id, 2).unwrap().origin, Origin::User);
    assert!(records(m.files())[0].reason.contains("changed meanwhile"));
}

#[test]
fn policies_that_change_nothing() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);

    let mut off = Evolution::new(id.clone(), Objective::Instructions, Policy::Off);
    assert!(!off.start(true));
    off.step(&mut m, &mut Rules::default(), 0);
    assert!(off.progress().words.contains("off"));
    let mut manual = Evolution::new(id.clone(), Objective::Instructions, Policy::Manual);
    assert!(!manual.start(false));
    assert_eq!(
        manual.step(&mut m, &mut Rules::default(), 0).stage,
        Stage::Idle
    );
    assert!(manual.start(true));

    let mut e = session(&id, Objective::Instructions, Policy::Evaluate);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    assert_eq!(m.manifest(&id).unwrap().versions, [1]);
    let all = records(m.files());
    assert_eq!(all[0].decision, Decision::Eligible);
    assert_eq!(all[0].standing, Standing::NotActivated);
    assert!(e.progress().gain.unwrap() > 90);
}

#[test]
fn what_is_wrong_is_rejected_with_the_reason() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let cases = [
        (
            "app \"Slow\"\nview:\n    text(nothing)\n".to_string(),
            "does not compile",
        ),
        (wrong(), "parent's tests fail"),
        (
            fast().replace("test \"adds\"", "test \"other\""),
            "gone or changed",
        ),
        (
            fast().replace("state total = 0", "state total = \"\""),
            "changes its kind",
        ),
        (fast().replace("uses storage\n", ""), "no longer keep"),
        (fast().replace("app \"Slow\"", "app \"Fast\""), "renames"),
        (SLOW.replace("    ", "  "), "changes nothing"),
    ];
    for (candidate, why) in cases {
        let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
        drive(&mut e, &mut m, &mut Script::of([candidate]));
        let last = records(m.files()).pop().unwrap();
        assert_eq!(last.decision, Decision::Rejected, "{why}");
        assert!(last.reason.contains(why), "{why}: {}", last.reason);
    }
    assert_eq!(m.manifest(&id).unwrap().versions, [1]);
}

#[test]
fn a_candidate_cannot_bring_a_conversion_of_the_users_states() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    clock.tap(&mut m, "Add");
    let wiping = fast() + "\nfn migrate(old):\n    return {\"total\": 0}\n";
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([wiping]));
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert!(!m.version(&id, 2).unwrap().source.contains("migrate"));
    clock.settle(&mut m);
    assert_eq!(m.state(&id, "total"), Some(&applang::Value::Int(995_000)));
}

#[test]
fn a_hidden_test_stops_what_passes_everything_else() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    // Right once, wrong from the third tap.
    let wrong = fast().replace(
        "w = weight()",
        "w = weight()\n    if total > 1500000:\n        w = 0",
    );
    let hidden = TrustedTest::parse(
        "thrice",
        "tap Add\ntap Add\ntap Add\nexpect state total 2985000",
    )
    .unwrap();
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    e.set_hidden(vec![hidden]);
    drive(&mut e, &mut m, &mut Script::of([wrong]));
    let last = records(m.files()).pop().unwrap();
    assert!(last.reason.contains("thrice"), "{}", last.reason);
    assert_eq!(m.manifest(&id).unwrap().active, 1);
}

#[test]
fn a_known_failure_is_not_run_again() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    // Twice in one session, the second time laid out otherwise.
    drive(
        &mut e,
        &mut m,
        &mut Script::of([wrong(), wrong().replace("    ", "  ")]),
    );
    let all = records(m.files());
    assert!(all[0].reason.contains("tests fail"));
    assert_eq!(all[1].reason, "tried already");
    assert!(all[1].measured.is_none());
    assert_eq!(e.progress().stage, Stage::Finished);
    assert!(e.progress().words.contains("no gain"), "{:?}", e.progress());

    // And in a later session.
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([wrong()]));
    let last = records(m.files()).pop().unwrap();
    assert!(last.reason.starts_with("known to fail"), "{}", last.reason);
    let (experience, damage) = Experience::load(m.files());
    assert!(damage.is_none());
    let hash = candidate_hash(&wrong()).unwrap();
    assert!(experience.known_failure(hash, "slow").is_some());
    assert!(experience.known_failure(hash, "other").is_none());
}

/// Keeps what it was asked.
struct Asked(Vec<Request>, Script);

impl Proposer for Asked {
    fn propose(&mut self, request: &Request) -> Step {
        self.0.push(request.clone());
        self.1.propose(request)
    }
}

#[test]
fn a_repair_that_worked_is_found_again() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, BROKEN);
    let share = TrustedTest::parse("share", "tap Share\nexpect no-trap").unwrap();
    m.set_trusted(&id, vec![share.clone()]);
    let mut e = session(&id, Objective::Correctness, Policy::AutoPromote);
    let mut p = Asked(Vec::new(), Script::of([fixed()]));
    drive(&mut e, &mut m, &mut p);
    assert_eq!(m.manifest(&id).unwrap().active, 2);
    assert!(p.0[0].failure.as_deref().unwrap().contains("DivideByZero"));
    assert!(p.0[0].repairs.is_empty());
    assert!(e.progress().words.contains("no test of it fails"));

    let found = Experience::load(m.files())
        .0
        .repairs_for("DivideByZero", "share");
    assert_eq!(found.len(), 1);
    assert!(found[0].entry.worked);

    // Another app with the same kind of fault is told of it.
    let second = m.install_new(BROKEN, Origin::Fixture, "", ALL).unwrap().id;
    m.set_trusted(&second, vec![share]);
    let mut e = session(&second, Objective::Correctness, Policy::Evaluate);
    let mut p = Asked(Vec::new(), Script::of([fixed()]));
    drive(&mut e, &mut m, &mut p);
    assert_eq!(p.0[0].repairs.len(), 1, "{:?}", p.0[0]);
}

#[test]
fn the_request_says_where_the_cost_is() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::Suggest);
    let mut p = Asked(Vec::new(), Script::default());
    drive(&mut e, &mut m, &mut p);
    let request = &p.0[0];
    assert_eq!(request.hot[0].function, "weight");
    assert!(
        request.hot_words[0].contains("in weight:"),
        "{:?}",
        request.hot_words
    );
    assert!(request.metrics.worst > 50_000);
}

#[test]
fn a_version_taken_back_marks_its_experiment() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    m.take_back(&id).unwrap();
    reconcile(&mut m, "host", "none").unwrap();
    let record = records(m.files()).remove(0);
    assert_eq!(record.standing, Standing::TakenBack);
    // Not offered again.
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    assert_eq!(m.manifest(&id).unwrap().active, 1);
    let last = records(m.files()).pop().unwrap();
    assert!(last.reason.starts_with("known to fail"), "{}", last.reason);
}

/// Works for a while, then fails or goes on for ever.
struct Slow(u32, Step);

impl Proposer for Slow {
    fn propose(&mut self, _: &Request) -> Step {
        if self.0 == 0 {
            return self.1.clone();
        }
        self.0 -= 1;
        Step::Working
    }
}

#[test]
fn every_limit_ends_the_session() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let limited = |m: &mut Manager<'_>, budget: Budget, p: &mut dyn Proposer| {
        let mut e = session(&id, Objective::Instructions, Policy::Evaluate);
        e.set_budget(budget);
        drive(&mut e, m, p);
        e.progress().clone()
    };
    let two = || Script::of([fast(), wrong(), SLOW.replace("200", "100")]);
    let b = Budget::default();

    let end = limited(
        &mut m,
        Budget {
            experiments: 1,
            ..b
        },
        &mut two(),
    );
    assert!(end.words.contains("experiments are used up") && end.experiments == 1);
    let end = limited(&mut m, Budget { candidates: 1, ..b }, &mut two());
    assert!(end.words.contains("candidates are used up"), "{end:?}");
    let end = limited(&mut m, Budget { tokens: 5, ..b }, &mut two());
    assert!(end.words.contains("tokens are used up") && end.tokens == 10);
    // A proposer that never finishes meets the time limit.
    let end = limited(
        &mut m,
        Budget {
            time_ns: 20_000_000,
            ..b
        },
        &mut Slow(u32::MAX, Step::Nothing),
    );
    assert!(end.words.contains("time is used up"), "{end:?}");
    let end = limited(&mut m, b, &mut Slow(3, Step::Failed("no model".into())));
    assert!(end.words.contains("no gain"), "{end:?}");
    assert_eq!(end.experiments, 2);
    assert_eq!(records(m.files()).pop().unwrap().decision, Decision::Failed);
}

#[test]
fn cancel_at_any_stage_leaves_the_app_as_it_was() {
    let mut turns = 0;
    loop {
        let mut files = MemStore::default();
        let mut m = Manager::start(&mut files, config()).unwrap();
        let id = install(&mut m, SLOW);
        let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
        let mut p = Script::of([fast()]);
        let mut last = Stage::Observe;
        for turn in 0..turns {
            last = e.step(&mut m, &mut p, turn).stage;
        }
        let before = m.manifest(&id).unwrap().clone();
        e.cancel();
        e.step(&mut m, &mut p, turns + 1);
        assert_eq!(e.progress().stage, Stage::Finished);
        assert_eq!(*m.manifest(&id).unwrap(), before, "after {turns} turns");
        if before.active == 2 {
            assert!(last == Stage::Record || last == Stage::Observe || last == Stage::Generate);
            break;
        }
        assert_eq!(before.versions, [1]);
        turns += 1;
        assert!(turns < 40);
    }
    assert!(turns >= 7, "{turns}");
}

#[test]
fn power_cut_at_every_write_of_a_session() {
    let mut start = MemStore::default();
    {
        let mut m = Manager::start(&mut start, config()).unwrap();
        install(&mut m, SLOW);
    }
    let id = AppId::new("slow").unwrap();
    let mut cuts = 0;
    for outcome in [CrashOutcome::Old, CrashOutcome::New] {
        for nth in 1.. {
            let mut files = start.clone();
            files.crash_at(nth, outcome);
            {
                let Ok(mut m) = Manager::start(&mut files, config()) else {
                    files.reboot();
                    continue;
                };
                let mut e = session(&id, Objective::Instructions, Policy::Suggest);
                let mut p = Script::of([fast()]);
                drive(&mut e, &mut m, &mut p);
                e.approve();
                drive(&mut e, &mut m, &mut p);
            }
            let done = files.mutations() < nth;
            files.reboot();
            let mut m = Manager::start(&mut files, config()).unwrap();
            let active = m.manifest(&id).unwrap().active;
            assert!(active == 1 || active == 2, "cut {nth}");
            // Whole records or none, and they can be brought up to date.
            records(m.files());
            reconcile(&mut m, "host", "none").unwrap();
            assert!(Experience::load(m.files()).1.is_none(), "cut {nth}");
            for r in records(m.files()) {
                assert!(r.decision != Decision::Promoted || active == 2);
            }
            if done {
                break;
            }
            cuts += 1;
        }
    }
    assert!(cuts > 10, "{cuts}");
}

#[test]
fn damaged_records_are_named_and_the_rest_read() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::Evaluate);
    drive(&mut e, &mut m, &mut Script::of([wrong(), fast()]));
    let store = m.files();
    let whole = store.read_all("evolve/e1.g0").unwrap();
    for at in (0..whole.len()).step_by(7) {
        for bad in [whole[..at].to_vec(), {
            let mut b = whole.clone();
            b[at] ^= 0x20;
            b
        }] {
            store.write_atomic("evolve/e1.g0", &bad).unwrap();
            let (good, damaged) = Records::new(store).list().unwrap();
            assert_eq!((good.len(), damaged.len()), (1, 1), "at {at}");
        }
    }
    // A new record does not take a damaged one's number.
    assert_eq!(Records::new(store).next_id().unwrap(), 3);
    for at in 0..40 {
        store.write_atomic("experience/log.g0", &[at; 40]).unwrap();
        store.write_atomic("experience/log.g1", &[at; 40]).unwrap();
        let (memory, why) = Experience::load(store);
        assert!(memory.is_empty() && why.is_some());
    }
    let mut records = Records::new(store);
    records.clear().unwrap();
    assert_eq!(files_in(store, "evolve"), 0);
}

#[test]
fn old_records_go_and_the_history_of_apps_stays() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    let mut records = Records::new(m.files());
    let first = records.read(1).unwrap();
    assert_eq!(first.decision, Decision::Promoted);
    let mut other = first.clone();
    other.decision = Decision::Rejected;
    for n in 2..=80 {
        other.id = n;
        records.write(&other).unwrap();
    }
    let ids = records.ids().unwrap();
    assert_eq!(ids.len(), app_host::evolve::KEPT + 1);
    assert_eq!((ids[0], ids[1]), (1, 17));
}

#[test]
fn rules_keep_what_programs_mean() {
    const APPS: [&str; 4] = [
        // Loops over what changes, short circuits, a loop that never runs.
        "app \"A\"\nstate n = 0\nstate seen = []\nfn double(x):\n    return x * 2\nfn bad():\n    return 1 / 0\n\
         view:\n    text(str(n))\n    text(str(double(n) + double(n)))\n    button(\"Go\", go)\non go():\n\
         \x20   i = 0\n    while i < len(seen):\n        n += double(n) + bad()\n        i += 1\n\
         \x20   for k in range(0):\n        n += bad()\n    for k in range(4):\n        n += double(k) + double(n)\n\
         \x20   if n < 0 and bad() > 0:\n        n = 1\n",
        "app \"B\"\nstate found = false\nstate last = 0\nstate items = [3, 1, 4, 1, 5]\n\
         view:\n    text(str(found) + str(last))\n    button(\"Find\", find)\non find():\n\
         \x20   junk = len(items) * 2\n    for x in items:\n        if x == 1:\n            found = true\n\
         \x20   for x in items:\n        if x == 1:\n            last = x\n\
         \x20   for x in items:\n        if x > 1:\n            last = last + 1\n    last = last + 2 * 3\n",
        "app \"C\"\nstate n = 1\nfn grow():\n    n += 1\n    return n\nfn unused():\n    return 2\n\
         view:\n    text(str(n))\n    button(\"Go\", go)\non go():\n\
         \x20   for k in range(3):\n        n += grow()\n    n = n + grow() + grow()\non never():\n    n = 0\n",
        // A call that changes a state between two reads of it.
        "app \"D\"\nstate n = 1\nstate out = 0\nfn grow():\n    n += 1\n    return n\nfn square(x):\n    return n * n + x\n\
         view:\n    text(str(out))\n    button(\"Go\", go)\non go():\n\
         \x20   out = square(0) + grow() + square(0)\n    out = out + square(1) + square(1)\n",
    ];
    let mut notes = std::collections::BTreeSet::new();
    for source in APPS {
        let mut files = MemStore::default();
        let mut m = Manager::start(&mut files, config()).unwrap();
        let id = install(&mut m, source);
        let mut e = session(&id, Objective::Instructions, Policy::Evaluate);
        e.set_budget(Budget {
            experiments: 100,
            candidates: 100,
            rounds_without_gain: 100,
            ..Budget::default()
        });
        drive(&mut e, &mut m, &mut Rules::default());
        let all = records(m.files());
        assert!(!all.is_empty(), "{source}: {}", e.progress().words);
        for r in all {
            notes.insert(r.note.clone());
            // Some gain and some do not; none changes what the app does.
            assert!(
                r.decision == Decision::Eligible
                    || r.reason.contains("no gain")
                    || r.reason.contains("does not show")
                    || r.reason.contains("worse"),
                "{}\n{}",
                r.reason,
                r.patch
            );
        }
    }
    // Every kind of rewrite was tried.
    assert_eq!(notes.len(), 6, "{notes:?}");
}

#[test]
fn layout_and_comments_do_not_make_another_candidate() {
    let other = SLOW.replace("    ", "  ") + "\n# a note\n";
    assert_eq!(candidate_hash(SLOW), candidate_hash(&other));
    assert_ne!(candidate_hash(SLOW), candidate_hash(&fast()));
    assert_eq!(candidate_hash("nonsense"), None);
}

#[test]
fn an_old_record_does_not_judge_another_app_of_the_same_id() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::AutoPromote);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    let before = records(m.files()).remove(0);
    m.remove(&id).unwrap();
    let other = "app \"Slow\"\nstate notes = \"\"\nview:\n    input(notes)\n";
    assert_eq!(install(&mut m, other), id);
    // Its own version 1, then a version 2 that is not what the record made.
    for round in 0..2 {
        reconcile(&mut m, "host", "none").unwrap();
        assert_eq!(records(m.files())[0].standing, before.standing, "{round}");
        let (memory, _) = Experience::load(m.files());
        assert!(memory.entries().iter().all(|e| e.error != "taken back"));
        let more = other.to_string() + "    text(notes)\n";
        m.update(&id, &more, Origin::User, "", ALL).unwrap();
    }
}

#[test]
fn what_older_records_tell_of_a_trusted_test_is_not_read_back() {
    let mut files = MemStore::default();
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, SLOW);
    let mut e = session(&id, Objective::Instructions, Policy::Evaluate);
    drive(&mut e, &mut m, &mut Script::of([fast()]));
    let mut records = Records::new(m.files());
    let mut old = records.read(1).unwrap();
    for (held, read) in [
        (
            "trusted test \"x\": step 2: \"total\" is 5, not 777123",
            "trusted test \"x\" failed",
        ),
        (
            "trusted test \"x\": step 1: DivideByZero at line 3 in go",
            "trusted test \"x\" failed: DivideByZero",
        ),
    ] {
        old.reason = held.into();
        records.write(&old).unwrap();
        assert_eq!(records.read(1).unwrap().reason, read);
    }
    let mut memory = Experience::new();
    memory.record(app_host::experience::Entry {
        result: "trusted test \"x\": step 2: \"total\" is 5, not 777123".into(),
        ..Default::default()
    });
    assert_eq!(memory.entries()[0].result, "a trusted test failed");
}
