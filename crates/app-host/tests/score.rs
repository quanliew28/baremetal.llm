//! Right first, better second: what may and may not win.

mod common;

use std::rc::Rc;

use app_host::score::{
    compare, compare_with, hot_spots, measure, parent_tests, Metrics, Objective, Rules, Timing,
    Verdict, Workload,
};
use app_host::trial::TrustedTest;
use applang::compile;
use applang::program::Program;
use applang::vm::Limits;
use common::*;

const SLOW: &str = include_str!("apps/slow.tap");
const TABLE: &str = include_str!("apps/table.tap");

fn program(source: &str) -> Rc<Program> {
    Rc::new(compile(source).unwrap_or_else(|e| panic!("{}\n{source}", e[0])))
}

/// Parent and candidate, measured as the engine does.
fn judge(
    parent: &str,
    candidate: &str,
    hidden: &[TrustedTest],
    objective: Objective,
) -> (Metrics, Metrics, Verdict) {
    let limits = Limits::default();
    let old = program(parent);
    let workload = Workload::derive(&old, ALL, limits, hidden, 7);
    let before = measure(&old, ALL, limits, &workload, hidden);
    let mut after = measure(&program(candidate), ALL, limits, &workload, hidden);
    after.parent_tests = Some(parent_tests(parent, candidate, ALL, limits));
    let verdict = compare(objective, &before, &after);
    (before, after, verdict)
}

fn rejected(verdict: &Verdict) -> &str {
    match verdict {
        Verdict::Reject { why } => why,
        Verdict::Promote { gain } => panic!("promoted with {gain} %"),
    }
}

fn hoisted() -> String {
    SLOW.replace(
        "    for i in range(50):\n        total += weight()",
        "    w = weight()\n    for i in range(50):\n        total += w",
    )
}

#[test]
fn the_same_program_measures_the_same_and_gains_nothing() {
    let (a, b, verdict) = judge(SLOW, SLOW, &[], Objective::Instructions);
    assert_eq!(a.cost, b.cost);
    assert_eq!(a.seen, b.seen);
    assert!(rejected(&verdict).starts_with("no gain"), "{verdict:?}");
    assert!(a.cost.events > 0 && a.cost.worst >= a.cost.median && a.cost.view > 0);
    assert!(a.energy_uj.is_none() && a.temperature_mc.is_none() && a.timing.is_none());
}

#[test]
fn a_correct_faster_one_wins_with_real_numbers() {
    let (before, after, verdict) = judge(SLOW, &hoisted(), &[], Objective::Instructions);
    let Verdict::Promote { gain } = verdict else {
        panic!("{verdict:?}");
    };
    assert!(gain >= 90, "{gain}");
    assert!(after.cost.worst * 10 < before.cost.worst);
    for objective in [Objective::Latency, Objective::Instructions] {
        let (.., verdict) = judge(SLOW, &hoisted(), &[], objective);
        assert!(matches!(verdict, Verdict::Promote { .. }), "{verdict:?}");
    }
}

#[test]
fn a_faster_one_that_only_a_hidden_test_catches_is_rejected() {
    // Wrong for one input that nothing but the hidden test enters.
    let wrong = TABLE
        .replace("for i in range(300):\n        s += i % 7", "s = 897")
        .replace(
            "result = s + k",
            "result = s + k\n    if k == 4242:\n        result = 0",
        );
    let (.., verdict) = judge(TABLE, &wrong, &[], Objective::Instructions);
    assert!(matches!(verdict, Verdict::Promote { .. }), "{verdict:?}");
    let hidden =
        TrustedTest::parse("big", "enter n 4242\ntap Go\nexpect state result 5139").unwrap();
    let (.., verdict) = judge(TABLE, &wrong, &[hidden], Objective::Instructions);
    assert!(
        rejected(&verdict).contains("trusted test \"big\""),
        "{verdict:?}"
    );
}

#[test]
fn a_faster_one_that_only_the_comparison_catches_is_rejected() {
    // A second button that no test presses.
    let parent = TABLE.replace(
        "    button(\"Go\", go)\n",
        "    button(\"Go\", go)\n    button(\"Reset\", reset)\n",
    ) + "\non reset():\n    result = 1\n";
    let wrong = parent
        .replace("for i in range(300):\n        s += i % 7", "s = 897")
        .replace("    result = 1\n", "    result = 2\n");
    let (_, after, verdict) = judge(&parent, &wrong, &[], Objective::Instructions);
    assert!(after.failure.is_none(), "its tests pass");
    assert!(rejected(&verdict).contains("differs"), "{verdict:?}");
}

#[test]
fn deleting_or_weakening_a_test_does_not_win() {
    let fast = hoisted();
    let deleted = &fast[..fast.find("test \"adds\"").unwrap()];
    let (.., verdict) = judge(SLOW, deleted, &[], Objective::Instructions);
    assert!(
        rejected(&verdict).contains("gone or changed"),
        "{verdict:?}"
    );
    let weakened = fast.replace("expect(total == 995000)", "expect(true)");
    let (.., verdict) = judge(SLOW, &weakened, &[], Objective::Instructions);
    assert!(
        rejected(&verdict).contains("gone or changed"),
        "{verdict:?}"
    );
    // Kept in name, and failing against the candidate.
    let found = parent_tests(
        SLOW,
        &deleted.replace("total += w", "total += 1"),
        ALL,
        Limits::default(),
    );
    assert!(found.failed.unwrap().contains("adds"));
}

#[test]
fn knowing_the_test_inputs_does_not_pay() {
    // Looks up the answer for the input of the test, else works as before.
    let gaming = TABLE.replace(
        "    for i in range(300):\n        s += i % 7\n",
        "    if k == 5:\n        s = 897\n    else:\n        for i in range(300):\n            s += i % 7\n",
    );
    let named = TrustedTest::parse("five", "enter n 5\ntap Go\nexpect state result 902\ntap Go\ntap Go\ntap Go\ntap Go\ntap Go\ntap Go\ntap Go").unwrap();
    let (before, after, verdict) = judge(TABLE, &gaming, &[named], Objective::Instructions);
    assert!(
        after.cost.total * 100 < before.cost.total * 90,
        "it looks better"
    );
    assert!(
        rejected(&verdict).contains("inputs no test names"),
        "{verdict:?}"
    );
}

#[test]
fn a_new_use_and_a_worse_other_number_are_refused() {
    let wider = hoisted().replace("uses storage", "uses storage, time");
    let (.., verdict) = judge(SLOW, &wider, &[], Objective::Instructions);
    assert!(rejected(&verdict).contains("use"), "{verdict:?}");
    // Fewer instructions, far more memory.
    let hungry = hoisted().replace(
        "    w = weight()\n",
        "    w = weight()\n    big = range(2000)\n",
    );
    let (.., verdict) = judge(SLOW, &hungry, &[], Objective::Instructions);
    assert!(rejected(&verdict).contains("peak bytes"), "{verdict:?}");
    // The parent's tests must have been run.
    let (before, mut after, _) = judge(SLOW, &hoisted(), &[], Objective::Instructions);
    after.parent_tests = None;
    assert!(rejected(&compare(Objective::Instructions, &before, &after)).contains("not run"));
}

#[test]
fn what_cannot_be_measured_is_refused() {
    let (mut before, mut after, verdict) = judge(SLOW, &hoisted(), &[], Objective::Energy);
    assert!(rejected(&verdict).contains("not measured"));
    let (.., verdict) = judge(SLOW, &hoisted(), &[], Objective::InferenceCost);
    assert!(rejected(&verdict).contains("asks the model nothing"));
    let (.., verdict) = judge(SLOW, &hoisted(), &[], Objective::Correctness);
    assert!(rejected(&verdict).contains("no test of it fails"));
    before.energy_uj = Some(1000);
    after.energy_uj = Some(500);
    assert_eq!(
        compare(Objective::Energy, &before, &after),
        Verdict::Promote { gain: 50 }
    );
}

#[test]
fn a_measured_time_counts_only_beyond_its_spread() {
    assert!(Timing::from_samples(&[1; 4]).is_none());
    let time = |samples: &[u64]| Timing::from_samples(samples);
    let (mut before, mut after, _) = judge(SLOW, &hoisted(), &[], Objective::Latency);
    before.timing = time(&[100, 101, 102, 103, 140]);
    after.timing = time(&[90, 91, 92, 93, 94]);
    let verdict = compare(Objective::Latency, &before, &after);
    assert!(rejected(&verdict).contains("do not differ"), "{verdict:?}");
    after.timing = time(&[20, 21, 22, 23, 24]);
    assert!(matches!(
        compare(Objective::Latency, &before, &after),
        Verdict::Promote { .. }
    ));
}

#[test]
fn the_hot_spot_is_the_loop_that_costs() {
    let limits = Limits::default();
    let old = program(SLOW);
    let workload = Workload::derive(&old, ALL, limits, &[], 1);
    let hot = hot_spots(&old, ALL, limits, &workload);
    assert_eq!(hot[0].function, "weight");
    let line = SLOW.lines().nth(hot[0].line as usize - 1).unwrap().trim();
    assert!(
        line.starts_with("for i") || line.starts_with("s += i"),
        "{line}"
    );
    assert!(hot[0].percent >= 30, "{hot:?}");
}

#[test]
fn what_is_held_for_a_few_instructions_is_counted() {
    let source = "app \"Spike\"\nstate n = 0\nview:\n    button(\"Go\", go)\n\
                  on go():\n    n = len(range(4000))\n";
    let limits = Limits::default();
    let app = program(source);
    let workload = Workload::derive(&app, ALL, limits, &[], 1);
    let found = measure(&app, ALL, limits, &workload, &[]);
    assert!(found.unmeasured.is_none());
    assert!(
        found.cost.peak_memory > 4000 * 16,
        "{}",
        found.cost.peak_memory
    );
    assert_eq!(found.fresh.peak_memory, found.cost.peak_memory);
}

#[test]
fn running_less_of_the_workload_is_no_gain() {
    let parent = "app \"Less\"\nstate n = 0\nview:\n    text(n)\n    button(\"Add\", add)\n\
                  on add():\n    n += 1\non tick():\n    for i in range(100):\n        n += 1\n";
    let candidate = &parent[..parent.find("on tick").unwrap()];
    let (before, mut after, _) = judge(parent, parent, &[], Objective::Instructions);
    let limits = Limits::default();
    let old = program(parent);
    let workload = Workload::derive(&old, ALL, limits, &[], 7);
    let found = measure(&program(candidate), ALL, limits, &workload, &[]);
    assert!(found.cost.total * 2 < before.cost.total);
    after = Metrics {
        parent_tests: after.parent_tests.take(),
        ..found
    };
    let rules = Rules {
        behaviour_may_change: true,
    };
    let verdict = compare_with(Objective::Instructions, rules, &before, &after);
    assert!(
        rejected(&verdict).contains("less of the workload"),
        "{verdict:?}"
    );
}
