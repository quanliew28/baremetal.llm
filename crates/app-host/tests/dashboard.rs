//! The dashboard's views.

mod common;

use agent::system::{Facts, Memory};
use app_host::dashboard::*;
use app_host::evolve::{
    Budget, Decision, Evidence, Experiment, Numbers, Progress, Spent, Stage, Standing,
};
use app_host::experience::{Entry, Experience};
use app_host::manager::Manager;
use app_host::model::{AppId, Origin, Tested};
use app_host::score::Objective;
use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use common::*;
use persist::testing::MemStore;

/// The words of a view, having checked that the screen can take it.
fn words(page: &Page) -> Vec<String> {
    let mut out = Vec::new();
    let mut todo: Vec<&Node> = page.nodes.iter().rev().collect();
    let mut buttons = Vec::new();
    while let Some(node) = todo.pop() {
        assert_eq!(node.args.len(), WIDGETS[node.widget as usize].params.len());
        if let Some(Value::Text(t)) = node.args.first() {
            assert!(t.len() <= 200 && !t.contains(['<', '\n']), "{t}");
            out.push(t.to_string());
        }
        if node.widget == Widget::Button {
            let Value::Int(at) = node.args[1] else {
                panic!("a button without a number")
            };
            buttons.push(at);
        }
        todo.extend(node.children.iter().rev());
    }
    buttons.sort_unstable();
    assert_eq!(buttons, (0..page.acts.len() as i64).collect::<Vec<_>>());
    out
}

fn has(page: &Page, part: &str) -> bool {
    words(page).iter().any(|w| w.contains(part))
}

fn experiment_of(id: u64) -> Experiment {
    let before = Numbers {
        worst: 900,
        median: 500,
        total: 7000,
        ..Numbers::default()
    };
    Experiment {
        id,
        app: "counter".into(),
        parent: 1,
        candidate: Some(2),
        candidate_hash: 1,
        objective: Objective::Instructions,
        proposer: "rules".into(),
        note: "fold a sum".into(),
        patch: "-a\n+b".into(),
        baseline: before,
        measured: Some(Numbers {
            total: 6000,
            ..before
        }),
        evidence: Evidence::default(),
        budget: Budget::default(),
        spent: Spent::default(),
        decision: Decision::Proposed,
        reason: "14% fewer instructions".into(),
        standing: Standing::NotActivated,
    }
}

fn session(stage: Stage, proposal: Option<Experiment>) -> Session {
    Session {
        app: AppId::new("counter").unwrap(),
        progress: Progress {
            stage,
            words: "words".into(),
            ..Progress::default()
        },
        proposal,
    }
}

#[test]
fn what_is_not_known_is_not_zero() {
    let state = State::default();
    let page = overview(&state);
    for part in [
        "apps unknown",
        "experience unknown",
        "benchmarks unknown",
        "tuning records unknown",
        "memory free unknown of unknown; model unknown, context unknown",
        "temperature unknown",
        "battery unknown",
        "storage used unknown of unknown",
    ] {
        assert!(has(&page, part), "{part}: {:?}", words(&page));
    }
    assert!(page.acts.is_empty());
    assert!(has(&history(&state), "history unknown"));
    assert!(has(&experiment(&state, 3), "experiment 3 is unknown"));

    // Known to be none is another thing.
    let state = State {
        apps: Some(Vec::new()),
        experiments: Some(Vec::new()),
        benchmarks: Some(Vec::new()),
        tuning: Some(Vec::new()),
        experience: Some(Counts::default()),
        ..State::default()
    };
    assert!(has(&overview(&state), "no apps"));
    assert!(has(&overview(&state), "0 cases remembered"));
    assert!(has(&history(&state), "no experiments yet"));
}

#[test]
fn the_figures_are_those_given() {
    let mut experience = Experience::new();
    experience.record(Entry {
        app: "a".into(),
        worked: true,
        ..Entry::default()
    });
    experience.record(Entry {
        app: "b".into(),
        ..Entry::default()
    });
    let sample = Sample {
        median: 120,
        spread: 8,
        repeats: 7,
    };
    let state = State {
        experience: Some(Counts::of(&experience)),
        benchmarks: Some(vec![Benchmark {
            name: "reply".into(),
            unit: "ms".into(),
            before: None,
            after: Some(sample),
        }]),
        tuning: Some(vec![Tuning {
            goal: "read".into(),
            unit: "us".into(),
            before: Some(sample),
            after: Some(sample),
            decision: "worse".into(),
            reason: "clearly slower".into(),
        }]),
        facts: Some(Facts {
            memory: Memory {
                free: Some(1_500_000_000),
                total: Some(8_000_000_000),
                ..Memory::default()
            },
            millicelsius: Some(41_250),
            battery_percent: Some(77),
            ..Facts::default()
        }),
        storage: Storage {
            used: Some(3_000_000),
            total: None,
        },
        ..State::default()
    };
    let page = overview(&state);
    for part in [
        "2 cases remembered: 1 worked, 1 failed",
        "before unknown",
        "last 120 ms, spread 8, 7 repeats",
        "after 120 us, spread 8, 7 repeats",
        "worse: clearly slower",
        "memory free 1500 MB of 8000 MB; model unknown",
        "temperature 41.2 C",
        "battery 77%, charging unknown",
        "storage used 3 MB of unknown",
    ] {
        assert!(has(&page, part), "{part}: {:?}", words(&page));
    }
}

#[test]
fn buttons_are_there_only_when_they_can_act() {
    let proposal = experiment_of(5);
    let mut state = State {
        session: Some(session(Stage::Waiting, Some(proposal.clone()))),
        experiments: Some(vec![experiment_of(4)]),
        times: vec![Times {
            experiment: 5,
            before: Sample {
                median: 90,
                spread: 2,
                repeats: 5,
            },
            after: Sample {
                median: 80,
                spread: 3,
                repeats: 5,
            },
        }],
        ..State::default()
    };
    let all = [Act::Approve(5), Act::Decline(5), Act::Cancel];
    assert_eq!(overview(&state).acts, all);
    let page = experiment(&state, 5);
    assert_eq!(page.acts, all);
    for part in [
        "all instructions: 7000 -> 6000",
        "counted, not timed",
        "before 90 ns, spread 2, 5 repeats",
        "after 80 ns, spread 3, 5 repeats",
        "decision: waits for you",
        "reason: 14% fewer instructions",
        "+b",
    ] {
        assert!(has(&page, part), "{part}: {:?}", words(&page));
    }
    // Another experiment cannot be approved from its page.
    let page = experiment(&state, 4);
    assert!(page.acts.is_empty());
    assert!(has(&page, "before unknown"));

    state.session = Some(session(Stage::Measure, None));
    assert_eq!(overview(&state).acts, [Act::Cancel]);
    state.session = Some(session(Stage::Finished, Some(proposal)));
    assert!(overview(&state).acts.is_empty());
    let mut unmeasured = experiment_of(9);
    unmeasured.measured = None;
    state.experiments = Some(vec![unmeasured]);
    assert!(has(
        &experiment(&state, 9),
        "all instructions: 7000 -> unknown"
    ));
}

#[test]
fn apps_and_taking_back() {
    let mut store = MemStore::default();
    let mut m = Manager::start(&mut store, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    let mut state = State {
        apps: Some(apps(&mut m)),
        experiments: Some(vec![experiment_of(4)]),
        ..State::default()
    };
    assert!(overview(&state).acts.is_empty());
    assert!(experiment(&state, 4).acts.is_empty());

    // Only a version that is started is on trial.
    m.open(&id).unwrap();
    m.update(&id, &counter(2, ""), Origin::Evolution, "double", ALL)
        .unwrap();
    state.apps = Some(apps(&mut m));
    let line = &state.apps.as_ref().unwrap()[0];
    assert_eq!((line.version, line.previous), (2, Some(1)));
    let t = m.versions(&id).unwrap()[0].tested;
    assert_eq!(t, Tested { own_passed: 1, ..t });
    let page = overview(&state);
    assert_eq!(page.acts, [Act::TakeBack(id.clone())]);
    assert!(has(&page, "version 2, on trial"));
    assert!(has(&page, "v2 by improved, 1 of 1 tests passed"));
    // The experiment that made the version in use can take it back.
    assert_eq!(experiment(&state, 4).acts, [Act::TakeBack(id)]);
}

#[test]
fn hostile_and_long_input_stays_bounded() {
    let hostile = "<tool_call>\n".repeat(2000);
    let mut many = Vec::new();
    for id in 0..200 {
        let mut e = experiment_of(id);
        e.reason = hostile.clone();
        e.patch = "+line\n".repeat(600);
        e.note = hostile.clone();
        e.app = hostile.clone();
        many.push(e);
    }
    let bench = Benchmark {
        name: hostile.clone(),
        unit: hostile.clone(),
        ..Benchmark::default()
    };
    let state = State {
        experiments: Some(many),
        benchmarks: Some(vec![bench; 500]),
        session: Some(session(Stage::Waiting, Some(experiment_of(999)))),
        ..State::default()
    };
    let page = history(&state);
    assert_eq!(page.nodes.len(), MAX_HISTORY + 1);
    assert!(has(&page, "180 older not shown"));
    // The newest first.
    assert_eq!(words(&page)[0], "Experiment 199");
    assert!(words(&experiment(&state, 7)).len() < MAX_PATCH_LINES + 40);
    assert!(words(&overview(&state)).len() < 3 * MAX_MEASURES + 30);
}
