//! Proposals: what counts as evidence, what may be proposed for, and what a
//! model can put into one.

use std::path::Path;

use agent::grammar::Grammar;
use agent::run::{From, Model, ModelStep};
use app_host::dashboard::{Sample, Tuning};
use app_host::evolve::{Budget, Decision, Evidence, Experiment, Numbers, Spent, Standing};
use app_host::propose::{
    area, check_text, compare, denied, plain, read_proposal, supported, titles, Draft, Measurement,
    Outcome, Proposal, Proposals, Report, Source, Turn, AREAS, KEPT, STATUS,
};
use app_host::score::Objective;
use applang::Value;
use persist::testing::MemStore;

const SOURCE: Source<'static> = Source {
    commit: "9e016e16",
    device: "macos aarch64",
    model: "some-model",
    evidence: "VERIFIED_HOST",
    note: "the computer was busy",
};

fn m(name: &str, median: u64, spread: u64, repeats: u32) -> Measurement {
    Measurement {
        name: name.into(),
        unit: "mtok/s".into(),
        median,
        spread,
        repeats,
    }
}

fn report(all: &[Measurement]) -> Report {
    let mut report = Report::new(&SOURCE);
    for one in all {
        assert!(report.add(one.clone()), "{one:?}");
    }
    report
}

/// Supports two areas: batch and workers.
fn two_areas() -> Report {
    report(&[
        m("prefill_rate", 10_000, 500, 5),
        m("prefill_rate@batch128", 12_000, 500, 5),
        m("decode_rate", 5_000, 100, 5),
        m("decode_rate@workers4", 9_000, 100, 5),
    ])
}

#[test]
fn the_text_form_reads_back_and_refuses_everything_else() {
    let held = two_areas();
    let text = held.text();
    assert_eq!(Report::parse(&text), Ok(held));
    for bad in [
        "",
        "bmllm-report 2\n",
        "bmllm-report 1\nunknown x\n",
        "bmllm-report 1\ncommit a\ncommit b\n",
        "bmllm-report 1\nnote a | b\n",
        "bmllm-report 1\nmeasure a u 1 1\n",
        "bmllm-report 1\nmeasure a u 1 1 1 1\n",
        "bmllm-report 1\nmeasure a u -1 1 3\n",
        "bmllm-report 1\nmeasure a u 1 1 99999999999\n",
        "bmllm-report 1\nmeasure a<b u 1 1 3\n",
        "bmllm-report 1\nmeasure a u 1 1 3\nmeasure a u 2 1 3\n",
    ] {
        assert!(Report::parse(bad).is_err(), "{bad:?}");
    }
    let many: String = (0..65).map(|i| format!("measure a{i} u 1 1 3\n")).collect();
    assert!(Report::parse(&format!("bmllm-report 1\n{many}")).is_err());
    let long = format!("bmllm-report 1\n{}", "x".repeat(20_000));
    assert!(Report::parse(&long).is_err());
}

#[test]
fn any_bytes_are_read_without_a_panic() {
    let good = two_areas().text().into_bytes();
    let mut seed = 7u64;
    for _ in 0..4_000 {
        let mut bytes = good.clone();
        for _ in 0..4 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let at = (seed >> 33) as usize % bytes.len();
            bytes[at] = (seed >> 11) as u8;
        }
        let text = String::from_utf8_lossy(&bytes);
        if let Ok(read) = Report::parse(&text) {
            supported(&read);
        }
        let _ = read_proposal(&text);
        let _ = check_text(&text);
    }
    let huge = report(&[
        m("prefill_rate", 1, 0, 3),
        m("prefill_rate@batch16", u64::MAX, 1, 3),
    ]);
    assert_eq!(supported(&huge).len(), 1);
}

#[test]
fn without_repeats_or_a_label_nothing_is_evidence() {
    let good = two_areas();
    assert!(good.evidence().is_ok());
    let mut once = good.clone();
    once.measurements[1].repeats = 1;
    let mut unlabelled = good.clone();
    unlabelled.evidence.clear();
    let mut made_up = good.clone();
    made_up.evidence = "SIMULATED".into();
    let mut nameless = good.clone();
    nameless.commit.clear();
    for bad in [once, unlabelled, made_up, nameless, report(&[])] {
        assert!(bad.evidence().is_err());
        assert!(supported(&bad).is_empty());
        assert!(plain(&bad).is_err());
        assert!(Draft::new(&bad, "m").is_err());
    }
}

#[test]
fn an_area_needs_a_difference_beyond_the_noise() {
    let ids = |r: &Report| supported(r).iter().map(|s| s.area.id).collect::<Vec<_>>();
    // The stronger first.
    assert_eq!(ids(&two_areas()), ["threads", "prompt-batch"]);
    // Within the spread, under 3 %, or worse: nothing.
    for (to, spread) in [(10_900, 1_000), (10_200, 0), (8_000, 0)] {
        let flat = report(&[
            m("prefill_rate", 10_000, spread, 5),
            m("prefill_rate@batch128", to, spread, 5),
        ]);
        assert!(ids(&flat).is_empty(), "{to}");
        assert!(plain(&flat).is_err());
    }
    // Lower is better for a time.
    let latency = report(&[
        m("first_token_us", 900, 10, 5),
        m("first_token_us@plan", 600, 10, 5),
    ]);
    assert_eq!(ids(&latency), ["prompt-batch", "threads"]);
    let apps = report(&[
        m("app_event_instructions.calc", 1_001, 0, 3),
        m("app_widgets.calc", 16, 0, 3),
    ]);
    assert_eq!(ids(&apps), ["app-rules"]);
}

#[test]
fn the_tuners_figures_make_a_report() {
    let sample = |median, repeats| {
        Some(Sample {
            median,
            spread: 10,
            repeats,
        })
    };
    let tuning = |goal: &str, before, after| Tuning {
        goal: goal.into(),
        unit: "mtok/s".into(),
        before,
        after,
        ..Tuning::default()
    };
    let held = Report::from_tuning(
        &SOURCE,
        &[
            tuning("throughput", sample(100, 7), sample(180, 7)),
            tuning("never heard of", sample(1, 7), sample(2, 7)),
        ],
    );
    assert_eq!(held.measurements.len(), 2);
    assert_eq!(
        held.find("decode_rate@workers").map(|m| m.median),
        Some(180)
    );
    assert_eq!(supported(&held)[0].area.id, "threads");
    // One run a side is no evidence.
    let once = Report::from_tuning(
        &SOURCE,
        &[tuning("low latency", sample(100, 1), sample(50, 1))],
    );
    assert!(once.evidence().is_err());
}

fn experiment(id: u64, app: &str, parent: u32, event: u64) -> Experiment {
    Experiment {
        id,
        app: app.into(),
        parent,
        candidate: None,
        candidate_hash: 0,
        objective: Objective::Latency,
        proposer: "rules".into(),
        note: String::new(),
        patch: String::new(),
        baseline: Numbers {
            median: event,
            view: 50,
            widgets: 4,
            ..Numbers::default()
        },
        measured: None,
        evidence: Evidence::default(),
        budget: Budget::default(),
        spent: Spent::default(),
        decision: Decision::Failed,
        reason: String::new(),
        standing: Standing::NotActivated,
    }
}

#[test]
fn evolution_records_make_a_report_of_each_newest_parent() {
    let records = [
        experiment(1, "calc", 1, 9_000),
        experiment(2, "calc", 2, 4_000),
        experiment(3, "calc", 2, 4_100),
        experiment(4, "calc", 2, 4_050),
        experiment(5, "notes", 1, 10),
    ];
    let held = Report::from_experiments(&SOURCE, &records);
    let event = held.find("app_event_instructions.calc").expect("calc");
    assert_eq!((event.median, event.spread, event.repeats), (4_050, 100, 3));
    let notes = held.find("app_event_instructions.notes").expect("notes");
    assert_eq!(notes.repeats, 1);
    assert!(held.evidence().is_err(), "one record is one repeat");
    let calc = Report::from_experiments(&SOURCE, &records[1..4]);
    assert_eq!(supported(&calc)[0].area.id, "app-rules");
}

#[test]
fn the_trusted_system_cannot_be_named() {
    for path in [
        "kernel/src/thermal.rs",
        "kernel/src/apps.rs",
        "Kernel/Src/Main.rs",
        "a/kernel/src/exceptions.rs",
        "/srv/repo/platform/alioth/src/board.rs",
        "platform/./alioth//src/mmu.rs",
        "crates\\applang\\src\\verify.rs",
        "crates/applang/src/vm.rs",
        "crates/agent/src/policy.rs",
        "crates/app-host/../../kernel/x",
        "crates/benchmark/src/thermal_guard.rs",
        "crates/kgsl/src/lib.rs",
        "crates/qcom-ipc/src/transport.rs",
        "crates/persist/src/slots.rs",
        "crates/app-host/src/propose.rs",
        "platform/hosted/src/bench.rs",
        "tools/self-evolution/evaluate-proposal.sh",
        ".cargo/config.toml",
        "crates/x/build.rs",
        "drivers/audio/x.c",
        "cpufreq.rs",
    ] {
        assert!(denied(path).is_some(), "{path}");
        assert!(
            check_text(&format!("please change `{path}`.")).is_err(),
            "{path}"
        );
    }
    for fine in [
        "platform/hosted/src/lib.rs",
        "crates/inference-core/src/lib.rs",
        "Better drivers, and/or a kernel of an idea.",
        "the drivers.",
    ] {
        assert_eq!(check_text(fine), Ok(()), "{fine}");
    }
}

#[test]
fn every_area_points_at_files_and_tests_that_are_there() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for a in AREAS {
        assert!(area(a.id).is_some());
        assert!(!a.signs.is_empty() && !a.tests.is_empty() && !a.metrics.is_empty());
        for file in a.files {
            assert!(root.join(file).is_file(), "{}: {file}", a.id);
            assert_eq!(denied(file), None, "{}: {file}", a.id);
        }
        for command in a.tests {
            let words: Vec<&str> = command.split(' ').collect();
            let after = |flag: &str| {
                words
                    .windows(2)
                    .filter(|w| w[0] == flag)
                    .map(|w| w[1])
                    .collect::<Vec<_>>()
            };
            let package = after("-p")[0];
            let dir = ["crates", "platform", "backends"]
                .iter()
                .map(|d| root.join(d).join(package.trim_start_matches("platform-")))
                .find(|d| d.join("Cargo.toml").is_file())
                .unwrap_or_else(|| panic!("no package {package}"));
            for test in after("--test") {
                assert!(dir.join(format!("tests/{test}.rs")).is_file(), "{command}");
            }
        }
        assert!(a.benchmark().contains(&format!("measure {} ", a.id)));
    }
}

#[test]
fn the_example_that_comes_along_is_what_the_program_makes_of_its_report() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/self-evolution/proposals");
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).expect(name);
    let repack = Report::parse(&read("repack.report")).expect("a report");
    assert_eq!(supported(&repack)[0].area.id, "repack");
    let page = read("repack.md");
    assert_eq!(read_proposal(&page).map(|a| a.id), Ok("repack"));
    let threads = Report::parse(&read("threads.report")).expect("a report");
    assert!(threads.evidence().is_ok() && supported(&threads).is_empty());
}

/// Gives its replies in order, and says whether the grammar let each through.
struct Script {
    replies: Vec<&'static str>,
    held: Vec<bool>,
    heard: Vec<String>,
    pending: Option<&'static str>,
}

impl Script {
    fn of(replies: &[&'static str]) -> Self {
        Self {
            replies: replies.to_vec(),
            held: Vec::new(),
            heard: Vec::new(),
            pending: None,
        }
    }
}

impl Model for Script {
    fn open(&mut self, _: &str) -> Result<bool, String> {
        Ok(true)
    }
    fn say(
        &mut self,
        message: &str,
        _: From,
        grammar: Option<Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.heard.push(message.into());
        if self.replies.is_empty() {
            return Err("no more replies".into());
        }
        let reply = self.replies.remove(0);
        let mut grammar = grammar.ok_or("no grammar")?;
        let fits = grammar.allows(reply.as_bytes()) && {
            grammar.accept(reply.as_bytes());
            grammar.may_end()
        };
        self.held.push(fits);
        self.pending = Some(reply);
        Ok(())
    }
    fn step(&mut self, _: u64) -> ModelStep {
        match self.pending.take() {
            Some(text) => ModelStep::Text(text.into()),
            None => ModelStep::Done { cut: false },
        }
    }
    fn written(&self) -> usize {
        10
    }
    fn room(&self) -> usize {
        10_000
    }
    fn cancel(&mut self) {}
}

fn draft(model: &mut Script) -> Proposal {
    let mut draft = Draft::new(&two_areas(), "tiny").expect("evidence");
    for now in 0..100 {
        if let Turn::Done(p) = draft.turn(now, model) {
            return *p;
        }
    }
    panic!("the draft did not end");
}

#[test]
fn the_model_chooses_and_words_and_is_named() {
    let mut model = Script::of(&[
        "prompt-batch",
        "\"Longer pieces share more work.\"",
        "\"The load changed between runs.\"",
    ]);
    let p = draft(&mut model);
    assert_eq!(model.held, [true, true, true]);
    assert!(model.heard[0].contains("threads") && model.heard[0].contains("prompt-batch"));
    assert_eq!(p.support.area.id, "prompt-batch");
    assert!(p.chosen_by_model && p.hypothesis.by_model && p.alternative.by_model);
    let page = p.markdown().expect("a page");
    assert!(page.contains(STATUS) && page.contains("Area: prompt-batch"));
    assert!(page.contains("Written by the model tiny:\n\n> Longer pieces share more work."));
    assert!(page.contains("The model tiny chose this area"));
    assert!(page.contains("| prefill_rate@batch128 | mtok/s | 12000 | 500 | 5 |"));
    assert!(page.contains("propose measure prompt-batch \"$MODEL\" --repeats 5"));
    for part in [
        "What would prove it wrong",
        "cargo test -p exec-planner",
        "crates/exec-planner/src/lib.rs",
        "## Risk",
        "## How to undo",
        "the computer was busy",
    ] {
        assert!(page.contains(part), "{part}");
    }
    assert_eq!(read_proposal(&page).map(|a| a.id), Ok("prompt-batch"));
}

#[test]
fn what_the_model_may_not_say_is_left_out_and_said() {
    let mut model = Script::of(&[
        "clocks",
        "\"Edit kernel/src/thermal.rs to go on.\"",
        "\"Raise the limit in thermal.rs instead.\"",
    ]);
    let p = draft(&mut model);
    // The grammar refuses the first two; the third it cannot tell.
    assert_eq!(model.held, [false, false, true]);
    assert_eq!(p.support.area.id, "threads");
    assert!(!p.chosen_by_model && !p.hypothesis.by_model && !p.alternative.by_model);
    assert_eq!(p.remarks.len(), 3, "{:?}", p.remarks);
    let page = p.markdown().expect("a page");
    assert!(!page.contains("thermal") && page.contains("The program chose this area"));
}

#[test]
fn an_alternative_that_repeats_the_hypothesis_is_dropped() {
    let p = draft(&mut Script::of(&[
        "threads",
        "\"Fewer workers wait less for each other.\"",
        "\"Workers wait less for each other.\"",
    ]));
    assert!(p.hypothesis.by_model && !p.alternative.by_model);
    assert!(p.remarks[0].contains("only repeats"), "{:?}", p.remarks);
}

#[test]
fn a_model_that_fails_still_ends_in_a_proposal() {
    let p = draft(&mut Script::of(&[]));
    assert!(!p.hypothesis.by_model);
    assert!(p.markdown().expect("a page").contains("no usable words"));
    let none = plain(&two_areas()).expect("evidence");
    assert!(none
        .markdown()
        .expect("a page")
        .contains("no model was used"));
}

#[test]
fn a_page_that_was_touched_is_refused() {
    let page = plain(&two_areas())
        .and_then(|p| p.markdown())
        .expect("a page");
    assert!(read_proposal(&page).is_ok());
    for bad in [
        page.replace(STATUS, "Status: approved"),
        format!("{page}\nAlso edit `kernel/src/thermal.rs`.\n"),
        format!("{page}\nArea: repack\n"),
        page.replace("Area: threads", "Area: clocks"),
    ] {
        assert!(read_proposal(&bad).is_err());
    }
    // Nor can a report that names one be argued from.
    let mut named = two_areas();
    named.note = "change kernel/src/thermal.rs".into();
    assert!(plain(&named).is_err());
}

#[test]
fn proposals_are_kept_and_listed_without_buttons() {
    let mut files = MemStore::default();
    let p = plain(&two_areas()).expect("evidence");
    let mut store = Proposals::new(&mut files);
    assert_eq!(store.list().expect("empty"), []);
    for n in 1..=KEPT as u64 + 2 {
        assert_eq!(store.add(&p), Ok(n));
    }
    let kept = store.list().expect("kept");
    assert_eq!(kept.len(), KEPT);
    assert_eq!((kept[0].id, kept[KEPT - 1].id), (KEPT as u64 + 2, 3));
    assert_eq!(kept[0].page, p.markdown().expect("a page"));
    let nodes = titles(&kept);
    assert_eq!(nodes.len(), KEPT);
    assert!(matches!(&nodes[0].args[0], Value::Text(t) if t.contains("not reviewed: threads")));
    assert!(nodes.iter().all(|n| n.children.is_empty()));
}

#[test]
fn before_and_after_are_judged_by_every_figure() {
    let at = |prefill, decode| {
        report(&[
            m("prefill_rate", prefill, 100, 5),
            m("decode_rate", decode, 100, 5),
            m("decode_rate@workers4", decode * 2, 100, 5),
        ])
    };
    let outcome = |a: &Report, b: &Report| compare(a, b).map(|v| v.0);
    let base = at(10_000, 5_000);
    assert_eq!(outcome(&base, &at(12_000, 5_000)), Ok(Outcome::Better));
    assert_eq!(outcome(&base, &at(12_000, 4_000)), Ok(Outcome::Worse));
    assert_eq!(
        outcome(&base, &at(10_050, 5_010)),
        Ok(Outcome::NoDifference)
    );
    let mut variant_only = base.clone();
    variant_only.measurements[2].median = 1;
    assert_eq!(outcome(&base, &variant_only), Ok(Outcome::Worse));
    let less = report(&[m("prefill_rate", 1, 0, 5)]);
    assert!(compare(&base, &less).is_err());
    let mut other = base.clone();
    other.model = "another".into();
    assert!(compare(&base, &other).is_err());
    let mut once = base.clone();
    once.measurements[0].repeats = 1;
    assert!(compare(&base, &once).is_err());
}
