use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::Cell;

use exec_planner::Battery;

use super::*;
use crate::app::AppConfig;
use crate::engine::{EngineError, EngineStats, EngineStep, NullBenchRunner, NullEngine};
use crate::storage::RamHost;

/// Writes `token + 1`; each step takes the time given for its workers.
struct Fake {
    pool: usize,
    workers: usize,
    ns: [u64; 8],
    /// Workers under which the tokens differ.
    wrong: Option<usize>,
    clock: Rc<Cell<u64>>,
    open: bool,
    feeds: u64,
    applied: Option<usize>,
}

impl Fake {
    fn new(ns: [u64; 8]) -> Self {
        Fake {
            pool: 4,
            workers: 4,
            ns,
            wrong: None,
            clock: Rc::default(),
            open: false,
            feeds: 0,
            applied: None,
        }
    }
}

impl Engine for Fake {
    fn start(&mut self, _: &str, _: u64) -> Result<(), EngineError> {
        Ok(())
    }
    fn step(&mut self, _: u64) -> EngineStep {
        EngineStep::Idle
    }
    fn cancel(&mut self) {}
    fn reset(&mut self) {}
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
    fn tune_shape(&self) -> Option<TuneShape> {
        Some(TuneShape {
            pool_workers: self.pool,
            workers: self.workers,
            layers: 2,
            hidden: 8,
            vocab: 100,
            weight_bytes: 1000,
        })
    }
    fn tune_tokens(&self, _: &str, _: usize) -> Option<Vec<u32>> {
        Some(vec![1, 2, 3])
    }
    fn tune_open(&mut self, _: usize) -> bool {
        self.open = true;
        true
    }
    fn tune_feed(&mut self, token: u32, workers: usize) -> Option<u32> {
        assert!(self.open);
        self.feeds += 1;
        self.clock.set(self.clock.get() + self.ns[workers - 1]);
        Some(token + 1 + u32::from(self.wrong == Some(workers)))
    }
    fn tune_close(&mut self) {
        self.open = false;
    }
    fn tune_apply(&mut self, workers: Option<usize>) {
        self.applied = workers;
    }
}

fn names(model: &str) -> Names {
    Names {
        device: "test".into(),
        cpu: "4".into(),
        model: model.into(),
        quantization: "q".into(),
        kernels: "k".into(),
        runtime: "r".into(),
    }
}

fn quiet() -> Readings {
    Readings {
        quiet_ms: Some(1_000_000),
        replying: Some(false),
        downloading: Some(false),
        temp_mc: Some(30_000),
        stop_mc: Some(65_000),
        cooling: Some(false),
        battery: Battery::Absent,
        free_bytes: Some(1 << 30),
        watchdog_late: Some(false),
    }
}

fn tuning(engine: &mut Fake) -> Tuning {
    Tuning::new(engine, names("m"), Policy::default(), &Stored::default())
}

/// Turns until it is over; every turn runs one token at most.
fn run(tuning: &mut Tuning, engine: &mut Fake) -> Vec<String> {
    let mut lines = Vec::new();
    for turn in 0..100_000u64 {
        let clock = engine.clock.clone();
        let before = engine.feeds;
        lines.append(&mut tuning.turn(engine, &quiet(), turn, &mut || clock.get()));
        assert!(engine.feeds <= before + 1);
        if matches!(tuning.stage, Stage::Over(_)) {
            return lines;
        }
    }
    panic!("not finished: {lines:?}");
}

/// Two workers are twice as fast as any other count.
const TWO_IS_BEST: [u64; 8] = [2000, 1000, 2000, 2000, 2000, 2000, 2000, 2000];

#[test]
fn a_faster_plan_is_applied_and_stored() {
    let mut engine = Fake::new(TWO_IS_BEST);
    let mut t = tuning(&mut engine);
    let lines = run(&mut t, &mut engine);
    assert_eq!(engine.applied, Some(2));
    assert!(!engine.open);
    assert!(lines
        .iter()
        .any(|l| l.starts_with("result write_workers=4->2 tok_s=500000.000+-0.000->1000000.000")));
    assert!(lines.iter().any(|l| l.starts_with("experiment ")));
    let stored = t.take_save().unwrap();
    assert!(t.take_save().is_none());

    // The next boot uses it without measuring; another model does not.
    let mut next = Fake::new(TWO_IS_BEST);
    let kept = Tuning::new(&mut next, names("m"), Policy::default(), &stored);
    assert_eq!((next.applied, next.feeds), (Some(2), 0));
    assert!(kept.status().contains("stored write_workers=2"));
    assert!(kept.status().contains("throughput (short)"), "its record");
    let mut other = Fake::new(TWO_IS_BEST);
    Tuning::new(&mut other, names("another"), Policy::default(), &stored);
    assert_eq!(other.applied, None);
}

#[test]
fn equal_speeds_are_no_gain() {
    let mut engine = Fake::new([1000; 8]);
    let mut t = tuning(&mut engine);
    let lines = run(&mut t, &mut engine);
    assert_eq!(engine.applied, None);
    assert!(lines.iter().any(|l| l == "result no gain write_workers=4"));
}

#[test]
fn a_faster_plan_with_other_tokens_is_refused() {
    let mut engine = Fake::new(TWO_IS_BEST);
    engine.wrong = Some(2);
    let mut t = tuning(&mut engine);
    let lines = run(&mut t, &mut engine);
    assert_eq!(engine.applied, None);
    assert!(lines
        .iter()
        .any(|l| l.starts_with("refused write_workers=2")));
    let stored = t.take_save().unwrap();
    let refused = decode_refused(&stored.refused, &names("m").identity()).unwrap();
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0].decode_workers, 2);
}

#[test]
fn activity_ends_the_work_before_another_token() {
    let mut engine = Fake::new(TWO_IS_BEST);
    let mut t = tuning(&mut engine);
    let clock = engine.clock.clone();
    for turn in 0..40 {
        t.turn(&mut engine, &quiet(), turn, &mut || clock.get());
    }
    assert!(t.is_running() && engine.open);
    let fed = engine.feeds;
    let busy = Readings {
        quiet_ms: Some(0),
        ..quiet()
    };
    let lines = t.turn(&mut engine, &busy, 40, &mut || clock.get());
    assert_eq!(engine.feeds, fed);
    assert!(!engine.open && !t.is_running());
    assert!(lines
        .iter()
        .any(|l| l.starts_with(&format!("paused tokens={fed} "))));
    for turn in 41..60 {
        t.turn(&mut engine, &busy, turn, &mut || clock.get());
    }
    assert_eq!(engine.feeds, fed);
    let lines = t.turn(&mut engine, &quiet(), 60, &mut || clock.get());
    assert!(lines.contains(&format!("resume tokens={fed}")));
    assert_eq!(engine.feeds, fed + 1);
    // And it still ends as it would have.
    run(&mut t, &mut engine);
    assert_eq!(engine.applied, Some(2));
}

#[test]
fn a_missing_reading_means_no_tuning() {
    for readings in [
        Readings {
            temp_mc: None,
            ..quiet()
        },
        Readings {
            battery: Battery::Unknown,
            ..quiet()
        },
        Readings {
            temp_mc: Some(50_000),
            ..quiet()
        },
    ] {
        let mut engine = Fake::new(TWO_IS_BEST);
        let mut t = tuning(&mut engine);
        for turn in 0..50 {
            t.turn(&mut engine, &readings, turn, &mut || 0);
        }
        assert_eq!(engine.feeds, 0);
    }
}

#[test]
fn workers_set_by_hand_win_and_off_stops() {
    let mut engine = Fake::new(TWO_IS_BEST);
    engine.workers = 3;
    let mut t = tuning(&mut engine);
    t.turn(&mut engine, &quiet(), 0, &mut || 0);
    assert_eq!((engine.feeds, engine.applied), (0, None));
    assert!(t.status().contains("set by hand"));

    let mut engine = Fake::new(TWO_IS_BEST);
    let mut t = tuning(&mut engine);
    t.turn(&mut engine, &quiet(), 0, &mut || 0);
    t.stop(&mut engine);
    t.turn(&mut engine, &quiet(), 1, &mut || 0);
    assert_eq!(engine.feeds, 1);
    assert!(!engine.open);
    assert!(t.status().starts_with("tuning: off"));
}

#[test]
fn worker_counts_stay_below_the_pool() {
    assert_eq!(candidates(8), [4, 6, 7, 2, 1]);
    assert_eq!(candidates(4), [2, 3, 1]);
    assert_eq!(candidates(2), [1]);
    assert!(candidates(1).is_empty());
}

struct Disk(persist::RamStore);

impl crate::storage::StoreHost for Disk {
    fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn storage_api::FileStore)) -> bool {
        f(&mut persist::SlotStore::new(&mut self.0));
        true
    }
}

#[test]
fn a_tuning_is_kept_where_there_is_storage() {
    let info = platform_api::PlatformInfo {
        device: "test",
        boot_env: platform_api::BootEnvironment::QemuVirt,
        cpu_features: Default::default(),
        cpu_count: 4,
        ram_total_bytes: None,
    };
    let mut config = AppConfig::new(info, Box::new(NullEngine), Box::new(NullBenchRunner));
    config.store_host = Some(Box::new(RamHost::new()));
    let mut app = App::new(config);
    let stored = Stored {
        profile: vec![1, 2],
        refused: vec![3],
        log: vec![4],
    };
    // In memory: kept for this run, and said so.
    assert!(!app.tune_save(&stored));
    assert_eq!(app.tune_load().profile, [1, 2]);

    // As on a disk, twice, with the second in place of the first.
    app.cfg.store_host = Some(Box::new(Disk(persist::RamStore::new(1 << 20))));
    assert!(app.tune_load().profile.is_empty());
    assert!(app.tune_save(&Stored::default()));
    assert!(app.tune_save(&stored));
    let back = app.tune_load();
    assert_eq!(
        (back.profile, back.refused, back.log),
        (vec![1, 2], vec![3], vec![4])
    );

    app.set_guest_command("tune");
    app.set_guest_command("apps");
    app.ask_for_guest("apps", "clock");
    assert_eq!(app.take_tune_command(), None);
    assert_eq!(app.take_guest_request(), Some(("apps", "clock".into())));
    app.ask_for_guest("tune", "off");
    assert_eq!(app.take_tune_command().as_deref(), Some("off"));
    assert_eq!(app.take_guest_request(), None);
}

#[test]
fn sustained_measurements_stop_on_heating_and_keep_profiles_separate() {
    let mut engine = Fake::new(TWO_IS_BEST);
    let mut t = Tuning::with_sustained(
        &mut engine,
        names("m"),
        Policy::default(),
        &Stored::default(),
        true,
    );
    let mut readings = quiet();
    readings.temp_mc = Some(30000);
    t.turn(&mut engine, &readings, 0, &mut || 0);
    assert!(engine.open);
    readings.temp_mc = Some(32000);
    t.turn(&mut engine, &readings, 1, &mut || 0);
    assert!(!engine.open && t.take_save().is_none());
    assert!(t.status().contains("temperature rose"));
    let mut t = Tuning::with_sustained(
        &mut engine,
        names("m"),
        Policy::default(),
        &Stored::default(),
        true,
    );
    run(&mut t, &mut engine);
    let stored = t.take_save().unwrap();
    let mut next = Fake::new(TWO_IS_BEST);
    Tuning::new(&mut next, names("m"), Policy::default(), &stored);
    assert_eq!(next.applied, None);
    Tuning::with_sustained(&mut next, names("m"), Policy::default(), &stored, true);
    assert_eq!(next.applied, Some(2));
}
