mod policy_common;
use context_memory::config::*;
use context_memory::switch::*;
use context_memory::ContextError;
use policy_common::*;

use TransitionClass::*;

fn facts(tokens: u64) -> HistoryFacts {
    HistoryFacts {
        tokens,
        replayable: true,
        pages_complete: true,
        ..HistoryFacts::default()
    }
}

fn go(from: ContextPreset, to: ContextPreset, h: HistoryFacts) -> Transition {
    plan(
        &config(from, 4096),
        &config(to, 4096),
        &geometry(),
        h,
        &host(),
    )
}

use ContextPreset::{FullKv, HorizonKv, Hybrid, QuantizedKv, SlidingWindow};

#[test]
fn precision_and_migration() {
    let down = go(FullKv, QuantizedKv, facts(2000));
    assert_eq!((down.class, down.lossy), (CacheConversion, true));
    assert!(down.peak_bytes > 0);
    let mut f16 = config(FullKv, 4096);
    (f16.key, f16.value) = (KvPrecision::F16, KvPrecision::F16);
    let up = plan(
        &config(QuantizedKv, 4096),
        &f16,
        &geometry(),
        facts(2000),
        &host(),
    );
    assert_eq!(up.class, CacheConversion);
    assert!(up.note.contains("does not come back"));
    assert_eq!(go(FullKv, HorizonKv, facts(2000)).class, CacheConversion);
    assert_eq!(go(FullKv, FullKv, facts(2000)).class, LiveCompatible);
    let bigger = config(FullKv, 8000);
    let t = plan(
        &config(FullKv, 4096),
        &bigger,
        &geometry(),
        facts(2000),
        &host(),
    );
    assert_eq!((t.class, t.lossy), (CacheConversion, false));
}

#[test]
fn horizon_to_full_needs_pages_room_and_context() {
    assert_eq!(go(HorizonKv, FullKv, facts(2000)).class, CacheConversion);
    let holes = HistoryFacts {
        pages_complete: false,
        ..facts(2000)
    };
    assert_eq!(go(HorizonKv, FullKv, holes).class, HistoryReplay);
    let lost = HistoryFacts {
        replayable: false,
        ..holes
    };
    assert_eq!(go(HorizonKv, FullKv, lost).class, Unsupported);
    assert_eq!(go(HorizonKv, FullKv, facts(5000)).class, Unsupported);
}

#[test]
fn hybrid_goes_back_like_horizon() {
    assert_eq!(go(HorizonKv, Hybrid, facts(2000)).class, LiveCompatible);
    assert_eq!(go(Hybrid, FullKv, facts(2000)).class, CacheConversion);
    let lost = HistoryFacts {
        pages_complete: false,
        replayable: false,
        ..facts(2000)
    };
    assert_eq!(go(Hybrid, FullKv, lost).class, Unsupported);
}

#[test]
fn sliding_loses_and_cannot_return() {
    let t = go(FullKv, SlidingWindow, facts(2000));
    assert!(t.lossy);
    let gone = HistoryFacts {
        replayable: false,
        dropped: 500,
        ..facts(2000)
    };
    assert_eq!(go(SlidingWindow, FullKv, gone).class, Unsupported);
    let mut to = config(HorizonKv, 4096);
    to.params.sinks = 8;
    let t = plan(&config(HorizonKv, 4096), &to, &geometry(), gone, &host());
    assert_eq!((t.class, t.lossy), (SessionRestart, true));
}

#[test]
fn a_target_that_cannot_run_is_unsupported() {
    let t = plan(
        &config(FullKv, 4096),
        &config(FullKv, 9000),
        &geometry(),
        facts(10),
        &host(),
    );
    assert_eq!(t.class, Unsupported);
    assert!(!t.note.is_empty());
}

const ORDER: [SwitchStep; 9] = [
    SwitchStep::Pause,
    SwitchStep::Validate,
    SwitchStep::Estimate,
    SwitchStep::Preserve,
    SwitchStep::Initialise,
    SwitchStep::Convert,
    SwitchStep::Check,
    SwitchStep::Commit,
    SwitchStep::Release,
];

struct Scripted {
    fail: Option<SwitchStep>,
    rollback_fails: bool,
    ran: Vec<SwitchStep>,
    rollbacks: u32,
}

impl Scripted {
    fn step(&mut self, s: SwitchStep) -> Result<(), ContextError> {
        self.ran.push(s);
        if self.fail == Some(s) {
            Err(ContextError::Invalid("scripted"))
        } else {
            Ok(())
        }
    }
}

macro_rules! steps {
    ($($f:ident $v:ident),+) => {
        impl SwitchSteps for Scripted {
            $(fn $f(&mut self) -> Result<(), ContextError> { self.step(SwitchStep::$v) })+
            fn rollback(&mut self) -> Result<(), ContextError> {
                self.rollbacks += 1;
                if self.rollback_fails { Err(ContextError::AllocFailed) } else { Ok(()) }
            }
        }
    };
}
steps!(pause Pause, validate Validate, estimate Estimate, preserve Preserve,
    initialise Initialise, convert Convert, check Check, commit Commit, release Release);

#[test]
fn a_failure_at_each_step() {
    let script = |fail, rollback_fails| Scripted {
        fail,
        rollback_fails,
        ran: Vec::new(),
        rollbacks: 0,
    };
    let mut ok = script(None, false);
    assert_eq!(run_switch(&mut ok), Ok(()));
    assert_eq!((ok.ran.as_slice(), ok.rollbacks), (&ORDER[..], 0));
    for (i, step) in ORDER.into_iter().enumerate() {
        for rollback_fails in [false, true] {
            let mut s = script(Some(step), rollback_fails);
            let e = run_switch(&mut s).unwrap_err();
            let before_commit = step != SwitchStep::Release;
            assert_eq!(e.step, step);
            assert_eq!(e.error, ContextError::Invalid("scripted"));
            assert_eq!(s.ran, ORDER[..=i]);
            assert_eq!(s.rollbacks, u32::from(before_commit));
            assert_eq!(
                e.rollback,
                (before_commit && rollback_fails).then_some(ContextError::AllocFailed)
            );
        }
    }
}
