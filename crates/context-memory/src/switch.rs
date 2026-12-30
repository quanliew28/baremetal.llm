//! What changing the configuration of a running session costs, and the steps
//! that do it without losing the old state on the way.
//!
//! See `docs/phase61/CONTRACTS.md`.

use compute::kv::KvCodec;

use crate::caps::{validate, HostFacts};
use crate::config::{AttentionPolicy, ContextConfig, KvPrecision, ModelGeometry, RetrievalPolicy};
use crate::estimate::minimum;
use crate::ContextError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionClass {
    /// Only the reading rules change.
    LiveCompatible,
    /// Stored state is rewritten in place of the old.
    CacheConversion,
    /// The tokens are run through the model again.
    HistoryReplay,
    /// The new mode starts empty.
    SessionRestart,
    Unsupported,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub class: TransitionClass,
    /// This switch gives up information the session holds now.
    pub lossy: bool,
    pub note: &'static str,
    /// Old and new state together while the switch runs.
    pub peak_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HistoryFacts {
    pub tokens: u64,
    /// The token ids are kept, so the history can be run again.
    pub replayable: bool,
    /// Tokens no tier holds any more.
    pub dropped: u64,
    /// Every token that left the window is in a page.
    pub pages_complete: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Full,
    Sliding,
    Paged,
}

fn shape(c: &ContextConfig) -> Shape {
    if c.retrieval != RetrievalPolicy::Disabled {
        Shape::Paged
    } else if c.attention == AttentionPolicy::Sliding {
        Shape::Sliding
    } else {
        Shape::Full
    }
}

/// Larger is more exact. `Native` is a float type.
fn precision(p: KvPrecision) -> u8 {
    match p {
        KvPrecision::Q4 => 0,
        KvPrecision::Q8 => 1,
        KvPrecision::F16 => 2,
        KvPrecision::Native => 3,
        KvPrecision::F32 => 4,
    }
}

type Verdict = (TransitionClass, bool, &'static str);
use TransitionClass::{
    CacheConversion, HistoryReplay, LiveCompatible, SessionRestart, Unsupported,
};

fn replay_or(h: &HistoryFacts, note: &'static str, otherwise: &'static str) -> Verdict {
    if h.replayable {
        (HistoryReplay, false, note)
    } else {
        (Unsupported, false, otherwise)
    }
}

fn classify(
    from: &ContextConfig,
    to: &ContextConfig,
    g: &ModelGeometry,
    h: &HistoryFacts,
) -> Verdict {
    let (a, b) = (shape(from), shape(to));
    let (p, q) = (&from.params, &to.params);
    let window_tokens = u64::from(q.sinks) + u64::from(q.window);
    let less_precise =
        precision(to.key) < precision(from.key) || precision(to.value) < precision(from.value);
    let more_precise =
        precision(to.key) > precision(from.key) || precision(to.value) > precision(from.value);

    if h.tokens == 0 {
        return (LiveCompatible, false, "there is no history yet");
    }
    let same_layout = a == b
        && from.key == to.key
        && from.value == to.value
        && from.storage == to.storage
        && p.sinks == q.sinks
        // A full cache is one allocation of the requested size.
        && if a == Shape::Full {
            p.requested_tokens == q.requested_tokens
        } else {
            p.window == q.window && p.page_tokens == q.page_tokens
        };
    if same_layout {
        return (LiveCompatible, false, "stored state stays as it is");
    }
    // Everything the session ever saw is still held token by token.
    let exact = h.dropped == 0
        && match a {
            Shape::Full => true,
            Shape::Sliding => h.tokens <= u64::from(p.sinks) + u64::from(p.window),
            Shape::Paged => h.pages_complete,
        };

    if a != Shape::Full && p.sinks != q.sinks {
        return if h.replayable {
            (
                HistoryReplay,
                false,
                "the pinned first tokens change, so the history runs again",
            )
        } else {
            (
                SessionRestart,
                true,
                "the pinned first tokens change and the history cannot run again",
            )
        };
    }

    match b {
        Shape::Full => {
            if h.tokens > q.requested_tokens || h.tokens > u64::from(g.native_context) {
                (Unsupported, false, "the history does not fit a full cache")
            } else if !exact {
                replay_or(
                    h,
                    "the history runs again because exact rows are missing",
                    "exact rows are missing and the history cannot run again",
                )
            } else if less_precise {
                (CacheConversion, true, "rows are converted to fewer bits")
            } else if more_precise {
                (
                    CacheConversion,
                    false,
                    "rows are converted, but precision lost earlier does not come back",
                )
            } else {
                (CacheConversion, false, "rows are copied into one cache")
            }
        }
        Shape::Sliding => {
            let lossy = h.tokens > window_tokens || less_precise;
            if lossy {
                (
                    CacheConversion,
                    true,
                    "only the first and latest tokens are kept",
                )
            } else {
                (CacheConversion, false, "all tokens fit the window")
            }
        }
        Shape::Paged => {
            if !exact && h.replayable {
                (
                    HistoryReplay,
                    false,
                    "the history runs again to fill the pages",
                )
            } else if !exact {
                (
                    CacheConversion,
                    false,
                    "rows still held move to pages; dropped text stays lost",
                )
            } else if less_precise {
                (CacheConversion, true, "rows move to pages with fewer bits")
            } else if more_precise {
                (
                    CacheConversion,
                    false,
                    "rows move to pages, but precision lost earlier does not come back",
                )
            } else {
                (CacheConversion, false, "rows move to pages")
            }
        }
    }
}

/// Never fails: a target that cannot run is `Unsupported` with the reason.
/// `host.free_ram` is what is free beside the running session.
pub fn plan(
    from: &ContextConfig,
    to: &ContextConfig,
    geometry: &ModelGeometry,
    history: HistoryFacts,
    host: &HostFacts,
) -> Transition {
    // F32 is the larger native type, so the peak is not under-stated.
    let size = |c| minimum(c, geometry, KvCodec::F32).map(|e| e.resident);
    let peak = |live: bool| -> Option<u64> {
        if live {
            size(to).ok()
        } else {
            size(from).ok()?.checked_add(size(to).ok()?)
        }
    };
    let refused = |note| Transition {
        class: Unsupported,
        lossy: false,
        note,
        peak_bytes: 0,
    };
    if let Err(r) = validate(to, geometry, host) {
        return refused(r.reason);
    }
    let (class, lossy, note) = classify(from, to, geometry, &history);
    let Some(peak_bytes) = peak(class == LiveCompatible) else {
        return refused("the sizes are too large to compute");
    };
    Transition {
        class,
        lossy,
        note,
        peak_bytes,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchStep {
    Pause,
    Validate,
    Estimate,
    Preserve,
    Initialise,
    Convert,
    Check,
    Commit,
    Release,
}

/// One switch, step by step. The old state stays usable until `commit`
/// succeeds; `rollback` must cope with any step having stopped half way,
/// `pause` included.
pub trait SwitchSteps {
    fn pause(&mut self) -> Result<(), ContextError>;
    fn validate(&mut self) -> Result<(), ContextError>;
    fn estimate(&mut self) -> Result<(), ContextError>;
    fn preserve(&mut self) -> Result<(), ContextError>;
    fn initialise(&mut self) -> Result<(), ContextError>;
    fn convert(&mut self) -> Result<(), ContextError>;
    fn check(&mut self) -> Result<(), ContextError>;
    fn commit(&mut self) -> Result<(), ContextError>;
    /// Frees the old state and resumes.
    fn release(&mut self) -> Result<(), ContextError>;
    fn rollback(&mut self) -> Result<(), ContextError>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SwitchError {
    pub step: SwitchStep,
    pub error: ContextError,
    /// Set when going back failed too.
    pub rollback: Option<ContextError>,
}

/// A failure of `release` comes after the commit: the new state stays and no
/// rollback is run.
pub fn run_switch(steps: &mut dyn SwitchSteps) -> Result<(), SwitchError> {
    type Step = fn(&mut dyn SwitchSteps) -> Result<(), ContextError>;
    let before: [(SwitchStep, Step); 8] = [
        (SwitchStep::Pause, |s| s.pause()),
        (SwitchStep::Validate, |s| s.validate()),
        (SwitchStep::Estimate, |s| s.estimate()),
        (SwitchStep::Preserve, |s| s.preserve()),
        (SwitchStep::Initialise, |s| s.initialise()),
        (SwitchStep::Convert, |s| s.convert()),
        (SwitchStep::Check, |s| s.check()),
        (SwitchStep::Commit, |s| s.commit()),
    ];
    for (step, run) in before {
        if let Err(error) = run(steps) {
            return Err(SwitchError {
                step,
                error,
                rollback: steps.rollback().err(),
            });
        }
    }
    steps.release().map_err(|error| SwitchError {
        step: SwitchStep::Release,
        error,
        rollback: None,
    })
}
