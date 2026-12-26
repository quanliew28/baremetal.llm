//! The figures of a dashboard, as views of the widgets apps use.
//!
//! [`overview`], [`experiment`] and [`history`] read only the [`State`] given
//! to them. What is not known is shown as "unknown", never as 0. The only
//! buttons approve, decline, cancel and take back; each is an [`Act`] for the
//! launcher. See `docs/self-evolution/DASHBOARD.md`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::system::Facts;
use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;

use crate::evolve::{Decision, Experiment, Progress, Stage, Standing};
use crate::experience::{clean, Experience};
use crate::manager::Manager;
use crate::model::{AppId, Origin, MAX_APPS, MAX_VERSIONS};

/// Experiments listed in the history, the newest.
pub const MAX_HISTORY: usize = 20;
/// Benchmarks and tuning records shown, the first of each.
pub const MAX_MEASURES: usize = 8;
/// Lines of a change shown.
pub const MAX_PATCH_LINES: usize = 40;
const MAX_LINE: usize = 160;
const UNKNOWN: &str = "unknown";

#[derive(Clone, Debug, PartialEq)]
pub struct VersionLine {
    pub number: u32,
    pub origin: Origin,
    pub passed: u32,
    pub tests: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AppLine {
    pub id: AppId,
    pub name: String,
    /// The one in use.
    pub version: u32,
    /// In a few words, e.g. "on trial".
    pub state: String,
    /// The version "take back" would go to.
    pub previous: Option<u32>,
    pub versions: Vec<VersionLine>,
}

/// The lines of the apps there are. A version that cannot be read is left out
/// of its app's list.
pub fn apps(manager: &mut Manager<'_>) -> Vec<AppLine> {
    let manifests: Vec<_> = manager.list().to_vec();
    manifests
        .into_iter()
        .map(|m| {
            let state = if m.quarantined {
                "stopped for failures"
            } else if m.probation {
                "on trial"
            } else if manager.front() == Some(&m.id) {
                "in front"
            } else if manager.is_open(&m.id) {
                "open"
            } else {
                "ready"
            };
            let versions = manager.versions(&m.id).unwrap_or_default();
            let versions = versions.iter().map(|v| {
                let t = v.tested;
                let passed = u32::from(t.own_passed) + u32::from(t.trusted_passed);
                VersionLine {
                    number: v.number,
                    origin: v.origin,
                    passed,
                    tests: passed + u32::from(t.own_failed) + u32::from(t.trusted_failed),
                }
            });
            AppLine {
                versions: versions.collect(),
                previous: manager.previous(&m.id),
                state: String::from(state),
                version: m.active,
                name: m.name,
                id: m.id,
            }
        })
        .collect()
}

/// A repeated measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub median: u64,
    /// Longest minus shortest, or the platform's measure of it.
    pub spread: u64,
    pub repeats: u32,
}

/// The last run of a benchmark, and the one before if there is one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Benchmark {
    pub name: String,
    pub unit: String,
    pub before: Option<Sample>,
    pub after: Option<Sample>,
}

/// One comparison of the tuner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tuning {
    pub goal: String,
    pub unit: String,
    pub before: Option<Sample>,
    pub after: Option<Sample>,
    pub decision: String,
    pub reason: String,
}

/// The evolution session there is.
#[derive(Clone, Debug)]
pub struct Session {
    pub app: AppId,
    pub progress: Progress,
    /// Set while it waits for the user.
    pub proposal: Option<Experiment>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub entries: usize,
    pub worked: usize,
    pub failed: usize,
}

impl Counts {
    pub fn of(experience: &Experience) -> Self {
        let worked = experience.entries().iter().filter(|e| e.worked).count();
        Self {
            entries: experience.len(),
            worked,
            failed: experience.len() - worked,
        }
    }
}

/// Times of an experiment's two sides, if the platform measured them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Times {
    pub experiment: u64,
    pub before: Sample,
    pub after: Sample,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Storage {
    pub used: Option<u64>,
    pub total: Option<u64>,
}

/// What there is to show. `None` means not known.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub apps: Option<Vec<AppLine>>,
    pub session: Option<Session>,
    pub experience: Option<Counts>,
    /// Oldest first, as [`crate::evolve::Records::list`] gives them.
    pub experiments: Option<Vec<Experiment>>,
    pub times: Vec<Times>,
    pub benchmarks: Option<Vec<Benchmark>>,
    pub tuning: Option<Vec<Tuning>>,
    /// Memory, temperature and battery.
    pub facts: Option<Facts>,
    pub storage: Storage,
}

/// What a button asks the launcher to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// The waiting proposal, which is this experiment.
    Approve(u64),
    Decline(u64),
    /// The session under way.
    Cancel,
    /// Go back to the version before.
    TakeBack(AppId),
}

/// A view; a button's handler number is its place in `acts`.
#[derive(Debug, Default)]
pub struct Page {
    pub nodes: Vec<Node>,
    pub acts: Vec<Act>,
}

fn node(widget: Widget, mut args: Vec<Value>, children: Vec<Node>) -> Node {
    let want = WIDGETS.get(widget as usize).map_or(0, |w| w.params.len());
    args.resize(want, Value::None);
    Node {
        widget,
        args,
        children,
        line: 0,
    }
}

/// One line. What came from an app or a model is data: it is cleaned.
fn line(words: &str) -> Node {
    let words = clean(words, MAX_LINE);
    node(Widget::Text, Vec::from([Value::text(&words)]), Vec::new())
}

fn card(title: &str, children: Vec<Node>) -> Node {
    let title = Value::text(&clean(title, MAX_LINE));
    node(Widget::Card, Vec::from([title]), children)
}

impl Page {
    fn button(&mut self, label: &str, act: Act) -> Node {
        let at = i64::try_from(self.acts.len()).unwrap_or(0);
        self.acts.push(act);
        let args = Vec::from([Value::text(label), Value::Int(at)]);
        node(Widget::Button, args, Vec::new())
    }
}

fn known<T: ToString>(value: Option<T>) -> String {
    value.map_or_else(|| String::from(UNKNOWN), |v| v.to_string())
}

fn megabytes(bytes: Option<u64>) -> String {
    bytes.map_or_else(
        || String::from(UNKNOWN),
        |b| format!("{} MB", b / 1_000_000),
    )
}

fn degrees(millicelsius: Option<i32>) -> String {
    millicelsius.map_or_else(
        || String::from(UNKNOWN),
        |t| {
            let tenths = t.div_euclid(100);
            format!("{}.{} C", tenths.div_euclid(10), tenths.rem_euclid(10))
        },
    )
}

fn sample(s: Option<Sample>, unit: &str) -> String {
    match s {
        Some(s) => format!(
            "{} {unit}, spread {}, {} repeats",
            s.median, s.spread, s.repeats
        ),
        None => String::from(UNKNOWN),
    }
}

fn decision(d: Decision) -> &'static str {
    match d {
        Decision::Promoted => "promoted",
        Decision::Eligible => "better, left as a finding",
        Decision::Proposed => "waits for you",
        Decision::Rejected => "rejected",
        Decision::Declined => "declined by you",
        Decision::Failed => "no candidate",
    }
}

fn standing(s: Standing) -> &'static str {
    match s {
        Standing::NotActivated => "not activated",
        Standing::Probation => "on trial",
        Standing::Proven => "proven",
        Standing::Superseded => "replaced by a newer one",
        Standing::TakenBack => "taken back",
    }
}

fn running(stage: Stage) -> bool {
    !matches!(stage, Stage::Idle | Stage::Finished)
}

/// The proposal that waits, if one does.
fn waiting(state: &State) -> Option<&Experiment> {
    let session = state.session.as_ref()?;
    match session.progress.stage {
        Stage::Waiting => session.proposal.as_ref(),
        _ => None,
    }
}

fn session_card(page: &mut Page, state: &State) -> Node {
    let Some(session) = &state.session else {
        return card("Evolution", Vec::from([line("no session")]));
    };
    let p = &session.progress;
    let gain = p.gain.map(|g| format!("{g}%"));
    let mut children = Vec::from([
        line(&format!("app {}", session.app.as_str())),
        line(&p.words),
        line(&format!(
            "{} experiments, {} candidates, {} promoted, {} rejected",
            p.experiments, p.candidates, p.promoted, p.rejected
        )),
        line(&format!(
            "{} tokens, {} s, last gain {}",
            p.tokens,
            p.time_ns / 1_000_000_000,
            gain.unwrap_or_else(|| String::from(UNKNOWN))
        )),
    ]);
    if let Some(proposal) = waiting(state) {
        let id = proposal.id;
        children.push(line(&format!(
            "experiment {id} proposes: {}",
            proposal.note
        )));
        children.push(page.button("Approve", Act::Approve(id)));
        children.push(page.button("Decline", Act::Decline(id)));
    }
    if running(p.stage) {
        children.push(page.button("Cancel", Act::Cancel));
    }
    card("Evolution", children)
}

fn app_card(page: &mut Page, app: &AppLine) -> Node {
    let mut children = Vec::from([line(&format!("version {}, {}", app.version, app.state))]);
    for v in app.versions.iter().rev().take(MAX_VERSIONS) {
        let origin = match v.origin {
            Origin::Template => "template",
            Origin::Model => "local model",
            Origin::User => "you",
            Origin::Evolution => "improved",
            Origin::Fixture => "test",
        };
        children.push(line(&format!(
            "v{} by {origin}, {} of {} tests passed",
            v.number, v.passed, v.tests
        )));
    }
    if let Some(previous) = app.previous {
        let label = format!("Take back to version {previous}");
        children.push(page.button(&label, Act::TakeBack(app.id.clone())));
    }
    card(&app.name, children)
}

fn device_card(state: &State) -> Node {
    let facts = state.facts.as_ref();
    let memory = facts.map(|f| f.memory).unwrap_or_default();
    let battery = facts.and_then(|f| f.battery_percent).map(|b| {
        let charging = match facts.and_then(|f| f.charging) {
            Some(true) => "charging",
            Some(false) => "not charging",
            None => "charging unknown",
        };
        format!("{b}%, {charging}")
    });
    let cooling = facts.is_some_and(|f| f.cooling_down);
    let children = Vec::from([
        line(&format!(
            "memory free {} of {}; model {}, context {}",
            megabytes(memory.free),
            megabytes(memory.total),
            megabytes(memory.weights),
            megabytes(memory.context),
        )),
        line(&format!(
            "temperature {}{}",
            degrees(facts.and_then(|f| f.millicelsius)),
            if cooling { ", cooling down" } else { "" }
        )),
        line(&format!("battery {}", known(battery))),
        line(&format!(
            "storage used {} of {}",
            megabytes(state.storage.used),
            megabytes(state.storage.total)
        )),
    ]);
    card("Device", children)
}

fn measures_card(state: &State) -> Node {
    let mut children = Vec::new();
    match &state.benchmarks {
        None => children.push(line("benchmarks unknown")),
        Some(all) if all.is_empty() => children.push(line("no benchmarks")),
        Some(all) => {
            for b in all.iter().take(MAX_MEASURES) {
                children.push(line(&b.name));
                children.push(line(&format!("before {}", sample(b.before, &b.unit))));
                children.push(line(&format!("last {}", sample(b.after, &b.unit))));
            }
        }
    }
    match &state.tuning {
        None => children.push(line("tuning records unknown")),
        Some(all) if all.is_empty() => children.push(line("no tuning records")),
        Some(all) => {
            for t in all.iter().take(MAX_MEASURES) {
                children.push(line(&format!("tuning {}", t.goal)));
                children.push(line(&format!("before {}", sample(t.before, &t.unit))));
                children.push(line(&format!("after {}", sample(t.after, &t.unit))));
                children.push(line(&format!("{}: {}", t.decision, t.reason)));
            }
        }
    }
    card("Measurements", children)
}

/// The apps, the session, what is remembered, the measurements and the device.
pub fn overview(state: &State) -> Page {
    let mut page = Page::default();
    let session = session_card(&mut page, state);
    page.nodes.push(session);
    match &state.apps {
        None => page.nodes.push(line("apps unknown")),
        Some(apps) if apps.is_empty() => page.nodes.push(line("no apps")),
        Some(apps) => {
            for app in apps.iter().take(MAX_APPS) {
                let card = app_card(&mut page, app);
                page.nodes.push(card);
            }
        }
    }
    let experience = match state.experience {
        Some(c) => format!(
            "{} cases remembered: {} worked, {} failed",
            c.entries, c.worked, c.failed
        ),
        None => String::from("experience unknown"),
    };
    page.nodes
        .push(card("Experience", Vec::from([line(&experience)])));
    page.nodes.push(measures_card(state));
    page.nodes.push(device_card(state));
    page
}

/// One experiment: before and after, the decision and why. It is looked for in
/// the waiting proposal and then in the records.
pub fn experiment(state: &State, id: u64) -> Page {
    let mut page = Page::default();
    let proposal = waiting(state).filter(|e| e.id == id);
    let found = proposal.or_else(|| state.experiments.as_ref()?.iter().find(|e| e.id == id));
    let Some(e) = found else {
        page.nodes
            .push(line(&format!("experiment {id} is unknown")));
        return page;
    };
    let head = Vec::from([
        line(&format!(
            "app {}, from version {}, for {}",
            e.app,
            e.parent,
            e.objective.name()
        )),
        line(&format!("proposed by {}: {}", e.proposer, e.note)),
        line(&format!("decision: {}", decision(e.decision))),
        line(&format!("reason: {}", e.reason)),
        line(&format!(
            "version {}, {}",
            e.candidate
                .map_or_else(|| String::from("none"), |v| v.to_string()),
            standing(e.standing)
        )),
    ]);
    page.nodes.push(card(&format!("Experiment {id}"), head));

    let after = e.measured;
    let pair = |name: &str, before: u64, after: Option<u64>| {
        line(&format!("{name}: {before} -> {}", known(after)))
    };
    let b = e.baseline;
    let mut counted = Vec::from([
        line("counted, not timed: the same on every run"),
        pair(
            "longest event, instructions",
            b.worst,
            after.map(|a| a.worst),
        ),
        pair(
            "median event, instructions",
            b.median,
            after.map(|a| a.median),
        ),
        pair("all instructions", b.total, after.map(|a| a.total)),
        pair("view instructions", b.view, after.map(|a| a.view)),
        pair(
            "most bytes held",
            b.peak_memory,
            after.map(|a| a.peak_memory),
        ),
        pair("widgets", b.widgets, after.map(|a| a.widgets)),
        pair("bytecode bytes", b.bytecode, after.map(|a| a.bytecode)),
        pair("bytes asked of the model", b.asked, after.map(|a| a.asked)),
    ]);
    let t = e.evidence.tested;
    counted.push(line(&format!(
        "tests: own {} passed, {} failed; trusted {} passed, {} failed; parent's {} run, {} missing",
        t.own_passed,
        t.own_failed,
        t.trusted_passed,
        t.trusted_failed,
        e.evidence.parent_run,
        e.evidence.parent_missing
    )));
    page.nodes.push(card("Before and after", counted));

    let times = state.times.iter().find(|t| t.experiment == id);
    let timed = Vec::from([
        line(&format!("before {}", sample(times.map(|t| t.before), "ns"))),
        line(&format!("after {}", sample(times.map(|t| t.after), "ns"))),
    ]);
    page.nodes.push(card("Measured time", timed));

    if !e.patch.is_empty() {
        let mut lines: Vec<Node> = e.patch.lines().take(MAX_PATCH_LINES).map(line).collect();
        if e.patch.lines().nth(MAX_PATCH_LINES).is_some() {
            lines.push(line("more lines are not shown"));
        }
        page.nodes.push(card("Change", lines));
    }
    if proposal.is_some() {
        let approve = page.button("Approve", Act::Approve(id));
        let decline = page.button("Decline", Act::Decline(id));
        let cancel = page.button("Cancel", Act::Cancel);
        page.nodes.extend([approve, decline, cancel]);
    }
    // Only while this experiment's version is the one in use.
    let app = state.apps.iter().flatten().find(|a| a.id.as_str() == e.app);
    if let Some(app) = app {
        if e.candidate == Some(app.version) && app.previous.is_some() {
            let button = page.button("Take back", Act::TakeBack(app.id.clone()));
            page.nodes.push(button);
        }
    }
    page
}

/// The experiments, newest first.
pub fn history(state: &State) -> Page {
    let mut page = Page::default();
    let Some(all) = &state.experiments else {
        page.nodes.push(line("history unknown"));
        return page;
    };
    if all.is_empty() {
        page.nodes.push(line("no experiments yet"));
    }
    for e in all.iter().rev().take(MAX_HISTORY) {
        let children = Vec::from([
            line(&format!(
                "{} for {}: {}",
                e.app,
                e.objective.name(),
                decision(e.decision)
            )),
            line(&e.reason),
            line(standing(e.standing)),
        ]);
        page.nodes
            .push(card(&format!("Experiment {}", e.id), children));
    }
    if all.len() > MAX_HISTORY {
        let older = all.len() - MAX_HISTORY;
        page.nodes.push(line(&format!("{older} older not shown")));
    }
    page
}
