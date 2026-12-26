//! Which apps there are and which run: install, open, leave, return, close,
//! replace, take back, remove.
//!
//! [`Manager`] owns the manifests and at most [`MAX_OPEN`] running apps, one
//! of them in front. Only that one gets time, a slice for each
//! [`Manager::turn`]. A new version is tried aside, written, and then on
//! probation until it has proved itself; see `docs/self-evolution/`.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::program::{Event, Function, Op, Program, Use, MAX_STATES};
use applang::verify::{from_bytes, to_bytes, Invalid};
use applang::vm::{Entry, Host, Limits, Node, Run, Trap, Vm};
use applang::{compile, Diagnostic, Value};
use storage_api::FileStore;

use crate::model::{
    AppId, Facts, Health, Manifest, Origin, Tested, Version, API_VERSION, MAX_FAILURES, MAX_ID,
};
use crate::score::fnv;
use crate::store::{cut, encode_states, AppStore, Damaged, Quotas, StoreError, MAX_NOTE};
use crate::trial::{
    entered, examine, find_press, health, run_entry, trap_text, Script, States, Trial, TrustedTest,
    TEST_FUEL,
};

/// Apps with a running machine.
pub const MAX_OPEN: usize = 4;
/// Events waiting for one app.
pub const MAX_QUEUE: usize = 32;
/// Events of the user, or time in front, without a fault until a new version
/// is kept.
pub const PROBATION_EVENTS: u32 = 20;
pub const PROBATION_NS: u64 = 60 * 1_000_000_000;
const TICK_NS: u64 = 100_000_000;
const SAVE_NS: u64 = 1_000_000_000;
/// Until a view that trapped is tried again, while on probation.
const RETRY_NS: u64 = 1_000_000_000;
/// Time between two turns that counts as spent in front, at most.
const MAX_STEP_NS: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Of one app. Its memory is also held to an equal share of
    /// `total_memory`.
    pub limits: Limits,
    /// All open apps together.
    pub total_memory: usize,
    pub quotas: Quotas,
    /// Instructions everything tried for one new version may use together:
    /// its tests, the trusted ones, the carrying over of states and the health
    /// check. A version that needs more is refused. It bounds how long
    /// install, update and activate take.
    pub test_fuel: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            total_memory: 16 << 20,
            quotas: Quotas::default(),
            test_fuel: TEST_FUEL,
        }
    }
}

/// Where a new version is on its way in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Compile,
    /// The tests, aside.
    Trial,
    /// The states are carried over, aside.
    Migrate,
    /// The new version with the carried states, aside.
    Health,
    WriteVersion,
    WriteStates,
    /// From here on the new version is the app's.
    WriteManifest,
    /// The running app changes over.
    Swap,
    /// What nothing names is removed.
    Cleanup,
    /// Started for the first time and not yet proven.
    Probation,
    Committed,
    RolledBack,
}

pub const ACTIVATIONS: [Activation; 12] = [
    Activation::Compile,
    Activation::Trial,
    Activation::Migrate,
    Activation::Health,
    Activation::WriteVersion,
    Activation::WriteStates,
    Activation::WriteManifest,
    Activation::Swap,
    Activation::Cleanup,
    Activation::Probation,
    Activation::Committed,
    Activation::RolledBack,
];

/// Makes a step fail, for tests.
pub trait Faults {
    /// `true`: fail here.
    fn at(&mut self, step: Activation) -> bool;
}

#[derive(Debug)]
pub enum Error {
    /// The source is no program.
    Compile(Vec<Diagnostic>),
    /// Tried and found wanting; nothing was changed.
    Rejected(Box<Trial>),
    NotFound,
    /// Which quota.
    Full(&'static str),
    Damaged(String),
    /// Not started by itself; [`Manager::open_anyway`] does.
    Quarantined(String),
    Store(StoreError),
    /// A [`Faults`] said so.
    Injected(Activation),
}

impl From<StoreError> for Error {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::Full(what) => Self::Full(what),
            StoreError::NotFound => Self::NotFound,
            StoreError::Damaged(why) => Self::Damaged(why.to_string()),
            other => Self::Store(other),
        }
    }
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Compile(found) => match found.first() {
                Some(first) => write!(f, "{first}"),
                None => f.write_str("it does not compile"),
            },
            Self::Rejected(trial) => write!(
                f,
                "rejected: {}",
                trial.first_failure.as_deref().unwrap_or("a test failed")
            ),
            Self::NotFound => f.write_str("there is no such app or version"),
            Self::Full(what) => write!(f, "full: {what}"),
            Self::Damaged(why) => write!(f, "damaged: {why}"),
            Self::Quarantined(why) => write!(f, "not started: {why}"),
            Self::Store(error) => write!(f, "{error}"),
            Self::Injected(step) => write!(f, "failed on purpose at {step:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Installed {
    pub id: AppId,
    pub version: u32,
    pub trial: Trial,
}

/// Something to tell the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Notice {
    Trapped {
        id: AppId,
        what: String,
    },
    Committed {
        id: AppId,
        version: u32,
    },
    TakenBack {
        id: AppId,
        version: u32,
        why: String,
    },
    Quarantined {
        id: AppId,
        why: String,
    },
    SaveFailed {
        id: AppId,
        why: String,
    },
}

/// What a turn did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Changed {
    /// The view of the app in front was made anew.
    pub view: bool,
    pub notices: Vec<Notice>,
}

/// A version without its contents.
#[derive(Clone, Debug, PartialEq)]
pub struct VersionInfo {
    pub number: u32,
    pub parent: Option<u32>,
    pub origin: Origin,
    pub note: String,
    pub tested: Tested,
}

/// All that is kept of one version.
#[derive(Clone, Debug, PartialEq)]
pub struct Details {
    pub info: VersionInfo,
    /// Of the compiled program.
    pub code_hash: u64,
    /// What the program asks for.
    pub asks: Vec<Use>,
    /// `None` for a version written without them.
    pub facts: Option<Facts>,
    /// `None` if nothing was recorded or the record is lost.
    pub health: Option<Health>,
}

#[derive(Debug)]
enum Queued {
    /// The name of an event, so that it outlives a change of version.
    Event(String, Value),
    /// What `ask` or `fetch` gave back: an event, but not one of the user's.
    Reply(String, Value),
    Enter(String, Value),
}

impl Queued {
    fn is_tick(&self) -> bool {
        matches!(self, Self::Event(name, _) if name == "tick")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Running {
    Init,
    View,
    Event { tick: bool, user: bool },
}

#[derive(Debug)]
struct Open {
    id: AppId,
    version: u32,
    vm: Vm,
    /// Init has run and the kept states are in.
    ready: bool,
    running: Option<Running>,
    /// The event it is running, to run again if the version changes under it.
    current: Option<Queued>,
    restore: States,
    queue: VecDeque<Queued>,
    need_view: bool,
    /// Runs no more until reopened.
    halted: bool,
    fault: Option<String>,
    /// The last view trapped, so what is shown is from before.
    view_failed: bool,
    retry_ns: u64,
    /// Since it last came to the front: something the user did was run, and
    /// whether anything trapped.
    worked: bool,
    faulted: bool,
    next_tick: u64,
    /// Events of the user since the last fault.
    events: u32,
    front_ns: u64,
    last_ns: Option<u64>,
    saved: Vec<u8>,
    saved_ns: u64,
    used: u64,
    /// The states of the version before, to go back to.
    fallback: Option<(u32, States)>,
}

impl Open {
    fn persists(&self, granted: &[Use]) -> bool {
        persists(self.vm.program(), granted)
    }

    fn states(&self) -> States {
        if !self.ready {
            return self.restore.clone();
        }
        self.vm
            .program()
            .states
            .iter()
            .filter_map(|name| Some((name.clone(), self.vm.state(name)?.clone())))
            .collect()
    }

    fn has_tick(&self) -> bool {
        self.vm.program().events.iter().any(|e| e.name == "tick")
    }

    fn push(&mut self, item: Queued) -> bool {
        if self.queue.len() >= MAX_QUEUE {
            match self.queue.iter().position(Queued::is_tick) {
                Some(at) => {
                    self.queue.remove(at);
                }
                None => return false,
            }
        }
        self.queue.push_back(item);
        true
    }
}

fn persists(program: &Program, granted: &[Use]) -> bool {
    program.uses.contains(&Use::Storage) && granted.contains(&Use::Storage)
}

fn same_kind(old: &Value, new: &Value) -> bool {
    matches!(
        (old, new),
        (_, Value::None)
            | (Value::Bool(_), Value::Bool(_))
            | (
                Value::Int(_) | Value::Float(_),
                Value::Int(_) | Value::Float(_)
            )
            | (Value::Text(_), Value::Text(_))
            | (Value::List(_), Value::List(_))
            | (Value::Map(_), Value::Map(_))
    )
}

/// Which of `old` the new program keeps: same name and same kind as its own
/// first value.
fn carry(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    old: &States,
    trial: &mut Trial,
) -> Result<States, String> {
    if old.is_empty() {
        return Ok(Vec::new());
    }
    let mut vm = Vm::new(Rc::clone(program), granted, limits)
        .map_err(|e| format!("the program is refused: {e:?}"))?;
    let mut host = Script::default();
    run_entry(&mut vm, &mut host, Entry::Init, Value::None, trial).map_err(|t| trial.why(&t))?;
    Ok(old
        .iter()
        .filter(|(name, value)| vm.state(name).is_some_and(|new| same_kind(value, new)))
        .cloned()
        .collect())
}

/// Runs `migrate(old)` of the new program, if it has one, and puts what it
/// returns over the kept states.
fn migrate(
    program: &Rc<Program>,
    granted: &[Use],
    limits: Limits,
    old: &States,
    kept: &mut States,
    trial: &mut Trial,
) -> Result<(), String> {
    let Some(function) = program
        .functions
        .iter()
        .position(|f| f.name == "migrate" && f.params == 1)
    else {
        return Ok(());
    };
    if old.is_empty() {
        return Ok(());
    }
    // The machine gives no result of a function to its caller outside, so a
    // handler that stores it in a state is added to a copy.
    let mut copy = Program::clone(program);
    let slot = if copy.states.len() < MAX_STATES {
        copy.states.push(String::from("\u{1}migrated"));
        copy.states.len() - 1
    } else {
        0
    };
    let result = copy.states.get(slot).cloned().unwrap_or_default();
    let handler = copy.events.len() as u16;
    copy.events.push(Event {
        name: String::from("\u{1}migrate"),
        function: copy.functions.len() as u16,
    });
    copy.functions.push(Function {
        name: String::from("\u{1}migrate"),
        params: 1,
        locals: 1,
        stack: 2,
        code: Vec::from([
            Op::LoadLocal(0),
            Op::Call(function as u16),
            Op::StoreState(slot as u8),
            Op::None,
            Op::Return,
        ]),
        lines: alloc::vec![0; 5],
    });
    let mut vm = Vm::new(Rc::new(copy), granted, limits)
        .map_err(|e| format!("migrate cannot run: {e:?}"))?;
    let mut host = Script::default();
    run_entry(&mut vm, &mut host, Entry::Init, Value::None, trial)
        .map_err(|t| format!("migrate: {}", trial.why(&t)))?;
    for (index, name) in program.states.iter().enumerate() {
        if let Some((_, value)) = kept.iter().find(|k| k.0 == *name) {
            if !vm.set_state(index, value.clone()) {
                return Err(format!("the kept state \"{name}\" does not fit"));
            }
        }
    }
    let map = old
        .iter()
        .map(|(name, value)| (Rc::from(name.as_str()), value.clone()))
        .collect();
    let argument = Value::Map(Rc::new(map));
    run_entry(&mut vm, &mut host, Entry::Event(handler), argument, trial)
        .map_err(|t| format!("migrate: {}", trial.why(&t)))?;
    let Some(Value::Map(map)) = vm.state(&result) else {
        return Err(String::from("migrate must return a map of states"));
    };
    for (key, value) in map.iter() {
        let name: &str = key;
        if !program.states.iter().any(|s| s == name) {
            return Err(format!(
                "migrate returned \"{}\", which is no state",
                cut(name, 40)
            ));
        }
        match kept.iter_mut().find(|k| k.0 == name) {
            Some(entry) => entry.1 = value.clone(),
            None => kept.push((name.to_string(), value.clone())),
        }
    }
    Ok(())
}

/// The version's program: its bytecode, or its source compiled again if the
/// bytecode is of another machine.
fn program_of(version: &Version) -> Result<Rc<Program>, Error> {
    match from_bytes(&version.bytecode) {
        Ok(program) => Ok(Rc::new(program)),
        Err(Invalid::Version(_)) => compile(&version.source)
            .map(Rc::new)
            .map_err(Error::Compile),
        Err(error) => Err(Error::Damaged(format!("bytecode: {error:?}"))),
    }
}

/// What is to become the next version of an app.
struct Candidate {
    program: Rc<Program>,
    version: Version,
    /// Kept already: `version.number` names it.
    stored: bool,
    granted: Vec<Use>,
}

/// The phone's apps. Every method is bounded; the ones that install or
/// replace also run the tests.
pub struct Manager<'a> {
    files: &'a mut dyn FileStore,
    config: Config,
    apps: Vec<Manifest>,
    damaged: Vec<Damaged>,
    repairs: Vec<String>,
    open: Vec<Open>,
    front: Option<AppId>,
    trusted: Vec<(AppId, Vec<TrustedTest>)>,
    /// Apps whose saved trusted tests cannot be read, and why.
    unverified: Vec<(AppId, String)>,
    time: Option<u64>,
    /// The record of each app's versions, as last written.
    records: Vec<(AppId, Vec<Health>)>,
    reasons: Vec<(AppId, String)>,
    notices: Vec<Notice>,
    faults: Option<Box<dyn Faults>>,
    step: Option<Activation>,
    uses: u64,
}

impl core::fmt::Debug for Manager<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Manager")
            .field("apps", &self.apps.len())
            .field("front", &self.front)
            .finish_non_exhaustive()
    }
}

fn store<'b>(files: &'b mut dyn FileStore, quotas: Quotas) -> AppStore<'b> {
    AppStore::with_quotas(files, quotas)
}

impl<'a> Manager<'a> {
    /// Puts the store in order, counts a failure for every version that was
    /// started and never proved itself, and opens nothing.
    pub fn start(files: &'a mut dyn FileStore, mut config: Config) -> Result<Self, Error> {
        // Held to what the store's format can keep.
        config.quotas = store(files, config.quotas).quotas();
        let recovery = store(files, config.quotas).recover()?;
        let mut manager = Self {
            files,
            config,
            apps: recovery.apps,
            damaged: recovery.damaged,
            repairs: recovery.actions,
            open: Vec::new(),
            front: None,
            trusted: Vec::new(),
            unverified: Vec::new(),
            time: None,
            records: Vec::new(),
            reasons: Vec::new(),
            notices: Vec::new(),
            faults: None,
            step: None,
            uses: 0,
        };
        manager.load_trusted()?;
        let ids: Vec<AppId> = manager.apps.iter().map(|m| m.id.clone()).collect();
        for id in ids {
            // A record that cannot be read is started anew.
            let record = store(manager.files, manager.config.quotas)
                .read_health(&id)
                .unwrap_or_default();
            manager.records.push((id.clone(), record));
            let Ok(mut manifest) = manager.manifest(&id).cloned() else {
                continue;
            };
            if manifest.quarantined {
                manager.reason(&id, String::from("it failed too often"));
            } else if manifest.probation {
                manifest.failures = manifest.failures.saturating_add(1);
                manager.keep(manifest.clone());
                manager.note_health(&id, manifest.active, |h| {
                    h.failures = h.failures.saturating_add(1);
                });
                if manifest.failures >= MAX_FAILURES {
                    manager.give_up(&id, "it was never seen to work");
                }
            }
        }
        Ok(manager)
    }

    /// For tests: which steps are to fail.
    pub fn set_faults(&mut self, faults: Box<dyn Faults>) {
        self.faults = Some(faults);
    }

    /// The last step a new version reached.
    pub fn last_step(&self) -> Option<Activation> {
        self.step
    }

    /// Tests the app cannot see, run on every new version of it. Saved apart
    /// from its versions; only this and [`Self::save_trusted`] write them. A
    /// failure to save is a [`Notice::SaveFailed`] at the next turn.
    pub fn set_trusted(&mut self, id: &AppId, tests: Vec<TrustedTest>) {
        if let Err(error) = self.save_trusted(id, tests) {
            self.notices.push(Notice::SaveFailed {
                id: id.clone(),
                why: format!("the trusted tests: {error}"),
            });
        }
    }

    /// As [`Self::set_trusted`], telling whether they were saved. They hold
    /// for this run even if not.
    pub fn save_trusted(&mut self, id: &AppId, tests: Vec<TrustedTest>) -> Result<(), Error> {
        let saved = store(self.files, self.config.quotas).write_trusted(id, &tests);
        self.trusted.retain(|t| t.0 != *id);
        self.trusted.push((id.clone(), tests));
        saved?;
        self.unverified.retain(|u| u.0 != *id);
        Ok(())
    }

    /// Why the app counts as not verified: its saved trusted tests cannot be
    /// read. It then takes no change from the evolution, until trusted tests
    /// are set again.
    pub fn unverified(&self, id: &AppId) -> Option<&str> {
        self.unverified
            .iter()
            .find(|u| u.0 == *id)
            .map(|u| u.1.as_str())
    }

    /// The time, in seconds since 1970, to record with what happens from now.
    pub fn set_time(&mut self, unix_seconds: Option<u64>) {
        self.time = unix_seconds;
    }

    fn load_trusted(&mut self) -> Result<(), Error> {
        let quotas = self.config.quotas;
        for id in store(self.files, quotas).trusted_ids()? {
            match store(self.files, quotas).read_trusted(&id) {
                Ok(Some(tests)) => self.trusted.push((id, tests)),
                Ok(None) => {}
                Err(error @ (StoreError::Damaged(_) | StoreError::Newer(_))) => {
                    let why = format!("the trusted tests are {error}");
                    self.repairs.push(format!("{}: {why}", id.as_str()));
                    self.unverified.push((id, why));
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    /// Changes the record of one version. Entries of versions no longer kept
    /// are dropped.
    fn note_health(&mut self, id: &AppId, number: u32, change: impl FnOnce(&mut Health)) {
        let Ok(kept) = self.manifest(id).map(|m| m.versions.clone()) else {
            return;
        };
        let quotas = self.config.quotas;
        let mut all = match self.records.iter().position(|r| r.0 == *id) {
            Some(at) => self.records.swap_remove(at).1,
            None => Vec::new(),
        };
        all.retain(|h| kept.contains(&h.number));
        if !all.iter().any(|h| h.number == number) {
            all.push(Health {
                number,
                ..Health::default()
            });
        }
        if let Some(entry) = all.iter_mut().find(|h| h.number == number) {
            change(entry);
        }
        if let Err(error) = store(self.files, quotas).write_health(id, &all) {
            self.notices.push(Notice::SaveFailed {
                id: id.clone(),
                why: format!("the version's record: {error}"),
            });
        }
        self.records.push((id.clone(), all));
    }

    fn record(&self, id: &AppId, number: u32) -> Option<&Health> {
        let all = &self.records.iter().find(|r| r.0 == *id)?.1;
        all.iter().find(|h| h.number == number)
    }

    /// It passed a probation and was not left for an earlier one since.
    fn proven(&self, m: &Manifest, number: u32) -> bool {
        let record = self.record(&m.id, number);
        !record.is_some_and(|h| h.taken_back)
            && (m.good == Some(number) || record.is_some_and(|h| h.proven))
    }

    fn note_activation(&mut self, id: &AppId, number: u32, replaced: Option<u32>) {
        let time = self.time;
        self.note_health(id, number, |h| {
            h.activations = h.activations.saturating_add(1);
            h.activated = time;
            h.replaced = replaced;
            h.taken_back = false;
        });
    }

    /// Records which experiment made a version.
    pub fn link_experiment(
        &mut self,
        id: &AppId,
        number: u32,
        experiment: u64,
    ) -> Result<(), Error> {
        if !self.manifest(id)?.versions.contains(&number) {
            return Err(Error::NotFound);
        }
        self.note_health(id, number, |h| h.experiment = Some(experiment));
        Ok(())
    }

    /// All that is kept of one version.
    pub fn details(&mut self, id: &AppId, number: u32) -> Result<Details, Error> {
        if !self.manifest(id)?.versions.contains(&number) {
            return Err(Error::NotFound);
        }
        let quotas = self.config.quotas;
        let (version, facts) = store(self.files, quotas).read_version_with(id, number)?;
        let health = store(self.files, quotas)
            .read_health(id)
            .unwrap_or_default()
            .into_iter()
            .find(|h| h.number == number);
        let asks = program_of(&version)?.uses.clone();
        Ok(Details {
            code_hash: fnv(&version.bytecode),
            asks,
            facts,
            health,
            info: VersionInfo {
                number: version.number,
                parent: version.parent,
                origin: version.origin,
                note: version.note,
                tested: version.tested,
            },
        })
    }

    fn facts(&self, granted: &[Use], trial: &Trial) -> Facts {
        let limits = self.limits();
        Facts {
            created: self.time,
            permissions: granted.to_vec(),
            fuel: limits.fuel,
            memory: limits.memory as u64,
            calls: u32::try_from(limits.calls).unwrap_or(u32::MAX),
            spent: trial.spent,
            peak_memory: trial.peak_memory as u64,
            widgets: u32::try_from(trial.widgets).unwrap_or(u32::MAX),
        }
    }

    /// The store, for records kept beside the apps. `apps/` is the manager's.
    pub fn files(&mut self) -> &mut dyn FileStore {
        &mut *self.files
    }

    pub fn list(&self) -> &[Manifest] {
        &self.apps
    }

    /// Apps whose files cannot be used.
    pub fn damaged(&self) -> &[Damaged] {
        &self.damaged
    }

    /// What was repaired at the start.
    pub fn repairs(&self) -> &[String] {
        &self.repairs
    }

    /// Why an app is halted or was taken back.
    pub fn trouble(&self, id: &AppId) -> Option<&str> {
        self.reasons
            .iter()
            .find(|r| r.0 == *id)
            .map(|r| r.1.as_str())
    }

    pub fn manifest(&self, id: &AppId) -> Result<&Manifest, Error> {
        self.apps
            .iter()
            .find(|m| m.id == *id)
            .ok_or(Error::NotFound)
    }

    pub fn version(&mut self, id: &AppId, number: u32) -> Result<Version, Error> {
        if !self.manifest(id)?.versions.contains(&number) {
            return Err(Error::NotFound);
        }
        Ok(store(self.files, self.config.quotas).read_version(id, number)?)
    }

    /// The kept versions, oldest first.
    pub fn versions(&mut self, id: &AppId) -> Result<Vec<VersionInfo>, Error> {
        let numbers = self.manifest(id)?.versions.clone();
        numbers
            .into_iter()
            .map(|n| {
                let v = self.version(id, n)?;
                Ok(VersionInfo {
                    number: v.number,
                    parent: v.parent,
                    origin: v.origin,
                    note: v.note,
                    tested: v.tested,
                })
            })
            .collect()
    }

    /// What one app is held to.
    pub fn limits(&self) -> Limits {
        let mut limits = self.config.limits;
        limits.memory = limits.memory.min(self.config.total_memory / MAX_OPEN);
        limits
    }

    /// The tests of [`Self::set_trusted`].
    pub fn trusted_of(&self, id: &AppId) -> Vec<TrustedTest> {
        self.trusted
            .iter()
            .find(|t| t.0 == *id)
            .map_or_else(Vec::new, |t| t.1.clone())
    }

    fn enter_step(&mut self, step: Activation) -> Result<(), Error> {
        self.step = Some(step);
        if self.faults.as_mut().is_some_and(|f| f.at(step)) {
            return Err(Error::Injected(step));
        }
        Ok(())
    }

    fn reason(&mut self, id: &AppId, why: String) {
        self.reasons.retain(|r| r.0 != *id);
        self.reasons.push((id.clone(), why));
    }

    /// Writes a manifest and holds it, also if the medium refuses.
    fn keep(&mut self, manifest: Manifest) {
        if let Err(error) = store(self.files, self.config.quotas).write_manifest(&manifest) {
            self.notices.push(Notice::SaveFailed {
                id: manifest.id.clone(),
                why: error.to_string(),
            });
        }
        self.remember(manifest);
    }

    fn remember(&mut self, manifest: Manifest) {
        match self.apps.iter_mut().find(|m| m.id == manifest.id) {
            Some(held) => *held = manifest,
            None => {
                self.apps.push(manifest);
                self.apps.sort_by(|a, b| a.id.cmp(&b.id));
            }
        }
    }

    fn tidy(&mut self, id: &AppId) {
        let Ok(manifest) = self.manifest(id).cloned() else {
            return;
        };
        // What stays behind is removed at the next start.
        let _ = store(self.files, self.config.quotas).tidy(&manifest);
    }

    // ---- making versions ----

    fn compile(&mut self, source: &str) -> Result<Rc<Program>, Error> {
        self.enter_step(Activation::Compile)?;
        compile(source).map(Rc::new).map_err(Error::Compile)
    }

    fn candidate(
        &self,
        program: Rc<Program>,
        source: &str,
        origin: Origin,
        note: &str,
        granted: &[Use],
    ) -> Result<Candidate, Error> {
        let bytecode = to_bytes(&program);
        if source.len().saturating_add(bytecode.len()) > self.config.quotas.version_bytes {
            return Err(Error::Full("the size of one version"));
        }
        let granted = program
            .uses
            .iter()
            .copied()
            .filter(|u| granted.contains(u))
            .collect();
        Ok(Candidate {
            program,
            version: Version {
                number: 1,
                parent: None,
                origin,
                source: source.to_string(),
                bytecode,
                tested: Tested::default(),
                note: cut(note, MAX_NOTE).to_string(),
            },
            stored: false,
            granted,
        })
    }

    fn taken(&self, id: &AppId) -> bool {
        self.apps.iter().any(|m| m.id == *id) || self.damaged.iter().any(|d| d.id == *id)
    }

    fn free_id(&self, name: &str) -> Result<AppId, Error> {
        let first = AppId::from_name(name);
        if !self.taken(&first) {
            return Ok(first);
        }
        for n in 2..=self.apps.len() + self.damaged.len() + 2 {
            let tail = format!("-{n}");
            let head = cut(first.as_str(), MAX_ID.saturating_sub(tail.len()));
            if let Some(id) = AppId::new(&format!("{head}{tail}")) {
                if !self.taken(&id) {
                    return Ok(id);
                }
            }
        }
        Err(Error::Full("apps of one name"))
    }

    /// Compiles, tests and stores. If an app has the id the name gives, this
    /// is its next version.
    pub fn install(
        &mut self,
        source: &str,
        origin: Origin,
        note: &str,
        granted: &[Use],
    ) -> Result<Installed, Error> {
        let program = self.compile(source)?;
        let id = AppId::from_name(&program.name);
        if self.apps.iter().any(|m| m.id == id) {
            let candidate = self.candidate(program, source, origin, note, granted)?;
            return self.replace(&id, candidate);
        }
        let candidate = self.candidate(program, source, origin, note, granted)?;
        self.add(candidate)
    }

    /// As [`Self::install`], but always a new app: a name that is taken gets
    /// a number behind its id.
    pub fn install_new(
        &mut self,
        source: &str,
        origin: Origin,
        note: &str,
        granted: &[Use],
    ) -> Result<Installed, Error> {
        let program = self.compile(source)?;
        let candidate = self.candidate(program, source, origin, note, granted)?;
        self.add(candidate)
    }

    /// A new version of the app `id`, whatever its source calls it.
    pub fn update(
        &mut self,
        id: &AppId,
        source: &str,
        origin: Origin,
        note: &str,
        granted: &[Use],
    ) -> Result<Installed, Error> {
        self.manifest(id)?;
        let program = self.compile(source)?;
        let candidate = self.candidate(program, source, origin, note, granted)?;
        self.replace(id, candidate)
    }

    /// Puts a kept version in the place of the running one, tried like a new
    /// one.
    pub fn activate(&mut self, id: &AppId, number: u32) -> Result<Installed, Error> {
        let manifest = self.manifest(id)?.clone();
        let version = self.version(id, number)?;
        if manifest.active == number {
            return Ok(Installed {
                id: id.clone(),
                version: number,
                trial: Trial::default(),
            });
        }
        let program = program_of(&version)?;
        let mut granted = manifest.granted;
        granted.retain(|u| program.uses.contains(u));
        let candidate = Candidate {
            granted,
            program,
            version,
            stored: true,
        };
        self.replace(id, candidate)
    }

    fn add(&mut self, mut candidate: Candidate) -> Result<Installed, Error> {
        if self.apps.len() + self.damaged.len() >= self.config.quotas.max_apps {
            return Err(Error::Full("the number of apps"));
        }
        let id = self.free_id(&candidate.program.name)?;
        self.enter_step(Activation::Trial)?;
        let trusted = self.trusted_of(&id);
        let trial = examine(
            &candidate.program,
            &candidate.granted,
            self.limits(),
            &trusted,
            &Vec::new(),
            self.config.test_fuel,
        );
        if !trial.passed() {
            return Err(Error::Rejected(Box::new(trial)));
        }
        candidate.version.tested = trial.tested;
        let facts = self.facts(&candidate.granted, &trial);
        let manifest = Manifest {
            id: id.clone(),
            name: candidate.program.name.clone(),
            api: API_VERSION,
            granted: candidate.granted,
            active: 1,
            good: None,
            probation: false,
            failures: 0,
            quarantined: false,
            versions: Vec::from([1]),
            next: 2,
        };
        let written = (|| {
            self.enter_step(Activation::WriteVersion)?;
            store(self.files, self.config.quotas).write_version_with(
                &id,
                &candidate.version,
                Some(&facts),
            )?;
            self.enter_step(Activation::WriteManifest)?;
            store(self.files, self.config.quotas).write_manifest(&manifest)?;
            Ok::<(), Error>(())
        })();
        if let Err(error) = written {
            let mut files = store(self.files, self.config.quotas);
            match files.read_manifest(&id) {
                // Written as far as it counts.
                Ok(held) => self.remember(held),
                Err(_) => {
                    let _ = files.discard(&id);
                }
            }
            return Err(error);
        }
        self.remember(manifest);
        self.note_activation(&id, 1, None);
        Ok(Installed {
            id,
            version: 1,
            trial,
        })
    }

    /// The states of the running version: those of the open app, else those
    /// kept.
    fn current_states(&mut self, id: &AppId, manifest: &Manifest) -> Result<States, Error> {
        if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
            open.vm.cancel();
            let interrupted = matches!(
                open.running.take(),
                Some(Running::Event { tick: false, .. })
            );
            if let (true, Some(item)) = (interrupted, open.current.take()) {
                open.queue.push_front(item);
            }
            open.need_view = true;
            return Ok(open.states());
        }
        match store(self.files, self.config.quotas).load_states(id, manifest.active) {
            Ok(states) => Ok(states.unwrap_or_default()),
            Err(StoreError::Damaged(_)) => Ok(Vec::new()),
            Err(error) => Err(error.into()),
        }
    }

    fn replace(&mut self, id: &AppId, mut candidate: Candidate) -> Result<Installed, Error> {
        let mut old = self.manifest(id)?.clone();
        if candidate.version.origin == Origin::Evolution && !candidate.stored {
            if let Some(why) = self.unverified(id) {
                return Err(Error::Damaged(format!("not verified: {why}")));
            }
        }
        let limits = self.limits();
        let current = self.current_states(id, &old)?;
        let number = if candidate.stored {
            candidate.version.number
        } else {
            old.next
        };

        self.enter_step(Activation::Trial)?;
        let trusted = self.trusted_of(id);
        let mut trial = examine(
            &candidate.program,
            &candidate.granted,
            limits,
            &trusted,
            &Vec::new(),
            self.config.test_fuel,
        );
        if !trial.passed() {
            return Err(Error::Rejected(Box::new(trial)));
        }
        let reject = |mut trial: Trial, why: String| {
            trial.first_failure = Some(why);
            Err(Error::Rejected(Box::new(trial)))
        };
        self.enter_step(Activation::Migrate)?;
        let carried = carry(
            &candidate.program,
            &candidate.granted,
            limits,
            &current,
            &mut trial,
        );
        let mut kept = match carried {
            Ok(kept) => kept,
            Err(why) => return reject(trial, why),
        };
        if !candidate.stored {
            let migrated = migrate(
                &candidate.program,
                &candidate.granted,
                limits,
                &current,
                &mut kept,
                &mut trial,
            );
            if let Err(why) = migrated {
                return reject(trial, why);
            }
        }
        self.enter_step(Activation::Health)?;
        let healthy = health(
            &candidate.program,
            &candidate.granted,
            limits,
            &kept,
            &mut trial,
        );
        if let Err(why) = healthy {
            return reject(trial, format!("health check: {why}"));
        }

        let mut manifest = old.clone();
        manifest.active = number;
        manifest.name.clone_from(&candidate.program.name);
        // What the owner granted stays granted though this version does not
        // ask for it; of what it asks for, this call decides.
        manifest
            .granted
            .retain(|u| !candidate.program.uses.contains(u));
        manifest.granted.extend_from_slice(&candidate.granted);
        // Only a version that is started is on probation; for a closed app
        // `open` sets it.
        manifest.probation = old.good != Some(number) && self.is_open(id);
        manifest.failures = 0;
        manifest.quarantined = false;
        if !candidate.stored {
            candidate.version.number = number;
            candidate.version.parent = Some(old.active);
            candidate.version.tested = trial.tested;
            manifest.next = number.saturating_add(1);
            manifest.versions.push(number);
            while manifest.versions.len() > self.config.quotas.max_versions {
                // The running version is the new one's way back: it goes
                // only if nothing else can.
                let spare = |v: u32| v != number && old.good != Some(v);
                let oldest = manifest
                    .versions
                    .iter()
                    .position(|&v| spare(v) && v != old.active)
                    .or_else(|| manifest.versions.iter().position(|&v| spare(v)));
                match oldest {
                    Some(at) => manifest.versions.remove(at),
                    None => break,
                };
            }
        }
        let old_persists = old.good == Some(old.active)
            && !current.is_empty()
            && self
                .version(id, old.active)
                .and_then(|v| program_of(&v))
                .is_ok_and(|p| persists(&p, &old.granted));
        let persists = persists(&candidate.program, &candidate.granted);
        let facts = (!candidate.stored).then(|| self.facts(&candidate.granted, &trial));
        let droppable: Vec<u32> = old
            .versions
            .iter()
            .copied()
            .filter(|&v| !manifest.versions.contains(&v) && v != old.active && old.good != Some(v))
            .collect();

        let written = (|| {
            self.enter_step(Activation::WriteVersion)?;
            if !candidate.stored {
                // Versions that are to go anyway go first, if the new one
                // does not fit beside them.
                let states = |version, states: &States| {
                    encode_states(version, states, self.config.quotas.state_bytes)
                        .map_or(0, |record| record.len())
                };
                let need = AppStore::version_len(&candidate.version, facts.as_ref())
                    + states(old.active, &current)
                    + states(number, &kept);
                let smaller = store(self.files, self.config.quotas).make_room(
                    &old,
                    &droppable,
                    need as u64,
                )?;
                if let Some(smaller) = smaller {
                    old = smaller;
                    self.remember(old.clone());
                }
                store(self.files, self.config.quotas).write_version_with(
                    id,
                    &candidate.version,
                    facts.as_ref(),
                )?;
            }
            self.enter_step(Activation::WriteStates)?;
            let mut files = store(self.files, self.config.quotas);
            // The states of before, as they are now, to go back to.
            if old_persists {
                files.save_states(id, old.active, &current)?;
            }
            if persists && !kept.is_empty() {
                files.save_states(id, number, &kept)?;
            } else {
                files.remove_states(id, number)?;
            }
            self.enter_step(Activation::WriteManifest)?;
            store(self.files, self.config.quotas).write_manifest(&manifest)?;
            Ok::<(), Error>(())
        })();
        if let Err(error) = written {
            // The medium says which of the two it is.
            if let Ok(held) = store(self.files, self.config.quotas).read_manifest(id) {
                if held.active != old.active {
                    self.drop_open(id);
                }
                self.remember(held);
            }
            self.tidy(id);
            return Err(error);
        }
        self.remember(manifest);
        self.reasons.retain(|r| r.0 != *id);
        if number != old.active {
            self.note_activation(id, number, Some(old.active));
        }

        let swapped = self.enter_step(Activation::Swap).and_then(|()| {
            // Without a newer proven version the states of before stay those.
            let unproven = old.good.is_some_and(|good| good != old.active);
            let fallback = (!unproven).then_some((old.active, current));
            self.swap(id, number, &candidate.program, kept, fallback)
        });
        if let Err(error) = swapped {
            // The old machine must not write over the new version's states.
            self.drop_open(id);
            return Err(error);
        }
        self.enter_step(Activation::Cleanup)?;
        self.tidy(id);
        Ok(Installed {
            id: id.clone(),
            version: number,
            trial,
        })
    }

    /// Changes the open app over to `number`, its states being `restore`.
    fn swap(
        &mut self,
        id: &AppId,
        number: u32,
        program: &Rc<Program>,
        restore: States,
        fallback: Option<(u32, States)>,
    ) -> Result<(), Error> {
        let Some(at) = self.open.iter().position(|o| o.id == *id) else {
            return Ok(());
        };
        let granted = self.manifest(id)?.granted.clone();
        let mut new = self.machine(id, number, program, &granted, restore)?;
        if let Some(old) = self.open.get_mut(at) {
            new.fallback = fallback.or_else(|| old.fallback.take());
            new.used = old.used;
            new.queue = core::mem::take(&mut old.queue);
            *old = new;
        }
        Ok(())
    }

    fn machine(
        &self,
        id: &AppId,
        version: u32,
        program: &Rc<Program>,
        granted: &[Use],
        restore: States,
    ) -> Result<Open, Error> {
        let vm = Vm::new(Rc::clone(program), granted, self.limits())
            .map_err(|e| Error::Damaged(format!("the program is refused: {e:?}")))?;
        Ok(Open {
            id: id.clone(),
            version,
            vm,
            ready: false,
            running: None,
            current: None,
            restore,
            queue: VecDeque::new(),
            need_view: false,
            halted: false,
            fault: None,
            view_failed: false,
            retry_ns: 0,
            worked: false,
            faulted: false,
            next_tick: 0,
            events: 0,
            front_ns: 0,
            last_ns: None,
            saved: Vec::new(),
            saved_ns: 0,
            used: 0,
            fallback: None,
        })
    }

    // ---- going back ----

    /// The version [`Self::take_back`] would go to: one that proved itself and
    /// was not taken back, the good one first; else an earlier one that was
    /// not taken back and never failed. `None` if there is neither.
    pub fn previous(&self, id: &AppId) -> Option<u32> {
        let m = self.manifest(id).ok()?;
        let taken_back = |v: u32| self.record(id, v).is_some_and(|h| h.taken_back);
        if let Some(good) = m.good.filter(|&g| g != m.active && !taken_back(g)) {
            return Some(good);
        }
        let earlier = || m.versions.iter().copied().filter(|&v| v < m.active);
        earlier().filter(|&v| self.proven(m, v)).max().or_else(|| {
            earlier()
                .filter(|&v| !taken_back(v))
                .filter(|&v| self.record(id, v).is_none_or(|h| h.failures == 0))
                .max()
        })
    }

    /// Returns to [`Self::previous`] without trying it again. A version that
    /// never proved itself is on probation as before.
    /// [`Error::NotFound`] if there is none to go to.
    pub fn take_back(&mut self, id: &AppId) -> Result<u32, Error> {
        let to = self.previous(id).ok_or(Error::NotFound)?;
        self.go_back(id, to)?;
        self.reasons.retain(|r| r.0 != *id);
        Ok(to)
    }

    fn go_back(&mut self, id: &AppId, to: u32) -> Result<(), Error> {
        self.enter_step(Activation::RolledBack)?;
        let old = self.manifest(id)?.clone();
        let version = self.version(id, to)?;
        let program = program_of(&version)?;
        let granted = old.granted.clone();
        let persists = persists(&program, &granted);
        let fallback = self
            .open
            .iter()
            .find(|o| o.id == *id)
            .and_then(|o| o.fallback.clone())
            .filter(|f| f.0 == to)
            .map(|f| f.1);
        // Its own states of before; without them what there is now.
        let own = match store(self.files, self.config.quotas).load_states(id, to) {
            Ok(states) => states,
            Err(StoreError::Damaged(_)) => None,
            Err(error) => return Err(error.into()),
        };
        let states = match own.or(fallback) {
            Some(states) => states,
            None => {
                let current = self.current_states(id, &old)?;
                let mut unused = Trial::default();
                carry(&program, &granted, self.limits(), &current, &mut unused).unwrap_or_default()
            }
        };
        if persists && !states.is_empty() {
            // Going back matters more than the states.
            let _ = store(self.files, self.config.quotas).save_states(id, to, &states);
        }
        let left = old.active;
        let proven = self.proven(&old, to);
        let mut manifest = old;
        manifest.active = to;
        manifest.name.clone_from(&program.name);
        manifest.good = if proven {
            Some(to)
        } else {
            manifest.good.filter(|&g| g != left && g != to)
        };
        manifest.probation = !proven && self.is_open(id);
        manifest.failures = 0;
        manifest.quarantined = false;
        // Once more: one failed write must not leave a failing version active.
        if store(self.files, self.config.quotas)
            .write_manifest(&manifest)
            .is_err()
        {
            store(self.files, self.config.quotas).write_manifest(&manifest)?;
        }
        self.remember(manifest);
        self.note_health(id, left, |h| h.taken_back = true);
        self.note_activation(id, to, Some(left));
        if let Err(error) = self.swap(id, to, &program, states, None) {
            self.drop_open(id);
            return Err(error);
        }
        self.tidy(id);
        Ok(())
    }

    /// A version has failed too often: back to [`Self::previous`], else no
    /// more starts by itself.
    fn give_up(&mut self, id: &AppId, why: &str) {
        let Ok(manifest) = self.manifest(id).cloned() else {
            return;
        };
        if let Some(good) = self.previous(id) {
            let fault = self
                .open
                .iter()
                .find(|o| o.id == *id)
                .and_then(|o| o.fault.clone());
            if self.go_back(id, good).is_ok() {
                let why = format!("version {} was taken back: {why}", manifest.active);
                if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
                    open.fault = fault;
                }
                self.reason(id, why.clone());
                self.notices.push(Notice::TakenBack {
                    id: id.clone(),
                    version: good,
                    why,
                });
                return;
            }
        }
        let mut manifest = manifest;
        manifest.quarantined = true;
        manifest.probation = false;
        self.keep(manifest);
        let why = format!("it failed {MAX_FAILURES} times: {why}");
        if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
            open.halted = true;
        }
        self.reason(id, why.clone());
        self.notices.push(Notice::Quarantined {
            id: id.clone(),
            why,
        });
    }

    fn commit(&mut self, id: &AppId) {
        let Ok(mut manifest) = self.manifest(id).cloned() else {
            return;
        };
        let proves = manifest.good != Some(manifest.active);
        if !proves && manifest.failures == 0 && !manifest.quarantined && !manifest.probation {
            return;
        }
        if proves && self.enter_step(Activation::Committed).is_err() {
            return;
        }
        manifest.good = Some(manifest.active);
        manifest.probation = false;
        manifest.failures = 0;
        manifest.quarantined = false;
        let version = manifest.active;
        self.keep(manifest);
        if proves {
            self.note_health(id, version, |h| h.proven = true);
        }
        self.reasons.retain(|r| r.0 != *id);
        if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
            open.fallback = None;
        }
        self.tidy(id);
        if proves {
            self.notices.push(Notice::Committed {
                id: id.clone(),
                version,
            });
        }
    }

    // ---- running ----

    pub fn front(&self) -> Option<&AppId> {
        self.front.as_ref()
    }

    pub fn is_open(&self, id: &AppId) -> bool {
        self.open.iter().any(|o| o.id == *id)
    }

    /// Starts the app, or returns to it, and puts it in front.
    pub fn open(&mut self, id: &AppId) -> Result<(), Error> {
        if self.manifest(id)?.quarantined && !self.is_open(id) {
            let why = self.trouble(id).unwrap_or("it failed too often");
            return Err(Error::Quarantined(why.to_string()));
        }
        self.open_anyway(id)
    }

    /// As [`Self::open`], also an app that is no longer started by itself:
    /// only for the user to ask.
    pub fn open_anyway(&mut self, id: &AppId) -> Result<(), Error> {
        // A halted app starts anew.
        if self.open.iter().any(|o| o.id == *id && o.halted) {
            self.drop_open(id);
        }
        if self.is_open(id) {
            return self.to_front(id);
        }
        let mut manifest = self.manifest(id)?.clone();
        let version = self.version(id, manifest.active)?;
        let program = program_of(&version)?;
        let mut unread = None;
        let restore = if persists(&program, &manifest.granted) {
            match store(self.files, self.config.quotas).load_states(id, manifest.active) {
                Ok(states) => states.unwrap_or_default(),
                Err(error @ StoreError::Damaged(_)) => {
                    unread = Some(error.to_string());
                    Vec::new()
                }
                Err(error) => return Err(error.into()),
            }
        } else {
            Vec::new()
        };
        let mut open = self.machine(id, manifest.active, &program, &manifest.granted, restore)?;
        if manifest.good != Some(manifest.active) && !manifest.probation && !manifest.quarantined {
            self.enter_step(Activation::Probation)?;
            manifest.probation = true;
            store(self.files, self.config.quotas).write_manifest(&manifest)?;
            self.remember(manifest);
        }
        while self.open.len() >= MAX_OPEN {
            let oldest = self
                .open
                .iter()
                .filter(|o| Some(&o.id) != self.front.as_ref())
                .min_by_key(|o| o.used)
                .map(|o| o.id.clone());
            match oldest {
                Some(oldest) => self.close(&oldest),
                None => break,
            }
        }
        if let Some(why) = unread {
            self.notices.push(Notice::SaveFailed {
                id: id.clone(),
                why: format!("the states are lost: {why}"),
            });
        }
        open.used = self.uses;
        self.open.push(open);
        self.to_front(id)
    }

    pub fn to_front(&mut self, id: &AppId) -> Result<(), Error> {
        if self.front.as_ref() != Some(id) {
            self.to_back();
        }
        self.uses += 1;
        let used = self.uses;
        let open = self.open.iter_mut().find(|o| o.id == *id);
        let open = open.ok_or(Error::NotFound)?;
        open.used = used;
        open.need_view = true;
        self.front = Some(id.clone());
        Ok(())
    }

    /// The app in front is left; it keeps its place and gets no time.
    pub fn to_back(&mut self) {
        let Some(id) = self.front.take() else {
            return;
        };
        if let Some(open) = self.open.iter_mut().find(|o| o.id == id) {
            open.last_ns = None;
        }
        self.save(&id);
        self.session_over(&id);
    }

    pub fn close(&mut self, id: &AppId) {
        if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
            open.vm.cancel();
            open.running = None;
        }
        self.save(id);
        self.session_over(id);
        self.drop_open(id);
    }

    fn drop_open(&mut self, id: &AppId) {
        self.open.retain(|o| o.id != *id);
        if self.front.as_ref() == Some(id) {
            self.front = None;
        }
    }

    /// Keeps the states of every open app, as before turning the phone off.
    pub fn save_all(&mut self) {
        let ids: Vec<AppId> = self.open.iter().map(|o| o.id.clone()).collect();
        for id in ids {
            self.save(&id);
            self.session_over(&id);
        }
    }

    /// A proven version that was used and left without a fault starts counting
    /// its failures from nothing, so that rare ones far apart do not add up.
    fn session_over(&mut self, id: &AppId) {
        let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
            return;
        };
        let clean = open.worked && !open.faulted && !open.view_failed;
        open.worked = false;
        open.faulted = false;
        let Ok(manifest) = self.manifest(id) else {
            return;
        };
        if clean
            && manifest.failures > 0
            && manifest.good == Some(manifest.active)
            && !manifest.quarantined
        {
            let mut manifest = manifest.clone();
            manifest.failures = 0;
            self.keep(manifest);
        }
    }

    /// Nothing is kept of an app that is in the middle of an entry.
    fn save(&mut self, id: &AppId) {
        let Ok(manifest) = self.manifest(id) else {
            return;
        };
        let (granted, active) = (manifest.granted.clone(), manifest.active);
        let most = self.config.quotas.state_bytes;
        let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
            return;
        };
        if !open.ready || open.running.is_some() || open.version != active {
            return;
        }
        if !open.persists(&granted) {
            return;
        }
        let states = open.states();
        let failed = match encode_states(active, &states, most) {
            None => Some(String::from("the states are too large")),
            Some(record) if record == open.saved => None,
            Some(record) => {
                match store(self.files, self.config.quotas).save_states(id, active, &states) {
                    Ok(()) => {
                        open.saved = record;
                        None
                    }
                    Err(error) => Some(error.to_string()),
                }
            }
        };
        if let Some(why) = failed {
            self.notices.push(Notice::SaveFailed {
                id: id.clone(),
                why,
            });
        }
    }

    pub fn remove(&mut self, id: &AppId) -> Result<(), Error> {
        if !self.taken(id) {
            return Err(Error::NotFound);
        }
        self.drop_open(id);
        if let Err(error) = store(self.files, self.config.quotas).remove_app(id) {
            // Without its manifest the app is gone; otherwise it must not be
            // removed behind the user's back at the next start.
            if store(self.files, self.config.quotas).keep_app(id) == Err(StoreError::NotFound) {
                self.forget(id);
            }
            return Err(error.into());
        }
        self.forget(id);
        Ok(())
    }

    fn forget(&mut self, id: &AppId) {
        self.apps.retain(|m| m.id != *id);
        self.damaged.retain(|d| d.id != *id);
        self.reasons.retain(|r| r.0 != *id);
        self.trusted.retain(|t| t.0 != *id);
        self.unverified.retain(|u| u.0 != *id);
        self.records.retain(|r| r.0 != *id);
    }

    fn front_app(&self) -> Option<&Open> {
        let front = self.front.as_ref()?;
        self.open.iter().find(|o| o.id == *front)
    }

    fn front_app_mut(&mut self) -> Option<&mut Open> {
        let front = self.front.as_ref()?;
        self.open.iter_mut().find(|o| o.id == *front)
    }

    /// The view of the app in front, as last made.
    pub fn view(&self) -> &[Node] {
        self.front_app().map_or(&[], |o| o.vm.view())
    }

    /// What stopped the app in front last.
    pub fn fault(&self) -> Option<&str> {
        self.front_app()?.fault.as_deref()
    }

    /// The names of an open app's states.
    pub fn state_names(&self, id: &AppId) -> &[String] {
        let open = self.open.iter().find(|o| o.id == *id);
        open.map_or(&[], |o| o.vm.state_names())
    }

    /// A state of an open app.
    pub fn state(&self, id: &AppId, name: &str) -> Option<&Value> {
        self.open.iter().find(|o| o.id == *id)?.vm.state(name)
    }

    /// Instructions and bytes of the app in front: of its last entry, and held
    /// now.
    pub fn usage(&self) -> Option<(u64, usize)> {
        let open = self.front_app()?;
        Some((open.vm.spent(), open.vm.memory().0))
    }

    /// Bytes held by all open apps.
    pub fn memory(&self) -> usize {
        self.open.iter().map(|o| o.vm.memory().0).sum()
    }

    fn queue(&mut self, item: impl FnOnce(&Program) -> Option<Queued>) -> bool {
        let Some(open) = self.front_app_mut() else {
            return false;
        };
        if open.halted {
            return false;
        }
        match item(open.vm.program()) {
            Some(item) => open.push(item),
            None => false,
        }
    }

    /// An event of the app in front, by the handler a widget of its view
    /// names. `false`: not taken.
    pub fn press(&mut self, handler: u16, argument: Value) -> bool {
        self.queue(|program| {
            let event = program.events.get(usize::from(handler))?;
            Some(Queued::Event(event.name.clone(), argument))
        })
    }

    /// Presses the button or list item with this label, if the view has one.
    pub fn tap(&mut self, label: &str) -> bool {
        let limit = self.config.limits.text;
        match find_press(self.view(), label, limit) {
            Some(press) => self.press(press.handler, press.argument),
            None => false,
        }
    }

    /// What the user entered in the input, slider or toggle bound to the
    /// state with this index.
    pub fn enter(&mut self, state: usize, value: Value) -> bool {
        self.queue(|program| Some(Queued::Enter(program.states.get(state)?.clone(), value)))
    }

    /// The reply to `ask` (`"answer"`) or `fetch` (`"fetched"`) of an open
    /// app; it gets it when it is in front.
    pub fn deliver(&mut self, id: &AppId, event: &str, text: &str) -> bool {
        match self.open.iter_mut().find(|o| o.id == *id) {
            Some(open) if !open.halted => {
                open.push(Queued::Reply(event.to_string(), Value::text(text)))
            }
            _ => false,
        }
    }

    /// Gives the app in front one slice of instructions.
    pub fn turn(&mut self, now_ns: u64, slice: u64, host: &mut dyn Host) -> Changed {
        let mut changed = Changed::default();
        if let Some(id) = self.front.clone() {
            self.work(&id, now_ns, slice.max(1), host, &mut changed);
            self.settle(&id, now_ns);
        }
        changed.notices = core::mem::take(&mut self.notices);
        changed
    }

    fn work(
        &mut self,
        id: &AppId,
        now_ns: u64,
        mut slice: u64,
        host: &mut dyn Host,
        changed: &mut Changed,
    ) {
        let unproven = self.manifest(id).is_ok_and(|m| m.good != Some(m.active));
        let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
            return;
        };
        if open.halted {
            return;
        }
        if let Some(last) = open.last_ns {
            open.front_ns += now_ns.saturating_sub(last).min(MAX_STEP_NS);
        }
        open.last_ns = Some(now_ns);
        // A new version that cannot show itself is tried until it can, or has
        // failed too often.
        if unproven && open.view_failed && now_ns >= open.retry_ns {
            open.retry_ns = now_ns.saturating_add(RETRY_NS);
            open.need_view = true;
        }
        if open.ready && open.has_tick() && now_ns >= open.next_tick {
            open.next_tick = now_ns.saturating_add(TICK_NS);
            if !open.queue.iter().any(Queued::is_tick) {
                open.push(Queued::Event(String::from("tick"), Value::None));
            }
        }
        while slice > 0 {
            let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
                return;
            };
            let running = match open.running {
                Some(running) => running,
                None => match next_entry(open) {
                    Some(running) => running,
                    None => return,
                },
            };
            open.running = Some(running);
            let before = open.vm.spent();
            let result = open.vm.run(slice, host);
            slice = slice.saturating_sub(open.vm.spent().saturating_sub(before).max(1));
            match result {
                Run::Paused => return,
                Run::Done => {
                    open.running = None;
                    self.done(id, running, changed);
                }
                Run::Trapped(trap) => {
                    open.running = None;
                    open.retry_ns = now_ns.saturating_add(RETRY_NS);
                    self.trapped(id, running, &trap);
                    changed.view = true;
                    return;
                }
            }
        }
    }

    fn done(&mut self, id: &AppId, running: Running, changed: &mut Changed) {
        let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
            return;
        };
        match running {
            Running::Init => {
                open.ready = true;
                open.need_view = true;
                let states = core::mem::take(&mut open.restore);
                for (name, value) in states {
                    let at = open.vm.program().states.iter().position(|s| *s == name);
                    if let Some(at) = at {
                        if !open.vm.set_state(at, value) {
                            self.notices.push(Notice::SaveFailed {
                                id: id.clone(),
                                why: format!("the kept state \"{name}\" does not fit"),
                            });
                        }
                    }
                }
            }
            Running::View => {
                open.need_view = false;
                open.view_failed = false;
                changed.view = true;
            }
            Running::Event { user, .. } => {
                open.need_view = true;
                if user {
                    open.worked = true;
                    open.events = open.events.saturating_add(1);
                }
            }
        }
    }

    fn trapped(&mut self, id: &AppId, running: Running, trap: &Trap) {
        let what = trap_text(trap);
        if let Some(open) = self.open.iter_mut().find(|o| o.id == *id) {
            open.fault = Some(what.clone());
            open.events = 0;
            open.front_ns = 0;
            open.faulted = true;
            match running {
                // It cannot run without its states.
                Running::Init => open.halted = true,
                Running::View => {
                    open.need_view = false;
                    open.view_failed = true;
                }
                Running::Event { .. } => open.need_view = true,
            }
        }
        self.notices.push(Notice::Trapped {
            id: id.clone(),
            what: what.clone(),
        });
        let Ok(mut manifest) = self.manifest(id).cloned() else {
            return;
        };
        if manifest.quarantined {
            return;
        }
        manifest.failures = manifest.failures.saturating_add(1);
        let failures = manifest.failures;
        let active = manifest.active;
        self.keep(manifest);
        self.note_health(id, active, |h| h.failures = h.failures.saturating_add(1));
        if failures >= MAX_FAILURES {
            self.give_up(id, &what);
        }
    }

    /// Keeps a version that has proved itself, and the states now and then.
    fn settle(&mut self, id: &AppId, now_ns: u64) {
        let Some(open) = self.open.iter_mut().find(|o| o.id == *id) else {
            return;
        };
        if open.halted || open.running.is_some() || !open.ready {
            return;
        }
        // Not before the view after the last event has been made.
        let proven = !open.need_view
            && !open.view_failed
            && (open.events >= PROBATION_EVENTS || open.front_ns >= PROBATION_NS);
        let due = now_ns.saturating_sub(open.saved_ns) >= SAVE_NS;
        if due {
            open.saved_ns = now_ns;
        }
        if proven {
            open.events = 0;
            open.front_ns = 0;
            self.commit(id);
        }
        if due {
            self.save(id);
        }
    }
}

/// Starts what is to run next, if anything.
fn next_entry(open: &mut Open) -> Option<Running> {
    if !open.ready {
        open.vm.start(Entry::Init, Value::None);
        return Some(Running::Init);
    }
    if open.need_view {
        open.vm.start(Entry::View, Value::None);
        return Some(Running::View);
    }
    while let Some(item) = open.queue.pop_front() {
        match item {
            Queued::Event(ref name, ref argument) | Queued::Reply(ref name, ref argument) => {
                let at = open
                    .vm
                    .program()
                    .events
                    .iter()
                    .position(|e| e.name == *name);
                if let Some(at) = at {
                    let tick = name == "tick";
                    let user = !tick && matches!(item, Queued::Event(..));
                    let argument = argument.clone();
                    open.current = Some(item);
                    open.vm.start(Entry::Event(at as u16), argument);
                    return Some(Running::Event { tick, user });
                }
            }
            Queued::Enter(name, value) => {
                let at = open.vm.program().states.iter().position(|s| *s == name);
                let Some(at) = at else {
                    continue;
                };
                let taken = entered(open.vm.view(), at, &value);
                if taken.is_some_and(|value| open.vm.set_state(at, value)) {
                    open.events = open.events.saturating_add(1);
                    open.worked = true;
                    open.vm.start(Entry::View, Value::None);
                    return Some(Running::View);
                }
            }
        }
    }
    None
}
