//! The launcher of the phone's own apps, and the app in front, as a
//! [`Guest`] opened by `/apps`.
//!
//! Every screen is a view of the apps' widgets drawn by one [`AppView`]; what
//! runs and keeps the apps is [`Manager`]. `docs/self-evolution/UI.md` says
//! how it behaves.

mod faces;
mod host;

use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt::Write;

use agent::policy::Caps;
use agent::registry::Registry;
use agent::system::{Facts, Memory};
use app_host::builtin;
use app_host::dashboard;
use app_host::evolve::{reconcile, Evolution, Policy, Records, Rules, Stage};
use app_host::experience::Experience;
use app_host::manager::{Config, Installed, Manager, Notice};
use app_host::model::{AppId, Origin};
use app_host::score::Objective;
use app_host::tools::{Desk as AppCalls, Job, NoFiles};
use app_host::workflow::{self, Runner};
use applang::program::Use;
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, Rect};
use storage_api::FileStore;

use self::faces::Page;
pub use self::host::{refuse, Outside, Sensors, UNKNOWN};
use super::asking::{tools, Asking, Told};
use super::making::{Making, Shown};
use super::{Action, AppView};
use crate::app::job::ModelJob;
use crate::app::{App, FontChoice};
use crate::guest::{Guest, GuestContext};
use crate::render::Theme;

/// Instructions of the app in front in one turn: about a millisecond of the
/// heaviest instructions measured (see `UI.md`).
pub const TURN_SLICE: u64 = 20_000;
/// What apps installed here may use.
pub const GRANTED: [Use; 3] = [Use::Storage, Use::Time, Use::Telemetry];
/// Time a notice stays.
pub const NOTICE_NS: u64 = 4_000_000_000;
/// Free memory without which it does not open.
const LEAST_FREE: u64 = 8 << 20;
const SEEDED: &str = "desk/seeded";
/// Begins the note of a version the model made.
const MADE_FROM: &str = "Made from ";

fn made_from(note: &str) -> Option<String> {
    let rest = note.strip_prefix(MADE_FROM)?;
    rest.split('.').next().map(str::to_string)
}

/// What is on the screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Face {
    Launcher,
    Menu(AppId),
    Versions(AppId),
    /// Asking whether to use this version.
    ConfirmVersion(AppId, u32),
    ConfirmRemove(AppId),
    Source(AppId),
    /// The app stopped; what the machine said.
    Trouble(AppId, String),
    App(AppId),
    /// Asking what to make, or how to change this app.
    Ask(Option<AppId>),
    /// The model is at it.
    Making(Option<AppId>),
    /// What it made, before it is kept.
    Made(Option<AppId>),
    /// Asking for a task.
    Task,
    /// The model does the task, or has done it.
    Answer,
    /// The kept steps.
    Flows,
    /// Some of them being done, or done.
    Flow,
    Dashboard,
    /// The experiment with this number.
    Experiment(u64),
    History,
    /// It wants to close.
    Closed,
}

/// What a button of the launcher's screens does.
#[derive(Clone, Debug)]
enum Act {
    Launcher,
    Open(AppId),
    More(AppId),
    Versions(AppId),
    AskBack(AppId, u32),
    Activate(AppId, u32),
    TakeBack(AppId),
    Source(AppId),
    AskRemove(AppId),
    Remove(AppId),
    Restart(AppId),
    CloseApp(AppId),
    Restore,
    Ask(Option<AppId>),
    Make(Option<AppId>),
    StopMaking,
    Keep(Option<AppId>),
    Improve(AppId),
    Task,
    Run,
    /// Takes up what the model asked for.
    TakeUp,
    KeepSteps,
    Flows,
    RunFlow(String),
    RemoveFlow(String),
    /// The user's word on the step that waits.
    Allow(bool),
    Dashboard,
    History,
    /// A button of the dashboard's.
    Dash(dashboard::Act),
}

enum Store<'a> {
    Files(&'a mut dyn FileStore),
    Running(Box<Manager<'a>>),
    Broken(String),
}

struct Screen {
    view: AppView,
    info: FramebufferInfo,
    face: Face,
}

/// The launcher. Nothing is read until it is first used.
pub struct Desk<'a> {
    store: Store<'a>,
    config: Config,
    face: Face,
    screen: Option<Screen>,
    acts: Vec<Act>,
    /// The face must be made again.
    stale: bool,
    /// Text to say, and until when once it is on the screen.
    notice: Option<(String, Option<u64>)>,
    /// State names of the app shown: its id, version and names.
    names: Option<(AppId, u32, Vec<String>)>,
    /// What was last typed, until the app holds it.
    typed: Option<(usize, Value)>,
    sensors: Option<Box<dyn Sensors>>,
    outside: Outside,
    theme: Theme,
    font: FontChoice,
    dpi: Option<u32>,
    working: bool,
    traps: u32,
    /// What was asked for, as typed.
    request: String,
    making: Option<Rc<RefCell<Shown>>>,
    told: Option<Rc<RefCell<Told>>>,
    /// Its end is on the screen.
    told_all: bool,
    /// Kept steps under way or just done, with the tools they use.
    flow: Option<(Runner, Registry)>,
    /// Where the model's calls on apps wait.
    calls: AppCalls,
    /// What the model asked for with them, for the user to take up.
    wished: Option<Job>,
    /// The search for a better version of an app, and who proposes.
    session: Option<(AppId, Evolution, Rules)>,
    /// The device as the last turn told it.
    facts: Rc<RefCell<Facts>>,
    /// To be given to the app at the next turn.
    job: Option<Box<dyn ModelJob>>,
}

impl core::fmt::Debug for Desk<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Desk")
            .field("face", &self.face)
            .finish_non_exhaustive()
    }
}

/// Installs the built-in apps that are not there. True if all are.
fn seed(manager: &mut Manager<'_>) -> bool {
    let mut all = true;
    for (name, source, tests) in builtin::APPS {
        let id = AppId::from_name(name);
        let damaged = manager.damaged().iter().any(|d| d.id == id);
        if damaged || manager.manifest(&id).is_ok() {
            continue;
        }
        if let Ok(tests) = builtin::trusted(tests) {
            manager.set_trusted(&id, tests);
        }
        all &= manager
            .install(source, Origin::Template, "came with the phone", &GRANTED)
            .is_ok();
    }
    all
}

/// Gives the apps that came with the phone their trusted tests again.
fn trust(manager: &mut Manager<'_>) {
    for (name, _, tests) in builtin::APPS {
        let id = AppId::from_name(name);
        let came = manager
            .versions(&id)
            .is_ok_and(|v| v.iter().any(|v| v.origin == Origin::Template));
        if let (true, Ok(tests)) = (came, builtin::trusted(tests)) {
            manager.set_trusted(&id, tests);
        }
    }
}

fn start<'a>(files: &'a mut dyn FileStore, config: Config) -> Result<Manager<'a>, String> {
    let failed = |e: app_host::manager::Error| format!("the apps cannot be read: {e}");
    if files.size(SEEDED).is_err() {
        let seeded = seed(&mut Manager::start(&mut *files, config).map_err(failed)?);
        if seeded {
            // A medium that refuses is seeded again next time.
            let _ = files
                .create_dir_all("desk")
                .and_then(|()| files.write_atomic(SEEDED, b"1"));
        }
    }
    let mut manager = Manager::start(files, config).map_err(failed)?;
    trust(&mut manager);
    Ok(manager)
}

/// Letters to change to get one word from the other.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.chars().enumerate() {
        let mut diagonal = i;
        let mut left = i + 1;
        for (j, y) in b.iter().enumerate() {
            let above = row.get(j + 1).copied().unwrap_or(left);
            let best = (diagonal + usize::from(x != *y))
                .min(above + 1)
                .min(left + 1);
            diagonal = above;
            left = best;
            if let Some(cell) = row.get_mut(j + 1) {
                *cell = best;
            }
        }
        if let Some(cell) = row.first_mut() {
            *cell = i + 1;
        }
    }
    row.last().copied().unwrap_or(0)
}

/// The one app `asked` names: by id or name, else the only one that begins
/// with it, holds it, or is a slip or two away.
fn find(manager: &Manager<'_>, asked: &str) -> Result<AppId, String> {
    let asked: String = asked
        .trim()
        .chars()
        .take(64)
        .collect::<String>()
        .to_lowercase();
    let apps: Vec<(AppId, String)> = manager
        .list()
        .iter()
        .map(|m| (m.id.clone(), m.name.to_lowercase()))
        .collect();
    if let Some((id, _)) = apps.iter().find(|a| a.0.as_str() == asked) {
        return Ok(id.clone());
    }
    type Fits = fn(&str, &str) -> bool;
    let tiers: [Fits; 4] = [
        |name, asked| name == asked,
        |name, asked| name.starts_with(asked),
        |name, asked| name.contains(asked),
        |name, asked| asked.len() > 2 && distance(name, asked) <= 2,
    ];
    let names = |list: &[&(AppId, String)]| {
        let ids: Vec<&str> = list.iter().map(|a| a.0.as_str()).collect();
        ids.join(", ")
    };
    for fits in tiers {
        let found: Vec<&(AppId, String)> = apps
            .iter()
            .filter(|a| fits(&a.1, &asked) || fits(a.0.as_str(), &asked))
            .collect();
        match found.as_slice() {
            [] => {}
            [one] => return Ok(one.0.clone()),
            many => return Err(format!("\"{asked}\" fits several apps: {}", names(many))),
        }
    }
    let all: Vec<&(AppId, String)> = apps.iter().collect();
    Err(format!("no app \"{asked}\"; there are: {}", names(&all)))
}

fn whole(info: FramebufferInfo) -> Rect {
    Rect {
        x: 0,
        y: 0,
        w: info.width,
        h: info.height,
    }
}

impl<'a> Desk<'a> {
    pub fn new(files: &'a mut dyn FileStore) -> Self {
        Self::with_config(files, Config::default())
    }

    pub fn with_config(files: &'a mut dyn FileStore, config: Config) -> Self {
        Self {
            store: Store::Files(files),
            config,
            face: Face::Launcher,
            screen: None,
            acts: Vec::new(),
            stale: true,
            notice: None,
            names: None,
            typed: None,
            sensors: None,
            outside: refuse,
            theme: Theme::PHOSPHOR_GREEN,
            font: FontChoice::Auto,
            dpi: None,
            working: false,
            traps: 0,
            request: String::new(),
            making: None,
            told: None,
            told_all: true,
            flow: None,
            calls: AppCalls::new(),
            wished: None,
            session: None,
            facts: Rc::default(),
            job: None,
        }
    }

    /// Reads the apps at the first call, and installs the built-in ones on a
    /// store that never had them.
    fn started(&mut self) -> Result<(), String> {
        if let Store::Files(_) = self.store {
            let taken = core::mem::replace(&mut self.store, Store::Broken(String::new()));
            if let Store::Files(files) = taken {
                self.store = match start(files, self.config) {
                    Ok(manager) => Store::Running(Box::new(manager)),
                    Err(why) => Store::Broken(why),
                };
            }
        }
        match &self.store {
            Store::Broken(why) => Err(why.clone()),
            _ => Ok(()),
        }
    }

    /// Everything the apps can be asked: install, open, list and the rest.
    /// The screen is made again afterwards.
    pub fn manager(&mut self) -> Result<&mut Manager<'a>, String> {
        self.started()?;
        self.stale = true;
        match &mut self.store {
            Store::Running(manager) => Ok(manager),
            _ => Err(String::from("the apps cannot be read")),
        }
    }

    /// The apps, to look at; `None` before the first use.
    pub fn apps(&self) -> Option<&Manager<'a>> {
        match &self.store {
            Store::Running(manager) => Some(manager),
            _ => None,
        }
    }

    /// Installs a source from outside, allowed [`GRANTED`]. A source with the
    /// name of an app is that app's next version.
    pub fn install(
        &mut self,
        source: &str,
        origin: Origin,
        note: &str,
    ) -> Result<Installed, String> {
        self.manager()?
            .install(source, origin, note, &GRANTED)
            .map_err(|e| e.to_string())
    }

    /// Puts the app `asked` names (see [`Guest::open`]) in front.
    pub fn open_app(&mut self, asked: &str) -> Result<(), String> {
        let manager = self.manager()?;
        let id = find(manager, asked)?;
        self.show_app(id)
    }

    /// Readings of the device instead of the platform's.
    pub fn set_sensors(&mut self, sensors: Box<dyn Sensors>) {
        self.sensors = Some(sensors);
    }

    /// What answers `ask` and `fetch`; [`refuse`] until then.
    pub fn set_outside(&mut self, outside: Outside) {
        self.outside = outside;
    }

    /// The screen's density, for the size of touch targets.
    pub fn set_dpi(&mut self, dpi: Option<u32>) {
        self.dpi = dpi;
        self.screen = None;
        self.stale = true;
    }

    pub fn face(&self) -> &Face {
        &self.face
    }

    /// The view on the screen, for tests and automation.
    pub fn view(&self) -> Option<&AppView> {
        self.screen.as_ref().map(|s| &s.view)
    }

    /// Scrolls the target with this id of [`AppView::targets`] onto the
    /// screen, for tests and automation.
    pub fn reveal(&mut self, id: usize) {
        if let Some(screen) = &mut self.screen {
            screen.view.reveal(id);
        }
    }

    fn go(&mut self, face: Face) {
        if let (Face::App(_), Store::Running(manager)) = (&self.face, &mut self.store) {
            if !matches!(face, Face::App(_)) {
                manager.to_back();
            }
        }
        // Steps nobody sees do not go on.
        if matches!(self.face, Face::Flow) && !matches!(face, Face::Flow) {
            if let Some((mut runner, mut tools)) = self.flow.take() {
                runner.cancel(&mut tools);
            }
        }
        self.face = face;
        self.typed = None;
        self.stale = true;
    }

    fn say(&mut self, words: String) {
        self.notice = Some((words, None));
        self.stale = true;
    }

    fn show_app(&mut self, id: AppId) -> Result<(), String> {
        let manager = self.manager()?;
        if manager.manifest(&id).is_ok_and(|m| m.quarantined) && !manager.is_open(&id) {
            self.go(Face::Trouble(id, String::new()));
            return Ok(());
        }
        manager.open(&id).map_err(|e| e.to_string())?;
        self.go(Face::App(id));
        Ok(())
    }

    fn name_of(&self, id: &AppId) -> String {
        match &self.store {
            Store::Running(m) => m
                .manifest(id)
                .map_or_else(|_| id.as_str().to_string(), |m| m.name.clone()),
            _ => id.as_str().to_string(),
        }
    }

    fn act(&mut self, act: Act) {
        let done: Result<(), String> = match act {
            Act::Launcher => {
                self.go(Face::Launcher);
                Ok(())
            }
            Act::Open(id) => self.show_app(id),
            Act::More(id) => {
                self.go(Face::Menu(id));
                Ok(())
            }
            Act::Versions(id) => {
                self.go(Face::Versions(id));
                Ok(())
            }
            Act::AskBack(id, number) => {
                self.go(Face::ConfirmVersion(id, number));
                Ok(())
            }
            Act::Source(id) => {
                self.go(Face::Source(id));
                Ok(())
            }
            Act::AskRemove(id) => {
                self.go(Face::ConfirmRemove(id));
                Ok(())
            }
            Act::Activate(id, number) => {
                self.go(Face::Versions(id.clone()));
                self.manager().and_then(|m| {
                    m.activate(&id, number)
                        .map(|_| ())
                        .map_err(|e| format!("not used: {e}"))
                })
            }
            Act::TakeBack(id) => {
                let name = self.name_of(&id);
                let trouble = matches!(self.face, Face::Trouble(..));
                let back = self
                    .manager()
                    .and_then(|m| m.take_back(&id).map_err(|e| e.to_string()));
                back.and_then(|to| {
                    self.say(format!("{name} is back at version {to}"));
                    if trouble {
                        self.show_app(id)
                    } else {
                        Ok(())
                    }
                })
            }
            Act::Remove(id) => {
                self.go(Face::Launcher);
                self.manager().and_then(|m| {
                    m.set_trusted(&id, Vec::new());
                    m.remove(&id).map_err(|e| e.to_string())
                })
            }
            Act::Restart(id) => self
                .manager()
                .and_then(|m| {
                    m.close(&id);
                    m.open_anyway(&id).map_err(|e| e.to_string())?;
                    Ok(())
                })
                .map(|()| self.go(Face::App(id))),
            Act::CloseApp(id) => {
                self.go(Face::Launcher);
                self.manager().map(|m| m.close(&id))
            }
            Act::Restore => self.manager().map(|m| {
                seed(m);
            }),
            Act::Ask(id) => {
                self.request.clear();
                self.go(Face::Ask(id));
                Ok(())
            }
            Act::Make(id) => self.make(id),
            Act::StopMaking => {
                if let Some(making) = self.making.take() {
                    making.borrow_mut().stop = true;
                }
                self.leave_task();
                self.job = None;
                self.go(Face::Launcher);
                Ok(())
            }
            Act::Keep(id) => self.keep(id),
            Act::Improve(id) => self.improve(id),
            Act::Task => {
                self.request.clear();
                self.leave_task();
                self.go(Face::Task);
                Ok(())
            }
            Act::Run => self.ask(),
            Act::KeepSteps => self.keep_steps(),
            Act::Flows => {
                self.leave_task();
                self.go(Face::Flows);
                Ok(())
            }
            Act::RunFlow(name) => self.run_flow(&name),
            Act::RemoveFlow(name) => {
                self.stale = true;
                self.manager()
                    .and_then(|m| workflow::remove(m.files(), &name).map_err(|e| format!("{e:?}")))
            }
            Act::Allow(yes) => {
                if let Some((runner, _)) = &mut self.flow {
                    if yes {
                        runner.confirm();
                    } else {
                        runner.refuse();
                    }
                }
                Ok(())
            }
            Act::TakeUp => match self.wished.take() {
                Some(Job::Create { request }) => {
                    self.request = request;
                    self.make(None)
                }
                Some(Job::Edit { app, request }) => self.change(&app, &request),
                Some(Job::Evolve { app, objective }) => self.improve_for(app, objective),
                None => Err(String::from("there is nothing to take up")),
            },
            Act::Dashboard => {
                self.go(Face::Dashboard);
                Ok(())
            }
            Act::History => {
                self.go(Face::History);
                Ok(())
            }
            Act::Dash(act) => {
                if let dashboard::Act::TakeBack(id) = act {
                    return self.act(Act::TakeBack(id));
                }
                if let Some((_, session, _)) = &mut self.session {
                    let waits = session.proposal().map(|e| e.id);
                    match act {
                        dashboard::Act::Approve(id) if waits == Some(id) => session.approve(),
                        dashboard::Act::Decline(id) if waits == Some(id) => session.decline(),
                        dashboard::Act::Approve(_) | dashboard::Act::Decline(_) => false,
                        _ => {
                            session.cancel();
                            true
                        }
                    };
                }
                self.go(Face::Dashboard);
                Ok(())
            }
        };
        if let Err(why) = done {
            self.say(why);
        }
    }

    fn handle(&mut self, action: Action) {
        let app = match &self.face {
            Face::App(id) => Some(id.clone()),
            _ => None,
        };
        match (action, app) {
            (Action::Event { handler, argument }, Some(_)) => {
                if let Store::Running(manager) = &mut self.store {
                    manager.press(handler, argument);
                }
            }
            (Action::Set { state, value }, Some(_)) => {
                if let Store::Running(manager) = &mut self.store {
                    if manager.enter(state, value.clone()) {
                        self.typed = Some((state, value));
                    }
                }
            }
            (Action::Event { handler, .. }, None) => {
                if let Some(act) = self.acts.get(usize::from(handler)).cloned() {
                    self.act(act);
                }
            }
            (Action::Set { value, .. }, None) => {
                if let (Face::Ask(_) | Face::Task, Value::Text(text)) = (&self.face, value) {
                    self.request = text.to_string();
                    self.stale = true;
                }
            }
            (Action::Close, Some(id)) => self.act(Act::CloseApp(id)),
            (Action::Close, None) if self.face == Face::Launcher => self.face = Face::Closed,
            (Action::Menu, None) if self.face == Face::Launcher => {}
            (Action::Menu | Action::Close, None)
                if matches!(self.face, Face::Making(_) | Face::Answer) =>
            {
                self.act(Act::StopMaking);
            }
            (Action::Menu | Action::Close, _) => self.go(Face::Launcher),
        }
    }

    /// Looks for a version of the app that does the same with less work. It
    /// stops at a proposal; nothing is changed before the user says yes.
    pub fn improve(&mut self, id: AppId) -> Result<(), String> {
        self.improve_for(id, Objective::Latency)
    }

    fn improve_for(&mut self, id: AppId, objective: Objective) -> Result<(), String> {
        let under_way = |s: &Evolution| s.progress().stage != Stage::Finished;
        if self.session.as_ref().is_some_and(|s| under_way(&s.1)) {
            return Err(String::from("another app is being improved"));
        }
        let mut session = Evolution::new(id.clone(), objective, Policy::Suggest);
        if !session.start(true) {
            return Err(session.progress().words.clone());
        }
        self.session = Some((id, session, Rules::default()));
        self.go(Face::Dashboard);
        Ok(())
    }

    /// One piece of the search for a better version.
    fn search(&mut self, now_ns: u64) {
        let (Some((_, session, rules)), Store::Running(manager)) =
            (&mut self.session, &mut self.store)
        else {
            return;
        };
        let before = session.progress().stage;
        if matches!(before, Stage::Idle | Stage::Finished | Stage::Waiting) {
            return;
        }
        let after = session.step(manager, rules, now_ns).stage;
        self.working = true;
        if after == before {
            return;
        }
        self.stale = true;
        let waiting = session.proposal().map(|e| e.id);
        if let (Some(id), Face::Dashboard) = (waiting, &self.face) {
            self.go(Face::Experiment(id));
        }
    }

    /// All that the dashboard shows.
    fn state(&mut self) -> dashboard::State {
        let mut state = dashboard::State {
            facts: Some(self.facts.borrow().clone()),
            session: self
                .session
                .as_ref()
                .map(|(app, session, _)| dashboard::Session {
                    app: app.clone(),
                    progress: session.progress().clone(),
                    proposal: session.proposal().cloned(),
                }),
            ..dashboard::State::default()
        };
        if let Store::Running(manager) = &mut self.store {
            state.apps = Some(dashboard::apps(manager));
            let (experience, _) = Experience::load(manager.files());
            state.experience = Some(dashboard::Counts::of(&experience));
            let records = Records::new(manager.files()).list();
            state.experiments = records.ok().map(|r| r.0);
        }
        state
    }

    /// Has the model change an app as `request` says; the user then decides.
    pub fn change(&mut self, id: &AppId, request: &str) -> Result<(), String> {
        self.request = request.to_string();
        self.make(Some(id.clone()))
    }

    /// Gives the request to the model.
    fn make(&mut self, id: Option<AppId>) -> Result<(), String> {
        let request = self.request.clone();
        let found = match &id {
            None => None,
            Some(id) => {
                let manager = self.manager()?;
                let active = manager.manifest(id).map_err(|e| e.to_string())?.active;
                let source = manager
                    .version(id, active)
                    .map_err(|e| e.to_string())?
                    .source;
                let all = manager.versions(id).unwrap_or_default();
                let from = all.iter().find_map(|v| made_from(&v.note));
                Some((source, from.unwrap_or_else(|| id.as_str().to_string())))
            }
        };
        let change = found.as_ref().map(|(s, f)| (s.as_str(), Some(f.as_str())));
        let (job, shown) = if change.is_none() && request.trim().starts_with("original:") {
            let (memory, _) = Experience::load(self.manager()?.files());
            Making::with_repair(
                &request,
                change,
                app_host::builder::Repair::previous(&memory),
            )?
        } else {
            Making::begin(&request, change)?
        };
        self.job = Some(job);
        self.making = Some(shown);
        self.go(Face::Making(id));
        Ok(())
    }

    fn leave_task(&mut self) {
        if let Some(told) = self.told.take() {
            told.borrow_mut().stop = true;
        }
        if let Some((mut runner, mut tools)) = self.flow.take() {
            runner.cancel(&mut tools);
        }
        self.wished = None;
    }

    /// Gives the task to the model, with tools.
    fn ask(&mut self) -> Result<(), String> {
        self.leave_task();
        self.calls = AppCalls::new();
        let facts = Rc::clone(&self.facts);
        let (job, told) = Asking::begin(&self.request, facts, self.calls.toolbox())?;
        self.job = Some(job);
        self.told = Some(told);
        self.told_all = false;
        self.go(Face::Answer);
        Ok(())
    }

    fn keep_steps(&mut self) -> Result<(), String> {
        let told = self.told.clone().ok_or("nothing was done")?;
        let told = told.borrow();
        let made = match &told.steps {
            Some(Ok(made)) => made,
            Some(Err(why)) => return Err(why.clone()),
            None => return Err(String::from("no tool was used")),
        };
        let mut flow = made.workflow.clone();
        let files = self.manager()?.files();
        flow.name = workflow::free_name(files, &flow).map_err(|e| format!("{e:?}"))?;
        workflow::save(files, &mut flow).map_err(|e| format!("{e:?}"))?;
        self.go(Face::Flows);
        Ok(())
    }

    /// Does kept steps again, without the model. What changes an app asks.
    fn run_flow(&mut self, name: &str) -> Result<(), String> {
        self.leave_task();
        let files = self.manager()?.files();
        let flow = workflow::load(files, name).map_err(|e| format!("{e:?}"))?;
        self.calls = AppCalls::new();
        let tools = tools(Rc::clone(&self.facts), self.calls.toolbox())?;
        let may = Caps::READ_SYSTEM
            .with(Caps::READ_APPS)
            .with(Caps::DRAFT_APPS)
            .with(Caps::ACTIVATE_APPS);
        let runner = Runner::start(&flow, &[], may, &tools).map_err(|e| format!("{e:?}"))?;
        self.flow = Some((runner, tools));
        self.go(Face::Flow);
        Ok(())
    }

    /// One piece of the kept steps.
    fn follow(&mut self, now_ns: u64) {
        let Some((runner, tools)) = &mut self.flow else {
            return;
        };
        if runner.record().end.is_some() {
            return;
        }
        let steps = runner.record().steps.len();
        let asked = runner.pending().is_some();
        let turn = runner.step(now_ns, tools);
        self.working |= turn == workflow::Turn::Working;
        self.stale |= turn == workflow::Turn::Ended
            || steps != runner.record().steps.len()
            || asked != runner.pending().is_some();
        if let Store::Running(manager) = &mut self.store {
            self.calls.serve(manager, &mut NoFiles);
        }
        if self.wished.is_none() {
            self.wished = self.calls.take_job();
            self.stale |= self.wished.is_some();
        }
    }

    /// Does what the model calls for, and keeps its first wish.
    fn serve(&mut self) {
        let Some(told) = &self.told else {
            return;
        };
        let under_way = told.borrow().end.is_none();
        // Once more after the end, to show it.
        self.stale |= under_way || !self.told_all;
        self.told_all = !under_way;
        if under_way {
            if let Store::Running(manager) = &mut self.store {
                self.calls.serve(manager, &mut NoFiles);
            }
        }
        if self.wished.is_none() {
            self.wished = self.calls.take_job();
        }
    }

    /// Follows the model's work.
    fn watch(&mut self) {
        let Face::Making(id) = self.face.clone() else {
            return;
        };
        let Some(making) = self.making.clone() else {
            return self.go(Face::Ask(id));
        };
        self.stale = true;
        let end = making.borrow().end.as_ref().map(|end| match end {
            Ok(_) => Ok(()),
            Err(why) => Err(why.clone()),
        });
        match end {
            None => {}
            Some(Ok(())) => self.go(Face::Made(id)),
            Some(Err(why)) => {
                self.making = None;
                self.go(Face::Ask(id));
                self.say(format!("Not made: {why}"));
            }
        }
    }

    /// Installs what the model made. It is tested first, as every version is.
    fn keep(&mut self, id: Option<AppId>) -> Result<(), String> {
        let making = self.making.clone().ok_or("nothing was made")?;
        let shown = making.borrow();
        let Some(Ok(source)) = &shown.end else {
            return Err(String::from("nothing was made"));
        };
        let from = shown.made.template.unwrap_or("nothing");
        let note = format!("{MADE_FROM}{from}. Asked: {}", self.request);
        let manager = self.manager()?;
        let kept = match &id {
            Some(id) => manager.update(id, source, Origin::Model, &note, &GRANTED),
            None => manager.install_new(source, Origin::Model, &note, &GRANTED),
        };
        let kept = kept.map_err(|e| format!("not kept: {e}"))?;
        // Preview and discard must not write any experience. The app is
        // already installed, so a log failure must never trigger a second install.
        if let Some(repair) = shown.made.repair {
            let (mut memory, warning) = Experience::load(manager.files());
            if warning.is_none() {
                repair.remember(&mut memory);
                let _ = memory.save(manager.files());
            }
        }
        self.making = None;
        self.show_app(kept.id)
    }

    /// What became of a version is remembered with its experiment.
    fn learned(&mut self) {
        if let Store::Running(manager) = &mut self.store {
            let _ = reconcile(manager, &self.facts.borrow().device.clone(), "");
        }
    }

    fn notice(&mut self, notice: Notice) {
        match notice {
            Notice::Trapped { id, what } => {
                self.traps = self.traps.saturating_add(1);
                if self.face == Face::App(id.clone()) {
                    self.go(Face::Trouble(id, what));
                }
            }
            Notice::Committed { id, version } => {
                self.learned();
                let name = self.name_of(&id);
                self.say(format!("{name}: version {version} is kept"));
            }
            Notice::TakenBack { id, version, .. } => {
                self.learned();
                let name = self.name_of(&id);
                self.say(format!("{name} is back at version {version}"));
                // The version that is back works: on with it.
                if matches!(&self.face, Face::Trouble(at, _) if *at == id) {
                    if let Err(why) = self.show_app(id) {
                        self.say(why);
                    }
                }
            }
            Notice::Quarantined { id, .. } => {
                let name = self.name_of(&id);
                self.say(format!("{name} is not started by itself now"));
            }
            Notice::SaveFailed { id, why } => {
                let name = self.name_of(&id);
                self.say(format!("{name} not saved: {why}"));
            }
        }
    }

    /// The names of the states of the app `id`, read when its version changes.
    fn state_names(&mut self, id: &AppId) {
        let Store::Running(manager) = &mut self.store else {
            return;
        };
        let Ok(active) = manager.manifest(id).map(|m| m.active) else {
            return;
        };
        if matches!(&self.names, Some((i, v, _)) if i == id && *v == active) {
            return;
        }
        let names = manager.version(id, active).ok().and_then(|v| {
            applang::verify::from_bytes(&v.bytecode)
                .ok()
                .or_else(|| applang::compile(&v.source).ok())
                .map(|p| p.states)
        });
        self.names = Some((id.clone(), active, names.unwrap_or_default()));
    }

    /// Makes the face's view and gives it to the screen.
    fn render(&mut self) {
        if let Face::App(id) = self.face.clone() {
            self.state_names(&id);
        }
        let flows = match (&self.face, &mut self.store) {
            (Face::Flows, Store::Running(manager)) => {
                Some(workflow::list(manager.files()).map_err(|e| format!("{e:?}")))
            }
            _ => None,
        };
        let board = match &self.face {
            Face::Dashboard => Some(("Dashboard", dashboard::overview(&self.state()))),
            Face::Experiment(id) => {
                let id = *id;
                Some(("Experiment", dashboard::experiment(&self.state(), id)))
            }
            Face::History => Some(("History", dashboard::history(&self.state()))),
            _ => None,
        };
        let Some(screen) = &mut self.screen else {
            return;
        };
        if screen.face != self.face {
            screen.view = AppView::new(
                screen.info,
                whole(screen.info),
                self.theme,
                self.font,
                self.dpi,
            );
            screen.face = self.face.clone();
        }
        let Store::Running(manager) = &mut self.store else {
            return;
        };
        let said = self.notice.as_ref().map(|n| n.0.as_str());
        let none = |_: usize| None;
        let columns = if screen.info.width >= 800 && screen.info.width > screen.info.height {
            2
        } else {
            1
        };
        let name = |id: &AppId| {
            manager
                .manifest(id)
                .map_or_else(|_| id.as_str().to_string(), |m| m.name.clone())
        };
        let (title, page): (String, Page) = match &self.face {
            Face::Closed => return,
            Face::App(id) => {
                let names = self.names.as_ref().map_or(&[][..], |n| &n.2);
                let title = name(id);
                let states = |i: usize| names.get(i).and_then(|n| manager.state(id, n)).cloned();
                screen
                    .view
                    .show(said.unwrap_or(&title), manager.view(), &states);
                return;
            }
            Face::Launcher => (String::from("Apps"), faces::launcher(manager, columns)),
            Face::Menu(id) => (name(id), faces::menu(manager, id)),
            Face::Versions(id) | Face::ConfirmVersion(id, _) => {
                let asked = match self.face {
                    Face::ConfirmVersion(_, n) => Some(n),
                    _ => None,
                };
                let active = manager.manifest(id).map_or(0, |m| m.active);
                let title = format!("{} versions", name(id));
                let page = match manager.versions(id) {
                    Ok(list) => faces::versions(id, &list, active, asked),
                    Err(e) => faces::problem(&e.to_string()),
                };
                (title, page)
            }
            Face::ConfirmRemove(id) => {
                let name = name(id);
                (name.clone(), faces::remove(manager, id, &name))
            }
            Face::Source(id) => {
                let title = format!("{} source", name(id));
                let active = manager.manifest(id).map_or(0, |m| m.active);
                let page = match manager.version(id, active) {
                    Ok(v) => faces::source(id, &v.source),
                    Err(e) => faces::problem(&e.to_string()),
                };
                (title, page)
            }
            Face::Trouble(id, what) => (name(id), faces::trouble(manager, id, what)),
            Face::Task => {
                let request = Value::text(&self.request);
                let page = faces::task();
                self.acts = page.acts;
                let states = |i: usize| (i == 0).then(|| request.clone());
                screen
                    .view
                    .show(said.unwrap_or("Ask"), &page.nodes, &states);
                return;
            }
            Face::Answer => {
                let page = match &self.told {
                    Some(told) => {
                        faces::answer(&self.request, &told.borrow(), self.wished.as_ref())
                    }
                    None => faces::problem("nothing was asked"),
                };
                (String::from("Ask"), page)
            }
            Face::Flows => {
                let page = match flows {
                    Some(Ok(names)) => faces::flows(&names),
                    Some(Err(why)) => faces::problem(&why),
                    None => faces::problem("there is no store"),
                };
                (String::from("Saved steps"), page)
            }
            Face::Flow => {
                let page = match &self.flow {
                    Some((runner, _)) => faces::flow(runner, self.wished.as_ref()),
                    None => faces::problem("nothing runs"),
                };
                (String::from("Saved steps"), page)
            }
            Face::Ask(id) => {
                let title = id.as_ref().map_or(String::from("New app"), &name);
                let request = Value::text(&self.request);
                let page = faces::ask(id.as_ref());
                self.acts = page.acts;
                let states = |i: usize| (i == 0).then(|| request.clone());
                let title = said.unwrap_or(&title);
                screen.view.show(title, &page.nodes, &states);
                return;
            }
            Face::Dashboard | Face::Experiment(_) | Face::History => {
                let (title, page) = board.unwrap_or_default();
                let page = faces::board(page, self.face != Face::Dashboard);
                (String::from(title), page)
            }
            Face::Making(id) | Face::Made(id) => {
                let title = id.as_ref().map_or(String::from("New app"), &name);
                let page = match &self.making {
                    Some(making) => faces::making(id.as_ref(), &self.request, &making.borrow()),
                    None => faces::problem("nothing was made"),
                };
                (title, page)
            }
        };
        self.acts = page.acts;
        screen.view.show(said.unwrap_or(&title), &page.nodes, &none);
    }

    /// One bounded piece of work: input acted on, a slice of the app in front,
    /// and part of the picture drawn. False: it wants to close.
    pub fn step(&mut self, fb: &mut dyn Framebuffer, context: &GuestContext) -> bool {
        let info = fb.info();
        if self.screen.as_ref().is_none_or(|s| s.info != info) {
            self.screen = Some(Screen {
                view: AppView::new(info, whole(info), self.theme, self.font, self.dpi),
                info,
                face: self.face.clone(),
            });
            self.stale = true;
        }
        let now = context.now_ns;
        let actions = match &mut self.screen {
            Some(screen) => {
                screen.view.tick(now);
                screen.view.take_actions()
            }
            None => Vec::new(),
        };
        for action in actions {
            let before = self.face.clone();
            self.handle(action);
            // The rest belonged to the screen that is gone.
            if self.face != before {
                break;
            }
        }
        if self.face == Face::Closed {
            return false;
        }
        let mut facts = self.facts.borrow_mut();
        facts.up_seconds = now / 1_000_000_000;
        facts.millicelsius = context.temp_mc;
        if context.heap_total > 0 {
            facts.memory = Memory {
                free: Some(context.heap_free),
                total: Some(context.heap_total),
                ..facts.memory
            };
        }
        drop(facts);
        self.run(context);
        self.watch();
        self.serve();
        self.follow(now);
        self.search(now);
        if let Some((_, until)) = &mut self.notice {
            match until {
                None => *until = Some(now.saturating_add(NOTICE_NS)),
                Some(until) if now >= *until => {
                    self.notice = None;
                    self.stale = true;
                }
                Some(_) => {}
            }
        }
        if self.stale {
            self.stale = false;
            self.render();
        }
        if let Some(screen) = &mut self.screen {
            if screen.view.needs_paint() {
                screen.view.paint(fb);
            }
        }
        true
    }

    fn run(&mut self, context: &GuestContext) {
        let Store::Running(manager) = &mut self.store else {
            return;
        };
        // The caller may have opened, closed or removed apps.
        if let Face::App(id) = &self.face {
            if manager.front() != Some(id) {
                self.face = manager.front().cloned().map_or(Face::Launcher, Face::App);
                self.stale = true;
            }
        }
        let sensors: &dyn Sensors = match &self.sensors {
            Some(sensors) => sensors.as_ref(),
            None => context,
        };
        let mut host = host::DeskHost {
            sensors,
            outside: self.outside,
        };
        let before = manager.usage();
        let changed = manager.turn(context.now_ns, TURN_SLICE, &mut host);
        self.working = changed.view || manager.usage() != before;
        if changed.view {
            // A view from before the last key would take the key back.
            let behind = self.typed.as_ref().is_some_and(|(state, value)| {
                let editing = self.screen.as_ref().and_then(|s| s.view.editing());
                let held = self
                    .names
                    .as_ref()
                    .and_then(|(id, _, names)| manager.state(id, names.get(*state)?));
                editing == Some(*state) && held != Some(value) && manager.fault().is_none()
            });
            if !behind {
                self.typed = None;
                self.stale = true;
            }
        }
        for notice in changed.notices {
            self.notice(notice);
        }
    }
}

impl Guest for Desk<'_> {
    fn command(&self) -> &'static str {
        "apps"
    }

    /// `argument`: empty for the launcher, `make` and a wish for a new app,
    /// `change NAME:` and what to change, `improve NAME`, `ask` and a task for
    /// the model with its tools,
    /// else an app's name or id, or enough of it to fit only one.
    fn open(
        &mut self,
        argument: &str,
        fb: &mut dyn Framebuffer,
        context: &GuestContext,
    ) -> Result<(), String> {
        if context.heap_total > 0 && context.heap_free < LEAST_FREE {
            return Err(format!("needs {} MiB of free memory", LEAST_FREE >> 20));
        }
        self.started()?;
        self.go(Face::Launcher);
        let argument = argument.trim();
        if let Some(request) = argument.strip_prefix("make ") {
            self.request = request.to_string();
            self.make(None)?;
        } else if let Some(task) = argument.strip_prefix("ask ") {
            self.request = task.to_string();
            self.ask()?;
        } else if let Some(change) = argument.strip_prefix("change ") {
            let (name, request) = change
                .split_once(':')
                .ok_or("say it as: change NAME: what to change")?;
            let id = find(self.manager()?, name.trim())?;
            self.change(&id, request.trim())?;
        } else if let Some(name) = argument.strip_prefix("improve ") {
            let id = find(self.manager()?, name.trim())?;
            self.improve(id)?;
        } else if !argument.is_empty() {
            self.open_app(argument)?;
        }
        let info = fb.info();
        self.screen = Some(Screen {
            view: AppView::new(info, whole(info), self.theme, self.font, self.dpi),
            info,
            face: self.face.clone(),
        });
        Ok(())
    }

    fn input(&mut self, event: InputEvent) {
        if let Some(screen) = &mut self.screen {
            screen.view.input(event);
        }
    }

    fn turn(&mut self, app: &mut App, fb: &mut dyn Framebuffer, context: &GuestContext) -> bool {
        let (theme, font) = (app.theme(), app.settings().font);
        if (theme, font) != (self.theme, self.font) {
            (self.theme, self.font) = (theme, font);
            self.screen = None;
        }
        let open = self.step(fb, context);
        if let Some(job) = self.job.take() {
            if let Err(why) = app.start_job(job) {
                self.making = None;
                self.told = None;
                match self.face.clone() {
                    Face::Making(id) => self.go(Face::Ask(id)),
                    Face::Answer => self.go(Face::Task),
                    _ => {}
                }
                self.say(format!("Not now: {why}"));
            }
        }
        open
    }

    fn redraw(&mut self) {
        if let Some(screen) = &mut self.screen {
            screen.view.invalidate();
        }
    }

    fn close(&mut self) {
        if let Store::Running(manager) = &mut self.store {
            let open: Vec<AppId> = manager
                .list()
                .iter()
                .map(|m| m.id.clone())
                .filter(|id| manager.is_open(id))
                .collect();
            for id in open {
                manager.close(&id);
            }
        }
        if let Some(making) = self.making.take() {
            making.borrow_mut().stop = true;
        }
        self.leave_task();
        self.job = None;
        if let Some((_, session, _)) = &mut self.session {
            session.cancel();
        }
        self.screen = None;
        self.acts = Vec::new();
        self.notice = None;
        self.names = None;
        self.typed = None;
        self.face = Face::Launcher;
        self.stale = true;
        self.working = false;
    }

    fn is_busy(&self) -> bool {
        let making = matches!(self.face, Face::Making(_))
            || self.told.as_ref().is_some_and(|t| t.borrow().end.is_none());
        self.screen
            .as_ref()
            .is_some_and(|s| making || self.working || s.view.needs_paint() || s.view.is_gliding())
    }

    fn targets(&self) -> Vec<(String, Rect)> {
        let view = self.screen.as_ref().map(|s| &s.view);
        let all = view.map(AppView::targets).unwrap_or_default();
        let seen = all.into_iter().filter(|t| t.visible.w > 0);
        seen.map(|t| (one_line(&format!("{:?}:{}", t.kind, t.label)), t.visible))
            .collect()
    }

    fn trace(&self) -> Option<String> {
        let mut line = format!("{:?}", self.face);
        if let Some(making) = &self.making {
            let shown = making.borrow();
            let _ = write!(line, " {} {:?}", shown.doing, shown.made);
            if let Some(Ok(source)) = &shown.end {
                let _ = write!(line, " source {source:?}");
            }
        }
        if let Some(told) = &self.told {
            let told = told.borrow();
            let _ = write!(line, " {:?} {:?} {:?}", told.lines, told.end, self.wished);
        }
        if let Some((said, _)) = &self.notice {
            let _ = write!(line, " said {said:?}");
        }
        if let (Face::App(id), Store::Running(manager)) = (&self.face, &self.store) {
            if let Ok(manifest) = manager.manifest(id) {
                let _ = write!(line, " version {}", manifest.active);
            }
            for name in manager.state_names(id) {
                let value = manager.state(id, name).map(|v| v.show(60));
                let _ = write!(line, " {name}={}", value.unwrap_or_default());
            }
        }
        if let Some((runner, _)) = &self.flow {
            let _ = write!(line, " {:?}", runner.record());
        }
        if let Some((_, session, _)) = &self.session {
            let _ = write!(line, " session {:?}", session.progress());
        }
        Some(one_line(&line))
    }

    fn report(&self) -> Option<String> {
        let Store::Running(manager) = &self.store else {
            return None;
        };
        let open = manager.list().iter().filter(|m| manager.is_open(&m.id));
        Some(format!(
            "apps={} open={} app_memory={} traps={}",
            manager.list().len(),
            open.count(),
            manager.memory(),
            self.traps
        ))
    }
}

/// An app's text must not begin a line of the console.
fn one_line(text: &str) -> String {
    let clean = |c: char| if c.is_control() { ' ' } else { c };
    text.chars().map(clean).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_counts_slips() {
        assert_eq!(distance("notes", "notes"), 0);
        assert_eq!(distance("notes", "noets"), 2);
        assert_eq!(distance("calculator", "calculater"), 1);
        assert_eq!(distance("", "abc"), 3);
    }
}
