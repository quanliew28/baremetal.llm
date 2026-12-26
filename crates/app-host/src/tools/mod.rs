//! The tools with which a local model works on apps, and reads what is known
//! about them.
//!
//! [`Desk`] is a counter between the tools and the platform. The tools
//! ([`Desk::toolbox`]) only put a call on it; the platform, which owns the
//! [`Manager`], runs the call in [`Desk::serve`] once a turn of its main loop.
//! So the tools never hold the manager or its files. See
//! `docs/self-evolution/TOOLS.md`.
//!
//! There is deliberately no tool to approve a proposal, edit trusted tests,
//! grant a permission, delete an app or write a file.

mod apps;
mod change;
mod files;
mod out;
mod records;
mod specs;

use alloc::collections::VecDeque;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use agent::tools::{ToolError, ToolSpec, Toolbox, Work};
use agent::Value;

use crate::evolve::{Evolution, Policy};
use crate::manager::Manager;
use crate::model::{AppId, Tested};
use crate::score::Objective;

pub use files::{NoFiles, TextFiles, MAX_FILES, MAX_NAME_BYTES};
pub use specs::{MAX_SOURCE, SPECS};

/// The longest result of any tool, as the agent writes it. It is the agent's
/// default for one result, so nothing is cut a second time.
pub const MAX_RESULT: usize = 1024;
/// Requests for the platform that wait at most.
pub const MAX_JOBS: usize = 4;

/// What the model asked for that takes more than one turn. The platform takes
/// it with [`Desk::take_job`] and decides what becomes of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Job {
    /// For the app builder.
    Create { request: String },
    /// For the app builder.
    Edit { app: AppId, request: String },
    /// For the evolution engine; see [`Job::evolution`].
    Evolve { app: AppId, objective: Objective },
}

impl Job {
    /// The session of an [`Job::Evolve`]: it stops at a proposal that waits
    /// for the user.
    pub fn evolution(&self) -> Option<Evolution> {
        match self {
            Self::Evolve { app, objective } => {
                Some(Evolution::new(app.clone(), *objective, Policy::Suggest))
            }
            _ => None,
        }
    }
}

/// The last `apps.test` of an app.
struct Run {
    app: AppId,
    version: u32,
    tested: Tested,
    failure: Option<String>,
}

#[derive(Default)]
struct State {
    /// The call that waits to be served.
    call: Option<(&'static str, Value)>,
    answer: Option<Result<Value, ToolError>>,
    jobs: VecDeque<Job>,
    runs: Vec<Run>,
}

/// The handle shared by the tools and the platform; cloning shares it.
#[derive(Clone, Default)]
pub struct Desk(Rc<RefCell<State>>);

impl core::fmt::Debug for Desk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Desk")
    }
}

impl Desk {
    pub fn new() -> Self {
        Self::default()
    }

    /// The tools, for the agent's registry.
    pub fn toolbox(&self) -> AppTools {
        AppTools(self.clone())
    }

    /// Runs the call that waits, if one does. `true`: it did.
    pub fn serve(&self, manager: &mut Manager<'_>, texts: &mut dyn TextFiles) -> bool {
        let Some((name, input)) = self.0.borrow_mut().call.take() else {
            return false;
        };
        let answer = self.run(name, &input, manager, texts);
        self.0.borrow_mut().answer = Some(answer);
        true
    }

    /// The oldest request for the platform.
    pub fn take_job(&self) -> Option<Job> {
        self.0.borrow_mut().jobs.pop_front()
    }

    fn run(
        &self,
        name: &str,
        input: &Value,
        manager: &mut Manager<'_>,
        texts: &mut dyn TextFiles,
    ) -> Result<Value, ToolError> {
        match name {
            "apps.list" => apps::list(manager, input),
            "apps.inspect" => apps::inspect(self, manager, input),
            "apps.versions" => apps::versions(manager, input),
            "apps.test_results" => apps::test_results(self, manager, input),
            "experiments.history" => records::history(manager, input),
            "experience.search" => records::search(manager, input),
            "benchmark.last" => records::benchmark(manager, input),
            "files.list" => files::list(texts, input),
            "files.search" => files::search(texts, input),
            "files.read" => files::read(texts, input),
            "apps.create" => change::create(self, input),
            "apps.edit" => change::edit(self, manager, input),
            "apps.evolve" => change::evolve(self, manager, input),
            "apps.test" => change::test(self, manager, input),
            "apps.open" => change::open(manager, input),
            "apps.close" => change::close(manager, input),
            "apps.update" => change::update(manager, input),
            "apps.rollback" => change::rollback(manager, input),
            _ => Err(ToolError::UnknownTool),
        }
    }

    fn queue(&self, job: Job) -> Result<(), ToolError> {
        let mut state = self.0.borrow_mut();
        if state.jobs.len() >= MAX_JOBS {
            return Err(ToolError::Failed(String::from(
                "too many requests are waiting",
            )));
        }
        state.jobs.push_back(job);
        Ok(())
    }

    fn keep_run(&self, run: Run, manager: &Manager<'_>) {
        let mut state = self.0.borrow_mut();
        // One of each app that is there.
        state
            .runs
            .retain(|r| r.app != run.app && manager.manifest(&r.app).is_ok());
        state.runs.push(run);
    }

    fn last_run(&self, app: &AppId, version: u32) -> Option<(Tested, Option<String>)> {
        let state = self.0.borrow();
        let run = state
            .runs
            .iter()
            .find(|r| r.app == *app && r.version == version)?;
        Some((run.tested, run.failure.clone()))
    }
}

/// The tools of a [`Desk`].
#[derive(Debug)]
pub struct AppTools(Desk);

impl Toolbox for AppTools {
    fn specs(&self) -> &[ToolSpec] {
        SPECS
    }

    fn begin(&mut self, tool: &ToolSpec, input: &Value, _: u64) -> Result<Work, ToolError> {
        let mut state = self.0 .0.borrow_mut();
        state.answer = None;
        state.call = Some((tool.name, input.clone()));
        Ok(Work::Running)
    }

    fn poll(&mut self, _: u64) -> Result<Work, ToolError> {
        let mut state = self.0 .0.borrow_mut();
        match state.answer.take() {
            Some(answer) => answer.map(Work::Done),
            None if state.call.is_some() => Ok(Work::Running),
            None => Err(ToolError::Cancelled),
        }
    }

    fn cancel(&mut self) {
        let mut state = self.0 .0.borrow_mut();
        state.call = None;
        state.answer = None;
    }
}
