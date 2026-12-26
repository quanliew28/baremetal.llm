//! A task for the local model with tools, as a job of the app's.

use alloc::boxed::Box;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, Check, Event, State, Turn};
use agent::system::{Facts, Model, System};
use agent::tools::basic::Calculator;
use app_host::model::AppId;
use app_host::tools::AppTools;
use app_host::workflow::{from_history, Made};

use super::model::Talk;
use super::Lent;
use crate::app::job::ModelJob;
use crate::engine::{Engine, StepSignal};

/// It reads, and hands wishes for apps to the user's screen. Nothing the user
/// runs is changed by it.
const MAY: Caps = Caps::READ_SYSTEM
    .with(Caps::READ_APPS)
    .with(Caps::DRAFT_APPS);
/// All tools together would take most of a small context.
const TOOLS: &[&str] = &[
    "system.stats",
    "system.memory",
    "system.model_info",
    "calculator.evaluate",
    "apps.list",
    "apps.inspect",
    "apps.create",
    "apps.edit",
    "apps.evolve",
];
const MAX_LINES: usize = 40;

/// How it goes, for the screen.
#[derive(Debug, Default)]
pub struct Told {
    pub lines: Vec<String>,
    /// The answer and what is known of it, or why there is none.
    pub end: Option<Result<(String, Check), String>>,
    /// Its calls as steps that can be kept and done again without the model,
    /// or why they cannot.
    pub steps: Option<Result<Made, String>>,
    /// Set by the screen: give up.
    pub stop: bool,
}

/// The tools of a run, of the model's or of kept steps.
pub fn tools(facts: Rc<RefCell<Facts>>, apps: AppTools) -> Result<Registry, String> {
    Registry::new(vec![
        Box::new(System(facts)),
        Box::new(Calculator),
        Box::new(apps),
    ])
    .map_err(|e| format!("two tools are named {}", e.0))
}

pub struct Asking {
    agent: Agent,
    tools: Registry,
    talk: Talk,
    facts: Rc<RefCell<Facts>>,
    told: Rc<RefCell<Told>>,
}

impl core::fmt::Debug for Asking {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Asking").finish_non_exhaustive()
    }
}

impl Asking {
    pub fn begin(
        task: &str,
        facts: Rc<RefCell<Facts>>,
        apps: AppTools,
    ) -> Result<Lent<Told>, String> {
        let tools = tools(Rc::clone(&facts), apps)?;
        let mut agent = Agent::new();
        let budget = Budget {
            recheck: true,
            ..Budget::default()
        };
        agent
            .start(task, MAY, budget, Some(TOOLS))
            .map_err(|e| format!("this cannot be asked: {e:?}"))?;
        let told = Rc::new(RefCell::new(Told::default()));
        let asking = Self {
            agent,
            tools,
            talk: Talk::default(),
            facts,
            told: Rc::clone(&told),
        };
        Ok((Box::new(asking), told))
    }

    fn end(&mut self) {
        let end = match self.agent.outcome() {
            Some(o) if o.state == State::Completed => {
                Ok((o.answer.clone().unwrap_or_default(), o.check))
            }
            Some(o) => Err(o.reason.clone().unwrap_or_else(|| "it failed".to_string())),
            None => Err("it was stopped".to_string()),
        };
        let mut told = self.told.borrow_mut();
        let called = self
            .agent
            .records()
            .iter()
            .any(|r| r.ok && !r.call.is_empty());
        if end.is_ok() && called {
            let run = self.agent.history();
            let name = AppId::from_name(&run.task);
            let steps = from_history(name.as_str(), &run, &self.tools);
            told.steps = Some(steps.map_err(|e| format!("{e:?}")));
        }
        told.end = Some(end);
    }
}

impl ModelJob for Asking {
    fn turn(
        &mut self,
        engine: &mut dyn Engine,
        now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> bool {
        if self.told.borrow().stop {
            return false;
        }
        let stats = engine.stats();
        let small = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        {
            let mut facts = self.facts.borrow_mut();
            facts.prompt_tokens_per_second = stats.prefill_tok_s;
            facts.reply_tokens_per_second = stats.decode_tok_s;
            facts.memory.weights = stats.weight_bytes;
            facts.memory.context = stats.kv_cache_bytes;
            let model = facts.model.get_or_insert_with(Model::default);
            model.context_used = small(stats.context_used);
            model.context_limit = small(stats.context_limit);
        }
        let model = &mut self.talk.with_signal(engine, signal);
        let turn = self.agent.turn(now_ns, model, &mut self.tools);
        for event in self.agent.take_events() {
            let line = match event {
                Event::State(_) => continue,
                Event::Called(tool) => format!("used {tool}"),
                Event::Returned { ok: true, .. } => continue,
                Event::Returned { tool, ok: false } => format!("{tool} refused"),
                Event::Note(note) => note,
            };
            let lines = &mut self.told.borrow_mut().lines;
            if lines.len() < MAX_LINES {
                lines.push(line);
            }
        }
        if turn == Turn::Working {
            return true;
        }
        self.end();
        false
    }

    fn cancel(&mut self, engine: &mut dyn Engine) {
        if self.told.borrow().end.is_none() {
            self.agent
                .cancel(&mut self.talk.with(engine), &mut self.tools);
            self.end();
        }
    }
}
