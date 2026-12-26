//! The loop: the model writes, its call is checked and run, the result goes
//! back, until there is an answer or a limit is reached.
//!
//! Why every run ends: each reply asked of the model counts against
//! [`Budget::steps`]; a reply holds at most [`MAX_CALLS`] calls, each of which
//! ends within its tool's own time; between those, a turn either moves to the
//! next state or waits for the model, and waiting is bounded by
//! [`Budget::wall_ns`], [`Budget::tokens`] and [`MAX_REPLY`]. So the number of
//! steps is bounded whatever the model writes, and the time whatever it does,
//! as long as `now_ns` goes on.
//!
//! No tool can start a run: [`Toolbox::begin`](crate::tools::Toolbox::begin)
//! is given neither a model nor an agent, and the model in use is borrowed by
//! the turn that calls the tool.
//!
//! Only the model's own reply is ever read for calls. Results and every other
//! text are data.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::call::{self, Dialect};
use crate::context;
use crate::grammar::Grammar;
use crate::history::{
    crc32, History, Record, MAX_NUMBERS, MAX_ONLY, MAX_PENDING, MAX_RECORDS, SHORT,
};
use crate::policy::{Budget, Caps};
use crate::registry::Registry;
use crate::tools::{Effect, ToolError, ToolSpec, Work};
use crate::Value;

pub use crate::history::MAX_TASK;

pub use crate::call::MAX_CALLS;
/// Bytes of one reply.
pub const MAX_REPLY: usize = 32 * 1024;
/// The most [`Budget::result_bytes`] can be in effect.
const MAX_RESULT: usize = 8 * 1024;
/// Tokens kept free for the reply; with less, a new conversation is opened.
const SPARE_ROOM: usize = 256;
const LEAST_ROOM: usize = 32;
const MAX_EVENTS: usize = 64;

/// Where a run stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    /// Choosing what the model is told and which tools it gets.
    Planning,
    Generating,
    Validating,
    Executing,
    /// The result is made ready for the model.
    Observing,
    /// The answer is checked against what the tools said.
    Evaluating,
    /// A faulty reply is given back with what was wrong.
    Repairing,
    Completed,
    Cancelled,
    Failed,
}

impl State {
    pub fn ended(self) -> bool {
        matches!(self, Self::Completed | Self::Cancelled | Self::Failed)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelStep {
    /// Nothing to show yet.
    Working,
    /// The next piece of the reply.
    Text(String),
    /// The reply is complete. `cut`: at the token limit, not by the model.
    Done {
        cut: bool,
    },
    Failed(String),
}

/// Whose words a message is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum From {
    User,
    /// What the tools gave back, without the tags the model's template puts
    /// around it. Every `<` in it is escaped.
    Tools,
}

/// The loaded model, used for one conversation of the agent's own.
pub trait Model {
    /// How it was taught to write calls.
    fn dialect(&self) -> Dialect {
        Dialect::XmlShort
    }
    /// A new conversation. `false`: this model has no system turn, and the
    /// text must be put before the first message.
    fn open(&mut self, system: &str) -> Result<bool, String>;
    /// The next message of the user's side. Within `limit` tokens the reply
    /// follows `grammar`, if the model can be held to one.
    fn say(
        &mut self,
        message: &str,
        from: From,
        grammar: Option<Grammar>,
        limit: usize,
        now_ns: u64,
    ) -> Result<(), String>;
    /// One bounded piece of work.
    fn step(&mut self, now_ns: u64) -> ModelStep;
    /// Tokens written in the current or last reply.
    fn written(&self) -> usize;
    /// Tokens the conversation can still take.
    fn room(&self) -> usize;
    fn cancel(&mut self);
}

/// What one call of [`Agent::turn`] left behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// No run was started.
    Idle,
    /// Call again.
    Working,
    /// See [`Agent::outcome`].
    Ended,
}

/// Whether the numbers of the answer are those the tools gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Every number in the answer is in a result of this run, or repeats one
    /// of the task beside one that is.
    Verified,
    /// The answer has a number that neither a tool nor the task gave.
    Unverified,
    NoTools,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// `Completed`, `Cancelled` or `Failed`.
    pub state: State,
    pub answer: Option<String>,
    /// Why there is no answer.
    pub reason: Option<String>,
    pub check: Check,
}

/// For the screen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub state: State,
    pub step: u16,
    /// The tool that is running.
    pub tool: Option<&'static str>,
    pub tokens: u32,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    State(State),
    Called(&'static str),
    Returned {
        tool: &'static str,
        ok: bool,
    },
    /// Something worth a line: a fault, a new conversation, why it ended.
    Note(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartError {
    /// A run is going on.
    Busy,
    EmptyTask,
    /// Over [`MAX_TASK`] bytes.
    TaskTooLong,
    /// Too many or too long names in `only`.
    TooManyTools,
}

/// Why a kept run does not go on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Interrupted {
    /// It may have been within this tool, which changes what the user runs.
    /// Whether it did is for the user to see.
    Activating(String),
    /// There is nothing left to do.
    Ended,
}

/// The reply being worked on.
#[derive(Debug, Default)]
struct Step {
    reply: String,
    cut: bool,
    calls: VecDeque<call::Call>,
    /// The call now run, and the name of its tool if there is one.
    current: Option<(call::Call, Option<&'static str>)>,
    result: Option<Result<Value, ToolError>>,
    running: bool,
    started_ns: u64,
    responses: String,
    from_tools: bool,
    answer: String,
    tokens: u32,
}

#[derive(Debug)]
pub struct Agent {
    state: State,
    caps: Caps,
    budget: Budget,
    run: History,
    /// `run` at the last step boundary.
    saved: History,
    offered: Vec<ToolSpec>,
    /// For replies in this run; its copies share what is large.
    grammar: Option<Grammar>,
    system: String,
    /// The system text has to be put before the first message.
    inline_system: bool,
    /// Whether this conversation has had a message.
    talked: bool,
    message: String,
    from: From,
    dialect: Dialect,
    said: bool,
    step: Step,
    last_ns: Option<u64>,
    paused_at: Option<u64>,
    postpone_ns: u64,
    outcome: Option<Outcome>,
    progress: Progress,
    events: VecDeque<Event>,
}

impl Default for Agent {
    fn default() -> Self {
        Self::new()
    }
}

impl Agent {
    pub fn new() -> Self {
        Self {
            state: State::Idle,
            caps: Caps::NONE,
            budget: Budget::default(),
            run: History::default(),
            saved: History::default(),
            offered: Vec::new(),
            grammar: None,
            system: String::new(),
            inline_system: false,
            talked: false,
            message: String::new(),
            from: From::User,
            dialect: Dialect::XmlShort,
            said: false,
            step: Step::default(),
            last_ns: None,
            paused_at: None,
            postpone_ns: 0,
            outcome: None,
            progress: Progress {
                state: State::Idle,
                step: 0,
                tool: None,
                tokens: 0,
                text: String::new(),
            },
            events: VecDeque::new(),
        }
    }

    /// Begins a run. `only` names the tools to offer; of those, and of all
    /// without it, only the ones `caps` allows are offered.
    pub fn start(
        &mut self,
        task: &str,
        caps: Caps,
        budget: Budget,
        only: Option<&[&str]>,
    ) -> Result<(), StartError> {
        if self.state != State::Idle && !self.state.ended() {
            return Err(StartError::Busy);
        }
        if task.trim().is_empty() {
            return Err(StartError::EmptyTask);
        }
        if task.len() > MAX_TASK {
            return Err(StartError::TaskTooLong);
        }
        if only.is_some_and(|o| o.len() > MAX_ONLY || o.iter().any(|n| n.len() > SHORT)) {
            return Err(StartError::TooManyTools);
        }
        let run = History {
            task: task.to_string(),
            only: only.map(|o| o.iter().map(ToString::to_string).collect()),
            ..History::default()
        };
        self.begin(run, caps, budget);
        Ok(())
    }

    /// Goes on with a run kept by [`Agent::history`], with what it has used
    /// already counted. The caller says again what it may do.
    pub fn resume(history: History, caps: Caps, budget: Budget) -> Result<Self, Interrupted> {
        if history.ended || history.task.is_empty() {
            return Err(Interrupted::Ended);
        }
        if let Some(tool) = history.activating {
            return Err(Interrupted::Activating(tool));
        }
        let mut agent = Self::new();
        agent.begin(history, caps, budget);
        Ok(agent)
    }

    fn begin(&mut self, run: History, caps: Caps, mut budget: Budget) {
        budget.steps = budget.steps.saturating_sub(run.lost_steps);
        budget.tokens = budget.tokens.saturating_sub(run.lost_tokens);
        *self = Self {
            caps,
            budget,
            saved: run.clone(),
            run,
            ..Self::new()
        };
        self.progress.step = self.run.steps;
        self.progress.tokens = self.run.tokens;
        self.enter(State::Planning);
    }

    /// The run as of its last step boundary, to be kept after each turn.
    pub fn history(&self) -> History {
        let mut history = self.saved.clone();
        history.activating = self.run.activating.clone();
        history.used_ns = self.run.used_ns;
        if !history.ended {
            // The step under way will be done again, but not for nothing.
            let steps = self.run.steps.saturating_sub(self.saved.steps);
            let tokens = self.run.tokens.max(self.progress.tokens);
            let tokens = tokens.saturating_sub(self.saved.tokens);
            history.lost_steps = history.lost_steps.saturating_add(steps);
            history.lost_tokens = history.lost_tokens.saturating_add(tokens);
        }
        history.ended = self.state.ended();
        history
    }

    /// What the run has done, the step under way included.
    pub fn records(&self) -> &[Record] {
        &self.run.records
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn outcome(&self) -> Option<&Outcome> {
        self.outcome.as_ref()
    }

    pub fn progress(&self) -> &Progress {
        &self.progress
    }

    /// What happened since this was last asked.
    pub fn take_events(&mut self) -> Vec<Event> {
        self.events.drain(..).collect()
    }

    /// The platform stops giving turns; the time until [`Agent::unpause`]
    /// does not count.
    pub fn pause(&mut self, now_ns: u64) {
        if self.paused_at.is_none() {
            self.tick(now_ns);
            self.paused_at = Some(now_ns);
        }
    }

    pub fn unpause(&mut self, now_ns: u64) {
        if let Some(since) = self.paused_at.take() {
            self.postpone_ns = self
                .postpone_ns
                .saturating_add(now_ns.saturating_sub(since));
            if self.last_ns.is_some() {
                self.last_ns = Some(now_ns);
            }
        }
    }

    /// Ends the run now; the model and the running tool are cancelled.
    pub fn cancel(&mut self, model: &mut dyn Model, tools: &mut Registry) {
        if self.state != State::Idle && !self.state.ended() {
            self.end(State::Cancelled, "cancelled", model, tools);
        }
    }

    /// One bounded piece of work.
    pub fn turn(&mut self, now_ns: u64, model: &mut dyn Model, tools: &mut Registry) -> Turn {
        if self.state == State::Idle {
            return Turn::Idle;
        }
        if self.state.ended() {
            return Turn::Ended;
        }
        if self.paused_at.is_some() {
            return Turn::Working;
        }
        self.tick(now_ns);
        if self.postpone_ns > 0 {
            tools.postpone(core::mem::take(&mut self.postpone_ns));
        }
        if self.run.used_ns >= self.budget.wall_ns {
            self.fail("time limit", model, tools);
        } else {
            match self.state {
                State::Planning => self.plan(model, tools),
                State::Generating if self.said => self.generate(now_ns, model, tools),
                State::Generating => self.say(now_ns, model, tools),
                State::Validating => self.validate(model, tools),
                State::Executing => self.execute(now_ns, model, tools),
                State::Observing => self.observe(model, tools),
                State::Repairing => self.next_message(),
                State::Evaluating => self.evaluate(),
                State::Idle | State::Completed | State::Cancelled | State::Failed => {}
            }
        }
        match self.state.ended() {
            true => Turn::Ended,
            false => Turn::Working,
        }
    }

    fn tick(&mut self, now_ns: u64) {
        if self.paused_at.is_some() {
            return;
        }
        if let Some(last) = self.last_ns {
            self.run.used_ns = self.run.used_ns.saturating_add(now_ns.saturating_sub(last));
        }
        self.last_ns = Some(now_ns);
    }

    fn event(&mut self, event: Event) {
        if self.events.len() >= MAX_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    fn enter(&mut self, state: State) {
        if self.state != state {
            self.state = state;
            self.progress.state = state;
            self.event(Event::State(state));
        }
    }

    fn note(&mut self, text: &str) {
        let text = context::cut(text, SHORT);
        self.progress.text = text.clone();
        self.event(Event::Note(text));
    }

    fn end(&mut self, state: State, reason: &str, model: &mut dyn Model, tools: &mut Registry) {
        model.cancel();
        tools.cancel();
        self.progress.tool = None;
        self.note(reason);
        self.outcome = Some(Outcome {
            state,
            answer: None,
            reason: Some(reason.to_string()),
            check: Check::NoTools,
        });
        self.enter(state);
    }

    fn fail(&mut self, reason: &str, model: &mut dyn Model, tools: &mut Registry) {
        self.end(State::Failed, reason, model, tools);
    }

    fn only_allows(&self, name: &str) -> bool {
        self.run
            .only
            .as_ref()
            .is_none_or(|only| only.iter().any(|n| n == name))
    }

    fn plan(&mut self, model: &mut dyn Model, tools: &mut Registry) {
        self.offered = tools
            .specs()
            .filter(|s| self.caps.contains(s.needs) && self.only_allows(s.name))
            .copied()
            .collect();
        self.system = {
            self.dialect = model.dialect();
            context::system(&self.offered, self.dialect)
        };
        // An answer is always allowed, so a tool is never forced.
        self.grammar = match self.dialect {
            Dialect::Json => None,
            Dialect::Xml | Dialect::XmlShort => Grammar::call(&self.offered, true).ok(),
        };
        self.message = self.fresh_message();
        if self.open(model, tools) {
            self.enter(State::Generating);
        }
    }

    fn open(&mut self, model: &mut dyn Model, tools: &mut Registry) -> bool {
        // What follows is then only what the tools gave; the task is the
        // user's and goes with the rules.
        self.from = match self.saved.pending.is_empty() {
            true => From::User,
            false => From::Tools,
        };
        if self.from == From::Tools {
            self.system = context::system(&self.offered, self.dialect);
            self.system.push_str("The user's task, already begun: ");
            self.system.push_str(&self.run.task);
            self.system.push('\n');
        }
        match model.open(&self.system) {
            Ok(has_system) => {
                self.inline_system = !has_system;
                self.talked = false;
                true
            }
            Err(why) => {
                self.fail(&format!("the model failed: {why}"), model, tools);
                false
            }
        }
    }

    /// The first message of a conversation that takes over the run.
    fn fresh_message(&self) -> String {
        let pending = &self.saved.pending;
        if pending.is_empty() {
            return self.run.task.clone();
        }
        let summary = context::summary(&self.run.records);
        format!("{summary}{pending}")
    }

    /// The message as sent, and the tokens it may take, on the high side.
    fn outgoing(&self) -> (String, usize) {
        let text = match self.inline_system && !self.talked {
            true => format!("{}\n{}", self.system, self.message),
            false => self.message.clone(),
        };
        let tokens = text.len() / 3;
        (text, tokens)
    }

    fn say(&mut self, now_ns: u64, model: &mut dyn Model, tools: &mut Registry) {
        if self.run.steps >= self.budget.steps {
            return self.fail("step limit", model, tools);
        }
        if self.run.tokens >= self.budget.tokens {
            return self.fail("token limit", model, tools);
        }
        let (mut text, mut needs) = self.outgoing();
        if self.talked && model.room() < needs + SPARE_ROOM {
            self.note("the conversation is full; a new one is opened");
            self.message = self.fresh_message();
            if !self.open(model, tools) {
                return;
            }
            (text, needs) = self.outgoing();
        }
        if model.room() < needs + LEAST_ROOM {
            // Without the last results, only what was done.
            self.message = context::summary(&self.run.records);
            (text, needs) = self.outgoing();
            if model.room() < needs + LEAST_ROOM {
                return self.fail("no room left in the model's context", model, tools);
            }
        }
        let limit = (self.budget.tokens - self.run.tokens) as usize;
        if let Err(why) = model.say(&text, self.from, self.grammar.clone(), limit, now_ns) {
            return self.fail(&format!("the model failed: {why}"), model, tools);
        }
        self.talked = true;
        self.said = true;
        self.run.steps += 1;
        self.progress.step = self.run.steps;
        self.step = Step::default();
    }

    fn generate(&mut self, now_ns: u64, model: &mut dyn Model, tools: &mut Registry) {
        let piece = model.step(now_ns);
        let written = u32::try_from(model.written()).unwrap_or(u32::MAX);
        let tokens = self.run.tokens.saturating_add(written);
        self.progress.tokens = tokens;
        self.step.tokens = written;
        if tokens > self.budget.tokens {
            return self.fail("token limit", model, tools);
        }
        match piece {
            ModelStep::Working => {}
            ModelStep::Text(text) => {
                if self.step.reply.len().saturating_add(text.len()) > MAX_REPLY {
                    model.cancel();
                    self.run.tokens = tokens;
                    self.fault("your reply was too long", model, tools);
                } else {
                    self.step.reply.push_str(&text);
                }
            }
            ModelStep::Done { cut } => {
                self.run.tokens = tokens;
                if cut && tokens >= self.budget.tokens {
                    return self.fail("token limit", model, tools);
                }
                self.step.cut = cut;
                self.enter(State::Validating);
            }
            ModelStep::Failed(why) => self.fail(&format!("the model failed: {why}"), model, tools),
        }
    }

    fn record(&mut self, call: &str, result: &str, ok: bool) {
        if self.run.records.len() >= MAX_RECORDS {
            self.run.records.remove(0);
        }
        let started_ns = match call.is_empty() {
            true => self.run.used_ns,
            false => self.step.started_ns,
        };
        self.run.records.push(Record {
            step: self.run.steps,
            asked: context::plain(&self.message, SHORT),
            call: context::cut(call, SHORT),
            result: context::plain(result, SHORT),
            ok,
            started_ns,
            took_ns: self.run.used_ns.saturating_sub(started_ns),
            tokens: self.step.tokens,
        });
    }

    /// Counts a reply that was no use. `false`: that was one too many.
    fn count_fault(&mut self, model: &mut dyn Model, tools: &mut Registry) -> bool {
        if self.run.repairs >= self.budget.repairs {
            self.fail("too many faulty replies in a row", model, tools);
            return false;
        }
        self.run.repairs += 1;
        true
    }

    /// A reply with nothing to run.
    fn fault(&mut self, what: &str, model: &mut dyn Model, tools: &mut Registry) {
        self.record("", what, false);
        self.note(what);
        if self.count_fault(model, tools) {
            self.step.responses = format!(
                "That reply could not be used: {}. Reply again.",
                context::plain(what, SHORT)
            );
            self.step.from_tools = false;
            self.enter(State::Repairing);
        }
    }

    fn validate(&mut self, model: &mut dyn Model, tools: &mut Registry) {
        if self.step.cut {
            return self.fault("your reply was cut off; be shorter", model, tools);
        }
        match call::parse(&self.step.reply) {
            call::Reply::Answer(reply) => {
                // Without its reasoning, whose numbers are no claims.
                let answer = call::body(&reply).trim_ascii_end();
                if answer.is_empty() {
                    return self.fault("the reply was empty", model, tools);
                }
                self.step.answer = answer.to_string();
                self.enter(State::Evaluating);
            }
            call::Reply::Faulty(what) => self.fault(&what.text, model, tools),
            call::Reply::Calls(calls) if calls.is_empty() => {
                self.fault("there was neither a call nor an answer", model, tools)
            }
            call::Reply::Calls(calls) => {
                self.step.calls = calls.into();
                self.next_call(tools);
            }
        }
    }

    /// Marks the next call before it begins, so that a kept run shows it.
    fn next_call(&mut self, tools: &Registry) {
        if let Some(spec) = self.step.calls.front().and_then(|c| tools.find(&c.name)) {
            if spec.effect == Effect::Activates {
                self.run.activating = Some(spec.name.to_string());
            }
        }
        self.enter(State::Executing);
    }

    fn execute(&mut self, now_ns: u64, model: &mut dyn Model, tools: &mut Registry) {
        let work = if self.step.running {
            tools.poll(now_ns)
        } else {
            let Some(call) = self.step.calls.pop_front() else {
                return self.next_message();
            };
            let input = context::render(&call.input, MAX_PENDING - 2 * SHORT);
            let whole = context::render(&call.input, 2 * MAX_REPLY);
            let signature = format!(
                "{} {input} {:08x}",
                context::prefix(&call.name, SHORT),
                crc32(whole.as_bytes())
            );
            if signature == self.run.last_call {
                self.run.same_calls = self.run.same_calls.saturating_add(1);
            } else {
                self.run.last_call = signature;
                self.run.same_calls = 1;
            }
            if self.run.same_calls >= 3 {
                return self.fail("the model repeats itself", model, tools);
            }
            let name = tools.find(&call.name).map(|s| s.name);
            self.step.started_ns = self.run.used_ns;
            self.progress.tool = name;
            if let Some(name) = name {
                self.progress.text = name.to_string();
                self.event(Event::Called(name));
            }
            let work = match self.only_allows(&call.name) {
                true => tools.call(&call.name, &call.input, self.caps, now_ns),
                false => Err(ToolError::UnknownTool),
            };
            self.step.current = Some((call, name));
            work
        };
        let result = match work {
            Ok(Work::Running) => {
                self.step.running = true;
                return;
            }
            Ok(Work::Done(value)) => Ok(value),
            Err(error) => Err(error),
        };
        self.step.running = false;
        self.step.result = Some(result);
        self.progress.tool = None;
        self.enter(State::Observing);
    }

    fn observe(&mut self, model: &mut dyn Model, tools: &mut Registry) {
        let (Some((call, tool)), Some(result)) =
            (self.step.current.take(), self.step.result.take())
        else {
            return self.next_message();
        };
        let limit = self.budget.result_bytes.min(MAX_RESULT);
        let ok = result.is_ok();
        let bad = matches!(
            result,
            Err(ToolError::UnknownTool | ToolError::BadArgument(_))
        );
        let mut text = match &result {
            Ok(value) => {
                self.run.tool_used = true;
                let text = Registry::result_text(value, limit);
                let counts = context::token_counts(&text);
                let counts = counts.iter().map(|n| format!("{n} tokens"));
                for n in counts.chain(context::result_numbers(&text)) {
                    let numbers = &mut self.run.numbers;
                    if numbers.len() < MAX_NUMBERS && n.len() <= SHORT && !numbers.contains(&n) {
                        numbers.push(n);
                    }
                }
                text
            }
            Err(error) => {
                let offered = self.offered.iter().map(|s| s.name);
                let nearest = Registry::nearest(&call.name, offered);
                Registry::error_text(error, nearest, limit)
            }
        };
        let name = context::plain(&call.name, 64);
        let shown = format!("{name} {}", context::render(&call.input, SHORT));
        self.record(&shown, &text, ok);
        if let Some(tool) = tool {
            self.event(Event::Returned { tool, ok });
        }
        if self.run.same_calls == 2 {
            text.push_str("\nnote: you made this same call before; a third time ends the run");
        }
        self.step.from_tools = true;
        let mut response = format!("{name}: {text}");
        if !self.step.responses.is_empty() {
            response.insert(0, '\n');
        }
        // Room is left for the notes below.
        if self.step.responses.len() + response.len() < MAX_PENDING - 2 * SHORT {
            self.step.responses.push_str(&response);
        } else {
            self.step
                .responses
                .push_str("(a result was too long to give)");
            self.step.calls.clear();
        }
        if bad {
            if !self.count_fault(model, tools) {
                return;
            }
            if !self.step.calls.is_empty() {
                self.step.calls.clear();
                self.step
                    .responses
                    .push_str("\nThe other calls were not run.");
            }
            self.enter(State::Repairing);
        } else if self.step.calls.is_empty() {
            self.run.repairs = 0;
            self.next_message();
        } else {
            self.next_call(tools);
        }
    }

    /// A step boundary: what the model is told next is settled.
    fn next_message(&mut self) {
        self.message = core::mem::take(&mut self.step.responses);
        self.from = match self.step.from_tools {
            true => From::Tools,
            false => From::User,
        };
        self.said = false;
        self.run.pending = context::prefix(&self.message, MAX_PENDING).to_string();
        self.run.activating = None;
        self.saved = self.run.clone();
        self.enter(State::Generating);
    }

    fn evaluate(&mut self) {
        let answer = core::mem::take(&mut self.step.answer);
        let numbers = context::numbers(&answer);
        let asked = context::numbers(&self.run.task);
        // Tokens told as memory.
        let known = &self.run.numbers;
        let mistaken: Vec<String> = context::in_bytes(&answer)
            .into_iter()
            .filter(|n| known.contains(&format!("{n} tokens")))
            .collect();
        let comes = |n: &String| known.contains(n) && !mistaken.contains(n);
        let check = if !self.run.tool_used {
            Check::NoTools
        } else if numbers.is_empty()
            || numbers.iter().any(comes)
                && numbers
                    .iter()
                    .all(|n| comes(n) || asked.contains(n) && !mistaken.contains(n))
        {
            Check::Verified
        } else {
            Check::Unverified
        };
        if check == Check::Unverified
            && self.budget.recheck
            && !self.run.rechecked
            && self.run.steps < self.budget.steps
        {
            self.run.rechecked = true;
            let from_nowhere: Vec<&str> = numbers
                .iter()
                .filter(|n| !comes(n) && !asked.contains(n))
                .map(String::as_str)
                .take(4)
                .collect();
            let what = format!(
                "No tool gave {}{}. Get it with a tool call, then answer again.",
                match from_nowhere.is_empty() {
                    true => String::from("the result"),
                    false => from_nowhere.join(", "),
                },
                match mistaken.is_empty() {
                    true => "",
                    false => " as an amount of memory; that was a number of tokens",
                }
            );
            self.record("", &what, false);
            self.note(&what);
            self.step.responses = what;
            self.step.from_tools = false;
            return self.enter(State::Repairing);
        }
        self.run.repairs = 0;
        self.run.activating = None;
        self.record("", &answer, true);
        self.note(&answer);
        self.outcome = Some(Outcome {
            state: State::Completed,
            answer: Some(answer),
            reason: None,
            check,
        });
        self.saved = self.run.clone();
        self.enter(State::Completed);
    }
}
