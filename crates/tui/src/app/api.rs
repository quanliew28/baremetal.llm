//! The OpenAI-compatible API's jobs: what another program asks of the model,
//! kept apart from the chat on the screen.
//!
//! # For a server
//!
//! The server moves bytes and nothing else. It checks the key, then:
//!
//! * [`App::api_get`] answers `/health` and `/v1/models` at once.
//! * [`App::api_post`] takes the body of one of the two requests and gives a
//!   [`JobId`], or the error to answer with.
//! * [`App::api_take`] is called until a part says `end`: it gives the status
//!   and headers once, and the body as it is made. Send what it gives, in order.
//! * [`App::api_cancel`] when the client is gone.
//!
//! Jobs are stepped by [`App::tick`], one at a time and only while the person
//! at the phone leaves the model alone, so the thermal guard of the loop sees
//! them as it sees a reply: [`App::is_generating`] and [`App::stats`] tell of
//! the job, and [`UiAction::Cancel`](crate::input::UiAction) ends it.
//!
//! # One session
//!
//! A job parks the open chat, empties the engine, works, and on every way out
//! empties it again, puts the settings back and restores the chat. No line, no
//! record and no token of a job stays. While a job holds the engine the chat's
//! record is not read from it.

use super::{App, Resume};
#[cfg(feature = "apps")]
use crate::apps::api_tools;
use crate::engine::{
    BenchStatus, ChatTokens, Engine, EngineConfig, EngineError, EngineStep, FinishReason,
    StepSignal, NO_SUCH_TURN,
};
use alloc::string::String;
use alloc::vec::Vec;
use openai_api::error::ApiError;
pub use openai_api::part::{ApiHead, ApiPart};
use openai_api::reply::{self, Finish, Kind, Reply, Usage, JSON};
use openai_api::request::{self, ChatRequest, CompletionRequest, Params};
use openai_api::route::Route;
pub use openai_api::schedule::JobId;
use openai_api::schedule::{Event, Scheduler};

/// Jobs whose answer is kept until the server takes it; the oldest that is
/// over goes first.
const KEPT: usize = 8;

enum Request {
    Chat(ChatRequest),
    Text(CompletionRequest),
}

impl Request {
    fn model(&self) -> &str {
        match self {
            Self::Chat(r) => &r.model,
            Self::Text(r) => &r.model,
        }
    }

    fn params(&self) -> &Params {
        match self {
            Self::Chat(r) => &r.params,
            Self::Text(r) => &r.params,
        }
    }
}

struct Answer {
    id: JobId,
    part: ApiPart,
}

/// The job that has the engine.
struct Run {
    id: JobId,
    reply: Reply,
    /// What the engine held, to be put back.
    chat: ChatTokens,
    saved: EngineConfig,
}

enum End {
    Finish(Finish),
    Fail(ApiError),
    /// Nobody is there to tell.
    Drop,
}

#[derive(Default)]
pub(super) struct Api {
    queue: Scheduler,
    waiting: Vec<(JobId, Request)>,
    run: Option<Run>,
    answers: Vec<Answer>,
}

impl Api {
    fn part(&mut self, id: JobId) -> Option<&mut ApiPart> {
        let answer = self.answers.iter_mut().find(|a| a.id == id)?;
        Some(&mut answer.part)
    }

    /// An error as the whole answer.
    fn refuse(&mut self, id: JobId, error: ApiError) {
        if let Some(part) = self.part(id) {
            part.head = Some(ApiHead {
                status: error.status,
                content_type: JSON,
                retry_after: error.retry_after,
            });
            part.body = error.to_json().into_bytes();
            part.end = true;
        }
    }
}

fn ok_head(content_type: &'static str) -> Option<ApiHead> {
    Some(ApiHead {
        status: 200,
        content_type,
        retry_after: None,
    })
}

fn start_error(error: EngineError) -> ApiError {
    match error {
        EngineError::ContextExhausted => ApiError::CONTEXT,
        EngineError::StartFailed(NO_SUCH_TURN) => ApiError::invalid(
            "This model cannot take a system message or earlier turns.",
            Some("messages"),
        ),
        EngineError::EmptyInput => ApiError::invalid("There is nothing to answer.", None),
        EngineError::Busy => ApiError::IN_USE,
        _ => ApiError::INTERNAL,
    }
}

/// The settings of one job: the phone's, with what the request asks. The
/// phone's reply limit stays the ceiling; its thermal guard counts on it.
fn job_config(saved: &EngineConfig, params: &Params) -> EngineConfig {
    let mut config = *saved;
    if let Some(n) = params.max_tokens {
        config.max_new_tokens = saved.max_new_tokens.min(n as usize).max(1);
    }
    if let Some(t) = params.temperature {
        config.sampler.temperature = t;
    }
    if let Some(p) = params.top_p {
        // 0 keeps the most likely token only, which the engine spells so.
        config.sampler.top_p = p.max(f32::MIN_POSITIVE);
    }
    if let Some(k) = params.top_k {
        config.sampler.top_k = k as usize;
    }
    if let Some(seed) = params.seed {
        config.sampler.seed = seed;
    }
    config
}

/// Refuses a chat that no engine could be given.
#[cfg_attr(not(feature = "apps"), allow(unused_variables))]
fn check_chat(r: &ChatRequest, template: &str) -> Result<(), ApiError> {
    #[cfg(feature = "apps")]
    if !r.tool_use.plain() {
        return api_tools::check(r, template);
    }
    r.turns().map(drop)
}

/// Sets up the emptied engine and starts the request.
fn begin(
    engine: &mut dyn Engine,
    saved: &EngineConfig,
    request: &Request,
    now_ns: u64,
) -> Result<(), ApiError> {
    engine
        .reconfigure(&job_config(saved, request.params()))
        .map_err(|_| ApiError::INTERNAL)?;
    // Reasoning is no part of the answer. The App sets it at each turn.
    engine.set_thinking(false);
    let started = match request {
        #[cfg(feature = "apps")]
        Request::Chat(r) if !r.tool_use.plain() => api_tools::start(engine, r, now_ns)?,
        Request::Chat(r) => {
            let turns = r.turns()?;
            let system = turns.system.as_deref();
            engine.start_messages(system, &turns.history, turns.last, now_ns)
        }
        Request::Text(r) => engine.start_raw(&r.prompt, now_ns),
    };
    started.map_err(start_error)
}

impl App {
    fn api_model(&self) -> Option<&str> {
        self.is_model_ready()
            .then_some(self.cfg.model_name.as_str())
    }

    fn knows_model(&self, name: &str) -> bool {
        self.api_model() == Some(name) || name == self.selected_model_id
    }

    /// `/health` and the lists of models: the loaded one only.
    pub fn api_get(&self, route: &Route) -> Result<String, ApiError> {
        let ids: Vec<&str> = self.api_model().into_iter().collect();
        match route {
            Route::Health => {
                let busy = self.is_busy() || self.api_holds();
                Ok(reply::health(self.is_model_ready(), busy))
            }
            Route::Models => {
                // Expose worker capacity only on the authenticated model list.
                let mut body = reply::models(&ids);
                body.pop();
                let cores = self.core_count;
                let heat = self.heat.name();
                let temp = self
                    .temp_mc
                    .map_or_else(|| String::from("null"), |v| alloc::format!("{v}"));
                let free = self
                    .memory
                    .heap_free_bytes
                    .map_or_else(|| String::from("null"), |v| alloc::format!("{v}"));
                body.push_str(&alloc::format!(
                    ",\"worker\":{{\"cores\":{cores},\"heap_free_bytes\":{free},\"temp_mc\":{temp},\"heat\":\"{heat}\"}}}}"
                ));
                Ok(body)
            }
            Route::Model(id) => reply::model(&ids, id),
            Route::Chat | Route::Completions => Err(ApiError::METHOD),
        }
    }

    /// A request for the model. Its answer is in [`Self::api_take`].
    pub fn api_post(&mut self, route: &Route, body: &[u8]) -> Result<JobId, ApiError> {
        let request = match route {
            Route::Chat => Request::Chat(request::chat(body)?),
            Route::Completions => Request::Text(request::completion(body)?),
            _ => return Err(ApiError::METHOD),
        };
        if let Request::Chat(r) = &request {
            let template = self.cfg.engine().map_or("raw", |e| e.chat_template());
            check_chat(r, template)?;
        }
        if !self.is_model_ready() {
            return Err(ApiError::NO_MODEL);
        }
        if !self.knows_model(request.model()) {
            return Err(ApiError::NO_SUCH_MODEL);
        }
        if self.ending || self.api_user_busy() {
            return Err(ApiError::IN_USE);
        }
        let id = self.api.queue.submit(self.now_ns / 1_000_000)?;
        if self.api.answers.len() >= KEPT {
            if let Some(old) = self.api.answers.iter().position(|a| a.part.end) {
                self.api.answers.remove(old);
            }
        }
        self.api.waiting.push((id, request));
        self.api.answers.push(Answer {
            id,
            part: ApiPart::default(),
        });
        Ok(id)
    }

    /// What is new of an answer. `None`: there is no such job (any more).
    pub fn api_take(&mut self, id: JobId) -> Option<ApiPart> {
        let at = self.api.answers.iter().position(|a| a.id == id)?;
        let part = &mut self.api.answers[at].part;
        let taken = ApiPart {
            head: part.head.take(),
            body: core::mem::take(&mut part.body),
            end: part.end,
        };
        if taken.end {
            self.api.answers.remove(at);
        }
        Some(taken)
    }

    /// The client is gone.
    pub fn api_cancel(&mut self, id: JobId) {
        if self.api.run.as_ref().is_some_and(|r| r.id == id) {
            self.api_end(End::Drop);
        }
        let _ = self.api.queue.gone(id);
        self.api.waiting.retain(|(w, _)| *w != id);
        self.api.answers.retain(|a| a.id != id);
    }

    /// Whether a job has the engine.
    pub(super) fn api_holds(&self) -> bool {
        self.api.run.is_some()
    }

    pub(super) fn api_user_busy(&self) -> bool {
        self.engine_active
            || self.job_holds()
            || matches!(self.bench_status, BenchStatus::Running { .. })
            || self.load_job.is_some()
            || self.thermal_prompt_queued
    }

    /// The person at the phone is about to use the engine: a job gives it up,
    /// with the chat in it again, before this returns.
    pub(super) fn api_yield(&mut self) {
        self.job_end();
        let _ = self.api.queue.local_begins();
        self.api_end(End::Fail(ApiError::IN_USE));
    }

    /// There is a server for the API, so that it can be switched on; `on`: it is
    /// from the start.
    pub fn offer_api(&mut self, on: bool) {
        self.api_offered = true;
        self.settings.api = on;
        self.dirty_full = true;
    }

    /// Whether other programs may use the model. The server asks.
    pub fn api_on(&self) -> bool {
        self.settings.api
    }

    /// The thermal guard stops what runs, or lets nothing begin. A job's client
    /// is told why, and the next job waits only until the phone is cool; the
    /// person at the phone did nothing.
    pub fn thermal_stop(&mut self) {
        if self.api_holds() {
            self.api_end(End::Fail(ApiError::COOLING));
        } else {
            self.on_action(crate::input::UiAction::Cancel);
        }
    }

    /// Ends waiting jobs that are too old and starts the next one if it may.
    pub(super) fn api_poll(&mut self) {
        let now_ms = self.now_ns / 1_000_000;
        if !self.api_user_busy() && self.apply_due.is_none() {
            self.api.queue.local_ends(now_ms);
        }
        let ready = self.is_model_ready()
            && !self.ending
            && !self.api_user_busy()
            && self.thermal_cooldown_remaining_ns(self.now_ns) == 0;
        while let Some(event) = self.api.queue.poll(now_ms, ready) {
            match event {
                Event::Expired(id) => {
                    self.api.waiting.retain(|(w, _)| *w != id);
                    self.api.refuse(id, ApiError::QUEUE_TIMEOUT);
                }
                Event::Start(id) => {
                    let at = self.api.waiting.iter().position(|(w, _)| *w == id);
                    let started = match at {
                        Some(at) => {
                            let (_, request) = self.api.waiting.remove(at);
                            self.api_start(id, &request)
                        }
                        None => Err(ApiError::INTERNAL),
                    };
                    match started {
                        Ok(()) => break,
                        Err(error) => {
                            self.api.refuse(id, error);
                            self.api.queue.done(id);
                        }
                    }
                }
            }
        }
    }

    fn api_start(&mut self, id: JobId, request: &Request) -> Result<(), ApiError> {
        // The model may be another one since the request came.
        if !self.knows_model(request.model()) {
            return Err(ApiError::NO_SUCH_MODEL);
        }
        let now_ns = self.now_ns;
        let engine = self.cfg.engine_mut().ok_or(ApiError::NO_MODEL)?;
        let saved = engine.config().ok_or(ApiError::INTERNAL)?;
        let chat = engine.chat_tokens().ok_or(ApiError::IN_USE)?;
        if chat != ChatTokens::default() {
            // One that cannot be taken back is not touched.
            engine.check_chat(&chat).map_err(|_| ApiError::IN_USE)?;
            engine.park_chat();
        }
        engine.reset();
        let started = begin(engine, &saved, request, now_ns);
        let kind = match request {
            Request::Chat(_) => Kind::Chat,
            Request::Text(_) => Kind::Text,
        };
        let model = request.model();
        let mut run = Run {
            id,
            reply: Reply::new(kind, id.0, 0, model, request.params()),
            chat,
            saved,
        };
        #[cfg(feature = "apps")]
        if let Request::Chat(r) = request {
            api_tools::read(&mut run.reply, r);
        }
        match started {
            Ok(()) => {
                if request.params().stream {
                    if let Some(part) = self.api.part(id) {
                        part.head = ok_head(run.reply.content_type());
                        run.reply.start(&mut part.body);
                    }
                }
                self.api.run = Some(run);
                self.push_log("api: job started");
                Ok(())
            }
            Err(error) => {
                self.api_restore(run.saved, run.chat);
                Err(error)
            }
        }
    }

    /// Takes the job's words out of the engine and puts the chat back.
    pub(super) fn api_restore(&mut self, saved: EngineConfig, chat: ChatTokens) {
        let Some(engine) = self.cfg.engine_mut() else {
            return;
        };
        engine.cancel();
        engine.reset();
        let _ = engine.reconfigure(&saved);
        let kept = chat == ChatTokens::default() || engine.restore_chat(&chat).is_ok();
        // A turn of the job that could not be rolled back is no news.
        let _ = engine.take_history_reset();
        if !kept {
            // Read again with the user's next message.
            self.resume = Some(Resume::Tokens(chat));
            self.push_log("api: the chat will be read again");
        }
        self.refresh_stats();
    }

    fn api_end(&mut self, how: End) {
        let Some(run) = self.api.run.take() else {
            return;
        };
        let usage = match self.cfg.engine() {
            Some(engine) => Usage {
                prompt: engine.prompt_tokens().unwrap_or(0) as u64,
                completion: engine.stats().generated_tokens as u64,
            },
            None => Usage::default(),
        };
        self.api_restore(run.saved, run.chat);
        let id = run.id;
        match how {
            End::Drop => {}
            // A stream has its status already; the error is an event.
            End::Fail(error) if run.reply.content_type() != JSON => {
                if let Some(part) = self.api.part(id) {
                    run.reply.fail(error, &mut part.body);
                    part.end = true;
                }
            }
            End::Fail(error) => self.api.refuse(id, error),
            End::Finish(finish) => {
                let content_type = run.reply.content_type();
                if let Some(part) = self.api.part(id) {
                    if content_type == JSON {
                        part.head = ok_head(JSON);
                    }
                    run.reply.finish(finish, usage, &mut part.body);
                    part.end = true;
                }
            }
        }
        self.api.queue.done(id);
        self.push_log("api: job over");
    }

    /// One step of the job's reply.
    pub(super) fn api_step(&mut self, now_ns: u64, signal: &mut dyn FnMut() -> StepSignal) {
        let Some(engine) = self.cfg.engine_mut() else {
            return self.api_end(End::Fail(ApiError::NO_MODEL));
        };
        let end = match engine.step_signalled(now_ns, signal) {
            EngineStep::Progress => return,
            EngineStep::Token(text) => {
                let Some(run) = self.api.run.as_mut() else {
                    return;
                };
                let answer = self.api.answers.iter_mut().find(|a| a.id == run.id);
                let go_on =
                    answer.is_some_and(|a| run.reply.push(text.as_bytes(), &mut a.part.body));
                if go_on {
                    return;
                }
                // A stop sequence, or an answer that is full.
                End::Finish(Finish::Stop)
            }
            EngineStep::Done => {
                let full = engine
                    .turn_limit()
                    .or(engine.config().map(|c| c.max_new_tokens))
                    .is_some_and(|limit| engine.stats().generated_tokens >= limit);
                End::Finish(match engine.finish_reason() {
                    Some(FinishReason::Length | FinishReason::Context) => Finish::Length,
                    None if full => Finish::Length,
                    Some(FinishReason::Stop) | None => Finish::Stop,
                })
            }
            EngineStep::Error(EngineError::ContextExhausted) => End::Finish(Finish::Length),
            EngineStep::Error(EngineError::Cancelled) => End::Fail(ApiError::IN_USE),
            EngineStep::Error(_) | EngineStep::Idle => End::Fail(ApiError::INTERNAL),
        };
        self.api_end(end);
    }
}
