//! The chat's engine as the model of [`agent::run::Agent`].
//!
//! The agent has a conversation of its own in the one engine there is: the
//! caller parks the chat before a run and brings it back afterwards
//! ([`Engine::park_chat`], [`Engine::restore_chat`]).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};

use agent::call::Dialect;
use agent::grammar::Grammar;
use agent::run::{From, Model, ModelStep};
use inference_core::constraint::ByteConstraint;
use inference_core::conversation::REPEATING_REPLY;

use crate::engine::{Engine, EngineError, EngineStep, FinishReason, StepSignal, NO_SUCH_TURN};

struct Held(Grammar);

impl ByteConstraint for Held {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.0.allows(bytes)
    }
    fn accept(&mut self, bytes: &[u8]) {
        self.0.accept(bytes);
    }
    fn may_end(&self) -> bool {
        self.0.may_end()
    }
    fn must_end(&self) -> bool {
        self.0.must_end()
    }
}

/// What outlives a turn of the agent; the engine is lent for each.
#[derive(Debug, Default)]
pub struct Talk {
    /// Given to `open` and not yet said.
    system: Option<String>,
}

impl Talk {
    pub fn with<'a>(&'a mut self, engine: &'a mut dyn Engine) -> Talking<'a> {
        Talking {
            talk: self,
            engine,
            signal: None,
        }
    }

    /// As [`Self::with`]; `signal` is asked between the layers of a step.
    pub fn with_signal<'a>(
        &'a mut self,
        engine: &'a mut dyn Engine,
        signal: &'a mut dyn FnMut() -> StepSignal,
    ) -> Talking<'a> {
        Talking {
            talk: self,
            engine,
            signal: Some(signal),
        }
    }
}

pub struct Talking<'a> {
    talk: &'a mut Talk,
    engine: &'a mut dyn Engine,
    signal: Option<&'a mut dyn FnMut() -> StepSignal>,
}

impl core::fmt::Debug for Talking<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Talking").finish_non_exhaustive()
    }
}

/// Results as the first message: the tags of a tool's turn in the user's.
fn wrapped(message: &str) -> String {
    format!("<tool_response>\n{message}\n</tool_response>")
}

impl Talking<'_> {
    fn hold(&mut self, grammar: Option<&Grammar>, limit: usize) {
        let held = grammar.map(|g| Box::new(Held(g.clone())) as Box<dyn ByteConstraint>);
        self.engine.constrain(held);
        self.engine.limit_reply(Some(limit));
    }

    fn first(
        &mut self,
        system: &str,
        message: &str,
        from: From,
        grammar: Option<&Grammar>,
        limit: usize,
        now_ns: u64,
    ) -> Result<(), EngineError> {
        let text = match from {
            From::User => message.to_string(),
            From::Tools => wrapped(message),
        };
        self.hold(grammar, limit);
        match self.engine.start_messages(Some(system), &[], &text, now_ns) {
            Err(EngineError::StartFailed(NO_SUCH_TURN)) => {
                self.hold(grammar, limit);
                self.engine.start(&format!("{system}\n{text}"), now_ns)
            }
            done => done,
        }
    }
}

impl Model for Talking<'_> {
    /// Both families that were taught tools write the XML form. Others are
    /// asked for JSON.
    fn dialect(&self) -> Dialect {
        match self.engine.chat_template() {
            "lfm3" | "chatml" => Dialect::XmlShort,
            _ => Dialect::Json,
        }
    }

    fn open(&mut self, system: &str) -> Result<bool, String> {
        self.engine.reset();
        self.talk.system = Some(system.to_string());
        Ok(true)
    }

    fn say(
        &mut self,
        message: &str,
        from: From,
        grammar: Option<Grammar>,
        limit: usize,
        now_ns: u64,
    ) -> Result<(), String> {
        let grammar = grammar.as_ref();
        let said = match self.talk.system.take() {
            Some(system) => self.first(&system, message, from, grammar, limit, now_ns),
            None => {
                self.hold(grammar, limit);
                match from {
                    From::User => self.engine.start(message, now_ns),
                    From::Tools => match self.engine.start_tool_result(message, now_ns) {
                        Err(EngineError::StartFailed(NO_SUCH_TURN)) => {
                            self.hold(grammar, limit);
                            self.engine.start(&wrapped(message), now_ns)
                        }
                        done => done,
                    },
                }
            }
        };
        said.map_err(|e| e.message().to_string())
    }

    fn step(&mut self, now_ns: u64) -> ModelStep {
        let step = match &mut self.signal {
            Some(signal) => self.engine.step_signalled(now_ns, signal),
            None => self.engine.step(now_ns),
        };
        match step {
            EngineStep::Token(text) => ModelStep::Text(text),
            EngineStep::Progress => ModelStep::Working,
            EngineStep::Done => ModelStep::Done {
                cut: self
                    .engine
                    .finish_reason()
                    .is_some_and(|why| why != FinishReason::Stop),
            },
            // As good as cut off: the agent asks for a shorter reply.
            EngineStep::Error(EngineError::StepFailed(REPEATING_REPLY)) => {
                ModelStep::Done { cut: true }
            }
            EngineStep::Error(why) => ModelStep::Failed(why.message().to_string()),
            EngineStep::Idle => ModelStep::Failed("the reply went missing".to_string()),
        }
    }

    fn written(&self) -> usize {
        self.engine.stats().generated_tokens
    }

    fn room(&self) -> usize {
        // The system text is counted by the agent only for models without one.
        let system = self.talk.system.as_ref().map_or(0, |s| s.len() / 3);
        let stats = self.engine.stats();
        self.engine
            .context_room()
            .unwrap_or(stats.context_limit.saturating_sub(stats.context_used))
            .saturating_sub(system)
    }

    fn cancel(&mut self) {
        self.engine.cancel();
    }
}
