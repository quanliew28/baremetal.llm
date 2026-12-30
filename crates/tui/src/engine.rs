//! Engine contract driven by the TUI, plus the `CoreEngine` adapter over the
//! frozen `inference-core` / `tokenizer` / `sampler` APIs.
//! OWNER: Agent B.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use backend_api::{CpuExecutor, OpCounters};
use compute::kv::KvCodec;
use compute::Backend;
use context_memory::caps::{validate, HostFacts, Refusal};
use context_memory::config::{ContextConfig, ContextPreset, ModelGeometry};
use context_memory::estimate::{estimate, Fit};
use context_memory::metrics::ContextMetrics;
use context_memory::page::PageIdentity;
use context_memory::policy::{self, AutoFacts, AutoState};
use context_memory::switch::{
    self, HistoryFacts, SwitchError, SwitchStep, SwitchSteps, Transition,
};
use context_memory::ContextError;
use inference_core::audio::AudioEncoder;
use inference_core::chat::{self, ChatTemplate, ThinkingHistory};
use inference_core::constraint::ByteConstraint;
pub use inference_core::conversation::CancelOutcome;
use inference_core::conversation::{
    Conversation, Recovery, TokenText, NO_ALLOWED_TOKEN, REPEATING_REPLY,
};
use inference_core::managed::{ContextHost, OpenError};
use inference_core::parked::ParkedState;
use inference_core::sampler::SamplerConfig;
use inference_core::speech::{self, Choice, SpeechDecoder, MAX_FRAMES};
use inference_core::vision::{self, ImageEncoder};
use inference_core::{InferenceError, Model, NoHook, Sampler, Session, SessionOptions, StepHook};
use model_format::{Gguf, GgufError, Limits};
use pcm::sentence::Splitter;
use platform_api::{Clock, WorkerPool, WorkerStat};
#[cfg(test)]
use tokenizer::TokenizerError;
use tokenizer::{Tokenizer, Utf8Stream};

/// What of a loaded model and its pool decides how fast it writes.
#[cfg(feature = "tune")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuneShape {
    /// Workers of the pool.
    pub pool_workers: usize,
    /// Workers asked for; fewer than the pool's means set by hand.
    pub workers: usize,
    pub layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub weight_bytes: u64,
}

/// Error reported by an [`Engine`] implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineError {
    Busy,
    EmptyInput,
    ContextExhausted,
    Cancelled,
    LoadFailed(&'static str),
    StartFailed(&'static str),
    StepFailed(&'static str),
}

impl EngineError {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Busy => "engine busy",
            Self::EmptyInput => "empty prompt",
            Self::ContextExhausted => "context exhausted",
            Self::Cancelled => "cancelled",
            Self::LoadFailed(what) => what,
            Self::StartFailed(what) => what,
            Self::StepFailed(what) => what,
        }
    }
}

/// Why [`Engine::start_messages`] refuses: the model's template has no such
/// turn.
pub const NO_SUCH_TURN: &str = "this model's template has no such turn";

/// Why the last reply ended by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended its turn.
    Stop,
    /// The reply limit.
    Length,
    /// The context was full.
    Context,
}

/// Result of one bounded [`Engine::step`] call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineStep {
    /// Nothing to do (no generation active).
    Idle,
    /// One bounded unit completed without emitting text (prefill chunk or a
    /// token that produced no complete UTF-8 yet).
    Progress,
    /// A piece of UTF-8 text for the generated token stream.
    Token(String),
    /// Generation finished normally (EOS or output limit).
    Done,
    /// Generation failed or was cancelled.
    Error(EngineError),
}

/// Engine telemetry surfaced by the screens. Unavailable values are `None`
/// and rendered as "N/A".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub ttft_ms: Option<f32>,
    pub prefill_tok_s: Option<f32>,
    pub decode_tok_s: Option<f32>,
    pub context_used: usize,
    pub context_limit: usize,
    pub engine_memory_bytes: Option<u64>,
    pub kv_cache_bytes: Option<u64>,
    pub scratch_bytes: Option<u64>,
    pub weight_bytes: Option<u64>,
    pub generated_tokens: usize,
}

/// Pixels as red, green and blue bytes, row by row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// What goes before the text of a message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Media {
    Picture(Picture),
    /// 16 kHz mono.
    Sound(Vec<i16>),
}

/// The bytes of a model's `mmproj` GGUF file.
pub trait MediaFile {
    fn bytes(&self) -> &[u8];
    /// If its Q4_0 matrices were rewritten by `repack_q4_0x4`.
    fn repacked(&self) -> Option<&inference_core::Q4x4Repacked> {
        None
    }
}

/// The most tokens a picture becomes: 512 by 512 pixels.
pub const PICTURE_TOKENS: usize = 256;
/// Stands for a picture's or sound's rows among the tokens of a chat.
const PICTURE_TOKEN: &str = "<|image|>";

/// A chat as token ids, see [`Engine::chat_tokens`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatTokens {
    /// As they went through the model, its reasoning included.
    pub generated: Vec<u32>,
    /// As the chat template renders the finished turns, for a model that
    /// drops earlier reasoning. Empty for other models, or if incomplete.
    pub template: Vec<u32>,
}

/// Text generation engine driven cooperatively by [`crate::app::App::tick`].
///
/// PHASE 14 FROZEN CONTRACT (orchestrator; Agent D implements `CoreEngine`).
///
/// Conversation semantics:
/// * `start` appends one **user turn** to the current conversation, formatted
///   with the model's chat template ([`Engine::chat_template`]), then
///   generates the assistant turn. The KV cache of earlier turns is reused;
///   only the newly required template tokens are prefilled. Models without a
///   chat template (e.g. TinyStories) continue the raw text stream.
/// * `reset` explicitly starts a new conversation (clears the KV cache).
///   Nothing else may silently discard conversation history.
/// * `cancel` during prefill rolls the uncommitted user turn back; during
///   decode it commits the partial assistant turn (keeps the text the user
///   already sees, appends the template end-of-turn token) and reports the
///   outcome through [`Engine::last_cancel_outcome`]. Either way the session
///   stays at a consistent committed boundary.
/// * Context exhaustion ends the turn with `EngineError::ContextExhausted`
///   and leaves the session consistent; the UI offers `reset`.
///
/// `step` must perform at most one bounded unit of work. `now_ns` is the
/// monotonic clock value supplied by the platform so implementations can
/// compute TTFT and token rates.
pub trait Engine {
    /// What the model has been given and has replied so far, to continue the
    /// chat later. `None` if the engine cannot say.
    fn chat_tokens(&self) -> Option<ChatTokens> {
        None
    }

    /// Whether [`Self::restore_chat`] could continue from `tokens` now.
    fn check_chat(&self, _tokens: &ChatTokens) -> Result<(), EngineError> {
        Err(EngineError::StartFailed(
            "this model cannot continue a chat",
        ))
    }

    /// Replaces the conversation by an earlier one. The model reads it with
    /// the next turn, which reports the progress and can be stopped.
    fn restore_chat(&mut self, tokens: &ChatTokens) -> Result<(), EngineError> {
        self.check_chat(tokens)
    }

    /// The most workers [`Self::reconfigure`] takes, if the engine knows: it
    /// may be fewer than the device has cores.
    fn max_workers(&self) -> Option<usize> {
        None
    }

    /// Called before [`Self::reset`] when the user leaves a chat that stays
    /// saved: an engine may keep its state for [`Self::restore_chat`].
    fn park_chat(&mut self) {}

    /// Drops what [`Self::park_chat`] kept.
    fn forget_chats(&mut self) {}

    /// What the Context screen shows; `None` if this engine has one fixed
    /// context.
    fn context_panel(&self) -> Option<ContextPanel> {
        None
    }

    /// What [`Self::set_context`] would do, without doing it. `experimental`
    /// is the user's switch for experimental modes.
    fn preview_context(
        &self,
        _config: &ContextConfig,
        _experimental: bool,
    ) -> Result<ContextPreview, ContextSwitchError> {
        Err(ContextSwitchError::Unsupported)
    }

    /// Changes the context mode between turns. The conversation is kept: it
    /// is run again where the new mode needs that, and the old mode comes
    /// back if anything fails.
    fn set_context(
        &mut self,
        _config: &ContextConfig,
        _experimental: bool,
    ) -> Result<ContextSwitched, ContextSwitchError> {
        Err(ContextSwitchError::Unsupported)
    }

    fn start(&mut self, prompt: &str, now_ns: u64) -> Result<(), EngineError>;

    /// Holds the reply of the next turn to `constraint`; `None` takes back one
    /// given before. `false` if the engine cannot.
    ///
    /// The next `start*` call uses it up, whether or not it succeeds, and
    /// [`Self::reset`] drops it. Such a turn does not think. It fails with
    /// `StepFailed` if the model finds nothing allowed or repeats itself.
    fn constrain(&mut self, _constraint: Option<Box<dyn ByteConstraint>>) -> bool {
        false
    }

    /// The most tokens the reply of the next turn may have, instead of the
    /// configured limit; at least 1, at most the context. Used up and dropped
    /// like [`Self::constrain`].
    fn limit_reply(&mut self, _tokens: Option<usize>) {}

    /// Tokens the conversation can still take, those of the next message and
    /// its reply together. `None` if the engine cannot say.
    fn context_room(&self) -> Option<usize> {
        None
    }

    /// Says a tool's result as the next message of the user's side, between
    /// `<tool_response>` tags. The result is data: it forms no special token.
    fn start_tool_result(&mut self, _result: &str, _now_ns: u64) -> Result<(), EngineError> {
        Err(EngineError::StartFailed(NO_SUCH_TURN))
    }

    /// [`Self::start`] for a message that is data: it forms no special token.
    fn start_plain(&mut self, _message: &str, _now_ns: u64) -> Result<(), EngineError> {
        Err(EngineError::StartFailed(NO_SUCH_TURN))
    }

    /// Starts a new conversation that another program brought along: its
    /// system text, its finished exchanges and the message to answer. Only
    /// on an empty conversation, see [`Self::reset`]. A model whose template
    /// cannot render one of them refuses with [`NO_SUCH_TURN`].
    fn start_messages(
        &mut self,
        _system: Option<&str>,
        _history: &[(&str, &str)],
        _last: &str,
        _now_ns: u64,
    ) -> Result<(), EngineError> {
        Err(EngineError::StartFailed(NO_SUCH_TURN))
    }

    /// Continues `prompt` as it is, without the chat template. Only on an
    /// empty conversation.
    fn start_raw(&mut self, _prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        Err(EngineError::StartFailed(NO_SUCH_TURN))
    }

    /// Tokens the model read for the current or last turn.
    fn prompt_tokens(&self) -> Option<usize> {
        None
    }

    /// Why the last turn ended. `None` while it runs, after a cancel or an
    /// error other than a full context, or if the engine cannot say.
    fn finish_reason(&self) -> Option<FinishReason> {
        None
    }

    /// Whether [`Self::start_with`] can be used: `None` if this model
    /// takes no pictures and sounds, else whether it has its [`MediaFile`].
    fn sees(&self) -> Option<bool> {
        None
    }

    /// How long the last picture or sound took to encode.
    fn picture_ns(&self) -> Option<u64> {
        None
    }

    /// The model's encoders.
    fn give_media_file(&mut self, _file: Box<dyn MediaFile>) -> Result<(), EngineError> {
        Err(EngineError::StartFailed("this model takes text only"))
    }

    /// [`Self::start`] with a picture or sound before the text.
    fn start_with(
        &mut self,
        _media: Media,
        _prompt: &str,
        _now_ns: u64,
    ) -> Result<(), EngineError> {
        Err(EngineError::StartFailed("this model takes text only"))
    }

    /// Begins to say `text`, apart from the chat, a sentence at a time. The
    /// steps are those of a reply, without tokens; [`Self::cancel`] ends it.
    /// Needs the encoders' file, which has the voice too.
    fn speak(&mut self, _text: &str) -> Result<(), EngineError> {
        Err(EngineError::StartFailed("this model cannot speak"))
    }

    /// Says the reply being written, of which `so_far` is there: the steps
    /// say each sentence as soon as it is complete, and write the rest in
    /// between. What is left when the reply is whole waits for
    /// [`Self::speak_resume`].
    fn speak_along(&mut self, _so_far: &str) -> Result<(), EngineError> {
        Err(EngineError::StartFailed("this model cannot speak"))
    }

    /// Goes on with what [`Self::speak_along`] left. `false`: there is nothing.
    fn speak_resume(&mut self) -> bool {
        false
    }

    /// The sound of what was said last, or is being said. The next turn, stop
    /// and reset take it away.
    fn spoken(&self) -> Option<Spoken<'_>> {
        None
    }

    /// [`Self::spoken`]'s file, given up once nothing more comes.
    fn take_spoken(&mut self) -> Option<Vec<u8>> {
        None
    }

    /// Drops what was said, and what was left to say, of the last reply.
    fn forget_speech(&mut self) {}

    fn step(&mut self, now_ns: u64) -> EngineStep;

    /// Like [`Self::step_interruptible`], telling a user's Stop from a safety
    /// stop. The default treats both as Stop.
    fn step_signalled(
        &mut self,
        now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> EngineStep {
        self.step_interruptible(now_ns, &mut || signal() != StepSignal::Go)
    }

    /// The CPU clock now (0 if unknown), so that a measured cost per token
    /// can be scaled to it.
    fn set_clock_mhz(&mut self, _mhz: u32) {}

    /// Prompt tokens read and to read, while a prompt is being processed that
    /// needs more than one step, or a model slow enough for bounded steps.
    fn prompt_progress(&self) -> Option<(usize, usize)> {
        None
    }

    /// [`Engine::step`] that may abandon its work between model layers once
    /// `stop` returns true. The caller must then call [`Engine::cancel`],
    /// which reports the outcome; `stop` must only return true if it will.
    /// The default implementation never asks.
    fn step_interruptible(&mut self, now_ns: u64, _stop: &mut dyn FnMut() -> bool) -> EngineStep {
        self.step(now_ns)
    }

    fn cancel(&mut self);
    fn reset(&mut self);
    fn stats(&self) -> EngineStats;

    /// Outcome of the most recent [`Engine::cancel`] for the current turn,
    /// or `None` if none happened. The default implementation reports none.
    fn last_cancel_outcome(&self) -> Option<CancelOutcome> {
        None
    }

    /// Lends the memory an empty chat does not need to a benchmark (true), or
    /// takes it back when the benchmark is over (false).
    fn lend_memory(&mut self, _lend: bool) {}

    /// Updates sampling parameters for subsequent generations. The default
    /// implementation ignores the request.
    fn set_sampler(&mut self, _config: &SamplerConfig) {}

    /// Backends this engine can switch between (display names).
    fn backends(&self) -> &[&'static str] {
        &[]
    }

    /// Name of the backend computing now. It can differ from the entry of
    /// [`Engine::backends`], for one whose accelerator was turned off.
    fn active_backend_name(&self) -> Option<&'static str> {
        None
    }

    /// The configuration the engine is **actually** using right now. The UI
    /// must display this, never a pending/unapplied value.
    fn config(&self) -> Option<EngineConfig> {
        None
    }

    /// Transactionally applies `next`. On success the engine uses `next`
    /// from the next turn on. On any error the previous working session and
    /// configuration remain active and unchanged.
    fn reconfigure(&mut self, _next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        Err(ReconfigError::Unsupported)
    }

    /// Name of the chat template in use ("raw" when the model has none).
    fn chat_template(&self) -> &'static str {
        "raw"
    }

    /// True when the model has a reasoning ("thinking") chat mode
    /// (Qwen3.5). The default engine has none.
    fn supports_thinking(&self) -> bool {
        false
    }

    /// Enables or disables thinking mode from the next turn on; ignored
    /// when [`Engine::supports_thinking`] is false.
    fn set_thinking(&mut self, _on: bool) {}

    /// History policy for thinking models from the next turn on (Phase 20
    /// D3); ignored when [`Engine::supports_thinking`] is false.
    fn set_thinking_history(&mut self, _policy: ThinkingHistory) {}

    /// Tokens re-prefilled to replay a template-rendered history at the
    /// start of the current or last turn (0 without a replay).
    fn last_replay_tokens(&self) -> usize {
        0
    }

    /// True (once) when the engine had to drop the whole conversation from
    /// the model's memory (a recurrent model cannot rewind a discarded
    /// turn). The UI must tell the user: earlier turns stay on screen but
    /// are no longer in the model's context.
    fn take_history_reset(&mut self) -> bool {
        false
    }

    /// Reply token limit of the current or last turn, if it differs from
    /// the configured `max_new_tokens` (thinking turns get a larger one).
    fn turn_limit(&self) -> Option<usize> {
        None
    }

    /// Fills measured inference metrics (shared `telemetry` definitions).
    fn metrics(&self, _out: &mut telemetry::InferenceMetrics) {}
    /// `None`: this engine cannot be tuned.
    #[cfg(feature = "tune")]
    fn tune_shape(&self) -> Option<TuneShape> {
        None
    }
    /// The tokens of a text, at most `max` of them.
    #[cfg(feature = "tune")]
    fn tune_tokens(&self, _text: &str, _max: usize) -> Option<Vec<u32>> {
        None
    }
    /// Makes or empties a session of its own, apart from the chat's. False
    /// while the chat is at work or without memory for it.
    #[cfg(feature = "tune")]
    fn tune_open(&mut self, _context: usize) -> bool {
        false
    }
    /// Runs one token through that session on `workers` and gives the likeliest
    /// next one. `None` without an open session or on a failure.
    #[cfg(feature = "tune")]
    fn tune_feed(&mut self, _token: u32, _workers: usize) -> Option<u32> {
        None
    }
    /// Frees that session.
    #[cfg(feature = "tune")]
    fn tune_close(&mut self) {}
    /// Workers for writing from the next step on. Not used while fewer than
    /// all workers are set by hand.
    #[cfg(feature = "tune")]
    fn tune_apply(&mut self, _workers: Option<usize>) {}
}

/// Runtime engine configuration. Every field is applied by
/// [`Engine::reconfigure`]; the UI never shows a value the engine isn't using.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConfig {
    pub context_len: usize,
    pub max_new_tokens: usize,
    pub workers: usize,
    /// Index into [`Engine::backends`].
    pub backend: usize,
    pub sampler: SamplerConfig,
}

/// What a successful reconfiguration did to the conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconfigOutcome {
    /// Applied in place; conversation and KV cache untouched.
    Applied,
    /// The session was rebuilt; `history_restored` says whether the
    /// conversation was re-prefilled into the new session (it is never
    /// dropped silently: if it could not be kept, the call must fail with
    /// `ReconfigError::WouldDiscardHistory` unless the UI confirmed a reset).
    SessionRebuilt { history_restored: bool },
}

/// Why a reconfiguration was rejected. The old session stays active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconfigError {
    Unsupported,
    /// Generation in progress.
    Busy,
    /// Invalid value or combination, with a short reason.
    Invalid(&'static str),
    /// Exceeds the model's limits (e.g. context > model context length).
    ExceedsModelLimit(&'static str),
    /// The replacement session could not be allocated.
    OutOfMemory,
    /// It may fit once the chat's own session makes room; that is done for an
    /// empty chat only.
    NeedsEmptyChat,
    /// The new context cannot hold the current conversation; resetting the
    /// conversation is required (needs explicit user confirmation).
    WouldDiscardHistory,
}

impl ReconfigError {
    pub const fn message(self) -> &'static str {
        match self {
            Self::Unsupported => "not supported by this engine",
            Self::Busy => "busy: stop generation first",
            Self::Invalid(why) | Self::ExceedsModelLimit(why) => why,
            Self::OutOfMemory => "not enough memory; previous session kept",
            Self::NeedsEmptyChat => "not enough memory beside this chat; start a new chat first",
            Self::WouldDiscardHistory => "conversation does not fit; reset required",
        }
    }
}

#[cfg(test)]
fn map_tokenizer_error(err: TokenizerError) -> EngineError {
    EngineError::LoadFailed(match err {
        TokenizerError::MissingVocab => "tokenizer: missing vocab",
        TokenizerError::UnsupportedModel => "tokenizer: unsupported model",
        TokenizerError::BadVocab => "tokenizer: bad vocab",
        TokenizerError::TooManyTokens => "tokenizer: too many tokens",
        TokenizerError::BadTokenId { .. } => "tokenizer: special token id out of range",
    })
}

fn map_inference_error(err: InferenceError) -> EngineError {
    match err {
        InferenceError::Cancelled => EngineError::Cancelled,
        InferenceError::EmptyInput => EngineError::EmptyInput,
        InferenceError::ContextExhausted => EngineError::ContextExhausted,
        InferenceError::OutOfMemoryBudget { .. } => EngineError::StartFailed("out of memory"),
        InferenceError::AllocFailed => EngineError::StartFailed("allocation failed"),
        InferenceError::TokenOutOfRange(_) => EngineError::StepFailed("token out of range"),
        InferenceError::Model(GgufError::InvalidConfig(
            why @ (NO_ALLOWED_TOKEN | REPEATING_REPLY),
        )) => EngineError::StepFailed(why),
        InferenceError::Model(_) => EngineError::LoadFailed("model error"),
        InferenceError::Accelerator(_) => EngineError::StepFailed("accelerator failure"),
        InferenceError::ContextMemory => EngineError::StepFailed("context memory failed"),
    }
}

/// Largest prefill step (tokens) before one has been timed, and for a session
/// whose own chunk is smaller.
pub const PREFILL_CHUNK_TOKENS: usize = 32;
/// The engine's default session chunk, `Session::new`'s.
const DEFAULT_PREFILL_BATCH: usize = 16;

/// What the caller wants, asked between the layers of a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepSignal {
    Go,
    /// The user's Stop. A prompt is abandoned here; a token being computed is
    /// finished, so that the state stays usable, and then not shown.
    Stop,
    /// A safety stop: abandon the step here.
    Abort,
}

/// Asks the caller between the layers of a step what to do.
struct StopHook<'a> {
    signal: &'a mut dyn FnMut() -> StepSignal,
    decoding: bool,
    stop: bool,
    abort: bool,
}

impl StepHook for StopHook<'_> {
    fn between_layers(&mut self, _layer: usize) -> bool {
        if !self.abort {
            match (self.signal)() {
                StepSignal::Go => {}
                StepSignal::Stop => {
                    self.stop = true;
                    self.abort = !self.decoding;
                }
                StepSignal::Abort => self.abort = true,
            }
        }
        !self.abort
    }
}

/// Above this time per token a stopped reply is closed without decoding its
/// end tokens at once; they go ahead of the next prompt instead.
const SLOW_TOKEN_NS: u64 = 150_000_000;

/// Minimum reply budget of a thinking turn (Qwen3.5), bounded by half the
/// context; matches the kernel's `bmllm.think_reply` default.
pub const THINKING_MIN_REPLY: usize = 1024;

enum CoreState {
    Idle,
    Prefilling,
    Decoding,
}

/// Upper bound on retained inter-token latency samples (bounded ring).
const ITL_RING_LEN: usize = 256;

/// A prompt step of a slow model aims to take this long.
const PREFILL_STEP_NS: u64 = 1_000_000_000;
/// A bounded step is a multiple of this many tokens, at least one, even past
/// [`PREFILL_STEP_NS`]: the tiled kernels take whole tiles, and one or two
/// tokens cost several times more each. Also the smallest step whose time is
/// taken as a measurement.
const PREFILL_MIN_TOKENS: usize = 8;
/// Before anything was measured, a model with more work per token than this
/// (hidden size squared times layers) starts with the smallest step.
const LARGE_MODEL_WORK: u64 = 100_000_000;

/// Wall-clock timing for one generation, updated only from measured spans.
///
/// All rates/TTFT/ITL stay `None` until a non-zero span has actually been
/// observed with the platform [`Clock`] (rendered as `N/A`).
#[derive(Clone, Copy, Debug)]
struct CoreTiming {
    start_ns: Option<u64>,
    prompt_tokens: usize,
    prefill_ns: u64,
    decode_steps: usize,
    decode_ns: u64,
    ttft_checked: bool,
    ttft_ms: Option<f32>,
    prefill_tok_s: Option<f32>,
    decode_tok_s: Option<f32>,
    /// Ring of measured inter-token latencies in nanoseconds.
    itl: [u64; ITL_RING_LEN],
    itl_len: usize,
    itl_next: usize,
}

impl Default for CoreTiming {
    fn default() -> Self {
        Self {
            start_ns: None,
            prompt_tokens: 0,
            prefill_ns: 0,
            decode_steps: 0,
            decode_ns: 0,
            ttft_checked: false,
            ttft_ms: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            itl: [0; ITL_RING_LEN],
            itl_len: 0,
            itl_next: 0,
        }
    }
}

impl CoreTiming {
    fn reset(&mut self) {
        *self = Self::default();
    }

    /// Records the submit instant with the platform clock.
    fn begin<C: Clock>(&mut self, clock: &C) {
        self.reset();
        self.start_ns = Some(clock.now_ns());
    }

    fn set_prompt_tokens(&mut self, prompt_tokens: usize) {
        self.prompt_tokens = prompt_tokens;
    }

    fn record_prefill(&mut self, dt_ns: u64) {
        self.prefill_ns = self.prefill_ns.saturating_add(dt_ns);
    }

    fn finish_prefill(&mut self) {
        self.prefill_tok_s = rate(self.prompt_tokens, self.prefill_ns);
    }

    fn record_decode(&mut self, dt_ns: u64) {
        self.decode_steps = self.decode_steps.saturating_add(1);
        self.decode_ns = self.decode_ns.saturating_add(dt_ns);
        self.decode_tok_s = rate(self.decode_steps, self.decode_ns);
    }

    fn record_itl(&mut self, dt_ns: u64) {
        if dt_ns == 0 {
            return;
        }
        self.itl[self.itl_next] = dt_ns;
        self.itl_next = (self.itl_next + 1) % ITL_RING_LEN;
        if self.itl_len < ITL_RING_LEN {
            self.itl_len += 1;
        }
    }

    /// Nearest-rank percentile (`num`/`den`) of the measured ITL ring.
    fn itl_percentile_ms(&self, num: usize, den: usize) -> Option<f32> {
        if self.itl_len == 0 {
            return None;
        }
        let mut sorted = [0u64; ITL_RING_LEN];
        sorted[..self.itl_len].copy_from_slice(&self.itl[..self.itl_len]);
        let values = &mut sorted[..self.itl_len];
        values.sort_unstable();
        let rank = (self.itl_len * num).div_ceil(den);
        let idx = rank.saturating_sub(1).min(self.itl_len - 1);
        Some(values[idx] as f32 / 1_000_000.0)
    }

    /// Records TTFT once, at the first token text actually emitted.
    fn note_emitted_token(&mut self, now_ns: u64) {
        if self.ttft_checked {
            return;
        }
        self.ttft_checked = true;
        if let Some(start) = self.start_ns {
            let elapsed = now_ns.saturating_sub(start);
            if elapsed > 0 {
                self.ttft_ms = Some(elapsed as f32 / 1_000_000.0);
            }
        }
    }
}

fn rate(tokens: usize, elapsed_ns: u64) -> Option<f32> {
    if tokens == 0 || elapsed_ns == 0 {
        return None;
    }
    let secs = elapsed_ns as f64 / 1_000_000_000.0;
    Some((tokens as f64 / secs) as f32)
}

/// Worker pool view limited to at most `limit` concurrent tasks. The
/// underlying platform pool still owns the threads, but `workers()` reports
/// the effective count and `run` never submits more tasks than the limit.
/// Shared by the chat engine and the benchmark runner (one implementation).
pub(crate) struct LimitedPool<'a> {
    inner: &'a dyn WorkerPool,
    limit: usize,
}

impl<'a> LimitedPool<'a> {
    pub(crate) fn new(inner: &'a dyn WorkerPool, limit: usize) -> Self {
        let max = inner.workers().max(1);
        Self {
            inner,
            limit: limit.clamp(1, max),
        }
    }
}

impl WorkerPool for LimitedPool<'_> {
    fn workers(&self) -> usize {
        self.limit.min(self.inner.workers().max(1)).max(1)
    }

    /// Honours the `WorkerPool` contract (`f(i)` exactly once for every
    /// `i in 0..n_tasks`) while using at most `workers()` concurrent
    /// executors, which claim indices dynamically from a shared counter so
    /// executors on faster cores run more of them (big.LITTLE balance).
    fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        let k = n_tasks.min(self.workers());
        if k == 0 {
            return;
        }
        if k == 1 {
            // A single executor: run on the caller without waking (or
            // joining) any other worker of the shared pool (audit H14-9).
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }
        if k == n_tasks {
            self.inner.run(n_tasks, f);
            return;
        }
        let next = core::sync::atomic::AtomicUsize::new(0);
        self.inner.run(k, &|_| loop {
            let i = next.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            if i >= n_tasks {
                break;
            }
            f(i);
        });
    }

    /// Forwards to the inner pool when the chunk count is within the limit
    /// (so concurrency never exceeds `workers()`); otherwise runs serially.
    fn run_chunked(
        &self,
        data: &mut [f32],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [f32]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked: chunk_len must be > 0");
        let n = data.len() / chunk_len;
        if n > 1 && n <= self.workers() && self.workers() > 1 {
            self.inner.run_chunked(data, chunk_len, f);
            return;
        }
        for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
    }

    fn run_chunked_bytes(
        &self,
        data: &mut [u8],
        chunk_len: usize,
        f: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) {
        assert!(chunk_len > 0, "run_chunked_bytes: chunk_len must be > 0");
        let n = data.len() / chunk_len;
        if n > 1 && n <= self.workers() && self.workers() > 1 {
            self.inner.run_chunked_bytes(data, chunk_len, f);
            return;
        }
        for (i, chunk) in data.chunks_exact_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
    }

    fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
        self.inner.worker_stats(out)
    }

    fn reset_worker_stats(&self) {
        self.inner.reset_worker_stats();
    }

    fn inline_work_threshold(&self) -> u64 {
        self.inner.inline_work_threshold()
    }
}

/// Chats kept beside the open one, and the most memory for them.
const PARKED_CHATS: usize = 2;
const PARKED_BYTES: u64 = 256 << 20;
/// The largest free block has to be this many times a copy.
const PARKED_ROOM: u64 = 4;

/// The state of a chat that was left, with the tokens it stands for.
struct ParkedChat {
    tokens: Vec<u32>,
    state: ParkedState,
}

/// What was asked for the next turn only.
#[derive(Default)]
struct NextTurn {
    constraint: Option<Box<dyn ByteConstraint>>,
    reply_limit: Option<usize>,
}

/// The state of the context, for a screen.
#[derive(Clone, Copy, Debug)]
pub struct ContextPanel {
    pub geometry: ModelGeometry,
    /// `free_ram` is what a new mode may use, the running cache's bytes
    /// included. Without [`ContextPanel::free_ram_measured`] it is the
    /// session's memory budget.
    pub host: HostFacts,
    pub free_ram_measured: bool,
    /// The session's own K/V type.
    pub native: KvCodec,
    pub config: ContextConfig,
    /// What a managed context allocated.
    pub fit: Option<Fit>,
    pub metrics: ContextMetrics,
    /// Tokens of the conversation, whatever of them the model still holds.
    pub history_tokens: usize,
    pub context_limit: usize,
    /// A failed switch could not be undone; the chat's tokens are kept.
    pub lost: bool,
}

/// How a switch is carried out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchMethod {
    /// Stored state stays as it is.
    Live,
    /// A new session reads the history again.
    Replay,
    /// There is no history, so the new session just starts.
    Restart,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextPreview {
    /// The configuration that would run; `Auto` is resolved.
    pub config: ContextConfig,
    /// The plan of `context_memory::switch`.
    pub transition: Transition,
    pub method: SwitchMethod,
    /// Why `Auto` chose it.
    pub auto_reason: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSwitched {
    pub method: SwitchMethod,
    /// Tokens run again.
    pub replayed: usize,
    /// The old session had to go before the new one could be made.
    pub released_first: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextSwitchError {
    /// This engine has one fixed context.
    Unsupported,
    Busy,
    Refused(Refusal),
    /// The history cannot be run again in the new mode; nothing changed.
    KeepsHistory(&'static str),
    Failed(SwitchError),
}

impl core::fmt::Display for ContextSwitchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Unsupported => f.write_str("the context cannot be changed here"),
            Self::Busy => f.write_str("wait until the reply is finished"),
            Self::Refused(r) => write!(f, "{}; {}", r.reason, r.remedy),
            Self::KeepsHistory(why) => f.write_str(why),
            Self::Failed(e) => match &e.rollback {
                None => write!(f, "{:?} failed ({}); the old mode is kept", e.step, e.error),
                Some(back) => write!(
                    f,
                    "{:?} failed ({}) and going back failed ({}); the chat's text is kept: choose a mode again",
                    e.step, e.error, back
                ),
            },
        }
    }
}

/// Context of the session that holds the place of a released one.
const PLACEHOLDER_CONTEXT: usize = 32;
const LOST: &str = "the model state was lost; choose a context mode again";

/// Adapter implementing [`Engine`] on top of the inference/tokenizer crates.
///
/// The caller/platform owns the loaded [`Model`] (borrowed from `'static`
/// model bytes, e.g. a boot-time embedded or memory-mapped GGUF image), the
/// [`Tokenizer`] and the platform [`Clock`]; `CoreEngine` leaks no memory and
/// borrows the model for `'static`.
///
/// Conversations are backed by [`inference_core::conversation::Conversation`]:
/// `start` appends one formatted user turn and reuses the KV cache of earlier
/// turns; `reset` starts a new conversation. `cancel` during prefill removes
/// the uncommitted user turn, while a cancel during decode commits the visible
/// partial assistant turn plus the template's end-of-turn token; the result is
/// reported by [`Engine::last_cancel_outcome`]. Statistics are measured with
/// the supplied clock around prefill/decode calls and token emission, and stay
/// `None` (`N/A`) until a real non-zero span is observed.
pub struct CoreEngine<C: Clock> {
    model: &'static Model<'static>,
    tokenizer: Tokenizer,
    backend_impls: Vec<&'static dyn Backend>,
    backend_names: Vec<&'static str>,
    base_pool: &'static dyn WorkerPool,
    pool: LimitedPool<'static>,
    clock: C,
    model_max_seq_len: usize,
    max_bytes: u64,
    /// The K/V storage of the session this engine was made with; every later
    /// session takes it too.
    kv_type: inference_core::KvType,
    /// The chat's snapshot was freed for a benchmark.
    lent: bool,
    /// Measured largest contiguous free block for the admission gate when the
    /// caller/platform supplies one; `None` leaves budget-only admission.
    largest_free_block: Option<u64>,
    /// Live provider for the largest contiguous free block, consulted at each
    /// reconfigure admission so a long-lived engine never uses a stale value.
    largest_free_block_fn: Option<fn() -> u64>,
    /// Last contiguous-admission refusal raised while building/reconfiguring
    /// the session, for diagnostics and tests.
    last_admission_refusal: Option<inference_core::memory::SessionAdmissionRefusal>,
    config: EngineConfig,
    template: ChatTemplate,
    /// Qwen3.5 turns (ChatML + think block, no BOS).
    qwen35: bool,
    /// Qwen3.5 thinking mode for the next turn (`set_thinking`).
    thinking: bool,
    /// Reasoning/answer phase of the current turn.
    think_split: chat::ThinkSplit,
    /// Whether the current (or last) turn was started in thinking mode;
    /// set by `start`, kept after the turn so `turn_limit` stays accurate.
    turn_thinking: bool,
    /// Set when the conversation had to be dropped from the model state;
    /// read once through `Engine::take_history_reset`.
    history_reset: bool,
    /// User text and answer text (reasoning excluded) of the current turn,
    /// recorded as a template-rendered turn on commit (Phase 20 D3).
    turn_prompt: String,
    turn_answer: String,
    end_turn: Option<u32>,
    conv: Conversation<'static, 'static, 'static, 'static>,
    state: CoreState,
    /// Formatted user-turn tokens + sampled tokens of the current turn.
    turn_tokens: Vec<u32>,
    turn_last_sampled: Option<u32>,
    turn_sampled: usize,
    /// Generated content tokens in the current turn (enforces the limit).
    turn_generated: usize,
    next: NextTurn,
    /// The current (or last) turn's own reply limit.
    turn_reply_limit: Option<usize>,
    /// Committed conversation tokens in KV order (replayed on reconfigure).
    history: Vec<u32>,
    /// Tokens of the conversation that the model state does not hold yet: a
    /// reply stopped in the middle of a token is rolled back by the session
    /// and prefilled again in front of the next turn.
    unapplied: Vec<u32>,
    /// Chats that were left, the oldest first. They go with the engine, so
    /// with its model, tokenizer and K/V type.
    parked: Vec<ParkedChat>,
    /// Time of the last token that went through the model.
    token_ns: u64,
    /// Time per prompt token of the last prompt step, with the clock then.
    prompt_cost: Option<(u64, u32)>,
    clock_mhz: u32,
    large_model: bool,
    /// Prefill chunk of this engine's sessions.
    prefill_batch: usize,
    /// Tokens queued for the current prompt, replayed ones included.
    prompt_len: usize,
    /// The encoders, and what is still to be encoded with where
    /// its rows go in the queued turn and the size it gets.
    media_file: Option<Box<dyn MediaFile>>,
    talk: Option<Box<Talk>>,
    talks: u32,
    picture: Option<(Media, usize, vision::Size)>,
    picture_token: Option<u32>,
    /// How long the last picture or sound took to encode.
    picture_ns: u64,
    /// A step was abandoned and [`Engine::cancel`] has not been called.
    interrupted: bool,
    utf8: Utf8Stream,
    generated_tokens: usize,
    last_cancel: Option<CancelOutcome>,
    finish: Option<FinishReason>,
    /// The system text the model's template adds, and whether it has any.
    default_system: Option<&'static str>,
    system_turn: bool,
    timing: CoreTiming,
    weight_bytes: u64,
    /// The chosen context mode; `None` is the plain full cache of
    /// `config.context_len` tokens.
    context: Option<ContextConfig>,
    context_fit: Option<Fit>,
    context_experimental: bool,
    context_switching: bool,
    free_ram_fn: Option<fn() -> u64>,
    sessions: u64,
    /// A failed switch left no session holding the chat.
    lost: bool,
    fail_at: Option<SwitchStep>,
    fail_restore: bool,
    /// The tuner's own session; it goes with the engine, so before its model.
    #[cfg(feature = "tune")]
    tune_session: Option<Session<'static, 'static>>,
    #[cfg(feature = "tune")]
    tune_workers: Option<usize>,
}

impl<C: Clock> core::fmt::Debug for CoreEngine<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CoreEngine")
            .field("context_used", &self.conv.position())
            .field("history_tokens", &self.history.len())
            .field("generated_tokens", &self.generated_tokens)
            .field("weight_bytes", &self.weight_bytes)
            .finish_non_exhaustive()
    }
}

fn validate_sampler(config: &SamplerConfig, _vocab: usize) -> Result<(), ReconfigError> {
    if !config.temperature.is_finite() || config.temperature < 0.0 {
        return Err(ReconfigError::Invalid(
            "temperature must be finite and >= 0",
        ));
    }
    if !config.top_p.is_finite() || config.top_p <= 0.0 || config.top_p > 1.0 {
        return Err(ReconfigError::Invalid("top_p must be in (0, 1]"));
    }
    Ok(())
}

impl<C: Clock> CoreEngine<C> {
    /// Builds a `CoreEngine` from a platform-owned, `'static` loaded model and
    /// tokenizer, in a fresh conversation. `chat_template` is the model's
    /// `tokenizer.chat_template` metadata string (`None` for raw models);
    /// [`Self::with_template_override`] can replace it explicitly.
    /// `max_new_tokens` bounds one assistant turn (`1..=context_len`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &'static Model<'static>,
        tokenizer: Tokenizer,
        backends: &[&'static dyn Backend],
        backend_index: usize,
        pool: &'static dyn WorkerPool,
        session_opts: SessionOptions,
        sampler_config: SamplerConfig,
        chat_template: Option<&str>,
        max_new_tokens: usize,
        clock: C,
    ) -> Result<Self, EngineError> {
        Self::new_with_prefill_batch(
            model,
            tokenizer,
            backends,
            backend_index,
            pool,
            session_opts,
            sampler_config,
            chat_template,
            max_new_tokens,
            clock,
            DEFAULT_PREFILL_BATCH,
        )
    }

    /// [`Self::new`] with the session prefill chunk (`Session::plan_for_policy`).
    /// A backend that runs on an accelerator needs the default, 16.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_prefill_batch(
        model: &'static Model<'static>,
        tokenizer: Tokenizer,
        backends: &[&'static dyn Backend],
        backend_index: usize,
        pool: &'static dyn WorkerPool,
        session_opts: SessionOptions,
        sampler_config: SamplerConfig,
        chat_template: Option<&str>,
        max_new_tokens: usize,
        clock: C,
        prefill_batch: usize,
    ) -> Result<Self, EngineError> {
        let Some(&backend) = backends.get(backend_index) else {
            return Err(EngineError::LoadFailed("no such backend"));
        };
        if backends.is_empty() {
            return Err(EngineError::LoadFailed("no backends configured"));
        }
        if session_opts.context_len == 0 {
            return Err(EngineError::LoadFailed("context_len must be > 0"));
        }
        if max_new_tokens == 0 || max_new_tokens > session_opts.context_len {
            return Err(EngineError::LoadFailed(
                "max_new_tokens must be in 1..=context_len",
            ));
        }
        validate_sampler(&sampler_config, model.config.vocab_size)
            .map_err(|_| EngineError::LoadFailed("invalid sampler config"))?;
        let weight_bytes = model.weight_bytes();
        // Contract-8 gate: plan every session buffer and admit the sequence
        // against the configured budget before allocating session state.
        let plan = Session::plan_with_prefill_batch(model, &session_opts, prefill_batch)
            .map_err(map_inference_error)?;
        if inference_core::memory::admit_session_plan(&plan, Some(session_opts.max_bytes), None)
            .is_err()
        {
            return Err(EngineError::StartFailed("out of memory"));
        }
        let session = Session::new_with_prefill_batch(model, session_opts, prefill_batch)
            .map_err(map_inference_error)?;
        let qwen35 = chat::detect_qwen35(model.is_qwen35(), chat_template);
        let template = if qwen35 {
            ChatTemplate::ChatMl
        } else {
            ChatTemplate::detect(chat_template)
        };
        let end_turn = chat::end_of_turn_token(template, &tokenizer);
        let picture_token = match model.is_lfm3() {
            true => tokenizer.token_id(PICTURE_TOKEN),
            false => None,
        };
        let think_split = chat::ThinkSplit::new(&tokenizer, false);
        let sampler = Sampler::new(sampler_config, model.config.vocab_size);
        let mut conv = Conversation::new(session, backend, pool, sampler, end_turn);
        conv.set_end_turn_suffix(&if qwen35 {
            chat::qwen35_end_turn_suffix(&tokenizer)
        } else {
            chat::end_turn_suffix(template, &tokenizer)
        });
        let workers = pool.workers().max(1);
        let limited_pool = LimitedPool::new(pool, workers);
        let backend_names = backends.iter().map(|b| b.name()).collect();
        let config = EngineConfig {
            context_len: session_opts.context_len,
            max_new_tokens,
            workers,
            backend: backend_index,
            sampler: sampler_config,
        };
        Ok(Self {
            model,
            tokenizer,
            backend_impls: backends.to_vec(),
            backend_names,
            base_pool: pool,
            pool: limited_pool,
            clock,
            model_max_seq_len: model.config.max_seq_len,
            max_bytes: session_opts.max_bytes,
            kv_type: session_opts.kv_type,
            lent: false,
            largest_free_block: None,
            largest_free_block_fn: None,
            last_admission_refusal: None,
            config,
            template,
            qwen35,
            thinking: false,
            think_split,
            turn_thinking: false,
            history_reset: false,
            turn_prompt: String::new(),
            turn_answer: String::new(),
            end_turn,
            conv,
            state: CoreState::Idle,
            turn_tokens: Vec::new(),
            turn_last_sampled: None,
            turn_sampled: 0,
            turn_generated: 0,
            next: NextTurn::default(),
            turn_reply_limit: None,
            history: Vec::new(),
            unapplied: Vec::new(),
            parked: Vec::new(),
            token_ns: 0,
            prompt_cost: None,
            clock_mhz: 0,
            prompt_len: 0,
            prefill_batch,
            large_model: (model.config.hidden_dim as u64)
                .saturating_pow(2)
                .saturating_mul(model.config.n_layers as u64)
                > LARGE_MODEL_WORK,
            media_file: None,
            talk: None,
            talks: 0,
            picture: None,
            picture_token,
            picture_ns: 0,
            interrupted: false,
            utf8: Utf8Stream::default(),
            generated_tokens: 0,
            last_cancel: None,
            finish: None,
            default_system: chat::default_system(chat_template),
            system_turn: qwen35 || chat::has_system_turn(template, chat_template),
            timing: CoreTiming::default(),
            weight_bytes,
            context: None,
            context_fit: None,
            context_experimental: false,
            context_switching: true,
            free_ram_fn: None,
            sessions: 0,
            lost: false,
            fail_at: None,
            fail_restore: false,
            #[cfg(feature = "tune")]
            tune_session: None,
            #[cfg(feature = "tune")]
            tune_workers: None,
        })
    }

    pub fn model(&self) -> &Model<'static> {
        self.model
    }

    /// Records the measured largest contiguous free block used by the
    /// contiguous-admission gate for subsequent session rebuilds.
    pub fn with_largest_free_block(mut self, largest_free_block: Option<u64>) -> Self {
        self.largest_free_block = largest_free_block;
        self
    }

    /// Supplies a live provider for the largest contiguous free block. It is
    /// called at each reconfigure admission, so a long-lived TUI engine does
    /// not act on a value captured once at construction.
    pub fn with_largest_free_block_fn(mut self, largest_free_block: fn() -> u64) -> Self {
        self.largest_free_block_fn = Some(largest_free_block);
        self
    }

    /// Supplies the memory that is free beside what is running, for the
    /// context modes. Without it they are held to the session budget only.
    pub fn with_free_ram_fn(mut self, free_ram: fn() -> u64) -> Self {
        self.free_ram_fn = Some(free_ram);
        self
    }

    /// For a backend that works with the full cache only.
    pub fn without_context_switching(mut self) -> Self {
        self.context_switching = false;
        self
    }

    /// Makes the next switch fail at `step`, and its undoing too with
    /// `restore`. For tests of the way back.
    #[doc(hidden)]
    pub fn fail_next_switch(&mut self, step: Option<SwitchStep>, restore: bool) {
        self.fail_at = step;
        self.fail_restore = restore;
    }

    /// How long the conversation may get.
    fn context_limit(&self) -> usize {
        match &self.context {
            Some(c) => usize::try_from(c.params.requested_tokens).unwrap_or(usize::MAX),
            None => self.config.context_len,
        }
    }

    /// Typed refusal from the last refused session build/reconfigure, if any.
    pub fn last_admission_refusal(
        &self,
    ) -> Option<inference_core::memory::SessionAdmissionRefusal> {
        self.last_admission_refusal
    }

    /// Read-only committed conversation tokens currently represented in the
    /// KV cache (previous finished turns in order, excluding any in-progress
    /// or cancelled turn). Useful for persistence/parity validation.
    pub fn history_tokens(&self) -> &[u32] {
        &self.history
    }

    /// Explicit chat-template override hook (e.g. for a model whose GGUF has
    /// no `tokenizer.chat_template` metadata). Default is metadata detection;
    /// call before the first `start`.
    pub fn with_template_override(mut self, template_str: Option<&str>) -> Self {
        if let Some(s) = template_str {
            self.qwen35 = chat::detect_qwen35(self.model.is_qwen35(), Some(s));
            self.template = if self.qwen35 {
                ChatTemplate::ChatMl
            } else {
                ChatTemplate::detect(Some(s))
            };
            self.default_system = chat::default_system(Some(s));
            self.system_turn = self.qwen35 || chat::has_system_turn(self.template, Some(s));
            self.end_turn = chat::end_of_turn_token(self.template, &self.tokenizer);
            self.conv.set_end_turn_token(self.end_turn);
            let suffix = self.end_turn_suffix();
            self.conv.set_end_turn_suffix(&suffix);
        }
        self
    }

    /// Reply limit for the current turn: thinking turns get at least
    /// [`THINKING_MIN_REPLY`] tokens (bounded by half the context) so the
    /// reasoning can finish; the reference answer to "What is 2+3?" closes
    /// its reasoning after 118-177 tokens.
    fn reply_limit(&self) -> usize {
        if let Some(limit) = self.turn_reply_limit {
            return limit.clamp(1, self.context_limit());
        }
        let cfg = self.config.max_new_tokens;
        if self.turn_thinking {
            cfg.max(THINKING_MIN_REPLY.min(self.config.context_len / 2))
                .min(self.context_limit())
        } else {
            cfg.min(self.context_limit())
        }
    }

    pub fn set_sampler_config(&mut self, config: SamplerConfig) {
        self.config.sampler = config;
    }

    fn active_backend(&self) -> &'static dyn Backend {
        self.backend_impls[self.config.backend]
    }

    fn validate_config(&self, next: &EngineConfig) -> Result<(), ReconfigError> {
        if next.backend >= self.backend_impls.len() {
            return Err(ReconfigError::Invalid("unknown backend index"));
        }
        if next.context_len == 0 {
            return Err(ReconfigError::Invalid("context_len must be > 0"));
        }
        if next.context_len > self.model_max_seq_len {
            return Err(ReconfigError::ExceedsModelLimit("context_len"));
        }
        if next.workers == 0 || next.workers > self.base_pool.workers().max(1) {
            return Err(ReconfigError::Invalid(
                "workers must be in 1..=pool workers",
            ));
        }
        if next.max_new_tokens == 0 || next.max_new_tokens > next.context_len {
            return Err(ReconfigError::Invalid(
                "max_new_tokens must be in 1..=context_len",
            ));
        }
        validate_sampler(&next.sampler, self.model.config.vocab_size)?;
        Ok(())
    }

    /// Plans, admits and allocates a session beside whatever is live now.
    fn admitted_session(
        &mut self,
        opts: SessionOptions,
    ) -> Result<Session<'static, 'static>, ReconfigError> {
        let refused = |err| match err {
            InferenceError::OutOfMemoryBudget { .. } | InferenceError::AllocFailed => {
                ReconfigError::OutOfMemory
            }
            _ => ReconfigError::Invalid("session allocation failed"),
        };
        self.last_admission_refusal = None;
        let largest_free_block = match self.largest_free_block_fn {
            Some(provider) => Some(provider()),
            None => self.largest_free_block,
        };
        // The engine's chunk, or the default when only that fits.
        let mut batch = self.prefill_batch;
        loop {
            let fits = Session::plan_with_prefill_batch(self.model, &opts, batch)
                .map_err(refused)
                .and_then(|plan| {
                    inference_core::memory::admit_session_plan(
                        &plan,
                        Some(opts.max_bytes),
                        largest_free_block,
                    )
                    .map_err(|refusal| {
                        self.last_admission_refusal = Some(refusal);
                        ReconfigError::OutOfMemory
                    })
                });
            match fits {
                Ok(()) => break,
                Err(error) if batch == DEFAULT_PREFILL_BATCH => return Err(error),
                Err(_) => {
                    self.last_admission_refusal = None;
                    batch = DEFAULT_PREFILL_BATCH;
                }
            }
        }
        Session::new_with_prefill_batch(self.model, opts, batch).map_err(refused)
    }

    /// An empty conversation over `session`, with the chat's history policy.
    fn conversation_over(
        &self,
        session: Session<'static, 'static>,
        config: &EngineConfig,
    ) -> Conversation<'static, 'static, 'static, 'static> {
        let mut conv = Conversation::new(
            session,
            self.backend_impls[config.backend],
            self.base_pool,
            Sampler::new(config.sampler, self.model.config.vocab_size),
            self.end_turn,
        );
        // Without the suffix, turns committed after a reconfigure lacked
        // the template's newline after <|im_end|>.
        conv.set_end_turn_suffix(&self.end_turn_suffix());
        conv.set_thinking_history(self.conv.thinking_history());
        conv
    }

    fn end_turn_suffix(&self) -> Vec<u32> {
        if self.qwen35 {
            chat::qwen35_end_turn_suffix(&self.tokenizer)
        } else {
            chat::end_turn_suffix(self.template, &self.tokenizer)
        }
    }

    /// Another context for an empty chat when a second session does not fit
    /// beside the first: the session replaces its own cache.
    fn resize_empty(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        // What an earlier, cancelled prompt left behind.
        self.conv.reset();
        if let Err(err) = self.conv.resize_context(next.context_len, self.max_bytes) {
            self.config.context_len = self.conv.context_len();
            return Err(match err {
                InferenceError::OutOfMemoryBudget { .. } | InferenceError::AllocFailed => {
                    ReconfigError::OutOfMemory
                }
                _ => ReconfigError::Invalid("the context cannot be changed"),
            });
        }
        self.last_admission_refusal = None;
        self.config = *next;
        self.pool = LimitedPool::new(self.base_pool, next.workers);
        *self.conv.sampler_mut() = Sampler::new(next.sampler, self.model.config.vocab_size);
        self.clear_turn_state();
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true,
        })
    }

    fn clear_turn_state(&mut self) {
        self.turn_tokens.clear();
        self.turn_last_sampled = None;
        self.turn_sampled = 0;
        self.turn_generated = 0;
        self.utf8 = Utf8Stream::default();
        self.think_split = chat::ThinkSplit::new(&self.tokenizer, false);
        self.turn_prompt.clear();
        self.turn_answer.clear();
        self.picture = None;
    }

    fn abort_turn(&mut self) {
        // Error paths must never commit partial output; only a user cancel
        // may retain visible assistant tokens.
        self.conv.discard_turn();
        self.sync_dropped_history();
        self.clear_turn_state();
        self.state = CoreState::Idle;
    }

    /// Recurrent models (Qwen3.5) cannot rewind with `truncate`: a rollback
    /// restores the turn-boundary checkpoint (`Recovery::Recovered`, keep the
    /// history mirror at the restored boundary, no reset notice) or, only
    /// when no checkpoint was admitted, resets the conversation and drops
    /// history (`Recovery::Reset`, today's reset notice).
    fn sync_dropped_history(&mut self) {
        let recovery = self.conv.take_recovery();
        let dropped = self.conv.take_history_dropped();
        if matches!(recovery, Some(Recovery::Reset)) || (recovery.is_none() && dropped) {
            self.history.clear();
            self.history_reset = true;
        }
        // A non-rewindable rollback under TemplateCompatible resets the
        // model state but keeps the recorded history (replayed next turn):
        // the KV mirror must not claim more than the state holds.
        let pos = self.conv.position();
        if self.history.len() > pos {
            self.history.truncate(pos);
        }
    }

    /// Puts back the longest parked state whose tokens `tokens` starts with,
    /// all of them and in order. Returns how many that are.
    fn unpark(&mut self, tokens: &[u32]) -> usize {
        if self.conv.thinking_history() != ThinkingHistory::RetainGenerated {
            return 0;
        }
        let fits = |p: &ParkedChat| tokens.starts_with(&p.tokens);
        let found = self.parked.iter().enumerate().filter(|(_, p)| fits(p));
        let Some((at, _)) = found.max_by_key(|(_, p)| p.tokens.len()) else {
            return 0;
        };
        let chat = self.parked.remove(at);
        let done = self.conv.unpark(&chat.state);
        if done {
            chat.tokens.len()
        } else {
            0
        }
    }

    /// Records the turn just committed as the chat template renders it
    /// (Qwen3.5 only), so TemplateCompatible can replay it later.
    fn record_template_turn(&mut self) {
        if !self.qwen35 {
            return;
        }
        let ids =
            chat::qwen35_history_turn_tokens(&self.tokenizer, &self.turn_prompt, &self.turn_answer);
        // Allocation failure only loses the template copy; the generated
        // history in the model state is unaffected.
        let _ = self.conv.record_template_turn(&ids);
    }

    /// Appends the current turn's tokens (user + sampled assistant tokens)
    /// plus the template end-of-turn token when `finish_turn`/a partial
    /// cancel actually appended it, keeping `history` in KV order.
    ///
    /// `tail` is [`Conversation::commit_tail`] taken just before the commit:
    /// it restarts at the last sampled token (not yet in the KV), so that
    /// token is replaced by the tail here.
    fn commit_history(&mut self, tail: &[u32]) {
        if self.turn_last_sampled.is_some() {
            self.turn_tokens.pop();
        }
        self.turn_tokens.extend_from_slice(tail);
        self.history.extend_from_slice(&self.turn_tokens);
        // The committed turn started with them.
        self.unapplied.clear();
    }

    /// A thinking turn ending inside its reasoning is committed with the
    /// think block closed (Q19-R-08).
    fn prepare_commit(&mut self) -> Vec<u32> {
        if self.think_split.in_reasoning() {
            let close = chat::qwen35_close_reasoning_tokens(&self.tokenizer);
            self.conv.set_turn_close(&close);
        }
        self.conv.commit_tail()
    }

    fn failed(&mut self, error: InferenceError) -> EngineStep {
        if matches!(error, InferenceError::ContextExhausted) {
            self.finish = Some(FinishReason::Context);
        }
        self.abort_turn();
        EngineStep::Error(map_inference_error(error))
    }

    fn finish_current_turn(&mut self, why: FinishReason) -> EngineStep {
        let tail = self.prepare_commit();
        let backend = self.active_backend();
        let result = self.conv.finish_turn_with(backend, &self.pool);
        match result {
            Ok(()) => {
                self.commit_history(&tail);
                self.record_template_turn();
                self.clear_turn_state();
                self.state = CoreState::Idle;
                self.finish = Some(why);
                EngineStep::Done
            }
            // Conversation already rolled back on ContextExhausted; any
            // other error is also closed to a consistent boundary.
            Err(err) => self.failed(err),
        }
    }

    /// Tokens for the next prompt step: up to 32 or the session chunk, or fewer for a model whose last
    /// measured time per token, scaled to the clock now, would pass
    /// [`PREFILL_STEP_NS`], in multiples of [`PREFILL_MIN_TOKENS`]. The
    /// tokens computed do not depend on it.
    fn prefill_chunk(&self) -> usize {
        let Some((ns, then)) = self.prompt_cost else {
            return if self.large_model {
                PREFILL_MIN_TOKENS
            } else {
                PREFILL_CHUNK_TOKENS
            };
        };
        let ns = match self.clock_mhz {
            now if now > 0 && then > 0 => ns.saturating_mul(u64::from(then)) / u64::from(now),
            _ => ns,
        };
        usize::try_from(PREFILL_STEP_NS / ns.max(1))
            .unwrap_or(PREFILL_CHUNK_TOKENS)
            .clamp(
                PREFILL_MIN_TOKENS,
                self.prefill_batch.max(PREFILL_CHUNK_TOKENS),
            )
            / PREFILL_MIN_TOKENS
            * PREFILL_MIN_TOKENS
    }

    /// Ends a reply keeping every token the model state holds; what is left
    /// of it waits for the next prompt. `shown` says whether the last sampled
    /// token was shown. `false`, with nothing changed, if it cannot be done.
    fn close_reply(&mut self, shown: bool) -> bool {
        self.prepare_commit();
        let Some(mut tail) = self.conv.commit_deferred() else {
            return false;
        };
        if shown {
            // Sampled and shown, not yet in the model state: in the tail.
            self.turn_tokens.pop();
        } else if !tail.is_empty() {
            tail.remove(0);
        }
        self.history.extend_from_slice(&self.turn_tokens);
        self.unapplied = tail;
        self.record_template_turn();
        let assistant_tokens = self.turn_sampled;
        self.sync_dropped_history();
        self.clear_turn_state();
        self.state = CoreState::Idle;
        self.last_cancel = Some(CancelOutcome::CommittedPartial { assistant_tokens });
        true
    }

    /// A step was abandoned between layers, and the conversation has rolled
    /// the turn back. Finishes the cancel: a prompt is dropped, a reply in
    /// progress is kept and marked for prefill with the next turn.
    fn interrupt(&mut self) -> EngineStep {
        let _ = self.conv.take_recovery();
        let _ = self.conv.take_history_dropped();
        // A recurrent session without a usable checkpoint starts over; then
        // the earlier turns have to be applied again too.
        let lost = self.conv.position() < self.history.len();
        let mut again = if lost {
            core::mem::take(&mut self.history)
        } else {
            Vec::new()
        };
        let outcome = if matches!(self.state, CoreState::Decoding) {
            // The same tokens a cancel between tokens would have committed.
            let last = self.turn_tokens.pop();
            again.append(&mut self.turn_tokens);
            again.extend(last.filter(|&t| Some(t) != self.end_turn));
            if self.think_split.in_reasoning() {
                again.extend(chat::qwen35_close_reasoning_tokens(&self.tokenizer));
            }
            if let Some(end) = self.end_turn {
                again.push(end);
                again.extend(self.end_turn_suffix());
            }
            self.unapplied = again;
            self.record_template_turn();
            CancelOutcome::CommittedPartial {
                assistant_tokens: self.turn_sampled,
            }
        } else {
            again.append(&mut self.unapplied);
            self.unapplied = again;
            CancelOutcome::RolledBack
        };
        self.clear_turn_state();
        self.state = CoreState::Idle;
        self.last_cancel = Some(outcome);
        self.interrupted = true;
        EngineStep::Progress
    }

    fn step_decoding(&mut self, hook: &mut StopHook<'_>) -> EngineStep {
        let feed_step = self.turn_sampled > 0;
        let backend = self.active_backend();
        let before = self.clock.now_ns();
        let constrained = self.conv.is_constrained();
        #[cfg(feature = "tune")]
        let pool = self
            .tune_workers
            .filter(|_| self.config.workers == self.base_pool.workers().max(1))
            .map(|n| LimitedPool::new(self.base_pool, n));
        #[cfg(feature = "tune")]
        let pool = pool.as_ref().unwrap_or(&self.pool);
        #[cfg(not(feature = "tune"))]
        let pool = &self.pool;
        let result = self
            .conv
            .decode_step_with_text(backend, pool, hook, &self.tokenizer);
        let after = self.clock.now_ns();
        let dt = after.saturating_sub(before);
        if feed_step {
            self.token_ns = dt;
            self.timing.record_decode(dt);
            self.timing.record_itl(dt);
        }
        match result {
            Ok(token) => {
                let end = Some(token) == self.tokenizer.eos
                    || Some(token) == self.end_turn
                    || (constrained && self.tokenizer.ends_reply(token))
                    || (self.qwen35 && chat::qwen35_is_stop_token(&self.tokenizer, token));
                // A Stop that arrived while this token was computed: it is
                // neither shown nor kept.
                if hook.stop && feed_step && !end && self.close_reply(false) {
                    self.interrupted = true;
                    return EngineStep::Progress;
                }
                self.turn_sampled += 1;
                self.turn_last_sampled = Some(token);
                self.turn_tokens.push(token);
                if end {
                    return self.finish_current_turn(FinishReason::Stop);
                }
                self.turn_generated += 1;
                self.generated_tokens += 1;
                let mut text = String::new();
                // Thinking turns: reasoning is shown after a "(thinking)"
                // marker, the `</think>` token becomes an "(answer)" marker.
                let first = self.turn_generated == 1;
                let part = self.think_split.push(token);
                match part {
                    chat::ThinkPart::EndOfReasoning => {
                        text.push_str("\n(answer) ");
                        let now_ns = self.clock.now_ns();
                        self.timing.note_emitted_token(now_ns);
                        return EngineStep::Token(text);
                    }
                    chat::ThinkPart::Reasoning if first => text.push_str("(thinking) "),
                    _ => {}
                }
                let mut piece = Vec::new();
                self.tokenizer.piece_bytes(token, &mut piece);
                self.utf8.push(&piece, &mut |s| text.push_str(s));
                if part == chat::ThinkPart::Answer {
                    self.turn_answer.push_str(&text);
                }
                if text.is_empty() {
                    EngineStep::Progress
                } else {
                    let now_ns = self.clock.now_ns();
                    self.timing.note_emitted_token(now_ns);
                    EngineStep::Token(text)
                }
            }
            Err(InferenceError::Cancelled) if hook.abort => self.interrupt(),
            Err(err) => self.failed(err),
        }
    }
}

/// Whether a session built for `a` is the one `b` would build.
fn same_state(a: &ContextConfig, b: &ContextConfig) -> bool {
    let mut b = *b;
    b.preset = a.preset;
    b.persistence = a.persistence;
    b.params.checkpoint_interval = a.params.checkpoint_interval;
    b.params.write_budget_per_mtok = a.params.write_budget_per_mtok;
    if a.is_native() && b.is_native() {
        // A full cache has its length and its precision, nothing else.
        return a.key == b.key && a.params.requested_tokens == b.params.requested_tokens;
    }
    *a == b
}

fn open_failed(error: OpenError) -> ContextError {
    match error {
        OpenError::Refused(r) => ContextError::Unsupported(r.reason),
        OpenError::Context(e) => e,
        OpenError::Session(e) => session_failed(e),
    }
}

fn session_failed(error: InferenceError) -> ContextError {
    match error {
        InferenceError::OutOfMemoryBudget { .. } | InferenceError::AllocFailed => {
            ContextError::AllocFailed
        }
        _ => ContextError::Invalid("the session could not be made or filled"),
    }
}

type Opened = (Session<'static, 'static>, Option<Fit>);

impl<C: Clock> CoreEngine<C> {
    fn native_codec(&self) -> KvCodec {
        match self.kv_type {
            inference_core::KvType::F32 => KvCodec::F32,
            inference_core::KvType::F16 => KvCodec::F16,
            inference_core::KvType::Q8_0 => KvCodec::Q8 { group: 32 },
        }
    }

    /// The plain cache, as a configuration.
    fn default_context(&self) -> ContextConfig {
        let mut c = ContextConfig::default();
        c.params.requested_tokens = self.config.context_len as u64;
        c.params.resident_budget = self.max_bytes;
        c
    }

    fn active_context(&self) -> ContextConfig {
        self.context.unwrap_or_else(|| self.default_context())
    }

    fn stored_context(&self, c: ContextConfig) -> Option<ContextConfig> {
        let plain = self.default_context();
        (!(c.preset == plain.preset && same_state(&plain, &c))).then_some(c)
    }

    /// Bytes the running cache would give back.
    fn held_bytes(&self) -> u64 {
        if self.lost {
            0
        } else {
            self.conv.session().memory().kv_cache_bytes
        }
    }

    fn host_facts(&self, experimental: bool) -> HostFacts {
        let free = match self.free_ram_fn {
            Some(free) => free().saturating_add(self.held_bytes()),
            None => self.max_bytes,
        };
        // No session store and no verified volume exist behind this engine.
        HostFacts {
            free_ram: free,
            experimental,
            ..HostFacts::default()
        }
    }

    fn history_facts(&self) -> HistoryFacts {
        let tokens = self.history.len() as u64;
        let metrics = self.conv.session().context_metrics().unwrap_or_default();
        HistoryFacts {
            tokens,
            replayable: !self.has_picture(&self.history) && !self.has_picture(&self.unapplied),
            dropped: metrics.dropped_tokens,
            pages_complete: metrics.dropped_tokens == 0,
        }
    }

    /// An empty session in the given mode, beside whatever is live.
    fn open_session(&mut self, context: Option<&ContextConfig>) -> Result<Opened, ContextError> {
        let c = context.copied().unwrap_or_else(|| self.default_context());
        let opts = SessionOptions {
            kv_type: self.kv_type,
            context_len: self.config.context_len,
            max_bytes: self.max_bytes,
        };
        self.sessions += 1;
        // Cold pages stay in memory, so the identity only tells sessions apart.
        let host = ContextHost {
            facts: HostFacts {
                free_ram: u64::MAX,
                experimental: true,
                ..HostFacts::default()
            },
            identity: PageIdentity {
                session: self.sessions,
                model: self.weight_bytes,
                sequence: 0,
                rope: 0,
            },
            store: None,
            weights_bytes: self.weight_bytes,
        };
        Session::open_context(self.model, opts, self.prefill_batch, &c, host).map_err(open_failed)
    }

    fn replay(
        &mut self,
        session: &mut Session<'static, 'static>,
        tokens: &[u32],
    ) -> Result<(), ContextError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let backend = self.active_backend();
        session
            .prefill(tokens, backend, &self.pool, &mut NoHook)
            .map_err(session_failed)
    }

    /// The chat's conversation over `session`, the template rendering of the
    /// history carried over.
    fn adopt(
        &self,
        session: Session<'static, 'static>,
        template: &[u32],
        complete: bool,
    ) -> Result<Conversation<'static, 'static, 'static, 'static>, ContextError> {
        let mut conv = self.conversation_over(session, &self.config);
        if !template.is_empty() {
            conv.record_template_turn(template)
                .map_err(session_failed)?;
        }
        if !complete {
            conv.mark_template_history_incomplete();
        }
        Ok(conv)
    }

    /// Frees the running session by putting a very small one in its place.
    fn release_session(&mut self) -> Result<(), ContextError> {
        let opts = SessionOptions {
            kv_type: self.kv_type,
            context_len: PLACEHOLDER_CONTEXT.min(self.model_max_seq_len),
            max_bytes: self.max_bytes,
        };
        let session = Session::new_with_prefill_batch(self.model, opts, DEFAULT_PREFILL_BATCH)
            .map_err(session_failed)?;
        self.conv = self.conversation_over(session, &self.config);
        self.context_fit = None;
        Ok(())
    }

    fn run_context_switch(
        &mut self,
        to: ContextConfig,
        method: SwitchMethod,
    ) -> Result<ContextSwitched, ContextSwitchError> {
        let replayed = self.history.len();
        let mut steps = Switching {
            old: self.context,
            was_lost: self.lost,
            to,
            tokens: Vec::new(),
            template: Vec::new(),
            complete: true,
            new: None,
            ready: None,
            release_first: false,
            released: false,
            engine: self,
        };
        let outcome = switch::run_switch(&mut steps);
        let released_first = steps.released;
        match outcome {
            Ok(()) => {}
            // After the commit the new mode stands.
            Err(e) if e.step == SwitchStep::Release => {}
            Err(e) => return Err(ContextSwitchError::Failed(e)),
        }
        Ok(ContextSwitched {
            method,
            replayed,
            released_first,
        })
    }

    /// Other workers or another backend with a context mode chosen.
    fn reconfigure_context(
        &mut self,
        next: &EngineConfig,
    ) -> Result<ReconfigOutcome, ReconfigError> {
        let Some(context) = self.context else {
            return Err(ReconfigError::Invalid("no context mode"));
        };
        if !self.history_facts().replayable {
            return Err(ReconfigError::Invalid(
                "this chat has a picture or sound; start a new chat first",
            ));
        }
        let old = self.config;
        self.config = *next;
        self.pool = LimitedPool::new(self.base_pool, next.workers);
        let method = SwitchMethod::Replay;
        match self.run_context_switch(context, method) {
            Ok(_) => {
                self.clear_turn_state();
                Ok(ReconfigOutcome::SessionRebuilt {
                    history_restored: true,
                })
            }
            Err(_) => {
                self.config = old;
                self.pool = LimitedPool::new(self.base_pool, old.workers);
                Err(ReconfigError::Invalid(
                    "the session could not be rebuilt in this context mode",
                ))
            }
        }
    }
}

/// One switch of the context mode, as `switch::run_switch` drives it. The
/// engine's history is not changed by any step.
struct Switching<'e, C: Clock> {
    engine: &'e mut CoreEngine<C>,
    old: Option<ContextConfig>,
    was_lost: bool,
    to: ContextConfig,
    tokens: Vec<u32>,
    template: Vec<u32>,
    complete: bool,
    new: Option<Opened>,
    ready: Option<(
        Conversation<'static, 'static, 'static, 'static>,
        Option<Fit>,
    )>,
    release_first: bool,
    released: bool,
}

fn copied(tokens: &[u32]) -> Result<Vec<u32>, ContextError> {
    let mut v = Vec::new();
    v.try_reserve_exact(tokens.len())
        .map_err(|_| ContextError::AllocFailed)?;
    v.extend_from_slice(tokens);
    Ok(v)
}

impl<C: Clock> Switching<'_, C> {
    fn injected(&mut self, step: SwitchStep) -> Result<(), ContextError> {
        if self.engine.fail_at == Some(step) {
            self.engine.fail_at = None;
            return Err(ContextError::Invalid("injected failure"));
        }
        Ok(())
    }

    fn open_new(&mut self) -> Result<(), ContextError> {
        if self.release_first && !self.released {
            self.engine.release_session()?;
            self.released = true;
        }
        let to = self.to;
        let context = self.engine.stored_context(to);
        match self.engine.open_session(context.as_ref()) {
            Ok(opened) => self.new = Some(opened),
            // Both do not fit: the old one has to go first.
            Err(ContextError::AllocFailed | ContextError::Budget { .. }) if !self.released => {
                self.release_first = true;
                return self.open_new();
            }
            Err(e) => return Err(e),
        }
        Ok(())
    }
}

impl<C: Clock> SwitchSteps for Switching<'_, C> {
    fn pause(&mut self) -> Result<(), ContextError> {
        if !matches!(self.engine.state, CoreState::Idle) || self.engine.talking() {
            return Err(ContextError::Invalid("a turn is running"));
        }
        // Parked states belong to the old mode, and hold memory.
        self.engine.parked.clear();
        self.injected(SwitchStep::Pause)
    }

    fn validate(&mut self) -> Result<(), ContextError> {
        let geometry = self.engine.model.context_geometry(self.engine.weight_bytes);
        let host = self.engine.host_facts(self.engine.context_experimental);
        validate(&self.to, &geometry, &host).map_err(|r| ContextError::Unsupported(r.reason))?;
        self.injected(SwitchStep::Validate)
    }

    fn estimate(&mut self) -> Result<(), ContextError> {
        let geometry = self.engine.model.context_geometry(self.engine.weight_bytes);
        let needed = estimate(&self.to, &geometry, self.engine.native_codec())?.resident;
        self.release_first =
            self.was_lost || self.engine.free_ram_fn.is_some_and(|free| needed > free());
        self.injected(SwitchStep::Estimate)
    }

    fn preserve(&mut self) -> Result<(), ContextError> {
        self.tokens = copied(&self.engine.history)?;
        self.template = copied(self.engine.conv.template_history())?;
        self.complete = self.engine.conv.template_history_complete();
        self.injected(SwitchStep::Preserve)
    }

    fn initialise(&mut self) -> Result<(), ContextError> {
        self.open_new()?;
        self.injected(SwitchStep::Initialise)
    }

    fn convert(&mut self) -> Result<(), ContextError> {
        // A conversion in place is not implemented: the history runs again.
        let Some((mut session, fit)) = self.new.take() else {
            return Err(ContextError::Invalid("no new session"));
        };
        self.engine.replay(&mut session, &self.tokens)?;
        let conv = self.engine.adopt(session, &self.template, self.complete)?;
        self.ready = Some((conv, fit));
        self.injected(SwitchStep::Convert)
    }

    fn check(&mut self) -> Result<(), ContextError> {
        let held = self.ready.as_ref().map(|(conv, _)| conv.position());
        if held != Some(self.tokens.len()) {
            return Err(ContextError::Invalid("the history was not all read"));
        }
        self.injected(SwitchStep::Check)
    }

    fn commit(&mut self) -> Result<(), ContextError> {
        self.injected(SwitchStep::Commit)?;
        let Some((conv, fit)) = self.ready.take() else {
            return Err(ContextError::Invalid("no new session"));
        };
        self.engine.context = self.engine.stored_context(self.to);
        self.engine.context_fit = fit;
        self.engine.conv = conv;
        self.engine.lost = false;
        Ok(())
    }

    fn release(&mut self) -> Result<(), ContextError> {
        // The old session was dropped by the commit.
        self.injected(SwitchStep::Release)
    }

    fn rollback(&mut self) -> Result<(), ContextError> {
        self.new = None;
        self.ready = None;
        if !self.released {
            return Ok(());
        }
        let old = self.old;
        let restored = if core::mem::take(&mut self.engine.fail_restore) {
            Err(ContextError::Invalid("injected failure"))
        } else {
            self.engine
                .open_session(old.as_ref())
                .and_then(|(mut session, fit)| {
                    self.engine.replay(&mut session, &self.tokens)?;
                    let conv = self.engine.adopt(session, &self.template, self.complete)?;
                    Ok((conv, fit))
                })
        };
        match restored {
            Ok((conv, fit)) => {
                self.engine.conv = conv;
                self.engine.context_fit = fit;
                self.engine.lost = false;
                Ok(())
            }
            Err(e) => {
                self.engine.lost = true;
                Err(e)
            }
        }
    }
}

/// Why a sentence had no sound.
const SAID_NOTHING: &str = "the model said nothing";
/// The longest sentence said, in tokens; about as long as the longest speech.
const SPEECH_TOKENS: usize = 400;
/// The most sound kept of one reply: two minutes.
const TALK_SAMPLES: usize = 120 * speech::RATE;
/// The most sentences waiting to be said.
const TALK_QUEUE: usize = 64;
/// Bytes of a WAV file before its samples.
pub const WAV_HEAD: usize = 44;

/// The sound of a reply, sentence after sentence.
#[derive(Clone, Copy)]
pub struct Spoken<'a> {
    /// Goes up with each reply said.
    pub id: u32,
    /// A WAV file, 16 bits, mono, of all made so far: it only grows.
    pub wav: &'a [u8],
    /// More is to come.
    pub more: bool,
    /// Some of the reply was left unsaid.
    pub cut: bool,
}

impl core::fmt::Debug for Spoken<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Spoken")
            .field("id", &self.id)
            .field("bytes", &self.wav.len())
            .field("more", &self.more)
            .field("cut", &self.cut)
            .finish()
    }
}

/// A sentence being said, with a session of its own.
struct Speech {
    session: Session<'static, 'static>,
    prompt: Vec<u32>,
    begun: bool,
    frames: Vec<speech::Frame>,
    seed: u64,
}

/// A reply being said.
struct Talk {
    split: Splitter,
    queue: VecDeque<String>,
    saying: Option<Box<Speech>>,
    /// The reply still grows.
    writing: bool,
    /// The steps are this talk's alone: no reply is being written.
    alone: bool,
    wav: Vec<u8>,
    cut: bool,
}

impl Talk {
    fn new() -> Self {
        Self {
            split: Splitter::default(),
            queue: VecDeque::new(),
            saying: None,
            writing: false,
            alone: false,
            wav: Vec::new(),
            cut: false,
        }
    }

    fn work(&self) -> bool {
        self.saying.is_some() || !self.queue.is_empty()
    }

    /// Takes more of the reply; `None`: it is whole.
    fn hear(&mut self, more: Option<&str>) {
        let (queue, cut) = (&mut self.queue, &mut self.cut);
        let add = |piece: &str| match queue.len() < TALK_QUEUE && !*cut {
            true => queue.push_back(piece.into()),
            false => *cut = true,
        };
        match more {
            Some(text) => self.split.push(text, add),
            None => {
                self.split.finish(add);
                self.writing = false;
            }
        }
    }

    /// Says no more, and keeps what was made.
    fn give_up(&mut self) {
        self.cut = true;
        self.queue.clear();
        self.saying = None;
        self.split.reset();
    }

    fn append(&mut self, sound: &[f32]) -> Result<(), EngineError> {
        let had = self.wav.len().saturating_sub(WAV_HEAD) / 2;
        let take = sound.len().min(TALK_SAMPLES - had);
        let head = if self.wav.is_empty() { WAV_HEAD } else { 0 };
        self.wav
            .try_reserve(head + 2 * take)
            .map_err(|_| EngineError::StartFailed("no memory for the sound"))?;
        if head > 0 {
            let rate = speech::RATE as u32;
            self.wav
                .extend_from_slice(b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0");
            self.wav.extend_from_slice(&rate.to_le_bytes());
            self.wav.extend_from_slice(&(2 * rate).to_le_bytes());
            self.wav.extend_from_slice(b"\x02\0\x10\0data\0\0\0\0");
        }
        let samples = sound[..take].iter().map(|v| (v * 32767.0) as i16);
        self.wav.extend(samples.flat_map(i16::to_le_bytes));
        let len = (self.wav.len() - WAV_HEAD) as u32;
        self.wav[4..8].copy_from_slice(&(36 + len).to_le_bytes());
        self.wav[40..44].copy_from_slice(&len.to_le_bytes());
        if take < sound.len() {
            self.give_up();
        }
        Ok(())
    }
}

/// Without the marks a voice would read out.
fn sayable(text: &str) -> String {
    let text = text.rsplit("</think>").next().unwrap_or(text);
    let kept = text.chars().filter(|c| !matches!(c, '*' | '#' | '`' | '|'));
    kept.collect::<String>().trim().into()
}

/// One of the encoders in a file.
fn encoder<'f, E>(
    file: &'f dyn MediaFile,
    load: fn(&Gguf<'f>) -> Result<E, InferenceError>,
    adopt: fn(&mut E, &inference_core::Q4x4Repacked) -> Result<(), InferenceError>,
) -> Result<E, EngineError> {
    let gguf = Gguf::parse(file.bytes(), &Limits::default())
        .map_err(|_| EngineError::StartFailed("the file of the encoders is damaged"))?;
    let mut encoder = load(&gguf).map_err(map_inference_error)?;
    if let Some(proof) = file.repacked() {
        adopt(&mut encoder, proof).map_err(map_inference_error)?;
    }
    Ok(encoder)
}

impl<C: Clock> CoreEngine<C> {
    fn has_picture(&self, tokens: &[u32]) -> bool {
        self.picture_token.is_some_and(|t| tokens.contains(&t))
    }

    /// Makes room for a picture or sound before the text of a turn: where its rows
    /// begin, and the size a picture is encoded at.
    fn place(
        &self,
        media: Media,
        turn: &mut Vec<u32>,
    ) -> Result<(Media, usize, vision::Size), EngineError> {
        let file = self.media_file.as_deref();
        let file = file.ok_or(EngineError::StartFailed("no encoder is loaded"))?;
        let (size, rows) = match &media {
            Media::Picture(p) => {
                let size = encoder(file, ImageEncoder::load, ImageEncoder::adopt_q4_0x4)?
                    .target_size((p.width, p.height), PICTURE_TOKENS)
                    .ok_or(EngineError::StartFailed(
                        "the picture has a size that does not fit",
                    ))?;
                (size, ImageEncoder::tokens(size))
            }
            Media::Sound(s) => {
                let rows = AudioEncoder::tokens(s.len());
                let rows = rows.ok_or(EngineError::StartFailed("the sound is too long"))?;
                ((0, 0), rows)
            }
        };
        let id = |text| self.tokenizer.token_id(text);
        let around = (
            id("<|vision_start|>"),
            id("<|vision_end|>"),
            id("<|im_start|>"),
        );
        let (Some(start), Some(end), Some(turn_start)) = around else {
            return Err(EngineError::StartFailed("this model takes text only"));
        };
        let mut header = Vec::new();
        self.tokenizer
            .encode("user\n", false, 16, &mut header)
            .map_err(|_| EngineError::StartFailed("tokenization failed"))?;
        let text = turn
            .iter()
            .position(|&t| t == turn_start)
            .map(|at| at + 1 + header.len())
            .filter(|&at| turn[..at.min(turn.len())].ends_with(&header));
        let (Some(at), Some(token)) = (text, self.picture_token) else {
            return Err(EngineError::StartFailed("this model takes text only"));
        };
        let rows = core::iter::repeat_n(token, rows);
        let all = core::iter::once(start)
            .chain(rows)
            .chain(core::iter::once(end));
        turn.splice(at..at, all);
        Ok((media, at + 1, size))
    }

    /// The prompt of the model's own template for speech.
    fn speech_prompt(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        let mut out = Vec::new();
        let special = |out: &mut Vec<u32>, name| {
            out.push(self.tokenizer.token_id(name)?);
            Some(())
        };
        let words = |out: &mut Vec<u32>, text: &str| {
            let mut ids = Vec::new();
            self.tokenizer
                .encode(text, false, text.len() + 16, &mut ids)
                .map(|()| out.extend(ids))
                .ok()
        };
        let mut all = || {
            special(&mut out, "<|startoftext|>")?;
            special(&mut out, "<|im_start|>")?;
            words(
                &mut out,
                "system\nPerform TTS in American English using a female voice.",
            )?;
            special(&mut out, "<|im_end|>")?;
            words(&mut out, "\n")?;
            special(&mut out, "<|im_start|>")?;
            words(&mut out, &alloc::format!("user\n{text}"))?;
            special(&mut out, "<|im_end|>")?;
            words(&mut out, "\n")?;
            special(&mut out, "<|im_start|>")?;
            words(&mut out, "assistant\n")?;
            special(&mut out, "<think>")?;
            special(&mut out, "</think>")?;
            special(&mut out, "<|audio_start|>")
        };
        all().ok_or(EngineError::StartFailed("this model cannot speak"))?;
        Ok(out)
    }

    /// One step of a sentence: its prompt, 80 ms of codes, or all of the
    /// sound, which is given when it is over.
    fn say(
        &mut self,
        speech: &mut Speech,
        hook: &mut StopHook<'_>,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let file = self.media_file.as_deref();
        let file = file.ok_or(EngineError::StartFailed("no encoder is loaded"))?;
        let backend = self.active_backend();
        let s = &mut speech.session;
        if !speech.begun {
            s.prefill(&speech.prompt, backend, &self.pool, hook)
                .map_err(map_inference_error)?;
            speech.begun = true;
            return Ok(None);
        }
        let voice = encoder(file, SpeechDecoder::load, SpeechDecoder::adopt_q4_0x4)?;
        let counters = OpCounters::new();
        let exec: CpuExecutor<'_, dyn Backend + '_> = CpuExecutor::new(backend, &counters);
        let choice = Choice {
            seed: Some(speech.seed),
            ..voice.choice()
        };
        let next = match speech.frames.len() < MAX_FRAMES {
            true => voice
                .frame(&exec, &self.pool, s.hidden(), &speech.frames, choice)
                .map_err(map_inference_error)?,
            false => None,
        };
        if let Some(frame) = next {
            let at = speech.prompt.len() + speech.frames.len();
            voice
                .feedback(&frame)
                .and_then(|row| s.set_media(at, row))
                .and_then(|()| s.decode(0, backend, &self.pool, hook))
                .map_err(map_inference_error)?;
            speech.frames.push(frame);
            return Ok(None);
        }
        if speech.frames.is_empty() {
            return Err(EngineError::StartFailed(SAID_NOTHING));
        }
        let sound = voice
            .sound(&exec, &self.pool, &speech.frames, &mut |step, _| {
                hook.between_layers(step)
            })
            .map_err(map_inference_error)?;
        Ok(Some(sound))
    }

    /// Whether steps are saying a reply with nothing else going on.
    fn talking(&self) -> bool {
        self.talk.as_ref().is_some_and(|t| t.alone && t.work())
    }

    /// The voice is there to be used.
    fn may_speak(&self) -> Result<(), EngineError> {
        if self.media_file.is_none() || !self.model.is_lfm3() {
            return Err(EngineError::StartFailed("no encoder is loaded"));
        }
        Ok(())
    }

    fn sentence(&mut self, text: &str) -> Result<Box<Speech>, EngineError> {
        let prompt = self.speech_prompt(text)?;
        if prompt.len() > SPEECH_TOKENS {
            return Err(EngineError::StartFailed("the text is too long to say"));
        }
        let options = SessionOptions {
            context_len: prompt.len() + MAX_FRAMES + 1,
            max_bytes: self.max_bytes,
            kv_type: self.kv_type,
        };
        let mut session = Session::new(self.model, options).map_err(map_inference_error)?;
        session.set_hidden_only(true);
        Ok(Box::new(Speech {
            session,
            prompt,
            begun: false,
            frames: Vec::new(),
            seed: self.clock.now_ns(),
        }))
    }

    /// One step of the sentences waiting.
    fn talk_step(&mut self, talk: &mut Talk, hook: &mut StopHook<'_>) -> Result<(), EngineError> {
        let mut speech = match talk.saying.take() {
            Some(speech) => speech,
            None => {
                let Some(text) = talk.queue.pop_front() else {
                    return Ok(());
                };
                let text = sayable(&text);
                if text.is_empty() {
                    return Ok(());
                }
                self.sentence(&text)?
            }
        };
        match self.say(&mut speech, hook) {
            Ok(Some(sound)) => talk.append(&sound),
            Ok(None) => {
                talk.saying = Some(speech);
                Ok(())
            }
            // A sentence the model says nothing for is passed over.
            Err(EngineError::StartFailed(SAID_NOTHING)) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// One step of the reply.
    fn write_step(&mut self, hook: &mut StopHook<'_>) -> EngineStep {
        match self.state {
            CoreState::Idle => EngineStep::Idle,
            CoreState::Prefilling if self.picture.is_some() => self.look(hook),
            CoreState::Prefilling => {
                let backend = self.active_backend();
                let chunk = self.prefill_chunk();
                let before = self.clock.now_ns();
                let result = self
                    .conv
                    .prefill_step_with_pool_hook(chunk, backend, &self.pool, hook);
                let after = self.clock.now_ns();
                let spent = after.saturating_sub(before);
                self.timing.record_prefill(spent);
                if let Ok(tokens @ PREFILL_MIN_TOKENS..) = result {
                    self.prompt_cost = Some((spent / tokens as u64, self.clock_mhz));
                }
                match result {
                    Ok(_) => {
                        if self.conv.has_pending_prefill() {
                            EngineStep::Progress
                        } else {
                            self.timing.finish_prefill();
                            self.state = CoreState::Decoding;
                            hook.decoding = true;
                            self.step_decoding(hook)
                        }
                    }
                    Err(InferenceError::Cancelled) if hook.abort => self.interrupt(),
                    Err(err) => self.failed(err),
                }
            }
            CoreState::Decoding => {
                if self.turn_generated >= self.reply_limit() {
                    return self.finish_current_turn(FinishReason::Length);
                }
                self.step_decoding(hook)
            }
        }
    }

    /// The step in which the waiting picture or sound is encoded.
    fn look(&mut self, hook: &mut StopHook<'_>) -> EngineStep {
        let (Some((media, at, size)), Some(file)) = (self.picture.take(), &self.media_file) else {
            self.abort_turn();
            return EngineStep::Error(EngineError::StartFailed("no encoder is loaded"));
        };
        let counters = OpCounters::new();
        let backend = self.backend_impls[self.config.backend];
        let exec: CpuExecutor<'_, dyn Backend + '_> = CpuExecutor::new(backend, &counters);
        let before = self.clock.now_ns();
        let mut go_on = |step, _| hook.between_layers(step);
        let rows = match media {
            Media::Picture(p) => encoder(&**file, ImageEncoder::load, ImageEncoder::adopt_q4_0x4)
                .and_then(|e| {
                    let from = (p.width, p.height);
                    e.encode(&exec, &self.pool, &p.rgb, from, size, &mut go_on)
                        .map_err(map_inference_error)
                }),
            Media::Sound(s) => encoder(&**file, AudioEncoder::load, AudioEncoder::adopt_q4_0x4)
                .and_then(|e| {
                    let mut samples = Vec::new();
                    samples
                        .try_reserve_exact(s.len())
                        .map_err(|_| EngineError::StartFailed("no memory for the sound"))?;
                    samples.extend(s.iter().map(|v| f32::from(*v) / 32768.0));
                    e.encode(&exec, &self.pool, &samples, &mut go_on)
                        .map_err(map_inference_error)
                }),
        };
        let set = rows.and_then(|rows| self.conv.set_media(at, rows).map_err(map_inference_error));
        self.picture_ns = self.clock.now_ns().saturating_sub(before);
        match set {
            Ok(()) => EngineStep::Progress,
            Err(EngineError::Cancelled) if hook.abort => self.interrupt(),
            Err(error) => {
                self.abort_turn();
                EngineStep::Error(error)
            }
        }
    }

    fn begin(&mut self, prompt: &str, media: Option<Media>) -> Result<(), EngineError> {
        let next = core::mem::take(&mut self.next);
        let thinking = self.thinking && next.constraint.is_none();
        if !matches!(self.state, CoreState::Idle) || self.talking() {
            return Err(EngineError::Busy);
        }
        if prompt.is_empty() {
            return Err(EngineError::EmptyInput);
        }
        let first_turn = self.history.is_empty() && self.unapplied.is_empty();
        let mut user_tokens = if self.qwen35 {
            chat::qwen35_turn_tokens(&self.tokenizer, prompt, thinking)
        } else {
            chat::user_turn_tokens(self.template, &self.tokenizer, prompt, first_turn)
        };
        if user_tokens.is_empty() {
            return Err(EngineError::EmptyInput);
        }
        if self.has_picture(&self.unapplied) {
            return Err(EngineError::StartFailed(
                "its picture or sound is no longer there; start a new chat",
            ));
        }
        if media.is_some() {
            // Encoding needs the memory.
            self.parked.clear();
        }
        let picture = match media {
            Some(media) => Some(self.place(media, &mut user_tokens)?),
            None => None,
        };
        self.queue_turn(user_tokens, prompt, picture, thinking, next)
    }

    /// Whether nothing of a conversation is in the engine.
    fn empty(&self) -> bool {
        self.history.is_empty()
            && self.unapplied.is_empty()
            && self.conv.template_history().is_empty()
    }

    /// The tokens the next turn starts from: the history that is in the model
    /// state or replayed into it, and the end of a stopped reply.
    fn next_base(&self) -> (usize, usize) {
        let template = self.qwen35
            && self.conv.thinking_history() == ThinkingHistory::TemplateCompatible
            && self.conv.template_history_complete()
            && !self.conv.template_history().is_empty();
        // A template replay already contains a stopped turn.
        if template {
            (self.conv.template_history().len(), 0)
        } else {
            (self.history.len(), self.unapplied.len())
        }
    }

    /// A turn whose text is data and forms no special token. `wrap` goes
    /// around the text.
    fn plain_turn(
        &mut self,
        role: &str,
        wrap: Option<(&str, &str)>,
        text: &str,
    ) -> Result<(), EngineError> {
        let next = core::mem::take(&mut self.next);
        if !matches!(self.state, CoreState::Idle) || self.talking() {
            return Err(EngineError::Busy);
        }
        let refused = EngineError::StartFailed(NO_SUCH_TURN);
        let lfm3 = self.template == ChatTemplate::Lfm3;
        if !self.qwen35 && !lfm3 && self.template != ChatTemplate::ChatMl {
            return Err(refused);
        }
        let id = |name| self.tokenizer.token_id(name).ok_or(refused);
        let (start, end) = (id("<|im_start|>")?, id("<|im_end|>")?);
        let wrap = match wrap {
            Some((open, close)) => Some((id(open)?, id(close)?)),
            None => None,
        };
        if self.has_picture(&self.unapplied) {
            return Err(EngineError::StartFailed(
                "its picture or sound is no longer there; start a new chat",
            ));
        }
        let thinking = self.thinking && next.constraint.is_none();
        let limit = self.context_limit();
        let failed = |error| match error {
            tokenizer::TokenizerError::TooManyTokens => EngineError::ContextExhausted,
            _ => EngineError::StartFailed("tokenization failed"),
        };
        // Qwen's template trims every message.
        let text = if self.qwen35 { text.trim() } else { text };
        if text.len() > limit.saturating_mul(64) {
            return Err(EngineError::ContextExhausted);
        }
        let mut body = String::new();
        body.try_reserve(text.len().saturating_add(2))
            .map_err(|_| EngineError::StartFailed("allocation failed"))?;
        if wrap.is_some() {
            body.push('\n');
        }
        body.push_str(text);
        if wrap.is_some() {
            body.push('\n');
        }

        let mut tokens = Vec::new();
        let first_turn = self.history.is_empty() && self.unapplied.is_empty();
        if first_turn && (self.tokenizer.add_bos || lfm3) && !self.qwen35 {
            tokens.extend(self.tokenizer.bos);
        }
        let tok = &self.tokenizer;
        let template =
            |text: &str, out: &mut Vec<u32>| tok.encode(text, false, limit, out).map_err(failed);
        tokens.push(start);
        template(role, &mut tokens)?;
        tokens.extend(wrap.map(|w| w.0));
        tok.encode_plain(&body, limit, &mut tokens)
            .map_err(failed)?;
        tokens.extend(wrap.map(|w| w.1));
        tokens.push(end);
        template("\n", &mut tokens)?;
        tokens.push(start);
        template("assistant\n", &mut tokens)?;
        if lfm3 {
            template("<think></think>", &mut tokens)?;
        } else if self.qwen35 && thinking {
            template("<think>\n", &mut tokens)?;
        } else if self.qwen35 {
            template("<think>\n\n</think>\n\n", &mut tokens)?;
        }
        // The turn has no rendering a replay could read again.
        if self.qwen35 {
            self.conv.mark_template_history_incomplete();
        }
        self.queue_turn(tokens, "", None, thinking, next)
    }

    /// Queues the tokens of a turn whose user text is `prompt`.
    fn queue_turn(
        &mut self,
        user_tokens: Vec<u32>,
        prompt: &str,
        picture: Option<(Media, usize, vision::Size)>,
        thinking: bool,
        next: NextTurn,
    ) -> Result<(), EngineError> {
        if self.lost {
            return Err(EngineError::StartFailed(LOST));
        }
        // Nothing of an old reply is left to be heard.
        self.talk = None;
        let (base, again) = self.next_base();
        if base.saturating_add(again).saturating_add(user_tokens.len()) > self.context_limit() {
            return Err(EngineError::ContextExhausted);
        }
        let mut queued = Vec::new();
        if again > 0 {
            queued.extend_from_slice(&self.unapplied);
        }
        queued.extend_from_slice(&user_tokens);
        self.conv
            .begin_user_turn(&queued)
            .map_err(map_inference_error)?;
        self.conv.set_constraint(next.constraint);
        self.turn_reply_limit = next.reply_limit;
        // A stopped turn's rows would be taken for this one's tokens.
        self.conv.clear_media();
        if self.conv.last_replay_tokens() > 0 {
            // The model state restarted from the template-rendered history:
            // mirror it so a reconfigure replays the same tokens.
            self.unapplied.clear();
            self.history.clear();
            self.history.extend_from_slice(self.conv.template_history());
        }
        self.last_cancel = None;
        self.finish = None;
        self.clear_turn_state();
        self.picture = picture.map(|(p, at, size)| (p, again + at, size));
        self.turn_prompt.push_str(prompt);
        self.turn_tokens.extend_from_slice(&queued);
        self.turn_thinking = self.qwen35 && thinking;
        self.think_split = chat::ThinkSplit::new(&self.tokenizer, self.turn_thinking);
        self.generated_tokens = 0;
        self.timing.reset();
        self.timing.begin(&self.clock);
        self.timing.set_prompt_tokens(queued.len());
        *self.conv.sampler_mut() = Sampler::new(self.config.sampler, self.model.config.vocab_size);
        self.prompt_len = self.conv.pending_prefill_len();
        self.state = CoreState::Prefilling;
        Ok(())
    }

    /// Whether a conversation of another program can begin with `text`.
    fn may_begin(&self, text: &str) -> Result<(), EngineError> {
        if !matches!(self.state, CoreState::Idle) || self.talking() || !self.empty() {
            return Err(EngineError::Busy);
        }
        if text.is_empty() {
            return Err(EngineError::EmptyInput);
        }
        Ok(())
    }
}

#[cfg(test)]
fn encode_prompt_tokens(
    tokenizer: &Tokenizer,
    prompt: &str,
    max_tokens: usize,
) -> Result<Vec<u32>, EngineError> {
    let mut tokens = Vec::new();
    tokenizer
        .encode(prompt, tokenizer.add_bos, max_tokens, &mut tokens)
        .map_err(|err| match err {
            TokenizerError::TooManyTokens => EngineError::ContextExhausted,
            other => map_tokenizer_error(other),
        })?;
    Ok(tokens)
}

impl<C: Clock> Engine for CoreEngine<C> {
    fn chat_tokens(&self) -> Option<ChatTokens> {
        let mut generated = self.history.clone();
        generated.extend_from_slice(&self.unapplied);
        let template = if self.conv.template_history_complete() {
            self.conv.template_history().to_vec()
        } else {
            Vec::new()
        };
        if generated.is_empty() {
            // A replay was stopped before its end: it starts again from these.
            generated.extend_from_slice(&template);
        }
        Some(ChatTokens {
            generated,
            template,
        })
    }

    fn check_chat(&self, tokens: &ChatTokens) -> Result<(), EngineError> {
        let vocab = self.model.config.vocab_size;
        let mut all = tokens.generated.iter().chain(&tokens.template);
        if all.any(|&id| id as usize >= vocab) || (!self.qwen35 && !tokens.template.is_empty()) {
            return Err(EngineError::StartFailed("the chat is from another model"));
        }
        if self.has_picture(&tokens.generated) {
            return Err(EngineError::StartFailed(
                "its picture or sound was not kept",
            ));
        }
        let replayed = if !tokens.template.is_empty()
            && self.conv.thinking_history() == ThinkingHistory::TemplateCompatible
        {
            &tokens.template
        } else {
            &tokens.generated
        };
        if replayed.len() >= self.context_limit() {
            return Err(EngineError::ContextExhausted);
        }
        Ok(())
    }

    fn restore_chat(&mut self, tokens: &ChatTokens) -> Result<(), EngineError> {
        if !matches!(self.state, CoreState::Idle) {
            return Err(EngineError::Busy);
        }
        self.check_chat(tokens)?;
        self.reset();
        if !tokens.template.is_empty() {
            self.conv
                .record_template_turn(&tokens.template)
                .map_err(map_inference_error)?;
        } else if self.qwen35 && !tokens.generated.is_empty() {
            self.conv.mark_template_history_incomplete();
        }
        let held = self.unpark(&tokens.generated);
        self.history.extend_from_slice(&tokens.generated[..held]);
        self.unapplied.extend_from_slice(&tokens.generated[held..]);
        Ok(())
    }

    fn max_workers(&self) -> Option<usize> {
        Some(self.base_pool.workers().max(1))
    }

    fn park_chat(&mut self) {
        // The template policy reads its own rendering of the chat again.
        let retained = self.conv.thinking_history() == ThinkingHistory::RetainGenerated;
        if !matches!(self.state, CoreState::Idle)
            || !retained
            || self.history.is_empty()
            || self.history.len() != self.conv.position()
            || self.has_picture(&self.history)
        {
            return;
        }
        // An older state of the same chat is of no more use.
        self.parked.retain(|p| !self.history.starts_with(&p.tokens));
        let need = self.conv.session().parked_bytes();
        let kept = |parked: &[ParkedChat]| parked.iter().map(|p| p.state.bytes()).sum::<u64>();
        if need > PARKED_BYTES {
            return;
        }
        while self.parked.len() >= PARKED_CHATS || kept(&self.parked) + need > PARKED_BYTES {
            self.parked.remove(0);
        }
        let room = self.largest_free_block_fn.map(|free| free());
        if room.is_some_and(|room| room / PARKED_ROOM < need) {
            return;
        }
        let mut tokens = Vec::new();
        if tokens.try_reserve_exact(self.history.len()).is_err()
            || self.parked.try_reserve(1).is_err()
        {
            return;
        }
        tokens.extend_from_slice(&self.history);
        if let Some(state) = self.conv.park() {
            self.parked.push(ParkedChat { tokens, state });
        }
    }

    fn forget_chats(&mut self) {
        self.parked.clear();
    }

    fn sees(&self) -> Option<bool> {
        self.model.is_lfm3().then_some(self.media_file.is_some())
    }

    fn picture_ns(&self) -> Option<u64> {
        (self.picture_ns != 0).then_some(self.picture_ns)
    }

    fn speak(&mut self, text: &str) -> Result<(), EngineError> {
        if !matches!(self.state, CoreState::Idle) || self.talking() {
            return Err(EngineError::Busy);
        }
        self.may_speak()?;
        let mut talk = Box::new(Talk::new());
        talk.alone = true;
        talk.hear(Some(&sayable(text)));
        talk.hear(None);
        if !talk.work() {
            return Err(EngineError::EmptyInput);
        }
        self.parked.clear();
        self.interrupted = false;
        self.talks = self.talks.wrapping_add(1).max(1);
        self.talk = Some(talk);
        Ok(())
    }

    fn speak_along(&mut self, so_far: &str) -> Result<(), EngineError> {
        if matches!(self.state, CoreState::Idle) {
            return Err(EngineError::StartFailed("no reply is being written"));
        }
        if self.talk.as_ref().is_some_and(|t| t.writing) {
            return Ok(());
        }
        self.may_speak()?;
        let mut talk = Box::new(Talk::new());
        talk.writing = true;
        talk.hear(Some(so_far));
        self.parked.clear();
        self.talks = self.talks.wrapping_add(1).max(1);
        self.talk = Some(talk);
        Ok(())
    }

    fn speak_resume(&mut self) -> bool {
        let idle = matches!(self.state, CoreState::Idle);
        match &mut self.talk {
            Some(talk) if idle && !talk.alone && !talk.writing && talk.work() => {
                talk.alone = true;
                true
            }
            _ => false,
        }
    }

    fn spoken(&self) -> Option<Spoken<'_>> {
        self.talk.as_ref().map(|t| Spoken {
            id: self.talks,
            wav: &t.wav,
            more: t.writing || t.work(),
            cut: t.cut,
        })
    }

    fn forget_speech(&mut self) {
        self.talk = None;
    }

    fn take_spoken(&mut self) -> Option<Vec<u8>> {
        let done = self.talk.as_ref().is_some_and(|t| !t.writing && !t.work());
        done.then(|| self.talk.take())
            .flatten()
            .map(|t| t.wav)
            .filter(|w| !w.is_empty())
    }

    fn give_media_file(&mut self, file: Box<dyn MediaFile>) -> Result<(), EngineError> {
        let image = encoder(&*file, ImageEncoder::load, ImageEncoder::adopt_q4_0x4)?.out_dim();
        let audio = encoder(&*file, AudioEncoder::load, AudioEncoder::adopt_q4_0x4)?.out_dim();
        let voice = encoder(&*file, SpeechDecoder::load, SpeechDecoder::adopt_q4_0x4)?.dim();
        let dim = self.model.config.dim;
        if !self.model.is_lfm3() || [image, audio, voice] != [dim; 3] {
            return Err(EngineError::StartFailed(
                "the encoders are of another model",
            ));
        }
        self.media_file = Some(file);
        Ok(())
    }

    fn start_with(&mut self, media: Media, prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        self.begin(prompt, Some(media))
    }

    fn start(&mut self, prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        self.begin(prompt, None)
    }

    fn start_messages(
        &mut self,
        system: Option<&str>,
        history: &[(&str, &str)],
        last: &str,
        _now_ns: u64,
    ) -> Result<(), EngineError> {
        let next = core::mem::take(&mut self.next);
        let thinking = self.thinking && next.constraint.is_none();
        self.may_begin(last)?;
        let refused = EngineError::StartFailed(NO_SUCH_TURN);
        if system.is_some() && !self.system_turn {
            return Err(refused);
        }
        let system = system.or(self.default_system);
        let tokens = if self.qwen35 {
            // A raw rendering has no copy to be replayed from.
            if system.is_some() || !history.is_empty() {
                self.conv.mark_template_history_incomplete();
            }
            chat::qwen35_transcript_tokens(&self.tokenizer, system, history, last, thinking)
        } else {
            chat::transcript_tokens(self.template, &self.tokenizer, system, history, last)
                .ok_or(refused)?
        };
        self.queue_turn(tokens, last, None, thinking, next)
    }

    fn start_raw(&mut self, prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        let next = core::mem::take(&mut self.next);
        self.may_begin(prompt)?;
        let tokens = chat::user_turn_tokens(ChatTemplate::Raw, &self.tokenizer, prompt, true);
        if tokens.is_empty() {
            return Err(EngineError::EmptyInput);
        }
        if self.qwen35 {
            self.conv.mark_template_history_incomplete();
        }
        // No thinking turn, whatever was set for the chat.
        self.queue_turn(tokens, prompt, None, false, next)
    }

    fn constrain(&mut self, constraint: Option<Box<dyn ByteConstraint>>) -> bool {
        self.next.constraint = constraint;
        true
    }

    fn limit_reply(&mut self, tokens: Option<usize>) {
        self.next.reply_limit = tokens;
    }

    fn context_room(&self) -> Option<usize> {
        let used = if matches!(self.state, CoreState::Idle) {
            let (base, again) = self.next_base();
            base.saturating_add(again)
        } else {
            self.conv
                .position()
                .saturating_add(self.conv.pending_prefill_len())
        };
        Some(self.context_limit().saturating_sub(used))
    }

    fn start_tool_result(&mut self, result: &str, _now_ns: u64) -> Result<(), EngineError> {
        // Qwen's template speaks a result as the user, LFM3's as the tool.
        let role = if self.qwen35 {
            "user\n"
        } else if self.template == ChatTemplate::Lfm3 {
            "tool\n"
        } else {
            self.next = NextTurn::default();
            return Err(EngineError::StartFailed(NO_SUCH_TURN));
        };
        self.plain_turn(role, Some(("<tool_response>", "</tool_response>")), result)
    }

    fn start_plain(&mut self, message: &str, _now_ns: u64) -> Result<(), EngineError> {
        if message.is_empty() {
            self.next = NextTurn::default();
            return Err(EngineError::EmptyInput);
        }
        self.plain_turn("user\n", None, message)
    }

    fn prompt_tokens(&self) -> Option<usize> {
        Some(self.timing.prompt_tokens).filter(|&n| n > 0)
    }

    fn finish_reason(&self) -> Option<FinishReason> {
        self.finish
    }

    fn step(&mut self, now_ns: u64) -> EngineStep {
        self.step_interruptible(now_ns, &mut || false)
    }

    fn step_interruptible(&mut self, now_ns: u64, stop: &mut dyn FnMut() -> bool) -> EngineStep {
        // Asked no more once it has said so.
        let mut stopped = false;
        self.step_signalled(now_ns, &mut || {
            stopped = stopped || stop();
            if stopped {
                StepSignal::Stop
            } else {
                StepSignal::Go
            }
        })
    }

    fn set_clock_mhz(&mut self, mhz: u32) {
        self.clock_mhz = mhz;
    }

    fn prompt_progress(&self) -> Option<(usize, usize)> {
        let total = self.prompt_len;
        let chunk = self.prefill_chunk();
        (matches!(self.state, CoreState::Prefilling)
            && (total > chunk.min(PREFILL_CHUNK_TOKENS) || chunk < PREFILL_CHUNK_TOKENS))
            .then(|| (total - self.conv.pending_prefill_len().min(total), total))
    }

    fn step_signalled(
        &mut self,
        _now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> EngineStep {
        if core::mem::take(&mut self.interrupted) {
            return EngineStep::Error(EngineError::Cancelled);
        }
        let mut hook = StopHook {
            signal,
            decoding: matches!(self.state, CoreState::Decoding),
            stop: false,
            abort: false,
        };
        // A sentence that is complete is said before more is written.
        let idle = matches!(self.state, CoreState::Idle);
        if let Some(mut talk) = self.talk.take_if(|t| t.work() && (t.alone || !idle)) {
            let result = self.talk_step(&mut talk, &mut hook);
            if hook.stop || hook.abort {
                if !idle {
                    self.cancel();
                }
                return EngineStep::Error(EngineError::Cancelled);
            }
            let failed = result.is_err();
            if failed {
                talk.give_up();
            }
            let over = talk.alone && !talk.work();
            self.talk = Some(talk);
            return match result {
                // A reply being written goes on without its sound.
                Err(error) if over => EngineStep::Error(error),
                _ if over => EngineStep::Done,
                _ => EngineStep::Progress,
            };
        }
        let step = self.write_step(&mut hook);
        if let Some(talk) = self.talk.as_mut().filter(|t| t.writing) {
            match &step {
                EngineStep::Token(text) => talk.hear(Some(text)),
                EngineStep::Done => talk.hear(None),
                EngineStep::Error(_) => self.talk = None,
                EngineStep::Progress | EngineStep::Idle => {}
            }
        }
        step
    }

    fn cancel(&mut self) {
        self.interrupted = false;
        self.talk = None;
        if matches!(self.state, CoreState::Decoding)
            && self.token_ns > SLOW_TOKEN_NS
            && self.close_reply(true)
        {
            return;
        }
        if !matches!(self.state, CoreState::Idle) {
            let tail = self.prepare_commit();
            let outcome = self.conv.cancel();
            match outcome {
                CancelOutcome::RolledBack => {
                    self.sync_dropped_history();
                    self.clear_turn_state();
                }
                CancelOutcome::CommittedPartial { .. } => {
                    self.commit_history(&tail);
                    self.record_template_turn();
                    // Committed partial cancel is a Recovered outcome; keep
                    // the one-shot recovery state consumed.
                    self.sync_dropped_history();
                    self.clear_turn_state();
                }
            }
            self.state = CoreState::Idle;
            self.last_cancel = Some(outcome);
        }
    }

    fn reset(&mut self) {
        self.talk = None;
        self.next = NextTurn::default();
        self.turn_reply_limit = None;
        if self.lost {
            // Nothing is left to keep, so the plain cache will do.
            self.history.clear();
            self.context = None;
            let conv = self
                .open_session(None)
                .and_then(|(session, fit)| Ok((self.adopt(session, &[], true)?, fit)));
            if let Ok((conv, fit)) = conv {
                self.conv = conv;
                self.context_fit = fit;
                self.lost = false;
            }
        }
        self.conv.reset();
        self.history.clear();
        self.unapplied.clear();
        self.interrupted = false;
        self.clear_turn_state();
        self.state = CoreState::Idle;
        self.generated_tokens = 0;
        self.last_cancel = None;
        self.finish = None;
        self.timing.reset();
    }

    fn last_cancel_outcome(&self) -> Option<CancelOutcome> {
        self.last_cancel
    }

    fn stats(&self) -> EngineStats {
        let mem = self.conv.session().memory();
        let parked = self.parked.iter().map(|p| p.state.bytes()).sum::<u64>();
        let engine_memory = mem
            .kv_cache_bytes
            .checked_add(mem.scratch_bytes)
            .and_then(|sum| sum.checked_add(parked));
        EngineStats {
            ttft_ms: self.timing.ttft_ms,
            prefill_tok_s: self.timing.prefill_tok_s,
            decode_tok_s: self.timing.decode_tok_s,
            context_used: self.conv.position(),
            context_limit: self.context_limit(),
            engine_memory_bytes: engine_memory,
            kv_cache_bytes: Some(mem.kv_cache_bytes),
            scratch_bytes: Some(mem.scratch_bytes),
            weight_bytes: Some(self.weight_bytes),
            generated_tokens: self.generated_tokens,
        }
    }

    fn lend_memory(&mut self, lend: bool) {
        if lend {
            self.parked.clear();
            self.lent |= self.history.is_empty() && self.conv.release_empty_checkpoint();
        } else if core::mem::take(&mut self.lent) && !self.conv.has_checkpoint() {
            // Without it a cancelled turn costs the chat its earlier turns.
            let _ = self.conv.enable_checkpoint(None, None);
        }
    }

    fn set_sampler(&mut self, config: &SamplerConfig) {
        self.set_sampler_config(*config);
    }

    fn backends(&self) -> &[&'static str] {
        &self.backend_names
    }

    fn config(&self) -> Option<EngineConfig> {
        Some(self.config)
    }

    fn active_backend_name(&self) -> Option<&'static str> {
        Some(self.active_backend().name())
    }

    fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        if !matches!(self.state, CoreState::Idle) {
            return Err(ReconfigError::Busy);
        }
        self.validate_config(next)?;
        if self.context.is_some() && next.context_len != self.config.context_len {
            return Err(ReconfigError::Invalid(
                "the context length is set on the Context screen",
            ));
        }
        if self.context.is_none() && next.context_len < self.history.len() {
            return Err(ReconfigError::WouldDiscardHistory);
        }
        let needs_rebuild = next.context_len != self.config.context_len
            || next.workers != self.config.workers
            || next.backend != self.config.backend;
        if !needs_rebuild {
            self.config = *next;
            return Ok(ReconfigOutcome::Applied);
        }
        if self.context.is_some() {
            return self.reconfigure_context(next);
        }
        // The new session needs the memory.
        self.parked.clear();
        // The chat is run again below, and its picture is gone.
        if self.has_picture(&self.history) {
            return Err(ReconfigError::Invalid(
                "this chat has a picture or sound; start a new chat first",
            ));
        }
        let new_backend = self.backend_impls[next.backend];
        let new_pool = LimitedPool::new(self.base_pool, next.workers);
        let opts = SessionOptions {
            kv_type: self.kv_type,
            context_len: next.context_len,
            max_bytes: self.max_bytes,
        };
        // Contract-8 gate for the replacement session (allocated while the
        // old one is still live): plan then admit every buffer before
        // Session::new allocates state.
        let admitted = self.admitted_session(opts);
        // Refused beside the old session, not for being over the budget.
        if self.last_admission_refusal.is_some()
            && next.context_len != self.config.context_len
            && next.backend == self.config.backend
        {
            if !self.history.is_empty() || !self.conv.template_history().is_empty() {
                return Err(ReconfigError::NeedsEmptyChat);
            }
            return self.resize_empty(next);
        }
        let mut new_session = admitted?;
        if !self.history.is_empty() {
            new_session
                .prefill(&self.history, new_backend, &new_pool, &mut NoHook)
                .map_err(|err| match err {
                    InferenceError::ContextExhausted => ReconfigError::WouldDiscardHistory,
                    InferenceError::OutOfMemoryBudget { .. } | InferenceError::AllocFailed => {
                        ReconfigError::OutOfMemory
                    }
                    _ => ReconfigError::Invalid("history prefill failed"),
                })?;
        }
        let mut new_conv = self.conversation_over(new_session, next);
        // Carry the template-rendered history over; re-recording marks it for
        // replay, which is always correct (at most one extra replay when the
        // state already matched it).
        if !self.conv.template_history().is_empty() {
            new_conv
                .record_template_turn(self.conv.template_history())
                .map_err(|_| ReconfigError::Invalid("history allocation failed"))?;
        }
        if !self.conv.template_history_complete() {
            new_conv.mark_template_history_incomplete();
        }
        // Commit only after everything above succeeded; the old session and
        // configuration stay untouched on any error path.
        self.pool = new_pool;
        self.conv = new_conv;
        self.config = *next;
        self.clear_turn_state();
        Ok(ReconfigOutcome::SessionRebuilt {
            history_restored: true,
        })
    }

    fn context_panel(&self) -> Option<ContextPanel> {
        if !self.context_switching {
            return None;
        }
        let session = self.conv.session();
        let metrics = session.context_metrics().unwrap_or_else(|| {
            let memory = session.memory();
            let held = u32::try_from(self.conv.position()).unwrap_or(u32::MAX);
            // The full cache reads every row it holds.
            ContextMetrics {
                logical_tokens: self.conv.position() as u64,
                native_context: u32::try_from(self.model_max_seq_len).unwrap_or(u32::MAX),
                attention_slots: held,
                exact_tokens: held,
                window_bytes: memory.kv_cache_bytes,
                scratch_bytes: memory.scratch_bytes,
                ..ContextMetrics::default()
            }
        });
        Some(ContextPanel {
            geometry: self.model.context_geometry(self.weight_bytes),
            host: self.host_facts(false),
            free_ram_measured: self.free_ram_fn.is_some(),
            native: self.native_codec(),
            config: self.active_context(),
            fit: self.context_fit,
            metrics,
            history_tokens: self.history.len() + self.unapplied.len(),
            context_limit: self.context_limit(),
            lost: self.lost,
        })
    }

    fn preview_context(
        &self,
        config: &ContextConfig,
        experimental: bool,
    ) -> Result<ContextPreview, ContextSwitchError> {
        if !self.context_switching {
            return Err(ContextSwitchError::Unsupported);
        }
        if !matches!(self.state, CoreState::Idle) || self.talking() {
            return Err(ContextSwitchError::Busy);
        }
        let geometry = self.model.context_geometry(self.weight_bytes);
        let host = self.host_facts(experimental);
        let from = self.active_context();
        let history = self.history_facts();
        let mut config = *config;
        let mut auto_reason = None;
        if config.preset == ContextPreset::Auto {
            let choice = policy::choose(
                &AutoState {
                    current: config,
                    switched_at: 0,
                },
                &AutoFacts {
                    host,
                    history,
                    hot: false,
                    session_native: self.native_codec(),
                },
                &geometry,
            );
            if !choice.changed {
                return Err(ContextSwitchError::KeepsHistory(choice.reason));
            }
            config = choice.config;
            auto_reason = Some(choice.reason);
        }
        validate(&config, &geometry, &host).map_err(ContextSwitchError::Refused)?;
        let transition = switch::plan(&from, &config, &geometry, history, &host);
        let method = if !self.lost && same_state(&from, &config) {
            SwitchMethod::Live
        } else if self.history.is_empty() {
            SwitchMethod::Restart
        } else {
            SwitchMethod::Replay
        };
        if method == SwitchMethod::Replay {
            if !history.replayable {
                return Err(ContextSwitchError::KeepsHistory(
                    "this chat has a picture or sound; start a new chat first",
                ));
            }
            // Room for at least one more token.
            if self.history.len() as u64 >= config.params.requested_tokens {
                return Err(ContextSwitchError::KeepsHistory(
                    "the chat is longer than the requested history; start a new chat or ask for more",
                ));
            }
        }
        Ok(ContextPreview {
            config,
            transition,
            method,
            auto_reason,
        })
    }

    fn set_context(
        &mut self,
        config: &ContextConfig,
        experimental: bool,
    ) -> Result<ContextSwitched, ContextSwitchError> {
        let preview = self.preview_context(config, experimental)?;
        self.context_experimental = experimental;
        if preview.method == SwitchMethod::Live {
            self.context = self.stored_context(preview.config);
            return Ok(ContextSwitched {
                method: SwitchMethod::Live,
                replayed: 0,
                released_first: false,
            });
        }
        self.run_context_switch(preview.config, preview.method)
    }

    fn chat_template(&self) -> &'static str {
        self.template.name()
    }

    fn supports_thinking(&self) -> bool {
        self.qwen35
    }

    fn take_history_reset(&mut self) -> bool {
        core::mem::take(&mut self.history_reset)
    }

    fn turn_limit(&self) -> Option<usize> {
        Some(self.reply_limit())
    }

    fn set_thinking(&mut self, on: bool) {
        self.thinking = self.qwen35 && on;
    }

    fn set_thinking_history(&mut self, policy: ThinkingHistory) {
        if self.qwen35 {
            self.conv.set_thinking_history(policy);
        }
    }

    fn last_replay_tokens(&self) -> usize {
        self.conv.last_replay_tokens()
    }

    #[cfg(feature = "tune")]
    fn tune_shape(&self) -> Option<TuneShape> {
        Some(TuneShape {
            pool_workers: self.base_pool.workers().max(1),
            workers: self.config.workers,
            layers: self.model.config.n_layers,
            hidden: self.model.config.hidden_dim,
            vocab: self.model.config.vocab_size,
            weight_bytes: self.weight_bytes,
        })
    }

    #[cfg(feature = "tune")]
    fn tune_tokens(&self, text: &str, max: usize) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        let tokenizer = &self.tokenizer;
        tokenizer
            .encode(text, tokenizer.add_bos, max, &mut out)
            .ok()?;
        Some(out)
    }

    #[cfg(feature = "tune")]
    fn tune_open(&mut self, context: usize) -> bool {
        if !matches!(self.state, CoreState::Idle) || self.talk.is_some() {
            return false;
        }
        if let Some(session) = &mut self.tune_session {
            session.reset();
            return true;
        }
        let opts = SessionOptions {
            kv_type: self.kv_type,
            context_len: context.min(self.model_max_seq_len),
            max_bytes: self.max_bytes,
        };
        let free = match self.largest_free_block_fn {
            Some(provider) => Some(provider()),
            None => self.largest_free_block,
        };
        let batch = DEFAULT_PREFILL_BATCH;
        let fits = Session::plan_with_prefill_batch(self.model, &opts, batch).is_ok_and(|plan| {
            inference_core::memory::admit_session_plan(&plan, Some(opts.max_bytes), free).is_ok()
        });
        if fits {
            self.tune_session = Session::new_with_prefill_batch(self.model, opts, batch).ok();
        }
        self.tune_session.is_some()
    }

    #[cfg(feature = "tune")]
    fn tune_feed(&mut self, token: u32, workers: usize) -> Option<u32> {
        if !matches!(self.state, CoreState::Idle) {
            return None;
        }
        let backend = self.active_backend();
        let pool = LimitedPool::new(self.base_pool, workers);
        let session = self.tune_session.as_mut()?;
        session.decode(token, backend, &pool, &mut NoHook).ok()?;
        let mut best: Option<(u32, f32)> = None;
        for (id, &logit) in (0u32..).zip(session.logits()) {
            if best.is_none_or(|(_, top)| logit > top) {
                best = Some((id, logit));
            }
        }
        best.map(|(id, _)| id)
    }

    #[cfg(feature = "tune")]
    fn tune_close(&mut self) {
        self.tune_session = None;
    }

    #[cfg(feature = "tune")]
    fn tune_apply(&mut self, workers: Option<usize>) {
        self.tune_workers = workers;
    }

    fn metrics(&self, out: &mut telemetry::InferenceMetrics) {
        out.prefill_tok_s = self.timing.prefill_tok_s;
        out.decode_tok_s = self.timing.decode_tok_s;
        out.e2e_tok_s = None;
        out.ttft_ms = self.timing.ttft_ms;
        out.itl_p50_ms = self.timing.itl_percentile_ms(50, 100);
        out.itl_p95_ms = self.timing.itl_percentile_ms(95, 100);
        out.render_ms_per_token = None;
        out.idle_ms = None;
        out.generated_tokens = self.generated_tokens as u32;
        out.context_used = self.conv.position() as u32;
        out.context_limit = self.config.context_len as u32;
        out.active_workers = WorkerPool::workers(&self.pool) as u32;
    }
}

/// Placeholder engine used while a model slot is deliberately released before
/// loading the next model (the previous engine, session/KV and model owner
/// must be dropped first so repeated switches do not grow the heap).
#[derive(Debug, Default, Clone, Copy)]
pub struct NullEngine;

impl Engine for NullEngine {
    fn start(&mut self, _prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        Err(EngineError::LoadFailed("no model loaded"))
    }

    fn step(&mut self, _now_ns: u64) -> EngineStep {
        EngineStep::Idle
    }

    fn cancel(&mut self) {}

    fn reset(&mut self) {}

    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
}

/// Benchmark request built by the Benchmark screen from Settings.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchRequest {
    pub model_name: String,
    pub backend: String,
    pub context_len: usize,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub workers: usize,
    pub measured_runs: usize,
    pub warmup_runs: usize,
    pub stop_at_eos: bool,
    pub ui_enabled: bool,
    pub sampler: SamplerConfig,
}

/// Completed benchmark result: the schema-v1 JSON record plus a short
/// human-readable summary for display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchResult {
    pub record_json: String,
    pub summary: String,
}

/// Progress/status of a [`BenchRunner`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchStatus {
    Idle,
    Running {
        completed: usize,
        total: usize,
        phase: String,
    },
    Finished(BenchResult),
    Failed(String),
    Cancelled,
}

/// Benchmark driver used by the Benchmark screen. Agent F implements this on
/// top of `crates/benchmark`. `step` must do at most one bounded unit of work
/// per call so the UI stays responsive.
pub trait BenchRunner {
    fn start(&mut self, request: &BenchRequest) -> Result<(), String>;
    fn step(&mut self, now_ns: u64) -> BenchStatus;

    /// [`BenchRunner::step`] that calls `cancel` between model layers and
    /// gives the run up when it answers true.
    fn step_polled(&mut self, now_ns: u64, cancel: &mut dyn FnMut() -> bool) -> BenchStatus {
        let _ = cancel;
        self.step(now_ns)
    }
    fn cancel(&mut self);
}

/// Stub runner used until Agent F wires the real benchmark crate: reports
/// unavailable rather than fabricating results.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullBenchRunner;

impl BenchRunner for NullBenchRunner {
    fn start(&mut self, _request: &BenchRequest) -> Result<(), String> {
        Err(String::from("N/A (no benchmark runner configured)"))
    }

    fn step(&mut self, _now_ns: u64) -> BenchStatus {
        BenchStatus::Failed(String::from("N/A (no benchmark runner configured)"))
    }

    fn cancel(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limited_pool_runs_every_task_exactly_once() {
        use core::sync::atomic::{AtomicU32, Ordering};
        struct Seq(usize);
        impl WorkerPool for Seq {
            fn workers(&self) -> usize {
                self.0
            }
            fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
                for i in 0..n {
                    f(i);
                }
            }
        }
        let inner = Seq(8);
        for limit in 1..=8 {
            let pool = LimitedPool::new(&inner, limit);
            for n in [0usize, 1, 3, 7, 8, 13, 64] {
                let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                pool.run(n, &|i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "limit {limit} n {n}"
                );
            }
        }
    }
    use alloc::vec;
    use core::cell::Cell;
    use model_format::{Gguf, Limits};

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
        push_str(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, val);
    }
    fn kv_bool(out: &mut Vec<u8>, key: &str, val: bool) {
        push_str(out, key);
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(val as u8);
    }
    fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
        push_str(out, key);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
        push_str(out, key);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            push_str(out, v);
        }
    }
    fn kv_f32_array(out: &mut Vec<u8>, key: &str, vals: &[f32]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    fn kv_i32_array(out: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_str(out, key);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Minimal SPM tokenizer GGUF (same shape as the tokenizer crate tests):
    /// 0=<unk>, 1=<s>, 2=</s>, 3=▁, 4..8=▁hello, plus byte tokens from 14.
    fn tokenizer_gguf(add_bos: bool) -> Vec<u8> {
        let mut toks: Vec<String> = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "\u{2581}h",
            "\u{2581}he",
            "\u{2581}hel",
            "\u{2581}hell",
            "\u{2581}hello",
        ]
        .iter()
        .map(|s| String::from(*s))
        .collect();
        let mut kinds = vec![2i32, 3, 3, 1, 1, 1, 1, 1, 1];
        let mut scores = vec![0.0f32, 0.0, 0.0, -1.0, -2.0, -2.0, -2.0, -2.0, -1.5];
        for b in 0..=255u16 {
            toks.push(alloc::format!("<0x{:02X}>", b));
            kinds.push(6);
            scores.push(0.0);
        }
        let mut kv = Vec::new();
        kv_str(&mut kv, "tokenizer.ggml.model", "llama");
        kv_str_array(&mut kv, "tokenizer.ggml.tokens", &toks);
        kv_f32_array(&mut kv, "tokenizer.ggml.scores", &scores);
        kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &kinds);
        kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2);
        kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0);
        kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", add_bos);
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&8u64.to_le_bytes());
        out.extend_from_slice(&kv);
        out
    }

    fn tokenizer(add_bos: bool) -> (Vec<u8>, Tokenizer) {
        let bytes = tokenizer_gguf(add_bos);
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        drop(gguf);
        (bytes, tok)
    }

    #[test]
    fn prompt_encoding_honours_tokenizer_add_bos_setting() {
        let (_bytes, tok) = tokenizer(true);
        assert!(tok.add_bos);
        assert_eq!(encode_prompt_tokens(&tok, "hello", 64).unwrap(), vec![1, 8]);
    }

    #[test]
    fn prompt_encoding_omits_bos_when_tokenizer_disables_it() {
        let (_bytes, tok) = tokenizer(false);
        assert!(!tok.add_bos);
        assert_eq!(encode_prompt_tokens(&tok, "hello", 64).unwrap(), vec![8]);
    }

    #[test]
    fn prompt_encoding_maps_context_overflow_to_context_exhausted() {
        let (_bytes, tok) = tokenizer(true);
        assert_eq!(
            encode_prompt_tokens(&tok, "hello", 1).unwrap_err(),
            EngineError::ContextExhausted
        );
    }

    struct FakeClock {
        next_ns: Cell<u64>,
        step_ns: u64,
    }

    impl FakeClock {
        fn new(start_ns: u64, step_ns: u64) -> Self {
            Self {
                next_ns: Cell::new(start_ns),
                step_ns,
            }
        }
    }

    impl Clock for FakeClock {
        fn now_ns(&self) -> u64 {
            let value = self.next_ns.get();
            self.next_ns.set(value.saturating_add(self.step_ns));
            value
        }
    }

    #[test]
    fn timing_uses_measured_prefill_and_decode_spans_only() {
        // 1 ms per clock read. begin=1ms, prefill spans 2->3ms and 4->5ms.
        let clock = FakeClock::new(1_000_000, 1_000_000);
        let mut timing = CoreTiming::default();
        timing.begin(&clock);
        timing.set_prompt_tokens(4);
        assert_eq!(timing.ttft_ms, None);
        assert_eq!(timing.prefill_tok_s, None);
        assert_eq!(timing.decode_tok_s, None);

        for _ in 0..2 {
            let before = clock.now_ns();
            let after = clock.now_ns();
            timing.record_prefill(after - before);
        }
        // Prefill not finished yet -> still N/A.
        assert_eq!(timing.prefill_tok_s, None);
        timing.finish_prefill();
        // 4 tokens over 2 ms of Session::prefill wall time = 2000 tok/s.
        assert_eq!(timing.prefill_tok_s, Some(2000.0));
        assert_eq!(timing.ttft_ms, None);

        // First emitted token at clock read 6ms: TTFT = 6 - 1 = 5 ms.
        let emitted_at = clock.now_ns();
        timing.note_emitted_token(emitted_at);
        assert_eq!(timing.ttft_ms, Some(5.0));

        // Decode steps: each measured around the decode call.
        let before = clock.now_ns();
        let after = clock.now_ns();
        timing.record_decode(after - before);
        // Simulate idle UI ticks between decode steps: they must not count.
        for _ in 0..5 {
            let _ = clock.now_ns();
        }
        let before = clock.now_ns();
        let after = clock.now_ns();
        timing.record_decode(after - before);
        // 2 decode steps over 2 ms of decode wall time = 1000 tok/s.
        assert_eq!(timing.decode_tok_s, Some(1000.0));
    }

    #[test]
    fn timing_stays_na_without_nonzero_measured_span() {
        let clock = FakeClock::new(0, 0);
        let mut timing = CoreTiming::default();
        timing.begin(&clock);
        timing.set_prompt_tokens(8);
        let before = clock.now_ns();
        let after = clock.now_ns();
        timing.record_prefill(after - before);
        timing.finish_prefill();
        timing.note_emitted_token(clock.now_ns());
        timing.record_decode(0);
        assert_eq!(timing.prefill_tok_s, None);
        assert_eq!(timing.ttft_ms, None);
        assert_eq!(timing.decode_tok_s, None);
    }

    #[test]
    fn timing_ttft_waits_for_first_emitted_token() {
        let clock = FakeClock::new(10_000_000, 2_000_000);
        let mut timing = CoreTiming::default();
        timing.begin(&clock); // start at 10ms
                              // A non-zero prefill span does not set TTFT by itself.
        let before = clock.now_ns(); // 12ms
        let after = clock.now_ns(); // 14ms
        timing.record_prefill(after - before);
        timing.finish_prefill();
        assert_eq!(timing.ttft_ms, None);
        // First emitted token at 16ms => 6ms TTFT; later tokens do not move it.
        timing.note_emitted_token(clock.now_ns());
        assert_eq!(timing.ttft_ms, Some(6.0));
        timing.note_emitted_token(clock.now_ns());
        assert_eq!(timing.ttft_ms, Some(6.0));
    }

    // ------------------------------------ phase 20 D2 TUI recovery test

    fn qwen35_gen(seed: u64, n: usize, scale: f32, bias: f32) -> Vec<f32> {
        let mut x = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
            out.push(bias + u * scale);
        }
        out
    }

    /// Synthetic Qwen3.5 model + tokenizer GGUF for the TUI CoreEngine
    /// (ChatML specials + byte-fallback vocab, 1 DeltaNet + 1 attention
    /// layer, context 256).
    fn synthetic_qwen35_gguf() -> Vec<u8> {
        const Q_DIM: usize = 16;
        const Q_HIDDEN: usize = 24;
        const Q_LAYERS: usize = 2;
        const Q_MAX_SEQ: usize = 256;
        const Q_N_HEADS: usize = 2;
        const Q_N_KV_HEADS: usize = 1;
        const Q_HEAD_DIM: usize = 8;
        const Q_ROPE_DIMS: usize = 4;
        const Q_CONV: usize = 4;
        const Q_STATE: usize = 4;
        const Q_GROUPS: usize = 2;
        const Q_V_HEADS: usize = 2;
        const Q_INNER: usize = Q_V_HEADS * Q_STATE;

        let mut tokens: Vec<String> = [
            "<unk>",
            "<s>",
            "</s>",
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
        ]
        .iter()
        .map(|s| String::from(*s))
        .collect();
        let mut types = vec![2i32, 3, 3, 3, 3, 3, 1, 1];
        let mut scores = vec![0.0f32; 8];
        for b in 0..=255u16 {
            tokens.push(alloc::format!("<0x{b:02X}>"));
            types.push(6);
            scores.push(-1.0);
        }
        let vocab = tokens.len();

        let key_dim = Q_GROUPS * Q_STATE;
        let conv_channels = 2 * key_dim + Q_INNER;
        let qkvz_rows = conv_channels + Q_INNER;
        let attn_heads_dim = Q_N_HEADS * Q_HEAD_DIM;
        let kv_dim = Q_N_KV_HEADS * Q_HEAD_DIM;

        type Entry = (String, Vec<u64>, Vec<f32>);
        let mut entries: Vec<Entry> = Vec::new();
        let mut seed = 100u64;
        let mut mat = |entries: &mut Vec<Entry>, name: String, rows: usize, cols: usize| {
            seed += 1;
            entries.push((
                name,
                vec![cols as u64, rows as u64],
                qwen35_gen(seed, rows * cols, 0.08, 0.0),
            ));
        };
        entries.push((
            "token_embd.weight".into(),
            vec![Q_DIM as u64, vocab as u64],
            qwen35_gen(1, vocab * Q_DIM, 0.1, 0.0),
        ));
        entries.push((
            "output_norm.weight".into(),
            vec![Q_DIM as u64],
            qwen35_gen(2, Q_DIM, 0.05, 1.0),
        ));
        for i in 0..Q_LAYERS {
            entries.push((
                alloc::format!("blk.{i}.attn_norm.weight"),
                vec![Q_DIM as u64],
                vec![1.0; Q_DIM],
            ));
            entries.push((
                alloc::format!("blk.{i}.post_attention_norm.weight"),
                vec![Q_DIM as u64],
                vec![1.0; Q_DIM],
            ));
            mat(
                &mut entries,
                alloc::format!("blk.{i}.ffn_gate.weight"),
                Q_HIDDEN,
                Q_DIM,
            );
            mat(
                &mut entries,
                alloc::format!("blk.{i}.ffn_up.weight"),
                Q_HIDDEN,
                Q_DIM,
            );
            mat(
                &mut entries,
                alloc::format!("blk.{i}.ffn_down.weight"),
                Q_DIM,
                Q_HIDDEN,
            );
            if i == 0 {
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.attn_qkv_gate.weight"),
                    qkvz_rows,
                    Q_DIM,
                );
                entries.push((
                    alloc::format!("blk.{i}.ssm_conv1d.weight"),
                    vec![Q_CONV as u64, conv_channels as u64],
                    qwen35_gen(101, Q_CONV * conv_channels, 0.1, 0.0),
                ));
                entries.push((
                    alloc::format!("blk.{i}.ssm_a"),
                    vec![Q_V_HEADS as u64],
                    vec![-0.5; Q_V_HEADS],
                ));
                entries.push((
                    alloc::format!("blk.{i}.ssm_dt.bias"),
                    vec![Q_V_HEADS as u64],
                    vec![0.0; Q_V_HEADS],
                ));
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.ssm_beta_alpha.weight"),
                    Q_V_HEADS * 2,
                    Q_DIM,
                );
                entries.push((
                    alloc::format!("blk.{i}.ssm_norm.weight"),
                    vec![Q_STATE as u64],
                    vec![1.0; Q_STATE],
                ));
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.ssm_out.weight"),
                    Q_DIM,
                    Q_INNER,
                );
            } else {
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.attn_q.weight"),
                    attn_heads_dim * 2,
                    Q_DIM,
                );
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.attn_k.weight"),
                    kv_dim,
                    Q_DIM,
                );
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.attn_v.weight"),
                    kv_dim,
                    Q_DIM,
                );
                entries.push((
                    alloc::format!("blk.{i}.attn_q_norm.weight"),
                    vec![Q_HEAD_DIM as u64],
                    vec![1.0; Q_HEAD_DIM],
                ));
                entries.push((
                    alloc::format!("blk.{i}.attn_k_norm.weight"),
                    vec![Q_HEAD_DIM as u64],
                    vec![1.0; Q_HEAD_DIM],
                ));
                mat(
                    &mut entries,
                    alloc::format!("blk.{i}.attn_output.weight"),
                    Q_DIM,
                    attn_heads_dim,
                );
            }
        }

        let mut kv = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! k {
            ($e:expr) => {{
                $e;
                kv_count += 1;
            }};
        }
        k!(kv_str(&mut kv, "general.architecture", "qwen35"));
        k!(kv_u32(&mut kv, "qwen35.block_count", Q_LAYERS as u32));
        k!(kv_u32(&mut kv, "qwen35.context_length", Q_MAX_SEQ as u32));
        k!(kv_u32(&mut kv, "qwen35.embedding_length", Q_DIM as u32));
        k!(kv_u32(
            &mut kv,
            "qwen35.feed_forward_length",
            Q_HIDDEN as u32
        ));
        k!(kv_u32(
            &mut kv,
            "qwen35.attention.head_count",
            Q_N_HEADS as u32
        ));
        k!(kv_u32(
            &mut kv,
            "qwen35.attention.head_count_kv",
            Q_N_KV_HEADS as u32
        ));
        k!(kv_u32(
            &mut kv,
            "qwen35.attention.key_length",
            Q_HEAD_DIM as u32
        ));
        k!(kv_u32(
            &mut kv,
            "qwen35.attention.value_length",
            Q_HEAD_DIM as u32
        ));
        k!(kv_u32(&mut kv, "qwen35.nextn_predict_layers", 0));
        k!(kv_u32(
            &mut kv,
            "qwen35.rope.dimension_count",
            Q_ROPE_DIMS as u32
        ));
        k!(kv_u32(&mut kv, "qwen35.ssm.conv_kernel", Q_CONV as u32));
        k!(kv_u32(&mut kv, "qwen35.ssm.state_size", Q_STATE as u32));
        k!(kv_u32(&mut kv, "qwen35.ssm.group_count", Q_GROUPS as u32));
        k!(kv_u32(
            &mut kv,
            "qwen35.ssm.time_step_rank",
            Q_V_HEADS as u32
        ));
        k!(kv_u32(&mut kv, "qwen35.ssm.inner_size", Q_INNER as u32));
        k!(kv_f32(
            &mut kv,
            "qwen35.attention.layer_norm_rms_epsilon",
            1e-5
        ));
        k!(kv_f32(&mut kv, "qwen35.rope.freq_base", 10_000.0));
        k!(kv_i32_array(
            &mut kv,
            "qwen35.rope.dimension_sections",
            &[1, 1, 0, 0]
        ));
        // bool array [true, false]
        k!({
            push_str(&mut kv, "qwen35.attention.recurrent_layers");
            kv.extend_from_slice(&9u32.to_le_bytes());
            kv.extend_from_slice(&7u32.to_le_bytes());
            kv.extend_from_slice(&(Q_LAYERS as u64).to_le_bytes());
            kv.push(1);
            kv.push(0);
        });
        k!(kv_str(&mut kv, "tokenizer.ggml.model", "llama"));
        k!(kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens));
        k!(kv_f32_array(&mut kv, "tokenizer.ggml.scores", &scores));
        k!(kv_i32_array(&mut kv, "tokenizer.ggml.token_type", &types));
        k!(kv_u32(&mut kv, "tokenizer.ggml.bos_token_id", 1));
        k!(kv_u32(&mut kv, "tokenizer.ggml.eos_token_id", 2));
        k!(kv_u32(&mut kv, "tokenizer.ggml.unknown_token_id", 0));
        k!(kv_bool(&mut kv, "tokenizer.ggml.add_bos_token", false));
        k!(kv_bool(&mut kv, "tokenizer.ggml.add_space_prefix", false));

        let mut offsets = Vec::new();
        let mut off = 0u64;
        for (_, _, data) in &entries {
            offsets.push(off);
            let bytes = data.len() as u64 * 4;
            off = (off + bytes).div_ceil(32) * 32;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        for ((name, dims, _), offset) in entries.iter().zip(offsets.iter()) {
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len();
        for ((_, _, data), offset) in entries.iter().zip(offsets.iter()) {
            let want = data_start + *offset as usize;
            if out.len() < want {
                out.resize(want, 0);
            }
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    fn qwen35_engine() -> CoreEngine<FakeClock> {
        qwen35_engine_with(inference_core::KvType::F32)
    }

    fn qwen35_engine_with(kv_type: inference_core::KvType) -> CoreEngine<FakeClock> {
        use alloc::boxed::Box;
        static SCALAR: backend_scalar::Scalar = backend_scalar::Scalar;
        static INLINE: platform_api::InlinePool = platform_api::InlinePool;
        let bytes: &'static [u8] = Box::leak(synthetic_qwen35_gguf().into_boxed_slice());
        let gguf: &'static Gguf<'static> =
            Box::leak(Box::new(Gguf::parse(bytes, &Limits::default()).unwrap()));
        let model: &'static Model<'static> = Box::leak(Box::new(Model::load(gguf).unwrap()));
        let tok = Tokenizer::from_gguf(gguf).unwrap();
        let backends: [&'static dyn Backend; 1] = [&SCALAR];
        CoreEngine::new(
            model,
            tok,
            &backends,
            0,
            &INLINE,
            SessionOptions {
                kv_type,
                context_len: 256,
                max_bytes: u64::MAX,
            },
            SamplerConfig::GREEDY,
            None,
            2,
            FakeClock::new(1_000_000, 25_000),
        )
        .unwrap()
    }

    fn drive_engine(engine: &mut CoreEngine<FakeClock>) {
        for i in 0..20_000u64 {
            match engine.step(i * 1_000_000) {
                EngineStep::Done | EngineStep::Idle => return,
                EngineStep::Progress | EngineStep::Token(_) => {}
                EngineStep::Error(e) => panic!("engine error: {e:?}"),
            }
        }
        panic!("turn did not finish");
    }

    /// TUI Qwen3.5 cancel mid-prefill: the conversation checkpoint restores
    /// the last committed boundary, the history mirror is kept (no
    /// "conversation reset" notice) and the next turn continues from the
    /// committed history.
    #[test]
    fn qwen35_cancel_mid_prefill_recovers_without_history_reset_notice() {
        let mut engine = qwen35_engine();
        assert!(engine.supports_thinking());
        engine.start("hi", 0).unwrap();
        drive_engine(&mut engine);
        let committed = engine.history_tokens().to_vec();
        let boundary = engine.stats().context_used;
        assert!(!committed.is_empty());
        assert_eq!(boundary, committed.len());
        assert!(!engine.take_history_reset());

        // Long user turn: first 32-token prefill chunk lands, then cancel.
        let long = "hello ".repeat(10);
        engine.start(&long, 0).unwrap();
        assert_eq!(engine.step(1), EngineStep::Progress);
        let mid = engine.stats().context_used;
        assert!(
            mid > boundary && mid < boundary + 64,
            "expected mid-prefill position, got {mid} vs boundary {boundary}"
        );
        engine.cancel();
        assert_eq!(
            engine.last_cancel_outcome(),
            Some(CancelOutcome::RolledBack)
        );
        assert!(
            !engine.take_history_reset(),
            "recovered cancel must not report a conversation reset"
        );
        assert_eq!(engine.stats().context_used, boundary);
        assert_eq!(engine.history_tokens(), committed.as_slice());
        assert_eq!(engine.step(2), EngineStep::Idle);

        // Next turn appends to the recovered committed history; the
        // discarded long prompt stays absent.
        engine.start("ok", 0).unwrap();
        drive_engine(&mut engine);
        let after = engine.history_tokens().to_vec();
        assert!(after.starts_with(&committed));
        assert!(after.len() > committed.len());
        assert!(!engine.take_history_reset());
        assert_eq!(engine.stats().context_used, after.len());
    }

    #[test]
    fn a_changed_setting_keeps_the_kv_type() {
        use inference_core::KvType;
        let kv = |e: &CoreEngine<FakeClock>| e.stats().kv_cache_bytes.unwrap();
        // An empty chat is resized in place; one with messages is run again
        // in a new session.
        for with_messages in [false, true] {
            let mut full = qwen35_engine_with(KvType::F32);
            let mut half = qwen35_engine_with(KvType::F16);
            for engine in [&mut full, &mut half] {
                if with_messages {
                    reply_tokens(engine);
                }
                let mut next = engine.config().unwrap();
                next.context_len = 128;
                engine.reconfigure(&next).expect("reconfigure");
            }
            // The recurrent state stays f32, so the f16 total is not half; a
            // session that fell back to f32 would be equal.
            assert!(kv(&half) < kv(&full), "messages={with_messages}");
        }
    }

    #[test]
    fn reconfigure_consults_live_largest_free_block_provider() {
        fn zero_largest_free_block() -> u64 {
            0
        }
        // The static value is generous, so only the live provider can refuse.
        let mut engine = qwen35_engine()
            .with_largest_free_block(Some(u64::MAX))
            .with_largest_free_block_fn(zero_largest_free_block);
        // With messages in the chat nothing is resized in place.
        reply_tokens(&mut engine);
        let old = engine.config().unwrap();
        let mut next = old;
        next.context_len = 128;
        assert_eq!(
            engine.reconfigure(&next),
            Err(ReconfigError::NeedsEmptyChat)
        );
        let refusal = engine.last_admission_refusal().expect("refusal recorded");
        assert_eq!(refusal.largest_free_block, Some(0));
        assert!(refusal.message().contains("largest free block is 0 bytes"));
        assert_eq!(engine.config(), Some(old));
    }

    extern crate std;

    /// What the heap says to each admission in turn; the last one repeats.
    fn scripted_heap(answers: &[u64]) {
        HEAP.with(|h| *h.borrow_mut() = answers.iter().rev().copied().collect());
    }
    std::thread_local! {
        static HEAP: core::cell::RefCell<Vec<u64>> = const { core::cell::RefCell::new(Vec::new()) };
    }
    fn heap_answer() -> u64 {
        HEAP.with(|h| {
            let mut h = h.borrow_mut();
            if h.len() > 1 {
                h.pop().unwrap()
            } else {
                h[0]
            }
        })
    }

    fn reply_tokens(engine: &mut CoreEngine<FakeClock>) -> Vec<u32> {
        engine.start("hi", 0).unwrap();
        drive_engine(engine);
        engine.history_tokens().to_vec()
    }

    #[test]
    fn an_empty_chat_shrinks_where_two_sessions_do_not_fit() {
        let mut engine = qwen35_engine().with_largest_free_block_fn(heap_answer);
        let mut next = engine.config().unwrap();
        next.context_len = 128;
        scripted_heap(&[0]);
        assert_eq!(
            engine.reconfigure(&next),
            Ok(ReconfigOutcome::SessionRebuilt {
                history_restored: true
            })
        );
        assert_eq!(engine.config(), Some(next));
        assert_eq!(engine.stats().context_limit, 128);
        assert!(engine.last_admission_refusal().is_none());
        // The same tokens as an engine that never had to.
        let mut plain = qwen35_engine();
        plain.reconfigure(&next).unwrap();
        assert_eq!(reply_tokens(&mut engine), reply_tokens(&mut plain));
    }

    #[test]
    fn only_an_empty_chat_lends_its_snapshot_and_it_comes_back() {
        let mut engine = qwen35_engine();
        assert!(engine.conv.has_checkpoint());
        engine.lend_memory(true);
        assert!(!engine.conv.has_checkpoint());
        engine.lend_memory(false);
        assert!(engine.conv.has_checkpoint());
        let mut plain = qwen35_engine();
        assert_eq!(reply_tokens(&mut engine), reply_tokens(&mut plain));
        engine.lend_memory(true);
        assert!(engine.conv.has_checkpoint(), "the chat has messages");
        engine.lend_memory(false);
        assert_eq!(engine.history_tokens(), plain.history_tokens());
    }

    #[test]
    fn a_chat_with_messages_is_not_given_up_to_shrink() {
        let mut engine = qwen35_engine().with_largest_free_block_fn(heap_answer);
        let before = reply_tokens(&mut engine);
        let old = engine.config().unwrap();
        let mut next = old;
        next.context_len = 128;
        scripted_heap(&[0]);
        assert_eq!(
            engine.reconfigure(&next),
            Err(ReconfigError::NeedsEmptyChat)
        );
        assert_eq!(engine.config(), Some(old));
        assert_eq!(engine.history_tokens(), before.as_slice());
        // After a reset it is taken.
        engine.reset();
        scripted_heap(&[0]);
        assert!(engine.reconfigure(&next).is_ok());
    }

    #[test]
    fn an_empty_chat_grows_back_in_place_and_a_chat_with_messages_does_not() {
        let mut engine = qwen35_engine().with_largest_free_block_fn(heap_answer);
        let large = engine.config().unwrap();
        let mut small = large;
        small.context_len = 128;
        scripted_heap(&[0]);
        engine.reconfigure(&small).unwrap();
        engine.reconfigure(&large).unwrap();
        assert_eq!(engine.config(), Some(large));
        assert_eq!(engine.stats().context_limit, large.context_len);
        assert!(engine.conv.has_checkpoint());
        let mut plain = qwen35_engine();
        assert_eq!(reply_tokens(&mut engine), reply_tokens(&mut plain));
        engine.reset();
        engine.reconfigure(&small).unwrap();
        reply_tokens(&mut engine);
        assert_eq!(
            engine.reconfigure(&large),
            Err(ReconfigError::NeedsEmptyChat)
        );
        assert_eq!(engine.config(), Some(small));
    }

    #[test]
    fn reconfigure_admission_refusal_names_plan_total_and_largest_free_block() {
        let mut engine = qwen35_engine().with_largest_free_block(Some(0));
        // With messages in the chat nothing is resized in place.
        reply_tokens(&mut engine);
        let old = engine.config().unwrap();
        let mut next = old;
        next.context_len = 128;
        assert_eq!(
            engine.reconfigure(&next),
            Err(ReconfigError::NeedsEmptyChat)
        );
        let refusal = engine.last_admission_refusal().expect("refusal recorded");
        assert_eq!(refusal.largest_free_block, Some(0));
        assert!(refusal.plan_total_bytes > 0);
        let message = refusal.message();
        assert!(message.contains(&alloc::format!(
            "plan total {} bytes",
            refusal.plan_total_bytes
        )));
        assert!(message.contains("largest free block is 0 bytes"));
        assert_eq!(engine.config(), Some(old));
    }

    #[cfg(feature = "tune")]
    #[test]
    fn the_tuners_session_is_apart_from_the_chats() {
        let mut plain = qwen35_engine();
        let first = reply_tokens(&mut plain);
        let second = reply_tokens(&mut plain);

        let mut engine = qwen35_engine();
        assert_eq!(reply_tokens(&mut engine), first);
        let before = (
            engine.history_tokens().to_vec(),
            engine.stats().context_used,
        );
        assert_eq!(engine.tune_feed(1, 1), None, "no session yet");
        let write = |engine: &mut CoreEngine<FakeClock>| {
            assert!(engine.tune_open(8));
            let mut out = Vec::from([1u32]);
            for _ in 0..6 {
                let last = out[out.len() - 1];
                out.push(engine.tune_feed(last, 1).unwrap());
            }
            out
        };
        // Emptied, not continued, by opening again.
        let reference = write(&mut engine);
        assert_eq!(write(&mut engine), reference);
        engine.tune_close();
        assert_eq!(engine.tune_feed(1, 1), None);
        assert_eq!(
            (
                engine.history_tokens().to_vec(),
                engine.stats().context_used
            ),
            before
        );
        engine.tune_apply(Some(1));
        assert_eq!(reply_tokens(&mut engine), second);

        engine.start("hi", 0).unwrap();
        assert!(!engine.tune_open(8), "the chat is at work");
        assert_eq!(engine.tune_feed(1, 1), None);
    }
}
