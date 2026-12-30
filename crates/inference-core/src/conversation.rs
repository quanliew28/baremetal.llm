//! Multi-turn conversation state over a [`Session`].
//!
//! `Conversation` owns the turn boundary in the KV cache:
//! * `begin_user_turn(ids)` queues a formatted user turn + assistant header.
//! * `prefill_step(max_chunk)` prefills at most `max_chunk` queued tokens.
//! * `decode_step()` samples the next token (feeding back the previous one).
//! * `finish_turn()` commits the turn, decoding the last sampled token and
//!   appending the template's end-of-turn token if needed.
//! * `cancel()` rolls back during prefill (no assistant token yet) or
//!   commits a partial assistant turn during decode (keeping the tokens the
//!   user can still see and appending the template's end-of-turn token);
//!   `reset()` clears the whole conversation.
//!
//! Context exhaustion always returns [`InferenceError::ContextExhausted`]
//! after rolling the session back to the last committed turn boundary, so
//! the previous history stays intact and usable.
//!
//! A turn can be held to a form with [`Conversation::set_constraint`]; its
//! tokens are then decoded with [`Conversation::decode_step_with_text`].

use alloc::boxed::Box;
use alloc::vec::Vec;
use backend_api::CpuExecutor;
use compute::Backend;
use model_format::GgufError;
use platform_api::WorkerPool;

use crate::chat::{end_of_turn_token, ChatTemplate, ThinkingHistory};
use crate::checkpoint::{self, CheckpointAdmission, RecurrentCheckpoint, SpeculativeSnapshot};
use crate::constraint::ByteConstraint;
use crate::mtp::{MtpPlan, MtpState, MtpWeights, MTP_MAX_BATCH};
use crate::parked::ParkedState;
use crate::{InferenceError, NoHook, Sampler, SamplerConfig, Session, StepHook};
use tokenizer::{TokenKind, Tokenizer};

/// Maximum speculative draft length: the verification batch is `k + 1`
/// tokens and must fit the trunk's batch (`PREFILL_BATCH = 16`).
pub const MTP_MAX_DRAFT: usize = MTP_MAX_BATCH - 1;

/// Typed refusal from [`Conversation::enable_mtp`] /
/// [`Conversation::enable_mtp_with_bounds`]. MTP is default-off, greedy-only
/// and Qwen3.5 resident-only in this wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpRefusal {
    /// The session was created from header-only paged weights; MTP weights
    /// are not materialized by the paged driver, so speculative decoding is
    /// explicitly out of scope for paged sessions.
    PagedSession,
    /// The model has no Qwen3.5 MTP/nextn block (for example Llama).
    NoHead,
    /// The conversation sampler is not in the greedy branch (`temperature`
    /// below `MIN_SAMPLING_TEMPERATURE`); MTP speculation is greedy-only.
    NonGreedy,
    /// `n_max` must be in `1..=MTP_MAX_DRAFT`.
    InvalidDraftLen,
    /// MTP can only be enabled before any model tokens have been processed
    /// (the MTP KV prefix and target hidden rows start from position 0).
    NotAtStart,
    /// The exact `MtpPlan` (MTP state + speculative snapshot + loop scratch)
    /// did not fit the supplied admission bounds.
    Admission { requested_bytes: u64 },
    /// The plan could not be computed for this model/context length.
    PlanInvalid,
    /// A fallible allocation failed.
    AllocFailed,
}

/// Per-turn speculative-decoding counters, read with
/// [`Conversation::mtp_stats`] (reset when the next user turn begins).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Draft tokens proposed by the MTP head this turn.
    pub drafted: u64,
    /// Draft tokens matched/accepted by the target this turn.
    pub accepted: u64,
    /// Target verification batches run this turn.
    pub verify_batches: u64,
    /// Target replay forwards after partial acceptance or early buffer stop.
    pub replays: u64,
}

#[derive(Debug)]
struct MtpRuntime {
    n_max: usize,
    state: MtpState,
    snapshot: SpeculativeSnapshot,
    /// Target `h_nextn` at the last processed token (`session.position()-1`).
    pending_h: Vec<f32>,
    /// Target `h_nextn` at the last committed turn boundary - 1, restored
    /// into `pending_h` after a rollback.
    boundary_h: Vec<f32>,
    /// Target `h_nextn` at the current round's base position - 1.
    round_h0: Vec<f32>,
    /// Per-row target `h_nextn` scratch (`MTP_MAX_BATCH * dim`).
    h_target: Vec<f32>,
    /// Shifted target `h_nextn` rows for catch-up / replay (`MTP_MAX_BATCH * dim`).
    h_shift: Vec<f32>,
    /// One draft hidden output row (`dim`).
    draft_h: Vec<f32>,
    /// Per-row target greedy argmax for a verify batch.
    verify_argmax: Vec<u32>,
    /// Emitted tokens not yet returned by `decode_step` (queue front = 0).
    pending_tokens: [u32; MTP_MAX_BATCH],
    pending_len: usize,
    /// Target tokens processed by the current round: `[prev, drafts...]`.
    round_tokens: [u32; MTP_MAX_BATCH],
    round_processed_len: usize,
    round_base_pos: usize,
    stats: MtpStats,
}

impl MtpRuntime {
    fn clear_pending(&mut self) {
        self.pending_len = 0;
        self.round_processed_len = 0;
        self.round_base_pos = 0;
    }

    fn pop_pending(&mut self) -> Option<u32> {
        if self.pending_len == 0 {
            return None;
        }
        let tok = self.pending_tokens[0];
        for i in 1..self.pending_len {
            self.pending_tokens[i - 1] = self.pending_tokens[i];
        }
        self.pending_len -= 1;
        Some(tok)
    }

    fn reset_state(&mut self) {
        if self.state.rewind_to(0).is_err() {
            self.state.reset();
        }
        self.pending_h.fill(0.0);
        self.boundary_h.fill(0.0);
        self.round_h0.fill(0.0);
        self.clear_pending();
        self.stats = MtpStats::default();
    }

    fn rewind_to_boundary(&mut self, boundary: usize) -> bool {
        if self.state.rewind_to(boundary).is_err() {
            return false;
        }
        let MtpRuntime {
            pending_h,
            boundary_h,
            ..
        } = self;
        pending_h.copy_from_slice(boundary_h.as_slice());
        self.clear_pending();
        true
    }

    fn save_boundary_h(&mut self) {
        let MtpRuntime {
            pending_h,
            boundary_h,
            ..
        } = self;
        boundary_h.copy_from_slice(pending_h.as_slice());
    }
}

fn alloc_f32_vec(n: usize) -> Result<Vec<f32>, MtpRefusal> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| MtpRefusal::AllocFailed)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn alloc_u32_vec(n: usize) -> Result<Vec<u32>, MtpRefusal> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| MtpRefusal::AllocFailed)?;
    v.resize(n, 0);
    Ok(v)
}

fn sampler_is_greedy(sampler: &Sampler) -> bool {
    let t = sampler.config.temperature;
    t.is_nan() || t < crate::sampler::MIN_SAMPLING_TEMPERATURE
}

fn invalid_config(what: &'static str) -> InferenceError {
    InferenceError::Model(GgufError::InvalidConfig(what))
}

/// A constrained turn ended because no token its constraint allows was found.
/// The error is `InferenceError::Model(GgufError::InvalidConfig(..))` with
/// this text, and the turn is rolled back.
pub const NO_ALLOWED_TOKEN: &str = "nothing the reply may go on with";
/// A constrained turn ended because it repeated itself; reported like
/// [`NO_ALLOWED_TOKEN`].
pub const REPEATING_REPLY: &str = "the reply repeats itself";

/// A reply repeats itself when its last `REPEAT_WINDOW` bytes are one cycle of
/// at most `REPEAT_PERIOD` bytes. Long enough for honest lists and rules.
const REPEAT_WINDOW: usize = 1024;
const REPEAT_PERIOD: usize = 32;

/// What a constrained turn has to know of a token.
pub trait TokenText {
    /// Appends the bytes the token adds to a reply; nothing for a control
    /// token.
    fn token_bytes(&self, id: u32, out: &mut Vec<u8>);
    /// Whether the token ends a reply, besides the template's end of turn.
    fn ends_reply(&self, id: u32) -> bool;
}

impl TokenText for Tokenizer {
    fn token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        self.piece_bytes(id, out);
    }

    fn ends_reply(&self, id: u32) -> bool {
        self.eos == Some(id)
            || (self.kind(id) == TokenKind::Control && self.token_id("<|endoftext|>") == Some(id))
    }
}

fn repeats(bytes: &[u8]) -> bool {
    bytes.len() >= REPEAT_WINDOW
        && (1..=REPEAT_PERIOD).any(|p| bytes.iter().zip(bytes.iter().skip(p)).all(|(a, b)| a == b))
}

/// Errors after which an uncommitted decode turn must return to its committed
/// boundary (including typed accelerator failures such as Q8_0 contract
/// refusal, timeout or poisoned backend).
fn decode_error_rolls_back(error: &InferenceError) -> bool {
    matches!(
        error,
        InferenceError::ContextExhausted | InferenceError::Cancelled
    ) || error.is_accelerator_failure()
}

fn is_terminal_token(end_turn: Option<u32>, token: u32) -> bool {
    end_turn == Some(token)
}

/// Runs one target token through the hidden-row forward mode (same numerics
/// and logits as `Session::decode`) and catches the MTP KV up for it.
fn mtp_decode_target(
    session: &mut Session<'_, '_>,
    rt: &mut MtpRuntime,
    weights: &MtpWeights<'_>,
    token: u32,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    hook: &mut dyn StepHook,
) -> Result<(), InferenceError> {
    let dim = weights.config().dim;
    let pos = session.position();
    let MtpRuntime {
        state,
        pending_h,
        h_target,
        h_shift,
        ..
    } = rt;
    session.forward_h_nextn_chunk(&[token], backend, pool, hook, &mut h_target[..dim], true)?;
    h_shift[..dim].copy_from_slice(&pending_h[..dim]);
    let exec: CpuExecutor<'_, dyn Backend> = CpuExecutor::new(backend, &session.counters);
    state.catch_up_batch(weights, &[token], &h_shift[..dim], pos, &exec, pool, hook)?;
    pending_h[..dim].copy_from_slice(&h_target[..dim]);
    Ok(())
}

/// Target prefill/replay chunk (<= [`MTP_MAX_BATCH`]) plus MTP catch-up.
/// `want_logits` computes the last row's logits exactly as plain prefill for
/// the final chunk; false is the OQ-3 replay path with stale logits.
#[allow(clippy::too_many_arguments)]
fn mtp_prefill_chunk(
    session: &mut Session<'_, '_>,
    rt: &mut MtpRuntime,
    weights: &MtpWeights<'_>,
    tokens: &[u32],
    want_logits: bool,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    hook: &mut dyn StepHook,
) -> Result<(), InferenceError> {
    let dim = weights.config().dim;
    let n = tokens.len();
    if n == 0 || n > MTP_MAX_BATCH {
        return Err(InferenceError::EmptyInput);
    }
    let len = n
        .checked_mul(dim)
        .ok_or_else(|| invalid_config("mtp chunk"))?;
    let pos = session.position();
    let MtpRuntime {
        state,
        pending_h,
        h_target,
        h_shift,
        ..
    } = rt;
    session.forward_h_nextn_chunk(
        tokens,
        backend,
        pool,
        hook,
        &mut h_target[..len],
        want_logits,
    )?;
    h_shift[..dim].copy_from_slice(&pending_h[..dim]);
    for i in 1..n {
        h_shift[i * dim..(i + 1) * dim].copy_from_slice(&h_target[(i - 1) * dim..i * dim]);
    }
    let exec: CpuExecutor<'_, dyn Backend> = CpuExecutor::new(backend, &session.counters);
    state.catch_up_batch(weights, tokens, &h_shift[..len], pos, &exec, pool, hook)?;
    pending_h[..dim].copy_from_slice(&h_target[(n - 1) * dim..n * dim]);
    Ok(())
}

/// MTP catch-up after a full-acceptance verify batch: `h_target` holds the
/// verify rows for the processed tokens `[prev, drafts...]`; `round_h0` is the
/// target hidden before the round.
#[allow(clippy::too_many_arguments)]
fn mtp_catch_up_full(
    session: &mut Session<'_, '_>,
    rt: &mut MtpRuntime,
    weights: &MtpWeights<'_>,
    tokens: &[u32],
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    hook: &mut dyn StepHook,
) -> Result<(), InferenceError> {
    let dim = weights.config().dim;
    let n = tokens.len();
    let len = n
        .checked_mul(dim)
        .ok_or_else(|| invalid_config("mtp catch-up"))?;
    let p = rt.round_base_pos;
    let MtpRuntime {
        state,
        pending_h,
        h_target,
        h_shift,
        round_h0,
        ..
    } = rt;
    h_shift[..dim].copy_from_slice(&round_h0[..dim]);
    for j in 1..n {
        h_shift[j * dim..(j + 1) * dim].copy_from_slice(&h_target[(j - 1) * dim..j * dim]);
    }
    let exec: CpuExecutor<'_, dyn Backend> = CpuExecutor::new(backend, &session.counters);
    state.catch_up_batch(weights, tokens, &h_shift[..len], p, &exec, pool, hook)?;
    pending_h[..dim].copy_from_slice(&h_target[(n - 1) * dim..n * dim]);
    Ok(())
}

/// Restores the target replay path: replays `tokens` from the restored round
/// base without computing logits, then catches the MTP KV up using the
/// replayed hidden rows. `round_h0` preserves the target hidden before the
/// round. Increments `stats.replays`.
#[allow(clippy::too_many_arguments)]
fn mtp_replay_prefix(
    session: &mut Session<'_, '_>,
    rt: &mut MtpRuntime,
    weights: &MtpWeights<'_>,
    tokens: &[u32],
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    hook: &mut dyn StepHook,
) -> Result<(), InferenceError> {
    let dim = weights.config().dim;
    let n = tokens.len();
    if n == 0 || n > MTP_MAX_BATCH {
        return Err(InferenceError::EmptyInput);
    }
    let len = n
        .checked_mul(dim)
        .ok_or_else(|| invalid_config("mtp replay"))?;
    let pos = session.position();
    let MtpRuntime {
        state,
        pending_h,
        h_target,
        h_shift,
        round_h0,
        stats,
        ..
    } = rt;
    session.forward_h_nextn_chunk(tokens, backend, pool, hook, &mut h_shift[..len], false)?;
    h_target[..dim].copy_from_slice(&round_h0[..dim]);
    for j in 1..n {
        h_target[j * dim..(j + 1) * dim].copy_from_slice(&h_shift[(j - 1) * dim..j * dim]);
    }
    let exec: CpuExecutor<'_, dyn Backend> = CpuExecutor::new(backend, &session.counters);
    state.catch_up_batch(weights, tokens, &h_target[..len], pos, &exec, pool, hook)?;
    pending_h[..dim].copy_from_slice(&h_shift[(n - 1) * dim..n * dim]);
    stats.replays = stats.replays.saturating_add(1);
    Ok(())
}

/// Rewinds buffered-but-unreturned speculative tokens to the normal invariant
/// before stop/commit/cancel: restore the round snapshot at the round base,
/// replay the prefix of `round_tokens` before the last returned token (no
/// logits), and rewind/catch up MTP to that prefix.
fn mtp_rewind_pending_impl(
    session: &mut Session<'_, '_>,
    rt: &mut MtpRuntime,
    weights: &MtpWeights<'_>,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
    hook: &mut dyn StepHook,
) -> Result<(), InferenceError> {
    if rt.pending_len == 0 {
        return Ok(());
    }
    let p = rt.round_base_pos;
    let m = rt.round_processed_len;
    if m == 0 || rt.pending_len >= m {
        return Err(invalid_config("mtp pending"));
    }
    let q = m - rt.pending_len;
    let mut toks = [0u32; MTP_MAX_BATCH];
    toks[..q].copy_from_slice(&rt.round_tokens[..q]);
    if !rt.snapshot.restore(session) {
        return Err(invalid_config("mtp snapshot restore"));
    }
    rt.state.rewind_to(p)?;
    mtp_replay_prefix(session, rt, weights, &toks[..q], backend, pool, hook)?;
    rt.clear_pending();
    Ok(())
}

impl core::fmt::Debug for Conversation<'_, '_, '_, '_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Conversation")
            .field("position", &self.session.position())
            .field("boundary", &self.boundary)
            .field("pending_prefill", &self.pending_prefill_len())
            .field("end_turn", &self.end_turn)
            .finish()
    }
}

/// Result of [`Conversation::cancel`] when the user stops a generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelOutcome {
    /// Nothing assistant-side was generated (cancel during prompt prefill,
    /// or idle): the uncommitted turn was removed from the KV cache.
    RolledBack,
    /// At least one assistant token had been generated: the partial turn is
    /// kept in the KV cache, terminated by the template's end-of-turn token
    /// (when it fits), and becomes the new committed boundary.
    CommittedPartial { assistant_tokens: usize },
}

/// Outcome of a recovery event (phase 20 D2, contract 9), read once with
/// [`Conversation::take_recovery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recovery {
    /// The committed history is intact in the model state (or preserved as
    /// replayable template history); no discarded token remains applied.
    Recovered,
    /// The conversation was reset and committed history was dropped
    /// (`take_history_dropped` is true); the frontend must report the reset.
    Reset,
}

pub struct Conversation<'m, 'a, 'b, 'p> {
    session: Session<'m, 'a>,
    backend: &'b dyn Backend,
    pool: &'p dyn WorkerPool,
    sampler: Sampler,
    /// Token that closes an assistant turn in the KV (template dependent).
    end_turn: Option<u32>,
    /// Tokens the template puts after the end-of-turn token (Qwen3.5:
    /// `<|im_end|>` is followed by `\n` before the next `<|im_start|>`).
    turn_suffix: Vec<u32>,
    /// Tokens that close a block left open by the current turn, decoded
    /// before the end-of-turn token on commit (a thinking turn stopped
    /// inside its reasoning gets `</think>\n\n`). Cleared every turn.
    turn_close: Vec<u32>,
    /// Queued user-turn tokens; `queued[queued_pos..]` is still unprefilled.
    queued: Vec<u32>,
    queued_pos: usize,
    /// KV position of the end of the last committed (finished) turn.
    boundary: usize,
    /// Last token returned by `decode_step`, not yet fed back into the KV.
    last_sampled: Option<u32>,
    /// Whether `session.logits()` corresponds to the current KV position.
    /// Set false on rollback/reset (truncated KV leaves stale logits that
    /// must never be sampled before the next prefill).
    logits_valid: bool,
    /// Assistant tokens sampled in the current turn (decode phase marker).
    assistant_sampled: usize,
    /// Set when a rollback could not rewind the session (recurrent models
    /// such as Qwen3.5 cannot truncate) and the whole conversation was reset
    /// instead. Read and cleared by [`Conversation::take_history_dropped`].
    history_dropped: bool,
    /// History policy for thinking models (Phase 20 D3).
    history_policy: ThinkingHistory,
    /// Template-rendered history of the committed turns
    /// ([`Conversation::record_template_turn`]); replayed under
    /// [`ThinkingHistory::TemplateCompatible`].
    template_history: Vec<u32>,
    /// Whether the KV/recurrent state currently holds exactly
    /// `template_history` (no replay needed before the next turn).
    kv_is_template: bool,
    /// Set when a turn is recorded while earlier committed tokens have no
    /// template copy (e.g. a conversation restored from disk): replaying the
    /// partial copy would silently drop those turns, so the conversation
    /// keeps its generated history until the next reset.
    template_incomplete: bool,
    /// Committed tokens ahead of the current turn (set by begin_user_turn).
    turn_base: usize,
    /// Tokens re-prefilled to replay history at the start of the current
    /// (or last) turn; 0 when no replay happened.
    last_replay_tokens: usize,
    /// Single turn-boundary recurrent + conv snapshot for Qwen3.5 (None for
    /// Llama and when allocation was refused; rollback then keeps the reset
    /// fallback).
    checkpoint: Option<RecurrentCheckpoint>,
    /// Whether the current checkpoint snapshot equals `template_history`
    /// (captured when a TemplateCompatible replay prefill reached the end of
    /// the template prefix, before any uncommitted user token).
    checkpoint_is_template: bool,
    /// Remaining queued tokens that are part of a TemplateCompatible replay
    /// of `template_history` (not yet reached the committed template
    /// boundary); 0 outside a replay prefix.
    replay_remaining: usize,
    /// True between the start of a TemplateCompatible replay prefill and the
    /// turn's commit/rollback; used to clear `kv_is_template` once user
    /// tokens begin.
    replay_in_progress: bool,
    /// One-shot recovery outcome (Recovered vs Reset); cleared by
    /// [`Conversation::take_recovery`] and by an explicit [`Conversation::reset`].
    recovery: Option<Recovery>,
    /// Opt-in greedy MTP speculative decoding state (default off).
    mtp: Option<MtpRuntime>,
    /// The form the current turn's reply is held to.
    constraint: Option<Box<dyn ByteConstraint>>,
    /// The last bytes of a constrained reply.
    recent: Vec<u8>,
    /// Scratch for one token's bytes.
    piece: Vec<u8>,
}

impl<'m, 'a, 'b, 'p> Conversation<'m, 'a, 'b, 'p> {
    pub fn new(
        session: Session<'m, 'a>,
        backend: &'b dyn Backend,
        pool: &'p dyn WorkerPool,
        sampler: Sampler,
        end_turn: Option<u32>,
    ) -> Self {
        let boundary = session.position();
        let mut conv = Self {
            session,
            backend,
            pool,
            sampler,
            end_turn,
            turn_suffix: Vec::new(),
            turn_close: Vec::new(),
            queued: Vec::new(),
            queued_pos: 0,
            boundary,
            last_sampled: None,
            logits_valid: false,
            assistant_sampled: 0,
            history_dropped: false,
            history_policy: ThinkingHistory::RetainGenerated,
            template_history: Vec::new(),
            kv_is_template: true,
            template_incomplete: false,
            turn_base: 0,
            last_replay_tokens: 0,
            checkpoint: None,
            checkpoint_is_template: false,
            replay_remaining: 0,
            replay_in_progress: false,
            recovery: None,
            mtp: None,
            constraint: None,
            recent: Vec::new(),
            piece: Vec::new(),
        };
        // Phase 20 D2 contract 9: turn-boundary checkpoint recovery is enabled
        // by default for Qwen3.5. Allocation is fallible; on refusal or
        // allocator failure the conversation keeps the reset-on-rollback
        // fallback and reports `Recovery::Reset`.
        let _ = conv.enable_checkpoint(None, None);
        conv
    }

    /// Allocates (or disables) the Qwen3.5 turn-boundary checkpoint under
    /// optional admission bounds. Refusal or allocation failure disables the
    /// checkpoint and keeps the reset-on-rollback fallback. A fresh Llama
    /// conversation returns [`CheckpointAdmission::NotNeeded`].
    pub fn enable_checkpoint(
        &mut self,
        budget: Option<u64>,
        largest_free_block: Option<u64>,
    ) -> CheckpointAdmission {
        let plan = checkpoint::plan(self.session.model);
        if self.session.position() != self.boundary {
            let requested = plan.total_bytes();
            return if !plan.is_needed() {
                CheckpointAdmission::NotNeeded
            } else {
                CheckpointAdmission::Refused {
                    requested_bytes: requested,
                }
            };
        }
        let (cp, admission) = RecurrentCheckpoint::try_alloc(plan, budget, largest_free_block);
        match cp {
            Some(mut cp) => {
                let ready = if self.session.position() == 0 {
                    cp.anchor_empty(0);
                    true
                } else {
                    cp.capture(&self.session)
                };
                if ready {
                    self.checkpoint = Some(cp);
                    self.checkpoint_is_template = false;
                    admission
                } else {
                    self.checkpoint = None;
                    self.checkpoint_is_template = false;
                    CheckpointAdmission::Refused {
                        requested_bytes: plan.total_bytes(),
                    }
                }
            }
            None => {
                self.checkpoint = None;
                self.checkpoint_is_template = false;
                admission
            }
        }
    }

    /// Enables opt-in greedy MTP speculative decoding with at most `n_max`
    /// draft tokens per round (`1..=MTP_MAX_DRAFT`). Default-off; refuses
    /// without changing conversation state when the session is paged, the
    /// sampler is not greedy, the model has no MTP head, the conversation is
    /// not at the start, or the exact [`MtpPlan`] admission fails.
    pub fn enable_mtp(&mut self, n_max: usize) -> Result<(), MtpRefusal> {
        self.enable_mtp_with_bounds(n_max, None, None)
    }

    /// Like [`Self::enable_mtp`], with explicit admission bounds covering the
    /// exact `MtpPlan` (MtpState KV/scratch + speculative snapshot
    /// `RecurrentState`/`ConvHistory` + loop scratch).
    pub fn enable_mtp_with_bounds(
        &mut self,
        n_max: usize,
        budget: Option<u64>,
        largest_free_block: Option<u64>,
    ) -> Result<(), MtpRefusal> {
        if self.session.model.is_paged() {
            return Err(MtpRefusal::PagedSession);
        }
        if n_max == 0 || n_max > MTP_MAX_DRAFT {
            return Err(MtpRefusal::InvalidDraftLen);
        }
        if !sampler_is_greedy(&self.sampler) {
            return Err(MtpRefusal::NonGreedy);
        }
        let model = self.session.model;
        let Some(weights) = model.mtp_weights() else {
            return Err(MtpRefusal::NoHead);
        };
        if self.session.position() != 0
            || self.boundary != 0
            || self.last_sampled.is_some()
            || !self.queued.is_empty()
        {
            return Err(MtpRefusal::NotAtStart);
        }
        let ctx = self.session.context_len();
        let dim = weights.config().dim;
        let snapshot_plan = SpeculativeSnapshot::plan(model);
        if !snapshot_plan.is_needed() {
            return Err(MtpRefusal::PlanInvalid);
        }
        let dim_u64 = u64::try_from(dim).map_err(|_| MtpRefusal::PlanInvalid)?;
        let loop_floats = dim_u64.checked_mul(36).ok_or(MtpRefusal::PlanInvalid)?;
        let loop_bytes = loop_floats
            .checked_mul(4)
            .and_then(|b| b.checked_add((MTP_MAX_BATCH as u64) * 4))
            .ok_or(MtpRefusal::PlanInvalid)?;
        let plan = MtpPlan::compute_with_snapshot(weights.config(), ctx, snapshot_plan)
            .map_err(|_| MtpRefusal::PlanInvalid)?
            .with_extra_scratch("speculative_loop.scratch", loop_bytes)
            .map_err(|_| MtpRefusal::PlanInvalid)?;
        if let Err(InferenceError::OutOfMemoryBudget { requested }) =
            plan.admit(budget, largest_free_block)
        {
            return Err(MtpRefusal::Admission {
                requested_bytes: requested,
            });
        }
        let state = MtpState::new(weights, ctx).map_err(|e| match e {
            InferenceError::OutOfMemoryBudget { requested } => MtpRefusal::Admission {
                requested_bytes: requested,
            },
            _ => MtpRefusal::AllocFailed,
        })?;
        let (snapshot, admission) = SpeculativeSnapshot::try_alloc(snapshot_plan, None, None);
        let Some(snapshot) = snapshot else {
            return Err(MtpRefusal::AllocFailed);
        };
        if !matches!(admission, CheckpointAdmission::Admitted { .. }) {
            return Err(MtpRefusal::AllocFailed);
        }
        let h_len = MTP_MAX_BATCH
            .checked_mul(dim)
            .ok_or(MtpRefusal::PlanInvalid)?;
        let rt = MtpRuntime {
            n_max,
            state,
            snapshot,
            pending_h: alloc_f32_vec(dim)?,
            boundary_h: alloc_f32_vec(dim)?,
            round_h0: alloc_f32_vec(dim)?,
            h_target: alloc_f32_vec(h_len)?,
            h_shift: alloc_f32_vec(h_len)?,
            draft_h: alloc_f32_vec(dim)?,
            verify_argmax: alloc_u32_vec(MTP_MAX_BATCH)?,
            pending_tokens: [0u32; MTP_MAX_BATCH],
            pending_len: 0,
            round_tokens: [0u32; MTP_MAX_BATCH],
            round_processed_len: 0,
            round_base_pos: 0,
            stats: MtpStats::default(),
        };
        self.mtp = Some(rt);
        Ok(())
    }

    /// True when opt-in MTP speculation is enabled for this conversation.
    pub fn mtp_enabled(&self) -> bool {
        self.mtp.is_some()
    }

    /// Configured draft cap when MTP is enabled.
    pub fn mtp_n_max(&self) -> Option<usize> {
        self.mtp.as_ref().map(|rt| rt.n_max)
    }

    /// Per-turn MTP counters (`drafted`, `accepted`, `verify_batches`,
    /// `replays`). Zero when MTP is disabled.
    pub fn mtp_stats(&self) -> MtpStats {
        self.mtp.as_ref().map_or(MtpStats::default(), |rt| rt.stats)
    }

    fn mtp_pending_len(&self) -> usize {
        self.mtp.as_ref().map_or(0, |rt| rt.pending_len)
    }

    fn mtp_pop_pending(&mut self) -> Option<u32> {
        self.mtp.as_mut().and_then(MtpRuntime::pop_pending)
    }

    fn mtp_clear_pending(&mut self) {
        if let Some(rt) = self.mtp.as_mut() {
            rt.clear_pending();
        }
    }

    fn mtp_reset_state(&mut self) {
        if let Some(rt) = self.mtp.as_mut() {
            rt.reset_state();
        }
    }

    fn mtp_rewind_to_boundary(&mut self) {
        let boundary = self.boundary;
        if let Some(rt) = self.mtp.as_mut() {
            if !rt.rewind_to_boundary(boundary) {
                self.mtp = None;
            }
        }
    }

    fn mtp_save_boundary_h(&mut self) {
        if self.boundary == self.session.position() {
            if let Some(rt) = self.mtp.as_mut() {
                rt.save_boundary_h();
            }
        }
    }

    fn mtp_rewind_unreturned(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        if self.mtp_pending_len() == 0 {
            return Ok(());
        }
        let model = self.session.model;
        let Some(weights) = model.mtp_weights() else {
            self.mtp_clear_pending();
            return Ok(());
        };
        let Some(rt) = self.mtp.as_mut() else {
            return Ok(());
        };
        let r = mtp_rewind_pending_impl(&mut self.session, rt, weights, backend, pool, hook);
        self.logits_valid = false;
        r
    }

    fn mtp_decode_one(
        &mut self,
        token: u32,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        if self.mtp.is_none() {
            return self.session.decode(token, backend, pool, hook);
        }
        let model = self.session.model;
        let Some(weights) = model.mtp_weights() else {
            self.mtp = None;
            return self.session.decode(token, backend, pool, hook);
        };
        let Some(rt) = self.mtp.as_mut() else {
            return self.session.decode(token, backend, pool, hook);
        };
        mtp_decode_target(&mut self.session, rt, weights, token, backend, pool, hook)
    }

    fn mtp_speculate_round(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<Option<u32>, InferenceError> {
        if self.mtp_pending_len() != 0 {
            return Ok(None);
        }
        let Some(prev) = self.last_sampled else {
            return Ok(None);
        };
        let model = self.session.model;
        let Some(weights) = model.mtp_weights() else {
            self.mtp = None;
            return Ok(None);
        };
        let dim = weights.config().dim;
        let p = self.session.position();
        let context_len = self.session.context_len();
        let end_turn = self.end_turn;
        let (n_max, aligned) = match self.mtp.as_ref() {
            Some(rt) => (rt.n_max, rt.state.valid_prefix() == p),
            None => return Ok(None),
        };
        if !aligned {
            self.mtp = None;
            return Ok(None);
        }
        if context_len.saturating_sub(p) < 2 {
            return Ok(None);
        }
        let max_k = core::cmp::min(n_max, context_len - p - 1);
        if max_k == 0 {
            return Ok(None);
        }

        let mut draft_tokens = [0u32; MTP_MAX_BATCH];
        let mut k = 0usize;
        let mut tok_in = prev;
        let mut pos = p;
        let mut cancelled = false;
        let mut draft_failed = false;
        {
            let Some(rt) = self.mtp.as_mut() else {
                return Ok(None);
            };
            rt.round_h0[..dim].copy_from_slice(&rt.pending_h[..dim]);
            rt.state.abort_drafts();
            for (i, slot) in draft_tokens.iter_mut().enumerate().take(max_k) {
                let res = {
                    let exec: CpuExecutor<'_, dyn Backend> =
                        CpuExecutor::new(backend, &self.session.counters);
                    let MtpRuntime {
                        state,
                        pending_h,
                        draft_h,
                        ..
                    } = &mut *rt;
                    state.draft_step(
                        weights,
                        tok_in,
                        &pending_h[..dim],
                        pos,
                        &exec,
                        pool,
                        hook,
                        &mut draft_h[..dim],
                    )
                };
                match res {
                    Ok(d) => {
                        rt.pending_h[..dim].copy_from_slice(&rt.draft_h[..dim]);
                        *slot = d;
                        k = i + 1;
                        rt.stats.drafted = rt.stats.drafted.saturating_add(1);
                        if is_terminal_token(end_turn, d) {
                            break;
                        }
                        tok_in = d;
                        pos += 1;
                    }
                    Err(InferenceError::Cancelled) => {
                        cancelled = true;
                        break;
                    }
                    Err(_) => {
                        draft_failed = true;
                        break;
                    }
                }
            }
            if cancelled || draft_failed || k == 0 {
                rt.state.abort_drafts();
                rt.pending_h[..dim].copy_from_slice(&rt.round_h0[..dim]);
            }
        }
        if cancelled {
            return Err(InferenceError::Cancelled);
        }
        if draft_failed || k == 0 {
            return Ok(None);
        }

        // Verification batch: [prev, draft0..draft_{k-1}], k+1 <= 16 tokens.
        let n_verify = k + 1;
        let captured = match self.mtp.as_mut() {
            Some(rt) => rt.snapshot.capture(&self.session),
            None => false,
        };
        if !captured {
            let Some(rt) = self.mtp.as_mut() else {
                return Ok(None);
            };
            rt.state.abort_drafts();
            rt.pending_h[..dim].copy_from_slice(&rt.round_h0[..dim]);
            return Ok(None);
        }
        let mut verify_tokens = [0u32; MTP_MAX_BATCH];
        verify_tokens[0] = prev;
        verify_tokens[1..n_verify].copy_from_slice(&draft_tokens[..k]);
        {
            let Some(rt) = self.mtp.as_mut() else {
                return Ok(None);
            };
            let MtpRuntime {
                h_target,
                verify_argmax,
                ..
            } = &mut *rt;
            let vres = self.session.verify_batch(
                &verify_tokens[..n_verify],
                backend,
                pool,
                hook,
                &mut h_target[..n_verify * dim],
                &mut verify_argmax[..n_verify],
            );
            if let Err(e) = vres {
                rt.state.abort_drafts();
                rt.pending_h[..dim].copy_from_slice(&rt.round_h0[..dim]);
                return Err(e);
            }
        }

        // Greedy acceptance with stop at the configured end-of-turn token.
        let Some(rt) = self.mtp.as_mut() else {
            return Ok(None);
        };
        let (r, c, matched) = {
            let mut r = 0usize;
            let mut matched = 0u64;
            loop {
                if r == k {
                    break (r, rt.verify_argmax[k], matched);
                }
                let d = draft_tokens[r];
                let g = rt.verify_argmax[r];
                if d != g {
                    break (r, g, matched);
                }
                matched = matched.saturating_add(1);
                if is_terminal_token(end_turn, d) {
                    break (r, d, matched);
                }
                r += 1;
            }
        };
        let m = r + 1;
        // Processed target tokens [prev, drafts 0..r-1] and emitted tokens
        // [drafts 0..r-1, c] both have length m = r + 1.
        let mut round_tokens = [0u32; MTP_MAX_BATCH];
        round_tokens[0] = prev;
        if r > 0 {
            round_tokens[1..m].copy_from_slice(&draft_tokens[..r]);
        }
        let mut out_tokens = [0u32; MTP_MAX_BATCH];
        if r > 0 {
            out_tokens[..r].copy_from_slice(&draft_tokens[..r]);
        }
        out_tokens[r] = c;
        {
            let MtpRuntime {
                round_tokens: rt_round,
                round_processed_len,
                round_base_pos,
                verify_argmax: _,
                stats,
                ..
            } = rt;
            rt_round[..m].copy_from_slice(&round_tokens[..m]);
            *round_processed_len = m;
            *round_base_pos = p;
            stats.verify_batches = stats.verify_batches.saturating_add(1);
            stats.accepted = stats.accepted.saturating_add(matched);
        }
        let full_accept = r == k;
        if full_accept {
            let catch = mtp_catch_up_full(
                &mut self.session,
                rt,
                weights,
                &round_tokens[..m],
                backend,
                pool,
                hook,
            );
            if let Err(e) = catch {
                rt.state.abort_drafts();
                return Err(e);
            }
        } else {
            if !rt.snapshot.restore(&mut self.session) {
                return Err(invalid_config("mtp snapshot restore"));
            }
            rt.state.rewind_to(p)?;
            mtp_replay_prefix(
                &mut self.session,
                rt,
                weights,
                &round_tokens[..m],
                backend,
                pool,
                hook,
            )?;
        }
        let m_pending = m - 1;
        {
            let MtpRuntime {
                pending_tokens,
                pending_len,
                ..
            } = rt;
            if m_pending > 0 {
                pending_tokens[..m_pending].copy_from_slice(&out_tokens[1..m]);
            }
            *pending_len = m_pending;
        }
        self.last_sampled = Some(out_tokens[0]);
        self.assistant_sampled += 1;
        self.logits_valid = full_accept;
        Ok(Some(out_tokens[0]))
    }

    /// One-shot outcome of the last rollback/cancellation recovery event:
    /// `Some(Recovered)` when committed history was kept, `Some(Reset)` when
    /// the conversation had to be reset and history dropped, `None` when no
    /// recovery event happened (or the explicit `reset` was called).
    pub fn take_recovery(&mut self) -> Option<Recovery> {
        self.recovery.take()
    }

    /// Frees the snapshot of a conversation without a token; it holds nothing
    /// then. [`Conversation::enable_checkpoint`] brings it back. Returns
    /// whether there was one to free.
    pub fn release_empty_checkpoint(&mut self) -> bool {
        self.session.position() == 0
            && self.queued.is_empty()
            && self.template_history.is_empty()
            && self.checkpoint.take().is_some()
    }

    /// True when a Qwen3.5 checkpoint snapshot is currently admitted.
    pub fn has_checkpoint(&self) -> bool {
        self.checkpoint.is_some()
    }

    /// Actual checkpoint snapshot bytes `(recurrent, conv)` for the ledger
    /// (zero when no checkpoint is admitted or for Llama). Report under
    /// `RecurrentState` + `ConvHistory` (phase 20 D2 decision 2).
    pub fn checkpoint_memory_bytes(&self) -> (u64, u64) {
        self.checkpoint
            .as_ref()
            .map(RecurrentCheckpoint::memory_bytes)
            .unwrap_or((0, 0))
    }

    /// Captures the current session state as the new turn-boundary checkpoint.
    /// No-op for Llama or when the checkpoint was refused.
    fn refresh_checkpoint(&mut self, is_template_boundary: bool) {
        self.mtp_save_boundary_h();
        let Some(cp) = self.checkpoint.as_mut() else {
            self.checkpoint_is_template = false;
            return;
        };
        if cp.capture(&self.session) {
            self.checkpoint_is_template = is_template_boundary;
        } else {
            self.checkpoint = None;
            self.checkpoint_is_template = false;
        }
    }

    /// Selects how earlier turns are kept (default
    /// [`ThinkingHistory::RetainGenerated`]). Takes effect at the next
    /// [`Self::begin_user_turn`]; switching to `TemplateCompatible` replays
    /// the recorded history then.
    pub fn set_thinking_history(&mut self, policy: ThinkingHistory) {
        self.history_policy = policy;
    }
    pub fn thinking_history(&self) -> ThinkingHistory {
        self.history_policy
    }

    /// Records how the turn just committed (by `finish_turn` or a partial
    /// `cancel`) appears in a template-rendered history, e.g.
    /// [`crate::chat::qwen35_history_turn_tokens`]. Frontends call it after
    /// every commit under both policies so a later switch to
    /// `TemplateCompatible` has the whole history. The KV state no longer
    /// equals the rendered history afterwards (generated turns carry their
    /// think block), so the next `TemplateCompatible` turn replays it.
    ///
    /// A record while earlier committed tokens have no template copy (a
    /// restored conversation) marks the history incomplete instead: no
    /// replay happens until [`Self::reset`].
    pub fn record_template_turn(&mut self, ids: &[u32]) -> Result<(), InferenceError> {
        if self.template_incomplete {
            return Ok(());
        }
        if self.template_history.is_empty() && self.turn_base > 0 {
            self.template_incomplete = true;
            return Ok(());
        }
        self.template_history
            .try_reserve(ids.len())
            .map_err(|_| InferenceError::AllocFailed)?;
        self.template_history.extend_from_slice(ids);
        self.kv_is_template = false;
        Ok(())
    }

    /// False when the recorded template history does not cover the whole
    /// conversation (see [`Self::record_template_turn`]); no replay then.
    pub fn template_history_complete(&self) -> bool {
        !self.template_incomplete
    }

    /// Says that earlier turns have no template copy, so none is replayed
    /// until [`Self::reset`].
    pub fn mark_template_history_incomplete(&mut self) {
        self.template_history.clear();
        self.template_incomplete = true;
    }

    /// Template-rendered history recorded so far.
    pub fn template_history(&self) -> &[u32] {
        &self.template_history
    }

    /// Tokens re-prefilled to replay the template-rendered history at the
    /// start of the current or last turn (0 without a replay). These tokens
    /// are part of that turn's prefill, so its prefill time includes them.
    pub fn last_replay_tokens(&self) -> usize {
        self.last_replay_tokens
    }

    /// True (once) if a discarded turn forced a full reset because the
    /// session could not rewind to the last turn boundary: callers that keep
    /// their own copy of the history must clear it.
    pub fn take_history_dropped(&mut self) -> bool {
        core::mem::take(&mut self.history_dropped)
    }

    /// Convenience constructor deriving the end-of-turn token from the chat
    /// template and sizing the sampler from the model vocabulary.
    pub fn with_template(
        session: Session<'m, 'a>,
        backend: &'b dyn Backend,
        pool: &'p dyn WorkerPool,
        config: SamplerConfig,
        tpl: ChatTemplate,
        tokenizer: &Tokenizer,
    ) -> Self {
        let sampler = Sampler::new(config, session.vocab_size());
        let end_turn = end_of_turn_token(tpl, tokenizer);
        Self::new(session, backend, pool, sampler, end_turn)
    }

    /// [`Session::resize_context`] for a conversation without a token.
    pub fn resize_context(
        &mut self,
        context_len: usize,
        max_bytes: u64,
    ) -> Result<(), InferenceError> {
        if !self.queued.is_empty() || !self.template_history.is_empty() || self.mtp.is_some() {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "context_len",
            )));
        }
        // The empty snapshot may lie where the cache has to go.
        let released = self.release_empty_checkpoint();
        let resized = self.session.resize_context(context_len, max_bytes);
        if released {
            let _ = self.enable_checkpoint(None, None);
        }
        resized
    }

    /// [`Session::set_media`] for the queued turn: `offset` counts from its
    /// first token.
    pub fn set_media(&mut self, offset: usize, rows: Vec<f32>) -> Result<(), InferenceError> {
        let at = self.session.position().saturating_add(offset);
        self.session.set_media(at, rows)
    }
    pub fn clear_media(&mut self) {
        self.session.clear_media();
    }
    pub fn session(&self) -> &Session<'m, 'a> {
        &self.session
    }
    /// The session between turns, for saving or restoring its state. `None`
    /// during a turn.
    pub fn idle_session_mut(&mut self) -> Option<&mut Session<'m, 'a>> {
        let idle = !self.in_turn() && self.last_sampled.is_none();
        idle.then_some(&mut self.session)
    }
    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }
    /// KV tokens currently held (including the uncommitted current turn).
    pub fn position(&self) -> usize {
        self.session.position()
    }
    /// KV position of the last committed turn boundary.
    pub fn boundary(&self) -> usize {
        self.boundary
    }
    pub fn context_len(&self) -> usize {
        self.session.context_len()
    }
    /// Sets the end-of-turn token appended by `finish_turn` (template change
    /// before the first turn).
    pub fn set_end_turn_token(&mut self, end_turn: Option<u32>) {
        self.end_turn = end_turn;
    }
    /// Tokens decoded after the end-of-turn token whenever a turn is
    /// committed (see [`crate::chat::qwen35_end_turn_suffix`]).
    pub fn set_end_turn_suffix(&mut self, suffix: &[u32]) {
        self.turn_suffix.clear();
        self.turn_suffix.extend_from_slice(suffix);
    }
    /// Tokens to decode before the end-of-turn token if the current turn is
    /// committed now (finish or partial cancel). Frontends set this when a
    /// thinking turn stops inside its reasoning, so the committed history
    /// never holds an unterminated `<think>` block. Reset by every new turn.
    pub fn set_turn_close(&mut self, close: &[u32]) {
        self.turn_close.clear();
        self.turn_close.extend_from_slice(close);
    }
    /// The tokens a commit appends after the turn's visible tokens: the last
    /// sampled token unless it is the end-of-turn token, the close tokens,
    /// the end-of-turn token and the suffix. Frontends that mirror the
    /// history (TUI reconfigure replay) use this to stay in KV order.
    pub fn commit_tail(&self) -> Vec<u32> {
        let mut tail = Vec::new();
        if let Some(tok) = self.last_sampled {
            // A sampled end-of-turn token is re-emitted after the close
            // tokens below rather than before them.
            if Some(tok) != self.end_turn {
                tail.push(tok);
            }
        }
        tail.extend_from_slice(&self.turn_close);
        if let Some(end) = self.end_turn {
            tail.push(end);
            tail.extend_from_slice(&self.turn_suffix);
        }
        tail
    }
    /// Number of user-turn tokens still waiting to be prefilled.
    pub fn pending_prefill_len(&self) -> usize {
        self.queued.len().saturating_sub(self.queued_pos)
    }
    pub fn has_pending_prefill(&self) -> bool {
        self.queued_pos < self.queued.len()
    }
    /// True between `begin_user_turn` and `finish_turn`/`cancel`.
    pub fn in_turn(&self) -> bool {
        !self.queued.is_empty()
    }

    /// Holds the reply of the queued turn to `constraint`, until the turn is
    /// committed, rolled back or reset. `false`, and nothing held, without a
    /// turn.
    ///
    /// The turn's tokens come from [`Self::decode_step_with_text`]; the other
    /// decode steps refuse it. Speculative decoding is off for it.
    pub fn set_constraint(&mut self, constraint: Option<Box<dyn ByteConstraint>>) -> bool {
        self.recent.clear();
        if constraint.is_some() && !self.in_turn() {
            self.constraint = None;
            return false;
        }
        self.constraint = constraint;
        true
    }

    /// Whether the current turn is held to a form.
    pub fn is_constrained(&self) -> bool {
        self.constraint.is_some()
    }

    fn clear_after_rollback(&mut self) {
        self.constraint = None;
        self.queued.clear();
        self.queued_pos = 0;
        self.last_sampled = None;
        self.logits_valid = false;
        self.assistant_sampled = 0;
        self.turn_close.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        if let Some(rt) = self.mtp.as_mut() {
            rt.clear_pending();
        }
        // After a replayed turn is rolled back the state is empty while the
        // recorded history is not: replay again next time.
        if self.boundary == 0 && !self.template_history.is_empty() {
            self.kv_is_template = false;
        }
    }

    fn rollback(&mut self) {
        if self.session.position() != self.boundary {
            if self.session.truncate(self.boundary) {
                // Rewindable Llama path: unchanged.
                self.clear_after_rollback();
                self.recovery = Some(Recovery::Recovered);
                return;
            }
            let restored = match self.checkpoint.as_ref() {
                Some(cp) if cp.boundary() == self.boundary => cp.restore(&mut self.session),
                _ => false,
            };
            if restored {
                let template_boundary = self.checkpoint_is_template
                    && self.boundary == self.template_history.len()
                    && !self.template_history.is_empty();
                self.clear_after_rollback();
                self.mtp_rewind_to_boundary();
                if template_boundary {
                    // The snapshot is the replayed committed template history:
                    // its KV/recurrent state is current again.
                    self.kv_is_template = true;
                }
                self.recovery = Some(Recovery::Recovered);
                return;
            }
            // The session cannot rewind (recurrent state) and no valid
            // checkpoint is available (refused, allocation failed, or the
            // snapshot does not match this boundary): keeping the discarded
            // tokens in the model state would be wrong. Start over instead.
            // Under TemplateCompatible the recorded history is replayed at
            // the next turn anyway, so it survives the reset.
            let keep = self.history_policy == ThinkingHistory::TemplateCompatible
                && !self.template_incomplete;
            let history = if keep {
                core::mem::take(&mut self.template_history)
            } else {
                Vec::new()
            };
            self.reset();
            if keep && !history.is_empty() {
                self.template_history = history;
                self.kv_is_template = false;
                self.checkpoint_is_template = false;
                self.recovery = Some(Recovery::Recovered);
            } else {
                self.history_dropped = true;
                self.recovery = Some(Recovery::Reset);
            }
            return;
        }
        self.clear_after_rollback();
        self.mtp_rewind_to_boundary();
        // Nothing to rewind (for example a second `discard_turn` after an
        // error path already rolled back): never mask a prior Reset outcome.
        if self.recovery.is_none() {
            self.recovery = Some(Recovery::Recovered);
        }
    }

    /// Starts a new user turn with the already-formatted `ids` (see
    /// [`crate::chat::user_turn_tokens`]). Any uncommitted in-progress turn
    /// is rolled back first. Rejects empty input and out-of-range ids
    /// without changing the session.
    pub fn begin_user_turn(&mut self, ids: &[u32]) -> Result<(), InferenceError> {
        if ids.is_empty() {
            return Err(InferenceError::EmptyInput);
        }
        let vocab = self.session.vocab_size() as u32;
        for &id in ids {
            if id >= vocab {
                return Err(InferenceError::TokenOutOfRange(id));
            }
        }
        let replay = self.history_policy == ThinkingHistory::TemplateCompatible
            && !self.kv_is_template
            && !self.template_incomplete;
        let replay_len = if replay {
            self.template_history.len()
        } else {
            0
        };
        // Reserve before mutating state so an allocation failure leaves the
        // in-progress turn untouched and returns a typed error.
        self.queued
            .try_reserve(ids.len().saturating_add(replay_len))
            .map_err(|_| InferenceError::AllocFailed)?;
        if self.in_turn() || self.last_sampled.is_some() {
            self.rollback();
        }
        self.constraint = None;
        self.turn_close.clear();
        self.queued.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        if replay {
            // The model state holds generated turns (with think blocks):
            // start over and prefill the template-rendered history ahead of
            // the new turn. The checkpoint re-anchors to empty position 0;
            // once the template prefix prefill completes it is refreshed to
            // the committed template boundary. A rollback before that
            // rewinds to position 0, so the history is replayed again.
            self.session.reset();
            self.mtp_reset_state();
            self.boundary = 0;
            self.queued.extend_from_slice(&self.template_history);
            self.kv_is_template = true;
            self.replay_remaining = replay_len;
            self.replay_in_progress = true;
            if let Some(cp) = self.checkpoint.as_mut() {
                cp.anchor_empty(0);
            }
            self.checkpoint_is_template = false;
        }
        self.last_replay_tokens = replay_len;
        self.turn_base = self.boundary;
        self.queued.extend_from_slice(ids);
        self.queued_pos = 0;
        self.last_sampled = None;
        self.logits_valid = false;
        self.assistant_sampled = 0;
        if let Some(rt) = self.mtp.as_mut() {
            rt.stats = MtpStats::default();
            rt.clear_pending();
        }
        Ok(())
    }

    /// Prefills at most `max_chunk` queued user-turn tokens. Returns the
    /// number prefilled (0 when nothing is pending). If the remaining queued
    /// tokens do not fit in the KV cache, the partial turn is rolled back to
    /// the last committed boundary and `ContextExhausted` is returned.
    pub fn prefill_step(&mut self, max_chunk: usize) -> Result<usize, InferenceError> {
        self.prefill_step_with_hook(max_chunk, &mut NoHook)
    }

    /// Prefills using the conversation's backend and a cancellable layer hook.
    pub fn prefill_step_with_hook(
        &mut self,
        max_chunk: usize,
        hook: &mut dyn StepHook,
    ) -> Result<usize, InferenceError> {
        self.prefill_step_inner(max_chunk, self.backend, self.pool, hook)
    }

    /// [`Self::prefill_step_with`] with a cancellable layer hook.
    pub fn prefill_step_with_pool_hook(
        &mut self,
        max_chunk: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<usize, InferenceError> {
        self.prefill_step_inner(max_chunk, backend, pool, hook)
    }

    /// Like [`Self::prefill_step`], but uses the supplied backend/pool
    /// (allows an engine to pass a worker-limited pool per call).
    pub fn prefill_step_with(
        &mut self,
        max_chunk: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<usize, InferenceError> {
        self.prefill_step_inner(max_chunk, backend, pool, &mut NoHook)
    }

    fn prefill_step_inner(
        &mut self,
        max_chunk: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<usize, InferenceError> {
        let remaining = self.queued.len().saturating_sub(self.queued_pos);
        if remaining == 0 || max_chunk == 0 {
            return Ok(0);
        }
        let available = self
            .session
            .context_len()
            .saturating_sub(self.session.position());
        if remaining > available {
            self.rollback();
            return Err(InferenceError::ContextExhausted);
        }
        let mut chunk = core::cmp::min(max_chunk, remaining);
        // Stop exactly at the end of a TemplateCompatible replay prefix so
        // the committed template history has its own turn-boundary snapshot
        // before any uncommitted user token is applied.
        if self.replay_remaining > 0 {
            chunk = core::cmp::min(chunk, self.replay_remaining);
        }
        let start = self.queued_pos;
        let end = start + chunk;
        // Only the end of the queue needs the scores of the next token.
        let last = end == self.queued.len();
        let result = if self.mtp.is_some() {
            self.prefill_mtp_range(start, end, backend, pool, hook)
        } else {
            self.session.set_prompt_rest(self.queued.len() - end);
            self.session
                .prefill_part(&self.queued[start..end], last, backend, pool, hook)
        };
        match result {
            Ok(()) => {
                self.queued_pos = end;
                self.logits_valid = last;
                if self.replay_remaining > 0 {
                    self.replay_remaining -= chunk;
                    if self.replay_remaining == 0 {
                        // The committed template history is now replayed in
                        // the model state: snapshot it as a turn boundary.
                        self.boundary = self.session.position();
                        self.kv_is_template = true;
                        self.refresh_checkpoint(true);
                    }
                } else if self.replay_in_progress {
                    // Uncommitted user tokens of a replay turn are being
                    // applied beyond the committed template boundary.
                    self.kv_is_template = false;
                }
                Ok(chunk)
            }
            Err(e) => {
                self.rollback();
                Err(e)
            }
        }
    }

    fn prefill_mtp_range(
        &mut self,
        start: usize,
        end: usize,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        let model = self.session.model;
        let Some(weights) = model.mtp_weights() else {
            return Err(invalid_config("mtp weights missing"));
        };
        let total = end - start;
        let mut done = 0usize;
        while done < total {
            let n = core::cmp::min(MTP_MAX_BATCH, total - done);
            let mut sub = [0u32; MTP_MAX_BATCH];
            sub[..n].copy_from_slice(&self.queued[start + done..start + done + n]);
            let last = done + n == total;
            let Some(rt) = self.mtp.as_mut() else {
                return Err(invalid_config("mtp state missing"));
            };
            mtp_prefill_chunk(
                &mut self.session,
                rt,
                weights,
                &sub[..n],
                last,
                backend,
                pool,
                hook,
            )?;
            done += n;
        }
        Ok(())
    }

    /// Samples the next token from the current logits (greedy or configured
    /// sampler). The previously returned token is decoded into the KV first.
    /// Must be called only after the queued user turn is fully prefilled.
    /// Context exhaustion rolls the turn back to the committed boundary.
    pub fn decode_step(&mut self) -> Result<u32, InferenceError> {
        self.decode_step_with_hook(&mut NoHook)
    }

    /// Decodes with a cancellable layer hook, rolling back the turn on cancellation.
    pub fn decode_step_with_hook(
        &mut self,
        hook: &mut dyn StepHook,
    ) -> Result<u32, InferenceError> {
        self.decode_step_inner(self.backend, self.pool, hook, None)
    }

    /// [`Self::decode_step_with`] with a cancellable layer hook.
    pub fn decode_step_with_pool_hook(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<u32, InferenceError> {
        self.decode_step_inner(backend, pool, hook, None)
    }

    /// [`Self::decode_step_with_pool_hook`] for a turn that may be held to a
    /// form ([`Self::set_constraint`]); without one it does the same.
    ///
    /// With one the token is one whose bytes it allows, or an end token where
    /// it may end. A turn with no such token, or that repeats itself, is
    /// rolled back with [`NO_ALLOWED_TOKEN`] or [`REPEATING_REPLY`].
    pub fn decode_step_with_text(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
        text: &dyn TokenText,
    ) -> Result<u32, InferenceError> {
        self.decode_step_inner(backend, pool, hook, Some(text))
    }

    /// Like [`Self::decode_step`], but uses the supplied backend/pool.
    /// Refuses to sample stale logits after a rollback or before a prefill
    /// has produced fresh logits (`EmptyInput`).
    pub fn decode_step_with(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<u32, InferenceError> {
        self.decode_step_inner(backend, pool, &mut NoHook, None)
    }

    fn decode_step_inner(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
        text: Option<&dyn TokenText>,
    ) -> Result<u32, InferenceError> {
        if self.queued.is_empty() || self.has_pending_prefill() {
            return Err(InferenceError::EmptyInput);
        }
        if self.constraint.is_some() && text.is_none() {
            return Err(invalid_config("a constrained turn needs the tokens' text"));
        }
        if self.mtp_pending_len() > 0 {
            if let Some(tok) = self.mtp_pop_pending() {
                self.last_sampled = Some(tok);
                self.assistant_sampled += 1;
                return Ok(tok);
            }
        }
        if !self.logits_valid && self.last_sampled.is_none() {
            return Err(InferenceError::EmptyInput);
        }
        if self.mtp.is_some()
            && self.constraint.is_none()
            && self.last_sampled.is_some()
            && sampler_is_greedy(&self.sampler)
        {
            match self.mtp_speculate_round(backend, pool, hook) {
                Ok(Some(tok)) => return Ok(tok),
                Ok(None) => {}
                Err(e) => {
                    self.rollback();
                    return Err(e);
                }
            }
        }
        if let Some(prev) = self.last_sampled.take() {
            if let Err(e) = self.mtp_decode_one(prev, backend, pool, hook) {
                if decode_error_rolls_back(&e) {
                    self.rollback();
                }
                return Err(e);
            }
            self.logits_valid = true;
        }
        let next = match text {
            Some(text) if self.constraint.is_some() => self.sample_held(text)?,
            _ => self.sampler.sample(self.session.logits()),
        };
        self.last_sampled = Some(next);
        self.assistant_sampled += 1;
        Ok(next)
    }

    /// The next token of a constrained turn.
    fn sample_held(&mut self, text: &dyn TokenText) -> Result<u32, InferenceError> {
        let Some(constraint) = self.constraint.as_mut() else {
            return Ok(self.sampler.sample(self.session.logits()));
        };
        let logits = self.session.logits();
        let end_turn = self.end_turn;
        let is_end = |id: u32| end_turn == Some(id) || text.ends_reply(id);
        let piece = &mut self.piece;
        // The likelier end token, without a search.
        let end_token = || {
            let ends = (0..logits.len() as u32).filter(|&id| is_end(id));
            ends.max_by(|&a, &b| logits[a as usize].total_cmp(&logits[b as usize]))
        };
        let next = if constraint.must_end() {
            end_token().filter(|_| constraint.may_end())
        } else {
            let may_end = constraint.may_end();
            self.sampler
                .sample_constrained(logits, &mut |id| {
                    if is_end(id) {
                        return may_end;
                    }
                    piece.clear();
                    text.token_bytes(id, piece);
                    !piece.is_empty() && constraint.allows(piece)
                })
                .or_else(|| end_token().filter(|_| may_end))
        };
        let Some(next) = next else {
            self.rollback();
            return Err(invalid_config(NO_ALLOWED_TOKEN));
        };
        if !is_end(next) {
            piece.clear();
            text.token_bytes(next, piece);
            constraint.accept(piece);
            let tail = &piece[piece.len().saturating_sub(REPEAT_WINDOW)..];
            let excess = (self.recent.len() + tail.len()).saturating_sub(REPEAT_WINDOW);
            self.recent.drain(..excess);
            self.recent.extend_from_slice(tail);
            if repeats(&self.recent) {
                self.rollback();
                return Err(invalid_config(REPEATING_REPLY));
            }
        }
        Ok(next)
    }

    /// Commits the current turn. The last sampled token (if not yet in the
    /// KV) is decoded, then the template's end-of-turn token is appended
    /// when the model stopped on EOS or the token limit. A token equal to
    /// the end-of-turn token is never duplicated. Context exhaustion rolls
    /// the uncommitted turn back and returns `ContextExhausted`.
    pub fn finish_turn(&mut self) -> Result<(), InferenceError> {
        self.finish_turn_with_hook(&mut NoHook)
    }

    /// Commits a turn using a cancellable layer hook for its final decode steps.
    pub fn finish_turn_with_hook(&mut self, hook: &mut dyn StepHook) -> Result<(), InferenceError> {
        self.finish_turn_inner(self.backend, self.pool, hook)
    }

    /// Like [`Self::finish_turn`], but uses the supplied backend/pool.
    pub fn finish_turn_with(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<(), InferenceError> {
        self.finish_turn_inner(backend, pool, &mut NoHook)
    }

    fn finish_turn_inner(
        &mut self,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn StepHook,
    ) -> Result<(), InferenceError> {
        if self.queued.is_empty() {
            return Ok(());
        }
        if self.has_pending_prefill() {
            self.rollback();
            return Ok(());
        }
        if self.mtp_pending_len() > 0 {
            if let Err(e) = self.mtp_rewind_unreturned(backend, pool, hook) {
                self.rollback();
                return Err(e);
            }
        }
        for tok in self.commit_tail() {
            if let Err(e) = self.mtp_decode_one(tok, backend, pool, hook) {
                if decode_error_rolls_back(&e) {
                    self.rollback();
                }
                return Err(e);
            }
        }
        self.last_sampled = None;
        self.constraint = None;
        self.boundary = self.session.position();
        self.queued.clear();
        self.queued_pos = 0;
        self.assistant_sampled = 0;
        self.turn_close.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        self.refresh_checkpoint(false);
        Ok(())
    }

    /// Stops the current turn.
    ///
    /// * Prefill phase / no assistant token sampled: rolls the whole turn
    ///   back to the last committed boundary ([`CancelOutcome::RolledBack`]).
    /// * Decode phase with >= 1 assistant token generated: commits the
    ///   partial turn (the visible assistant text stays in the KV cache) and
    ///   appends the template end-of-turn token. If that token does not fit
    ///   in the context, the turn is rolled back instead.
    pub fn cancel(&mut self) -> CancelOutcome {
        if self.queued.is_empty() {
            return CancelOutcome::RolledBack;
        }
        if self.has_pending_prefill() || self.assistant_sampled == 0 {
            self.rollback();
            return CancelOutcome::RolledBack;
        }
        let assistant_tokens = self.assistant_sampled;
        if self.mtp_pending_len() > 0 {
            let backend = self.backend;
            let pool = self.pool;
            if self
                .mtp_rewind_unreturned(backend, pool, &mut NoHook)
                .is_err()
            {
                self.rollback();
                return CancelOutcome::RolledBack;
            }
        }
        for tok in self.commit_tail() {
            let backend = self.backend;
            let pool = self.pool;
            if self
                .mtp_decode_one(tok, backend, pool, &mut NoHook)
                .is_err()
            {
                // The partial assistant text plus the required closing
                // tokens does not fit; keep only the previous boundary.
                self.rollback();
                return CancelOutcome::RolledBack;
            }
        }
        self.last_sampled = None;
        self.constraint = None;
        self.boundary = self.session.position();
        self.queued.clear();
        self.queued_pos = 0;
        self.assistant_sampled = 0;
        self.turn_close.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        self.logits_valid = true;
        self.refresh_checkpoint(false);
        self.recovery = Some(Recovery::Recovered);
        CancelOutcome::CommittedPartial { assistant_tokens }
    }

    /// Ends a reply where the model state is, without decoding anything: the
    /// turn's applied tokens become the committed boundary, and the returned
    /// [`Self::commit_tail`] still has to be prefilled, ahead of the next
    /// turn. For a stop that must not spend a token time or more.
    ///
    /// `None`, with nothing changed, without a sampled reply, with a prompt or
    /// speculative tokens pending, or if the tail would not fit the context.
    pub fn commit_deferred(&mut self) -> Option<Vec<u32>> {
        if self.queued.is_empty()
            || self.has_pending_prefill()
            || self.assistant_sampled == 0
            || self.mtp_pending_len() > 0
        {
            return None;
        }
        let tail = self.commit_tail();
        if self.session.position().saturating_add(tail.len()) > self.session.context_len() {
            return None;
        }
        self.last_sampled = None;
        self.constraint = None;
        self.boundary = self.session.position();
        self.queued.clear();
        self.queued_pos = 0;
        self.assistant_sampled = 0;
        self.turn_close.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        self.logits_valid = false;
        self.refresh_checkpoint(false);
        self.recovery = Some(Recovery::Recovered);
        Some(tail)
    }

    /// A copy of the conversation's state between turns; `None` during one, or
    /// if there is no memory for it.
    pub fn park(&self) -> Option<ParkedState> {
        let between = !self.in_turn() && self.last_sampled.is_none() && self.mtp.is_none();
        if !between || self.boundary != self.session.position() {
            return None;
        }
        self.session.park().ok()
    }

    /// Puts a copy of this model's state in place of the empty conversation,
    /// as its committed turns. `false` leaves the model state empty.
    pub fn unpark(&mut self, parked: &ParkedState) -> bool {
        if self.in_turn() || self.mtp.is_some() || self.session.position() != 0 {
            return false;
        }
        let done = self.session.unpark(parked);
        self.boundary = self.session.position();
        self.turn_base = self.boundary;
        self.logits_valid = false;
        self.kv_is_template = false;
        if done {
            self.refresh_checkpoint(false);
        }
        done
    }

    /// Explicitly discards the current uncommitted turn (rollback), used by
    /// engine error paths that must never commit partial output.
    pub fn discard_turn(&mut self) {
        self.rollback();
    }

    /// Clears the conversation (including the recorded template history)
    /// and resets the KV cache to position 0. An explicit user reset is not
    /// a recovery event; it clears any pending [`Recovery`] outcome.
    pub fn reset(&mut self) {
        self.template_history.clear();
        self.kv_is_template = true;
        self.template_incomplete = false;
        self.turn_base = 0;
        self.last_replay_tokens = 0;
        self.session.reset();
        self.mtp_reset_state();
        self.constraint = None;
        self.queued.clear();
        self.queued_pos = 0;
        self.boundary = 0;
        self.last_sampled = None;
        self.logits_valid = false;
        self.assistant_sampled = 0;
        self.turn_close.clear();
        self.replay_remaining = 0;
        self.replay_in_progress = false;
        self.checkpoint_is_template = false;
        if let Some(cp) = self.checkpoint.as_mut() {
            cp.anchor_empty(0);
        }
        self.recovery = None;
    }
}

/// Phase 20 D2 measurements for the recurrent-checkpoint design
/// (`docs/phase20/recurrent-checkpoints.md`). Ignored by default; run with:
///
/// ```sh
/// cargo test -p inference-core --release --lib measure_recurrent_checkpoint_cost \
///   -- --ignored --nocapture
/// ```
#[cfg(test)]
mod measurement {
    extern crate std;

    use super::*;
    use crate::memory::{
        fill_session_memory, CONV_HISTORY, KV_CACHE, LEDGER_LEN, RECURRENT_STATE, SCRATCH,
    };
    use crate::{Model, SessionOptions};
    use model_format::{Gguf, Limits};
    use platform_api::InlinePool;
    use std::path::PathBuf;
    use std::time::Instant;

    fn model_path() -> Option<PathBuf> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        [
            root.join("models/qwen3.5-0.8b-q4_0.gguf"),
            root.join("tools/models/.cache/models/qwen3.5-0.8b-q4_0.gguf"),
        ]
        .into_iter()
        .find(|p| p.exists())
    }

    fn median(mut xs: Vec<f64>) -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        xs[xs.len() / 2]
    }

    #[test]
    #[ignore = "measurement: needs the real Qwen3.5 0.8B model and --release"]
    fn measure_recurrent_checkpoint_cost() {
        use platform_api::CpuFeatures;

        let Some(path) = model_path() else {
            std::println!("skip: qwen3.5-0.8b-q4_0.gguf not found");
            return;
        };
        // Repack Q4_0 -> Q4_0x4 as the hosted CLI does on DotProd hosts.
        let bytes: &'static mut [u8] =
            std::boxed::Box::leak(std::fs::read(&path).unwrap().into_boxed_slice());
        let t0 = Instant::now();
        let proof =
            crate::repack_q4_0x4(&mut [&mut bytes[..]], &Limits::default(), &mut || true).unwrap();
        let gguf = Gguf::parse(&bytes[..], &Limits::default()).unwrap();
        let mut model = Model::load(&gguf).unwrap();
        model.adopt_q4_0x4(&proof).unwrap();
        std::println!(
            "host=macOS/arm64 backend=aarch64 model=qwen3.5-0.8b-q4_0.gguf \
             repacked=true repack_ms={} weight_bytes={}",
            t0.elapsed().as_millis(),
            model.weight_bytes()
        );

        let features = CpuFeatures {
            neon: cfg!(target_arch = "aarch64"),
            fp16: cfg!(target_arch = "aarch64"),
            dotprod: cfg!(target_arch = "aarch64"),
            i8mm: false,
            sve: false,
        };
        let backend = backend_aarch64::Aarch64::new(features);
        let pool = InlinePool;

        for ctx in [512usize, 2048] {
            let session = Session::new(
                &model,
                SessionOptions {
                    kv_type: crate::KvType::F32,
                    context_len: ctx,
                    max_bytes: u64::MAX,
                },
            )
            .unwrap();
            let mut cat = [0u64; LEDGER_LEN];
            fill_session_memory(&session, &mut cat);
            let mem = session.memory();
            let recov = cat[RECURRENT_STATE] + cat[CONV_HISTORY];
            std::println!(
                "ctx={ctx} kv_cache={} recurrent={} conv={} recurrent_plus_conv={} \
                 scratch={} kv_cache_bytes={} scratch_bytes={}",
                cat[KV_CACHE],
                cat[RECURRENT_STATE],
                cat[CONV_HISTORY],
                recov,
                cat[SCRATCH],
                mem.kv_cache_bytes,
                mem.scratch_bytes
            );

            // memcpy of exactly the recurrent + conv state bytes.
            let n = recov as usize;
            let src: std::vec::Vec<u8> = (0..n).map(|i| (i % 251) as u8 | 1).collect();
            let mut dst: std::vec::Vec<u8> = std::vec![0u8; n];
            for _ in 0..10 {
                dst.copy_from_slice(std::hint::black_box(&src));
                std::hint::black_box(&dst);
            }
            let iters = 200u32;
            let copy_t0 = Instant::now();
            for _ in 0..iters {
                dst.copy_from_slice(std::hint::black_box(&src));
                std::hint::black_box(&dst);
            }
            let copy_ns = copy_t0.elapsed().as_nanos() as f64 / f64::from(iters);
            std::println!(
                "memcpy ctx={ctx} bytes={recov} mean_ns={copy_ns:.0} \
                 (iters={iters}, {:.1} GB/s)",
                (recov as f64) / copy_ns
            );
        }

        // One decode token and one 64-token prefill chunk at context 512.
        let ctx = 512usize;
        let opts = SessionOptions {
            kv_type: crate::KvType::F32,
            context_len: ctx,
            max_bytes: u64::MAX,
        };
        let ids: std::vec::Vec<u32> = (0..64u32).map(|i| 1000 + i * 4099 % 200_000).collect();

        let mut s = Session::new(&model, opts).unwrap();
        s.prefill(&ids[..8], &backend, &pool, &mut NoHook).unwrap();
        // Warmup decode.
        for &t in &ids[8..12] {
            s.decode(t, &backend, &pool, &mut NoHook).unwrap();
        }
        let mut samples = std::vec::Vec::new();
        for &t in &ids[12..44] {
            let t0 = Instant::now();
            s.decode(t, &backend, &pool, &mut NoHook).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let med = median(samples.clone());
        let min = samples.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = samples.iter().cloned().fold(0.0, f64::max);
        std::println!(
            "decode ctx={ctx} samples={} mean_ms={mean:.2} median_ms={med:.2} \
             min_ms={min:.2} max_ms={max:.2} tok_s={:.2}",
            samples.len(),
            1e3 / med
        );

        let mut prefill_ms = std::vec::Vec::new();
        for _ in 0..3 {
            let mut fresh = Session::new(&model, opts).unwrap();
            let t0 = Instant::now();
            fresh.prefill(&ids, &backend, &pool, &mut NoHook).unwrap();
            prefill_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let pmean = prefill_ms.iter().sum::<f64>() / prefill_ms.len() as f64;
        let pmed = median(prefill_ms.clone());
        std::println!(
            "prefill64 ctx={ctx} runs={} mean_ms={pmean:.1} median_ms={pmed:.1} \
             tok_s={:.1} all_ms={prefill_ms:?}",
            prefill_ms.len(),
            64e3 / pmed
        );
    }
}
