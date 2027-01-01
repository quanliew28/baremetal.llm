//! Recurrent-state checkpointing (Phase 20 D2, frozen contract 9).
//!
//! Qwen3.5 keeps two per-session buffers that are updated token by token and
//! cannot be truncated: the DeltaNet recurrent state and the causal-conv
//! history. The attention KV cache is position-indexed, so a snapshot only
//! needs those two buffers plus the boundary position; restoring them and
//! setting the session position back is enough because slots at and beyond
//! the boundary are overwritten by the next forward pass.
//!
//! `no_std + alloc`, no `unsafe`, no dependency on `telemetry`.

use alloc::vec::Vec;

use crate::{Arch, Model, Session, SessionState};

/// Exact byte sizes of the Qwen3.5 recurrent and conv state buffers
/// (a checkpoint copies both). `{0, 0}` for Llama, which is rewindable with
/// [`Session::truncate`] and needs no checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointPlan {
    pub recurrent_bytes: u64,
    pub conv_bytes: u64,
}

impl CheckpointPlan {
    /// Total bytes of the single snapshot.
    pub fn total_bytes(&self) -> u64 {
        self.recurrent_bytes.saturating_add(self.conv_bytes)
    }

    /// False for architectures that do not need a checkpoint (Llama) and for
    /// a Qwen3.5 model without any recurrent layers.
    pub fn is_needed(&self) -> bool {
        self.total_bytes() > 0
    }
}

/// Result of admitting/allocating a checkpoint snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointAdmission {
    /// The snapshot buffers were allocated and admitted.
    Admitted {
        recurrent_bytes: u64,
        conv_bytes: u64,
    },
    /// The snapshot exceeds the supplied budget/contiguous-free-block bound or
    /// the allocator refused it; callers keep the reset-on-rollback fallback.
    Refused { requested_bytes: u64 },
    /// The model needs no checkpoint (Llama).
    NotNeeded,
}

/// Exact Qwen3.5 checkpoint geometry computed from the model's validated
/// configuration without allocating. Returns `{0, 0}` for Llama.
pub fn plan(model: &Model<'_>) -> CheckpointPlan {
    let w = match &model.arch {
        Arch::Qwen35(w) => w,
        Arch::Lfm3(w) => {
            return CheckpointPlan {
                recurrent_bytes: 0,
                conv_bytes: w.conv_state_bytes(),
            }
        }
        Arch::Llama(_) | Arch::GraniteMoe(_) => return CheckpointPlan::default(),
    };
    let cfg = &w.cfg;
    let rec_layers = cfg
        .recurrent
        .iter()
        .take(cfg.n_layers)
        .filter(|&&r| r)
        .count() as u64;
    let state = cfg.ssm.state_size as u64;
    let v_heads = cfg.ssm.v_heads as u64;
    let rec_elems = rec_layers
        .saturating_mul(v_heads)
        .saturating_mul(state)
        .saturating_mul(state);
    let key_dim = (cfg.ssm.groups as u64).saturating_mul(state);
    let conv_channels = key_dim
        .saturating_mul(2)
        .saturating_add(cfg.ssm.inner as u64);
    let conv_prev = cfg.ssm.conv_kernel.saturating_sub(1) as u64;
    let conv_elems = rec_layers
        .saturating_mul(conv_channels)
        .saturating_mul(conv_prev);
    CheckpointPlan {
        recurrent_bytes: rec_elems.saturating_mul(4),
        conv_bytes: conv_elems.saturating_mul(4),
    }
}

/// The single turn-boundary snapshot owned by a conversation. Holds the
/// recurrent + conv buffers and the position boundary they belong to; valid
/// only after [`Self::capture`] or as an explicit empty anchor at position 0.
#[derive(Debug)]
pub struct RecurrentCheckpoint {
    rec: Vec<f32>,
    conv: Vec<f32>,
    boundary: usize,
    captured: bool,
}

impl RecurrentCheckpoint {
    /// Allocates the snapshot under the same admission rule as the memory
    /// ledger: refuse when the request exceeds `budget` or
    /// `largest_free_block` (when supplied), and refuse on allocator failure.
    /// Allocation is fallible (`try_reserve_exact`), never panicking.
    ///
    /// Returns `(Some(checkpoint), Admitted { .. })` on success, otherwise
    /// `(None, Refused { .. })` or `(None, NotNeeded)`.
    pub fn try_alloc(
        plan: CheckpointPlan,
        budget: Option<u64>,
        largest_free_block: Option<u64>,
    ) -> (Option<Self>, CheckpointAdmission) {
        if !plan.is_needed() {
            return (None, CheckpointAdmission::NotNeeded);
        }
        let requested = plan.total_bytes();
        if let Some(b) = budget {
            if requested > b {
                return (
                    None,
                    CheckpointAdmission::Refused {
                        requested_bytes: requested,
                    },
                );
            }
        }
        if let Some(l) = largest_free_block {
            if requested > l {
                return (
                    None,
                    CheckpointAdmission::Refused {
                        requested_bytes: requested,
                    },
                );
            }
        }
        let refused = || {
            (
                None,
                CheckpointAdmission::Refused {
                    requested_bytes: requested,
                },
            )
        };
        let Ok(rec_len) = usize::try_from(plan.recurrent_bytes / 4) else {
            return refused();
        };
        let Ok(conv_len) = usize::try_from(plan.conv_bytes / 4) else {
            return refused();
        };
        let mut rec = Vec::new();
        if rec.try_reserve_exact(rec_len).is_err() {
            return refused();
        }
        rec.resize(rec_len, 0.0);
        let mut conv = Vec::new();
        if conv.try_reserve_exact(conv_len).is_err() {
            return refused();
        }
        conv.resize(conv_len, 0.0);
        let cp = Self {
            rec,
            conv,
            boundary: 0,
            captured: false,
        };
        (
            Some(cp),
            CheckpointAdmission::Admitted {
                recurrent_bytes: plan.recurrent_bytes,
                conv_bytes: plan.conv_bytes,
            },
        )
    }

    /// Copies the current Qwen3.5 recurrent + conv state and records
    /// `session.position()` as the boundary. Returns `false` (leaving the
    /// previous snapshot invalid) for Llama or on a length mismatch.
    pub fn capture(&mut self, session: &Session<'_, '_>) -> bool {
        self.captured = false;
        if !session.snapshot_recurrent_state(self.rec.as_mut_slice(), self.conv.as_mut_slice()) {
            return false;
        }
        self.boundary = session.position();
        self.captured = true;
        true
    }

    /// Re-anchors the checkpoint at an empty state (position `boundary`);
    /// currently only boundary 0 is valid because an empty committed history
    /// means the session must be reset.
    pub fn anchor_empty(&mut self, boundary: usize) {
        self.boundary = boundary;
        self.captured = false;
    }

    /// Restores the snapshot into a Qwen3.5 session and sets its position to
    /// the snapshot boundary. The attention KV slots below the boundary are
    /// left untouched; slots at or beyond it are stale and overwritten by the
    /// next forward pass. Returns `true` only when the session is Qwen3.5 and
    /// the restore succeeded.
    pub fn restore(&self, session: &mut Session<'_, '_>) -> bool {
        if !session.has_recurrent_state() {
            return false;
        }
        if !self.captured {
            if self.boundary != 0 {
                return false;
            }
            session.reset();
            return true;
        }
        session.restore_recurrent_state(self.boundary, &self.rec, &self.conv)
    }

    /// Boundary position recorded by the last successful capture/anchor.
    pub fn boundary(&self) -> usize {
        self.boundary
    }

    /// True when the snapshot holds captured state (not an empty anchor).
    pub fn is_captured(&self) -> bool {
        self.captured
    }

    /// Actual allocated snapshot bytes `(recurrent, conv)`.
    pub fn memory_bytes(&self) -> (u64, u64) {
        (
            (self.rec.len() as u64).saturating_mul(4),
            (self.conv.len() as u64).saturating_mul(4),
        )
    }
}

/// Speculative-decoding round snapshot of the Qwen3.5 recurrent + conv
/// state at the start of a target verification batch.
///
/// Kept separate from the conversation's turn-boundary
/// [`RecurrentCheckpoint`] so a speculative restore can never overwrite the
/// committed-history anchor (contract 9). Restoring sets the session position
/// back to the captured boundary; attention KV is position-indexed and needs
/// no copy because every later forward writes positions `>= p` before reading
/// them (`attention_core` stores K/V at `pos` and attends only `0..=pos`, and
/// the chunked path keeps the same per-token order). The 18 DeltaNet
/// recurrent layers and their causal-conv histories are not position
/// truncatable, so both are captured here.
///
/// Geometry is [`plan`] (`CheckpointPlan`); an admitted snapshot is reported
/// under `RecurrentState`/`ConvHistory` in [`crate::mtp::MtpPlan`].
#[derive(Debug)]
pub struct SpeculativeSnapshot {
    rec: Vec<f32>,
    conv: Vec<f32>,
    boundary: usize,
    captured: bool,
}

impl SpeculativeSnapshot {
    /// Exact snapshot geometry for `model` (same recurrent+conv buffers as
    /// the turn-boundary checkpoint; `{0, 0}` for Llama).
    pub fn plan(model: &Model<'_>) -> CheckpointPlan {
        crate::checkpoint::plan(model)
    }

    /// Fallible/admitted allocation mirroring
    /// [`RecurrentCheckpoint::try_alloc`]: refuses when the snapshot exceeds
    /// `budget` or `largest_free_block`, or when the allocator fails.
    pub fn try_alloc(
        plan: CheckpointPlan,
        budget: Option<u64>,
        largest_free_block: Option<u64>,
    ) -> (Option<Self>, CheckpointAdmission) {
        if !plan.is_needed() {
            return (None, CheckpointAdmission::NotNeeded);
        }
        let requested = plan.total_bytes();
        if budget.is_some_and(|b| requested > b)
            || largest_free_block.is_some_and(|l| requested > l)
        {
            return (
                None,
                CheckpointAdmission::Refused {
                    requested_bytes: requested,
                },
            );
        }
        let refused = || {
            (
                None,
                CheckpointAdmission::Refused {
                    requested_bytes: requested,
                },
            )
        };
        let Ok(rec_len) = usize::try_from(plan.recurrent_bytes / 4) else {
            return refused();
        };
        let Ok(conv_len) = usize::try_from(plan.conv_bytes / 4) else {
            return refused();
        };
        let mut rec = Vec::new();
        if rec.try_reserve_exact(rec_len).is_err() {
            return refused();
        }
        rec.resize(rec_len, 0.0);
        let mut conv = Vec::new();
        if conv.try_reserve_exact(conv_len).is_err() {
            return refused();
        }
        conv.resize(conv_len, 0.0);
        (
            Some(Self {
                rec,
                conv,
                boundary: 0,
                captured: false,
            }),
            CheckpointAdmission::Admitted {
                recurrent_bytes: plan.recurrent_bytes,
                conv_bytes: plan.conv_bytes,
            },
        )
    }

    /// Copies the current Qwen3.5 recurrent + conv state and records
    /// `session.position()` as the restore boundary. Returns `false` for
    /// Llama or on a length mismatch (leaving the previous snapshot invalid).
    pub fn capture(&mut self, session: &Session<'_, '_>) -> bool {
        self.captured = false;
        if !session.snapshot_recurrent_state(self.rec.as_mut_slice(), self.conv.as_mut_slice()) {
            return false;
        }
        self.boundary = session.position();
        self.captured = true;
        true
    }

    /// Restores the captured recurrent + conv state and sets the session
    /// position to the snapshot boundary. Attention KV slots at or past the
    /// boundary are left stale and are overwritten before being read by the
    /// next forward/decode. Returns `true` only for a captured Qwen3.5
    /// snapshot that restores successfully.
    pub fn restore(&self, session: &mut Session<'_, '_>) -> bool {
        if !self.captured {
            return false;
        }
        session.restore_recurrent_state(self.boundary, &self.rec, &self.conv)
    }

    /// Boundary position recorded by the last successful capture.
    pub fn boundary(&self) -> usize {
        self.boundary
    }

    /// True when the snapshot holds captured state.
    pub fn is_captured(&self) -> bool {
        self.captured
    }

    /// Actual allocated snapshot bytes `(recurrent, conv)`.
    pub fn memory_bytes(&self) -> (u64, u64) {
        (
            (self.rec.len() as u64).saturating_mul(4),
            (self.conv.len() as u64).saturating_mul(4),
        )
    }
}

impl<'m, 'a> Session<'m, 'a> {
    /// True when this session has non-truncatable recurrent/conv state
    /// (Qwen3.5).
    pub(crate) fn has_recurrent_state(&self) -> bool {
        matches!(self.state, SessionState::Qwen35(_) | SessionState::Lfm3(_))
    }

    /// Copies the Qwen3.5 recurrent + conv state into the caller's buffers.
    /// Lengths must match exactly; Llama returns `false`.
    pub(crate) fn snapshot_recurrent_state(&self, rec: &mut [f32], conv: &mut [f32]) -> bool {
        match &self.state {
            SessionState::Qwen35(q) => q.snapshot_recurrent(rec, conv),
            SessionState::Lfm3(s) => rec.is_empty() && s.snapshot(conv),
            SessionState::Llama(_) => false,
        }
    }

    /// Restores the Qwen3.5 recurrent + conv state and sets the attention
    /// position to `pos` (the snapshot boundary). Attention KV slots below
    /// `pos` are position-addressed and unaffected; slots at/after `pos` are
    /// overwritten by the next forward pass. Returns `false` on Llama, a
    /// length mismatch, or `pos > context_len`.
    pub(crate) fn restore_recurrent_state(
        &mut self,
        pos: usize,
        rec: &[f32],
        conv: &[f32],
    ) -> bool {
        if pos > self.context_len || self.managed_mut().is_some_and(|m| !m.truncate(pos)) {
            return false;
        }
        match &mut self.state {
            SessionState::Qwen35(q) => {
                if !q.restore_recurrent(rec, conv) {
                    return false;
                }
                self.pos = pos;
                true
            }
            SessionState::Lfm3(s) => {
                let done = rec.is_empty() && s.restore(conv);
                if done {
                    self.pos = pos;
                }
                done
            }
            SessionState::Llama(_) => false,
        }
    }
}
