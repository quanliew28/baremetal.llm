//! Position-checked residual transfer for resident Llama stages.
use super::*;

/// One input position for a contiguous partition of a Llama model.
#[derive(Debug)]
pub enum ShardInput<'a> {
    /// Vocabulary ID at the start of the pipeline.
    Token(u32),
    /// Hidden state after the preceding partition's last transformer layer.
    Residual(&'a [f32]),
}

impl Session<'_, '_> {
    /// Decode one position in a resident Llama layer shard. The first stage
    /// embeds a token. Subsequent stages consume the previous residual row.
    /// Only the last stage runs the output head and returns logits. Each stage
    /// owns its local KV cache and must advance once per position.
    pub fn decode_shard(
        &mut self,
        input: ShardInput<'_>,
        last: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
    ) -> Result<&[f32], InferenceError> {
        if !matches!(self.model.arch, Arch::Llama(_)) || self.model.is_paged() {
            return Err(InferenceError::Model(GgufError::InvalidConfig(
                "expected resident llama shard",
            )));
        }
        if self.pos >= self.context_len {
            return Err(InferenceError::ContextExhausted);
        }
        let dim = self.model.config.dim;
        let (token, row) = match input {
            ShardInput::Token(t) if t as usize >= self.model.config.vocab_size => {
                return Err(InferenceError::TokenOutOfRange(t))
            }
            ShardInput::Token(t) => (t, None),
            ShardInput::Residual(x) if x.len() == dim && x.iter().all(|v| v.is_finite()) => {
                (0, Some(x))
            }
            ShardInput::Residual(_) => {
                return Err(InferenceError::Model(GgufError::InvalidConfig(
                    "invalid shard activation",
                )))
            }
        };
        backend.begin_phase(compute::Phase::Decode);
        self.skip_output = !last;
        let result = self.forward_llama(
            &[token],
            PlacementPhase::Decode,
            self.pos,
            backend,
            pool,
            |_| true,
            None,
            row,
        );
        self.skip_output = false;
        self.lost = backend.lost();
        if self.lost {
            return Err(BACKEND_LOST);
        }
        result?;
        self.pos += 1;
        if last {
            return Ok(self.logits());
        }
        let SessionState::Llama(ls) = &self.state else {
            unreachable!()
        };
        Ok(&ls.scratch.x[..dim])
    }
}

/// What a part of a model takes in: one entry or row for each position.
#[derive(Clone, Copy, Debug)]
pub enum ShardRows<'a> {
    /// Vocabulary IDs, for the first part.
    Tokens(&'a [u32]),
    /// What [`Session::run_shard`] of the part before gave.
    Rows(&'a [f32]),
}

impl Session<'_, '_> {
    /// [`Self::decode_shard`] for several positions at once, up to the
    /// session's prefill batch, and for Qwen3.5 too. The last part gives the
    /// logits of the last position, the others a row for each position.
    pub fn run_shard(
        &mut self,
        input: ShardRows<'_>,
        last: bool,
        backend: &dyn Backend,
        pool: &dyn WorkerPool,
        hook: &mut dyn FnMut(usize) -> bool,
    ) -> Result<&[f32], InferenceError> {
        const BAD: InferenceError =
            InferenceError::Model(GgufError::InvalidConfig("shard activation"));
        let supported = matches!(self.model.arch, Arch::Llama(_) | Arch::Qwen35(_));
        if !supported || self.model.is_paged() || self.accelerator.is_some() {
            return Err(BAD);
        }
        let dim = self.model.config.dim;
        let zeros = [0u32; PREFILL_BATCH];
        let (tokens, rows) = match input {
            ShardRows::Tokens(t) => (t, None),
            ShardRows::Rows(x) => {
                if !x.len().is_multiple_of(dim) || x.iter().any(|v| !v.is_finite()) {
                    return Err(BAD);
                }
                (zeros.get(..x.len() / dim).ok_or(BAD)?, Some(x))
            }
        };
        let n = tokens.len();
        if n == 0 || n > self.prefill_batch {
            return Err(BAD);
        }
        if let Some(&t) = tokens
            .iter()
            .find(|t| **t as usize >= self.model.config.vocab_size)
        {
            return Err(InferenceError::TokenOutOfRange(t));
        }
        if n > self.context_len.saturating_sub(self.pos) {
            return Err(InferenceError::ContextExhausted);
        }
        let (phase, placement) = if n == 1 {
            (compute::Phase::Decode, PlacementPhase::Decode)
        } else {
            (compute::Phase::Prefill, PlacementPhase::Prefill)
        };
        backend.begin_phase(phase);
        let base = self.pos;
        let result = if let Arch::Qwen35(w) = &self.model.arch {
            let exec = CpuExecutor::new(backend, &self.counters);
            let SessionState::Qwen35(q) = &mut self.state else {
                unreachable!()
            };
            q.forward_shard(
                w,
                tokens,
                rows,
                base,
                placement,
                last,
                &exec,
                pool,
                Some(&self.schedule_stats),
                &mut self.node_ops_per_backend,
                &mut self.matmul_ops_per_backend,
                hook,
            )
        } else {
            self.skip_output = !last;
            let r = self.forward_llama(tokens, placement, base, backend, pool, hook, None, rows);
            self.skip_output = false;
            r
        };
        self.lost = backend.lost();
        if self.lost || result.is_err() {
            if self.model.is_qwen35() {
                // The recurrent state may have taken in a part of the rows.
                self.reset();
            }
            result?;
            return Err(BACKEND_LOST);
        }
        self.pos = base + n;
        if last {
            return Ok(self.logits());
        }
        Ok(match &self.state {
            SessionState::Llama(ls) => &ls.scratch.x[..n * dim],
            SessionState::Qwen35(q) => q.rows(n * dim),
            _ => unreachable!(),
        })
    }
}
