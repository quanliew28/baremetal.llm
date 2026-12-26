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
