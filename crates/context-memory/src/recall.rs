//! Factual memory in a conversation: what the user states is kept, and what
//! bears on a new question is put back into that user turn as quoted data.
//!
//! The block only ever becomes part of the user's own message. It is never
//! system text and nothing here reaches tool permissions.

use alloc::string::String;
use alloc::vec::Vec;

use crate::orbital::{ObserveReport, OrbitalConfig, OrbitalMemory, RecallLimits, RecordId, Source};
use crate::ContextError;

/// What one recall may add to a turn.
#[derive(Clone, Copy, Debug)]
pub struct RecallBudget {
    pub tokens: usize,
    pub records: usize,
}

impl Default for RecallBudget {
    fn default() -> Self {
        Self {
            tokens: 256,
            records: 8,
        }
    }
}

/// One memory per session; the session clears it with its history.
#[derive(Debug)]
pub struct Recall {
    memory: OrbitalMemory,
}

impl Recall {
    pub fn new(config: OrbitalConfig) -> Result<Self, ContextError> {
        Ok(Self {
            memory: OrbitalMemory::new(config)?,
        })
    }

    pub fn memory(&self) -> &OrbitalMemory {
        &self.memory
    }

    /// Call after [`Self::turn`], or the question recalls itself.
    pub fn observe_user(&mut self, text: &str, position: u64, day: u32) -> ObserveReport {
        self.memory.observe(Source::User, position, day, text, None)
    }

    /// Kept only where the configuration asks for model statements.
    pub fn observe_model(&mut self, text: &str, position: u64, day: u32) -> ObserveReport {
        self.memory
            .observe(Source::Model, position, day, text, None)
    }

    /// The text of the user turn for `question`: the records that bear on it,
    /// marked as quoted data, then the question as typed. `None` where nothing
    /// fits, so the question goes as it is. `count` gives the tokens of a text.
    /// Allocates.
    pub fn turn(
        &self,
        question: &str,
        budget: RecallBudget,
        count: &mut dyn FnMut(&str) -> usize,
    ) -> Option<String> {
        let mut ids: Vec<RecordId> = Vec::new();
        let limits = RecallLimits {
            max_records: budget.records,
            // No tokenizer packs more than a few bytes into a token.
            max_bytes: budget.tokens.saturating_mul(8),
        };
        self.memory.recall(question, limits, &mut ids);
        let mut block = String::new();
        while !ids.is_empty() {
            block.clear();
            self.memory.render(&ids, &mut block);
            if count(&block) <= budget.tokens {
                block.try_reserve(question.len()).ok()?;
                block.push_str(question);
                return Some(block);
            }
            // The last is the least relevant.
            ids.pop();
        }
        None
    }

    /// Takes over the records of `other`, for a session that is switched.
    /// On an error nothing changes. Allocates.
    pub fn adopt(&mut self, other: &Recall) -> Result<(), ContextError> {
        let mut bytes = Vec::new();
        other.memory.export(&mut bytes)?;
        self.memory.import(&bytes)
    }

    /// The records, for a saved session. Allocates.
    pub fn export(&self) -> Result<Vec<u8>, ContextError> {
        let mut bytes = Vec::new();
        self.memory.export(&mut bytes)?;
        Ok(bytes)
    }

    /// Puts saved records back. On an error nothing changes. Allocates.
    pub fn import(&mut self, bytes: &[u8]) -> Result<(), ContextError> {
        self.memory.import(bytes)
    }

    /// Removes and overwrites every record.
    pub fn clear(&mut self) {
        self.memory.clear();
    }
}
