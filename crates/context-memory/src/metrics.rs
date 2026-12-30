//! Counts that are never mixed: what the model was trained for, what the user
//! has said, and what one step attends to are three different numbers.

/// A snapshot for reports and screens. Every byte count is of memory really
/// allocated or bytes really transferred.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextMetrics {
    /// Tokens the session has read or written.
    pub logical_tokens: u64,
    /// The model's trained context.
    pub native_context: u32,
    /// Rows one query reads at most in the last step.
    pub attention_slots: u32,
    pub exact_tokens: u32,
    pub retrieved_tokens: u32,
    /// History no tier can give back any more.
    pub dropped_tokens: u64,
    pub window_bytes: u64,
    pub page_bytes: u64,
    pub index_bytes: u64,
    pub prefetch_bytes: u64,
    pub scratch_bytes: u64,
    pub orbital_bytes: u64,
    pub storage_bytes: u64,
    pub storage_read: u64,
    pub storage_written: u64,
    pub pages_held: u64,
    pub page_hits: u64,
    pub page_misses: u64,
    /// Pages that could not be written, read or deleted.
    pub page_errors: u64,
    pub prefetch_hits: u64,
    pub selections: u64,
}

impl ContextMetrics {
    /// What the resident budget is held against (weights and the inference
    /// scratch of the session are not part of it).
    pub fn resident_bytes(&self) -> u64 {
        [
            self.window_bytes,
            self.page_bytes,
            self.index_bytes,
            self.prefetch_bytes,
            self.scratch_bytes,
            self.orbital_bytes,
        ]
        .iter()
        .fold(0, |a, b| a.saturating_add(*b))
    }
}
