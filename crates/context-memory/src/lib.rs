//! Bounded context memory (no_std + alloc), Phases 61-76.
//!
//! Every tier of history (exact window, quantized pages) is read as a list of
//! [`attend::Segment`]s under ONE softmax. RoPE scores depend only on the
//! distance between query and key, so a tier that needs other positions gets its
//! own rotation of the *query*; stored keys, quantized ones included, are never
//! rotated twice. Factual records are text and go through the prompt.
//!
//! See `docs/CONTEXT-MEMORY.md`.
#![no_std]
#![deny(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod attend;
pub mod build;
pub mod caps;
pub mod config;
pub mod estimate;
pub mod index;
pub mod manager;
pub mod metrics;
pub mod orbital;
pub mod page;
pub mod panel;
pub mod panel_json;
pub mod policy;
pub mod prefetch;
pub mod recall;
pub mod rope;
pub mod session;
pub mod switch;
pub mod tiers;

use core::fmt;

/// Everything here fails by value; nothing panics on bad input or bad media.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextError {
    /// The configuration cannot run; the text says why, for the user.
    Unsupported(&'static str),
    /// A size computation overflowed or exceeds the budget it is held to.
    Budget {
        needed: u64,
        allowed: u64,
    },
    AllocFailed,
    /// A page, record or snapshot failed validation.
    Corrupt(&'static str),
    /// It belongs to another session, model or layout.
    Mismatch(&'static str),
    Storage(storage_api::StorageError),
    /// A caller broke a documented precondition.
    Invalid(&'static str),
}

impl From<storage_api::StorageError> for ContextError {
    fn from(e: storage_api::StorageError) -> Self {
        Self::Storage(e)
    }
}

impl fmt::Display for ContextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(w) => write!(f, "not supported: {w}"),
            Self::Budget { needed, allowed } => {
                write!(f, "needs {needed} bytes, {allowed} allowed")
            }
            Self::AllocFailed => f.write_str("out of memory"),
            Self::Corrupt(w) => write!(f, "damaged data: {w}"),
            Self::Mismatch(w) => write!(f, "belongs elsewhere: {w}"),
            Self::Storage(e) => write!(f, "storage: {e}"),
            Self::Invalid(w) => write!(f, "invalid: {w}"),
        }
    }
}

/// A zeroed vector, or an error where the allocator refuses.
pub(crate) fn try_vec<T: Clone + Default>(len: usize) -> Result<alloc::vec::Vec<T>, ContextError> {
    let mut v = alloc::vec::Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| ContextError::AllocFailed)?;
    v.resize(len, T::default());
    Ok(v)
}
