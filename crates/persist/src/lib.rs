//! Versioned, crash-safe application data over the frozen
//! [`storage_api::FileStore`] contract (no_std + alloc). See
//! `docs/phase17/persistence.md` for the format, quotas and recovery rules.
//!
//! No network, no clock (callers pass timestamps), no Android app data.
#![no_std]

extern crate alloc;

pub mod adapters;
mod catalogue;
mod chats;
pub mod codec;
pub mod model;
mod ram;
mod slots;
mod store;
pub mod testing;

pub use adapters::{TranscriptTurn, TuiSettings};
pub use catalogue::{
    same_content, CatalogueEntry, Checksum, ModelState, CATALOGUE_ENTRIES, CATALOGUE_PATH,
};
pub use chats::{export_text, CHAT_NAMES_PATH, MAX_CHAT_NAME};
pub use codec::Kind;
pub use model::{
    BenchSummary, ConversationRecord, InferenceSettings, LogLevel, LogRecord, Message,
    ModelSelection, ModelSource, Role, UiPrefs,
};
pub use ram::RamStore;
pub use slots::SlotStore;
pub use store::{
    ConversationInfo, GcReport, Issue, IssueKind, Quotas, Store, BENCH_DIR, CONV_DIR, LOG_DIR,
    MODEL_PATH, PREFS_PATH, QUARANTINE_DIR, ROOT, SETTINGS_PATH,
};

use alloc::format;
use alloc::string::String;
use core::fmt;
use storage_api::StorageError;

/// Errors surfaced to the UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PersistError {
    /// The underlying store failed (incl. `QuotaExceeded`, `ReadOnly`).
    Storage(StorageError),
    /// A record failed validation.
    Corrupt(&'static str),
    /// The record was written by a newer build; refused, file untouched.
    NewerVersion {
        kind: Kind,
        found: u16,
        supported: u16,
    },
    /// An object is larger than the format allows.
    TooLarge(&'static str),
    /// A caller supplied a value outside the supported range.
    Invalid(&'static str),
    /// The object does not exist.
    NotFound,
}

impl From<StorageError> for PersistError {
    fn from(e: StorageError) -> Self {
        match e {
            StorageError::NotFound => Self::NotFound,
            StorageError::Corrupt(reason) => Self::Corrupt(reason),
            other => Self::Storage(other),
        }
    }
}

impl PersistError {
    /// True when the failure is a full store / quota (UI: "storage full").
    pub fn is_quota(&self) -> bool {
        matches!(self, Self::Storage(StorageError::QuotaExceeded))
    }

    /// Short display-ready sentence.
    pub fn ui_message(&self) -> String {
        match self {
            Self::Storage(StorageError::QuotaExceeded) => {
                "storage full: delete something and retry".into()
            }
            Self::Storage(StorageError::ReadOnly) => "storage is read-only: not saved".into(),
            Self::Storage(e) => format!("storage error: {e}"),
            Self::Corrupt(w) => format!("saved data is damaged ({w})"),
            Self::NewerVersion {
                kind,
                found,
                supported,
            } => format!(
                "{} was written by a newer build (v{found}, this build reads up to v{supported})",
                kind.name()
            ),
            Self::TooLarge(w) => format!("too large to save: {w}"),
            Self::Invalid(w) => format!("invalid value: {w}"),
            Self::NotFound => "not found".into(),
        }
    }
}

impl core::error::Error for PersistError {}

impl fmt::Display for PersistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.ui_message())
    }
}
