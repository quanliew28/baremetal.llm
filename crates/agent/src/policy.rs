//! What a caller may do, decided outside the caller. Nothing is allowed
//! unless it was granted.

use core::fmt;

/// A set of capabilities.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Caps(u32);

impl Caps {
    pub const NONE: Self = Self(0);
    pub const READ_SYSTEM: Self = Self(1);
    pub const READ_APPS: Self = Self(1 << 1);
    /// Make, change and compile drafts; nothing the user runs changes.
    pub const DRAFT_APPS: Self = Self(1 << 2);
    /// Put a draft in the place of an app, or go back to an earlier one.
    pub const ACTIVATE_APPS: Self = Self(1 << 3);
    pub const READ_MEMORY: Self = Self(1 << 4);
    pub const WRITE_MEMORY: Self = Self(1 << 5);
    pub const RUN_BENCHMARK: Self = Self(1 << 6);
    pub const READ_PLANS: Self = Self(1 << 7);
    pub const TRY_PLANS: Self = Self(1 << 8);
    pub const DRAW: Self = Self(1 << 9);
    pub const INPUT: Self = Self(1 << 10);
    pub const TIME: Self = Self(1 << 11);
    pub const OWN_STORAGE: Self = Self(1 << 12);
    pub const INFERENCE: Self = Self(1 << 13);
    pub const NETWORK: Self = Self(1 << 14);

    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
    /// What both have.
    pub const fn both(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
    pub const fn contains(self, all: Self) -> bool {
        self.0 & all.0 == all.0
    }
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    const NAMES: [(Self, &'static str); 15] = [
        (Self::READ_SYSTEM, "read-system"),
        (Self::READ_APPS, "read-apps"),
        (Self::DRAFT_APPS, "draft-apps"),
        (Self::ACTIVATE_APPS, "activate-apps"),
        (Self::READ_MEMORY, "read-memory"),
        (Self::WRITE_MEMORY, "write-memory"),
        (Self::RUN_BENCHMARK, "run-benchmark"),
        (Self::READ_PLANS, "read-plans"),
        (Self::TRY_PLANS, "try-plans"),
        (Self::DRAW, "draw"),
        (Self::INPUT, "input"),
        (Self::TIME, "time"),
        (Self::OWN_STORAGE, "own-storage"),
        (Self::INFERENCE, "inference"),
        (Self::NETWORK, "network"),
    ];

    pub fn names(self) -> impl Iterator<Item = &'static str> {
        Self::NAMES
            .iter()
            .filter(move |(cap, _)| self.contains(*cap))
            .map(|(_, name)| *name)
    }
}

impl fmt::Debug for Caps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.names()).finish()
    }
}

/// The most one run of the agent may use. Reaching any of them ends the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Replies of the model, repairs included.
    pub steps: u16,
    /// Replies in a row that were no valid call and no answer.
    pub repairs: u8,
    /// Tokens the model writes, all replies together.
    pub tokens: u32,
    /// Bytes of one tool's result given back to the model; the rest is cut
    /// and said to be cut.
    pub result_bytes: usize,
    pub wall_ns: u64,
    /// Once in a run, an answer with a number that no tool gave is handed back
    /// to the model, to get that number from a tool.
    pub recheck: bool,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            steps: 12,
            repairs: 2,
            tokens: 4096,
            result_bytes: 1024,
            wall_ns: 15 * 60 * 1_000_000_000,
            recheck: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_is_granted_unasked() {
        assert!(!Caps::NONE.contains(Caps::READ_SYSTEM));
        let some = Caps::READ_SYSTEM.with(Caps::TIME);
        assert!(some.contains(Caps::TIME));
        assert!(!some.contains(Caps::TIME.with(Caps::NETWORK)));
        assert_eq!(some.both(Caps::TIME), Caps::TIME);
        assert!(some.without(some).is_empty());
        assert_eq!(some.names().count(), 2);
    }
}
