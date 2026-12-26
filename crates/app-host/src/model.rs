//! What is known of an app.

use alloc::string::String;
use alloc::vec::Vec;

use applang::program::Use;

/// Raised when an app of an earlier value could behave differently.
pub const API_VERSION: u16 = 1;

pub const MAX_APPS: usize = 32;
/// The active version, the one before, a candidate and a few to go back to.
pub const MAX_VERSIONS: usize = 6;
pub const MAX_ID: usize = 24;
/// Failures of a new version until it is taken back, and of the only version
/// until the app is no longer started by itself.
pub const MAX_FAILURES: u8 = 3;

/// `[a-z0-9-]`, 1 to [`MAX_ID`]; also its directory's name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AppId(String);

impl AppId {
    pub fn new(text: &str) -> Option<Self> {
        let good = !text.is_empty()
            && text.len() <= MAX_ID
            && !text.starts_with('-')
            && text
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        good.then(|| Self(String::from(text)))
    }
    /// An id made from a name for people; `app` if nothing of it can be used.
    pub fn from_name(name: &str) -> Self {
        let mut id = String::new();
        for c in name.chars() {
            if id.len() == MAX_ID {
                break;
            }
            match c.to_ascii_lowercase() {
                c @ ('a'..='z' | '0'..='9') => id.push(c),
                _ if !id.is_empty() && !id.ends_with('-') => id.push('-'),
                _ => {}
            }
        }
        let id = id.trim_end_matches('-');
        Self(String::from(if id.is_empty() { "app" } else { id }))
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Who made a version. Shown, and kept apart in every report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Origin {
    /// Came with the image.
    Template = 0,
    /// Chosen and changed by the local model.
    Model = 1,
    User = 2,
    /// A candidate of the evolution engine.
    Evolution = 3,
    /// A test's own.
    Fixture = 4,
}

/// Results of a version's tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tested {
    /// The app's own tests.
    pub own_passed: u16,
    pub own_failed: u16,
    /// Those the app does not know of.
    pub trusted_passed: u16,
    pub trusted_failed: u16,
}

impl Tested {
    pub fn all_passed(&self) -> bool {
        self.own_failed == 0 && self.trusted_failed == 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Version {
    /// From 1, never used twice in an app.
    pub number: u32,
    pub parent: Option<u32>,
    pub origin: Origin,
    pub source: String,
    /// [`applang::verify::to_bytes`]; verified again at each launch.
    pub bytecode: Vec<u8>,
    pub tested: Tested,
    /// What was asked for, in a few words.
    pub note: String,
}

/// What a version was made with. Kept with it and never changed; versions
/// written without it have none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Facts {
    /// Seconds since 1970, if the time was known.
    pub created: Option<u64>,
    /// What it was allowed when it was made.
    pub permissions: Vec<Use>,
    /// The limits it was tried under: instructions of one event, bytes held,
    /// calls inside one another.
    pub fuel: u64,
    pub memory: u64,
    pub calls: u32,
    /// What its tests used: instructions, most bytes held, most widgets.
    pub spent: u64,
    pub peak_memory: u64,
    pub widgets: u32,
}

/// What has happened to a kept version. A record that cannot be written or
/// read is lost; nothing depends on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Health {
    pub number: u32,
    /// Times it took the place of another, or was installed.
    pub activations: u32,
    /// When it last did, if the time was known.
    pub activated: Option<u64>,
    /// The version it last took the place of: the one to roll back to.
    pub replaced: Option<u32>,
    /// It passed a probation.
    pub proven: bool,
    /// All failures counted against it.
    pub failures: u32,
    /// It was last left for an earlier version.
    pub taken_back: bool,
    /// The experiment that made it.
    pub experiment: Option<u64>,
}

/// An app but for its versions' contents.
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub id: AppId,
    pub name: String,
    pub api: u16,
    /// Of what it asks for, what the owner allows.
    pub granted: Vec<Use>,
    pub active: u32,
    /// The last version that passed its probation.
    pub good: Option<u32>,
    /// Set before a new version is first started and cleared when it has
    /// proved itself: found set at a start, the version is suspect.
    pub probation: bool,
    pub failures: u8,
    /// Not started unless the user says so.
    pub quarantined: bool,
    pub versions: Vec<u32>,
    pub next: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_safe_names() {
        assert_eq!(
            AppId::from_name("Unit  Converter!").as_str(),
            "unit-converter"
        );
        assert_eq!(AppId::from_name("计算器").as_str(), "app");
        assert!(AppId::new("../x").is_none());
        assert!(AppId::new("").is_none());
        for name in ["", "--", "A-very-long-name-that-goes-on-and-on", "é1"] {
            assert!(AppId::new(AppId::from_name(name).as_str()).is_some());
        }
    }
}
