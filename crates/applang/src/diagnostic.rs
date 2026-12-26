//! What is wrong with a source, in words a small model can act on.

use alloc::string::String;
use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Syntax,
    Indent,
    UnknownName,
    WrongArguments,
    Duplicate,
    NotAllowed,
    TooLarge,
}

impl Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Syntax => "syntax",
            Self::Indent => "indent",
            Self::UnknownName => "unknown-name",
            Self::WrongArguments => "wrong-arguments",
            Self::Duplicate => "duplicate",
            Self::NotAllowed => "not-allowed",
            Self::TooLarge => "too-large",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    /// From 1.
    pub line: u32,
    /// In characters, from 1.
    pub column: u32,
    pub kind: Kind,
    /// One sentence: what is wrong.
    pub message: String,
    /// The faulty line, without its indent.
    pub source: String,
    /// What to write instead, if it is known; for an unknown name the nearest
    /// known one.
    pub hint: Option<String>,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)?;
        if !self.source.is_empty() {
            write!(f, "\n  {}", self.source)?;
        }
        if let Some(hint) = &self.hint {
            write!(f, "\n  {hint}")?;
        }
        Ok(())
    }
}
