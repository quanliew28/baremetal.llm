//! What a profile is tuned for, what is measured for it, and what may change.

/// Prompts of up to this many tokens are [`ContextClass::Short`].
pub const SHORT_CONTEXT: usize = 512;
/// Prompts of up to this many tokens are [`ContextClass::Medium`].
pub const MEDIUM_CONTEXT: usize = 2048;

/// The length class of the context a profile was measured with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContextClass {
    Short,
    Medium,
    Long,
}

impl ContextClass {
    #[must_use]
    pub fn of(tokens: usize) -> ContextClass {
        match tokens {
            0..=SHORT_CONTEXT => ContextClass::Short,
            n if n <= MEDIUM_CONTEXT => ContextClass::Medium,
            _ => ContextClass::Long,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            ContextClass::Short => "short",
            ContextClass::Medium => "medium",
            ContextClass::Long => "long",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<ContextClass> {
        [Self::Short, Self::Medium, Self::Long]
            .into_iter()
            .find(|c| c.name() == name)
    }
}

/// What one measurement is of, and so what the caller has to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// Tokens per thousand seconds reading a prompt.
    Prefill,
    /// Tokens per thousand seconds writing.
    Decode,
    /// Microseconds from the request to the first token. Lower is better.
    FirstToken,
    /// Tokens per thousand seconds over the last quarter of a long reply.
    SustainedDecode,
    /// Microjoules per written token, from a real power reading. Lower is better.
    Energy,
    /// Tokens per thousand seconds reading a long prompt.
    LongPrefill,
    /// As `Decode`, started on a device that is already hot.
    HotDecode,
}

impl Probe {
    #[must_use]
    pub fn lower_is_better(self) -> bool {
        matches!(self, Probe::FirstToken | Probe::Energy)
    }
}

/// The part of a [`crate::Plan`] a candidate changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimension {
    PrefillWorkers,
    Batch,
    Kquant,
    DecodeWorkers,
}

/// What a profile is tuned for. Each is measured and stored apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Goal {
    LowLatency,
    Throughput,
    Sustained,
    Energy,
    LongContext,
    HotDevice,
}

const READING: &[Dimension] = &[
    Dimension::PrefillWorkers,
    Dimension::Batch,
    Dimension::Kquant,
];
const WRITING: &[Dimension] = &[Dimension::DecodeWorkers];

impl Goal {
    pub const ALL: [Goal; 6] = [
        Goal::LowLatency,
        Goal::Throughput,
        Goal::Sustained,
        Goal::Energy,
        Goal::LongContext,
        Goal::HotDevice,
    ];

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Goal::LowLatency => "low-latency",
            Goal::Throughput => "throughput",
            Goal::Sustained => "sustained",
            Goal::Energy => "energy",
            Goal::LongContext => "long-context",
            Goal::HotDevice => "hot-device",
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Goal> {
        Goal::ALL.into_iter().find(|g| g.name() == name)
    }

    #[must_use]
    pub fn probe(self) -> Probe {
        match self {
            Goal::LowLatency => Probe::FirstToken,
            Goal::Throughput => Probe::Decode,
            Goal::Sustained => Probe::SustainedDecode,
            Goal::Energy => Probe::Energy,
            Goal::LongContext => Probe::LongPrefill,
            Goal::HotDevice => Probe::HotDecode,
        }
    }

    /// The parts of a plan that can change what this goal measures.
    #[must_use]
    pub fn dimensions(self) -> &'static [Dimension] {
        match self {
            Goal::LowLatency | Goal::LongContext => READING,
            _ => WRITING,
        }
    }
}
