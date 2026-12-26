//! The record of each experiment: `evolve/e<id>`, one file each, written whole.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use persist::SlotStore;
use storage_api::{FileStore, StorageError};

use crate::experience::clean;
use crate::experience::codec::{open, seal, Bad, Reader, Writer};
use crate::model::Tested;
use crate::score::{without_test_words, Metrics, Objective};

/// The newest records kept,
pub const KEPT: usize = 64;
/// and, of older ones, at most this many that are part of an app's history.
pub const KEPT_HISTORY: usize = 128;
pub const MAX_PATCH: usize = 4096;
pub const MAX_REASON: usize = 512;
const MAX_NAME: usize = 64;
const MAX_RECORD: usize = 8 * 1024;
pub(crate) const DIR: &str = "evolve";
const MAGIC: [u8; 4] = *b"BMXP";
const FORMAT: u16 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Decision {
    /// Activated as a new version.
    Promoted = 0,
    /// Better, and left as a finding.
    Eligible = 1,
    /// Waits for the user.
    Proposed = 2,
    #[default]
    Rejected = 3,
    /// By the user.
    Declined = 4,
    /// No candidate came of it.
    Failed = 5,
}

const DECISIONS: [Decision; 6] = [
    Decision::Promoted,
    Decision::Eligible,
    Decision::Proposed,
    Decision::Rejected,
    Decision::Declined,
    Decision::Failed,
];

/// What became of a promoted version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Standing {
    #[default]
    NotActivated = 0,
    /// Active, not yet proven.
    Probation = 1,
    Proven = 2,
    /// Newer versions were made from it.
    Superseded = 3,
    TakenBack = 4,
}

const STANDINGS: [Standing; 5] = [
    Standing::NotActivated,
    Standing::Probation,
    Standing::Proven,
    Standing::Superseded,
    Standing::TakenBack,
];

/// The numbers of one side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Numbers {
    pub median: u64,
    pub worst: u64,
    pub view: u64,
    pub total: u64,
    /// Of the derived steps alone.
    pub fresh: u64,
    pub peak_memory: u64,
    pub widgets: u64,
    pub bytecode: u64,
    pub asked: u64,
}

impl From<&Metrics> for Numbers {
    fn from(m: &Metrics) -> Self {
        Self {
            median: m.cost.median,
            worst: m.cost.worst,
            view: m.cost.view,
            total: m.cost.total,
            fresh: m.fresh.total,
            peak_memory: m.cost.peak_memory as u64,
            widgets: m.widgets as u64,
            bytecode: m.bytecode_size as u64,
            asked: m.asked,
        }
    }
}

impl Numbers {
    fn all(&self) -> [u64; 9] {
        [
            self.median,
            self.worst,
            self.view,
            self.total,
            self.fresh,
            self.peak_memory,
            self.widgets,
            self.bytecode,
            self.asked,
        ]
    }
}

/// The tests of the candidate.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Evidence {
    pub tested: Tested,
    pub parent_run: u16,
    pub parent_missing: u16,
}

/// What was used of the budget when this was written.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spent {
    pub experiments: u32,
    pub candidates: u32,
    pub tokens: u64,
    pub time_ns: u64,
}

/// Limits of one session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub experiments: u32,
    pub candidates: u32,
    pub tokens: u64,
    pub time_ns: u64,
    pub rounds_without_gain: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            experiments: 8,
            candidates: 16,
            tokens: 20_000,
            time_ns: 600 * 1_000_000_000,
            rounds_without_gain: 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Experiment {
    pub id: u64,
    pub app: String,
    pub parent: u32,
    /// The version it became.
    pub candidate: Option<u32>,
    /// Of the candidate's canonical source; 0 if there was none.
    pub candidate_hash: u64,
    pub objective: Objective,
    /// Who proposed, and what it said of the change.
    pub proposer: String,
    pub note: String,
    /// Lines taken out (`-`) and put in (`+`).
    pub patch: String,
    pub baseline: Numbers,
    pub measured: Option<Numbers>,
    pub evidence: Evidence,
    pub budget: Budget,
    pub spent: Spent,
    pub decision: Decision,
    pub reason: String,
    pub standing: Standing,
}

fn encode(e: &Experiment) -> Vec<u8> {
    let mut w = Writer::default();
    w.u64(e.id);
    w.text(&clean(&e.app, MAX_NAME));
    w.u32(e.parent);
    w.u8(u8::from(e.candidate.is_some()));
    w.u32(e.candidate.unwrap_or(0));
    w.u64(e.candidate_hash);
    w.u8(e.objective as u8);
    w.text(&clean(&e.proposer, MAX_NAME));
    w.text(&clean(&e.note, MAX_REASON));
    w.text(cut(&e.patch, MAX_PATCH));
    for n in e.baseline.all() {
        w.u64(n);
    }
    w.u8(u8::from(e.measured.is_some()));
    for n in e.measured.unwrap_or_default().all() {
        w.u64(n);
    }
    let t = e.evidence.tested;
    for n in [
        t.own_passed,
        t.own_failed,
        t.trusted_passed,
        t.trusted_failed,
        e.evidence.parent_run,
        e.evidence.parent_missing,
    ] {
        w.u16(n);
    }
    w.u32(e.budget.experiments);
    w.u32(e.budget.candidates);
    w.u64(e.budget.tokens);
    w.u64(e.budget.time_ns);
    w.u32(e.budget.rounds_without_gain);
    w.u32(e.spent.experiments);
    w.u32(e.spent.candidates);
    w.u64(e.spent.tokens);
    w.u64(e.spent.time_ns);
    w.u8(e.decision as u8);
    w.text(&clean(&e.reason, MAX_REASON));
    w.u8(e.standing as u8);
    seal(MAGIC, FORMAT, &w.0)
}

fn cut(text: &str, most: usize) -> &str {
    let mut end = text.len().min(most);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

fn numbers(r: &mut Reader<'_>) -> Result<Numbers, Bad> {
    Ok(Numbers {
        median: r.u64()?,
        worst: r.u64()?,
        view: r.u64()?,
        total: r.u64()?,
        fresh: r.u64()?,
        peak_memory: r.u64()?,
        widgets: r.u64()?,
        bytecode: r.u64()?,
        asked: r.u64()?,
    })
}

fn decode(all: &[u8]) -> Result<Experiment, Bad> {
    if all.len() > MAX_RECORD {
        return Err(Bad::Damaged("too large"));
    }
    let mut r = Reader(open(MAGIC, FORMAT, all)?);
    let id = r.u64()?;
    let app = r.text(MAX_NAME)?;
    let parent = r.u32()?;
    let some = r.flag()?;
    let number = r.u32()?;
    let candidate_hash = r.u64()?;
    let objective = r.u8()?;
    let objective = Objective::ALL
        .into_iter()
        .find(|o| *o as u8 == objective)
        .ok_or(Bad::Damaged("an unknown objective"))?;
    let proposer = r.text(MAX_NAME)?;
    let note = r.text(MAX_REASON)?;
    let patch = r.text(MAX_PATCH)?;
    let baseline = numbers(&mut r)?;
    let has = r.flag()?;
    let measured = numbers(&mut r)?;
    let evidence = Evidence {
        tested: Tested {
            own_passed: r.u16()?,
            own_failed: r.u16()?,
            trusted_passed: r.u16()?,
            trusted_failed: r.u16()?,
        },
        parent_run: r.u16()?,
        parent_missing: r.u16()?,
    };
    let budget = Budget {
        experiments: r.u32()?,
        candidates: r.u32()?,
        tokens: r.u64()?,
        time_ns: r.u64()?,
        rounds_without_gain: r.u32()?,
    };
    let spent = Spent {
        experiments: r.u32()?,
        candidates: r.u32()?,
        tokens: r.u64()?,
        time_ns: r.u64()?,
    };
    let decision = *DECISIONS
        .get(usize::from(r.u8()?))
        .ok_or(Bad::Damaged("an unknown decision"))?;
    // Older records hold what a trusted test expects.
    let reason = without_test_words(&r.text(MAX_REASON)?, true);
    let standing = *STANDINGS
        .get(usize::from(r.u8()?))
        .ok_or(Bad::Damaged("an unknown standing"))?;
    r.end()?;
    Ok(Experiment {
        id,
        app,
        parent,
        candidate: some.then_some(number),
        candidate_hash,
        objective,
        proposer,
        note,
        patch,
        baseline,
        measured: has.then_some(measured),
        evidence,
        budget,
        spent,
        decision,
        reason,
        standing,
    })
}

/// Whole records, and the ids of those that are not with what is wrong.
pub type Listing = (Vec<Experiment>, Vec<(u64, String)>);

/// The records in a store. Holds nothing.
pub struct Records<'a> {
    files: &'a mut dyn FileStore,
}

impl core::fmt::Debug for Records<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Records")
    }
}

impl<'a> Records<'a> {
    pub fn new(files: &'a mut dyn FileStore) -> Self {
        Self { files }
    }

    /// The ids there are files of, in order.
    pub fn ids(&mut self) -> Result<Vec<u64>, StorageError> {
        let entries = match self.files.list(DIR) {
            Ok(entries) => entries,
            Err(StorageError::NotFound) => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut ids: Vec<u64> = entries
            .iter()
            .filter_map(|e| {
                let name = e.name.split('.').next()?;
                name.strip_prefix('e')?.parse().ok()
            })
            .collect();
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// Above every id there is.
    pub fn next_id(&mut self) -> Result<u64, StorageError> {
        Ok(self.ids()?.last().map_or(1, |n| n.saturating_add(1)))
    }

    pub fn read(&mut self, id: u64) -> Result<Experiment, StorageError> {
        let path = format!("{DIR}/e{id}");
        let mut slots = SlotStore::new(&mut *self.files);
        if slots.size(&path)? > MAX_RECORD as u64 {
            return Err(StorageError::Corrupt("the record is too large"));
        }
        match decode(&slots.read_all(&path)?) {
            Ok(e) if e.id == id => Ok(e),
            Ok(_) => Err(StorageError::Corrupt("the file holds another record")),
            Err(Bad::Newer) => Err(StorageError::Unsupported),
            Err(Bad::Damaged(why)) => Err(StorageError::Corrupt(why)),
        }
    }

    /// The whole records, oldest first, and the ids of those that are not.
    pub fn list(&mut self) -> Result<Listing, StorageError> {
        let mut good = Vec::new();
        let mut bad = Vec::new();
        for id in self.ids()? {
            match self.read(id) {
                Ok(e) => good.push(e),
                Err(error @ StorageError::Device(_)) => return Err(error),
                Err(error) => bad.push((id, error.to_string())),
            }
        }
        Ok((good, bad))
    }

    /// Writes or replaces the record of `e.id`, then drops what is too old.
    pub fn write(&mut self, e: &Experiment) -> Result<(), StorageError> {
        self.files.create_dir_all(DIR)?;
        let path = format!("{DIR}/e{}", e.id);
        SlotStore::new(&mut *self.files).write_atomic(&path, &encode(e))?;
        self.prune()
    }

    fn remove(&mut self, id: u64) -> Result<(), StorageError> {
        match SlotStore::new(&mut *self.files).remove(&format!("{DIR}/e{id}")) {
            Ok(()) | Err(StorageError::NotFound) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn prune(&mut self) -> Result<(), StorageError> {
        let ids = self.ids()?;
        let old = ids.len().saturating_sub(KEPT);
        let mut history = 0;
        // Newest of the old first, so the history kept is the latest.
        for &id in ids.iter().take(old).rev() {
            let part_of_history = self.read(id).is_ok_and(|e| {
                e.decision == Decision::Promoted
                    && matches!(
                        e.standing,
                        Standing::Probation | Standing::Proven | Standing::Superseded
                    )
            });
            if part_of_history && history < KEPT_HISTORY {
                history += 1;
            } else {
                self.remove(id)?;
            }
        }
        Ok(())
    }

    /// Forgets all experiments. Apps and versions are not touched.
    pub fn clear(&mut self) -> Result<(), StorageError> {
        for id in self.ids()? {
            self.remove(id)?;
        }
        Ok(())
    }
}
