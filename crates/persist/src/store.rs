use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use storage_api::{DirEntry, FileStore, StorageError};

use crate::codec::{parse_one, Kind, MAGIC, MAX_FILE_BYTES};
use crate::{
    BenchSummary, ConversationRecord, InferenceSettings, LogRecord, ModelSelection, PersistError,
    UiPrefs,
};

pub const ROOT: &str = "bmllm";
pub const SETTINGS_PATH: &str = "bmllm/settings.bin";
pub const PREFS_PATH: &str = "bmllm/prefs.bin";
pub const MODEL_PATH: &str = "bmllm/model.bin";
pub const CONV_DIR: &str = "bmllm/conv";
pub const BENCH_DIR: &str = "bmllm/bench";
pub const LOG_DIR: &str = "bmllm/logs";
pub const QUARANTINE_DIR: &str = "bmllm/quarantine";

/// Limits include framing bytes. The device can impose a smaller quota.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quotas {
    pub settings_bytes: usize,
    pub prefs_bytes: usize,
    pub model_bytes: usize,
    pub conversation_files: usize,
    pub conversation_bytes: usize,
    pub conversations_total_bytes: usize,
    pub benchmark_files: usize,
    pub benchmarks_total_bytes: usize,
    pub log_segments: usize,
    pub log_segment_bytes: usize,
    pub quarantine_files: usize,
    pub quarantine_bytes: usize,
}

impl Default for Quotas {
    fn default() -> Self {
        Self {
            settings_bytes: 4 * 1024,
            prefs_bytes: 4 * 1024,
            model_bytes: 1024,
            conversation_files: 50,
            conversation_bytes: 256 * 1024,
            conversations_total_bytes: 4 * 1024 * 1024,
            benchmark_files: 128,
            benchmarks_total_bytes: 256 * 1024,
            log_segments: 8,
            log_segment_bytes: 8 * 1024,
            quarantine_files: 16,
            quarantine_bytes: 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    pub path: String,
    pub kind: IssueKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IssueKind {
    Quarantined(&'static str),
    Ignored {
        reason: &'static str,
        recovery: PersistError,
    },
    Io(PersistError),
    ReadOnlyNewer(PersistError),
    EvictionFailed(PersistError),
}

impl IssueKind {
    pub fn ui_message(&self) -> String {
        match self {
            Self::Quarantined(reason) => format!("moved damaged data to quarantine ({reason})"),
            Self::Ignored { reason, recovery } => {
                format!("ignored damaged data ({reason}); quarantine failed ({recovery})")
            }
            Self::Io(error) | Self::ReadOnlyNewer(error) => error.ui_message(),
            Self::EvictionFailed(error) => format!("history cleanup failed ({error})"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    pub benchmarks_evicted: usize,
    pub log_segments_evicted: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationInfo {
    pub id: u32,
    pub title: String,
    pub model_id: String,
    pub messages: usize,
    pub updated: u64,
}

#[derive(Clone, Copy)]
enum Series {
    Conversation,
    Benchmark,
    Log,
}

impl Series {
    fn directory(self) -> &'static str {
        match self {
            Self::Conversation => CONV_DIR,
            Self::Benchmark => BENCH_DIR,
            Self::Log => LOG_DIR,
        }
    }

    fn prefix(self) -> char {
        match self {
            Self::Conversation => 'c',
            Self::Benchmark => 'b',
            Self::Log => 'l',
        }
    }

    fn path(self, id: u32) -> String {
        format!("{}/{}{id:08x}.bin", self.directory(), self.prefix())
    }

    fn identifier(self, entry: &DirEntry) -> Option<u32> {
        let digits = entry
            .name
            .strip_prefix(self.prefix())?
            .strip_suffix(".bin")?;
        if entry.is_dir
            || digits.len() != 8
            || !digits
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return None;
        }
        u32::from_str_radix(digits, 16).ok()
    }
}

type Entries = Vec<(u32, u64)>;

/// Typed application data over a FileStore. Callers serialize mutations for a
/// given store root. Opening does not scan or write to storage.
pub struct Store<'a> {
    pub(crate) files: &'a mut dyn FileStore,
    quotas: Quotas,
    issues: Vec<Issue>,
}

impl core::fmt::Debug for Store<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Store")
            .field("quotas", &self.quotas)
            .field("issues", &self.issues)
            .finish_non_exhaustive()
    }
}

fn quota<T>() -> Result<T, PersistError> {
    Err(StorageError::QuotaExceeded.into())
}

fn total_bytes(sizes: impl Iterator<Item = u64>) -> u64 {
    sizes.fold(0, u64::saturating_add)
}

fn next_id(entries: &Entries) -> Result<u32, PersistError> {
    entries.last().map_or(Ok(1), |(id, _)| {
        id.checked_add(1).ok_or(StorageError::QuotaExceeded.into())
    })
}

impl<'a> Store<'a> {
    pub fn open(files: &'a mut dyn FileStore, quotas: Quotas) -> Self {
        Self {
            files,
            quotas,
            issues: Vec::new(),
        }
    }

    pub fn issues(&self) -> &[Issue] {
        &self.issues
    }

    pub fn take_issues(&mut self) -> Vec<Issue> {
        core::mem::take(&mut self.issues)
    }

    pub(crate) fn issue(&mut self, path: &str, kind: IssueKind) {
        let issue = Issue {
            path: path.to_string(),
            kind,
        };
        if !self.issues.contains(&issue) {
            self.issues.push(issue);
        }
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, PersistError> {
        match self.files.list(dir) {
            Ok(entries) => Ok(entries),
            Err(StorageError::NotFound) => Ok(Vec::new()),
            Err(error) => Err(error.into()),
        }
    }

    fn entries(&mut self, series: Series) -> Result<Entries, PersistError> {
        let mut entries: Entries = self
            .list(series.directory())?
            .iter()
            .filter_map(|entry| Some((series.identifier(entry)?, entry.size)))
            .collect();
        entries.sort_unstable_by_key(|(id, _)| *id);
        Ok(entries)
    }

    /// Bound allocations independently of both reported file sizes and quotas.
    pub(crate) fn read(&mut self, path: &str) -> Result<Vec<u8>, PersistError> {
        let size = self.files.size(path)?;
        if size > MAX_FILE_BYTES as u64 {
            return Err(PersistError::Corrupt("file exceeds format size limit"));
        }
        let mut data = vec![0; size as usize];
        let mut done = 0;
        while done < data.len() {
            let n = self.files.read_at(path, done as u64, &mut data[done..])?;
            if n == 0 || n > data.len() - done {
                return Err(PersistError::Corrupt("file size disagrees with read"));
            }
            done += n;
        }
        Ok(data)
    }

    fn read_for_load(&mut self, path: &str) -> Result<Option<Vec<u8>>, PersistError> {
        match self.read(path) {
            Ok(data) => Ok(Some(data)),
            Err(PersistError::NotFound) => Ok(None),
            Err(PersistError::Corrupt(reason)) => {
                // No complete copy is available to quarantine.
                self.issue(
                    path,
                    IssueKind::Ignored {
                        reason,
                        recovery: PersistError::Corrupt(reason),
                    },
                );
                Ok(None)
            }
            Err(error) => {
                self.issue(path, IssueKind::Io(error.clone()));
                Err(error)
            }
        }
    }

    fn check_write(&mut self, len: usize) -> Result<(), PersistError> {
        let info = self.files.info();
        if info.read_only {
            return Err(StorageError::ReadOnly.into());
        }
        if info.free_bytes.is_some_and(|free| (len as u64) > free) {
            return quota();
        }
        Ok(())
    }

    fn write(&mut self, dir: &str, path: &str, bytes: &[u8]) -> Result<(), PersistError> {
        self.check_write(bytes.len())?;
        self.files.create_dir_all(dir)?;
        self.files.write_atomic(path, bytes)?;
        Ok(())
    }

    fn quarantine_copy(&mut self, path: &str, bytes: &[u8]) -> Result<(), PersistError> {
        let name = path
            .strip_prefix("bmllm/")
            .unwrap_or(path)
            .replace('/', "-");
        let entries = self.list(QUARANTINE_DIR)?;
        let files: Vec<_> = entries.iter().filter(|entry| !entry.is_dir).collect();
        for entry in &files {
            if (entry.name == name
                || entry
                    .name
                    .strip_prefix(&name)
                    .is_some_and(|s| s.starts_with('.')))
                && entry.size == bytes.len() as u64
                && self.read(&format!("{QUARANTINE_DIR}/{}", entry.name))? == bytes
            {
                // The previous attempt may already have committed the copy.
                return Ok(());
            }
        }
        if files.len() >= self.quotas.quarantine_files
            || total_bytes(files.iter().map(|entry| entry.size)).saturating_add(bytes.len() as u64)
                > self.quotas.quarantine_bytes as u64
        {
            return quota();
        }
        let mut dest = name.clone();
        for suffix in 1..=entries.len() {
            if !entries.iter().any(|entry| entry.name == dest) {
                break;
            }
            dest = format!("{name}.{suffix}");
        }
        self.write(QUARANTINE_DIR, &format!("{QUARANTINE_DIR}/{dest}"), bytes)
    }

    fn recover(&mut self, path: &str, bytes: &[u8], valid_prefix: usize, reason: &'static str) {
        let result = self.quarantine_copy(path, bytes).and_then(|()| {
            if valid_prefix == 0 {
                self.files.remove(path)?;
            } else {
                self.check_write(valid_prefix)?;
                self.files.write_atomic(path, &bytes[..valid_prefix])?;
            }
            Ok(())
        });
        let issue = match result {
            Ok(()) => IssueKind::Quarantined(reason),
            Err(recovery) => IssueKind::Ignored { reason, recovery },
        };
        self.issue(path, issue);
    }

    pub(crate) fn load<T>(
        &mut self,
        path: &str,
        decode: impl FnOnce(&[u8]) -> Result<T, PersistError>,
    ) -> Result<Option<T>, PersistError> {
        let Some(bytes) = self.read_for_load(path)? else {
            return Ok(None);
        };
        match decode(&bytes) {
            Ok(record) => Ok(Some(record)),
            Err(PersistError::Corrupt(reason)) => {
                self.recover(path, &bytes, 0, reason);
                Ok(None)
            }
            Err(error @ PersistError::NewerVersion { .. }) => {
                self.issue(path, IssueKind::ReadOnlyNewer(error.clone()));
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    fn protect_existing(
        &mut self,
        path: &str,
        kind: Kind,
        version: u16,
    ) -> Result<(), PersistError> {
        match self.read(path) {
            Ok(bytes) => refuse_newer(&bytes, kind, version),
            // Missing or damaged data has no newer schema to protect; the
            // atomic write replaces it with a valid current record.
            Err(PersistError::NotFound) | Err(PersistError::Corrupt(_)) => Ok(()),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn save_single(
        &mut self,
        path: &str,
        bytes: &[u8],
        limit: usize,
        kind: Kind,
        version: u16,
    ) -> Result<(), PersistError> {
        if bytes.len() > limit {
            return quota();
        }
        self.check_write(bytes.len())?;
        self.protect_existing(path, kind, version)?;
        self.write(ROOT, path, bytes)
    }

    pub fn load_settings(&mut self) -> Result<Option<InferenceSettings>, PersistError> {
        self.load(SETTINGS_PATH, InferenceSettings::decode)
    }

    pub fn save_settings(&mut self, record: &InferenceSettings) -> Result<(), PersistError> {
        self.save_single(
            SETTINGS_PATH,
            &record.encode()?,
            self.quotas.settings_bytes,
            Kind::Settings,
            InferenceSettings::CURRENT_VERSION,
        )
    }

    pub fn load_prefs(&mut self) -> Result<Option<UiPrefs>, PersistError> {
        self.load(PREFS_PATH, UiPrefs::decode)
    }

    pub fn save_prefs(&mut self, record: &UiPrefs) -> Result<(), PersistError> {
        self.save_single(
            PREFS_PATH,
            &record.encode()?,
            self.quotas.prefs_bytes,
            Kind::Prefs,
            UiPrefs::CURRENT_VERSION,
        )
    }

    pub fn load_model(&mut self) -> Result<Option<ModelSelection>, PersistError> {
        self.load(MODEL_PATH, ModelSelection::decode)
    }

    /// The caller saves a selection only once the model has loaded, so it is
    /// also noted in the catalogue. A catalogue that cannot be written is an
    /// [`Issue`], not a failed selection.
    pub fn save_model(&mut self, record: &ModelSelection) -> Result<(), PersistError> {
        self.save_single(
            MODEL_PATH,
            &record.encode()?,
            self.quotas.model_bytes,
            Kind::ModelSel,
            ModelSelection::CURRENT_VERSION,
        )?;
        if let Err(error) = self.note_model_loaded(record) {
            self.issue(crate::CATALOGUE_PATH, IssueKind::Io(error));
        }
        Ok(())
    }

    pub fn next_conversation_id(&mut self) -> Result<u32, PersistError> {
        next_id(&self.entries(Series::Conversation)?)
    }

    pub fn load_conversation(
        &mut self,
        id: u32,
    ) -> Result<Option<ConversationRecord>, PersistError> {
        let record = self.load(&Series::Conversation.path(id), |bytes| {
            let record = ConversationRecord::decode(bytes)?;
            if record.id != id {
                return Err(PersistError::Corrupt(
                    "conversation ID disagrees with filename",
                ));
            }
            Ok(record)
        })?;
        match record {
            Some(mut record) => {
                if let Some(name) = self.chat_name(id)? {
                    record.title = name;
                }
                Ok(Some(record))
            }
            None => Ok(None),
        }
    }

    pub fn list_conversations(&mut self) -> Result<Vec<ConversationInfo>, PersistError> {
        let mut conversations = Vec::new();
        for (id, _) in self.entries(Series::Conversation)? {
            if let Ok(Some(record)) = self.load_conversation(id) {
                conversations.push(ConversationInfo {
                    id,
                    title: record.title,
                    model_id: record.model_id,
                    messages: record.messages.len(),
                    updated: record.updated,
                });
            }
        }
        Ok(conversations)
    }

    /// Saves one conversation. Over the limits, the ones changed longest ago
    /// make way once it is written, never `record` itself.
    pub fn save_conversation(&mut self, record: &ConversationRecord) -> Result<(), PersistError> {
        self.save_conversation_keeping(record, None)
    }

    /// [`Self::save_conversation`] that does not remove `keep` either.
    ///
    /// A chat that is already saved keeps the title it has: `record` may carry
    /// the name given to it, as [`Self::load_conversation`] returns it.
    pub fn save_conversation_keeping(
        &mut self,
        record: &ConversationRecord,
        keep: Option<u32>,
    ) -> Result<(), PersistError> {
        let path = Series::Conversation.path(record.id);
        let own = self
            .load(&path, ConversationRecord::decode)
            .ok()
            .flatten()
            .filter(|saved| saved.id == record.id && saved.title != record.title);
        let renamed;
        let record = match own {
            Some(saved) => {
                renamed = ConversationRecord {
                    title: saved.title,
                    ..record.clone()
                };
                &renamed
            }
            None => record,
        };
        let bytes = record.encode()?;
        if bytes.len() > self.quotas.conversation_bytes {
            return quota();
        }
        let mut others = self.entries(Series::Conversation)?;
        others.retain(|(id, _)| *id != record.id);
        let evict = self.plan_conversation_evictions(&others, bytes.len(), keep)?;
        self.check_write(bytes.len())?;
        self.protect_existing(
            &path,
            Kind::Conversation,
            ConversationRecord::CURRENT_VERSION,
        )?;
        // A crash after eviction can leave a name behind. Clear it before
        // committing a new identity, even when a previous cleanup was interrupted.
        match self.files.size(&path) {
            Err(StorageError::NotFound) => self.forget_chat_name(record.id)?,
            Err(error) => return Err(error.into()),
            Ok(_) => {}
        }
        self.write(CONV_DIR, &path, &bytes)?;
        self.evict(Series::Conversation, &evict);
        Ok(())
    }

    /// The conversations to remove for `incoming` bytes, changed longest ago
    /// first. Unreadable and newer-version records stay; so does `keep`.
    fn plan_conversation_evictions(
        &mut self,
        others: &Entries,
        incoming: usize,
        keep: Option<u32>,
    ) -> Result<Vec<u32>, PersistError> {
        let (max_files, max_bytes) = (
            self.quotas.conversation_files,
            self.quotas.conversations_total_bytes as u64,
        );
        let mut count = others.len() + 1;
        let mut bytes = total_bytes(others.iter().map(|(_, n)| *n)).saturating_add(incoming as u64);
        if count <= max_files && bytes <= max_bytes {
            return Ok(Vec::new());
        }
        let mut oldest = Vec::new();
        for &(id, size) in others {
            if Some(id) == keep {
                continue;
            }
            if let Ok(Some(record)) = self.load_conversation(id) {
                oldest.push((record.updated, id, size));
            }
        }
        oldest.sort_unstable();
        let mut evict = Vec::new();
        for (_, id, size) in oldest {
            if count <= max_files && bytes <= max_bytes {
                break;
            }
            evict.push(id);
            count -= 1;
            bytes -= size;
        }
        if count > max_files || bytes > max_bytes {
            return quota();
        }
        Ok(evict)
    }

    /// Deletion is an explicit user action and can remove an unreadable record.
    pub fn remove_conversation(&mut self, id: u32) -> Result<(), PersistError> {
        self.files.remove(&Series::Conversation.path(id))?;
        self.forget_chat_name(id)
    }

    pub fn load_benchmarks(&mut self) -> Result<Vec<(u32, BenchSummary)>, PersistError> {
        let mut history = Vec::new();
        for (id, _) in self.entries(Series::Benchmark)? {
            if let Ok(Some(record)) = self.load(&Series::Benchmark.path(id), BenchSummary::decode) {
                history.push((id, record));
            }
        }
        Ok(history)
    }

    pub fn append_benchmark(&mut self, record: &BenchSummary) -> Result<u32, PersistError> {
        let bytes = record.encode()?;
        let entries = self.entries(Series::Benchmark)?;
        let id = next_id(&entries)?;
        self.check_write(bytes.len())?;
        let evict = self.plan_evictions(Series::Benchmark, &entries, bytes.len())?;
        self.write(BENCH_DIR, &Series::Benchmark.path(id), &bytes)?;
        self.evict(Series::Benchmark, &evict);
        Ok(id)
    }

    fn load_segment(&mut self, path: &str) -> Result<Vec<LogRecord>, PersistError> {
        let Some(bytes) = self.read_for_load(path)? else {
            return Ok(Vec::new());
        };
        let decoded = LogRecord::decode_segment(&bytes);
        if let Some(error) = decoded.error {
            if let Err(newer) = refuse_newer(&bytes, Kind::LogRecord, LogRecord::CURRENT_VERSION) {
                self.issue(path, IssueKind::ReadOnlyNewer(newer));
            } else if let PersistError::Corrupt(reason) = error {
                self.recover(path, &bytes, decoded.valid_len, reason);
            }
        }
        Ok(decoded.records)
    }

    pub fn load_logs(&mut self) -> Result<Vec<LogRecord>, PersistError> {
        let mut logs = Vec::new();
        for (id, _) in self.entries(Series::Log)? {
            if let Ok(records) = self.load_segment(&Series::Log.path(id)) {
                logs.extend(records);
            }
        }
        Ok(logs)
    }

    pub fn append_log(&mut self, record: &LogRecord) -> Result<(), PersistError> {
        let record = record.encode()?;
        let limit = self.quotas.log_segment_bytes.min(MAX_FILE_BYTES);
        if record.len() > limit {
            return quota();
        }
        let mut entries = self.entries(Series::Log)?;
        if let Some(&(id, size)) = entries.last() {
            if size.saturating_add(record.len() as u64) <= limit as u64 {
                let path = Series::Log.path(id);
                let mut bytes = self.read(&path)?;
                if LogRecord::decode_segment(&bytes).error.is_none() {
                    bytes.extend_from_slice(&record);
                    entries.pop();
                    self.check_write(bytes.len())?;
                    let evict = self.plan_evictions(Series::Log, &entries, bytes.len())?;
                    self.write(LOG_DIR, &path, &bytes)?;
                    self.evict(Series::Log, &evict);
                    return Ok(());
                }
            }
        }
        let id = next_id(&entries)?;
        self.check_write(record.len())?;
        let evict = self.plan_evictions(Series::Log, &entries, record.len())?;
        self.write(LOG_DIR, &Series::Log.path(id), &record)?;
        self.evict(Series::Log, &evict);
        Ok(())
    }

    /// Preflight retention without mutating any files. Newer records count
    /// toward quota and are protected from automatic eviction.
    fn plan_evictions(
        &mut self,
        series: Series,
        entries: &Entries,
        incoming: usize,
    ) -> Result<Vec<u32>, PersistError> {
        let (max_files, max_bytes, kind, version) = match series {
            Series::Benchmark => (
                self.quotas.benchmark_files,
                self.quotas.benchmarks_total_bytes,
                Kind::BenchEntry,
                BenchSummary::CURRENT_VERSION,
            ),
            Series::Log => (
                self.quotas.log_segments,
                self.quotas
                    .log_segments
                    .saturating_mul(self.quotas.log_segment_bytes),
                Kind::LogRecord,
                LogRecord::CURRENT_VERSION,
            ),
            Series::Conversation => unreachable!("see plan_conversation_evictions"),
        };
        let mut count = entries.len() + usize::from(incoming != 0);
        let mut bytes =
            total_bytes(entries.iter().map(|(_, n)| *n)).saturating_add(incoming as u64);
        let mut evict = Vec::new();
        for &(id, size) in entries {
            if count <= max_files && bytes <= max_bytes as u64 {
                break;
            }
            let path = series.path(id);
            // Oversized or inaccessible files are left in place for explicit management.
            match self.read(&path) {
                Ok(data) => {
                    if let Err(newer) = refuse_newer(&data, kind, version) {
                        self.issue(&path, IssueKind::ReadOnlyNewer(newer));
                        continue;
                    }
                }
                Err(error) => {
                    self.issue(&path, IssueKind::EvictionFailed(error));
                    continue;
                }
            }
            evict.push(id);
            count -= 1;
            bytes -= size;
        }
        if count > max_files || bytes > max_bytes as u64 {
            return quota();
        }
        Ok(evict)
    }

    fn evict(&mut self, series: Series, ids: &[u32]) -> usize {
        let mut removed = 0;
        for &id in ids {
            let path = series.path(id);
            match self.files.remove(&path) {
                Ok(()) => {
                    removed += 1;
                    if matches!(series, Series::Conversation) {
                        if let Err(error) = self.forget_chat_name(id) {
                            self.issue(crate::CHAT_NAMES_PATH, IssueKind::Io(error));
                        }
                    }
                }
                Err(error) => {
                    self.issue(&path, IssueKind::EvictionFailed(error.into()));
                    break;
                }
            }
        }
        removed
    }

    /// Retry interrupted repairs and trim history to the configured quotas.
    pub fn gc(&mut self) -> Result<GcReport, PersistError> {
        self.check_write(0)?;
        let _ = self.load_settings();
        let _ = self.load_prefs();
        let _ = self.load_model();
        self.list_conversations()?;
        self.load_benchmarks()?;
        self.load_logs()?;
        let bench_entries = self.entries(Series::Benchmark)?;
        let log_entries = self.entries(Series::Log)?;
        let bench = self.plan_evictions(Series::Benchmark, &bench_entries, 0)?;
        let logs = self.plan_evictions(Series::Log, &log_entries, 0)?;
        Ok(GcReport {
            benchmarks_evicted: self.evict(Series::Benchmark, &bench),
            log_segments_evicted: self.evict(Series::Log, &logs),
        })
    }
}

/// Check CRC-validated newer records before replacement or eviction. After a
/// damaged log frame, look for later records so repair does not drop a newer schema.
fn refuse_newer(mut bytes: &[u8], kind: Kind, supported: u16) -> Result<(), PersistError> {
    while !bytes.is_empty() {
        match parse_one(bytes) {
            Ok((frame, used)) => {
                if frame.kind == kind as u16 && frame.version > supported {
                    return Err(PersistError::NewerVersion {
                        kind,
                        found: frame.version,
                        supported,
                    });
                }
                bytes = &bytes[used..];
            }
            Err(_) if kind == Kind::LogRecord => {
                let Some(next) = bytes[1..]
                    .windows(MAGIC.len())
                    .position(|window| window == MAGIC)
                else {
                    break;
                };
                bytes = &bytes[next + 1..];
            }
            Err(_) => break,
        }
    }
    Ok(())
}
