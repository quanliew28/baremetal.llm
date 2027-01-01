//! Saved sessions of `bmllm generate` and `bmllm chat`, and `bmllm session`.
//!
//! Nothing is written without `--save-session`. Without it even a resumed
//! session's page files are changed in memory only. What is saved is in clear
//! text: see `docs/SESSION-PERSISTENCE.md`.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use benchmark::sha256::Sha256;
use compute::Backend;
use context_memory::config::ContextConfig;
use context_memory::page::{FilePageStore, PageStore};
use context_memory::session::{Consent, KeptPageStore, PageHold, SessionVault};
use context_memory::ContextError;
use inference_core::chat::{self, ChatTemplate};
use inference_core::managed_session::{Extras, SessionKey};
use inference_core::{Model, NoHook, Sampler, Session};
use platform_api::WorkerPool;
use platform_hosted::FsFileStore;
use storage_api::{DirEntry, FileStore, StorageError, StoreInfo};
use tokenizer::{Tokenizer, Utf8Stream};

use crate::context_lab;

/// Directory of the vault below `--session-dir`.
const ROOT: &str = "sessions";
const MAX_NAME: usize = 64;
const REMEDY: &str = "a full-cache session cannot be saved; \
     add --context-mode sliding, horizon, hybrid or paged";

/// The session flags as typed.
#[derive(Clone, Debug, Default)]
pub struct Flags {
    pub dir: Option<PathBuf>,
    pub name: Option<String>,
    pub save: bool,
    pub resume: bool,
}

/// What the flags ask for, once they make sense together.
#[derive(Clone, Debug)]
pub struct Request {
    pub dir: PathBuf,
    pub name: String,
    pub save: bool,
    pub resume: bool,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl Flags {
    pub fn given(&self) -> bool {
        self.dir.is_some() || self.name.is_some() || self.save || self.resume
    }

    pub fn request(&self, managed: bool) -> Result<Option<Request>, String> {
        if !self.given() {
            return Ok(None);
        }
        let (Some(dir), Some(name)) = (&self.dir, &self.name) else {
            return Err("sessions need both --session-dir DIR and --session NAME".into());
        };
        if !self.save && !self.resume {
            return Err("add --save-session, --resume or both".into());
        }
        if !valid_name(name) {
            return Err(format!(
                "a session name has 1 to {MAX_NAME} letters, digits, '.', '_' or '-'"
            ));
        }
        if !managed {
            return Err(REMEDY.into());
        }
        Ok(Some(Request {
            dir: dir.clone(),
            name: name.clone(),
            save: self.save,
            resume: self.resume,
        }))
    }
}

/// The files below a directory. When not writing, changes stay in memory, so
/// that a resumed session leaves what was saved as it is.
#[derive(Debug)]
pub struct Overlay {
    disk: FsFileStore,
    write: bool,
    /// Changed paths when not writing; `None` is a removed file.
    changed: BTreeMap<String, Option<Vec<u8>>>,
}

impl Overlay {
    fn new(dir: &Path, write: bool) -> Self {
        Self {
            disk: FsFileStore::new(dir),
            write,
            changed: BTreeMap::new(),
        }
    }
}

impl FileStore for Overlay {
    fn info(&mut self) -> StoreInfo {
        self.disk.info()
    }

    fn list(&mut self, dir: &str) -> Result<Vec<DirEntry>, StorageError> {
        if self.write {
            return self.disk.list(dir);
        }
        let mut out = match self.disk.list(dir) {
            Ok(entries) => entries,
            // A directory that was only created in memory.
            Err(StorageError::NotFound) => Vec::new(),
            Err(e) => return Err(e),
        };
        let prefix = format!("{dir}/");
        for (path, data) in &self.changed {
            let Some(name) = path.strip_prefix(&prefix).filter(|n| !n.contains('/')) else {
                continue;
            };
            out.retain(|e| e.name != name);
            if let Some(data) = data {
                out.push(DirEntry {
                    name: name.into(),
                    size: data.len() as u64,
                    is_dir: false,
                });
            }
        }
        Ok(out)
    }

    fn size(&mut self, path: &str) -> Result<u64, StorageError> {
        match self.changed.get(path) {
            Some(Some(data)) => Ok(data.len() as u64),
            Some(None) => Err(StorageError::NotFound),
            None => self.disk.size(path),
        }
    }

    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, StorageError> {
        match self.changed.get(path) {
            Some(Some(data)) => {
                let from = usize::try_from(offset)
                    .unwrap_or(usize::MAX)
                    .min(data.len());
                let n = buf.len().min(data.len() - from);
                buf[..n].copy_from_slice(&data[from..from + n]);
                Ok(n)
            }
            Some(None) => Err(StorageError::NotFound),
            None => self.disk.read_at(path, offset, buf),
        }
    }

    fn write_atomic(&mut self, path: &str, data: &[u8]) -> Result<(), StorageError> {
        if self.write {
            return self.disk.write_atomic(path, data);
        }
        self.changed.insert(path.into(), Some(data.to_vec()));
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), StorageError> {
        if self.write {
            return self.disk.remove(path);
        }
        self.size(path)?;
        self.changed.insert(path.into(), None);
        Ok(())
    }

    fn create_dir_all(&mut self, dir: &str) -> Result<(), StorageError> {
        if self.write {
            return self.disk.create_dir_all(dir);
        }
        Ok(())
    }
}

/// The number a session is filed under.
fn id_of(name: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(name.as_bytes());
    first_u64(&h.finalize())
}

fn first_u64(digest: &[u8; 32]) -> u64 {
    let mut a = [0; 8];
    a.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(a)
}

fn session_dir(dir: &Path, id: u64) -> PathBuf {
    dir.join(ROOT).join(format!("s{id:016x}"))
}

/// Whether the session has a commit record, whole or not.
fn commits(dir: &Path, id: u64) -> usize {
    let dir = session_dir(dir, id);
    ["a.commit", "b.commit"]
        .iter()
        .filter(|f| dir.join(f).exists())
        .count()
}

/// The digest of the model file.
pub fn model_digest(path: &str) -> Result<[u8; 32], String> {
    let fail = |e: std::io::Error| format!("cannot read {path}: {e}");
    let mut file = std::fs::File::open(path).map_err(fail)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf).map_err(fail)?;
        if n == 0 {
            return Ok(hasher.finalize());
        }
        hasher.update(&buf[..n]);
    }
}

/// The digest of what turns text into tokens.
pub fn tokenizer_digest(tok: &Tokenizer, template: Option<&str>) -> [u8; 32] {
    let mut h = Sha256::new();
    let mut piece = Vec::new();
    for id in 0..tok.vocab_size() as u32 {
        piece.clear();
        tok.piece_bytes(id, &mut piece);
        h.update(&(piece.len() as u64).to_le_bytes());
        h.update(&piece);
    }
    h.update(&[u8::from(tok.add_bos)]);
    for id in [tok.bos, tok.eos] {
        h.update(&id.map_or(u64::MAX, u64::from).to_le_bytes());
    }
    h.update(template.unwrap_or("").as_bytes());
    h.finalize()
}

/// A session being saved, resumed or both.
#[derive(Debug)]
pub struct Stored {
    pub request: Request,
    key: SessionKey,
    vault: SessionVault<Overlay>,
    hold: PageHold,
    /// Tokens of the whole conversation.
    pub history: Vec<u32>,
    files: bool,
}

fn context_error(what: &str, e: ContextError) -> String {
    format!("{what}: {e}")
}

fn open_vault(dir: &Path, write: bool) -> Result<SessionVault<Overlay>, String> {
    // Without `write` nothing reaches the disk, so there is nothing to agree to.
    let consent = Consent::from_user_choice(true).ok_or("no consent")?;
    SessionVault::open(Overlay::new(dir, write), ROOT, u64::MAX, consent)
        .map_err(|e| context_error("session directory", e))
}

impl Stored {
    /// Refuses what would fail later, before the model is loaded.
    pub fn check(request: &Request) -> Result<(), String> {
        let there = commits(&request.dir, id_of(&request.name)) > 0;
        if request.resume && !there {
            return Err(format!(
                "no saved session {} in {}",
                request.name,
                request.dir.display()
            ));
        }
        if !request.resume && there {
            return Err(format!(
                "session {} exists; --resume continues it, or delete it with \
                 `bmllm session delete`",
                request.name
            ));
        }
        Ok(())
    }

    pub fn new(request: Request, model: [u8; 32], tokenizer: [u8; 32]) -> Result<Self, String> {
        if request.save {
            eprintln!(
                "session: saved files are not encrypted; anyone who can read {} can read \
                 the conversation",
                request.dir.display()
            );
        }
        let vault = open_vault(&request.dir, request.save)?;
        Ok(Self {
            key: SessionKey {
                session: id_of(&request.name),
                model,
                tokenizer,
            },
            vault,
            hold: PageHold::default(),
            history: Vec::new(),
            files: false,
            request,
        })
    }

    /// The two numbers that pages carry and are checked against.
    pub fn page_identity(&self) -> (u64, u64) {
        (self.key.session, first_u64(&self.key.model))
    }

    /// Page files of this session, inside its directory so that deleting it
    /// takes them, and kept while a saved generation names them.
    pub fn page_store(&mut self, config: &ContextConfig) -> Result<Box<dyn PageStore>, String> {
        let dir = self
            .vault
            .page_dir(self.key.session)
            .map_err(|e| context_error("session directory", e))?;
        let disk = Overlay::new(&self.request.dir, self.request.save);
        let store = FilePageStore::new(disk, &dir, config.params.cold_budget)
            .map_err(|e| context_error("page store", e))?
            .with_write_budget(
                config.params.write_budget_per_mtok,
                config.params.page_tokens,
            );
        self.files = true;
        eprintln!("session: pages are kept in {dir} below the session directory");
        Ok(Box::new(KeptPageStore::new(
            Box::new(store),
            self.hold.clone(),
        )))
    }

    /// Checked right after opening: only managed context memory can be saved.
    pub fn accepts(session: &Session<'_, '_>) -> Result<(), String> {
        session.managed().map(|_| ()).ok_or_else(|| REMEDY.into())
    }

    pub fn resume(
        &mut self,
        session: &mut Session<'_, '_>,
        config: &ContextConfig,
    ) -> Result<(), String> {
        if !self.request.resume {
            return Ok(());
        }
        let records = commits(&self.request.dir, self.key.session);
        let whole = self
            .vault
            .generations(self.key.session)
            .map_err(|e| context_error("cannot resume", e))?
            .len();
        if whole == 0 {
            return Err(
                "cannot resume: the saved session is damaged, no generation is whole".into(),
            );
        }
        let hold = self.files.then_some(&self.hold);
        let restored = session
            .load_session(&mut self.vault, &self.key, config, hold)
            .map_err(|e| context_error("cannot resume", e))?;
        if whole < records {
            eprintln!("session: a generation is damaged and was passed over");
        }
        self.history = restored.history.unwrap_or_default();
        eprintln!(
            "session: resumed {} at position {} (generation {})",
            self.request.name,
            session.position(),
            restored.generation
        );
        Ok(())
    }

    pub fn save(
        &mut self,
        session: &mut Session<'_, '_>,
        config: &ContextConfig,
    ) -> Result<(), String> {
        if !self.request.save {
            return Ok(());
        }
        let extras = Extras {
            sampler: &[],
            orbital: &[],
            history: Some(&self.history),
        };
        let hold = self.files.then_some(&self.hold);
        let report = session
            .save_session(&mut self.vault, &self.key, config, extras, hold)
            .map_err(|e| context_error("cannot save", e))?;
        let name = format!("{ROOT}/s{:016x}/name", self.key.session);
        FsFileStore::new(&self.request.dir)
            .write_atomic(&name, self.request.name.as_bytes())
            .map_err(|e| format!("cannot save: {e:?}"))?;
        eprintln!(
            "session: saved {} at position {} (generation {}, {} B)",
            self.request.name,
            session.position(),
            report.generation,
            report.bytes
        );
        Ok(())
    }
}

/// What a chat needs besides the session.
pub struct Chat<'c, 'm, 'a> {
    pub session: &'c mut Session<'m, 'a>,
    pub model: &'c Model<'a>,
    pub tokenizer: &'c Tokenizer,
    pub template: Option<&'c str>,
    pub sampler: &'c mut Sampler,
    pub backend: &'c dyn Backend,
    pub pool: &'c dyn WorkerPool,
    /// Most tokens of one reply.
    pub reply: usize,
    pub print_ids: bool,
    pub config: Option<&'c ContextConfig>,
}

/// One message per line of standard input, one reply each. A saving session is
/// written after every reply.
pub fn chat(mut c: Chat<'_, '_, '_>, mut stored: Option<&mut Stored>) -> Result<(), String> {
    let qwen35 = chat::detect_qwen35(c.model.is_qwen35(), c.template);
    let template = if qwen35 {
        ChatTemplate::ChatMl
    } else {
        ChatTemplate::detect(c.template)
    };
    let end_turn = chat::end_of_turn_token(template, c.tokenizer);
    let suffix = if qwen35 {
        chat::qwen35_end_turn_suffix(c.tokenizer)
    } else if template == ChatTemplate::ChatMl {
        // The template's newline after the end of a turn.
        let mut ids = Vec::new();
        c.tokenizer
            .encode("\n", false, c.session.context_len(), &mut ids)
            .map_err(|e| format!("tokenize error: {e:?}"))?;
        ids
    } else {
        chat::end_turn_suffix(template, c.tokenizer)
    };
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| format!("cannot read the message: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let tokens = if qwen35 {
            chat::qwen35_turn_tokens(c.tokenizer, &line, false)
        } else {
            chat::user_turn_tokens(template, c.tokenizer, &line, c.session.position() == 0)
        };
        run(&mut c, &tokens, &mut stored)?;
        let mut reply = Vec::new();
        let mut text = Utf8Stream::default();
        let mut piece = Vec::new();
        let mut ended = false;
        while reply.len() < c.reply && !ended {
            let next = c.sampler.sample(c.session.logits());
            ended = Some(next) == end_turn
                || Some(next) == c.tokenizer.eos
                || (qwen35 && chat::qwen35_is_stop_token(c.tokenizer, next));
            if !ended {
                reply.push(next);
                if !c.print_ids {
                    piece.clear();
                    c.tokenizer.piece_bytes(next, &mut piece);
                    text.push(&piece, &mut |s| print!("{s}"));
                    let _ = std::io::stdout().flush();
                }
            }
            run(&mut c, &[next], &mut stored)?;
        }
        if c.print_ids {
            println!("{reply:?}");
        } else {
            println!();
        }
        // A reply cut at its limit is closed, so the next turn starts clean.
        let mut close = Vec::new();
        if !ended {
            close.extend(end_turn);
        }
        close.extend_from_slice(&suffix);
        run(&mut c, &close, &mut stored)?;
        if let (Some(s), Some(config)) = (stored.as_deref_mut(), c.config) {
            s.save(c.session, config)?;
        }
    }
    Ok(())
}

fn run(
    c: &mut Chat<'_, '_, '_>,
    tokens: &[u32],
    stored: &mut Option<&mut Stored>,
) -> Result<(), String> {
    let done = match tokens {
        [] => return Ok(()),
        &[one] => c.session.decode(one, c.backend, c.pool, &mut NoHook),
        many => c.session.prefill(many, c.backend, c.pool, &mut NoHook),
    };
    done.map_err(|e| format!("chat error: {}", context_lab::explain(c.session, e)))?;
    if let Some(s) = stored {
        s.history.extend_from_slice(tokens);
    }
    Ok(())
}

const USAGE: &str = "\
usage:
  bmllm session list --session-dir DIR
  bmllm session delete --session-dir DIR --session NAME";

fn name_of(dir: &Path, id: u64) -> Option<String> {
    let text = std::fs::read_to_string(session_dir(dir, id).join("name")).ok()?;
    (valid_name(&text) && id_of(&text) == id).then_some(text)
}

/// `bmllm session list|delete`.
pub fn run_command(args: &[String]) -> Result<(), String> {
    let (mut dir, mut name, mut verb) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || {
            it.next()
                .ok_or_else(|| format!("missing value for {a}"))
                .cloned()
        };
        match a.as_str() {
            "--session-dir" => dir = Some(PathBuf::from(value()?)),
            "--session" => name = Some(value()?),
            "list" | "delete" if verb.is_none() => verb = Some(a.as_str()),
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(USAGE.into()),
        }
    }
    let (Some(verb), Some(dir)) = (verb, dir) else {
        return Err(USAGE.into());
    };
    if verb == "list" {
        if !dir.join(ROOT).is_dir() {
            println!("no saved sessions");
            return Ok(());
        }
        let mut vault = open_vault(&dir, false)?;
        let saved = vault.list().map_err(|e| context_error("cannot list", e))?;
        if saved.is_empty() {
            println!("no saved sessions");
        }
        for s in saved {
            println!(
                "{} generation={} bytes={}",
                name_of(&dir, s.session).unwrap_or_else(|| format!("#{:016x}", s.session)),
                s.generation,
                s.bytes
            );
        }
        return Ok(());
    }
    let name = name.ok_or(USAGE)?;
    let id = id_of(&name);
    let own = session_dir(&dir, id);
    if !valid_name(&name) || !own.is_dir() {
        return Err(format!("no saved session {name} in {}", dir.display()));
    }
    open_vault(&dir, true)?
        .delete(id)
        .map_err(|e| context_error("cannot delete", e))?;
    let _ = std::fs::remove_file(own.join("name"));
    // Only if empty: other files are not ours to remove.
    let _ = std::fs::remove_dir(own.join("pages"));
    let _ = std::fs::remove_dir(&own);
    println!("deleted {name}");
    Ok(())
}
