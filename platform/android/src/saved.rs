//! Saved sessions on disk (Phase 69 in the app): the directory, the page
//! directories that live sessions hold, what is saved beside the engine's
//! state, and listing and deleting. Nothing here is encrypted.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use context_memory::session::{Consent, SessionVault};
use platform_hosted::FsFileStore;

use crate::engine::json_escape;

/// Below the application's private files directory.
pub(crate) const ROOT: &str = "saved-sessions";
const INFO: &str = "info";
const META_VERSION: u32 = 1;
const COMMITS: [&str; 2] = ["a.commit", "b.commit"];

/// Held over every change of the directory, so that a sweep never sees a save
/// half done.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sessions that have pages in the directory open, by directory.
fn live() -> MutexGuard<'static, HashMap<PathBuf, usize>> {
    static LIVE: OnceLock<Mutex<HashMap<PathBuf, usize>>> = OnceLock::new();
    LIVE.get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn session_dir(files_dir: &str, id: u64) -> PathBuf {
    Path::new(files_dir).join(ROOT).join(format!("s{id:016x}"))
}

fn has_commit(dir: &Path) -> bool {
    COMMITS.iter().any(|c| dir.join(c).exists())
}

/// A live session's claim on its page files. Dropping it removes them only if
/// nothing was saved and no other session holds them.
#[derive(Debug)]
pub(crate) struct VaultPages(PathBuf);

impl VaultPages {
    pub(crate) fn claim(files_dir: &str, id: u64) -> Self {
        let dir = session_dir(files_dir, id);
        *live().entry(dir.clone()).or_insert(0) += 1;
        Self(dir)
    }
}

impl Drop for VaultPages {
    fn drop(&mut self) {
        let _guard = lock();
        let mut live = live();
        let Some(count) = live.get_mut(&self.0) else {
            return;
        };
        *count -= 1;
        if *count == 0 {
            live.remove(&self.0);
            if !has_commit(&self.0) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
    }
}

/// The directory of one session in the vault.
pub(crate) fn page_path(id: u64) -> String {
    format!("{ROOT}/s{id:016x}/pages")
}

fn ids(files_dir: &str) -> Vec<u64> {
    let Ok(entries) = std::fs::read_dir(Path::new(files_dir).join(ROOT)) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|e| parse_id(e.file_name().to_str()?.strip_prefix('s')?))
        .collect()
}

pub(crate) fn parse_id(text: &str) -> Option<u64> {
    (text.len() == 16 && text.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u64::from_str_radix(text, 16).ok())
        .flatten()
}

/// Removes what a killed process left: directories without a commit record
/// that no live session holds. A directory with one is never touched.
pub(crate) fn sweep(files_dir: &str) {
    if files_dir.is_empty() {
        return;
    }
    let _guard = lock();
    for id in ids(files_dir) {
        let dir = session_dir(files_dir, id);
        if !has_commit(&dir) && !live().contains_key(&dir) {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// The vault, only with the user's consent.
pub(crate) fn vault(files_dir: &str, consent: bool) -> Result<SessionVault<FsFileStore>, String> {
    let consent = Consent::from_user_choice(consent).ok_or(
        "ConsentNeeded: saving is off. Turn on keeping sessions on this phone in the Context tab.",
    )?;
    if files_dir.is_empty() {
        return Err("Storage: the app gave no files directory".to_string());
    }
    std::fs::create_dir_all(files_dir).map_err(|e| format!("Storage: {e}"))?;
    // The disk itself is the limit: a full one is reported by the write.
    SessionVault::open(FsFileStore::new(files_dir), ROOT, u64::MAX, consent)
        .map_err(|e| format!("Storage: {e}"))
}

/// What the list shows; holds no text of the conversation.
pub(crate) fn write_info(
    files_dir: &str,
    id: u64,
    model: &str,
    saved_ms: u64,
    tokens: u64,
) -> Result<(), String> {
    let path = session_dir(files_dir, id).join(INFO);
    std::fs::write(path, format!("{saved_ms}\n{tokens}\n{model}"))
        .map_err(|e| format!("Storage: {e}"))
}

fn bytes_below(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries.flatten().fold(0, |n, e| {
        n + match e.metadata() {
            Ok(m) if m.is_dir() => bytes_below(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        }
    })
}

/// The saved sessions, newest first, as a JSON array. Reading it needs no
/// consent, so that what is stored can always be seen and deleted.
pub(crate) fn list(files_dir: &str) -> String {
    let mut found: Vec<(u64, u64, u64, u64, String)> = Vec::new();
    if !files_dir.is_empty() {
        let _guard = lock();
        for id in ids(files_dir) {
            let dir = session_dir(files_dir, id);
            if !has_commit(&dir) {
                continue;
            }
            let info = std::fs::read_to_string(dir.join(INFO)).unwrap_or_default();
            let mut lines = info.splitn(3, '\n');
            let mut number = || lines.next().and_then(|l| l.parse().ok()).unwrap_or(0);
            let (saved_ms, tokens) = (number(), number());
            let model = lines.next().unwrap_or("").to_string();
            found.push((saved_ms, id, bytes_below(&dir), tokens, model));
        }
    }
    found.sort_unstable_by(|a, b| b.cmp(a));
    let items: Vec<String> = found
        .iter()
        .map(|(saved_ms, id, bytes, tokens, model)| {
            format!(
                "{{\"id\":\"{id:016x}\",\"saved_ms\":{saved_ms},\"bytes\":{bytes},\"tokens\":{tokens},\"model\":\"{}\"}}",
                json_escape(model)
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

/// Removes one saved session. Page files that a live session is using stay
/// with it, and go when it does.
pub(crate) fn delete(files_dir: &str, id: u64) -> Result<(), String> {
    if files_dir.is_empty() {
        return Ok(());
    }
    let _guard = lock();
    let dir = session_dir(files_dir, id);
    if !dir.exists() {
        return Ok(());
    }
    let failed = |e: std::io::Error| format!("Storage: cannot delete: {e}");
    if !live().contains_key(&dir) {
        return std::fs::remove_dir_all(&dir).map_err(failed);
    }
    // The commit records first: what is left never looks like a session.
    for name in COMMITS {
        match std::fs::remove_file(dir.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(failed(e)),
            _ => {}
        }
    }
    for entry in std::fs::read_dir(&dir).map_err(failed)?.flatten() {
        if entry.path().is_file() {
            std::fs::remove_file(entry.path()).map_err(failed)?;
        }
    }
    Ok(())
}

pub(crate) fn delete_all(files_dir: &str) -> Result<(), String> {
    for id in ids(files_dir) {
        delete(files_dir, id)?;
    }
    Ok(())
}

/// What the app keeps beside the engine's state. The token history and the
/// factual records are saved by their own fields.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Meta {
    /// The resolved choice the session runs.
    pub choice: String,
    pub context_len: u64,
    pub thinking: bool,
    pub template_policy: bool,
    pub template_incomplete: bool,
    pub replayable: bool,
    pub template_history: Vec<u32>,
    /// Saved sessions of this conversation, this one included.
    pub lineage: Vec<u64>,
    /// The messages on screen, as the app wrote them.
    pub chat: String,
}

impl Meta {
    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&META_VERSION.to_le_bytes());
        out.extend_from_slice(&self.context_len.to_le_bytes());
        out.extend_from_slice(&[
            u8::from(self.thinking),
            u8::from(self.template_policy),
            u8::from(self.template_incomplete),
            u8::from(self.replayable),
        ]);
        for text in [&self.choice, &self.chat] {
            out.extend_from_slice(&(text.len() as u64).to_le_bytes());
            out.extend_from_slice(text.as_bytes());
        }
        out.extend_from_slice(&(self.template_history.len() as u64).to_le_bytes());
        for t in &self.template_history {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&(self.lineage.len() as u64).to_le_bytes());
        for id in &self.lineage {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    pub(crate) fn decode(mut bytes: &[u8]) -> Result<Self, String> {
        let bad = || "Damaged: the saved session's notes cannot be read".to_string();
        let take = |bytes: &mut &[u8], n: u64| {
            let n = usize::try_from(n).ok().filter(|&n| n <= bytes.len())?;
            let (head, tail) = bytes.split_at(n);
            *bytes = tail;
            Some(head.to_vec())
        };
        let number = |bytes: &mut &[u8], n: u64| {
            let mut all = [0u8; 8];
            let got = take(bytes, n)?;
            all[..got.len()].copy_from_slice(&got);
            Some(u64::from_le_bytes(all))
        };
        let mut read = || {
            if number(&mut bytes, 4)? != u64::from(META_VERSION) {
                return None;
            }
            let context_len = number(&mut bytes, 8)?;
            let flags = take(&mut bytes, 4)?;
            let mut text = || {
                let n = number(&mut bytes, 8)?;
                String::from_utf8(take(&mut bytes, n)?).ok()
            };
            let (choice, chat) = (text()?, text()?);
            let n = number(&mut bytes, 8)?;
            let template_history = take(&mut bytes, n.checked_mul(4)?)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let n = number(&mut bytes, 8)?;
            let lineage = take(&mut bytes, n.checked_mul(8)?)?
                .chunks_exact(8)
                .filter_map(|c| c.try_into().ok().map(u64::from_le_bytes))
                .collect();
            Some(Meta {
                choice,
                context_len,
                thinking: flags[0] != 0,
                template_policy: flags[1] != 0,
                template_incomplete: flags[2] != 0,
                replayable: flags[3] != 0,
                template_history,
                lineage,
                chat,
            })
        };
        read().ok_or_else(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> String {
        let dir = std::env::temp_dir().join(format!("bmllm-saved-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.to_str().unwrap().to_string()
    }

    fn put(files: &str, id: u64, name: &str) -> PathBuf {
        let path = session_dir(files, id).join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"x").unwrap();
        path
    }

    #[test]
    fn sweep_keeps_saved_and_held_pages() {
        let files = temp("sweep");
        let saved = put(&files, 1, "pages/p0000000000000000.kv");
        put(&files, 1, "a.commit");
        let held = put(&files, 2, "pages/p0000000000000000.kv");
        let left = put(&files, 3, "pages/p0000000000000000.kv");
        let claim = VaultPages::claim(&files, 2);
        sweep(&files);
        assert!(saved.exists() && held.exists() && !left.exists());

        // The live session goes: its unsaved pages too, the saved ones not.
        let other = VaultPages::claim(&files, 1);
        drop(other);
        drop(claim);
        assert!(saved.exists() && !held.exists());
        std::fs::remove_dir_all(files).unwrap();
    }

    #[test]
    fn delete_leaves_other_sessions_and_live_pages() {
        let files = temp("delete");
        for id in [1, 2] {
            put(&files, id, "a.commit");
            put(&files, id, "a-00000.part");
            put(&files, id, "pages/p0000000000000000.kv");
        }
        let claim = VaultPages::claim(&files, 1);
        delete(&files, 1).unwrap();
        assert!(!session_dir(&files, 1).join("a.commit").exists());
        assert!(session_dir(&files, 1)
            .join("pages/p0000000000000000.kv")
            .exists());
        assert!(session_dir(&files, 2).join("a-00000.part").exists());
        assert!(list(&files).contains("\"id\":\"0000000000000002\""));
        assert!(!list(&files).contains("\"id\":\"0000000000000001\""));
        drop(claim);
        assert!(!session_dir(&files, 1).exists());
        delete_all(&files).unwrap();
        assert_eq!(list(&files), "[]");
        std::fs::remove_dir_all(files).unwrap();
    }

    #[test]
    fn notes_round_trip_and_cut_ones_are_refused() {
        let meta = Meta {
            choice: "preset=sliding\n".into(),
            context_len: 512,
            thinking: true,
            replayable: true,
            template_history: vec![1, 2, 3],
            lineage: vec![7, 9],
            chat: "[]".into(),
            ..Meta::default()
        };
        let bytes = meta.encode();
        assert_eq!(Meta::decode(&bytes).unwrap(), meta);
        for n in 0..bytes.len() {
            assert!(Meta::decode(&bytes[..n]).is_err(), "{n}");
        }
    }
}
