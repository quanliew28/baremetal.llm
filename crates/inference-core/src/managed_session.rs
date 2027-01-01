//! Saving and restoring a session on managed context memory. The container and
//! the vault are in `context_memory::session`; here are the parts only the
//! session knows. See `docs/SESSION-PERSISTENCE.md`.

use alloc::vec::Vec;

use context_memory::config::{ArchKind, ContextConfig};
use context_memory::page::StorageKind;
use context_memory::session::{
    encode_config, Container, PageHold, Reader, SaveReport, SessionVault, Sink, Source, Writer,
    CONFIG_BYTES, EXTRAS, HEAD, RECURRENT,
};
use context_memory::session::{FileStore, StorageError};
use context_memory::ContextError;

use crate::{Session, SessionState};

/// Most bytes of one opaque piece a caller may save.
const MAX_OPAQUE: u64 = 64 << 20;
const HEAD_LEN: usize = 8 + 32 + 32 + 1 + CONFIG_BYTES + 4 + 2 + 8;
/// Floats converted at a time.
const FLOATS: usize = 512;

/// What a saved session belongs to. The digests are the caller's, over the
/// model file and the tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionKey {
    pub session: u64,
    pub model: [u8; 32],
    pub tokenizer: [u8; 32],
}

/// State the caller keeps beside the session, saved with it unread.
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    /// Sampler settings and random generator.
    pub sampler: &'a [u8],
    /// `OrbitalMemory::export`.
    pub orbital: &'a [u8],
    pub history: Option<&'a [u32]>,
}

/// What [`Extras`] held.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Restored {
    pub sampler: Vec<u8>,
    pub orbital: Vec<u8>,
    pub history: Option<Vec<u32>>,
    /// The generation read from a vault; 0 from a plain source.
    pub generation: u64,
}

fn put_floats(w: &mut Writer<'_, '_>, values: &[f32]) -> Result<(), ContextError> {
    let mut bytes = [0u8; FLOATS * 4];
    for chunk in values.chunks(FLOATS) {
        for (b, v) in bytes.chunks_exact_mut(4).zip(chunk) {
            b.copy_from_slice(&v.to_le_bytes());
        }
        w.put(&bytes[..chunk.len() * 4])?;
    }
    Ok(())
}

fn take_floats(r: &mut Reader<'_>, values: &mut [f32]) -> Result<(), ContextError> {
    let mut bytes = [0u8; FLOATS * 4];
    for chunk in values.chunks_mut(FLOATS) {
        let b = &mut bytes[..chunk.len() * 4];
        r.take(b)?;
        for (v, b) in chunk.iter_mut().zip(b.chunks_exact(4)) {
            *v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
    }
    Ok(())
}

fn opaque(r: &mut Reader<'_>) -> Result<Vec<u8>, ContextError> {
    let n = r.u64()?;
    if n > MAX_OPAQUE {
        return Err(ContextError::Corrupt("saved extras are too long"));
    }
    r.bytes(n)
}

fn read_extras(c: &Container, src: &mut dyn Source) -> Result<Restored, ContextError> {
    let mut r = c.section(src, EXTRAS)?;
    let sampler = opaque(&mut r)?;
    let orbital = opaque(&mut r)?;
    let history = match r.u8()? {
        0 => None,
        1 => {
            let n = r.u64()?;
            if n.checked_mul(4) != Some(r.left()) || n > MAX_OPAQUE {
                return Err(ContextError::Corrupt("saved token history"));
            }
            let mut out = Vec::new();
            out.try_reserve_exact(n as usize)
                .map_err(|_| ContextError::AllocFailed)?;
            for _ in 0..n {
                out.push(r.u32()?);
            }
            Some(out)
        }
        _ => return Err(ContextError::Corrupt("saved token history")),
    };
    r.end()?;
    Ok(Restored {
        sampler,
        orbital,
        history,
        generation: 0,
    })
}

const NOT_MANAGED: ContextError =
    ContextError::Unsupported("only sessions on managed context memory can be saved");

impl Session<'_, '_> {
    /// Recurrent state, convolution state and logits; empty where the model
    /// has none.
    fn saved_state(&mut self) -> [&mut [f32]; 3] {
        match &mut self.state {
            SessionState::Llama(s) => [&mut [], &mut [], &mut s.scratch.logits],
            SessionState::Qwen35(q) => q.saved_state(),
            SessionState::Lfm3(s) => s.saved_state(),
        }
    }

    /// The header of what this session would save now.
    fn head(&self, key: &SessionKey, config: &ContextConfig, position: u64) -> Option<Vec<u8>> {
        let m = self.managed()?;
        let arch = self.model.context_geometry(0).arch;
        let arch = ArchKind::ALL.iter().position(|a| *a == arch)?;
        let (k, v) = m.window_codecs();
        let mut out = Vec::new();
        out.try_reserve_exact(HEAD_LEN).ok()?;
        out.extend_from_slice(&key.session.to_le_bytes());
        out.extend_from_slice(&key.model);
        out.extend_from_slice(&key.tokenizer);
        out.push(arch as u8);
        out.extend_from_slice(&encode_config(config));
        out.extend_from_slice(&m.rope_digest().to_le_bytes());
        // Bytes of 32 values tell the native types apart.
        out.extend_from_slice(&[k.row_bytes(32) as u8, v.row_bytes(32) as u8]);
        out.extend_from_slice(&position.to_le_bytes());
        Some(out)
    }

    /// Streams the session into `sink`. `config` is the one it was opened
    /// with. Call between steps.
    ///
    /// Pages kept in files are not copied: the store must hold on to them, see
    /// [`context_memory::session::KeptPageStore`].
    pub fn save_to(
        &mut self,
        key: &SessionKey,
        config: &ContextConfig,
        extras: Extras<'_>,
        sink: &mut Sink<'_>,
    ) -> Result<(), ContextError> {
        if self.lost {
            return Err(ContextError::Invalid("the last step lost its results"));
        }
        let dim = self.model.config.dim.max(1);
        if let Some((at, rows)) = &self.media {
            if at + rows.len() / dim > self.pos {
                return Err(ContextError::Unsupported(
                    "a picture or sound is waiting to be read",
                ));
            }
        }
        if extras.sampler.len() as u64 > MAX_OPAQUE
            || extras.orbital.len() as u64 > MAX_OPAQUE
            || extras.history.is_some_and(|h| h.len() as u64 > MAX_OPAQUE)
        {
            return Err(ContextError::Invalid("extras are too long"));
        }
        let head = self.head(key, config, self.pos as u64).ok_or(NOT_MANAGED)?;
        let mut w = Writer::new(sink)?;
        w.begin(HEAD, head.len() as u64)?;
        w.put(&head)?;
        w.end()?;

        let parts = self.saved_state();
        let floats: usize = parts.iter().map(|p| p.len()).sum();
        w.begin(RECURRENT, (3 * 8 + 4 * floats) as u64)?;
        for p in &parts {
            w.u64(p.len() as u64)?;
        }
        for p in &parts {
            put_floats(&mut w, p)?;
        }
        w.end()?;

        let history = extras.history.map_or(0, |h| 8 + 4 * h.len());
        let len = 8 + extras.sampler.len() + 8 + extras.orbital.len() + 1 + history;
        w.begin(EXTRAS, len as u64)?;
        for bytes in [extras.sampler, extras.orbital] {
            w.u64(bytes.len() as u64)?;
            w.put(bytes)?;
        }
        w.u8(u8::from(extras.history.is_some()))?;
        if let Some(h) = extras.history {
            w.u64(h.len() as u64)?;
            for &t in h {
                w.u32(t)?;
            }
        }
        w.end()?;

        self.managed_mut()
            .ok_or(NOT_MANAGED)?
            .export_state(&mut w)?;
        w.finish()
    }

    /// Everything that can be checked, checked; returns the saved position.
    fn check_saved(
        &mut self,
        key: &SessionKey,
        config: &ContextConfig,
        c: &Container,
        src: &mut dyn Source,
    ) -> Result<(usize, Restored), ContextError> {
        let want = self.head(key, config, 0).ok_or(NOT_MANAGED)?;
        let mut r = c.section(src, HEAD)?;
        let got = r.bytes(HEAD_LEN as u64)?;
        r.end()?;
        let mut at = 0;
        for (n, what) in [
            (8, "another session"),
            (32, "another model"),
            (32, "another tokenizer"),
            (1, "another architecture"),
            (CONFIG_BYTES, "another configuration"),
            (4, "another RoPE"),
            (2, "another KV type"),
        ] {
            if got[at..at + n] != want[at..at + n] {
                return Err(ContextError::Mismatch(what));
            }
            at += n;
        }
        let mut position = [0; 8];
        position.copy_from_slice(&got[at..]);
        let position = usize::try_from(u64::from_le_bytes(position))
            .ok()
            .filter(|&p| p <= self.context_len)
            .ok_or(ContextError::Mismatch("longer than this session may get"))?;

        let lens = self.saved_state().map(|p| p.len() as u64);
        let mut r = c.section(src, RECURRENT)?;
        for n in lens {
            if r.u64()? != n {
                return Err(ContextError::Mismatch("model state of another size"));
            }
        }
        if r.left() != 4 * lens.iter().sum::<u64>() {
            return Err(ContextError::Corrupt("saved model state"));
        }
        let extras = read_extras(c, src)?;
        self.managed_mut().ok_or(NOT_MANAGED)?.check_state(c, src)?;
        Ok((position, extras))
    }

    fn apply_saved(
        &mut self,
        c: &Container,
        src: &mut dyn Source,
        position: usize,
    ) -> Result<(), ContextError> {
        self.managed_mut()
            .ok_or(NOT_MANAGED)?
            .import_state(c, src)?;
        if self.managed().map(|m| m.len()) != Some(position) {
            return Err(ContextError::Corrupt("saved position"));
        }
        let mut r = c.section(src, RECURRENT)?;
        r.skip(3 * 8)?;
        for part in self.saved_state() {
            take_floats(&mut r, part)?;
        }
        r.end()?;
        self.pos = position;
        self.media = None;
        self.lost = false;
        Ok(())
    }

    /// Replaces the session's state with a saved one. Everything is checked
    /// first; on any error the session is left empty.
    pub fn restore_from(
        &mut self,
        key: &SessionKey,
        config: &ContextConfig,
        src: &mut dyn Source,
    ) -> Result<Restored, ContextError> {
        let done = Container::open(src).and_then(|c| {
            let (position, extras) = self.check_saved(key, config, &c, src)?;
            self.apply_saved(&c, src, position)?;
            Ok(extras)
        });
        if done.is_err() {
            self.reset();
        }
        done
    }

    /// Saves a new generation in `vault`. `hold` is the one given to the
    /// session's [`context_memory::session::KeptPageStore`]; it is required
    /// when pages are kept in files.
    pub fn save_session<S: FileStore>(
        &mut self,
        vault: &mut SessionVault<S>,
        key: &SessionKey,
        config: &ContextConfig,
        extras: Extras<'_>,
        hold: Option<&PageHold>,
    ) -> Result<SaveReport, ContextError> {
        let m = self.managed().ok_or(NOT_MANAGED)?;
        let in_files = m.page_kind().is_some_and(|k| k != StorageKind::Ram);
        let range = if in_files { m.page_range() } else { (0, 0) };
        if in_files && hold.is_none() {
            return Err(ContextError::Invalid("pages in files need a page hold"));
        }
        if let Some(h) = hold {
            h.set(vault.held_pages(key.session)?);
        }
        let report = vault.save(key.session, range, &mut |sink| {
            self.save_to(key, config, extras, sink)
        });
        if let Some(h) = hold {
            h.set(vault.held_pages(key.session)?);
        }
        report
    }

    /// Restores the newest generation that can be read, else the one before.
    /// The error is the newest one's. With nothing saved the session is not
    /// touched; after any other failed restore it is left empty.
    pub fn load_session<S: FileStore>(
        &mut self,
        vault: &mut SessionVault<S>,
        key: &SessionKey,
        config: &ContextConfig,
        hold: Option<&PageHold>,
    ) -> Result<Restored, ContextError> {
        let m = self.managed().ok_or(NOT_MANAGED)?;
        if m.page_kind().is_some_and(|k| k != StorageKind::Ram) && hold.is_none() {
            return Err(ContextError::Invalid("pages in files need a page hold"));
        }
        // Before anything that may remove a page.
        if let Some(h) = hold {
            h.set(vault.held_pages(key.session)?);
        }
        let generations = vault.generations(key.session)?;
        if generations.is_empty() {
            return Err(ContextError::Storage(StorageError::NotFound));
        }
        // Lets a held page that refused a write be read again.
        self.reset();
        let mut first = None;
        for g in generations {
            let mut src = vault.source(key.session, &g)?;
            match self.restore_from(key, config, &mut src) {
                Ok(mut restored) => {
                    restored.generation = g.number;
                    return Ok(restored);
                }
                Err(e) => first = first.or(Some(e)),
            }
        }
        Err(first.unwrap_or(ContextError::Storage(StorageError::NotFound)))
    }
}
