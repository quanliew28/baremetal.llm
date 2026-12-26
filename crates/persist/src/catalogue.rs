//! The models that have loaded before, so that one that is now missing or
//! different is shown as such and not taken for the same model.
//!
//! An entry is written only for a model that loaded, and it is never a reason
//! to trust a file: the loader still reads and hashes it.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::codec::{frame, parse_exact, Kind, Reader, Writer};
use crate::{ModelSelection, ModelSource, PersistError, Store};

pub const CATALOGUE_PATH: &str = "bmllm/catalogue.bin";
/// The least recently loaded entry makes way for one more.
pub const CATALOGUE_ENTRIES: usize = 32;
const VERSION: u16 = 1;
const MAX_BYTES: usize = 16 * 1024;
const MAX_PATH_BYTES: usize = 256;

/// What the `.sha256` sidecar said when the model last loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checksum {
    /// There was none, or none that could be read.
    Missing = 0,
    Matched = 1,
    /// Loaded in spite of it: only a permissive integrity policy does that.
    Mismatched = 2,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogueEntry {
    pub path: String,
    pub quant: String,
    /// The model's content identity when it last loaded.
    pub sha256_hex: String,
    pub size: u64,
    pub checksum: Checksum,
    /// How many times it has loaded.
    pub loads: u32,
}

/// What is at an entry's path now. A size is all that can be told without
/// reading the file; [`same_content`] decides when it has been read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelState {
    Present,
    Missing,
    SizeChanged(u64),
}

/// Whether a model just read is the one that was saved. An identity that was
/// never recorded settles nothing and is let through.
pub fn same_content(saved: &str, read: &str) -> bool {
    saved.is_empty() || saved.eq_ignore_ascii_case(read)
}

/// Oldest first.
fn encode(entries: &[CatalogueEntry]) -> Result<Vec<u8>, PersistError> {
    let mut w = Writer::default();
    w.u8(entries.len() as u8);
    for e in entries {
        w.str(&e.path)?;
        w.str(&e.quant)?;
        w.str(&e.sha256_hex)?;
        w.u64(e.size);
        w.u8(e.checksum as u8);
        w.u32(e.loads);
    }
    frame(Kind::Catalogue, VERSION, &w.buf)
}

fn decode(bytes: &[u8]) -> Result<Vec<CatalogueEntry>, PersistError> {
    let (version, payload) = parse_exact(bytes, Kind::Catalogue)?;
    if version > VERSION {
        return Err(PersistError::NewerVersion {
            kind: Kind::Catalogue,
            found: version,
            supported: VERSION,
        });
    }
    let mut r = Reader::new(payload);
    let count = usize::from(r.u8()?);
    if count > CATALOGUE_ENTRIES {
        return Err(PersistError::Corrupt("too many catalogue entries"));
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        entries.push(CatalogueEntry {
            path: r.str()?,
            quant: r.str()?,
            sha256_hex: r.str()?,
            size: r.u64()?,
            checksum: match r.u8()? {
                0 => Checksum::Missing,
                1 => Checksum::Matched,
                2 => Checksum::Mismatched,
                _ => return Err(PersistError::Corrupt("unknown checksum state")),
            },
            loads: r.u32()?,
        });
    }
    r.finish()?;
    Ok(entries)
}

impl Store<'_> {
    fn catalogue_entries(&mut self) -> Result<Vec<CatalogueEntry>, PersistError> {
        Ok(self.load(CATALOGUE_PATH, decode)?.unwrap_or_default())
    }

    /// Every model that has loaded, most recent first, with what is there now.
    pub fn catalogue(&mut self) -> Result<Vec<(CatalogueEntry, ModelState)>, PersistError> {
        let mut out = Vec::new();
        for entry in self.catalogue_entries()?.into_iter().rev() {
            let state = match self.files.size(&entry.path) {
                Ok(size) if size == entry.size => ModelState::Present,
                Ok(size) => ModelState::SizeChanged(size),
                Err(storage_api::StorageError::NotFound) => ModelState::Missing,
                Err(error) => return Err(error.into()),
            };
            out.push((entry, state));
        }
        Ok(out)
    }

    fn sidecar(&mut self, path: &str, sha256_hex: &str) -> Checksum {
        let Ok(bytes) = self.read(&format!("{path}.sha256")) else {
            return Checksum::Missing;
        };
        let hex = bytes.get(..64).and_then(|h| core::str::from_utf8(h).ok());
        match hex.filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit())) {
            Some(hex) if hex.eq_ignore_ascii_case(sha256_hex) => Checksum::Matched,
            Some(_) => Checksum::Mismatched,
            None => Checksum::Missing,
        }
    }

    /// Embedded models are part of the image and are not listed.
    pub(crate) fn note_model_loaded(
        &mut self,
        selection: &ModelSelection,
    ) -> Result<(), PersistError> {
        if selection.source != ModelSource::Filesystem || selection.model_id.len() > MAX_PATH_BYTES
        {
            return Ok(());
        }
        let size = self.files.size(&selection.model_id)?;
        let checksum = self.sidecar(&selection.model_id, &selection.sha256_hex);
        let mut entries = self.catalogue_entries()?;
        let mut loads = 1;
        if let Some(at) = entries.iter().position(|e| e.path == selection.model_id) {
            let old = entries.remove(at);
            if old.sha256_hex == selection.sha256_hex {
                loads = old.loads.saturating_add(1);
            }
        }
        if entries.len() >= CATALOGUE_ENTRIES {
            entries.remove(0);
        }
        entries.push(CatalogueEntry {
            path: selection.model_id.to_string(),
            quant: selection.quant.clone(),
            sha256_hex: selection.sha256_hex.clone(),
            size,
            checksum,
            loads,
        });
        self.save_single(
            CATALOGUE_PATH,
            &encode(&entries)?,
            MAX_BYTES,
            Kind::Catalogue,
            VERSION,
        )
    }
}
