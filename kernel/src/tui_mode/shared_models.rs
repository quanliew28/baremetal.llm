//! `KernelModelHost`'s models in the shared files (`bmllm.files=on`,
//! `bmllm.msc=ram`). The rules are in `docs/usb-files/MODELS.md`; what can be
//! tested without the phone is in `model_store::shared`.

use super::*;
use crate::files::{Files, Shared};
use core::cell::RefMut;
use file_share::both::DISK;
use file_share::FileError;
use model_store::shared::{self, Facts, LoadMode, SharedModel, Verifying, VolumeStore};

/// The bytes hashed in one turn of the main loop.
const VERIFY_PIECE: u64 = 2 << 20;

/// Ids of these rows; the catalogue's own count up from zero.
const IDS: usize = 1 << 16;

/// What was chosen for a shared model.
pub(super) struct Plan {
    pub(super) mode: LoadMode,
    why: &'static str,
    facts: Facts,
    pub(super) model: SharedModel,
}

struct Row {
    model: SharedModel,
    result: Result<ModelInfo, ModelError>,
}

/// The files, and the models in them as last listed.
pub(super) struct Shelf {
    pub(super) files: Shared,
    rows: Vec<Row>,
    /// The context of the last selection, for the estimate on the screen.
    context: usize,
    /// The row being verified, and how far.
    verifying: Option<(usize, Verifying)>,
}

impl Shelf {
    pub(super) fn new(files: Shared) -> Self {
        Self {
            files,
            rows: Vec::new(),
            context: 512,
            verifying: None,
        }
    }
}

/// Whether `id` is one of these rows.
pub(super) fn is_shared(id: usize) -> bool {
    id >= IDS
}

/// Never waited for: whoever holds the files is further up this very stack.
pub(super) fn borrow(files: &Shared) -> Result<RefMut<'_, Files>, ModelHostError> {
    files
        .try_borrow_mut()
        .map_err(|_| ModelHostError::new(ModelErrorKind::Other, "the files are in use"))
}

fn on_disk(model: &SharedModel) -> bool {
    model
        .path()
        .strip_prefix(DISK)
        .is_some_and(|rest| rest.starts_with('/'))
}

fn kind_of(model: &SharedModel) -> ModelSourceKind {
    match on_disk(model) {
        true => ModelSourceKind::UsbDisk,
        false => ModelSourceKind::Memory,
    }
}

fn source_word(model: &SharedModel) -> &'static str {
    match on_disk(model) {
        true => "usb-disk",
        false => "memory",
    }
}

/// The row as the catalogue's own entries are.
pub(super) fn entry_of(id: usize, model: &SharedModel) -> CatalogEntry {
    let name = model.name.rsplit('/').next().unwrap_or(&model.name);
    CatalogEntry {
        id,
        name: String::from(name),
        source: ModelSource::File {
            path: format!("files:{}", model.path()),
        },
        size: model.size(),
        shard_count: model.shard_count,
        shards: model.paths(),
        split_error: model.split_error,
    }
}

pub(super) fn gone() -> ModelHostError {
    ModelHostError::new(
        ModelErrorKind::Other,
        "the file changed or is gone; open the list again",
    )
}

impl KernelModelHost {
    fn row(&self, id: usize) -> Option<&Row> {
        self.shared.as_ref()?.rows.get(id.checked_sub(IDS)?)
    }

    /// Looks through the files again and adds them to the listing.
    pub(super) fn list_shared(&mut self, entries: &mut Vec<TuiModelEntry>) {
        let Some(shelf) = &mut self.shared else {
            return;
        };
        let Ok(mut files) = shelf.files.try_borrow_mut() else {
            return;
        };
        let mut old = core::mem::take(&mut shelf.rows);
        for model in shared::scan(&files.volume) {
            // An equal one has the same content: its header need not be read.
            let result = match old.iter().position(|row| row.model == model) {
                Some(at) => old.swap_remove(at).result,
                None => shared::inspect(&mut VolumeStore(&mut files.volume), &model),
            };
            let entry = entry_of(IDS + shelf.rows.len(), &model);
            let mut row = row_from_inspect(&entry, result.clone(), None);
            row.source = kind_of(&model);
            if let Some(why) = result.as_ref().ok().and_then(shared::refusal) {
                row.supported = false;
                row.note = Some(why);
            }
            entries.push(row);
            shelf.rows.push(Row { model, result });
        }
    }

    pub(super) fn shared_changed(&self) -> bool {
        let Some(shelf) = &self.shared else {
            return false;
        };
        let Ok(files) = shelf.files.try_borrow() else {
            return false;
        };
        let now = shared::scan(&files.volume);
        !now.iter().eq(shelf.rows.iter().map(|row| &row.model))
    }

    /// What `choose` goes by, now.
    fn facts(&self, model: &SharedModel, info: &ModelInfo, total: u64) -> Facts {
        let heap = crate::board::heap::stats();
        Facts {
            total,
            file_bytes: model.size(),
            largest_file: model.files.iter().map(|f| f.size).max().unwrap_or(0),
            free: self.memory_budget().available,
            largest_block: heap.largest_free_block,
            in_memory: !on_disk(model),
            repacks: self.repack.is_some() && matches!(info.quant.as_str(), "Q4_0" | "Q8_0"),
        }
    }

    pub(super) fn inspect_shared(&mut self, id: usize) -> Result<ModelDetails, ModelHostError> {
        let context = self.shared.as_ref().map_or(512, |s| s.context);
        let row = self.row(id).ok_or_else(gone)?;
        let info = row
            .result
            .as_ref()
            .map_err(|e| map_model_error(e.clone()))?;
        let asked = info
            .context_len
            .map_or(context, |max| context.min(max as usize));
        let (mut estimate, error) = match self.estimate_at(info, asked.max(1)) {
            Ok(view) => (Some(view), None),
            Err(reason) => (None, Some(reason)),
        };
        if let Some(view) = &mut estimate {
            view.fits = shared::choose(&self.facts(&row.model, info, view.total)).is_ok();
        }
        let entry = entry_of(id, &row.model);
        let mut details = detail_from_inspect(&entry, info, None, estimate, error);
        details.source = kind_of(&row.model);
        if let Some(why) = shared::refusal(info) {
            details.supported = false;
            details.unsupported_reason = Some(why);
        }
        Ok(details)
    }

    pub(super) fn verify_shared(&mut self, id: usize) -> Result<IntegrityState, ModelHostError> {
        let model = self.row(id).ok_or_else(gone)?.model.clone();
        let shelf = self.shared.as_ref().ok_or_else(gone)?;
        let mut files = borrow(&shelf.files)?;
        if !model.unchanged(&files.volume) {
            return Err(gone());
        }
        shared::verify(&mut VolumeStore(&mut files.volume), &model)
            .map(|(identity, integrity)| identity_state(&identity, &integrity))
            .map_err(map_model_error)
    }

    pub(super) fn verify_shared_step(&mut self, id: usize) -> Result<VerifyStep, ModelHostError> {
        let under_way = self.shared.as_mut().and_then(|s| s.verifying.take());
        let mut work = match under_way {
            Some((of, work)) if of == id => work,
            _ => {
                let model = self.row(id).ok_or_else(gone)?.model.clone();
                Verifying::new(model).map_err(map_model_error)?
            }
        };
        let shelf = self.shared.as_mut().ok_or_else(gone)?;
        let mut files = borrow(&shelf.files)?;
        // Another content, or the disk at the computer: the digest is of
        // neither.
        if !work.model().unchanged(&files.volume) {
            return Err(gone());
        }
        let step = work
            .step(&mut VolumeStore(&mut files.volume), VERIFY_PIECE)
            .map_err(map_model_error)?;
        drop(files);
        Ok(match step {
            Some((identity, integrity)) => VerifyStep::Done(identity_state(&identity, &integrity)),
            None => {
                let (done, total) = work.progress();
                shelf.verifying = Some((id, work));
                VerifyStep::Working { done, total }
            }
        })
    }

    pub(super) fn shared_verify_cancel(&mut self) {
        if let Some(shelf) = &mut self.shared {
            shelf.verifying = None;
        }
    }

    /// How the model of row `id` would be loaded, or why it is not.
    pub(super) fn plan_shared(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Result<Plan, ModelHostError> {
        let row = self.row(id).ok_or_else(gone)?;
        let model = row.model.clone();
        let info = row.result.clone().map_err(map_model_error)?;
        let refused = |kind, why: String| {
            println!(
                "BMLLM: MODEL_SOURCE refused source={} bytes={} path=\"{}\" reason=\"{}\"",
                source_word(&model),
                model.size(),
                model.path(),
                why
            );
            ModelHostError::new(kind, why)
        };
        if let Some(why) = shared::refusal(&info) {
            return Err(refused(ModelErrorKind::Unsupported, why));
        }
        let longest = longest_context(info.arch.as_deref().unwrap_or(""));
        let mut context = config.context_len.clamp(32, longest);
        if let Some(max) = info.context_len {
            context = context.min(max as usize).max(1);
        }
        let total = self
            .estimate_at(&info, context)
            .map_err(|why| refused(ModelErrorKind::Corrupt, format!("memory estimate: {why}")))?
            .total;
        if let Some(shelf) = &mut self.shared {
            shelf.context = context;
        }
        let facts = self.facts(&model, &info, total);
        let choice =
            shared::choose(&facts).map_err(|why| refused(ModelErrorKind::OutOfBudget, why))?;
        Ok(Plan {
            mode: choice.mode,
            why: choice.why,
            facts,
            model,
        })
    }

    pub(super) fn select_shared(
        &mut self,
        id: usize,
        config: &SelectConfig,
        start_ns: u64,
    ) -> Result<SelectedModel, ModelHostError> {
        let Plan {
            mode,
            why,
            facts,
            model,
        } = self.plan_shared(id, config)?;
        let first = self.load_shared(id, &model, mode, why, config, start_ns);
        match (first, facts.other(mode)) {
            (Err(e), Some(other)) if e.kind == ModelErrorKind::OutOfBudget => {
                self.load_shared(id, &model, other.mode, other.why, config, start_ns)
            }
            (done, _) => done,
        }
    }

    fn load_shared(
        &mut self,
        id: usize,
        model: &SharedModel,
        mode: LoadMode,
        why: &str,
        config: &SelectConfig,
        start_ns: u64,
    ) -> Result<SelectedModel, ModelHostError> {
        let heap_before = crate::board::heap::stats().free_bytes;
        let budget = self.memory_budget();
        let files = self.shared.as_ref().ok_or_else(gone)?.files.clone();
        // Held while the bytes are taken, so the disk stays on this side.
        let (bytes, identity, integrity) = {
            let mut files = borrow(&files)?;
            if !model.unchanged(&files.volume) {
                return Err(gone());
            }
            let bytes = match mode {
                LoadMode::Copy => ModelBytes::Owned(
                    shared::load_copy(&mut VolumeStore(&mut files.volume), model, budget)
                        .map_err(map_model_error)?,
                ),
                LoadMode::InPlace => {
                    let mut pins = Vec::new();
                    pins.try_reserve_exact(model.files.len()).map_err(|_| {
                        ModelHostError::new(ModelErrorKind::OutOfBudget, "out of memory")
                    })?;
                    for file in &model.files {
                        let pin = files.volume.memory.pin(&file.path).map_err(|e| {
                            let kind = match e {
                                FileError::Full => ModelErrorKind::OutOfBudget,
                                _ => ModelErrorKind::Other,
                            };
                            ModelHostError::new(kind, format!("the file cannot be held: {e:?}"))
                        })?;
                        pins.push(pin);
                    }
                    ModelBytes::Pinned(pins)
                }
            };
            let views: Vec<&[u8]> = match &bytes {
                ModelBytes::Owned(shards) => shards.shards().iter().map(|s| s.bytes()).collect(),
                ModelBytes::Pinned(pins) => pins.iter().map(|p| &p[..]).collect(),
                ModelBytes::Embedded(bytes) => alloc::vec![*bytes],
            };
            let (identity, integrity) =
                shared::identify(&mut VolumeStore(&mut files.volume), model, &views)
                    .map_err(map_model_error)?;
            drop(views);
            (bytes, identity, integrity)
        };
        let state = identity_state(&identity, &integrity);
        let entry = entry_of(id, model);
        let sha256 = identity.as_str().to_string();
        let mut selected = self.build_selected(&entry, bytes, state, sha256, start_ns, config)?;
        selected.source = kind_of(model);
        let ns = self.clock.now_ns().saturating_sub(start_ns);
        println!(
            "BMLLM: MODEL_SOURCE shared source={} bytes={} mode={} heap_before={} heap_after={} ms={} path=\"{}\" why=\"{}\"",
            source_word(model),
            model.size(),
            mode.as_str(),
            heap_before,
            crate::board::heap::stats().free_bytes,
            ns / 1_000_000,
            model.path(),
            why
        );
        #[cfg(feature = "alioth-gpu-infer")]
        crate::gpu_mode::set_in_use(false);
        self.profiler.record_model_load(model.size(), ns);
        self.profiler.record_peak_heap(crate::ALLOC.peak_bytes());
        self.profiler
            .record_alloc_failures(crate::ALLOC.alloc_failures());
        Ok(selected.with_note(format!("{}: {why}", mode.as_str())))
    }

    /// The row's own marks on a model that the staged load built.
    pub(super) fn loaded_shared(
        &mut self,
        mut selected: SelectedModel,
        model: &SharedModel,
        plan: &Plan,
    ) -> SelectedModel {
        selected.source = kind_of(model);
        println!(
            "BMLLM: MODEL_SOURCE shared source={} bytes={} mode={} heap_after={} path=\"{}\" why=\"{}\"",
            source_word(model),
            model.size(),
            plan.mode.as_str(),
            crate::board::heap::stats().free_bytes,
            model.path(),
            plan.why
        );
        selected.with_note(format!("{}: {}", plan.mode.as_str(), plan.why))
    }
}
