//! A selected model's bytes from the shared files, taken a piece a turn before
//! the engine is built from them. What cannot be taken this way is loaded by
//! `select` in one go, which also says why a model is refused; so is a model
//! from a disk, which is mounted anew for every operation: each piece would
//! walk the file's cluster chain from the start. Dropping a [`Stage`] releases
//! everything it holds.

use super::*;
use model_store::staged::Copying;
use model_store::{Integrity as Checked, ModelIdentity};
use tui::model_host::LoadStep;

use model_store::{shared::LoadMode, shared::SharedModel, shared::VolumeStore, staged::Hashing};

/// The time one turn of the loop gives to reading and hashing.
const TURN_NS: u64 = 8_000_000;

enum Work {
    Copy(Copying),
    /// Shared files used where they lie: only hashed.
    InPlace(Vec<file_share::ram::Pin>, Hashing),
    Done(ModelBytes, ModelIdentity, Checked),
}

pub(super) struct Stage {
    id: usize,
    entry: CatalogEntry,
    start_ns: u64,
    turns: u32,
    longest_ns: u64,
    model: SharedModel,
    plan: shared_models::Plan,
    /// Taken and put back by each step; `None` only inside one.
    work: Option<Work>,
}

impl Stage {
    fn progress(&self) -> (u64, u64) {
        match &self.work {
            Some(Work::Copy(copy)) => copy.progress(),
            Some(Work::InPlace(pins, hashing)) => {
                let files: Vec<&[u8]> = pins.iter().map(|p| &p[..]).collect();
                (
                    hashing.done_bytes(&files),
                    files.iter().map(|f| f.len() as u64).sum(),
                )
            }
            _ => (1, 1),
        }
    }
}

impl KernelModelHost {
    pub(super) fn step_load(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Result<LoadStep, ModelHostError> {
        let _loading = crate::thermal::loading();
        let stage = match self.stage.take() {
            Some(stage) if stage.id == id => Some(stage),
            _ => self.begin_stage(id, config),
        };
        let Some(mut stage) = stage else {
            return Ok(LoadStep::Ready);
        };
        let from = self.clock.now_ns();
        // An error drops the stage, and with it what it holds.
        self.advance_stage(&mut stage)?;
        stage.turns += 1;
        stage.longest_ns = stage
            .longest_ns
            .max(self.clock.now_ns().saturating_sub(from));
        let step = match stage.work {
            Some(Work::Done(..)) => LoadStep::Ready,
            _ => {
                let (done, total) = stage.progress();
                LoadStep::Working { done, total }
            }
        };
        self.stage = Some(stage);
        Ok(step)
    }

    fn advance_stage(&mut self, stage: &mut Stage) -> Result<(), ModelHostError> {
        let clock = self.clock;
        let until = clock.now_ns().saturating_add(TURN_NS);
        match stage.work.take() {
            Some(Work::Copy(mut copy)) => {
                let done = self.with_shared(&stage.model, &mut |store| loop {
                    let done = copy.step(store)?;
                    if done || clock.now_ns() >= until {
                        return Ok(done);
                    }
                })?;
                stage.work = Some(match done {
                    true => {
                        let copied = copy.finish().map_err(map_model_error)?;
                        Work::Done(
                            ModelBytes::Owned(copied.shards),
                            copied.identity,
                            copied.integrity,
                        )
                    }
                    false => Work::Copy(copy),
                });
            }
            Some(Work::InPlace(pins, mut hashing)) => {
                let files: Vec<&[u8]> = pins.iter().map(|p| &p[..]).collect();
                let done = loop {
                    let done = hashing.step(&files).map_err(map_model_error)?;
                    if done.is_some() || clock.now_ns() >= until {
                        break done;
                    }
                };
                drop(files);
                stage.work = Some(match done {
                    Some((identity, integrity)) => {
                        Work::Done(ModelBytes::Pinned(pins), identity, integrity)
                    }
                    None => Work::InPlace(pins, hashing),
                });
            }
            done => stage.work = done,
        }
        Ok(())
    }

    /// The files as long as they are the ones chosen and on this side.
    fn with_shared<R>(
        &mut self,
        model: &SharedModel,
        run: &mut dyn FnMut(&mut dyn FileStore) -> Result<R, ModelError>,
    ) -> Result<R, ModelHostError> {
        let shelf = self.shared.as_ref().ok_or_else(shared_models::gone)?;
        let mut files = shared_models::borrow(&shelf.files)?;
        if !model.unchanged(&files.volume) {
            return Err(shared_models::gone());
        }
        run(&mut VolumeStore(&mut files.volume)).map_err(map_model_error)
    }

    /// `None`: nothing to take in steps, or `select` is the one to say why not.
    fn begin_stage(&mut self, id: usize, config: &SelectConfig) -> Option<Stage> {
        // The GPU's model is loaded its own way.
        #[cfg(feature = "alioth-gpu-infer")]
        {
            let entry = self.inspect_cache.iter().map(|c| &c.entry);
            let entry = entry.into_iter().find(|e| e.id == id).cloned();
            if crate::gpu_mode::hung() || entry.is_some_and(|e| self.is_gpu_model(&e)) {
                return None;
            }
        }
        if !shared_models::is_shared(id) {
            return None;
        }
        let start_ns = self.clock.now_ns();
        let plan = self.plan_shared(id, config).ok()?;
        let model = plan.model.clone();
        let paths = model.paths();
        let budget = self.memory_budget();
        let shelf = self.shared.as_ref()?;
        let mut files = shared_models::borrow(&shelf.files).ok()?;
        if !model.unchanged(&files.volume) {
            return None;
        }
        let work = match plan.mode {
            LoadMode::Copy => {
                let store = &mut VolumeStore(&mut files.volume);
                Work::Copy(Copying::new(store, &paths, budget).ok()?)
            }
            LoadMode::InPlace => {
                let mut pins = Vec::new();
                pins.try_reserve_exact(paths.len()).ok()?;
                for path in &paths {
                    pins.push(files.volume.memory.pin(path).ok()?);
                }
                let hashing = Hashing::new(&mut VolumeStore(&mut files.volume), &paths).ok()?;
                Work::InPlace(pins, hashing)
            }
        };
        drop(files);
        Some(Stage {
            id,
            entry: shared_models::entry_of(id, &model),
            start_ns,
            turns: 0,
            longest_ns: 0,
            model,
            plan,
            work: Some(work),
        })
    }

    /// The engine from a stage that is all in. `None`: there is none for `id`,
    /// or what it holds did not fit, and the model is loaded the other way.
    pub(super) fn select_staged(
        &mut self,
        id: usize,
        config: &SelectConfig,
    ) -> Option<Result<SelectedModel, ModelHostError>> {
        let stage = self.stage.take().filter(|stage| stage.id == id)?;
        let Some(Work::Done(bytes, identity, integrity)) = stage.work else {
            return None;
        };
        let _loading = crate::thermal::loading();
        let state = identity_state(&identity, &integrity);
        let sha256 = identity.as_str().to_string();
        let size = stage.entry.size;
        let built = self.build_selected(&stage.entry, bytes, state, sha256, stage.start_ns, config);
        let selected = match built {
            Err(error) if error.kind == ModelErrorKind::OutOfBudget => return None,
            Err(error) => return Some(Err(error)),
            Ok(selected) => selected,
        };
        let ns = self.clock.now_ns().saturating_sub(stage.start_ns);
        println!(
            "BMLLM: TUI MODEL_SOURCE staged bytes={} turns={} longest_step_ms={} ms={} name=\"{}\"",
            size,
            stage.turns,
            stage.longest_ns / 1_000_000,
            ns / 1_000_000,
            stage.entry.name
        );
        let selected = self.loaded_shared(selected, &stage.model, &stage.plan);
        #[cfg(feature = "alioth-gpu-infer")]
        crate::gpu_mode::set_in_use(false);
        self.profiler.record_model_load(size, ns);
        self.profiler.record_peak_heap(crate::ALLOC.peak_bytes());
        self.profiler
            .record_alloc_failures(crate::ALLOC.alloc_failures());
        Some(Ok(selected))
    }
}
