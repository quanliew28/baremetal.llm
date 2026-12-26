//! Work for the model that a [`crate::guest::Guest`] has the app do, in place
//! of the chat: the chat is put aside before it and back after it.

use alloc::boxed::Box;

use inference_core::SamplerConfig;

use super::App;
use crate::engine::{ChatTokens, Engine, EngineConfig, StepSignal};

/// A job in turns. It tells its own maker how it went.
pub trait ModelJob {
    /// One bounded piece of work. `signal` is asked between the layers of a
    /// step. False: it is over.
    fn turn(
        &mut self,
        engine: &mut dyn Engine,
        now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> bool;
    /// It has to give the engine up now.
    fn cancel(&mut self, engine: &mut dyn Engine);
}

/// The job that has the engine, and what to put back after it.
pub(super) struct Lent {
    job: Box<dyn ModelJob>,
    chat: ChatTokens,
    saved: EngineConfig,
}

impl App {
    pub fn job_holds(&self) -> bool {
        self.job.is_some()
    }

    /// Gives the model to `job` until it is over or the chat wants it back.
    /// The job decodes greedily and without thinking.
    pub fn start_job(&mut self, job: Box<dyn ModelJob>) -> Result<(), &'static str> {
        if !self.is_model_ready() {
            return Err("no model is loaded");
        }
        if self.ending || self.api_user_busy() || self.api_holds() {
            return Err("the model is busy");
        }
        if self.thermal_cooldown_remaining_ns(self.now_ns) > 0 {
            return Err("the device is cooling down");
        }
        let engine = self.cfg.engine_mut().ok_or("no model is loaded")?;
        let saved = engine.config().ok_or("this model cannot be lent")?;
        let chat = engine.chat_tokens().ok_or("the model is busy")?;
        if chat != ChatTokens::default() {
            // One that cannot be taken back is not touched.
            engine
                .check_chat(&chat)
                .map_err(|_| "the chat cannot be put aside")?;
            engine.park_chat();
        }
        engine.reset();
        let greedy = EngineConfig {
            sampler: SamplerConfig::GREEDY,
            ..saved
        };
        if engine.reconfigure(&greedy).is_err() {
            self.api_restore(saved, chat);
            return Err("this model cannot be lent");
        }
        engine.set_thinking(false);
        self.job = Some(Lent { job, chat, saved });
        self.push_log("job: started");
        Ok(())
    }

    pub(super) fn job_step(&mut self, now_ns: u64, signal: &mut dyn FnMut() -> StepSignal) {
        let (Some(lent), Some(engine)) = (&mut self.job, self.cfg.engine_mut()) else {
            return self.job_end();
        };
        if !lent.job.turn(engine, now_ns, signal) {
            self.job_end();
        }
    }

    /// Ends the job, if there is one; the chat is back before this returns.
    pub(super) fn job_end(&mut self) {
        let Some(mut lent) = self.job.take() else {
            return;
        };
        if let Some(engine) = self.cfg.engine_mut() {
            lent.job.cancel(engine);
        }
        self.api_restore(lent.saved, lent.chat);
        self.push_log("job: over");
    }
}
