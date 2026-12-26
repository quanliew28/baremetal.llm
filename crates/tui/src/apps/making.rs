//! Makes or changes an app with the local model, as a job of the app's.

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use core::cell::RefCell;

use app_host::builder::{Builder, Limits, Made, Progress};
use app_host::catalogue::TEMPLATES;

use super::model::Talk;
use super::Lent;
use crate::app::job::ModelJob;
use crate::engine::{Engine, StepSignal};

/// How it goes, for the screen.
#[derive(Debug, Default)]
pub struct Shown {
    /// The model works on it.
    pub begun: bool,
    pub doing: &'static str,
    pub made: Made,
    /// The source, or why there is none.
    pub end: Option<Result<String, String>>,
    /// Set by the screen: give up.
    pub stop: bool,
}

pub struct Making {
    builder: Builder,
    talk: Talk,
    shown: Rc<RefCell<Shown>>,
}

impl core::fmt::Debug for Making {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Making").finish_non_exhaustive()
    }
}

impl Making {
    /// `change`: the source of the app to change, and the template it was made
    /// from if that is known; else a new app is made.
    pub fn begin(
        request: &str,
        change: Option<(&str, Option<&str>)>,
    ) -> Result<Lent<Shown>, String> {
        Self::with_repair(request, change, None)
    }

    pub(super) fn with_repair(
        request: &str,
        change: Option<(&str, Option<&str>)>,
        prior: Option<app_host::builder::Repair>,
    ) -> Result<Lent<Shown>, String> {
        let limits = Limits::default();
        let builder = match change {
            None => Builder::requested(request, TEMPLATES, limits.freedom)?,
            Some((source, from)) => Builder::change(request, source, from, TEMPLATES, limits)?,
        };
        let shown = Rc::new(RefCell::new(Shown {
            doing: "starting",
            ..Shown::default()
        }));
        let making = Self {
            builder: builder.with_prior_repair(prior),
            talk: Talk::default(),
            shown: Rc::clone(&shown),
        };
        Ok((Box::new(making), shown))
    }
}

impl ModelJob for Making {
    fn turn(
        &mut self,
        engine: &mut dyn Engine,
        now_ns: u64,
        signal: &mut dyn FnMut() -> StepSignal,
    ) -> bool {
        if self.shown.borrow().stop {
            return false;
        }
        let model = &mut self.talk.with_signal(engine, signal);
        let progress = self.builder.turn(now_ns, model);
        let mut shown = self.shown.borrow_mut();
        shown.begun = true;
        shown.doing = self.builder.doing();
        if shown.made != *self.builder.made() {
            shown.made = self.builder.made().clone();
        }
        shown.end = match progress {
            Progress::Working => return true,
            Progress::Done { source, .. } => Some(Ok(source)),
            Progress::Failed { why, .. } => Some(Err(why)),
        };
        false
    }

    fn cancel(&mut self, engine: &mut dyn Engine) {
        let mut shown = self.shown.borrow_mut();
        if shown.end.is_none() {
            self.builder.cancel(&mut self.talk.with(engine));
            shown.end = Some(Err("it was stopped".to_string()));
        }
    }
}
