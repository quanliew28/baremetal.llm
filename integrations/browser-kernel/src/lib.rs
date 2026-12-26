//! baremetal.web as a guest of the baremetal.llm TUI: its pages on the same
//! framebuffer, driven by the same touchscreen and on-screen keyboard, with
//! the running model behind its chat page.
//!
//! Nothing is allocated before the browser is opened, and everything is given
//! back when it closes.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod convert;
mod keyboard;
mod phone;

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use core::cell::RefCell;

use platform_api::{Framebuffer, FramebufferInfo, InputEvent};
use tui::app::App;
use tui::guest::{Guest, GuestContext};
use web_apps::{Apps, HOME};
use web_core::{MemoryProfile, Shared};
use web_engine::{Browser, Config, Host};

use convert::{to_event, Screen};
use keyboard::TuiKeyboard;
use phone::Phone;

/// The most the browser, its pages and the apps' data may use together.
const PROFILE: MemoryProfile = MemoryProfile::Compact;
/// What must stay free beside that for the model's own work.
const RESERVE_BYTES: u64 = 16 << 20;
/// Deepest nesting of a page. Layout recurses on the kernel's 256 KiB stack,
/// below the main loop; the engine's own default is made for larger ones.
pub const MOST_DEPTH: usize = 32;

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Show the memory overlay from the start.
    pub show_stats: bool,
    /// Open this address as soon as the TUI runs.
    pub open_at_start: Option<&'static str>,
}

struct Session {
    browser: Browser,
    apps: RefCell<Apps<Phone>>,
    size: (u32, u32),
    /// Changes were drawn or are due.
    busy: bool,
}

pub struct BrowserGuest {
    options: Options,
    session: Option<Box<Session>>,
}

impl core::fmt::Debug for BrowserGuest {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BrowserGuest")
            .field("open", &self.session.is_some())
            .finish_non_exhaustive()
    }
}

impl BrowserGuest {
    pub fn new(options: Options) -> Self {
        Self {
            options,
            session: None,
        }
    }

    /// The open browser, for tests and diagnostics.
    pub fn browser(&self) -> Option<&Browser> {
        self.session.as_ref().map(|s| &s.browser)
    }
}

/// Device pixels per CSS pixel: a phone held upright is about 393 wide.
fn scale_for(info: &FramebufferInfo) -> f32 {
    if info.height > info.width {
        (info.width as f32 / 393.0).clamp(1.0, 4.0)
    } else {
        1.0
    }
}

impl Guest for BrowserGuest {
    fn command(&self) -> &'static str {
        "browser"
    }

    fn open_at_start(&self) -> Option<&'static str> {
        self.options.open_at_start
    }

    fn open(
        &mut self,
        argument: &str,
        fb: &mut dyn Framebuffer,
        context: &GuestContext,
    ) -> Result<(), String> {
        let need = PROFILE.bytes() as u64 + RESERVE_BYTES;
        if context.heap_free < need {
            return Err(format!(
                "needs {} MiB of free memory, {} MiB are left",
                need >> 20,
                context.heap_free >> 20
            ));
        }
        let info = fb.info();
        let scale = scale_for(&info);
        let mut config = Config::new(PROFILE, info.width, info.height, scale);
        config.limits.depth = config.limits.depth.min(MOST_DEPTH);
        let mut browser =
            Browser::new(config).map_err(|e| format!("the browser could not start: {e}"))?;
        browser.set_keyboard(Some(Box::new(TuiKeyboard::new(scale))));
        browser.set_show_stats(self.options.show_stats);
        let address = match argument {
            "" => HOME,
            address => address,
        };
        browser
            .navigate(address)
            .map_err(|e| format!("cannot open that address: {e}"))?;
        let apps = RefCell::new(Apps::new(Phone::default(), browser.budget()));
        self.session = Some(Box::new(Session {
            browser,
            apps,
            size: (info.width, info.height),
            busy: true,
        }));
        Ok(())
    }

    fn input(&mut self, event: InputEvent) {
        if let (Some(session), Some(event)) = (&mut self.session, to_event(event)) {
            session.browser.queue_event(event);
        }
    }

    fn turn(&mut self, app: &mut App, fb: &mut dyn Framebuffer, context: &GuestContext) -> bool {
        let Some(session) = &mut self.session else {
            return false;
        };
        let Session {
            browser,
            apps,
            size,
            busy,
        } = &mut **session;
        let info = fb.info();
        if (info.width, info.height) != *size {
            *size = (info.width, info.height);
            browser.resize(info.width, info.height);
        }
        let now_ms = context.now_ns / 1_000_000;
        apps.get_mut().device().refresh(app, context);
        browser.update(
            now_ms,
            &mut Host {
                resources: &mut Shared(apps),
                actions: &mut Shared(apps),
                clipboard: None,
            },
        );
        apps.get_mut().device().carry_out(app);
        if browser.take_exit_request() {
            return false;
        }
        let painted = browser.needs_paint();
        if painted {
            // An error keeps the page due: the next turn draws all of it.
            let _ = browser.paint(&mut Screen(fb));
        }
        *busy = painted || browser.next_wakeup().is_some_and(|due| due <= now_ms + 16);
        true
    }

    fn redraw(&mut self) {
        if let Some(session) = &mut self.session {
            session.browser.invalidate();
        }
    }

    fn close(&mut self) {
        self.session = None;
    }

    fn is_busy(&self) -> bool {
        self.session.as_ref().is_some_and(|s| s.busy)
    }

    fn report(&self) -> Option<String> {
        let browser = self.browser().filter(|_| self.options.show_stats)?;
        let memory = browser.memory_stats();
        Some(format!(
            "page={} memory_used={} memory_peak={} refusals={}",
            browser.address(),
            memory.used,
            memory.peak,
            memory.refusals
        ))
    }
}
