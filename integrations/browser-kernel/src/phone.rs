//! The running system as the demo apps see it.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use tui::app::App;
use tui::guest::GuestContext;
use tui::input::UiAction;
use web_apps::{ChatState, Device};
use web_core::{BudgetString, WebError, WebResult};

/// The facts are read this often.
const REFRESH_NS: u64 = 500_000_000;

/// The apps run while the TUI's `App` is not at hand. So this keeps a copy of
/// what they may read, and what they ask for until [`Phone::carry_out`].
#[derive(Default)]
pub struct Phone {
    facts: Vec<(&'static str, String)>,
    facts_due_ns: u64,
    model_ready: bool,
    asked: Option<String>,
    stop: bool,
    reset: bool,
    /// A question of ours is being answered, or its answer not read to the end.
    answering: bool,
    /// The app is at work on it.
    working: bool,
    reply: String,
    /// Bytes of `reply` handed on.
    read: usize,
}

fn mib(bytes: impl Into<Option<u64>>) -> String {
    match bytes.into() {
        Some(bytes) => format!("{} MiB", bytes >> 20),
        None => String::from("unknown"),
    }
}

impl Phone {
    /// Before the browser's turn: what is new in the app.
    pub fn refresh(&mut self, app: &App, context: &GuestContext) {
        self.model_ready = app.is_model_ready();
        if self.answering {
            // While the question waits for the phone to cool, the last reply
            // is still the one to the question before.
            let waits = app.web_cooling();
            self.working = app.is_generating() || waits;
            let reply = app.last_reply().filter(|_| !waits).unwrap_or_default();
            if reply.len() != self.reply.len() {
                self.reply.clear();
                self.reply.push_str(reply);
            }
        }
        if context.now_ns < self.facts_due_ns {
            return;
        }
        self.facts_due_ns = context.now_ns.saturating_add(REFRESH_NS);
        let stats = app.stats();
        let minutes = context.now_ns / 60_000_000_000;
        self.facts.clear();
        self.facts.extend([
            ("Model", app.model_display_name()),
            ("Backend", String::from(app.backend_name())),
            ("Weights", mib(stats.weight_bytes)),
            ("KV cache", mib(stats.kv_cache_bytes)),
            (
                "Context",
                format!("{} of {}", stats.context_used, stats.context_limit),
            ),
            ("Heap total", mib(context.heap_total)),
            ("Heap free", mib(context.heap_free)),
            (
                "Temperature",
                context
                    .temp_mc
                    .map_or_else(|| String::from("no sensor"), |t| format!("{} °C", t / 1000)),
            ),
            ("Uptime", format!("{} h {} min", minutes / 60, minutes % 60)),
        ]);
        if let Some(rate) = stats.decode_tok_s {
            self.facts
                .push(("Last speed", format!("{rate:.1} tokens/s")));
        }
    }

    /// After it: what the pages asked for.
    pub fn carry_out(&mut self, app: &mut App) {
        if core::mem::take(&mut self.stop) && (app.is_generating() || app.web_cooling()) {
            app.on_action(UiAction::Cancel);
        }
        if core::mem::take(&mut self.reset) {
            // Refused only while it is busy; then the old chat goes on.
            let _ = app.web_new();
        }
        if let Some(prompt) = self.asked.take() {
            self.working = true;
            if let Err(why) = app.web_send(&prompt, None) {
                self.answering = false;
                self.working = false;
                self.reply = format!("({why})");
            }
        }
    }
}

impl Device for Phone {
    fn describe(&mut self, row: &mut dyn FnMut(&str, &str)) {
        for (label, value) in &self.facts {
            row(label, value);
        }
    }

    fn chat_available(&self) -> bool {
        self.model_ready
    }

    fn chat_send(&mut self, prompt: &str) -> WebResult<()> {
        if self.asked.is_some() || self.working {
            return Err(WebError::Denied);
        }
        self.asked = Some(String::from(prompt));
        self.answering = true;
        self.working = true;
        self.reply.clear();
        self.read = 0;
        Ok(())
    }

    fn chat_poll(&mut self, out: &mut BudgetString) -> WebResult<ChatState> {
        // A reply that was cut back is not repeated.
        let new = self.reply.get(self.read..).unwrap_or_default();
        out.try_push_str(new)?;
        self.read = self.read.max(self.reply.len());
        if self.working || self.asked.is_some() {
            return Ok(ChatState::Generating);
        }
        self.answering = false;
        Ok(ChatState::Idle)
    }

    fn chat_stop(&mut self) {
        self.asked = None;
        self.stop = true;
        self.answering = false;
        self.working = false;
    }

    fn chat_reset(&mut self) {
        self.reset = true;
    }
}
