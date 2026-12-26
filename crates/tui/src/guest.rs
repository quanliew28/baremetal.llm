//! A full-screen program that takes the TUI's place for a while.
//!
//! The kernel knows only this trait: which guest there is, if any, is decided
//! when an image is linked. While a guest is open it gets the input and owns
//! the picture; the app goes on computing underneath, undrawn. While the screen
//! is dimmed or blank it gets no turns.

use alloc::string::String;
use alloc::vec::Vec;

use platform_api::{Framebuffer, InputEvent, Rect};

use crate::app::App;

/// What the platform tells a guest each turn.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuestContext {
    pub now_ns: u64,
    pub temp_mc: Option<i32>,
    pub heap_total: u64,
    pub heap_free: u64,
    /// The largest allocation that can succeed now.
    pub heap_largest: u64,
    pub battery_percent: Option<u8>,
}

pub trait Guest {
    /// The command that opens it, without the slash.
    fn command(&self) -> &'static str;
    /// Called for `/command argument`. Memory is taken here, not before. An
    /// error is shown in the chat, and the guest stays closed.
    fn open(
        &mut self,
        argument: &str,
        fb: &mut dyn Framebuffer,
        context: &GuestContext,
    ) -> Result<(), String>;
    fn input(&mut self, event: InputEvent);
    /// One piece of work, drawing included. The loop waits for it, so it must
    /// be short. False: it wants to close.
    fn turn(&mut self, app: &mut App, fb: &mut dyn Framebuffer, context: &GuestContext) -> bool;
    /// Something else drew over the picture: the next turn draws all of it.
    fn redraw(&mut self);
    /// Gives all its memory back.
    fn close(&mut self);
    /// Whether it needs turns without a pause just now.
    fn is_busy(&self) -> bool;
    /// The argument to open it with as soon as the TUI runs.
    fn open_at_start(&self) -> Option<&'static str> {
        None
    }
    /// What can be touched now, by its label, for a computer that drives an
    /// emulated screen. Empty: it does not say.
    fn targets(&self) -> Vec<(String, Rect)> {
        Vec::new()
    }
    /// Where it stands, in a line for a console that a tester reads. It may
    /// hold what the user wrote.
    fn trace(&self) -> Option<String> {
        None
    }
    /// A line of figures for the console, asked for just before `close`.
    fn report(&self) -> Option<String> {
        None
    }
}
