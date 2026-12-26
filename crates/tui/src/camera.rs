//! The camera of the chat screen, as the app sees it. The platform implements
//! it; this crate has no hardware.

use alloc::string::String;

use crate::engine::Picture;

/// It closes by itself after this long.
pub const OPEN_LIMIT_NS: u64 = 60_000_000_000;
/// Without a picture for this long it is taken as broken.
pub const NO_FRAME_NS: u64 = 3_000_000_000;
/// The live view asks for a frame this often.
pub const VIEW_EVERY_NS: u64 = 120_000_000;
/// The picture kept for a question: 512 by 512, the most the model takes.
pub const TAKE_PIXELS: usize = 512 * 512;

/// An error is a short line for the screen and the log, with nothing of a
/// picture in it.
pub trait Camera {
    /// Powers the main camera and starts it. May take seconds, never for ever.
    fn open(&mut self) -> Result<(), String>;
    /// An upright picture of at most `max_pixels`, if a new frame came. Does
    /// not wait for one.
    fn picture(&mut self, max_pixels: usize) -> Result<Option<Picture>, String>;
    /// Stops it and takes its power. Nothing happens when it is not open.
    fn close(&mut self);
}
