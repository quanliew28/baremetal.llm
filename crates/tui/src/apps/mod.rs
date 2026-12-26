//! Shows an app's view on the screen and turns touches and keys into events.
//!
//! [`AppView`] draws the tree a Tap app's `view:` makes. It knows neither the
//! machine nor storage: the caller passes the tree and the states to
//! [`AppView::show`], feeds it input, and does what [`AppView::take_actions`]
//! says. `docs/self-evolution/UI.md` says how it behaves.

pub mod api_tools;
pub mod asking;
pub mod desk;
pub mod kept;
mod layout;
pub mod making;
mod model;
mod paint;
mod view;

use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use applang::Value;

use crate::app::job::ModelJob;

pub use model::{Talk, Talking};
pub use view::AppView;

/// A job for the app's engine, and where to see how it goes.
type Lent<T> = (Box<dyn ModelJob>, Rc<RefCell<T>>);

/// Widgets of one view; the rest are cut and the view says so.
pub const MAX_NODES: usize = 512;
/// Characters of one text; the rest are cut and the text says so.
pub const MAX_TEXT_CHARS: usize = 4096;
/// Items of one list, table or `buttons`; the rest are cut.
pub const MAX_ENTRIES: usize = 256;
/// Widgets nested deeper are shown as a marked box.
pub const MAX_DEPTH: usize = 16;
/// Columns of a table.
pub const MAX_COLUMNS: usize = 8;

/// What the user did. The caller takes these and acts on them before it calls
/// [`AppView::show`] again.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// Run the handler with this index. A button gives its label as the
    /// argument, a list the item touched.
    Event {
        handler: u16,
        argument: Value,
    },
    /// The user entered this value in a widget bound to a state.
    Set {
        state: usize,
        value: Value,
    },
    Close,
    Menu,
}

/// What a touch target is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetKind {
    Button,
    Item,
    Input,
    Slider,
    Toggle,
    Close,
    Menu,
}

/// A place that takes touches, for tests and automation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// Stays the same until the next [`AppView::show`].
    pub id: usize,
    pub kind: TargetKind,
    /// The words on it, if any.
    pub label: alloc::string::String,
    /// The part now on the screen; empty if scrolled away.
    pub visible: platform_api::Rect,
    pub width: u32,
    pub height: u32,
}

/// A laid out widget, for checking the layout. Coordinates are those the page
/// has with every scroll at its top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoxInfo {
    pub parent: Option<usize>,
    /// 0 is the page; each dialog is one above what came before.
    pub layer: usize,
    /// x, y, width, height.
    pub rect: (i32, i32, i32, i32),
    /// Where the children must lie.
    pub inner: (i32, i32, i32, i32),
}
