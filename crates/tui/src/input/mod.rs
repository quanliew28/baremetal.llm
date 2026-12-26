//! Touch gesture recognition, virtual QWERTY keyboard and input queue.
//! OWNER: Agent C. Types here are the contract consumed by Agent B's screens.
//!
//! Modules:
//! * `queue` - fixed-capacity, allocation-free input event ring.
//! * `transform` - controller -> framebuffer coordinate mapping (swap, invert,
//!   scale, rotation, clamp).
//! * `gesture` - `GestureRecognizer`: tap, long press (with repeat), drag and
//!   debounce from `platform_api::InputEvent::Touch`, primary slot only.
//! * `keyboard` - `VirtualKeyboard`: letters / numbers / symbols layers,
//!   Shift and caps, touch-target sizing, hit testing, `KeyCap` output,
//!   pressed-key state, bounded Backspace repeat and `UiAction` input.
//! * `press` - rectangular press lifecycle (cancel on move-off) used by
//!   buttons and gesture-conflict tests.
//! * `confirm` - `ConfirmGesture`: two-step tap confirmation for destructive
//!   actions such as Clear.
//! * `hwkeys` - physical keyboard/volume/power -> `UiAction` (secondary) and
//!   the `PhysicalKeyboardState` activity signal for hiding the soft keyboard.
//!
//! `Gesture`, `UiAction` and `KeyCap` below are the frozen contract with the
//! rendering layers; their definitions must not change.

use platform_api::Rect;

/// High-level gesture produced by `GestureRecognizer` from raw touch events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gesture {
    Tap {
        x: u32,
        y: u32,
    },
    LongPress {
        x: u32,
        y: u32,
    },
    /// Incremental drag since the previous `Drag` event (pixels; +dy = finger moved down).
    Drag {
        x: u32,
        y: u32,
        dx: i32,
        dy: i32,
    },
    DragEnd,
}

/// Editing/UI action produced by the keyboard or hardware keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UiAction {
    Insert(char),
    Backspace,
    Delete,
    CursorLeft,
    CursorRight,
    CursorHome,
    CursorEnd,
    Submit,
    ScrollUp,
    ScrollDown,
    Back,
    /// Stop generation / cancel running benchmark.
    Cancel,
    /// Hide or show the on-screen keyboard (additive phase 14 action).
    ToggleKeyboard,
    /// The chat screen's camera (serial `camera open|take|close`).
    CameraOpen,
    CameraTake,
    CameraClose,
}

/// One rendered key of the virtual keyboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyCap {
    pub rect: Rect,
    pub label: &'static str,
    /// Highlighted (e.g. shift engaged, currently pressed).
    pub active: bool,
}

pub mod confirm;
pub mod gesture;
pub mod hwkeys;
pub mod keyboard;
pub mod press;
pub mod queue;
pub mod source;
pub mod transform;

pub use confirm::{ArmedConfirm, ConfirmGesture, ConfirmOutcome, CONFIRM_TIMEOUT_NS};
pub use gesture::{GestureConfig, GestureRecognizer};
pub use hwkeys::PhysicalKeyboardState;
pub use keyboard::{
    keyboard_min_target_px, large_targets_for_font, min_touch_target_px, KeyboardConfig,
    KeyboardLayer, VirtualKeyboard, DOUBLE_TAP_NS, LARGE_FONT_H, MAX_KEYS, MAX_REPEAT_HZ,
};
pub use press::{PressState, PressTracker};
pub use queue::{EventQueue, PushResult};
pub use source::{
    InputBackend, InputItem, InputOrigin, InputRouter, SerialInput, SourceBackend, SystemRequest,
    UnavailableTouch,
};
pub use transform::TouchTransform;
