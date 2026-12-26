//! Input-backend abstraction (Phase 16 Agent E).
//!
//! Every way of driving the app (QEMU virtio tablet/keyboard, the phone's
//! FT3658U touchscreen, USB-serial diagnostic lines) is an [`InputBackend`]
//! that pushes [`InputItem`]s. The [`InputRouter`] turns items into the
//! app's existing `Gesture` / `UiAction` calls, so the event loop is the same
//! for every board and the dispatch logic is host-testable.
//!
//! * [`SourceBackend`] adapts any `platform_api::InputSource` (virtio on
//!   QEMU; the FT3658U on alioth once Agent D's `drivers/input` backend is
//!   validated) into a backend.
//! * [`SerialInput`] parses simple text lines from a [`ByteSource`] (the USB
//!   ACM console) into synthetic touch/key events. Diagnostic only.
//! * [`UnavailableTouch`] is the placeholder for the FT3658U backend while it
//!   is not validated: it never produces events and says why.

use crate::transfer::TransferCommand;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use zeroize::{Zeroize, Zeroizing};

use platform_api::{InputEvent, InputSource, Key, Rect, TouchPhase};

use super::press::rect_contains;

use super::hwkeys;
use super::{Gesture, GestureConfig, GestureRecognizer, UiAction};

/// A request that only the platform can carry out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemRequest {
    /// PSCI SYSTEM_RESET back to Android.
    Reboot,
    /// Reset, asking the boot ROM to stay in the bootloader.
    RebootBootloader,
    /// PSCI SYSTEM_OFF; only offered with `bmllm.poweroff=on`.
    PowerOff,
}

/// One unit of input produced by a backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputItem {
    /// Raw touch or key event (framebuffer pixel coordinates).
    Event(InputEvent),
    /// A direct app action (serial `cancel`, ...).
    Action(UiAction),
    /// Platform request (reboot).
    System(SystemRequest),
}

/// Where an item came from. Only a real keyboard hides the soft keyboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputOrigin {
    Touchscreen,
    PhysicalKeyboard,
    SerialDiagnostic,
}

/// Non-blocking input backend; `poll` must return promptly (bounded work).
pub trait InputBackend {
    fn name(&self) -> &'static str;
    fn origin(&self) -> InputOrigin;
    fn poll(&mut self, now_ns: u64, sink: &mut dyn FnMut(InputItem));
}

/// Adapts a `platform_api::InputSource` to an [`InputBackend`].
#[derive(Debug)]
pub struct SourceBackend<S: InputSource> {
    name: &'static str,
    origin: InputOrigin,
    source: S,
}

impl<S: InputSource> SourceBackend<S> {
    pub fn new(name: &'static str, origin: InputOrigin, source: S) -> Self {
        Self {
            name,
            origin,
            source,
        }
    }
}

impl<S: InputSource> InputBackend for SourceBackend<S> {
    fn name(&self) -> &'static str {
        self.name
    }
    fn origin(&self) -> InputOrigin {
        self.origin
    }
    fn poll(&mut self, _now_ns: u64, sink: &mut dyn FnMut(InputItem)) {
        self.source.poll(&mut |e| sink(InputItem::Event(e)));
    }
}

/// Placeholder for the FT3658U touchscreen backend until Agent D's driver is
/// validated on hardware. Never emits events.
#[derive(Debug)]
pub struct UnavailableTouch {
    reason: &'static str,
}

impl UnavailableTouch {
    pub const fn new(reason: &'static str) -> Self {
        Self { reason }
    }
    pub fn reason(&self) -> &'static str {
        self.reason
    }
}

impl InputBackend for UnavailableTouch {
    fn name(&self) -> &'static str {
        "ft3658u-unavailable"
    }
    fn origin(&self) -> InputOrigin {
        InputOrigin::Touchscreen
    }
    fn poll(&mut self, _now_ns: u64, _sink: &mut dyn FnMut(InputItem)) {}
}

// ------------------------------------------------------------ serial input

/// Non-blocking byte source (USB CDC-ACM console).
pub trait ByteSource {
    fn read_byte(&mut self) -> Option<u8>;
}

/// Longest accepted line (bytes); longer lines are rejected, not truncated.
pub const MAX_SERIAL_LINE: usize = 160;
/// Forget the unfinished line (`usb_acm::link::CANCEL_LINE`).
const CANCEL_LINE: u8 = 0x18;
/// Bytes consumed per `poll`, bounding the work done between decode steps.
pub const MAX_BYTES_PER_POLL: usize = 256;
/// Down-to-Up time of a synthetic tap.
const TAP_HOLD_NS: u64 = 30_000_000;
/// Quiet gap kept between synthetic gestures (> recognizer debounce).
const GESTURE_GAP_NS: u64 = 60_000_000;
/// Intermediate Move events in a synthetic swipe.
const SWIPE_STEPS: u32 = 8;
const SWIPE_STEP_NS: u64 = 16_000_000;

/// Why a serial line was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    Empty,
    TooLong,
    UnknownCommand,
    BadArguments,
    OutOfBounds,
}

impl ParseError {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::TooLong => "too-long",
            Self::UnknownCommand => "unknown-command",
            Self::BadArguments => "bad-arguments",
            Self::OutOfBounds => "out-of-bounds",
        }
    }
}

/// A parsed serial command (before expansion to events).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SerialCommand {
    Tap {
        x: u32,
        y: u32,
    },
    Swipe {
        x1: u32,
        y1: u32,
        x2: u32,
        y2: u32,
    },
    /// May be a password: wiped when dropped.
    Key(Zeroizing<String>),
    Enter,
    Backspace,
    Cancel,
    Back,
    ScrollUp,
    ScrollDown,
    Status,
    /// The voice conversation's two buttons: `talk` as volume up, `hush` as
    /// volume down. Not inputs of the app.
    Talk,
    Hush,
    Camera(UiAction),
    /// Saved chats to or from a computer; not an input.
    Chats(TransferCommand),
    Reboot,
    RebootBootloader,
}

fn parse_coord(tok: Option<&str>, limit: u32) -> Result<u32, ParseError> {
    let v: u32 = tok
        .ok_or(ParseError::BadArguments)?
        .parse()
        .map_err(|_| ParseError::BadArguments)?;
    if v >= limit {
        return Err(ParseError::OutOfBounds);
    }
    Ok(v)
}

/// Parses one line. `width`/`height` bound coordinates (`tap`, `swipe`).
pub fn parse_line(line: &str, width: u32, height: u32) -> Result<SerialCommand, ParseError> {
    if line.len() > MAX_SERIAL_LINE {
        return Err(ParseError::TooLong);
    }
    let line = line.trim_start();
    if line.is_empty() {
        return Err(ParseError::Empty);
    }
    let (word, rest) = match line.split_once(char::is_whitespace) {
        Some((w, r)) => (w, r),
        None => (line, ""),
    };
    let no_args = |c: SerialCommand| {
        if rest.trim().is_empty() {
            Ok(c)
        } else {
            Err(ParseError::BadArguments)
        }
    };
    match word.to_ascii_lowercase().as_str() {
        "tap" => {
            let mut t = rest.split_whitespace();
            let x = parse_coord(t.next(), width)?;
            let y = parse_coord(t.next(), height)?;
            if t.next().is_some() {
                return Err(ParseError::BadArguments);
            }
            Ok(SerialCommand::Tap { x, y })
        }
        "swipe" => {
            let mut t = rest.split_whitespace();
            let x1 = parse_coord(t.next(), width)?;
            let y1 = parse_coord(t.next(), height)?;
            let x2 = parse_coord(t.next(), width)?;
            let y2 = parse_coord(t.next(), height)?;
            if t.next().is_some() {
                return Err(ParseError::BadArguments);
            }
            Ok(SerialCommand::Swipe { x1, y1, x2, y2 })
        }
        "key" => {
            // Everything after the first separator is literal text (spaces
            // kept, printable ASCII only).
            let text = line[word.len()..].strip_prefix(' ').unwrap_or("");
            if text.is_empty() || !text.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
                return Err(ParseError::BadArguments);
            }
            Ok(SerialCommand::Key(Zeroizing::new(String::from(text))))
        }
        "enter" => no_args(SerialCommand::Enter),
        "backspace" => no_args(SerialCommand::Backspace),
        "cancel" => no_args(SerialCommand::Cancel),
        "back" => no_args(SerialCommand::Back),
        "up" => no_args(SerialCommand::ScrollUp),
        "down" => no_args(SerialCommand::ScrollDown),
        "status" => no_args(SerialCommand::Status),
        "talk" => no_args(SerialCommand::Talk),
        "hush" => no_args(SerialCommand::Hush),
        "camera" => match rest.trim() {
            "open" => Ok(SerialCommand::Camera(UiAction::CameraOpen)),
            "take" => Ok(SerialCommand::Camera(UiAction::CameraTake)),
            "close" => Ok(SerialCommand::Camera(UiAction::CameraClose)),
            _ => Err(ParseError::BadArguments),
        },
        word @ ("chat" | "chats") => TransferCommand::parse(word, rest)
            .map(SerialCommand::Chats)
            .ok_or(ParseError::BadArguments),
        "reboot" => match rest.trim() {
            "" => Ok(SerialCommand::Reboot),
            "bootloader" => Ok(SerialCommand::RebootBootloader),
            _ => Err(ParseError::BadArguments),
        },
        _ => Err(ParseError::UnknownCommand),
    }
}

fn touch_ev(phase: TouchPhase, x: u32, y: u32, t_ns: u64) -> InputItem {
    InputItem::Event(InputEvent::Touch {
        slot: 0,
        phase,
        x,
        y,
        t_ns,
    })
}

/// Expands a command into items. `start_ns` is the first event time; returns
/// the time at which the gesture ends (the next one must start after it).
pub fn expand(cmd: &SerialCommand, start_ns: u64, out: &mut Vec<InputItem>) -> u64 {
    match cmd {
        SerialCommand::Tap { x, y } => {
            out.push(touch_ev(TouchPhase::Down, *x, *y, start_ns));
            let up = start_ns + TAP_HOLD_NS;
            out.push(touch_ev(TouchPhase::Up, *x, *y, up));
            up
        }
        SerialCommand::Swipe { x1, y1, x2, y2 } => {
            out.push(touch_ev(TouchPhase::Down, *x1, *y1, start_ns));
            let mut t = start_ns;
            for i in 1..=SWIPE_STEPS {
                t += SWIPE_STEP_NS;
                let lerp = |a: u32, b: u32| {
                    (a as i64 + (b as i64 - a as i64) * i as i64 / SWIPE_STEPS as i64) as u32
                };
                out.push(touch_ev(
                    TouchPhase::Move,
                    lerp(*x1, *x2),
                    lerp(*y1, *y2),
                    t,
                ));
            }
            t += SWIPE_STEP_NS;
            out.push(touch_ev(TouchPhase::Up, *x2, *y2, t));
            t
        }
        SerialCommand::Key(text) => {
            for ch in text.chars() {
                for pressed in [true, false] {
                    out.push(InputItem::Event(InputEvent::Key {
                        key: Key::Char(ch),
                        pressed,
                        t_ns: start_ns,
                    }));
                }
            }
            start_ns
        }
        SerialCommand::Camera(action) => {
            out.push(InputItem::Action(*action));
            start_ns
        }
        SerialCommand::Enter => {
            for pressed in [true, false] {
                out.push(InputItem::Event(InputEvent::Key {
                    key: Key::Enter,
                    pressed,
                    t_ns: start_ns,
                }));
            }
            start_ns
        }
        SerialCommand::Backspace => {
            for pressed in [true, false] {
                out.push(InputItem::Event(InputEvent::Key {
                    key: Key::Backspace,
                    pressed,
                    t_ns: start_ns,
                }));
            }
            start_ns
        }
        SerialCommand::Cancel => {
            out.push(InputItem::Action(UiAction::Cancel));
            start_ns
        }
        SerialCommand::Back => {
            out.push(InputItem::Action(UiAction::Back));
            start_ns
        }
        SerialCommand::ScrollUp => {
            out.push(InputItem::Action(UiAction::ScrollUp));
            start_ns
        }
        SerialCommand::ScrollDown => {
            out.push(InputItem::Action(UiAction::ScrollDown));
            start_ns
        }
        SerialCommand::Status
        | SerialCommand::Chats(_)
        | SerialCommand::Talk
        | SerialCommand::Hush => start_ns,
        SerialCommand::Reboot => {
            out.push(InputItem::System(SystemRequest::Reboot));
            start_ns
        }
        SerialCommand::RebootBootloader => {
            out.push(InputItem::System(SystemRequest::RebootBootloader));
            start_ns
        }
    }
}

/// What a line seen inside an engine step asks for at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlyLine {
    Tap { x: u32, y: u32 },
    Cancel,
}

/// USB-serial diagnostic backend: lines in, synthetic events out.
#[derive(Debug)]
pub struct SerialInput<B: ByteSource> {
    bytes: B,
    width: u32,
    height: u32,
    line: Vec<u8>,
    overflow: bool,
    /// `line` is complete and waits for the next `poll`.
    line_ready: bool,
    pending: VecDeque<InputItem>,
    next_free_ns: u64,
    accepted: u32,
    rejected: u32,
    status_requested: bool,
    /// `talk` (true) and `hush` lines not yet taken.
    voice: VecDeque<bool>,
    transfers: VecDeque<TransferCommand>,
    last_error: Option<(String, ParseError)>,
}

impl<B: ByteSource> SerialInput<B> {
    pub fn new(bytes: B, width: u32, height: u32) -> Self {
        Self {
            bytes,
            width,
            height,
            // Never grows, so a byte read inside a step allocates nothing.
            line: Vec::with_capacity(MAX_SERIAL_LINE),
            overflow: false,
            line_ready: false,
            pending: VecDeque::new(),
            next_free_ns: 0,
            accepted: 0,
            rejected: 0,
            status_requested: false,
            voice: VecDeque::new(),
            transfers: VecDeque::new(),
            last_error: None,
        }
    }

    /// Mutable access to the byte source (tests and loop diagnostics).
    pub fn bytes_mut(&mut self) -> &mut B {
        &mut self.bytes
    }

    pub fn accepted(&self) -> u32 {
        self.accepted
    }

    pub fn rejected(&self) -> u32 {
        self.rejected
    }

    /// Status is a transport diagnostic and does not enter the app router.
    pub fn take_status_request(&mut self) -> bool {
        core::mem::take(&mut self.status_requested)
    }

    /// The next `talk` (true) or `hush`, in order.
    pub fn take_voice(&mut self) -> Option<bool> {
        self.voice.pop_front()
    }

    /// The next command about saved chats, in order.
    pub fn take_transfer(&mut self) -> Option<TransferCommand> {
        self.transfers.pop_front()
    }

    /// Most recent rejected line and why (cleared by `take_error`).
    pub fn take_error(&mut self) -> Option<(String, ParseError)> {
        self.last_error.take()
    }

    fn take_byte(&mut self, b: u8) {
        if b == CANCEL_LINE {
            // The cable was pulled in the middle of it.
            self.line.zeroize();
            self.overflow = false;
            return;
        }
        if self.line.len() >= MAX_SERIAL_LINE {
            self.overflow = true;
        } else {
            self.line.push(b);
        }
    }

    /// Reads up to the end of one line without acting on it or allocating,
    /// and says whether it is one that wants feedback at once. The next
    /// [`InputBackend::poll`] handles the line as usual; until then nothing
    /// more is read, and each line is reported once.
    pub fn poll_early(&mut self) -> Option<EarlyLine> {
        if self.line_ready {
            return None;
        }
        for _ in 0..MAX_BYTES_PER_POLL {
            match self.bytes.read_byte()? {
                b'\r' | b'\n' if self.line.is_empty() => {}
                b'\r' | b'\n' => {
                    self.line_ready = true;
                    break;
                }
                b => self.take_byte(b),
            }
        }
        if !self.line_ready || self.overflow {
            return None;
        }
        let mut words = core::str::from_utf8(&self.line).ok()?.split_whitespace();
        let command = words.next()?;
        // `hush` stops a step as `cancel` does, and is handled after it.
        if ["cancel", "hush"]
            .iter()
            .any(|word| command.eq_ignore_ascii_case(word))
            && words.next().is_none()
        {
            return Some(EarlyLine::Cancel);
        }
        if !command.eq_ignore_ascii_case("tap") {
            return None;
        }
        let x = parse_coord(words.next(), self.width).ok()?;
        let y = parse_coord(words.next(), self.height).ok()?;
        words.next().is_none().then_some(EarlyLine::Tap { x, y })
    }

    fn finish_line(&mut self, now_ns: u64) {
        let overflow = core::mem::take(&mut self.overflow);
        let text = Zeroizing::new(String::from_utf8_lossy(&self.line).into_owned());
        // Wipes the whole of the buffer, which never grows.
        self.line.zeroize();
        let result = if overflow {
            Err(ParseError::TooLong)
        } else {
            parse_line(&text, self.width, self.height)
        };
        match result {
            Ok(SerialCommand::Status) => {
                self.accepted += 1;
                self.status_requested = true;
            }
            Ok(command @ (SerialCommand::Talk | SerialCommand::Hush)) => {
                self.accepted += 1;
                // A few at most: nobody presses faster.
                if self.voice.len() < 8 {
                    self.voice.push_back(command == SerialCommand::Talk);
                }
            }
            Ok(SerialCommand::Chats(command)) => {
                self.accepted += 1;
                self.transfers.push_back(command);
            }
            Ok(cmd) => {
                self.accepted += 1;
                let start = now_ns.max(self.next_free_ns);
                let mut items = Vec::new();
                let end = expand(&cmd, start, &mut items);
                self.next_free_ns = end + GESTURE_GAP_NS;
                self.pending.extend(items);
            }
            Err(ParseError::Empty) => {}
            Err(e) => {
                self.rejected += 1;
                // What `key` types may be a password: it is not repeated.
                let typed = text.trim_start().get(..3);
                let text = match typed.is_some_and(|w| w.eq_ignore_ascii_case("key")) {
                    true => String::from("key <hidden>"),
                    false => String::from(text.as_str()),
                };
                self.last_error = Some((text, e));
            }
        }
    }
}

impl<B: ByteSource> InputBackend for SerialInput<B> {
    fn name(&self) -> &'static str {
        "usb-serial-diagnostic"
    }
    fn origin(&self) -> InputOrigin {
        InputOrigin::SerialDiagnostic
    }
    fn poll(&mut self, now_ns: u64, sink: &mut dyn FnMut(InputItem)) {
        if core::mem::take(&mut self.line_ready) {
            self.finish_line(now_ns);
        }
        for _ in 0..MAX_BYTES_PER_POLL {
            let Some(b) = self.bytes.read_byte() else {
                break;
            };
            match b {
                b'\r' | b'\n' => self.finish_line(now_ns),
                _ => self.take_byte(b),
            }
        }
        while let Some(item) = self.pending.pop_front() {
            sink(item);
        }
    }
}

// ------------------------------------------------------------------ router

/// The latest positions of the first finger, for the speed of a flick.
#[derive(Debug, Default, Clone, Copy)]
struct Swipe {
    /// `(y, t_ns)`, oldest first.
    at: [(u32, u64); 4],
    len: usize,
}

impl Swipe {
    /// A finger that reported no movement for this long has come to rest.
    const REST_NS: u64 = 60_000_000;
    /// Only movement this recent counts towards the speed.
    const WINDOW_NS: u64 = 100_000_000;

    fn add(&mut self, y: u32, t_ns: u64) {
        if self.len == self.at.len() {
            self.at.rotate_left(1);
            self.len -= 1;
        }
        self.at[self.len] = (y, t_ns);
        self.len += 1;
    }

    /// Pixels per second (positive downwards) for a release at `up_ns`.
    fn velocity(&self, up_ns: u64) -> i64 {
        let seen = &self.at[..self.len];
        let Some(&(y1, t1)) = seen.last() else {
            return 0;
        };
        if up_ns.saturating_sub(t1) > Self::REST_NS {
            return 0;
        }
        match seen
            .iter()
            .find(|&&(_, t)| t1.saturating_sub(t) <= Self::WINDOW_NS && t < t1)
        {
            Some(&(y0, t0)) => (i64::from(y1) - i64::from(y0)) * 1_000_000_000 / (t1 - t0) as i64,
            None => 0,
        }
    }
}

/// The recogniser only follows slot 0; each finger has its own.
fn as_primary(event: InputEvent) -> InputEvent {
    match event {
        InputEvent::Touch {
            phase, x, y, t_ns, ..
        } => InputEvent::Touch {
            slot: 0,
            phase,
            x,
            y,
            t_ns,
        },
        other => other,
    }
}

/// Turns [`InputItem`]s into app calls. One instance per event loop.
#[derive(Debug, Default)]
pub struct InputRouter {
    recognizer: GestureRecognizer,
    /// The second finger: only its taps reach the app.
    second: GestureRecognizer,
    /// Per slot: the on-screen keyboard owns this finger.
    on_keys: [bool; 2],
    /// Per slot: where it went down, and the furthest it has been from there.
    travel: [(u32, u32, u32); 2],
    swipe: Swipe,
    /// Where and when each contact last left a key, and whether its present
    /// touch is ignored as a bounce of that.
    key_up: [Option<(u32, u32, u64)>; 2],
    bounce: [bool; 2],
    serial_recognizer: GestureRecognizer,
    dispatched: u64,
    taps: u64,
    last_tap_ns: u64,
    /// While a guest is open: its input, oldest first.
    diverted: Option<Vec<InputEvent>>,
}

/// Events kept for a guest between two of its turns.
const MAX_DIVERTED: usize = 256;

/// The key press that means `action` to a guest.
fn key_for(action: UiAction) -> Option<Key> {
    Some(match action {
        UiAction::Insert(c) => Key::Char(c),
        UiAction::Backspace => Key::Backspace,
        UiAction::Delete => Key::Delete,
        UiAction::CursorLeft => Key::Left,
        UiAction::CursorRight => Key::Right,
        UiAction::CursorHome => Key::Home,
        UiAction::CursorEnd => Key::End,
        UiAction::Submit => Key::Enter,
        UiAction::ScrollUp => Key::PageUp,
        UiAction::ScrollDown => Key::PageDown,
        UiAction::Back | UiAction::Cancel => Key::Escape,
        _ => return None,
    })
}

impl InputRouter {
    pub fn new() -> Self {
        Self::default()
    }

    /// A router whose tap tolerance suits a screen with this shorter side.
    pub fn for_screen(shorter_side_px: u32) -> Self {
        let cfg = GestureConfig::for_screen(shorter_side_px);
        Self {
            recognizer: GestureRecognizer::new(cfg),
            second: GestureRecognizer::new(cfg),
            ..Self::default()
        }
    }

    /// From now on input is kept for [`Self::take_diverted`] (`true`), or goes
    /// to the app again. Gestures under way are forgotten.
    pub fn divert(&mut self, on: bool) {
        let (recognizer, second) = (self.recognizer.config(), self.second.config());
        self.recognizer = GestureRecognizer::new(recognizer);
        self.second = GestureRecognizer::new(second);
        self.serial_recognizer = GestureRecognizer::default();
        self.on_keys = [false; 2];
        self.diverted = on.then(Vec::new);
    }

    pub fn is_diverted(&self) -> bool {
        self.diverted.is_some()
    }

    /// The input kept since the last call.
    pub fn take_diverted(&mut self) -> Vec<InputEvent> {
        self.diverted
            .as_mut()
            .map(core::mem::take)
            .unwrap_or_default()
    }

    fn keep(&mut self, item: InputItem, now_ns: u64) -> Option<SystemRequest> {
        let events = self.diverted.as_mut()?;
        let mut push = |event| {
            // A flood of moves must not push out the release that ends it.
            if events.len() >= MAX_DIVERTED {
                let is_move = |e: &InputEvent| {
                    matches!(
                        e,
                        InputEvent::Touch {
                            phase: TouchPhase::Move,
                            ..
                        }
                    )
                };
                let at = events.iter().position(is_move).unwrap_or(0);
                events.remove(at);
            }
            if events.try_reserve(1).is_ok() {
                events.push(event);
            }
        };
        match item {
            InputItem::Event(event) => push(event),
            InputItem::Action(action) => {
                if let Some(key) = key_for(action) {
                    for pressed in [true, false] {
                        push(InputEvent::Key {
                            key,
                            pressed,
                            t_ns: now_ns,
                        });
                    }
                }
            }
            InputItem::System(request) => return Some(request),
        }
        None
    }

    /// Items dispatched so far (for loop instrumentation).
    pub fn dispatched(&self) -> u64 {
        self.dispatched
    }

    /// Taps recognised from the touchscreen so far.
    pub fn taps(&self) -> u64 {
        self.taps
    }

    /// Release time of the latest touchscreen tap.
    pub fn last_tap_ns(&self) -> u64 {
        self.last_tap_ns
    }

    /// Looks ahead through touchscreen events that are still queued and
    /// returns the release time of the first tap inside `rect`. Nothing is
    /// consumed: the recogniser is copied, so a press that started before the
    /// queued events counts too.
    pub fn queued_tap_in(
        &self,
        rect: Rect,
        events: impl IntoIterator<Item = InputEvent>,
    ) -> Option<u64> {
        // The app's controls are not on the screen.
        if self.is_diverted() {
            return None;
        }
        let mut recognizers = [self.recognizer.clone(), self.second.clone()];
        events.into_iter().find_map(|event| {
            let InputEvent::Touch { slot, t_ns, .. } = event else {
                return None;
            };
            let recognizer = recognizers.get_mut(usize::from(slot))?;
            match recognizer.handle(as_primary(event)) {
                Some(Gesture::Tap { x, y }) if rect_contains(rect, x, y) => Some(t_ns),
                _ => None,
            }
        })
    }

    /// Applies one item to `app`. Returns a platform request, if any.
    pub fn dispatch(
        &mut self,
        app: &mut crate::app::App,
        origin: InputOrigin,
        item: InputItem,
        now_ns: u64,
    ) -> Option<SystemRequest> {
        self.dispatched += 1;
        match &item {
            // A touch that only wakes the screen reaches nothing.
            InputItem::Event(InputEvent::Touch { slot, phase, .. }) => {
                if !app.touch_passes(*slot, *phase, now_ns) {
                    return None;
                }
            }
            _ => app.wake_screen(now_ns),
        }
        if self.is_diverted() {
            return self.keep(item, now_ns);
        }
        match item {
            InputItem::Event(event @ InputEvent::Touch { .. }) => {
                if origin == InputOrigin::SerialDiagnostic {
                    if let Some(g) = self.serial_recognizer.handle(event) {
                        app.on_gesture(g);
                    }
                } else {
                    self.touch(app, origin, event, now_ns);
                }
            }
            InputItem::Event(InputEvent::Key { key, pressed, .. }) => {
                if origin == InputOrigin::PhysicalKeyboard {
                    app.record_physical_key(key, pressed, now_ns);
                }
                if let Some(action) =
                    hwkeys::map_key_with_context(key, pressed, app.is_generating())
                {
                    app.on_action(action);
                }
            }
            InputItem::Action(a) => app.on_action(a),
            InputItem::System(r) => return Some(r),
        }
        None
    }

    fn touch(
        &mut self,
        app: &mut crate::app::App,
        origin: InputOrigin,
        event: InputEvent,
        now_ns: u64,
    ) {
        let InputEvent::Touch {
            slot,
            phase,
            x,
            y,
            t_ns,
        } = event
        else {
            return;
        };
        let i = usize::from(slot);
        if i >= self.on_keys.len() {
            return;
        }
        let touchscreen = origin == InputOrigin::Touchscreen;
        // Contact bounce is judged per contact: the other thumb may follow at
        // any speed.
        if phase == TouchPhase::Down {
            self.bounce[i] = self.key_up[i].is_some_and(|(ux, uy, up)| {
                let cfg = self.recognizer.config();
                t_ns >= up
                    && t_ns - up < cfg.debounce_ns
                    && x.abs_diff(ux).max(y.abs_diff(uy)) <= cfg.slop_px
            });
        }
        if self.bounce[i] {
            return;
        }
        if i == 0 && phase != TouchPhase::Up {
            if phase == TouchPhase::Down {
                self.swipe = Swipe::default();
            }
            self.swipe.add(y, t_ns);
        }
        match phase {
            TouchPhase::Down => {
                app.touch_down(t_ns);
                self.travel[i] = (x, y, 0);
                self.on_keys[i] = app.key_touch_down(slot, x, y, t_ns);
                if self.on_keys[i] {
                    return;
                }
            }
            TouchPhase::Move => {
                let (sx, sy, far) = self.travel[i];
                self.travel[i].2 = far.max(x.abs_diff(sx).max(y.abs_diff(sy)));
                if self.on_keys[i] {
                    app.key_touch_move(slot, x, y);
                    return;
                }
            }
            TouchPhase::Up => {
                if self.on_keys[i] {
                    self.on_keys[i] = false;
                    self.key_up[i] = Some((x, y, t_ns));
                    app.key_touch_up(slot, x, y, t_ns);
                    if touchscreen {
                        self.count_tap(t_ns);
                    }
                    return;
                }
            }
        }
        let recognizer = if i == 0 {
            &mut self.recognizer
        } else {
            &mut self.second
        };
        let Some(g) = recognizer.handle(as_primary(event)) else {
            return;
        };
        if let Gesture::Tap { x, y } = g {
            // Buttons that destroy something keep the original tolerance.
            let (sx, sy, far) = self.travel[i];
            let far = far.max(x.abs_diff(sx).max(y.abs_diff(sy)));
            if far > GestureConfig::DEFAULT.slop_px && app.is_destructive_at(x, y) {
                return;
            }
            if touchscreen {
                self.count_tap(t_ns);
            }
        } else if i != 0 {
            return;
        }
        app.on_gesture(g);
        if g == Gesture::DragEnd {
            // Glide the list the drag started on, at the finger's last speed.
            let (sx, sy, _) = self.travel[i];
            app.start_glide(sx, sy, self.swipe.velocity(t_ns), now_ns);
        }
    }

    fn count_tap(&mut self, t_ns: u64) {
        self.taps += 1;
        self.last_tap_ns = t_ns;
    }

    /// Time-driven gestures (long press / key repeat); call once per loop.
    pub fn tick(&mut self, app: &mut crate::app::App, now_ns: u64) {
        if let Some(g) = self.recognizer.tick(now_ns) {
            app.on_gesture(g);
        }
    }

    /// Gesture the recognizer would emit for `event` (test helper).
    pub fn recognize(&mut self, event: InputEvent) -> Option<Gesture> {
        self.recognizer.handle(event)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn diverted_input_is_kept_in_order_and_bounded() {
        let mut router = InputRouter::new();
        assert_eq!(router.keep(InputItem::Action(UiAction::Submit), 1), None);
        assert!(
            router.take_diverted().is_empty(),
            "nothing is kept by default"
        );
        router.divert(true);
        let touch = |phase, x| {
            InputItem::Event(InputEvent::Touch {
                slot: 0,
                phase,
                x,
                y: 0,
                t_ns: 0,
            })
        };
        router.keep(touch(TouchPhase::Down, 0), 0);
        for x in 1..2 * MAX_DIVERTED as u32 {
            router.keep(touch(TouchPhase::Move, x), 0);
        }
        router.keep(touch(TouchPhase::Up, 9), 0);
        let reboot = InputItem::System(SystemRequest::Reboot);
        assert_eq!(router.keep(reboot, 0), Some(SystemRequest::Reboot));
        let kept = router.take_diverted();
        assert_eq!(kept.len(), MAX_DIVERTED);
        let phase = |e: &InputEvent| match e {
            InputEvent::Touch { phase, .. } => Some(*phase),
            _ => None,
        };
        assert_eq!(phase(&kept[0]), Some(TouchPhase::Down));
        assert_eq!(kept.last().and_then(phase), Some(TouchPhase::Up));
        let key = InputItem::Action(UiAction::Insert('a'));
        router.keep(key, 0);
        assert_eq!(router.take_diverted().len(), 2, "press and release");
        router.divert(false);
        assert!(!router.is_diverted());
    }

    struct Bytes(VecDeque<u8>);
    impl Bytes {
        fn new(s: &str) -> Self {
            Self(s.bytes().collect())
        }
    }
    impl ByteSource for Bytes {
        fn read_byte(&mut self) -> Option<u8> {
            self.0.pop_front()
        }
    }

    #[test]
    fn a_line_seen_inside_a_step_is_handled_once_by_the_next_poll() {
        let text = "\ntap 3 4\ncancel\nkey tap\ntap 900 1\ncancel now\n";
        let mut serial = SerialInput::new(Bytes::new(text), 100, 100);
        let poll = |serial: &mut SerialInput<Bytes>| {
            let mut items = Vec::new();
            serial.poll(0, &mut |i| items.push(i));
            items
        };
        assert_eq!(serial.poll_early(), Some(EarlyLine::Tap { x: 3, y: 4 }));
        // The line waits, and nothing more is read.
        assert_eq!(serial.poll_early(), None);
        assert_eq!(serial.accepted(), 0);
        // The poll handles it and all that follows.
        assert_eq!(poll(&mut serial).len(), 2 + 1 + 6);
        assert_eq!((serial.accepted(), serial.rejected()), (3, 2));

        let mut serial = SerialInput::new(Bytes::new("key a\ncancel\n"), 100, 100);
        // A line that wants no early feedback still holds its place.
        assert_eq!(serial.poll_early(), None);
        assert_eq!(serial.poll_early(), None);
        assert_eq!(poll(&mut serial).len(), 3);

        // Half a line: the rest comes later and nothing is lost.
        let mut serial = SerialInput::new(Bytes::new("can"), 100, 100);
        assert_eq!(serial.poll_early(), None);
        serial.bytes_mut().0.extend(b"cel\n");
        assert_eq!(serial.poll_early(), Some(EarlyLine::Cancel));
        assert_eq!(poll(&mut serial).len(), 1);
    }

    fn p(s: &str) -> Result<SerialCommand, ParseError> {
        parse_line(s, 1080, 2400)
    }

    #[test]
    fn parses_every_command() {
        assert_eq!(p("tap 10 20"), Ok(SerialCommand::Tap { x: 10, y: 20 }));
        assert_eq!(
            p("swipe 1 2 3 4"),
            Ok(SerialCommand::Swipe {
                x1: 1,
                y1: 2,
                x2: 3,
                y2: 4
            })
        );
        assert_eq!(
            p("key hello world"),
            Ok(SerialCommand::Key(Zeroizing::new("hello world".into())))
        );
        assert_eq!(p("ENTER"), Ok(SerialCommand::Enter));
        assert_eq!(p("cancel"), Ok(SerialCommand::Cancel));
        assert_eq!(p("talk"), Ok(SerialCommand::Talk));
        assert_eq!(p("hush"), Ok(SerialCommand::Hush));
        assert_eq!(p("talk now"), Err(ParseError::BadArguments));
        assert_eq!(p("backspace"), Ok(SerialCommand::Backspace));
        assert_eq!(p("back"), Ok(SerialCommand::Back));
        assert_eq!(p("up"), Ok(SerialCommand::ScrollUp));
        assert_eq!(p("down"), Ok(SerialCommand::ScrollDown));
        assert_eq!(p("reboot"), Ok(SerialCommand::Reboot));
        assert_eq!(p("reboot bootloader"), Ok(SerialCommand::RebootBootloader));
        assert_eq!(p("  tap   5   6  "), Ok(SerialCommand::Tap { x: 5, y: 6 }));
    }

    #[test]
    fn rejects_malformed_lines() {
        assert_eq!(p(""), Err(ParseError::Empty));
        assert_eq!(p("   "), Err(ParseError::Empty));
        assert_eq!(p("tap 1"), Err(ParseError::BadArguments));
        assert_eq!(p("tap 1 2 3"), Err(ParseError::BadArguments));
        assert_eq!(p("tap a b"), Err(ParseError::BadArguments));
        assert_eq!(p("tap -1 5"), Err(ParseError::BadArguments));
        assert_eq!(p("tap 1080 0"), Err(ParseError::OutOfBounds));
        assert_eq!(p("tap 0 2400"), Err(ParseError::OutOfBounds));
        assert_eq!(p("swipe 1 2 3"), Err(ParseError::BadArguments));
        assert_eq!(p("key"), Err(ParseError::BadArguments));
        assert_eq!(p("key \u{e9}"), Err(ParseError::BadArguments));
        assert_eq!(p("enter now"), Err(ParseError::BadArguments));
        assert_eq!(p("reboot fast"), Err(ParseError::BadArguments));
        assert_eq!(p("dance"), Err(ParseError::UnknownCommand));
        let long = alloc::format!("key {}", "a".repeat(MAX_SERIAL_LINE));
        assert_eq!(p(&long), Err(ParseError::TooLong));
    }

    fn drain<B: ByteSource>(s: &mut SerialInput<B>, now: u64) -> Vec<InputItem> {
        let mut v = Vec::new();
        s.poll(now, &mut |i| v.push(i));
        v
    }

    #[test]
    fn tap_expands_to_down_up_inside_tap_window() {
        let mut voice = SerialInput::new(Bytes::new("talk\nhush\n"), 1080, 2400);
        let mut inputs = 0;
        voice.poll(0, &mut |_| inputs += 1);
        assert_eq!(
            (voice.take_voice(), voice.take_voice(), voice.take_voice()),
            (Some(true), Some(false), None)
        );
        assert_eq!(inputs, 0, "not inputs of the app");
        let mut s = SerialInput::new(Bytes::new("tap 100 200\n"), 1080, 2400);
        let items = drain(&mut s, 1_000);
        assert_eq!(
            items,
            vec![
                touch_ev(TouchPhase::Down, 100, 200, 1_000),
                touch_ev(TouchPhase::Up, 100, 200, 1_000 + TAP_HOLD_NS),
            ]
        );
        assert_eq!(s.accepted(), 1);
    }

    #[test]
    fn consecutive_taps_are_spaced_past_debounce() {
        let mut s = SerialInput::new(Bytes::new("tap 1 1\ntap 2 2\n"), 1080, 2400);
        let items = drain(&mut s, 0);
        let times: Vec<u64> = items
            .iter()
            .map(|i| match i {
                InputItem::Event(InputEvent::Touch { t_ns, .. }) => *t_ns,
                _ => panic!(),
            })
            .collect();
        assert_eq!(times.len(), 4);
        // Second Down is after first Up by more than the debounce window.
        assert!(times[2] - times[1] > 40_000_000);
    }

    #[test]
    fn swipe_interpolates_and_ends_on_target() {
        let mut s = SerialInput::new(Bytes::new("swipe 100 1000 100 200\n"), 1080, 2400);
        let items = drain(&mut s, 0);
        assert_eq!(items.len(), 2 + SWIPE_STEPS as usize);
        assert_eq!(items[0], touch_ev(TouchPhase::Down, 100, 1000, 0));
        match items[items.len() - 1] {
            InputItem::Event(InputEvent::Touch { phase, x, y, .. }) => {
                assert_eq!((phase, x, y), (TouchPhase::Up, 100, 200));
            }
            _ => panic!(),
        }
        // Monotonic y decrease.
        let ys: Vec<u32> = items
            .iter()
            .filter_map(|i| match i {
                InputItem::Event(InputEvent::Touch { y, .. }) => Some(*y),
                _ => None,
            })
            .collect();
        assert!(ys.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn key_text_becomes_char_presses_and_partial_lines_wait() {
        let mut s = SerialInput::new(Bytes::new("key h"), 1080, 2400);
        assert!(drain(&mut s, 0).is_empty(), "no newline yet");
        s.bytes.0.extend(b"i\r\n".iter().copied());
        let items = drain(&mut s, 5);
        let chars: Vec<(char, bool)> = items
            .iter()
            .filter_map(|i| match i {
                InputItem::Event(InputEvent::Key {
                    key: Key::Char(c),
                    pressed,
                    ..
                }) => Some((*c, *pressed)),
                _ => None,
            })
            .collect();
        assert_eq!(
            chars,
            vec![('h', true), ('h', false), ('i', true), ('i', false)]
        );
    }

    #[test]
    fn rejected_lines_are_counted_and_reported_without_events() {
        let mut s = SerialInput::new(Bytes::new("bogus\ntap 99999 0\n\n"), 1080, 2400);
        assert!(drain(&mut s, 0).is_empty());
        assert_eq!(s.rejected(), 2);
        assert_eq!(s.accepted(), 0);
        let (line, err) = s.take_error().unwrap();
        assert_eq!(line, "tap 99999 0");
        assert_eq!(err, ParseError::OutOfBounds);
        assert!(s.take_error().is_none());
    }

    #[test]
    fn status_requests_a_snapshot_without_app_input() {
        let mut serial = SerialInput::new(Bytes::new("status\n"), 1080, 2400);
        assert!(drain(&mut serial, 0).is_empty());
        assert_eq!(serial.accepted(), 1);
        assert!(serial.take_status_request());
        assert!(!serial.take_status_request());
    }

    #[test]
    fn overlong_line_is_rejected_whole_and_recovers() {
        let long = "a".repeat(MAX_SERIAL_LINE * 3);
        let input = alloc::format!("{long}\nenter\n");
        // Two polls: bytes per poll are bounded.
        let mut s = SerialInput::new(Bytes::new(&input), 1080, 2400);
        let mut all = Vec::new();
        for _ in 0..4 {
            all.extend(drain(&mut s, 0));
        }
        assert_eq!(s.rejected(), 1);
        assert_eq!(s.accepted(), 1);
        assert!(all.iter().any(|i| matches!(
            i,
            InputItem::Event(InputEvent::Key {
                key: Key::Enter,
                ..
            })
        )));
    }

    #[test]
    fn poll_is_bounded_per_call() {
        let input = "a".repeat(MAX_BYTES_PER_POLL * 2);
        let mut s = SerialInput::new(Bytes::new(&input), 1080, 2400);
        drain(&mut s, 0);
        assert_eq!(s.bytes.0.len(), MAX_BYTES_PER_POLL);
    }

    #[test]
    fn cancel_and_reboot_map_to_action_and_system_items() {
        let mut s = SerialInput::new(Bytes::new("cancel\nreboot bootloader\n"), 1080, 2400);
        assert_eq!(
            drain(&mut s, 0),
            vec![
                InputItem::Action(UiAction::Cancel),
                InputItem::System(SystemRequest::RebootBootloader)
            ]
        );
    }

    #[test]
    fn unavailable_touch_is_silent() {
        let mut t = UnavailableTouch::new("clocks not brought up");
        let mut n = 0;
        t.poll(0, &mut |_| n += 1);
        assert_eq!(n, 0);
        assert_eq!(t.origin(), InputOrigin::Touchscreen);
        assert!(!t.reason().is_empty());
    }

    struct Fake(Vec<InputEvent>);
    impl InputSource for Fake {
        fn poll(&mut self, sink: &mut dyn FnMut(InputEvent)) {
            for e in self.0.drain(..) {
                sink(e);
            }
        }
    }

    #[test]
    fn a_queued_up_is_handled_before_the_long_press_timer() {
        let mut router = InputRouter::new();
        let at = |phase, t_ns| InputEvent::Touch {
            slot: 0,
            phase,
            x: 10,
            y: 10,
            t_ns,
        };
        // Both events waited in the queue during a 2 s engine step, and are
        // drained before the timer runs: a short tap stays a tap.
        assert_eq!(router.recognize(at(TouchPhase::Down, 0)), None);
        assert_eq!(
            router.recognize(at(TouchPhase::Up, 80_000_000)),
            Some(Gesture::Tap { x: 10, y: 10 })
        );
        assert_eq!(router.recognizer.tick(2_000_000_000), None);
    }

    #[test]
    fn only_a_queued_tap_inside_the_rectangle_is_found_and_nothing_is_consumed() {
        let mut router = InputRouter::new();
        let at = |phase, x, t_ns| InputEvent::Touch {
            slot: 0,
            phase,
            x,
            y: 10,
            t_ns,
        };
        let stop = Rect {
            x: 100,
            y: 0,
            w: 50,
            h: 50,
        };
        let queue = [
            at(TouchPhase::Down, 10, 0),
            at(TouchPhase::Up, 10, 1),
            at(TouchPhase::Down, 120, 100_000_000),
            at(TouchPhase::Up, 120, 150_000_000),
        ];
        assert_eq!(router.queued_tap_in(stop, queue), Some(150_000_000));
        assert_eq!(router.queued_tap_in(stop, queue[..3].iter().copied()), None);
        // The press was dispatched earlier; only the release is queued.
        assert_eq!(router.recognize(queue[2]), None);
        assert_eq!(router.queued_tap_in(stop, [queue[3]]), Some(150_000_000));
        assert!(router.recognizer.is_down());
    }

    #[test]
    fn source_backend_wraps_input_source() {
        let ev = InputEvent::Key {
            key: Key::Enter,
            pressed: true,
            t_ns: 1,
        };
        let mut b = SourceBackend::new("virtio", InputOrigin::PhysicalKeyboard, Fake(vec![ev]));
        let mut got = Vec::new();
        b.poll(0, &mut |i| got.push(i));
        assert_eq!(got, vec![InputItem::Event(ev)]);
        assert_eq!(b.name(), "virtio");
    }
}
