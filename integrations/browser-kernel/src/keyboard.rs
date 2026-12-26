//! The TUI's on-screen keyboard under the browser's pages.

use tui::input::{KeyboardConfig, UiAction, VirtualKeyboard};
use web_core::{Key, Point, PointerPhase, Rect, Size};
use web_engine::SoftKeyboard;

/// Finger-sized keys, in CSS pixels.
const KEY_HEIGHT: f32 = 48.0;
const ROWS: f32 = 4.5;

pub struct TuiKeyboard {
    keys: VirtualKeyboard,
    /// Device pixels per CSS pixel: the TUI's keyboard counts device pixels.
    scale: f32,
}

impl TuiKeyboard {
    pub fn new(scale: f32) -> Self {
        Self {
            keys: VirtualKeyboard::with_config(
                platform_api::Rect {
                    x: 0,
                    y: 0,
                    w: 1,
                    h: 1,
                },
                KeyboardConfig::DEFAULT,
            ),
            scale,
        }
    }

    fn device(&self, at: Point) -> (u32, u32) {
        // The casts saturate, so a point off the screen stays off every key.
        ((at.x * self.scale) as u32, (at.y * self.scale) as u32)
    }
}

fn key_of(action: UiAction) -> Option<Key> {
    Some(match action {
        UiAction::Insert(c) => Key::Char(c),
        UiAction::Backspace => Key::Backspace,
        UiAction::Delete => Key::Delete,
        UiAction::CursorLeft => Key::Left,
        UiAction::CursorRight => Key::Right,
        UiAction::CursorHome => Key::Home,
        UiAction::CursorEnd => Key::End,
        UiAction::Submit => Key::Enter,
        UiAction::ToggleKeyboard => Key::Escape,
        _ => return None,
    })
}

impl SoftKeyboard for TuiKeyboard {
    fn height(&self, screen: Size) -> f32 {
        (KEY_HEIGHT * ROWS).min(screen.h * 0.5)
    }

    fn set_area(&mut self, area: Rect) {
        let device = |v: f32| (v * self.scale) as u32;
        self.keys.set_rect(platform_api::Rect {
            x: device(area.x),
            y: device(area.y),
            w: device(area.w),
            h: device(area.h),
        });
    }

    fn set_numeric(&mut self, _numeric: bool) {
        // The digits are one key away, and which layer is up is the
        // keyboard's own state.
    }

    fn keys(&self, key: &mut dyn FnMut(Rect, &str, bool)) {
        let css = |v: u32| v as f32 / self.scale;
        for cap in self.keys.keycaps() {
            let r = cap.rect;
            key(
                Rect::new(css(r.x), css(r.y), css(r.w), css(r.h)),
                cap.label,
                cap.active,
            );
        }
    }

    fn pointer(&mut self, phase: PointerPhase, at: Point, now_ms: u64) -> Option<Key> {
        let (x, y) = self.device(at);
        let now_ns = now_ms.saturating_mul(1_000_000);
        match phase {
            PointerPhase::Down => {
                self.keys.press_start(x, y, now_ns);
                None
            }
            PointerPhase::Move => {
                self.keys.press_move(x, y);
                None
            }
            PointerPhase::Up => self.keys.press_end(x, y, now_ns).and_then(key_of),
            PointerPhase::Cancel => {
                self.keys.press_cancel();
                None
            }
        }
    }

    fn tick(&mut self, now_ms: u64) -> Option<Key> {
        self.keys
            .tick(now_ms.saturating_mul(1_000_000))
            .and_then(key_of)
    }

    fn next_tick(&self) -> Option<u64> {
        // Its clock is its own; while a key is held it is asked every turn.
        self.keys.is_pressed().then_some(0)
    }
}
