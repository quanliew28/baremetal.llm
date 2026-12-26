//! The TUI's types as the browser's.

use platform_api::{Framebuffer, InputEvent, Key, PixelFormat, Rect, TouchPhase};
use web_core::{IRect, Modifiers, PointerPhase, Surface, SurfaceInfo};

/// The TUI's framebuffer: on the phone, its safe area on the shadow buffer.
pub struct Screen<'a>(pub &'a mut dyn Framebuffer);

impl Surface for Screen<'_> {
    fn info(&self) -> SurfaceInfo {
        let info = self.0.info();
        SurfaceInfo {
            width: info.width,
            height: info.height,
            stride: info.stride_bytes as usize,
            format: match info.format {
                PixelFormat::Xrgb8888 => web_core::PixelFormat::Bgrx8888,
                PixelFormat::Xbgr8888 => web_core::PixelFormat::Rgbx8888,
                PixelFormat::Rgb565 => web_core::PixelFormat::Rgb565,
            },
        }
    }
    fn pixels(&mut self) -> &mut [u8] {
        self.0.pixels_mut()
    }
    fn present(&mut self, dirty: IRect) {
        let at = |v: i32| u32::try_from(v).unwrap_or(0);
        self.0.present(Rect {
            x: at(dirty.x),
            y: at(dirty.y),
            w: at(dirty.w),
            h: at(dirty.h),
        });
    }
}

pub fn to_event(event: InputEvent) -> Option<web_core::InputEvent> {
    match event {
        InputEvent::Touch {
            slot,
            phase,
            x,
            y,
            t_ns,
        } => Some(web_core::InputEvent::Pointer {
            id: slot,
            phase: match phase {
                TouchPhase::Down => PointerPhase::Down,
                TouchPhase::Move => PointerPhase::Move,
                TouchPhase::Up => PointerPhase::Up,
            },
            x: x as f32,
            y: y as f32,
            time_ms: t_ns / 1_000_000,
        }),
        InputEvent::Key {
            key, pressed: true, ..
        } => {
            use web_core::Key as Web;
            let key = match key {
                Key::Char(c) => Web::Char(c),
                Key::Enter => Web::Enter,
                Key::Backspace => Web::Backspace,
                Key::Delete => Web::Delete,
                Key::Left => Web::Left,
                Key::Right => Web::Right,
                Key::Up => Web::Up,
                Key::Down => Web::Down,
                Key::Home => Web::Home,
                Key::End => Web::End,
                Key::PageUp => Web::PageUp,
                Key::PageDown => Web::PageDown,
                Key::Tab => Web::Tab,
                Key::Escape => Web::Escape,
                Key::VolumeUp | Key::VolumeDown | Key::Power => return None,
            };
            Some(web_core::InputEvent::Key {
                key,
                modifiers: Modifiers::default(),
            })
        }
        InputEvent::Key { .. } => None,
    }
}
