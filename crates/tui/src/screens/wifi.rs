//! Wi-Fi sub-screen of System: the switch, the networks heard, and what is
//! asked before joining one.

use alloc::format;
use alloc::string::String;

use platform_api::Rect;
use wlan::radio::{Seen, Status};
use wlan::rsn::Security;
use wlan::Ssid;

use super::{draw_button_clipped, draw_text, ellipsize, wrap_text, Layout};
use crate::app::wifi::Entry;
use crate::app::{App, HitAction};
use crate::render::Canvas;

/// A network's name is anybody's bytes: what could move or hide text is shown
/// as `?`.
pub(crate) fn name(ssid: &Ssid) -> String {
    String::from_utf8_lossy(ssid.as_bytes())
        .chars()
        .map(|c| match c {
            c if c.is_control() => '?',
            '\u{061c}'
            | '\u{feff}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{2069}' => '?',
            c => c,
        })
        .collect()
}

fn strength(dbm: i8) -> &'static str {
    match dbm {
        -55.. => "strong",
        -67.. => "good",
        -78.. => "weak",
        _ => "very weak",
    }
}

fn protection(security: Security) -> &'static str {
    match security {
        Security::Open => "OPEN",
        Security::Wpa2 => "WPA2",
        Security::Wpa3 => "WPA3",
        Security::Wpa2Wpa3 => "WPA2/3",
        Security::Enterprise => "user name",
        Security::Weak => "too old",
        Security::Unsupported => "unsupported",
    }
}

fn state_line(app: &App) -> String {
    let wifi = &app.wifi;
    if !wifi.has_radio() {
        return String::from("This image has no Wi-Fi radio or firmware.");
    }
    if wifi.starting {
        return String::from("Starting the radio... (about 2 seconds)");
    }
    let wanted = wifi.wanted.as_ref().map(name).unwrap_or_default();
    match wifi.status {
        Status::Off => String::from("Wi-Fi is off. It is off at every start."),
        Status::Starting => String::from("Starting the radio..."),
        Status::Idle => String::from("On. Tap a network to join it."),
        Status::Scanning => String::from("Looking for networks..."),
        Status::Joining => format!("Joining {wanted}..."),
        Status::Up => format!("Connected to {wanted}."),
        Status::Failed(why) => String::from(why),
    }
}

struct Pen<'a, 'b> {
    canvas: &'a mut Canvas<'b>,
    layout: &'a Layout,
    body: Rect,
    y: u32,
}

impl Pen<'_, '_> {
    fn cols(&self) -> u32 {
        (self.body.w.saturating_sub(self.layout.font_w) / self.layout.font_w.max(1)).max(1)
    }

    /// Wrapped lines, as far as the body reaches.
    fn text(&mut self, text: &str, fg: u32) {
        let mut lines = alloc::vec::Vec::new();
        wrap_text(text, self.cols() as usize, &mut lines);
        for line in lines {
            if self.y + self.layout.font_h > self.body.y + self.body.h {
                return;
            }
            let at = (self.body.x + self.layout.font_w / 2, self.y);
            let bg = self.layout.theme.background;
            draw_text(self.canvas, self.layout, at, self.cols(), &line, fg, bg);
            self.y += self.layout.font_h;
        }
    }

    /// A row of buttons of one width.
    fn buttons(&mut self, app: &mut App, buttons: &[(&str, HitAction)]) {
        let height = self.layout.row_height();
        if buttons.is_empty() || self.y + height > self.body.y + self.body.h {
            return;
        }
        let width = self.body.w / buttons.len() as u32;
        for (i, &(label, action)) in buttons.iter().enumerate() {
            let rect = Rect {
                x: self.body.x + width * i as u32,
                y: self.y,
                w: width,
                h: height,
            };
            draw_button_clipped(self.canvas, self.layout, rect, label, false, true);
            app.hit(rect, action);
        }
        self.y += height;
    }
}

fn row(pen: &mut Pen<'_, '_>, rect: Rect, seen: &Seen) {
    let theme = pen.layout.theme;
    let pad = pen.layout.font_w / 2;
    pen.canvas.fill_rect(
        Rect {
            y: rect.y + rect.h - 1,
            h: 1,
            ..rect
        },
        theme.border,
    );
    let right = format!(
        "{}  {} {} dBm",
        protection(seen.security),
        strength(seen.dbm),
        seen.dbm
    );
    let right_cols = right.chars().count() as u32;
    let room = pen.cols().saturating_sub(right_cols + 1);
    let ty = rect.y + rect.h.saturating_sub(pen.layout.font_h) / 2;
    let left = ellipsize(&name(&seen.ssid), room as usize);
    draw_text(
        pen.canvas,
        pen.layout,
        (rect.x + pad, ty),
        room,
        &left,
        theme.text,
        theme.background,
    );
    let x = (rect.x + rect.w).saturating_sub(pad + right_cols * pen.layout.font_w);
    draw_text(
        pen.canvas,
        pen.layout,
        (x, ty),
        right_cols,
        &right,
        theme.text_dim,
        theme.background,
    );
}

pub fn render(app: &mut App, canvas: &mut Canvas<'_>, layout: &Layout, body: Rect) {
    app.wifi.drawn = true;
    let theme = layout.theme;
    let mut pen = Pen {
        canvas,
        layout,
        body,
        y: body.y,
    };
    pen.text("WI-FI", theme.accent);
    match &app.wifi.entry {
        Some(Entry::Country(typed)) => {
            let line = format!("Country (two letters): {typed}_");
            pen.text(
                "Which country is the phone in? It decides which channels and how much power may be used. Asked once after each start.",
                theme.text,
            );
            pen.text(&line, theme.accent);
            if let Some(why) = &app.wifi.message {
                pen.text(why, theme.error);
            }
            let mut buttons = alloc::vec![
                ("Turn on", HitAction::WifiSubmit),
                ("Cancel", HitAction::WifiClose)
            ];
            if app.keyboard_hidden() {
                buttons.push(("Keyboard", HitAction::WifiKeyboard));
            }
            pen.buttons(app, &buttons);
        }
        Some(Entry::Password {
            ssid, typed, shown, ..
        }) => {
            let title = format!("Password for {}", name(ssid));
            // Never longer than the screen is wide, and nothing but stars
            // unless asked.
            let mut field = zeroize::Zeroizing::new(String::with_capacity(typed.len() + 1));
            for &byte in typed.iter() {
                field.push(if *shown { char::from(byte) } else { '*' });
            }
            field.push('_');
            let show = if *shown { "Hide" } else { "Show" };
            pen.text(&title, theme.text);
            let cols = pen.cols() as usize;
            for start in (0..field.len()).step_by(cols) {
                if let Some(piece) = field.get(start..field.len().min(start + cols)) {
                    let at = (pen.body.x + layout.font_w / 2, pen.y);
                    draw_text(
                        pen.canvas,
                        layout,
                        at,
                        cols as u32,
                        piece,
                        theme.accent,
                        theme.background,
                    );
                    pen.y += layout.font_h;
                }
            }
            if let Some(why) = &app.wifi.message {
                pen.text(why, theme.error);
            }
            let mut buttons = alloc::vec![
                (show, HitAction::WifiShow),
                ("Join", HitAction::WifiSubmit),
                ("Cancel", HitAction::WifiClose),
            ];
            if app.keyboard_hidden() {
                buttons.push(("Keyboard", HitAction::WifiKeyboard));
            }
            pen.buttons(app, &buttons);
        }
        None => list(app, &mut pen),
    }
}

/// The switch of the settings page, and where the page is.
fn page(app: &mut App, pen: &mut Pen<'_, '_>) {
    let theme = pen.layout.theme;
    let label = match app.wifi.page_on {
        true => "Settings page: on. Turn off",
        false => "Settings page over Wi-Fi: turn on",
    };
    pen.buttons(app, &[(label, HitAction::WifiPage)]);
    if !app.wifi.page_on {
        return;
    }
    let line = app.wifi.page_line.clone();
    let line = line.unwrap_or_else(|| String::from("Starting the page..."));
    pen.text(&line, theme.accent);
    pen.text(
        "Not encrypted: others on this network could read the code and change settings.",
        theme.warning,
    );
}

/// The switch of the API for other programs, and where it is.
fn api(app: &mut App, pen: &mut Pen<'_, '_>) {
    let theme = pen.layout.theme;
    let label = match app.wifi.api_on {
        true => "API for programs: on. Turn off",
        false => "API for programs over Wi-Fi: turn on",
    };
    pen.buttons(app, &[(label, HitAction::WifiApi)]);
    if !app.wifi.api_on {
        return;
    }
    let line = app.wifi.api_line.clone();
    let line = line.unwrap_or_else(|| String::from("Starting the API..."));
    pen.text(&line, theme.accent);
    pen.text(
        "Not encrypted: others on this network could read the key and the chats.",
        theme.warning,
    );
}

fn list(app: &mut App, pen: &mut Pen<'_, '_>) {
    let theme = pen.layout.theme;
    let status = app.wifi.status;
    let colour = match status {
        Status::Failed(_) => theme.error,
        _ => theme.text,
    };
    pen.text(&state_line(app), colour);
    if !app.wifi.has_radio() {
        return;
    }
    if status == Status::Up {
        let address = app.wifi.address.clone();
        let line = address.unwrap_or_else(|| String::from("Waiting for an address..."));
        pen.text(&line, theme.text_dim);
    }
    if let Some(why) = &app.wifi.message {
        pen.text(why, theme.warning);
    }
    let on = app.wifi.on();
    let mut buttons = alloc::vec![(
        if on { "Turn off" } else { "Turn on" },
        HitAction::WifiPower
    )];
    if matches!(status, Status::Idle | Status::Up | Status::Failed(_)) {
        buttons.push(("Scan", HitAction::WifiScan));
    }
    if matches!(status, Status::Joining | Status::Up) {
        buttons.push(("Leave", HitAction::WifiLeave));
    }
    pen.buttons(app, &buttons);
    if status == Status::Up && app.wifi.page_offered {
        page(app, pen);
        api(app, pen);
    }
    if !on {
        pen.text(
            "While on, the phone only calls out: it serves nothing over Wi-Fi unless you turn on its settings page or the API.",
            theme.text_dim,
        );
        return;
    }
    let height = pen.layout.row_height();
    let fitting = (pen.body.y + pen.body.h).saturating_sub(pen.y) / height;
    let last = app.wifi.seen.len().saturating_sub(fitting as usize);
    app.system_scroll = app.system_scroll.min(last);
    let seen = app.wifi.seen.clone();
    for (i, seen) in seen
        .iter()
        .enumerate()
        .skip(app.system_scroll)
        .take(fitting as usize)
    {
        let rect = Rect {
            x: pen.body.x,
            y: pen.y,
            w: pen.body.w,
            h: height,
        };
        row(pen, rect, seen);
        app.hit(rect, HitAction::WifiRow(i));
        pen.y += height;
    }
}
