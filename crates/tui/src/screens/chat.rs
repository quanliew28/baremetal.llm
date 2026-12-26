//! Chat workspace: header strip, conversation, telemetry, composer, keyboard.
//! OWNER: Agent A (Wave 2 integration).

use super::keyboard::render_keycaps;
use super::{
    draw_button_clipped, draw_text, fit_fields, format_rate, format_temp, format_ttft, system,
    Field, Layout,
};
use crate::app::{App, HitAction, ModelState, Screen};
use crate::render::{font, Canvas};
use crate::widgets::horizontal_bar_colored;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use platform_api::Rect;

/// Buttons beside the prompt: Send only, or all of them without a toolbar.
pub(crate) const MAX_BUTTONS: usize = 4;
/// Prompt lines shown at once.
const PROMPT_ROWS: usize = 4;

/// The grid's place inside the conversation: half a cell in from both sides.
pub(crate) fn text_rect(conversation: Rect, font_w: u32) -> Rect {
    let margin = (font_w / 2).min(conversation.w / 4);
    Rect {
        x: conversation.x.saturating_add(margin),
        w: conversation.w.saturating_sub(margin.saturating_mul(2)),
        ..conversation
    }
}

/// Model, what it is doing, its speed and the temperature. The other figures
/// are under Details.
fn render_header(app: &App, canvas: &mut Canvas, layout: &Layout) {
    let theme = &layout.theme;
    let (status, strip) = (layout.plan.status, layout.plan.perf_strip);
    canvas.fill_rect(status, theme.surface);
    canvas.fill_rect(strip, theme.surface);
    let rect = Rect {
        w: if strip.h > 0 { strip.w } else { status.w },
        h: status.h.saturating_add(strip.h),
        ..status
    };
    if rect.h > 1 {
        let y = rect.y.saturating_add(rect.h - 1);
        canvas.fill_rect(Rect { y, h: 1, ..rect }, theme.border);
    }
    let fh = layout.font_h.max(1);
    let lines = (rect.h / fh).min(2);
    let room = rect.w.saturating_sub(super::radio_mark_width(app, layout));
    let cols = (room / layout.font_w.max(1)).saturating_sub(1).max(1);
    let x = rect.x.saturating_add(layout.font_w / 2);
    let y = rect
        .y
        .saturating_add(rect.h.saturating_sub(lines.saturating_mul(fh)) / 2);
    let name = super::ellipsize(&app.model_display_name(), cols as usize);
    if lines == 2 {
        draw_text(
            canvas,
            layout,
            (x, y),
            cols,
            &name,
            theme.text,
            theme.surface,
        );
    }
    let (state, busy) = match &app.cfg.state {
        ModelState::Ready(_) if app.prompt_progress().is_some() => ("Reading", true),
        ModelState::Ready(_) if app.engine_active => ("Answering", true),
        ModelState::Ready(_) => ("Ready", false),
        ModelState::Loading | ModelState::Unloading => ("Loading", true),
        ModelState::Failed { .. } | ModelState::Unloaded => ("No model", false),
    };
    let speed = format_rate(app.metrics.decode_tok_s.or(app.stats.decode_tok_s));
    let temp = format_temp(app.temp_mc);
    let notice = app.thermal_notice().map(|notice| {
        if app.thermal_prompt_queued() {
            format!("{notice} - prompt queued")
        } else {
            notice
        }
    });
    let field = |value| Field { label: "", value };
    let (line, fg) = match (notice.as_deref(), lines) {
        (Some(notice), _) => (fit_fields(&[field(notice)], cols as usize), theme.warning),
        (None, 2) => (
            fit_fields(&[field(state), field(&speed), field(&temp)], cols as usize),
            if busy { theme.accent } else { theme.text_dim },
        ),
        (None, _) => (
            fit_fields(&[field(&name), field(state), field(&speed)], cols as usize),
            theme.text,
        ),
    };
    let y = y.saturating_add(lines.saturating_sub(1).saturating_mul(fh));
    draw_text(canvas, layout, (x, y), cols, &line, fg, theme.surface);
}

/// The figures that are not in the header, for the Details panel.
pub(crate) fn detail_line(app: &App, cols: usize) -> String {
    let ctx = format!("{}/{}", app.stats.context_used, app.stats.context_limit);
    let pre = format_rate(app.metrics.prefill_tok_s.or(app.stats.prefill_tok_s));
    let ttft = format_ttft(app.metrics.ttft_ms.or(app.stats.ttft_ms));
    let field = |label, value| Field { label, value };
    fit_fields(
        &[
            field("", app.model_quant_display()),
            field("", app.backend_name()),
            field("ctx", &ctx),
            field("pre", &pre),
            field("ttft", &ttft),
        ],
        cols,
    )
}

/// Text columns of the prompt box.
fn prompt_cols(layout: &Layout, prompt: Rect) -> usize {
    (prompt.w.saturating_sub(layout.font_w.saturating_mul(3)) / layout.font_w.max(1)).max(1)
        as usize
}

/// Where each character of the prompt goes, as (row, column); the last entry
/// is the place after the end. Lines break after a space where there is one.
fn prompt_cells(prompt: &[char], cols: usize) -> Vec<(usize, usize)> {
    let mut cells = Vec::with_capacity(prompt.len() + 1);
    let (mut row, mut col) = (0, 0);
    // First character of the word being placed.
    let mut word = 0;
    for (i, ch) in prompt.iter().copied().chain([' ']).enumerate() {
        let width = font::char_cells(ch);
        while col + width > cols && col > 0 {
            let start = cells.get(word).map_or(0, |cell: &(usize, usize)| cell.1);
            (row, col) = (row + 1, 0);
            if start > 0 {
                for cell in &mut cells[word..] {
                    *cell = (row, cell.1 - start);
                    col = cell.1 + font::char_cells(prompt[word]);
                    word += 1;
                }
            }
            word = i;
        }
        if ch == ' ' {
            word = i + 1;
        }
        cells.push((row, col));
        col += width;
    }
    cells
}

/// Lines the prompt box needs for the whole prompt, at most [`PROMPT_ROWS`].
pub(crate) fn prompt_rows(app: &App, layout: &Layout) -> u32 {
    let cols = prompt_cols(layout, chat_buttons(app, layout).0);
    let rows = prompt_cells(&app.chat.prompt, cols)
        .last()
        .map_or(1, |cell| cell.0 + 1);
    rows.min(PROMPT_ROWS) as u32
}

fn render_prompt(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = &layout.theme;
    let (fw, fh) = (layout.font_w, layout.font_h.max(1));
    canvas.fill_rect(rect, theme.background);
    let cells = prompt_cells(&app.chat.prompt, prompt_cols(layout, rect));
    let cursor = app.chat.cursor.min(app.chat.prompt.len());
    let rows = cells.last().map_or(1, |cell| cell.0 + 1);
    let shown = rows.min((rect.h / fh).max(1) as usize).min(PROMPT_ROWS);
    // The cursor stays in sight.
    let first = (cells[cursor].0 + 1).saturating_sub(shown);
    let top = rect
        .y
        .saturating_add(rect.h.saturating_sub(shown as u32 * fh) / 2);
    if first == 0 {
        let x = rect.x.saturating_add(fw / 2);
        draw_text(
            canvas,
            layout,
            (x, top),
            2,
            "> ",
            theme.user_prompt,
            theme.background,
        );
    }
    let left = rect.x.saturating_add(fw.saturating_mul(2));
    for (index, &(row, col)) in cells.iter().enumerate() {
        if row < first || row >= first + shown {
            continue;
        }
        let x = left.saturating_add(col as u32 * fw);
        let y = top.saturating_add((row - first) as u32 * fh);
        let ch = app.chat.prompt.get(index).copied();
        let width = font::char_cells(ch.unwrap_or(' ')).max(1) as u32 * fw;
        if x.saturating_add(width) > rect.x.saturating_add(rect.w) {
            continue;
        }
        let (fg, bg) = if index == cursor {
            (theme.background, theme.text)
        } else {
            (theme.text, theme.background)
        };
        canvas.fill_rect(
            Rect {
                x,
                y,
                w: width,
                h: fh,
            },
            if index == cursor {
                bg
            } else {
                theme.background
            },
        );
        if let Some(ch) = ch {
            canvas.blit_glyph(layout.font, x, y, ch, fg, bg);
        }
    }
    if app.chat.prompt.is_empty() {
        let hint = if app.keyboard_shown() {
            ""
        } else {
            "Tap to type"
        };
        let cols = prompt_cols(layout, rect) as u32;
        let x = left.saturating_add(fw.saturating_mul(2));
        draw_text(
            canvas,
            layout,
            (x, top),
            cols.saturating_sub(2),
            hint,
            theme.text_dim,
            theme.background,
        );
    }
}

/// The strip just above the buttons that says why a prompt is waiting, how
/// far it is read, or that the chat can only be read.
pub(crate) fn wait_line_rect(layout: &Layout) -> Rect {
    let composer = layout.plan.composer;
    let top = composer.y.saturating_sub(layout.plan.toolbar.h);
    let h = layout.font_h.saturating_mul(2).min(top);
    Rect {
        x: composer.x,
        y: top - h,
        w: composer.w,
        h,
    }
}

fn render_wait_line(app: &App, canvas: &mut Canvas, layout: &Layout) {
    let Some((text, progress)) = app.wait_line() else {
        return;
    };
    let rect = wait_line_rect(layout);
    let theme = &layout.theme;
    let (fg, bg) = if progress.is_some() {
        (theme.user_prompt, theme.surface)
    } else {
        (theme.background, theme.user_prompt)
    };
    canvas.fill_rect(rect, bg);
    let bar_h = if progress.is_some() {
        layout.font_h / 4
    } else {
        0
    };
    if let Some((done, total)) = progress {
        let track = Rect {
            y: rect.y.saturating_add(rect.h.saturating_sub(bar_h)),
            h: bar_h,
            ..rect
        };
        horizontal_bar_colored(
            canvas,
            track,
            done as u64,
            total as u64,
            theme.border,
            theme.user_prompt,
        );
    }
    let y = rect
        .y
        .saturating_add(rect.h.saturating_sub(bar_h + layout.font_h) / 2);
    draw_text(
        canvas,
        layout,
        (rect.x.saturating_add(layout.font_w / 2), y),
        (rect.w / layout.font_w.max(1)).saturating_sub(1),
        text,
        fg,
        bg,
    );
}

/// The button that returns to the newest line, over the conversation's corner.
fn latest_rect(layout: &Layout) -> Rect {
    let conv = layout.plan.conversation;
    let w = layout.font_w.saturating_mul(12).min(conv.w);
    let bottom = conv.y.saturating_add(conv.h);
    let above_wait = bottom.saturating_sub(layout.font_h.saturating_mul(2));
    let h = layout.min_touch.max(layout.font_h).min(conv.h / 2);
    Rect {
        x: conv.x.saturating_add(conv.w - w),
        y: above_wait.saturating_sub(h).max(conv.y),
        w,
        h,
    }
}

/// The prompt box and the buttons on screen, each with its label.
pub(crate) fn chat_buttons(
    app: &App,
    layout: &Layout,
) -> (Rect, Vec<(Rect, &'static str, HitAction)>) {
    let composer = layout.plan.composer;
    let send = if app.engine_active || app.thermal_prompt_queued() {
        ("Stop", HitAction::ChatStop)
    } else {
        ("Send", HitAction::ChatSend)
    };
    if app.camera_view().is_some() {
        return camera_buttons(layout);
    }
    let mut row = if app.chat_menu {
        alloc::vec![
            ("Clear", HitAction::ChatClear),
            ("Details", HitAction::ChatToggleTelemetry),
            ("Back", HitAction::ChatMenu),
        ]
    } else {
        alloc::vec![
            ("New", HitAction::ChatNew),
            ("History", HitAction::Navigate(Screen::History)),
            ("More", HitAction::ChatMenu),
        ]
    };
    if !app.chat_menu && app.camera_offered() {
        row.push(match app.picture_waiting() {
            true => ("Drop pic", HitAction::CameraDrop),
            false => ("Camera", HitAction::CameraOpen),
        });
    }
    let count = row.len() as u32;
    let toolbar = layout.plan.toolbar;
    let beside = if toolbar.h > 0 { 1 } else { count + 1 };
    // Room for the longest label, "History", and its border.
    let ideal = layout
        .min_touch
        .saturating_mul(3)
        .div_ceil(2)
        .max(layout.font_w.saturating_mul(8));
    let prompt_min = layout.font_w.saturating_mul(4).max(composer.w / 3);
    let each = (composer.w.saturating_sub(prompt_min) / beside).min(ideal);
    let prompt = Rect {
        w: composer.w - each * beside,
        ..composer
    };
    let place = |i: u32| Rect {
        x: prompt.x + prompt.w + each * i,
        w: each,
        ..composer
    };
    let mut buttons = Vec::with_capacity(MAX_BUTTONS + 1);
    if toolbar.h > 0 {
        let each = toolbar.w / count;
        for (i, (label, action)) in (0u32..).zip(row) {
            let last = i + 1 == count;
            let w = if last { toolbar.w - each * i } else { each };
            let x = toolbar.x + each * i;
            buttons.push((Rect { x, w, ..toolbar }, label, action));
        }
        buttons.push((place(0), send.0, send.1));
    } else {
        for (i, (label, action)) in (0u32..).zip(row) {
            buttons.push((place(i), label, action));
        }
        buttons.push((place(count), send.0, send.1));
    }
    (prompt, buttons)
}

/// Close and Take, at the two ends of the toolbar or, without one, of the
/// composer. The prompt box keeps the space between.
fn camera_buttons(layout: &Layout) -> (Rect, Vec<(Rect, &'static str, HitAction)>) {
    let composer = layout.plan.composer;
    let bar = match layout.plan.toolbar {
        t if t.h > 0 => t,
        _ => composer,
    };
    let each = bar.w / 3;
    let close = Rect { w: each, ..bar };
    let take = Rect {
        x: bar.x + bar.w - each,
        w: each,
        ..bar
    };
    let prompt = match layout.plan.toolbar.h > 0 {
        true => composer,
        false => Rect {
            x: composer.x + each,
            w: composer.w - each * 2,
            ..composer
        },
    };
    let buttons = alloc::vec![
        (close, "Close", HitAction::CameraClose),
        (take, "Take", HitAction::CameraTake),
    ];
    (prompt, buttons)
}

/// The camera's picture over the conversation, scaled to fit.
fn render_view(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let area = layout.plan.conversation;
    let theme = layout.theme;
    // Drawn at twice the size asked for.
    app.set_view_pixels((area.w / 2) as usize * (area.h / 2) as usize);
    canvas.fill_rect(area, theme.background);
    let Some(Some(picture)) = app.camera_view() else {
        let at = (area.x + layout.font_w, area.y + layout.font_h);
        let cols = area.w / layout.font_w.max(1);
        let text = "Starting the camera";
        return draw_text(canvas, layout, at, cols, text, theme.text, theme.background);
    };
    let (pw, ph) = (picture.width as u64, picture.height as u64);
    if pw == 0 || ph == 0 || picture.rgb.len() as u64 != pw * ph * 3 {
        return;
    }
    let w = u64::from(area.w).min(u64::from(area.h) * pw / ph);
    let h = w * ph / pw;
    let x0 = area.x + (area.w - w as u32) / 2;
    let y0 = area.y + (area.h - h as u32) / 2;
    for y in 0..h {
        let row = (y * ph / h * pw) as usize * 3;
        for x in 0..w {
            let at = row + (x * pw / w) as usize * 3;
            let p = &picture.rgb[at..at + 3];
            let rgb = u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2]);
            canvas.put_pixel(x0 + x as u32, y0 + y as u32, rgb);
        }
    }
}

/// The red square that says the camera is on, in the top right corner.
fn render_mark(canvas: &mut Canvas, layout: &Layout) {
    let side = 48.min(layout.full.w / 4);
    let mark = Rect {
        x: layout.full.x + layout.full.w - side - 8.min(side),
        y: layout.full.y + 8,
        w: side,
        h: side,
    };
    canvas.fill_rect(mark, 0x00ff_0000);
}

fn render_composer(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let rect = layout.plan.composer;
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = &layout.theme;
    canvas.fill_rect(rect, theme.background);
    canvas.fill_rect(layout.plan.toolbar, theme.background);
    let (prompt_rect, buttons) = chat_buttons(app, layout);
    render_prompt(app, canvas, layout, prompt_rect);
    canvas.rect_outline(super::inset(prompt_rect), 1, theme.border);
    app.hit(prompt_rect, HitAction::ChatFocusPrompt);
    let armed = app.confirm.armed().map(|a| a.rect);
    for (rect, label, action) in buttons {
        let mut label = label;
        let (active, enabled) = match action {
            HitAction::ChatSend => {
                let ready = app.is_model_ready()
                    && !app.chat.prompt.is_empty()
                    && app.read_only_reason().is_none();
                (ready, ready)
            }
            HitAction::ChatStop => (true, true),
            HitAction::ChatClear if armed == Some(rect) => {
                label = "Sure?";
                (true, true)
            }
            HitAction::ChatToggleTelemetry => (app.telemetry_expanded, true),
            _ => (false, true),
        };
        draw_button_clipped(canvas, layout, rect, label, active, enabled);
        if matches!(action, HitAction::ChatSend | HitAction::ChatStop) {
            app.set_send_button(rect, action);
        } else {
            app.hit(rect, action);
        }
    }
}

/// Overlays a 1px strikethrough across any transcript row whose cells are
/// marked with the struck background (rolled-back / not-sent lines).
fn render_strike_overlay(app: &App, canvas: &mut Canvas, layout: &Layout, conv: Rect) {
    let theme = layout.theme;
    let fw = layout.font_w.max(1);
    let fh = layout.font_h.max(1);
    let rows = conv.h / fh;
    let cols = conv.w / fw;
    let thickness = (fh / 16).max(1);
    for r in 0..rows {
        let mut first: Option<u32> = None;
        let mut last: Option<u32> = None;
        for c in 0..cols {
            if let Some(cell) = app.chat.grid.cell(r as usize, c as usize) {
                if cell.bg == theme.surface && cell.ch != ' ' && cell.ch != '\0' {
                    if first.is_none() {
                        first = Some(c);
                    }
                    last = Some(c);
                }
            }
        }
        if let (Some(f), Some(l)) = (first, last) {
            let rect = Rect {
                x: conv.x.saturating_add(f.saturating_mul(fw)),
                y: conv
                    .y
                    .saturating_add(r.saturating_mul(fh))
                    .saturating_add(fh / 2),
                w: l.saturating_sub(f).saturating_add(1).saturating_mul(fw),
                h: thickness,
            };
            canvas.fill_rect(rect, theme.text_dim);
        }
    }
}

/// Renders the Chat workspace.
pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let plan = layout.plan;
    render_header(app, canvas, layout);
    let live = app.camera_view().is_some();
    if live {
        render_mark(canvas, layout);
        render_view(app, canvas, layout);
    } else if plan.conversation.w > 0 && plan.conversation.h > 0 {
        let text = text_rect(plan.conversation, layout.font_w);
        render_margins(app, canvas, layout, text);
        app.chat.grid.render(canvas, text, layout.font);
        render_strike_overlay(app, canvas, layout, text);
        if app.latest_shown() {
            let rect = latest_rect(layout);
            draw_button_clipped(canvas, layout, rect, "v Latest", true, true);
            app.hit(rect, HitAction::ChatLatest);
        }
    }
    if plan.telemetry.w > 0 && plan.telemetry.h > 0 {
        system::render_telemetry_panel(app, canvas, layout, plan.telemetry);
    }
    if plan.perf_panel.w > 0 && plan.perf_panel.h > 0 {
        system::render_perf_monitor(app, canvas, layout, plan.perf_panel);
    }
    render_wait_line(app, canvas, layout);
    render_composer(app, canvas, layout);
    if plan.keyboard_shown() {
        let theme = layout.theme;
        canvas.fill_rect(plan.keyboard, theme.surface);
        render_keycaps(app.keycaps(), canvas, layout);
    }
}

/// Carries each row's background to the edges, with a bar beside the user's.
fn render_margins(app: &App, canvas: &mut Canvas, layout: &Layout, text: Rect) {
    let conv = layout.plan.conversation;
    let user = layout.theme.user_band();
    let left = text.x - conv.x;
    let right = conv.w - left - text.w;
    for row in 0..app.chat.grid.rows() {
        let y = conv.y.saturating_add(row as u32 * layout.font_h);
        let end = conv.y.saturating_add(conv.h);
        let side = Rect {
            x: conv.x,
            y,
            w: left,
            h: layout.font_h.min(end.saturating_sub(y)),
        };
        let band = app.chat.grid.row_band(row);
        canvas.fill_rect(side, band);
        let x = text.x.saturating_add(text.w);
        canvas.fill_rect(
            Rect {
                x,
                w: right,
                ..side
            },
            band,
        );
        if band == user {
            let w = (left / 2).max(1);
            canvas.fill_rect(Rect { w, ..side }, layout.theme.user_prompt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_wraps_and_wide_characters_stay_whole() {
        let cells = |text: &str, cols| prompt_cells(&text.chars().collect::<Vec<_>>(), cols);
        assert_eq!(cells("", 4), [(0, 0)]);
        assert_eq!(cells("abcd", 4)[4], (1, 0), "the cursor needs a cell");
        assert_eq!(
            cells("abc\u{4E16}", 4),
            [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2)]
        );
        assert_eq!(cells("ab", 1), [(0, 0), (1, 0), (2, 0)]);
        // "ab cd" in four columns: the second word moves down whole.
        let two = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];
        assert_eq!(cells("ab cd", 4), two);
        for text in [
            "a bc def ghij klmno",
            "\u{4E16}\u{4E16} a\u{4E16}b  c",
            "   ",
        ] {
            for cols in 1..8 {
                let cells = cells(text, cols);
                assert!(
                    cells.windows(2).all(|w| w[0] < w[1]),
                    "{text} {cols} {cells:?}"
                );
                assert!(cells.iter().all(|c| c.1 < cols), "{text} {cols}");
            }
        }
    }
}
