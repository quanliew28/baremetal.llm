//! Files sub-screen: the state of the files in memory and of the USB disk,
//! running uploads, and one page of the open folder.
//!
//! From the top: what is there and who has the disk, the disk's buttons, the
//! uploads, the folder's rows, and a bar of actions.

use super::{draw_button_clipped, draw_text, format_bytes, wrap_text, Layout};
use crate::app::{App, HitAction};
use crate::files_host::{DiskState, DiskView, DiskWish, FilesStatus};
use crate::render::{font, Canvas};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use platform_api::Rect;

/// Uploads with a row of their own; the others are counted.
const UPLOAD_ROWS: usize = 2;

/// Text lines above the buttons: title, two of message, memory, then the
/// disk's three and the web page's two.
fn text_lines(disk: bool, web: bool) -> u32 {
    4 + if disk { 3 } else { 0 } + if web { 2 } else { 1 }
}

/// Where each part of the page lies.
struct Parts {
    text: Rect,
    disk_buttons: Rect,
    uploads: Rect,
    list: Rect,
    bar: Rect,
    row_h: u32,
}

fn parts(layout: &Layout, body: Rect, status: Option<&FilesStatus>, web: bool) -> Parts {
    let fh = layout.font_h.max(1);
    let row_h = layout.min_touch.max(fh);
    let disk = status.and_then(|s| s.disk.as_ref());
    let uploads = status.map_or(0, |s| s.uploads.len());
    let mut y = body.y;
    let end = body.y + body.h;
    let mut take = |h: u32| {
        let h = h.min(end - y);
        let rect = Rect {
            x: body.x,
            y,
            w: body.w,
            h,
        };
        y += h;
        rect
    };
    let text = take(text_lines(disk.is_some(), web) * fh);
    let disk_buttons = take(match disk {
        Some(d) if !wishes(d.state).is_empty() => row_h,
        _ => 0,
    });
    let shown = uploads.min(UPLOAD_ROWS) as u32;
    let more = if uploads > UPLOAD_ROWS { fh } else { 0 };
    let uploads = take(shown * row_h + more);
    let rest = end - y;
    let bar_h = row_h.min(rest);
    let list = Rect {
        x: body.x,
        y,
        w: body.w,
        h: rest - bar_h,
    };
    let bar = Rect {
        x: body.x,
        y: end - bar_h,
        w: body.w,
        h: bar_h,
    };
    Parts {
        text,
        disk_buttons,
        uploads,
        list,
        bar,
        row_h,
    }
}

/// How many rows of a folder fit.
pub(crate) fn rows_per_page(layout: &Layout, status: &FilesStatus, web: bool) -> usize {
    let Some(body) = super::system::system_body_rect(layout) else {
        return 1;
    };
    let p = parts(layout, body, Some(status), web);
    (p.list.h / p.row_h).max(1) as usize
}

/// The part that changes while files move: the text and the uploads, not the
/// rows and their buttons.
pub(crate) fn numbers_rect(layout: &Layout, app: &App) -> Rect {
    let Some(body) = super::system::system_body_rect(layout) else {
        return layout.content_rect();
    };
    let p = parts(
        layout,
        body,
        app.files.status.as_ref(),
        app.web_line.is_some(),
    );
    Rect {
        h: p.uploads.y + p.uploads.h - body.y,
        ..body
    }
}

fn wishes(state: DiskState) -> &'static [(&'static str, DiskWish)] {
    match state {
        DiskState::Computer => &[
            ("Take back", DiskWish::Take),
            ("Force take", DiskWish::Force),
        ],
        DiskState::Phone => &[
            ("Give to computer", DiskWish::Give),
            ("Empty it", DiskWish::Reformat),
        ],
        DiskState::ReadOnly => &[
            ("Repair on computer", DiskWish::Repair),
            ("Empty it", DiskWish::Reformat),
        ],
        DiskState::Recovery => &[
            ("Read only", DiskWish::Accept),
            ("Repair", DiskWish::Repair),
            ("Empty it", DiskWish::Reformat),
        ],
        DiskState::Busy => &[],
    }
}

fn who(disk: &DiskView) -> String {
    let text = match disk.state {
        DiskState::Computer => {
            "The computer has the USB disk. Eject it there first; it then comes back by itself."
        }
        DiskState::Phone => "The phone has the USB disk.",
        DiskState::ReadOnly => "The USB disk is read-only here.",
        DiskState::Recovery => "The USB disk did not pass its check.",
        DiskState::Busy => "The USB disk is changing hands.",
    };
    match disk.why {
        Some(why) => format!("{text} Why: {why}."),
        None => String::from(text),
    }
}

/// Display width in cells.
fn cells(text: &str) -> usize {
    text.chars()
        .filter(|&c| !font::is_zero_width(c))
        .map(font::char_cells)
        .sum()
}

/// `text` in at most `max` cells, cut in the middle so that an ending such as
/// `.gguf` stays.
pub(crate) fn fit_cells(text: &str, max: usize) -> String {
    if cells(text) <= max {
        return String::from(text);
    }
    if max <= 3 {
        return "...".chars().take(max).collect();
    }
    let take = |chars: &mut dyn Iterator<Item = char>, mut room: usize| {
        let mut out = Vec::new();
        for c in chars {
            let w = if font::is_zero_width(c) {
                0
            } else {
                font::char_cells(c)
            };
            if w > room {
                break;
            }
            room -= w;
            out.push(c);
        }
        out
    };
    let tail_room = ((max - 3) / 2).min(10);
    let mut tail = take(&mut text.chars().rev(), tail_room);
    tail.reverse();
    let used: usize = cells(&tail.iter().collect::<String>());
    let mut out: String = take(&mut text.chars(), max - 3 - used)
        .into_iter()
        .collect();
    out.push_str("...");
    out.extend(tail);
    out
}

fn percent(written: u64, size: u64) -> u64 {
    if size == 0 {
        return 100;
    }
    (u128::from(written) * 100 / u128::from(size)) as u64
}

fn space_line(what: &str, total: u64, free: u64) -> String {
    format!(
        "{what}: {} used, {} free",
        format_bytes(total.saturating_sub(free)),
        format_bytes(free)
    )
}

/// Draws `texts` one below the other in `lines` rows of `rect`.
fn block(canvas: &mut Canvas, layout: &Layout, at: &mut u32, text: &str, lines: u32, colour: u32) {
    let pad = layout.font_w / 2;
    let cols = ((layout.info.width.saturating_sub(pad * 2)) / layout.font_w.max(1)).max(1);
    let mut wrapped = Vec::new();
    wrap_text(text, cols as usize, &mut wrapped);
    for (i, line) in wrapped.iter().take(lines as usize).enumerate() {
        draw_text(
            canvas,
            layout,
            (pad, *at + i as u32 * layout.font_h),
            cols,
            line,
            colour,
            layout.theme.background,
        );
    }
    *at += lines * layout.font_h;
}

fn button(
    app: &mut App,
    canvas: &mut Canvas,
    layout: &Layout,
    rect: Rect,
    label: &str,
    action: HitAction,
    enabled: bool,
) {
    let armed = enabled && app.confirm.is_armed_for(rect, app.now_ns);
    let shown = if armed { "OK?" } else { label };
    draw_button_clipped(canvas, layout, rect, shown, armed, enabled);
    if enabled {
        app.hit(rect, action);
    }
}

/// Columns of equal width across `rect`.
fn columns(rect: Rect, n: u32, gap: u32) -> impl Iterator<Item = Rect> {
    let w = rect.w.saturating_sub(gap * (n + 1)) / n.max(1);
    (0..n).map(move |i| Rect {
        x: rect.x + gap + i * (w + gap),
        y: rect.y,
        w,
        h: rect.h,
    })
}

pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout, body: Rect) {
    if body.w == 0 || body.h == 0 {
        return;
    }
    let theme = layout.theme;
    let pad = layout.font_w / 2;
    let status = app.files.status.clone();
    let web = app.web_line.clone();
    let p = parts(layout, body, status.as_ref(), web.is_some());
    let cols = (body.w.saturating_sub(pad * 2) / layout.font_w.max(1)).max(1) as usize;

    let mut y = p.text.y;
    let path = format!("FILES  /{}", app.files.path);
    block(
        canvas,
        layout,
        &mut y,
        &fit_cells(&path, cols),
        1,
        theme.accent,
    );
    let (message, colour) = match &app.files.message {
        Some((text, true)) => (text.clone(), theme.error),
        Some((text, false)) => (text.clone(), theme.accent),
        None => (
            String::from(
                "Tap a folder to open it, a file to choose it. Files are gone at power-off.",
            ),
            theme.text_dim,
        ),
    };
    block(canvas, layout, &mut y, &message, 2, colour);
    if let Some(status) = &status {
        let memory = space_line("memory", status.memory.total, status.memory.free);
        block(canvas, layout, &mut y, &memory, 1, theme.text);
        if let Some(disk) = &status.disk {
            let line = match disk.space {
                Some(space) => space_line("USB disk", space.total, space.free),
                None => String::from("USB disk: not readable here now"),
            };
            block(canvas, layout, &mut y, &line, 1, theme.text);
            block(canvas, layout, &mut y, &who(disk), 2, theme.warning);
        }
    }
    match &web {
        Some(line) => {
            block(canvas, layout, &mut y, line, 1, theme.text);
            let url = line.split_whitespace().find(|w| w.starts_with("http://"));
            let dav = format!("WebDAV: {}/dav/  password: the code", url.unwrap_or(""));
            block(canvas, layout, &mut y, &dav, 1, theme.text);
        }
        None => block(
            canvas,
            layout,
            &mut y,
            "No web page or WebDAV: boot with bmllm.net=usb.",
            1,
            theme.text_dim,
        ),
    }

    if let Some(disk) = status.as_ref().and_then(|s| s.disk.as_ref()) {
        let all = wishes(disk.state);
        for (&(label, wish), rect) in all
            .iter()
            .zip(columns(p.disk_buttons, all.len() as u32, pad))
        {
            button(
                app,
                canvas,
                layout,
                rect,
                label,
                HitAction::FilesDisk(wish),
                true,
            );
        }
    }

    if let Some(status) = &status {
        let cancel_w = (layout.font_w * 10).min(p.uploads.w / 2);
        for (i, upload) in status.uploads.iter().take(UPLOAD_ROWS).enumerate() {
            let y = p.uploads.y + i as u32 * p.row_h;
            if y + p.row_h > p.uploads.y + p.uploads.h {
                break;
            }
            let progress = match upload.size {
                Some(size) => format!(
                    "{}% {} of {}",
                    percent(upload.written, size),
                    format_bytes(upload.written),
                    format_bytes(size)
                ),
                None => format!("{} so far", format_bytes(upload.written)),
            };
            let cols =
                (p.uploads.w.saturating_sub(cancel_w + pad * 3) / layout.font_w.max(1)) as usize;
            let ty = y + p.row_h.saturating_sub(layout.font_h * 2) / 2;
            let lines = [
                (
                    fit_cells(&format!("upload: {}", upload.path), cols),
                    theme.accent,
                ),
                (progress, theme.text),
            ];
            for (n, (line, colour)) in lines.iter().enumerate() {
                let at = (p.uploads.x + pad, ty + n as u32 * layout.font_h);
                draw_text(
                    canvas,
                    layout,
                    at,
                    cols as u32,
                    line,
                    *colour,
                    theme.background,
                );
            }
            let rect = Rect {
                x: p.uploads.x + p.uploads.w - cancel_w - pad,
                y,
                w: cancel_w,
                h: p.row_h,
            };
            button(
                app,
                canvas,
                layout,
                rect,
                "Cancel",
                HitAction::FilesCancel(upload.id),
                true,
            );
        }
        if status.uploads.len() > UPLOAD_ROWS {
            let line = format!("and {} more uploads", status.uploads.len() - UPLOAD_ROWS);
            let at = (
                p.uploads.x + pad,
                p.uploads.y + UPLOAD_ROWS as u32 * p.row_h,
            );
            draw_text(
                canvas,
                layout,
                at,
                cols as u32,
                &line,
                theme.text_dim,
                theme.background,
            );
        }
    }

    let fitting = (p.list.h / p.row_h) as usize;
    let rows = app.files.rows.clone();
    if rows.is_empty() && status.is_some() && p.list.h >= layout.font_h {
        let at = (p.list.x + pad, p.list.y + pad);
        draw_text(
            canvas,
            layout,
            at,
            cols as u32,
            "This folder is empty.",
            theme.text_dim,
            theme.background,
        );
    }
    for (i, row) in rows.iter().take(fitting).enumerate() {
        let rect = Rect {
            x: p.list.x,
            y: p.list.y + i as u32 * p.row_h,
            w: p.list.w,
            h: p.row_h,
        };
        let chosen = app.files.selected.as_deref() == Some(row.name.as_str());
        let bg = if chosen {
            theme.pressed
        } else {
            theme.background
        };
        canvas.fill_rect(rect, bg);
        canvas.fill_rect(
            Rect {
                y: rect.y + rect.h - 1,
                h: 1,
                ..rect
            },
            theme.border,
        );
        let mut right = if row.directory {
            String::from("folder")
        } else {
            format_bytes(row.size)
        };
        if row.busy {
            right = format!("in use  {right}");
        }
        let right_cols = cells(&right);
        let name = if row.directory {
            format!("{}/", row.name)
        } else {
            row.name.clone()
        };
        let room = cols.saturating_sub(right_cols + 2);
        let ty = rect.y + rect.h.saturating_sub(layout.font_h) / 2;
        let colour = if row.directory {
            theme.accent
        } else {
            theme.text
        };
        draw_text(
            canvas,
            layout,
            (rect.x + pad, ty),
            room as u32,
            &fit_cells(&name, room),
            colour,
            bg,
        );
        let x = rect.x + rect.w - pad - right_cols as u32 * layout.font_w;
        draw_text(
            canvas,
            layout,
            (x, ty),
            right_cols as u32,
            &right,
            theme.text_dim,
            bg,
        );
        app.hit(rect, HitAction::FilesRow(i));
    }

    let doomed = app.files.doomed();
    let delete = match (&doomed, app.files.selected.is_some()) {
        (Some((_, true)), false) => "Delete folder",
        (Some((_, true)), true) => "Delete all",
        _ => "Delete",
    };
    let bar = [
        ("Up", HitAction::FilesUp, !app.files.path.is_empty()),
        ("Prev", HitAction::FilesPrev, !app.files.cursors.is_empty()),
        ("Next", HitAction::FilesNext, app.files.more),
        ("Load", HitAction::FilesLoad, app.files.loadable().is_some()),
        (delete, HitAction::FilesDelete, doomed.is_some()),
    ];
    for ((label, action, enabled), rect) in bar.into_iter().zip(columns(p.bar, 5, pad)) {
        button(app, canvas, layout, rect, label, action, enabled);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_and_wide_names_keep_their_ending_and_fit() {
        for name in [
            "a-very-long-model-name-that-goes-on-and-on-and-on-q4_0.gguf",
            "模型模型模型模型模型模型模型模型模型模型模型模型.gguf",
            "e\u{301}e\u{301}e\u{301}e\u{301}e\u{301}e\u{301}e\u{301}e\u{301}.gguf",
        ] {
            for max in 0..40 {
                let cut = fit_cells(name, max);
                assert!(cells(&cut) <= max, "{max} {cut}");
                if max >= 14 {
                    assert!(cut.ends_with(".gguf"), "{max} {cut}");
                }
            }
        }
        assert_eq!(fit_cells("short.txt", 20), "short.txt");
    }
}
