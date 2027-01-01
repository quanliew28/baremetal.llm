//! Screen layouts and rendering shared by the Phase 14 TUI.
//! OWNER: Agent A (Wave 2 integration).

pub mod benchmark;
pub mod chat;
pub mod config;
pub mod context;
pub mod files;
pub mod history;
pub mod keyboard;
pub mod models;
pub mod storage;
pub mod system;
pub mod wifi;

use crate::app::{App, FontChoice, HitAction, Screen};
use crate::input::min_touch_target_px;
use crate::layout::{compute_layout, LayoutPlan, LayoutRequest, NavTab};
use crate::render::{font, Canvas, Theme, ThemeId};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use platform_api::{FramebufferInfo, Rect};

/// Options that influence responsive layout beyond framebuffer geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LayoutOptions {
    pub telemetry_expanded: bool,
    pub split_pane: bool,
    pub keyboard_visible: bool,
    pub physical_keyboard: bool,
    /// Text lines of the prompt box; 0 is one.
    pub composer_rows: u32,
    pub min_touch_target_px: Option<u32>,
    pub dpi: Option<u32>,
}

/// Pixel geometry, font and theme for the current framebuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub info: FramebufferInfo,
    pub font: crate::render::BitmapFont,
    pub theme: Theme,
    pub plan: LayoutPlan,
    pub full: Rect,
    /// Top status strip (same as `plan.status`; kept for callers that only
    /// need geometry).
    pub status: Rect,
    pub cols: u32,
    pub rows: u32,
    pub font_w: u32,
    pub font_h: u32,
    /// Platform minimum touch target used for row/button sizing.
    pub min_touch: u32,
}

impl Layout {
    pub fn new(info: FramebufferInfo, choice: FontChoice) -> Self {
        Self::with_theme(info, choice, Theme::get(ThemeId::PhosphorGreen))
    }

    pub fn with_theme(info: FramebufferInfo, choice: FontChoice, theme: Theme) -> Self {
        Self::build(info, choice, theme, &LayoutOptions::default())
    }

    pub fn build(
        info: FramebufferInfo,
        choice: FontChoice,
        theme: Theme,
        opts: &LayoutOptions,
    ) -> Self {
        let font = match choice {
            FontChoice::Small => crate::render::BitmapFont::Spleen8x16,
            FontChoice::Large => crate::render::BitmapFont::Spleen16x32,
            FontChoice::Auto => {
                if info.width >= 16 * 40 && info.height >= 32 * 12 {
                    crate::render::BitmapFont::Spleen16x32
                } else {
                    crate::render::BitmapFont::Spleen8x16
                }
            }
        };
        let font_w = font.width();
        let font_h = font.height();
        let cols = (info.width / font_w).max(1);
        let rows = (info.height / font_h).max(1);
        let min_touch = opts
            .min_touch_target_px
            .unwrap_or_else(|| min_touch_target_px(info.width, info.height, opts.dpi));
        let req = LayoutRequest {
            width: info.width,
            height: info.height,
            cell_w: font_w,
            cell_h: font_h,
            min_touch_target_px: min_touch,
            telemetry_expanded: opts.telemetry_expanded,
            split_pane: opts.split_pane,
            keyboard_visible: opts.keyboard_visible,
            composer_rows: opts.composer_rows.max(1),
            physical_keyboard: opts.physical_keyboard,
        };
        let plan = compute_layout(&req);
        let full = Rect {
            x: 0,
            y: 0,
            w: info.width,
            h: info.height,
        };
        Self {
            info,
            font,
            theme,
            plan,
            full,
            status: plan.status,
            cols,
            rows,
            font_w,
            font_h,
            min_touch,
        }
    }

    /// Full-width content region between the status strip and bottom nav
    /// (used by System, Benchmark and Config screens).
    pub fn content_rect(&self) -> Rect {
        let top = self.plan.status.y.saturating_add(self.plan.status.h);
        let bottom = self.plan.nav.y;
        Rect {
            x: 0,
            y: top,
            w: self.info.width,
            h: bottom.saturating_sub(top),
        }
    }

    /// Number of text rows in the content region.
    pub fn content_rows(&self) -> u32 {
        self.content_rect().h / self.font_h.max(1)
    }

    /// Pixel height for one touch-friendly list row.
    pub fn row_height(&self) -> u32 {
        self.font_h.max(self.min_touch).max(1)
    }

    pub fn row_rect(&self, row: u32) -> Rect {
        let y = self
            .plan
            .status
            .y
            .saturating_add(self.plan.status.h)
            .saturating_add(row.saturating_mul(self.font_h));
        Rect {
            x: 0,
            y,
            w: self.info.width,
            h: self.font_h,
        }
    }
}

/// Draws `text` at pixel position `(x, y)` clipped to `max_cols` cells.
pub fn draw_text(
    canvas: &mut Canvas,
    layout: &Layout,
    origin: (u32, u32),
    max_cols: u32,
    text: &str,
    fg: u32,
    bg: u32,
) {
    let mut cx = origin.0;
    let y = origin.1;
    let mut used = 0u32;
    for ch in text.chars() {
        if used >= max_cols {
            break;
        }
        if font::is_zero_width(ch) {
            continue;
        }
        let cells = font::char_cells(ch) as u32;
        if used.saturating_add(cells) > max_cols {
            break;
        }
        canvas.blit_glyph(layout.font, cx, y, ch, fg, bg);
        cx = cx.saturating_add(layout.font_w.saturating_mul(cells));
        used += cells;
    }
}

/// Draws one line clipped to `rect`, filling the row background first.
pub fn draw_text_line(
    canvas: &mut Canvas,
    layout: &Layout,
    rect: Rect,
    text: &str,
    fg: u32,
    bg: u32,
) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    canvas.fill_rect(rect, bg);
    let y = rect
        .y
        .saturating_add(rect.h.saturating_sub(layout.font_h) / 2);
    let max_cols = (rect.w / layout.font_w.max(1)).max(1);
    draw_text(canvas, layout, (rect.x, y), max_cols, text, fg, bg);
}

/// Draws a single text row at `row`, filling the full row width first.
pub fn draw_row(canvas: &mut Canvas, layout: &Layout, row: u32, text: &str, fg: u32, bg: u32) {
    let rect = layout.row_rect(row);
    draw_text_line(canvas, layout, rect, text, fg, bg);
}

/// `rect` with the gap that keeps neighbouring buttons apart. Taps count on
/// the whole of `rect`.
pub(crate) fn inset(rect: Rect) -> Rect {
    let gap = (rect.w.min(rect.h) / 24).min(4);
    Rect {
        x: rect.x + gap,
        y: rect.y + gap,
        w: rect.w - 2 * gap,
        h: rect.h - 2 * gap,
    }
}

/// Draws a thin-bordered button using the layout's active theme.
pub fn draw_button_clipped(
    canvas: &mut Canvas,
    layout: &Layout,
    rect: Rect,
    label: &str,
    active: bool,
    enabled: bool,
) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = &layout.theme;
    let state = if !enabled {
        crate::widgets::ButtonState::Disabled
    } else if active {
        crate::widgets::ButtonState::Pressed
    } else {
        crate::widgets::ButtonState::Normal
    };
    // Clamp the label to the button's available columns with an ellipsis.
    let max_cols = (rect.w / layout.font_w.max(1)).max(1) as usize;
    let clipped = ellipsize(label, max_cols);
    let face = inset(rect);
    crate::widgets::button(canvas, face, layout.font, theme, &clipped, state);
}

/// One labelled field for [`fit_fields`].
#[derive(Clone, Copy, Debug)]
pub struct Field<'a> {
    pub label: &'a str,
    pub value: &'a str,
}

pub fn ellipsize(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return String::from(text);
    }
    if max_chars <= 3 {
        let mut out = String::new();
        for _ in 0..max_chars {
            out.push('.');
        }
        return out;
    }
    let mut out: String = text.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

/// Joins labelled fields with `"  "` separators into at most `max_cols`
/// cells. When fields do not fit, the longest are shortened with `"..."`.
pub fn fit_fields(fields: &[Field<'_>], max_cols: usize) -> String {
    if fields.is_empty() || max_cols == 0 {
        return String::new();
    }
    let units: Vec<String> = fields
        .iter()
        .map(|f| {
            if f.label.is_empty() {
                String::from(f.value)
            } else if f.value.is_empty() {
                String::from(f.label)
            } else {
                format!("{} {}", f.label, f.value)
            }
        })
        .collect();
    let full_caps: Vec<usize> = units.iter().map(|u| u.chars().count().max(1)).collect();
    let unit_total: usize = full_caps.iter().sum();
    let n = fields.len();
    let join = |caps: &[usize], sep: &str| -> String {
        let mut out = String::new();
        for (i, (unit, &cap)) in units.iter().zip(caps.iter()).enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            out.push_str(&ellipsize(unit, cap));
        }
        out
    };
    let sep_wide = n.saturating_sub(1).saturating_mul(2);
    if unit_total.saturating_add(sep_wide) <= max_cols {
        return join(&full_caps, "  ");
    }
    let sep_narrow = n.saturating_sub(1);
    let mut caps = full_caps;
    let mut total = unit_total.saturating_add(sep_narrow);
    if total <= max_cols {
        return join(&caps, " ");
    }
    while total > max_cols {
        let mut best: Option<usize> = None;
        for i in 0..caps.len() {
            if caps[i] <= 1 {
                continue;
            }
            match best {
                Some(b) if caps[b] >= caps[i] => {}
                _ => best = Some(i),
            }
        }
        let Some(i) = best else {
            break;
        };
        caps[i] -= 1;
        total -= 1;
    }
    join(&caps, " ")
}

/// Formats a byte count using binary units with one decimal place.
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB * KIB {
        format!("{:.1}GiB", b / (KIB * KIB * KIB))
    } else if b >= KIB * KIB {
        format!("{:.1}MiB", b / (KIB * KIB))
    } else if b >= KIB {
        format!("{:.1}KiB", b / KIB)
    } else {
        format!("{}B", bytes)
    }
}

/// Formats optional bytes as a human-readable value or `N/A`.
pub fn format_opt_bytes(bytes: Option<u64>) -> String {
    match bytes {
        Some(b) => format_bytes(b),
        None => String::from("N/A"),
    }
}

/// Formats optional millicelsius as `42.3C` or `N/A`.
pub fn format_temp(mc: Option<i32>) -> String {
    match mc {
        Some(v) => format!("{:.1}C", v as f64 / 1000.0),
        None => String::from("N/A"),
    }
}

/// The temperature and, if it is known, the battery: `42.3C  81%+`, the plus
/// while it charges.
pub(crate) fn condition(app: &App) -> String {
    let mut text = format_temp(app.temp_mc);
    if let Some((percent, charging)) = app.battery {
        text += &format!("  {percent}%{}", if charging { "+" } else { "" });
    }
    text
}

/// Formats optional millidegrees (already in milli-C) identically to
/// [`format_temp`].
pub fn format_temp_millideg(mc: Option<i32>) -> String {
    format_temp(mc)
}

/// Formats the platform monotonic clock as elapsed `HH:MM:SS`.
pub fn format_clock(now_ns: u64) -> String {
    let secs = now_ns / 1_000_000_000;
    let h = (secs / 3600) % 100;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{:02}:{:02}:{:02}", h, m, s)
}

/// Formats optional token rate as `12.3t/s` or `N/A`.
pub fn format_rate(rate: Option<f32>) -> String {
    match rate {
        Some(v) if v.is_finite() && v >= 0.0 => format!("{:.1}t/s", v),
        _ => String::from("N/A"),
    }
}

/// Formats optional milliseconds as `12.3ms` or `N/A`.
pub fn format_ms(ms: Option<f32>) -> String {
    match ms {
        Some(v) if v.is_finite() && v > 0.0 => format!("{:.2}ms", v),
        _ => String::from("N/A"),
    }
}

/// Formats optional time-to-first-token in milliseconds.
pub fn format_ttft(ttft_ms: Option<f32>) -> String {
    match ttft_ms {
        Some(v) if v <= 0.0 || !v.is_finite() => String::from("N/A"),
        Some(v) if v < 0.1 => format!("{:.2}ms", v),
        Some(v) => format!("{:.0}ms", v),
        None => String::from("N/A"),
    }
}

/// Word-aware wrapping helper backed by Agent B's `render::wrap`.
pub fn wrap_text(text: &str, width: usize, out: &mut Vec<String>) {
    let width = width.max(1);
    if text.is_empty() {
        out.push(String::new());
        return;
    }
    for line in text.split('\n') {
        crate::render::wrap::wrap_line(line, width, |seg| out.push(String::from(seg)));
    }
}

/// Draws wrapped text lines starting at `scroll`, returns clamped scroll.
pub fn draw_text_block(
    canvas: &mut Canvas,
    layout: &Layout,
    rect: Rect,
    lines: &[String],
    scroll: usize,
    fg: u32,
    bg: u32,
) -> usize {
    let width = (rect.w / layout.font_w.max(1)).max(1) as usize;
    let max_rows = (rect.h / layout.font_h.max(1)) as usize;
    let mut wrapped = Vec::new();
    for line in lines {
        wrap_text(line, width, &mut wrapped);
    }
    let max_scroll = wrapped.len().saturating_sub(max_rows);
    let scroll = scroll.min(max_scroll);
    for (i, line) in wrapped.iter().skip(scroll).take(max_rows).enumerate() {
        let y = rect
            .y
            .saturating_add((i as u32).saturating_mul(layout.font_h));
        draw_text(canvas, layout, (rect.x, y), width as u32, line, fg, bg);
    }
    scroll
}

fn render_status(app: &App, canvas: &mut Canvas, layout: &Layout) {
    let theme = &layout.theme;
    let rect = layout.plan.status;
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    canvas.fill_rect(rect, theme.background);
    if rect.h > 1 {
        canvas.fill_rect(
            Rect {
                x: rect.x,
                y: rect.y + rect.h - 1,
                w: rect.w,
                h: 1,
            },
            theme.border,
        );
    }
    let tokens = app.metrics.decode_tok_s.or(app.metrics.prefill_tok_s);
    let tok = match tokens {
        Some(v) if v.is_finite() => format!("{:.1}", v),
        _ => String::from("N/A"),
    };
    let mem = format_opt_bytes(
        app.memory
            .engine_current_bytes
            .or(app.stats.engine_memory_bytes),
    );
    let temp = condition(app);
    let clock = format_clock(app.now_ns);
    let device = app.cfg.platform.device;
    let backend = app.backend_name();
    let tok_rate = format!("{}t/s", tok);
    let marker_cells = if app.cfg.synthetic_fixture {
        ("SYNTHETIC FIXTURE".chars().count() as u32)
            .saturating_add(2)
            .saturating_mul(layout.font_w)
    } else {
        0
    };
    let marker_cells = marker_cells.saturating_add(radio_mark_width(app, layout));
    let cols = (rect.w.saturating_sub(marker_cells) / layout.font_w.max(1)) as usize;
    let notice = app.thermal_notice();
    let mut fields = Vec::new();
    fields.extend([
        Field {
            label: "",
            value: device,
        },
        Field {
            label: "",
            value: backend,
        },
        Field {
            label: "tok/s",
            value: &tok,
        },
        Field {
            label: "mem",
            value: &mem,
        },
        Field {
            label: "temp",
            value: &temp,
        },
        Field {
            label: "",
            value: &clock,
        },
    ]);
    let mut compact_fields = Vec::new();
    compact_fields.extend([
        Field {
            label: "",
            value: device,
        },
        Field {
            label: "",
            value: backend,
        },
        Field {
            label: "",
            value: &tok_rate,
        },
        Field {
            label: "M",
            value: &mem,
        },
        Field {
            label: "T",
            value: &temp,
        },
        Field {
            label: "",
            value: &clock,
        },
    ]);
    if let Some(notice) = notice.as_deref() {
        fields.push(Field {
            label: "pace",
            value: notice,
        });
        compact_fields.push(Field {
            label: "P",
            value: notice,
        });
    }
    let joined = |fields: &[Field<'_>]| -> (String, usize) {
        let mut out = String::new();
        for (i, f) in fields.iter().enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            if !f.label.is_empty() {
                out.push_str(f.label);
                out.push(' ');
            }
            out.push_str(f.value);
        }
        let len = out.chars().count();
        (out, len)
    };
    let (full, full_len) = joined(&fields);
    let line = if full_len <= cols {
        full
    } else {
        let (compact, compact_len) = joined(&compact_fields);
        if compact_len <= cols {
            compact
        } else {
            fit_fields(&compact_fields, cols)
        }
    };
    let fg = if notice.is_some() {
        theme.warning
    } else {
        theme.text_dim
    };
    draw_text(
        canvas,
        layout,
        (rect.x, rect.y),
        cols.max(1) as u32,
        &line,
        fg,
        theme.background,
    );
}

fn render_nav(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let theme = &layout.theme;
    let plan = &layout.plan;
    if plan.nav.w == 0 || plan.nav.h == 0 {
        return;
    }
    canvas.fill_rect(plan.nav, theme.surface);
    if plan.nav.h > 1 {
        canvas.fill_rect(
            Rect {
                x: plan.nav.x,
                y: plan.nav.y,
                w: plan.nav.w,
                h: 1,
            },
            theme.border,
        );
    }
    let labels = [
        (NavTab::Chat, Screen::Chat),
        (NavTab::Benchmark, Screen::Benchmark),
        (NavTab::System, Screen::System),
        (NavTab::Config, Screen::Config),
    ];
    for (tab, screen) in labels {
        let rect = plan.nav_item(tab);
        if rect.w == 0 || rect.h == 0 {
            continue;
        }
        let active =
            app.screen == screen || (screen == Screen::Chat && app.screen == Screen::History);
        let bg = if active { theme.pressed } else { theme.surface };
        let fg = if active { theme.accent } else { theme.text_dim };
        canvas.fill_rect(rect, bg);
        if active && rect.h > 2 {
            canvas.fill_rect(
                Rect {
                    x: rect.x,
                    y: rect.y,
                    w: rect.w,
                    h: 2,
                },
                theme.accent,
            );
        }
        if rect.w > 1 {
            canvas.fill_rect(
                Rect {
                    x: rect.x,
                    y: rect.y,
                    w: 1,
                    h: rect.h,
                },
                theme.border,
            );
        }
        let label = tab.label();
        let text_w = (label.chars().count() as u32).saturating_mul(layout.font_w);
        let x = rect.x.saturating_add(rect.w.saturating_sub(text_w) / 2);
        let y = rect
            .y
            .saturating_add(rect.h.saturating_sub(layout.font_h) / 2);
        let max_cols = (rect.w / layout.font_w.max(1)).max(1);
        draw_text(canvas, layout, (x, y), max_cols, label, fg, bg);
        app.hit(rect, HitAction::Navigate(screen));
    }
}

/// Renders the active screen, status bar and persistent bottom navigation.
pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    match app.screen {
        Screen::Chat => chat::render(app, canvas, layout),
        Screen::Benchmark => benchmark::render(app, canvas, layout),
        Screen::System => system::render(app, canvas, layout),
        Screen::Config => config::render(app, canvas, layout),
        Screen::History => history::render(app, canvas, layout),
    }
    // The chat has its own header there.
    if app.screen != Screen::Chat {
        render_status(app, canvas, layout);
    }
    render_nav(app, canvas, layout);
    render_radio_mark(app, canvas, layout);
    if app.cfg.synthetic_fixture {
        let marker = "SYNTHETIC FIXTURE";
        let w = ((marker.chars().count() as u32).saturating_mul(layout.font_w))
            .saturating_add(layout.font_w);
        let rect = Rect {
            x: layout.info.width.saturating_sub(w),
            y: 0,
            w: w.min(layout.info.width),
            h: layout.plan.status.h.min(layout.info.height),
        };
        canvas.fill_rect(rect, layout.theme.surface);
        canvas.rect_outline(rect, 1, layout.theme.warning);
        let max_cols = (rect.w / layout.font_w.max(1)).max(1);
        draw_text(
            canvas,
            layout,
            (rect.x.saturating_add(layout.font_w / 2), rect.y),
            max_cols,
            marker,
            layout.theme.warning,
            layout.theme.surface,
        );
    }
}

const RADIO_MARK: &str = "WIFI";

/// Room the mark takes at the right of the top line: none while the radio is off.
pub(crate) fn radio_mark_width(app: &App, layout: &Layout) -> u32 {
    match app.wifi.on() {
        true => (RADIO_MARK.len() as u32 + 1).saturating_mul(layout.font_w),
        false => 0,
    }
}

/// Shown on every screen while the radio is on.
fn render_radio_mark(app: &App, canvas: &mut Canvas, layout: &Layout) {
    let w = radio_mark_width(app, layout).min(layout.info.width);
    if w == 0 {
        return;
    }
    let theme = &layout.theme;
    // Left of the test picture's own marker.
    let taken = match app.cfg.synthetic_fixture {
        true => 18 * layout.font_w,
        false => 0,
    };
    let rect = Rect {
        x: layout.info.width.saturating_sub(w.saturating_add(taken)),
        y: layout.plan.status.y,
        w,
        h: layout.font_h.min(layout.info.height),
    };
    canvas.fill_rect(rect, theme.accent);
    let at = (rect.x.saturating_add(layout.font_w / 2), rect.y);
    let cols = RADIO_MARK.len() as u32;
    draw_text(
        canvas,
        layout,
        at,
        cols,
        RADIO_MARK,
        theme.background,
        theme.accent,
    );
}

/// Checks whether a point is inside a rectangle.
pub fn contains(r: Rect, x: u32, y: u32) -> bool {
    let Some(x2) = r.x.checked_add(r.w) else {
        return false;
    };
    let Some(y2) = r.y.checked_add(r.h) else {
        return false;
    };
    x >= r.x && x < x2 && y >= r.y && y < y2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_fields_truncates_longest_values_with_ellipsis() {
        let fields = [
            Field {
                label: "model",
                value: "stories15M-q4_0.gguf",
            },
            Field {
                label: "quant",
                value: "Q4_0",
            },
            Field {
                label: "backend",
                value: "aarch64-neon-dotprod",
            },
        ];
        let out = fit_fields(&fields, 64);
        assert!(out.chars().count() <= 64);
        assert!(out.contains("..."));
        assert!(out.contains("model "));
        assert!(out.contains("quant Q4_0"));
        assert!(out.contains("backend "));
        let short = fit_fields(
            &[
                Field {
                    label: "quant",
                    value: "Q4_0",
                },
                Field {
                    label: "ctx",
                    value: "12/128",
                },
            ],
            64,
        );
        assert_eq!(short, "quant Q4_0  ctx 12/128");
        assert!(!short.contains("..."));
    }

    #[test]
    fn format_ttft_does_not_round_small_values_to_zero_ms() {
        assert_eq!(format_ttft(None), "N/A");
        assert_eq!(format_ttft(Some(0.0)), "N/A");
        assert_eq!(format_ttft(Some(0.04)), "0.04ms");
        assert_eq!(format_ttft(Some(42.0)), "42ms");
        assert_eq!(format_rate(None), "N/A");
        assert_eq!(format_temp(None), "N/A");
    }
}
