//! Config screen: engine settings (through Engine::reconfigure), UI-only
//! settings and benchmark defaults.
//! OWNER: Agent A (Wave 2 integration).

use super::{draw_button_clipped, draw_text, fit_fields, Field, Layout};
use crate::app::{App, HitAction, Setting};
use crate::render::Canvas;
use alloc::format;
use alloc::string::String;
use platform_api::Rect;

pub(crate) const ROWS: [Setting; 18] = [
    Setting::Temperature,
    Setting::TopK,
    Setting::TopP,
    Setting::Seed,
    Setting::ContextLen,
    Setting::MaxNewTokens,
    Setting::Workers,
    Setting::Backend,
    Setting::Theme,
    Setting::Font,
    Setting::TelemetryRefresh,
    Setting::PacingInterval,
    Setting::KeyboardLargeTargets,
    Setting::SplitPane,
    Setting::Thinking,
    Setting::ThinkingHistory,
    Setting::PowerProfile,
    Setting::ScreenBlank,
];

pub(crate) fn row_setting(index: usize) -> Option<Setting> {
    ROWS.get(index).copied()
}

fn row_label(index: usize) -> (&'static str, &'static str) {
    match index {
        0 => ("SAMPLING", "temperature"),
        1 => ("", "top-k"),
        2 => ("", "top-p"),
        3 => ("", "seed"),
        4 => ("ENGINE", "context length"),
        5 => ("", "max new tokens"),
        6 => ("", "workers"),
        7 => ("", "backend"),
        8 => ("DISPLAY", "theme"),
        9 => ("", "font"),
        10 => ("", "telemetry refresh"),
        11 => ("THERMAL", "pacing interval"),
        12 => ("INPUT", "large keyboard targets"),
        13 => ("", "split pane (landscape)"),
        14 => ("CHAT", "thinking (reasoning)"),
        15 => ("", "thinking history"),
        16 => ("POWER", "profile"),
        17 => ("", "screen blank"),
        _ => ("", ""),
    }
}

fn value_text(app: &App, setting: Setting) -> String {
    let s = &app.settings;
    match setting {
        Setting::Temperature => format!("{:.2}", s.temperature),
        Setting::TopK => format!("{}", s.top_k),
        Setting::TopP => format!("{:.2}", s.top_p),
        Setting::Seed => format!("{}", s.seed),
        Setting::ContextLen => format!("{}", s.context_len),
        Setting::MaxNewTokens => format!("{}", s.max_new_tokens),
        Setting::Workers => format!("{}", s.workers),
        Setting::Backend => app.backend_for_index(s.backend),
        Setting::Theme => String::from(s.theme.name()),
        Setting::Font => String::from(s.font.as_str()),
        Setting::TelemetryRefresh => format!("{} ms", s.telemetry_refresh_ms),
        Setting::PacingInterval => {
            if s.pacing_interval_s == 0 {
                String::from("off")
            } else if app.cfg.thermal.is_some() && app.temp_mc.is_some() {
                format!("{} s thermal", s.pacing_interval_s)
            } else {
                format!("{} s pacing", s.pacing_interval_s)
            }
        }
        Setting::PowerProfile => String::from(app.power_profile().map_or("custom", |p| p.name())),
        Setting::ScreenBlank => match s.screen_minutes {
            0 => String::from("off"),
            m => format!("dim {m} min, black {} min", m * 2),
        },
        Setting::KeyboardLargeTargets => yes_no(s.keyboard_large_targets),
        Setting::SplitPane => yes_no(s.split_pane),
        Setting::Thinking => {
            if app.model_supports_thinking() {
                yes_no(s.thinking)
            } else {
                String::from("n/a for this model")
            }
        }
        Setting::ThinkingHistory => {
            if app.model_supports_thinking() {
                String::from(if s.template_history {
                    "template (replay)"
                } else {
                    "generated"
                })
            } else {
                String::from("n/a for this model")
            }
        }
        _ => String::new(),
    }
}

fn yes_no(v: bool) -> String {
    String::from(if v { "yes" } else { "no" })
}

/// Renders the Config screen.
pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let theme = layout.theme;
    let content = layout.content_rect();
    if content.w == 0 || content.h == 0 {
        return;
    }
    canvas.fill_rect(content, theme.background);
    let x = layout.font_w / 2;
    let max_cols = (content.w.saturating_sub(layout.font_w) / layout.font_w.max(1)).max(1);
    let row_h = layout.row_height();
    let fh = layout.font_h;

    // Header block: title + wrapped active/pending/status lines.
    let mut y = content.y;
    draw_text(
        canvas,
        layout,
        (x, y),
        max_cols,
        "CONFIG",
        theme.accent,
        theme.background,
    );
    y = y.saturating_add(fh);
    let active_text = match app.active_config {
        Some(c) => format!(
            "active: ctx {} max {} workers {} backend {} temp {:.2} top_k {} top_p {:.2} seed {}",
            c.context_len,
            c.max_new_tokens,
            c.workers,
            app.backend_for_index(c.backend),
            c.sampler.temperature,
            c.sampler.top_k,
            c.sampler.top_p,
            c.sampler.seed
        ),
        None => String::from("active: N/A (engine config not exposed)"),
    };
    let desired = app.pending_config();
    let differs = app
        .active_config
        .map(|a| {
            a.context_len != desired.context_len
                || a.max_new_tokens != desired.max_new_tokens
                || a.workers != desired.workers
                || a.backend != desired.backend
                || a.sampler != desired.sampler
        })
        .unwrap_or(true);
    let pending_text = if differs {
        format!("pending: {}", app.desired_setting_label())
    } else {
        String::from("pending: matches active")
    };
    let (status_text, status_fg) = match &app.reconfig_status {
        Some(st) => {
            let fg = if st.error {
                theme.error
            } else if st.pending {
                theme.warning
            } else {
                theme.text_dim
            };
            (st.message.clone(), fg)
        }
        None => (
            String::from("reconfigure applies; rejected changes keep active"),
            theme.text_dim,
        ),
    };
    for line in alloc::vec![
        (active_text, theme.text),
        (
            pending_text,
            if differs {
                theme.warning
            } else {
                theme.text_dim
            }
        ),
        (status_text, status_fg),
        (
            String::from("a profile sets workers, screen blank and telemetry refresh; clocks and guards stay as booted"),
            theme.text_dim
        ),
    ] {
        let mut wrapped = alloc::vec::Vec::new();
        super::wrap_text(&line.0, max_cols as usize, &mut wrapped);
        for w in wrapped {
            draw_text(
                canvas,
                layout,
                (x, y),
                max_cols,
                &w,
                line.1,
                theme.background,
            );
            y = y.saturating_add(fh);
        }
    }
    let list_top = y.saturating_add(fh / 2);
    let mut list_bottom = content.y.saturating_add(content.h);
    let controls = [
        (
            app.cfg.allow_poweroff,
            HitAction::PowerOff,
            "Power off (untried on this phone)",
            "Tap again to power off",
        ),
        (
            app.cfg.allow_reboot,
            HitAction::Reboot,
            "Reboot",
            "Tap again to reboot",
        ),
    ];
    for (shown, action, label, again) in controls {
        if !shown || list_bottom.saturating_sub(list_top) < row_h.saturating_mul(2) {
            continue;
        }
        list_bottom -= row_h;
        let rect = Rect {
            x: content.x,
            y: list_bottom,
            w: content.w,
            h: row_h,
        };
        let armed = app.confirm.is_armed_for(rect, app.now_ns);
        draw_button_clipped(
            canvas,
            layout,
            rect,
            if armed { again } else { label },
            armed,
            true,
        );
        app.hit(rect, action);
    }
    let body_h = list_bottom.saturating_sub(list_top);
    let row_h = row_h.max(1);
    let visible = (body_h / row_h).max(1) as usize;
    let selected = app.config_selected.min(ROWS.len() - 1);
    let mut start = app.config_top;
    if app.config_follow {
        start = start.clamp((selected + 1).saturating_sub(visible), selected);
    }
    start = start.min(ROWS.len().saturating_sub(visible));
    app.config_top = start;
    let control_w = layout.min_touch.max(layout.font_w.saturating_mul(2));
    let dec_w = control_w.min(content.w / 4).max(1);
    let min_label_w = layout.font_w.saturating_mul(8).min(content.w / 3);
    let max_value_w = content
        .w
        .saturating_sub(dec_w.saturating_mul(2))
        .saturating_sub(min_label_w);
    let value_col_w = ROWS
        .iter()
        .map(|setting| {
            (value_text(app, *setting).chars().count() as u32)
                .saturating_mul(layout.font_w)
                .saturating_add(layout.font_w.saturating_mul(2))
        })
        .max()
        .unwrap_or(0)
        .max(control_w.max(layout.min_touch.saturating_mul(2)));
    let value_w_target = value_col_w
        .min(max_value_w)
        .max(control_w.min(content.w / 4));
    for offset in 0..visible {
        let index = start + offset;
        let Some(setting) = ROWS.get(index).copied() else {
            break;
        };
        let row_y = list_top.saturating_add((offset as u32).saturating_mul(row_h));
        if row_y >= list_bottom {
            break;
        }
        let row_rect = Rect {
            x: 0,
            y: row_y,
            w: content.w,
            h: row_h.min(list_bottom - row_y),
        };
        let is_sel = index == selected;
        let bg = if is_sel {
            theme.surface
        } else {
            theme.background
        };
        canvas.fill_rect(row_rect, bg);
        if is_sel && row_rect.h > 1 {
            canvas.fill_rect(
                Rect {
                    x: row_rect.x,
                    y: row_rect.y,
                    w: 2,
                    h: row_rect.h,
                },
                theme.accent,
            );
        }
        let text_y = row_rect.y.saturating_add(row_rect.h.saturating_sub(fh) / 2);
        let value = value_text(app, setting);
        let dec_x = row_rect
            .x
            .saturating_add(row_rect.w)
            .saturating_sub(dec_w.saturating_mul(2))
            .saturating_sub(value_w_target);
        let inc_x = row_rect.x.saturating_add(row_rect.w).saturating_sub(dec_w);
        let value_x = dec_x.saturating_add(dec_w);
        let value_w = inc_x.saturating_sub(value_x);

        let (section, label) = row_label(index);
        let marker = if is_sel { "> " } else { "  " };
        let label_text = if section.is_empty() {
            format!("{}{}", marker, label)
        } else {
            format!("{}{}: {}", marker, section, label)
        };
        let label_cols = ((dec_x.saturating_sub(layout.font_w)) / layout.font_w.max(1)).max(1);
        let label_line = fit_fields(
            &[Field {
                label: "",
                value: &label_text,
            }],
            label_cols as usize,
        );
        draw_text(
            canvas,
            layout,
            (row_rect.x.saturating_add(layout.font_w / 2), text_y),
            label_cols,
            &label_line,
            if is_sel { theme.accent } else { theme.text },
            bg,
        );
        let value_cols = ((value_w.saturating_sub(layout.font_w)) / layout.font_w.max(1)).max(1);
        let value_line = fit_fields(
            &[Field {
                label: "",
                value: &value,
            }],
            value_cols as usize,
        );
        let value_x_text = value_x.saturating_add(layout.font_w / 2);
        draw_text(
            canvas,
            layout,
            (value_x_text, text_y),
            value_cols,
            &value_line,
            if is_sel { theme.accent } else { theme.text },
            bg,
        );
        let dec_rect = Rect {
            x: dec_x,
            y: row_rect.y,
            w: dec_w,
            h: row_rect.h,
        };
        let inc_rect = Rect {
            x: inc_x,
            y: row_rect.y,
            w: row_rect.w.saturating_sub(inc_x.saturating_sub(row_rect.x)),
            h: row_rect.h,
        };
        draw_button_clipped(canvas, layout, dec_rect, "<", false, true);
        draw_button_clipped(canvas, layout, inc_rect, ">", false, true);
        app.hit(row_rect, HitAction::ConfigSelect(index));
        app.hit(dec_rect, HitAction::ConfigAdjust { index, delta: -1 });
        app.hit(inc_rect, HitAction::ConfigAdjust { index, delta: 1 });
    }
}
