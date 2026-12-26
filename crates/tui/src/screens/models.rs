//! Models sub-screen: catalogue list, detail view, verify/select actions and
//! clear error states. Backed by the TUI [`crate::model_host::ModelHost`].

use super::{
    draw_button_clipped, draw_text, draw_text_block, fit_fields, format_bytes, Field, Layout,
};
use crate::app::{App, HitAction};
use crate::model_host::{IntegrityState, ModelDetails};
use crate::render::Canvas;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use platform_api::Rect;

const ACTIONS: [(&str, HitAction); 6] = [
    ("Refresh", HitAction::ModelRefresh),
    ("Inspect", HitAction::ModelInspect),
    ("Verify", HitAction::ModelVerify),
    ("Select", HitAction::ModelSelect),
    ("Load Embedded", HitAction::ModelLoadEmbedded),
    ("Back", HitAction::ModelBack),
];

fn fmt_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(v) => format!("{}", v),
        None => String::from("N/A"),
    }
}

fn integrity_text(state: Option<&IntegrityState>) -> String {
    match state {
        None => String::from("not checked"),
        Some(state) => match state {
            IntegrityState::Verified { sha256 } | IntegrityState::Unverified { sha256 } => {
                format!("{} {}", state.label(), sha256)
            }
            IntegrityState::Mismatch { expected, actual } => {
                format!("MISMATCH expected {} got {}", expected, actual)
            }
            IntegrityState::Unchecked | IntegrityState::BadSidecar => String::from(state.label()),
        },
    }
}

pub(crate) fn detail_lines(detail: &ModelDetails) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(format!("MODEL DETAIL: {}", detail.name));
    lines.push(format!(
        "id: {}  source: {}  fs: {}  shards: {}  path: {}",
        detail.model_id,
        detail.source.as_str(),
        detail.fs.map(|fs| fs.as_str()).unwrap_or("-"),
        detail.shard_count,
        detail.path.as_deref().unwrap_or("-")
    ));
    lines.push(format!(
        "size: {}  gguf: v{}  arch: {}  quant: {}",
        format_bytes(detail.size),
        detail.gguf_version,
        detail.arch.as_deref().unwrap_or("?"),
        detail.quant
    ));
    lines.push(format!(
        "params: {}  context: {}  embedding: {}  layers: {}  vocab: {}",
        detail.params,
        fmt_opt_u64(detail.context_len),
        fmt_opt_u64(detail.embedding),
        fmt_opt_u64(detail.layers),
        fmt_opt_u64(detail.vocab)
    ));
    lines.push(format!(
        "tokenizer: {}  tensors: {}  kv: {}  data offset: {}",
        detail.tokenizer.as_deref().unwrap_or("N/A"),
        detail.tensor_count,
        detail.kv_count,
        detail.data_offset
    ));
    lines.push(format!(
        "file_type: {}  supported: {}  {}",
        fmt_opt_u64(detail.file_type.map(u64::from)),
        if detail.supported { "yes" } else { "no" },
        detail.unsupported_reason.as_deref().unwrap_or("")
    ));
    lines.push(format!(
        "integrity: {}",
        integrity_text(detail.integrity.as_ref())
    ));
    if let Some(est) = detail.estimate {
        lines.push(format!(
            "memory estimate: total {}  fits: {}  (heap available {}, ctx {})",
            format_bytes(est.total),
            if est.fits { "yes" } else { "NO" },
            format_bytes(est.available),
            est.context_len
        ));
        lines.push(format!(
            "  weights {}  kv {}  runtime {}  tokenizer {}",
            format_bytes(est.weights),
            format_bytes(est.kv_cache),
            format_bytes(est.runtime_buffers),
            format_bytes(est.tokenizer)
        ));
        lines.push(format!(
            "  temporary {}  reserve {}  storage {}",
            format_bytes(est.temporary),
            format_bytes(est.platform_reserve),
            format_bytes(est.storage)
        ));
    } else if let Some(reason) = detail.estimate_error.as_deref() {
        lines.push(format!("memory estimate unavailable: {}", reason));
    }
    lines
}

/// Renders the Models sub-screen inside the System body rectangle.
pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout, body: Rect) {
    if body.w == 0 || body.h == 0 {
        return;
    }
    let theme = layout.theme;
    let fh = layout.font_h.max(1);
    let pad = layout.font_w / 2;
    let cols = (body.w.saturating_sub(pad.saturating_mul(2)) / layout.font_w.max(1)).max(1);
    let banner_h = fh.saturating_mul(2).min(body.h);
    let control_h = layout
        .min_touch
        .max(fh)
        .min(body.h.saturating_sub(banner_h));
    let content_y = body.y.saturating_add(banner_h);
    let control_y = body.y.saturating_add(body.h).saturating_sub(control_h);
    let content = Rect {
        x: body.x,
        y: content_y,
        w: body.w,
        h: control_y.saturating_sub(content_y),
    };

    let disk = match app.models_listing.as_ref() {
        Some(listing) => {
            if listing.disk_available {
                match listing.filesystem {
                    Some(fs) => {
                        if fs == crate::model_host::FilesystemKind::ExFat {
                            "present/exfat"
                        } else {
                            "present/fat32"
                        }
                    }
                    None => "present",
                }
            } else {
                "no storage"
            }
        }
        None => "unknown",
    };
    let current = app.model_display_name();
    let header = format!("MODELS  disk={}  current={}", disk, current);
    draw_text(
        canvas,
        layout,
        (body.x.saturating_add(pad), body.y),
        cols,
        &super::ellipsize(&header, cols as usize),
        theme.accent,
        theme.background,
    );
    let (notice, notice_fg) = if let Some(err) = app.model_error.as_deref() {
        (String::from(err), theme.error)
    } else if let Some(notice) = app.model_notice.as_deref() {
        (String::from(notice), theme.accent)
    } else if let Some(note) = app.models_listing.as_ref().and_then(|l| l.note.as_deref()) {
        (String::from(note), theme.warning)
    } else if let Some(detail) = app.model_detail.as_ref() {
        (format!("detail view: {}", detail.name), theme.text_dim)
    } else {
        (
            String::from("select a row, then Inspect, Verify or Select (confirm twice)"),
            theme.text_dim,
        )
    };
    let notice_line = fit_fields(
        &[Field {
            label: "",
            value: &notice,
        }],
        cols as usize,
    );
    draw_text(
        canvas,
        layout,
        (body.x.saturating_add(pad), body.y.saturating_add(fh)),
        cols,
        &notice_line,
        notice_fg,
        theme.background,
    );

    if let Some(detail) = app.model_detail.as_ref() {
        let lines = detail_lines(detail);
        let mut painted = lines;
        if let Some(err) = app.model_error.as_deref() {
            painted.push(format!("error: {}", err));
        }
        let _ = draw_text_block(
            canvas,
            layout,
            content,
            &painted,
            0,
            theme.text,
            theme.background,
        );
    } else {
        let entries_len = app
            .models_listing
            .as_ref()
            .map(|l| l.entries.len())
            .unwrap_or(0);
        if entries_len == 0 {
            let msg = if app.models_listing.is_none() {
                String::from("no model catalogue loaded (tap Refresh)")
            } else {
                String::from("no models available")
            };
            draw_text(
                canvas,
                layout,
                (body.x.saturating_add(pad), content.y),
                cols,
                &msg,
                theme.text_dim,
                theme.background,
            );
        } else {
            let row_h = layout.row_height().max(1);
            let visible = (content.h / row_h).max(1) as usize;
            let selected = app.model_selected.min(entries_len - 1);
            let start = if selected >= visible {
                (selected + 1 - visible).min(entries_len.saturating_sub(visible))
            } else {
                0
            };
            for offset in 0..visible {
                let index = start + offset;
                let Some(entry) = app
                    .models_listing
                    .as_ref()
                    .and_then(|l| l.entries.get(index))
                    .cloned()
                else {
                    break;
                };
                let row_rect = Rect {
                    x: content.x,
                    y: content
                        .y
                        .saturating_add((offset as u32).saturating_mul(row_h)),
                    w: content.w,
                    h: row_h.min(
                        content.y.saturating_add(content.h).saturating_sub(
                            content
                                .y
                                .saturating_add((offset as u32).saturating_mul(row_h)),
                        ),
                    ),
                };
                if row_rect.y >= content.y.saturating_add(content.h) || row_rect.h == 0 {
                    break;
                }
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
                let marker = if is_sel { "> " } else { "  " };
                let current = if app.is_model_ready() && entry.model_id == app.selected_model_id {
                    "*"
                } else {
                    " "
                };
                let name = format!("{}{}{}", marker, current, entry.name);
                let arch = entry.arch.as_deref().unwrap_or("?");
                let size = format_bytes(entry.size);
                let integrity = entry.integrity.label();
                let fs = entry.fs.map(|f| f.as_str()).unwrap_or("-");
                let shards = format!("x{}", entry.shard_count.max(1));
                let line = fit_fields(
                    &[
                        Field {
                            label: "",
                            value: &name,
                        },
                        Field {
                            label: "",
                            value: arch,
                        },
                        Field {
                            label: "",
                            value: &entry.quant,
                        },
                        Field {
                            label: "",
                            value: &size,
                        },
                        Field {
                            label: "",
                            value: &shards,
                        },
                        Field {
                            label: "",
                            value: fs,
                        },
                        Field {
                            label: "",
                            value: entry.source.as_str(),
                        },
                        Field {
                            label: "",
                            value: integrity,
                        },
                    ],
                    cols as usize,
                );
                let text_y = row_rect.y.saturating_add(row_rect.h.saturating_sub(fh) / 2);
                draw_text(
                    canvas,
                    layout,
                    (row_rect.x.saturating_add(pad), text_y),
                    cols,
                    &line,
                    if is_sel { theme.accent } else { theme.text },
                    bg,
                );
                app.hit(row_rect, HitAction::ModelRow(entry.id));
            }
        }
    }

    // Action row (always present; Back returns from detail to list).
    let n = ACTIONS.len() as u32;
    let gap = layout.font_w / 2;
    let btn_w = body
        .w
        .saturating_sub(pad.saturating_mul(2))
        .saturating_sub(gap.saturating_mul(n.saturating_sub(1)))
        / n.max(1);
    for (i, (label, action)) in ACTIONS.iter().enumerate() {
        let x = body
            .x
            .saturating_add(pad)
            .saturating_add((btn_w + gap).saturating_mul(i as u32));
        let rect = Rect {
            x,
            y: control_y,
            w: btn_w.max(1),
            h: control_h.max(1),
        };
        let armed =
            matches!(action, HitAction::ModelSelect) && app.confirm.is_armed_for(rect, app.now_ns);
        let shown = match action {
            _ if armed => "OK?",
            HitAction::ModelVerify if app.verifying.is_some() || app.is_loading() => "Cancel",
            _ => *label,
        };
        let enabled = match action {
            HitAction::ModelBack => app.model_detail.is_some(),
            HitAction::ModelInspect | HitAction::ModelVerify | HitAction::ModelSelect => app
                .models_listing
                .as_ref()
                .is_some_and(|l| !l.entries.is_empty()),
            HitAction::ModelLoadEmbedded => app.can_load_embedded_model(),
            HitAction::ModelRefresh => true,
            _ => true,
        };
        draw_button_clipped(canvas, layout, rect, shown, armed, enabled);
        app.hit(rect, *action);
    }
}
