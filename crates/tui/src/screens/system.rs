//! System screen (old Home + Diagnostics folded in), shared performance
//! monitor and collapsible telemetry panel.
//! OWNER: Agent A (Wave 2 integration).

use super::{
    draw_button_clipped, draw_text, fit_fields, format_bytes, format_ms, format_opt_bytes,
    format_rate, format_temp, format_ttft, wrap_text, Field, Layout,
};
use crate::app::{App, HitAction, SystemView};
use crate::render::{Canvas, Theme};
use crate::widgets::{segmented_bar, sparkline, value_tile, BarSegment, SparklineOptions};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use platform_api::{Rect, WorkerStat};
use telemetry::{
    aggregate_worker_utilisation_permille, worker_utilisation_permille, CoreView, MemoryBreakdown,
    MAX_CORES,
};

fn clip_to(canvas: &mut Canvas, rect: Rect) -> Rect {
    let old = canvas.clip();
    match crate::render::intersect(old, rect) {
        Some(c) if c.w > 0 && c.h > 0 => canvas.set_clip(c),
        _ => canvas.set_clip(Rect {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        }),
    }
    old
}

fn format_khz(khz: Option<u32>) -> String {
    match khz {
        Some(v) if v > 0 => format!("{:.0}MHz", v as f64 / 1000.0),
        _ => String::from("N/A"),
    }
}

fn format_ns_ms(v: Option<u64>) -> String {
    match v {
        Some(ns) => format!("{:.2}ms", ns as f64 / 1_000_000.0),
        None => String::from("N/A"),
    }
}

// ----------------------------------------------------------- perf snapshot

fn metric_values(app: &App) -> [(&'static str, &'static str, String); 8] {
    let m = &app.metrics;
    let ctx_limit = m.context_limit;
    let ctx = if ctx_limit > 0 {
        format!("{}/{}", m.context_used, ctx_limit)
    } else {
        String::from("N/A")
    };
    [
        ("prefill", "pre", format_rate(m.prefill_tok_s)),
        ("decode compute", "dec", format_rate(m.decode_tok_s)),
        ("e2e", "e2e", format_rate(m.e2e_tok_s)),
        ("TTFT", "ttft", format_ttft(m.ttft_ms)),
        ("ITL median", "itl50", format_ms(m.itl_p50_ms)),
        ("ITL p95", "itl95", format_ms(m.itl_p95_ms)),
        ("generated", "gen", format!("{}", m.generated_tokens)),
        ("context", "ctx", ctx),
    ]
}

fn metric_tiles(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect, compact: bool) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = layout.theme;
    let fh = layout.font_h;
    let unit = (fh / 16).max(1);
    let gap = (layout.font_w / 2).max(2);
    let cols: u32 = if rect.w >= 800 { 4 } else { 2 };
    let tile_h = fh
        .saturating_mul(2)
        .saturating_add(unit.saturating_mul(4))
        .saturating_add(2);
    let tile_w = rect
        .w
        .saturating_sub(gap.saturating_mul(cols.saturating_sub(1)))
        / cols.max(1);
    let all = metric_values(app);
    // Compact split perf monitor shows four key tiles; System overview shows
    // all eight.
    let visible: &[usize] = if compact {
        &[0, 1, 3, 4]
    } else {
        &[0, 1, 2, 3, 4, 5, 6, 7]
    };
    for (slot, &idx) in visible.iter().enumerate() {
        let (long_label, short_label, value) = &all[idx];
        let label = if compact || tile_w / layout.font_w.max(1) < 14 {
            *short_label
        } else {
            *long_label
        };
        let r = (slot as u32) / cols;
        let c = (slot as u32) % cols;
        let tile = Rect {
            x: rect.x.saturating_add(c.saturating_mul(tile_w + gap)),
            y: rect.y.saturating_add(r.saturating_mul(tile_h + gap)),
            w: tile_w,
            h: tile_h,
        };
        if tile.y.saturating_add(tile.h) > rect.y.saturating_add(rect.h) {
            continue;
        }
        let _ = value_tile(canvas, tile, layout.font, &theme, label, value);
    }
}

fn format_sample(index: usize, value: i64) -> String {
    match index {
        0 => format!("{:.1}t/s", value as f64 / 1000.0),
        1 => format!("{:.2}ms", value as f64 / 1000.0),
        2 => format!("{:.1}C", value as f64 / 1000.0),
        _ => format_bytes((value.max(0) as u64).saturating_mul(1024)),
    }
}

fn latest_text(app: &App, index: usize) -> Option<String> {
    match index {
        0 => app
            .history
            .decode_mtok_s
            .latest()
            .map(|v| format_sample(0, v as i64)),
        1 => app
            .history
            .itl_us
            .latest()
            .map(|v| format_sample(1, v as i64)),
        2 => app
            .history
            .temp_mc
            .latest()
            .map(|v| format_sample(2, v as i64)),
        _ => app
            .history
            .mem_kib
            .latest()
            .map(|v| format_sample(3, v as i64)),
    }
}

fn ring_len(app: &App, index: usize) -> usize {
    match index {
        0 => app.history.decode_mtok_s.len(),
        1 => app.history.itl_us.len(),
        2 => app.history.temp_mc.len(),
        _ => app.history.mem_kib.len(),
    }
}

fn current_ring_day(ring: &telemetry::Ring<u32, { telemetry::HISTORY_LEN }>) -> String {
    match ring.latest() {
        Some(v) => format!("{:.1}t/s", v as f64 / 1000.0),
        None => String::from("N/A"),
    }
}

fn current_itl(ring: &telemetry::Ring<u32, { telemetry::HISTORY_LEN }>) -> String {
    match ring.latest() {
        Some(v) => format!("{:.2}ms", v as f64 / 1000.0),
        None => String::from("N/A"),
    }
}

fn current_mem(ring: &telemetry::Ring<u32, { telemetry::HISTORY_LEN }>) -> String {
    match ring.latest() {
        Some(kib) => format_bytes((kib as u64).saturating_mul(1024)),
        None => String::from("N/A"),
    }
}

fn draw_scale_label(
    canvas: &mut Canvas,
    layout: &Layout,
    graph: Rect,
    text: &str,
    top: bool,
    bg: u32,
) {
    if graph.w < layout.font_w || graph.h < layout.font_h {
        return;
    }
    let cols = (graph.w / layout.font_w.max(1)).max(1);
    let clipped = fit_fields(
        &[Field {
            label: "",
            value: text,
        }],
        cols as usize,
    );
    let text_w = (clipped.chars().count() as u32).saturating_mul(layout.font_w);
    let x = graph.x.saturating_add(graph.w.saturating_sub(text_w));
    let y = if top {
        graph.y
    } else {
        graph
            .y
            .saturating_add(graph.h.saturating_sub(layout.font_h))
    };
    draw_text(
        canvas,
        layout,
        (x, y),
        cols,
        &clipped,
        layout.theme.text_dim,
        bg,
    );
}

/// Computes non-overlapping cell rectangles for up to four sparklines.
/// Returns `(cell_rect, graph_rect)` pairs; `graph_rect` has zero height when
/// no space for a plot remains. Only cells that fit the label row height and
/// column width are returned, so text never overlaps.
pub(crate) fn sparkline_cells(
    rect: Rect,
    fh: u32,
    gap: u32,
    requested_cols: u32,
    count: usize,
) -> Vec<(Rect, Rect)> {
    if rect.w == 0 || rect.h == 0 || fh == 0 || count == 0 {
        return Vec::new();
    }
    let cols = requested_cols.max(1);
    let rows: u32 = (count as u32).div_ceil(cols.max(1));
    // Require a full label row plus inter-row gap and a minimal graph strip;
    // shorter areas show fewer plots (or tiles only) rather than overlap text.
    let min_row_h = fh.saturating_add(gap).saturating_add(4).max(1);
    let max_rows = rect.h / min_row_h;
    if max_rows == 0 {
        return Vec::new();
    }
    let rows_used = rows.min(max_rows).max(1);
    let visible = (cols.saturating_mul(rows_used) as usize).min(count);
    let cell_w = rect
        .w
        .saturating_sub(gap.saturating_mul(cols.saturating_sub(1)))
        / cols.max(1);
    if cell_w == 0 {
        return Vec::new();
    }
    let row_h = (rect.h / rows_used.max(1)).max(1);
    let mut out = Vec::new();
    for i in 0..visible {
        let r = (i as u32) / cols;
        let c = (i as u32) % cols;
        let cell = Rect {
            x: rect.x.saturating_add(c.saturating_mul(cell_w + gap)),
            y: rect.y.saturating_add(r.saturating_mul(row_h)),
            w: cell_w,
            h: row_h,
        };
        let graph_h = row_h.saturating_sub(fh + gap);
        let graph = if graph_h >= 4 {
            Rect {
                x: cell.x,
                y: cell.y.saturating_add(fh),
                w: cell.w,
                h: graph_h,
            }
        } else {
            Rect {
                x: cell.x,
                y: cell.y.saturating_add(fh),
                w: 0,
                h: 0,
            }
        };
        out.push((cell, graph));
    }
    out
}

fn draw_sparkline_cell(
    app: &App,
    canvas: &mut Canvas,
    layout: &Layout,
    i: usize,
    cell: Rect,
    graph: Rect,
    bg: u32,
) {
    let theme = layout.theme;
    let fh = layout.font_h;
    let labels = ["decode tok/s", "ITL median", "temperature", "engine memory"];
    let label = labels[i];
    let len = ring_len(app, i);
    let graph_h = graph.h;
    let line = if len >= 2 {
        match latest_text(app, i) {
            Some(value) => format!("{} {}", label, value),
            None => String::from(label),
        }
    } else if graph_h < 4 {
        match latest_text(app, i) {
            Some(value) => format!("{} {}", label, value),
            None => format!("{} N/A", label),
        }
    } else {
        String::from(label)
    };
    let cols_text = (cell.w / layout.font_w.max(1)).max(1);
    let clipped = fit_fields(
        &[Field {
            label: "",
            value: &line,
        }],
        cols_text as usize,
    );
    draw_text(
        canvas,
        layout,
        (cell.x, cell.y),
        cols_text,
        &clipped,
        theme.text_dim,
        bg,
    );
    if graph_h < 4 || graph.w == 0 {
        return;
    }
    canvas.fill_rect(graph, bg);
    if len == 0 {
        let opts = SparklineOptions {
            mode: crate::widgets::SparklineMode::Line,
            include_zero: true,
        };
        let _ = match i {
            0 => sparkline(
                canvas,
                graph,
                &app.history.decode_mtok_s,
                layout.font,
                &theme,
                opts,
            ),
            1 => sparkline(
                canvas,
                graph,
                &app.history.itl_us,
                layout.font,
                &theme,
                opts,
            ),
            2 => sparkline(
                canvas,
                graph,
                &app.history.temp_mc,
                layout.font,
                &theme,
                opts,
            ),
            _ => sparkline(
                canvas,
                graph,
                &app.history.mem_kib,
                layout.font,
                &theme,
                opts,
            ),
        };
        return;
    }
    if len == 1 {
        if let Some(value) = latest_text(app, i) {
            let text_cols = (graph.w / layout.font_w.max(1)).max(1);
            let clipped = fit_fields(
                &[Field {
                    label: "",
                    value: &value,
                }],
                text_cols as usize,
            );
            let text_w = (clipped.chars().count() as u32).saturating_mul(layout.font_w);
            let x = graph.x.saturating_add(graph.w.saturating_sub(text_w) / 2);
            let y = graph.y.saturating_add(graph.h.saturating_sub(fh) / 2);
            draw_text(canvas, layout, (x, y), text_cols, &clipped, theme.text, bg);
        }
        return;
    }
    let opts = SparklineOptions {
        mode: crate::widgets::SparklineMode::Line,
        include_zero: true,
    };
    let (min_max, line_drawn) = match i {
        0 => {
            let drawn = sparkline(
                canvas,
                graph,
                &app.history.decode_mtok_s,
                layout.font,
                &theme,
                opts,
            );
            (
                app.history
                    .decode_mtok_s
                    .min_max()
                    .map(|(a, b)| (a as i64, b as i64)),
                drawn,
            )
        }
        1 => {
            let drawn = sparkline(
                canvas,
                graph,
                &app.history.itl_us,
                layout.font,
                &theme,
                opts,
            );
            (
                app.history
                    .itl_us
                    .min_max()
                    .map(|(a, b)| (a as i64, b as i64)),
                drawn,
            )
        }
        2 => {
            let drawn = sparkline(
                canvas,
                graph,
                &app.history.temp_mc,
                layout.font,
                &theme,
                opts,
            );
            (
                app.history
                    .temp_mc
                    .min_max()
                    .map(|(a, b)| (a as i64, b as i64)),
                drawn,
            )
        }
        _ => {
            let drawn = sparkline(
                canvas,
                graph,
                &app.history.mem_kib,
                layout.font,
                &theme,
                opts,
            );
            (
                app.history
                    .mem_kib
                    .min_max()
                    .map(|(a, b)| (a as i64, b as i64)),
                drawn,
            )
        }
    };
    if line_drawn {
        if let Some((min, max)) = min_max {
            if graph.h >= fh {
                let label = format!("max {}", format_sample(i, max));
                draw_scale_label(canvas, layout, graph, &label, true, bg);
            }
            if graph.h >= fh.saturating_mul(2) {
                let label = format!("min {}", format_sample(i, min));
                draw_scale_label(canvas, layout, graph, &label, false, bg);
            }
        }
    }
}

fn sparkline_grid(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect, cols: u32, bg: u32) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let fh = layout.font_h;
    let gap = (layout.font_w / 2).max(2);
    let mut cols = cols.max(1);
    if cols > 1 && rect.w < layout.font_w.saturating_mul(2).saturating_add(gap) {
        cols = 1;
    }
    let cells = sparkline_cells(rect, fh, gap, cols, 4);
    for (i, (cell, graph)) in cells.iter().enumerate() {
        draw_sparkline_cell(app, canvas, layout, i, *cell, *graph, bg);
    }
}

/// Compact live performance monitor for the landscape split pane. Tiles
/// occupy their natural height, sparklines fill the remaining height (with at
/// least three cell rows per plot where space allows), and memory + worker
/// summary appear below only when height remains.
pub fn render_perf_monitor(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = layout.theme;
    let fh = layout.font_h;
    canvas.fill_rect(rect, theme.background);
    let old = clip_to(canvas, rect);
    let pad = layout.font_w / 2;
    let inner_w = rect.w.saturating_sub(pad);
    let x = rect.x.saturating_add(pad / 2);
    let max_cols = (inner_w / layout.font_w.max(1)).max(1);
    let bottom = rect.y.saturating_add(rect.h);
    let mut y = rect.y;
    draw_text(
        canvas,
        layout,
        (rect.x.saturating_add(pad), y),
        max_cols,
        "PERF MONITOR",
        theme.accent,
        theme.background,
    );
    y = y.saturating_add(fh);
    if y >= bottom {
        canvas.set_clip(old);
        return;
    }
    let unit = (fh / 16).max(1);
    let gap = (layout.font_w / 2).max(2);
    let cols: u32 = if inner_w >= 800 { 4 } else { 2 };
    let rows = 4u32.div_ceil(cols.max(1));
    let tile_h = fh
        .saturating_mul(2)
        .saturating_add(unit.saturating_mul(4))
        .saturating_add(2);
    let tiles_h = rows
        .saturating_mul(tile_h)
        .saturating_add(rows.saturating_sub(1).saturating_mul(gap));
    let tiles = Rect {
        x,
        y,
        w: inner_w,
        h: tiles_h.min(bottom.saturating_sub(y)),
    };
    metric_tiles(app, canvas, layout, tiles, true);
    y = y.saturating_add(tiles.h.saturating_add(fh / 2));
    if y >= bottom {
        canvas.set_clip(old);
        return;
    }
    let remaining = bottom.saturating_sub(y);
    let spark_cols: u32 = if inner_w >= 560 { 2 } else { 1 };
    let spark_rows = 4u32.div_ceil(spark_cols.max(1));
    let min_plot_h = fh.saturating_mul(4);
    let min_spark_h = min_plot_h.saturating_mul(spark_rows);
    let info_min_h = fh.saturating_mul(3);
    let info_h = if remaining >= min_spark_h.saturating_add(info_min_h) {
        remaining
            .saturating_sub(min_spark_h)
            .min(fh.saturating_mul(5).saturating_add(gap))
    } else {
        0
    };
    let spark_gap = if info_h > 0 { fh / 2 } else { 0 };
    let spark_h = remaining.saturating_sub(info_h.saturating_add(spark_gap));
    if spark_h >= fh {
        let graph_rect = Rect {
            x,
            y,
            w: inner_w,
            h: spark_h,
        };
        sparkline_grid(
            app,
            canvas,
            layout,
            graph_rect,
            spark_cols,
            theme.background,
        );
        y = y.saturating_add(spark_h.saturating_add(spark_gap));
    }
    if info_h > 0 && y < bottom {
        let info = Rect {
            x,
            y,
            w: inner_w,
            h: bottom.saturating_sub(y),
        };
        render_monitor_summary(app, canvas, layout, info);
    }
    canvas.set_clip(old);
}

fn render_monitor_summary(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = layout.theme;
    let fh = layout.font_h;
    let max_cols = (rect.w / layout.font_w.max(1)).max(1);
    let mut y = rect.y;
    let mem_line = format!(
        "mem: weights {} KV {} scratch {}",
        format_opt_bytes(app.memory.weights_bytes),
        format_opt_bytes(app.memory.kv_cache_bytes),
        format_opt_bytes(app.memory.scratch_bytes)
    );
    let clipped = fit_fields(
        &[Field {
            label: "",
            value: &mem_line,
        }],
        max_cols as usize,
    );
    draw_text(
        canvas,
        layout,
        (rect.x, y),
        max_cols,
        &clipped,
        theme.text,
        theme.background,
    );
    y = y.saturating_add(fh);
    let bar_h = (fh / 2)
        .max(4)
        .min(rect.h.saturating_sub(y.saturating_sub(rect.y)));
    let bar = Rect {
        x: rect.x,
        y,
        w: rect.w,
        h: bar_h,
    };
    let total = app
        .memory
        .heap_total_bytes
        .or(app.cfg.platform.ram_total_bytes);
    let segs = memory_bar_segments(&app.memory, &theme);
    if let Some(total) = total.filter(|t| *t > 0) {
        if !segs.is_empty() && bar.h > 0 {
            let _ = segmented_bar(canvas, bar, &segs, total, &theme);
        }
    }
    y = y.saturating_add(bar_h.saturating_add(2));
    if y.saturating_add(fh) > rect.y.saturating_add(rect.h) {
        return;
    }
    let label = if total.is_some() {
        if app.memory.heap_total_bytes.is_some() {
            "memory bar: measured segments vs heap total"
        } else {
            "memory bar: measured segments vs platform RAM total"
        }
    } else {
        "memory bar: N/A (total memory not reported)"
    };
    draw_text(
        canvas,
        layout,
        (rect.x, y),
        max_cols,
        label,
        theme.text_dim,
        theme.background,
    );
    y = y.saturating_add(fh);
    if y.saturating_add(fh) > rect.y.saturating_add(rect.h) {
        return;
    }
    let mut stats_buf = [WorkerStat::default(); MAX_CORES];
    let mut n_stats = 0usize;
    for i in 0..app.core_count.min(MAX_CORES) {
        if let Some(w) = app.cores[i].worker {
            stats_buf[n_stats] = w;
            n_stats += 1;
        }
    }
    let aggregate = aggregate_worker_utilisation_permille(&stats_buf[..n_stats]);
    let workers_line = if app.core_count == 0 {
        String::from("engine workers: N/A (no CPU topology reported)")
    } else {
        format!(
            "engine workers: {} active, busy {} (not system CPU)",
            app.metrics.active_workers,
            aggregate
                .map(percent_permille)
                .unwrap_or_else(|| String::from("N/A"))
        )
    };
    let clipped = fit_fields(
        &[Field {
            label: "",
            value: &workers_line,
        }],
        max_cols as usize,
    );
    draw_text(
        canvas,
        layout,
        (rect.x, y),
        max_cols,
        &clipped,
        theme.text_dim,
        theme.background,
    );
    y = y.saturating_add(fh);
    if y.saturating_add(fh) <= rect.y.saturating_add(rect.h) && app.core_count > 0 {
        let first = app.cores[0];
        let part = first.info.part.unwrap_or("N/A");
        let mut line = format!("cpu 0: {} freq {}", part, format_khz(first.current_khz));
        if let Some(w) = first.worker {
            let util = worker_utilisation_permille(&w);
            line.push_str(&format!(
                " w{} {} busy {}",
                w.worker,
                if w.active { "active" } else { "idle" },
                util.map(percent_permille)
                    .unwrap_or_else(|| String::from("N/A"))
            ));
        }
        let clipped = fit_fields(
            &[Field {
                label: "",
                value: &line,
            }],
            max_cols as usize,
        );
        draw_text(
            canvas,
            layout,
            (rect.x, y),
            max_cols,
            &clipped,
            theme.text_dim,
            theme.background,
        );
    }
}

/// Collapsible telemetry panel (portrait Chat, and bottom of the landscape
/// split perf column).
pub fn render_telemetry_panel(app: &App, canvas: &mut Canvas, layout: &Layout, rect: Rect) {
    if rect.w == 0 || rect.h == 0 {
        return;
    }
    let theme = layout.theme;
    canvas.fill_rect(rect, theme.surface);
    canvas.fill_rect(
        Rect {
            x: rect.x,
            y: rect.y,
            w: rect.w,
            h: 1,
        },
        theme.border,
    );
    let old = clip_to(canvas, rect);
    let pad = layout.font_w / 2;
    let inner = Rect {
        x: rect.x.saturating_add(pad),
        y: rect.y.saturating_add(2),
        w: rect.w.saturating_sub(pad.saturating_mul(2)),
        h: rect.h.saturating_sub(4),
    };
    let fh = layout.font_h;
    if inner.h >= fh.saturating_mul(4) {
        let cols = (inner.w / layout.font_w.max(1)).max(1);
        let line = super::chat::detail_line(app, cols as usize);
        let at = (inner.x, inner.y);
        draw_text(
            canvas,
            layout,
            at,
            cols,
            &line,
            theme.text_dim,
            theme.surface,
        );
        let graphs = Rect {
            y: inner.y.saturating_add(fh),
            h: inner.h - fh,
            ..inner
        };
        sparkline_grid(app, canvas, layout, graphs, 2, theme.surface);
    } else if inner.h >= fh.saturating_mul(2) {
        sparkline_grid(app, canvas, layout, inner, 2, theme.surface);
    } else if inner.h > 0 {
        let line = fit_fields(
            &[Field {
                label: "telemetry",
                value: &format!(
                    "dec {}  itl {}  mem {}",
                    current_ring_day(&app.history.decode_mtok_s),
                    current_itl(&app.history.itl_us),
                    current_mem(&app.history.mem_kib)
                ),
            }],
            (inner.w / layout.font_w.max(1)).max(1) as usize,
        );
        draw_text(
            canvas,
            layout,
            (inner.x, inner.y),
            (inner.w / layout.font_w.max(1)).max(1),
            &line,
            theme.text_dim,
            theme.surface,
        );
    }
    canvas.set_clip(old);
}

// ------------------------------------------------------------- system views

fn platform_lines(app: &App) -> Vec<String> {
    let p = app.cfg.platform;
    let f = p.cpu_features;
    let mut lines = Vec::new();
    lines.push(String::from("OVERVIEW"));
    lines.extend(app.web_line.clone());
    lines.push(format!(
        "device: {}  env: {}",
        p.device,
        p.boot_env.as_str()
    ));
    let ram = format_opt_bytes(p.ram_total_bytes);
    lines.push(format!("cpus: {}  ram: {}", p.cpu_count, ram));
    lines.push(format!(
        "cpu: NEON:{} FP16:{} DOTPROD:{} I8MM:{} SVE:{}",
        if f.neon { "+" } else { "-" },
        if f.fp16 { "+" } else { "-" },
        if f.dotprod { "+" } else { "-" },
        if f.i8mm { "+" } else { "-" },
        if f.sve { "+" } else { "-" }
    ));
    lines.push(format!(
        "backend: {}  engine: {}",
        app.backend_name(),
        app.cfg.engine_version
    ));
    let model_name = app.model_display_name();
    lines.push(format!(
        "model: {}  quant: {}  template: {}",
        model_name,
        app.model_quant_display(),
        app.model_chat_template()
    ));
    let models = app.cfg.models.join(", ");
    lines.push(format!(
        "models: {}",
        if models.is_empty() {
            String::from("N/A")
        } else {
            models
        }
    ));
    lines
}

fn memory_lines(app: &App) -> Vec<String> {
    let m = &app.memory;
    let mut lines = Vec::new();
    lines.push(String::from("MEMORY BREAKDOWN"));
    lines.push(format!(
        "weights: {}  KV: {}  scratch: {}",
        format_opt_bytes(m.weights_bytes),
        format_opt_bytes(m.kv_cache_bytes),
        format_opt_bytes(m.scratch_bytes)
    ));
    lines.push(format!(
        "engine current: {}  peak: {}",
        format_opt_bytes(m.engine_current_bytes),
        format_opt_bytes(m.engine_peak_bytes)
    ));
    lines.push(format!(
        "framebuffer: {}  kernel/runtime: {}",
        format_opt_bytes(m.framebuffer_bytes),
        format_opt_bytes(m.kernel_runtime_bytes)
    ));
    lines.push(format!(
        "firmware reserved: {}  heap free/total: {} / {}",
        format_opt_bytes(m.firmware_reserved_bytes),
        format_opt_bytes(m.heap_free_bytes),
        format_opt_bytes(m.heap_total_bytes)
    ));
    lines.push(String::from(
        "storage/expert cache: N/A (not implemented/measured)",
    ));
    lines
}

fn memory_bar_segments(m: &MemoryBreakdown, theme: &Theme) -> Vec<BarSegment> {
    let mut segs = Vec::new();
    let mut push = |v: Option<u64>, color: u32| {
        if let Some(v) = v {
            if v > 0 {
                segs.push(BarSegment { value: v, color });
            }
        }
    };
    push(m.weights_bytes, theme.graph_line);
    push(m.kv_cache_bytes, theme.accent);
    push(m.scratch_bytes, theme.warning);
    push(m.framebuffer_bytes, theme.text_dim);
    push(m.kernel_runtime_bytes, theme.text);
    push(m.firmware_reserved_bytes, theme.border);
    segs
}

fn percent_permille(p: u16) -> String {
    format!("{:.1}%", p as f32 / 10.0)
}

#[cfg(test)]
pub(crate) fn worker_activity_lines(app: &App) -> Vec<String> {
    worker_lines(app)
}

fn worker_lines(app: &App) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(String::from("ENGINE WORKER ACTIVITY"));
    lines.push(String::from(
        "(engine worker busy fraction = busy/(busy+wait), not system CPU utilisation)",
    ));
    if app.core_count == 0 {
        lines.push(String::from("N/A (CPU topology reports no cores)"));
        return lines;
    }
    let mut stats_buf = [WorkerStat::default(); MAX_CORES];
    let mut n_stats = 0usize;
    for i in 0..app.core_count.min(MAX_CORES) {
        if let Some(w) = app.cores[i].worker {
            stats_buf[n_stats] = w;
            n_stats += 1;
        }
    }
    let aggregate = aggregate_worker_utilisation_permille(&stats_buf[..n_stats]);
    lines.push(format!(
        "pool engine-worker busy: {}  workers active: {}",
        aggregate
            .map(percent_permille)
            .unwrap_or_else(|| String::from("N/A")),
        app.metrics.active_workers
    ));
    for i in 0..app.core_count.min(MAX_CORES) {
        let view: CoreView = app.cores[i];
        let info = view.info;
        let part = info.part.unwrap_or("N/A");
        let cluster = info
            .cluster
            .map(|c| format!("{}", c))
            .unwrap_or_else(|| String::from("N/A"));
        lines.push(format!(
            "cpu {}: {} cluster {} freq {} max {}",
            info.cpu,
            part,
            cluster,
            format_khz(view.current_khz),
            format_khz(info.max_khz)
        ));
        match view.worker {
            Some(w) => {
                let util = worker_utilisation_permille(&w);
                lines.push(format!(
                    "  engine worker w{} {} busy {} wait {} dispatch {} tasks {} runs {} busy-fraction {}",
                    w.worker,
                    if w.active { "active" } else { "idle" },
                    format_ns_ms(w.busy_ns),
                    format_ns_ms(w.wait_ns),
                    format_ns_ms(w.dispatch_ns),
                    w.tasks,
                    w.runs,
                    util.map(percent_permille).unwrap_or_else(|| String::from("N/A"))
                ));
            }
            None => lines.push(String::from(
                "  engine worker: N/A (pool reports no stats for this CPU)",
            )),
        }
    }
    lines
}

fn thermal_lines(app: &App) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(String::from("THERMAL"));
    lines.push(format!("state: {}", app.heat.name()));
    let sensor = if app.cfg.thermal.is_some() {
        "present"
    } else {
        "absent"
    };
    lines.push(format!(
        "temperature: {}  sensor: {}",
        format_temp(app.temp_mc),
        sensor
    ));
    lines.push(format!(
        "pacing interval: {}{}",
        app.settings.pacing_interval_s,
        if app.settings.pacing_interval_s == 0 {
            " s (off)"
        } else if app.cfg.thermal.is_some() && app.temp_mc.is_some() {
            " s thermal"
        } else {
            " s fixed pacing (no thermal sensor)"
        }
    ));
    if let Some(notice) = app.thermal_notice() {
        lines.push(format!("notice: {}", notice));
    }
    lines
}

fn format_opt_rate(v: Option<f64>) -> String {
    match v {
        Some(rate) if rate.is_finite() && rate >= 0.0 => format!("{:.2}t/s", rate),
        _ => String::from("N/A"),
    }
}

fn format_opt_mib_s(v: Option<f64>) -> String {
    match v {
        Some(rate) if rate.is_finite() && rate >= 0.0 => {
            format!("{:.2}MiB/s", rate / (1024.0 * 1024.0))
        }
        _ => String::from("N/A"),
    }
}

/// TUI metrics view over the shared telemetry profiler snapshot.
pub(crate) fn profile_lines(app: &App) -> Vec<String> {
    let p = &app.profile;
    let mut lines = Vec::new();
    lines.push(String::new());
    lines.push(format!(
        "METRICS (PROFILER {}):",
        if p.enabled { "on" } else { "off" }
    ));
    lines.push(format!(
        "TTFT: {}  prefill: {}  decode: {}",
        format_ttft(p.ttft_ms.map(|v| v as f32)),
        format_opt_rate(p.prompt_tok_s),
        format_opt_rate(p.decode_tok_s)
    ));
    lines.push(format!(
        "model load: {}  bytes: {}  storage throughput: {}",
        format_ns_ms(p.model_load_ns),
        format_opt_bytes(p.model_load_bytes),
        format_opt_mib_s(p.storage_bytes_per_s)
    ));
    lines.push(format!(
        "fs mount: {}  discovery: {}  tokenization: {}",
        format_ns_ms(p.fs_mount_ns),
        format_ns_ms(p.model_discovery_ns),
        format_ns_ms(p.tokenization_ns)
    ));
    lines.push(format!(
        "peak heap: {}  alloc failures: {}",
        format_opt_bytes(p.peak_heap_bytes),
        p.alloc_failures
    ));
    let kv_usage = match (
        p.kv_cache_used_tokens,
        p.kv_cache_capacity_tokens,
        p.kv_cache_used_permille,
    ) {
        (Some(used), Some(cap), Some(permille)) => {
            format!("{}/{} tokens ({:.1}%)", used, cap, permille as f32 / 10.0)
        }
        _ => String::from("N/A"),
    };
    lines.push(format!(
        "KV cache: {}  usage: {}",
        format_opt_bytes(p.kv_cache_bytes),
        kv_usage
    ));
    let layers = p.layer_count();
    if layers > 0 {
        lines.push(format!("profiled layers: {}", layers));
    }
    lines
}

fn diagnostics_lines(app: &App) -> Vec<String> {
    let mut lines = Vec::new();
    lines.push(String::from("DIAGNOSTICS"));
    lines.push(format!(
        "engine memory: {}  kv: {}  scratch: {}",
        format_opt_bytes(app.memory.engine_current_bytes),
        format_opt_bytes(app.memory.kv_cache_bytes),
        format_opt_bytes(app.memory.scratch_bytes)
    ));
    lines.push(format!(
        "model weights: {}",
        format_opt_bytes(app.memory.weights_bytes)
    ));
    lines.push(format!(
        "context: {}/{}  generated tokens: {}",
        app.stats.context_used, app.stats.context_limit, app.stats.generated_tokens
    ));
    if let Some(c) = app.active_config {
        lines.push(format!(
            "active engine config: ctx {} max {} workers {} backend {} temp {:.2} top_k {} top_p {:.2} seed {}",
            c.context_len,
            c.max_new_tokens,
            c.workers,
            app.backend_for_index(c.backend),
            c.sampler.temperature,
            c.sampler.top_k,
            c.sampler.top_p,
            c.sampler.seed
        ));
    } else {
        lines.push(String::from(
            "active engine config: N/A (engine config not exposed)",
        ));
    }
    lines.extend(profile_lines(app));
    lines.push(String::new());
    lines.push(String::from("MEMORY MAP"));
    if app.cfg.memory_map.is_empty() {
        lines.push(String::from("N/A (not provided by platform)"));
    } else {
        for entry in &app.cfg.memory_map {
            lines.push(entry.clone());
        }
    }
    lines.push(String::new());
    lines.push(String::from("LOG"));
    if app.log.is_empty() {
        lines.push(String::from("(empty)"));
    } else {
        for entry in &app.log {
            lines.push(entry.clone());
        }
    }
    lines
}

#[derive(Debug)]
enum OverviewKind {
    Text(String),
    Tile {
        label: &'static str,
        value: String,
    },
    Spark {
        index: usize,
        graph_rel_y: i64,
        graph_h: u32,
    },
    MemoryBar {
        total: u64,
        segments: Vec<BarSegment>,
    },
}

#[derive(Debug)]
struct OverviewItem {
    x: u32,
    y: i64,
    w: u32,
    h: u32,
    fg: u32,
    bg: u32,
    kind: OverviewKind,
}

/// Everything the current System view draws from telemetry, as text: equal
/// signatures mean an identical picture. `None` for views with other sources.
pub(crate) fn shown_text(app: &App, layout: &Layout) -> Option<String> {
    let body = layout.content_rect();
    match app.system_view {
        SystemView::Overview => Some(format!(
            "{:?}{:?}",
            overview_visible_items(app, layout, app.system_scroll).1,
            // The sparklines.
            app.history
        )),
        SystemView::Diagnostics => Some(format!("{:?}{body:?}", diagnostics_lines(app))),
        // The page redraws itself when the files change.
        SystemView::Files => Some(String::new()),
        _ => None,
    }
}

fn wrap_lines(lines: &[String], max_cols: u32) -> Vec<String> {
    let mut out = Vec::new();
    for line in lines {
        wrap_text(line, max_cols.max(1) as usize, &mut out);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn push_text_lines(
    items: &mut Vec<OverviewItem>,
    x: u32,
    w: u32,
    fh: u32,
    start_y: i64,
    lines: &[String],
    fg: u32,
    bg: u32,
) {
    for (i, line) in lines.iter().enumerate() {
        items.push(OverviewItem {
            x,
            y: start_y + (i as u32 * fh) as i64,
            w,
            h: fh,
            fg,
            bg,
            kind: OverviewKind::Text(line.clone()),
        });
    }
}

/// Body rectangle of the System screen (below the Overview/Diagnostics tabs
/// and strictly above the bottom navigation band).
pub(crate) fn system_body_rect(layout: &Layout) -> Option<Rect> {
    let content = layout.content_rect();
    if content.w == 0 || content.h == 0 {
        return None;
    }
    let fh = layout.font_h.max(1);
    let tab_h = layout.min_touch.max(fh).min(content.h);
    let body_top = content.y.saturating_add(tab_h).saturating_add(fh / 2);
    let bottom = layout.plan.nav.y.min(content.y.saturating_add(content.h));
    if body_top >= bottom {
        return None;
    }
    Some(Rect {
        x: content.x,
        y: body_top,
        w: content.w,
        h: bottom.saturating_sub(body_top),
    })
}

fn overview_base_items(app: &App, layout: &Layout, body: Rect) -> (Vec<OverviewItem>, u32) {
    let theme = layout.theme;
    let fh = layout.font_h.max(1);
    let unit = (fh / 16).max(1);
    let pad = layout.font_w / 2;
    let x = body.x.saturating_add(pad);
    let inner_w = body.w.saturating_sub(pad.saturating_mul(2));
    let max_cols = (inner_w / layout.font_w.max(1)).max(1);
    let gap = (layout.font_w / 2).max(2);
    let mut items: Vec<OverviewItem> = Vec::new();
    let mut y: i64 = 0;

    // Platform overview lines.
    let platform = wrap_lines(&platform_lines(app), max_cols);
    push_text_lines(
        &mut items,
        x,
        inner_w,
        fh,
        y,
        &platform,
        theme.text,
        theme.background,
    );
    y += (platform.len() as u32 * fh) as i64 + (fh / 2) as i64;

    // Performance tiles.
    items.push(OverviewItem {
        x,
        y,
        w: inner_w,
        h: fh,
        fg: theme.accent,
        bg: theme.background,
        kind: OverviewKind::Text(String::from("PERFORMANCE OVERVIEW")),
    });
    y += fh as i64;
    let cols: u32 = if inner_w >= 480 { 4 } else { 2 };
    let tile_rows = 8u32.div_ceil(cols.max(1));
    let tile_h = fh
        .saturating_mul(2)
        .saturating_add(unit.saturating_mul(4))
        .saturating_add(2);
    let tile_w = inner_w.saturating_sub(gap.saturating_mul(cols.saturating_sub(1))) / cols.max(1);
    let tiles_h = tile_rows
        .saturating_mul(tile_h)
        .saturating_add(tile_rows.saturating_sub(1).saturating_mul(gap));
    let values = metric_values(app);
    for (slot, (long_label, short_label, value)) in values.iter().enumerate() {
        let r = (slot as u32) / cols;
        let c = (slot as u32) % cols;
        let label = if tile_w / layout.font_w.max(1) < 14 {
            *short_label
        } else {
            *long_label
        };
        items.push(OverviewItem {
            x: body
                .x
                .saturating_add(pad)
                .saturating_add(c.saturating_mul(tile_w + gap)),
            y: y + (r.saturating_mul(tile_h + gap)) as i64,
            w: tile_w,
            h: tile_h,
            fg: theme.text,
            bg: theme.surface,
            kind: OverviewKind::Tile {
                label,
                value: value.clone(),
            },
        });
    }
    y += tiles_h as i64 + (fh / 2) as i64;

    // Sparklines: title plus a grid of cells, each at least six text rows tall.
    items.push(OverviewItem {
        x,
        y,
        w: inner_w,
        h: fh,
        fg: theme.accent,
        bg: theme.background,
        kind: OverviewKind::Text(String::from(
            "SPARKLINES (measured history; N/A when empty)",
        )),
    });
    y += fh as i64;
    let spark_cols: u32 = if inner_w >= 560 { 2 } else { 1 };
    let spark_rows = 4u32.div_ceil(spark_cols.max(1));
    let spark_graph_h = fh.saturating_mul(6);
    let spark_cell_h = fh.saturating_add(gap).saturating_add(spark_graph_h);
    let spark_area_h = spark_rows
        .saturating_mul(spark_cell_h)
        .saturating_add(spark_rows.saturating_sub(1).saturating_mul(gap));
    let spark_h = fh.saturating_add(spark_area_h).saturating_add(fh / 2);
    let base = Rect {
        x,
        y: 0,
        w: inner_w,
        h: spark_area_h,
    };
    let cells = sparkline_cells(base, fh, gap, spark_cols, 4);
    for (i, (cell, graph)) in cells.iter().enumerate() {
        items.push(OverviewItem {
            x: cell.x,
            y: y + cell.y as i64,
            w: cell.w,
            h: cell.h,
            fg: theme.text_dim,
            bg: theme.background,
            kind: OverviewKind::Spark {
                index: i,
                graph_rel_y: graph.y as i64 - cell.y as i64,
                graph_h: graph.h,
            },
        });
    }
    y += spark_h as i64;

    // Memory breakdown with a bar only when a total is known.
    let mem = wrap_lines(&memory_lines(app), max_cols);
    let mem_lines_h = (mem.len() as u32).saturating_mul(fh);
    push_text_lines(
        &mut items,
        x,
        inner_w,
        fh,
        y,
        &mem,
        theme.text,
        theme.background,
    );
    let bar_h = (fh / 2).max(4);
    let bar_y = y + mem_lines_h as i64;
    let total = app
        .memory
        .heap_total_bytes
        .or(app.cfg.platform.ram_total_bytes)
        .filter(|t| *t > 0);
    let segs = memory_bar_segments(&app.memory, &theme);
    if let Some(total) = total {
        if !segs.is_empty() {
            items.push(OverviewItem {
                x,
                y: bar_y,
                w: inner_w,
                h: bar_h,
                fg: theme.graph_line,
                bg: theme.background,
                kind: OverviewKind::MemoryBar {
                    total,
                    segments: segs,
                },
            });
            let label = if app.memory.heap_total_bytes.is_some() {
                "memory bar: measured segments vs heap total"
            } else {
                "memory bar: measured segments vs platform RAM total"
            };
            items.push(OverviewItem {
                x,
                y: bar_y + bar_h as i64 + 2,
                w: inner_w,
                h: fh,
                fg: theme.text_dim,
                bg: theme.background,
                kind: OverviewKind::Text(String::from(label)),
            });
        }
    } else {
        items.push(OverviewItem {
            x,
            y: bar_y,
            w: inner_w,
            h: fh,
            fg: theme.text_dim,
            bg: theme.background,
            kind: OverviewKind::Text(String::from("memory bar: N/A (total memory not reported)")),
        });
    }
    let mem_bar_h = bar_h.saturating_add(2).saturating_add(fh);
    y += mem_lines_h as i64 + (fh / 2) as i64 + mem_bar_h as i64;

    // Per-core / worker activity.
    let workers = wrap_lines(&worker_lines(app), max_cols);
    push_text_lines(
        &mut items,
        x,
        inner_w,
        fh,
        y,
        &workers,
        theme.text,
        theme.background,
    );
    y += (workers.len() as u32 * fh) as i64 + (fh / 2) as i64;

    // Thermal.
    let thermal = wrap_lines(&thermal_lines(app), max_cols);
    push_text_lines(
        &mut items,
        x,
        inner_w,
        fh,
        y,
        &thermal,
        theme.text,
        theme.background,
    );
    y += (thermal.len() as u32 * fh) as i64 + (fh / 2) as i64;

    (items, y.max(0) as u32)
}

fn overview_visible_items(
    app: &App,
    layout: &Layout,
    scroll: usize,
) -> (Option<Rect>, Vec<OverviewItem>, usize) {
    let Some(body) = system_body_rect(layout) else {
        return (None, Vec::new(), 0);
    };
    let (mut items, total) = overview_base_items(app, layout, body);
    let fh = layout.font_h.max(1);
    let max_scroll = if total > body.h {
        usize::try_from((total - body.h).div_ceil(fh)).unwrap_or(usize::MAX)
    } else {
        0
    };
    let scroll = scroll.min(max_scroll);
    let offset = (scroll as i64).saturating_mul(fh as i64);
    let top = body.y as i64;
    let bottom = top + body.h as i64;
    items.retain_mut(|item| {
        let abs_y = top + item.y - offset;
        if item.w == 0 || item.h == 0 || abs_y < top || abs_y + item.h as i64 > bottom {
            return false;
        }
        item.y = abs_y;
        true
    });
    (Some(body), items, max_scroll)
}

#[cfg(test)]
pub(crate) fn system_visible_content_rects(app: &App, layout: &Layout, scroll: usize) -> Vec<Rect> {
    let (_, items, _) = overview_visible_items(app, layout, scroll);
    let mut rects = Vec::new();
    for item in items {
        rects.push(Rect {
            x: item.x,
            y: item.y.max(0) as u32,
            w: item.w,
            h: item.h,
        });
        if let OverviewKind::Spark {
            graph_rel_y,
            graph_h,
            ..
        } = item.kind
        {
            if graph_h > 0 {
                rects.push(Rect {
                    x: item.x,
                    y: (item.y + graph_rel_y).max(0) as u32,
                    w: item.w,
                    h: graph_h,
                });
            }
        }
    }
    rects
}

fn render_overview(app: &App, canvas: &mut Canvas, layout: &Layout, scroll: usize) {
    let theme = layout.theme;
    let (_, items, _) = overview_visible_items(app, layout, scroll);
    for item in items {
        let rect = Rect {
            x: item.x,
            y: item.y.max(0) as u32,
            w: item.w,
            h: item.h,
        };
        match item.kind {
            OverviewKind::Text(text) => {
                let max_cols = (rect.w / layout.font_w.max(1)).max(1);
                draw_text(
                    canvas,
                    layout,
                    (rect.x, rect.y),
                    max_cols,
                    &text,
                    item.fg,
                    item.bg,
                );
            }
            OverviewKind::Tile { label, value } => {
                let _ = value_tile(canvas, rect, layout.font, &theme, label, &value);
            }
            OverviewKind::Spark {
                index,
                graph_rel_y,
                graph_h,
            } => {
                let graph = Rect {
                    x: rect.x,
                    y: rect.y.saturating_add(graph_rel_y.max(0) as u32),
                    w: rect.w,
                    h: graph_h,
                };
                draw_sparkline_cell(app, canvas, layout, index, rect, graph, item.bg);
            }
            OverviewKind::MemoryBar { total, segments } => {
                let _ = segmented_bar(canvas, rect, &segments, total, &theme);
            }
        }
    }
}

/// Renders the System screen. Overview content is scrollable (drag) and only
/// items that fit wholly inside the body above the bottom nav are drawn, so no
/// row is ever clipped or drawn under the navigation band.
pub fn render(app: &mut App, canvas: &mut Canvas, layout: &Layout) {
    let theme = layout.theme;
    let content = layout.content_rect();
    if content.w == 0 || content.h == 0 {
        return;
    }
    canvas.fill_rect(content, theme.background);
    let fh = layout.font_h;
    let pad = layout.font_w / 2;
    let tab_h = layout.min_touch.max(fh).min(content.h);
    let btn_gap = layout.font_w / 2;
    let tabs = [
        ("Overview", SystemView::Overview),
        ("Diagnostics", SystemView::Diagnostics),
        ("Models", SystemView::Models),
        ("Storage", SystemView::Storage),
        ("Files", SystemView::Files),
        ("Wi-Fi", SystemView::Wifi),
        ("Context", SystemView::Context),
    ];
    let mut tabs = tabs.to_vec();
    let has_context = super::context::panel(app).is_some();
    tabs.retain(|&(_, view)| match view {
        SystemView::Context => has_context,
        SystemView::Files => app.has_files(),
        SystemView::Wifi => app.wifi.offered,
        _ => true,
    });
    let btn_w = (content
        .w
        .saturating_sub(pad.saturating_mul(2))
        .saturating_sub(btn_gap.saturating_mul((tabs.len() - 1) as u32))
        / tabs.len() as u32)
        .max(1);
    for (i, (label, view)) in tabs.iter().enumerate() {
        let rect = Rect {
            x: content
                .x
                .saturating_add(pad)
                .saturating_add((btn_w + btn_gap).saturating_mul(i as u32)),
            y: content.y.saturating_add(2),
            w: btn_w,
            h: tab_h.saturating_sub(4).max(1),
        };
        let active = app.system_view == *view;
        draw_button_clipped(canvas, layout, rect, label, active, true);
        app.hit(rect, HitAction::SystemTab(*view));
    }
    let Some(body) = system_body_rect(layout) else {
        return;
    };
    let old = clip_to(canvas, body);
    match app.system_view {
        SystemView::Overview => {
            let (_, _, max_scroll) = overview_visible_items(app, layout, app.system_scroll);
            let scroll = app.system_scroll.min(max_scroll);
            app.system_scroll = scroll;
            render_overview(app, canvas, layout, scroll);
        }
        SystemView::Diagnostics => {
            let lines = diagnostics_lines(app);
            let scroll = super::draw_text_block(
                canvas,
                layout,
                body,
                &lines,
                app.system_scroll,
                theme.text,
                theme.background,
            );
            app.system_scroll = scroll;
        }
        SystemView::Models => {
            super::models::render(app, canvas, layout, body);
        }
        SystemView::Storage => {
            super::storage::render(app, canvas, layout, body);
        }
        SystemView::Files => {
            super::files::render(app, canvas, layout, body);
        }
        SystemView::Context => {
            super::context::render(app, canvas, layout, body);
        }
        SystemView::Wifi => {
            let mut body = body;
            if layout.plan.keyboard_shown() {
                body.h = body.h.min(layout.plan.keyboard.y.saturating_sub(body.y));
            }
            super::wifi::render(app, canvas, layout, body);
        }
    }
    canvas.set_clip(old);
    if app.wifi_typing() && layout.plan.keyboard_shown() {
        canvas.fill_rect(layout.plan.keyboard, theme.surface);
        super::keyboard::render_keycaps(app.keycaps(), canvas, layout);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn overlap(a: Rect, b: Rect) -> bool {
        if a.w == 0 || a.h == 0 || b.w == 0 || b.h == 0 {
            return false;
        }
        let ax2 = a.x + a.w;
        let ay2 = a.y + a.h;
        let bx2 = b.x + b.w;
        let by2 = b.y + b.h;
        a.x < bx2 && b.x < ax2 && a.y < by2 && b.y < ay2
    }

    #[test]
    fn sparkline_cells_never_overlap_text_or_graphs() {
        for fh in [16u32, 24, 32] {
            for gap in [2u32, 4, 8] {
                for (w, h) in [
                    (200u32, 20u32),
                    (320, 40),
                    (393, 60),
                    (393, 76),
                    (393, 108),
                    (401, 128),
                    (944, 200),
                    (944, 280),
                    (944, 600),
                    (944, 940),
                    (1048, 300),
                ] {
                    for cols in [1u32, 2, 4] {
                        for count in [1usize, 2, 4] {
                            let rect = Rect { x: 5, y: 7, w, h };
                            let cells = sparkline_cells(rect, fh, gap, cols, count);
                            for (cell, graph) in &cells {
                                assert!(
                                    cell.x >= rect.x
                                        && cell.y >= rect.y
                                        && cell.x + cell.w <= rect.x + rect.w
                                        && cell.y + cell.h <= rect.y + rect.h,
                                    "cell {cell:?} escapes {rect:?}"
                                );
                                assert!(cell.h >= fh, "cell {cell:?} shorter than label");
                                assert!(cell.w >= 1);
                                if graph.h > 0 {
                                    assert!(graph.y >= cell.y + fh);
                                    assert!(graph.x >= cell.x);
                                    assert!(graph.x + graph.w <= cell.x + cell.w);
                                    assert!(graph.y + graph.h <= cell.y + cell.h);
                                }
                            }
                            for i in 0..cells.len() {
                                for j in (i + 1)..cells.len() {
                                    assert!(
                                        !overlap(cells[i].0, cells[j].0),
                                        "cells overlap {:?} vs {:?} at {w}x{h} fh={fh} cols={cols}",
                                        cells[i].0,
                                        cells[j].0
                                    );
                                    if cells[i].1.h > 0 && cells[j].1.h > 0 {
                                        assert!(
                                            !overlap(cells[i].1, cells[j].1),
                                            "graphs overlap {:?} vs {:?}",
                                            cells[i].1,
                                            cells[j].1
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn short_landscape_perf_monitor_drops_plots_instead_of_overlapping() {
        // Inner perf monitor area at 1024x768 with keyboard shown is short;
        // only plots that fit a full label row are returned.
        let short = Rect {
            x: 618,
            y: 236,
            w: 393,
            h: 76,
        };
        let cells = sparkline_cells(short, 32, 8, 1, 4);
        assert!(cells.len() <= 1);
        let tall = Rect {
            x: 1450,
            y: 120,
            w: 944,
            h: 760,
        };
        let cells = sparkline_cells(tall, 32, 8, 2, 4);
        assert_eq!(cells.len(), 4);
        for (_, graph) in cells {
            assert!(graph.h >= 32 * 3, "tall plot should be at least 3 rows");
        }
    }
}
