//! On-screen text console for boards without an accessible UART.
//!
//! Draws IBM PC 8x8 glyphs scaled 3x (24x24 cells, neon palette) onto the
//! framebuffer the boot loader left on, which the board maps Normal-NC, so no
//! cache maintenance is needed. Before [`init`], `write_str` is a no-op. The
//! board can suspend the console before a mode (e.g. TUI) takes over the whole
//! framebuffer.

#![no_std]

use core::sync::atomic::{AtomicBool, Ordering};

use platform_api::{FramebufferInfo, PixelFormat, Rect};
use tui::render::{BitmapFont, Canvas};

const LINE_CAP: usize = 86;
const FONT: BitmapFont = BitmapFont::Pc8x8x3;
const LINE_HEIGHT: u32 = 27;
const FONT_HEIGHT: u32 = 24;
// "Page margins": the POCO F3's panel has rounded corners, curved side
// edges and a centred punch-hole camera, so text stays inside a safe area.
pub const MARGIN_X: u32 = 48;
pub const MARGIN_TOP: u32 = 110;
pub const MARGIN_BOTTOM: u32 = 90;

// Neon palette (0xRRGGBB).
const BG: u32 = 0x14_0024; // dark violet
const TEXT: u32 = 0xF0_E6FF; // soft lavender
const PREFIX: u32 = 0xFF_2D95; // hot magenta "BMLLM:"
const CYAN: u32 = 0x00_E5FF;
const GREEN: u32 = 0x00_FF9C;
const YELLOW: u32 = 0xFF_D400;
const RED: u32 = 0xFF_3B5C;
const DIM: u32 = 0xA0_8CFF; // lavender-violet for platform facts

/// Characters per line at the configured font for `width` pixels.
fn columns(width: u32) -> usize {
    (((width.saturating_sub(2 * MARGIN_X)) / FONT.width()) as usize).clamp(1, LINE_CAP)
}

/// Colour for the body of a console line (after the "BMLLM: " prefix).
fn line_colour(body: &str) -> u32 {
    let has = |needle: &str| body.contains(needle);
    // Chat lines first: speaker colour only (replies may contain "FAIL" etc.).
    if body.starts_with("you>") {
        CYAN
    } else if body.starts_with("bot>") {
        GREEN
    } else if body.starts_with("==") {
        PREFIX
    } else if has("FAIL") || has("PANIC") || has("OVERFLOW") || has("WARNING") {
        RED
    } else if has("PASS") || has("DONE") || has("enumerated") || has("INIT OK") {
        GREEN
    } else if has("TIMINGS") || has("tok_s") || has("TOKENS") || has("BENCH") {
        YELLOW
    } else if body.starts_with("usb") || body.starts_with("TEXT") || has("holding") {
        CYAN
    } else if body.starts_with("alioth") {
        DIM
    } else {
        TEXT
    }
}

struct ScreenState {
    base: usize,
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
    y: u32,
    line: [u8; LINE_CAP],
    len: usize,
    /// Colour of the logical line being wrapped (continuation rows keep it).
    cont: Option<u32>,
    /// Chat speaker colour: after a `bot>` line, following plain lines (a
    /// multi-line reply) keep it until the next `you>` or `BMLLM:` line.
    speaker: Option<u32>,
    /// Characters of the unfinished row already on screen at `drawn_y`, in
    /// `drawn_colour` (lets `draw_pending` blit only appended text).
    drawn: usize,
    drawn_y: u32,
    drawn_colour: u32,
}

impl ScreenState {
    const fn new() -> Self {
        Self {
            base: 0,
            width: 0,
            height: 0,
            stride: 0,
            format: PixelFormat::Xrgb8888,
            y: MARGIN_TOP,
            line: [0; LINE_CAP],
            len: 0,
            cont: None,
            speaker: None,
            drawn: 0,
            drawn_y: 0,
            drawn_colour: 0,
        }
    }
}

static mut STATE: ScreenState = ScreenState::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static LOCK: AtomicBool = AtomicBool::new(false);

fn state_ptr() -> *mut ScreenState {
    &raw mut STATE
}

fn with_state<R>(f: impl FnOnce(&mut ScreenState) -> R) -> R {
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    // SAFETY: LOCK is held exclusively for the whole closure call and the
    // closure cannot panic/re-enter (no allocation, formatting or panicking
    // arithmetic); STATE has no other references alive while LOCK is held.
    let result = f(unsafe { &mut *state_ptr() });
    LOCK.store(false, Ordering::Release);
    result
}

/// Non-blocking variant for IRQ context: returns `None` when another writer
/// holds `LOCK` instead of spinning on a lock its own interrupted frame owns.
fn try_with_state<R>(f: impl FnOnce(&mut ScreenState) -> R) -> Option<R> {
    if LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return None;
    }
    // SAFETY: LOCK was acquired exclusively by this call for the closure
    // duration; the closure cannot panic or re-enter (same invariant as
    // `with_state`), and STATE has no other live reference while locked.
    let result = f(unsafe { &mut *state_ptr() });
    LOCK.store(false, Ordering::Release);
    Some(result)
}

fn framebuffer_slice(base: usize, len: usize) -> &'static mut [u8] {
    // SAFETY: `base..base+len` is the framebuffer that the caller of `init`
    // vouched for; callers hold LOCK and this module is the sole writer of the
    // framebuffer while ACTIVE.
    unsafe { core::slice::from_raw_parts_mut(base as *mut u8, len) }
}

fn fb_info(state: &ScreenState) -> FramebufferInfo {
    FramebufferInfo {
        width: state.width,
        height: state.height,
        stride_bytes: state.stride,
        format: state.format,
    }
}

fn clear_screen(state: &ScreenState) {
    let len = (state.stride as usize).saturating_mul(state.height as usize);
    if state.base == 0 || len == 0 {
        return;
    }
    let pixels = framebuffer_slice(state.base, len);
    let mut canvas = Canvas::new(pixels, fb_info(state));
    canvas.fill_rect(
        Rect {
            x: 0,
            y: 0,
            w: state.width,
            h: state.height,
        },
        BG,
    );
}

/// Draws one row; returns the body colour used (for wrapped continuations).
fn draw_line(state: &ScreenState, y: u32, text: &str, cont: Option<u32>) -> u32 {
    let len = (state.stride as usize).saturating_mul(state.height as usize);
    if state.base == 0 || len == 0 || y + FONT_HEIGHT > state.height {
        return TEXT;
    }
    let pixels = framebuffer_slice(state.base, len);
    let mut canvas = Canvas::new(pixels, fb_info(state));
    canvas.fill_rect(
        Rect {
            x: 0,
            y,
            w: state.width,
            h: LINE_HEIGHT,
        },
        BG,
    );
    if let Some(colour) = cont {
        canvas.blit_text(FONT, MARGIN_X, y, text, colour, BG);
        return colour;
    }
    if let Some(colour) = state.speaker {
        if !text.starts_with("BMLLM:") && !text.starts_with("you>") {
            canvas.blit_text(FONT, MARGIN_X, y, text, colour, BG);
            return colour;
        }
    }
    let (prefix, body) = match text.strip_prefix("BMLLM:") {
        Some(rest) => ("BMLLM:", rest),
        None => ("", text),
    };
    let mut x = MARGIN_X;
    if !prefix.is_empty() {
        x = canvas.blit_text(FONT, x, y, prefix, PREFIX, BG);
    }
    let colour = line_colour(body.trim_start());
    canvas.blit_text(FONT, x, y, body, colour, BG);
    colour
}

/// The page is full: move the newest half of the text rows up to the top
/// margin and blank the rest (one framebuffer copy per half page, so the
/// recent context stays readable like a terminal).
fn scroll_half_page(state: &mut ScreenState) {
    let rows = (state.y - MARGIN_TOP) / LINE_HEIGHT;
    let keep = rows / 2;
    let len = (state.stride as usize).saturating_mul(state.height as usize);
    if state.base == 0 || len == 0 || keep == 0 {
        clear_screen(state);
        state.y = MARGIN_TOP;
        return;
    }
    let stride = state.stride as usize;
    let src_y = (MARGIN_TOP + (rows - keep) * LINE_HEIGHT) as usize;
    let dst_y = MARGIN_TOP as usize;
    let bytes = (keep * LINE_HEIGHT) as usize * stride;
    let pixels = framebuffer_slice(state.base, len);
    pixels.copy_within(src_y * stride..src_y * stride + bytes, dst_y * stride);
    let new_y = MARGIN_TOP + keep * LINE_HEIGHT;
    let mut canvas = Canvas::new(pixels, fb_info(state));
    canvas.fill_rect(
        Rect {
            x: 0,
            y: new_y,
            w: state.width,
            h: state.height.saturating_sub(new_y),
        },
        BG,
    );
    state.y = new_y;
}

/// The row is full and `next` does not fit: break at the last space (word
/// wrap, like a word processor) and carry the unfinished word to the next
/// row; a single word longer than the row is hard-broken.
fn wrap_at_word(state: &mut ScreenState, next: u8) {
    let len = state.len.min(LINE_CAP);
    if next == b' ' {
        // The break falls exactly on a space: drop it.
        flush_state(state, true);
        return;
    }
    let mut carry = [0u8; LINE_CAP];
    let mut carry_len = 0usize;
    if let Some(space) = state.line[..len].iter().rposition(|&ch| ch == b' ') {
        if space > 0 {
            carry_len = len - (space + 1);
            carry[..carry_len].copy_from_slice(&state.line[space + 1..len]);
            state.len = space;
        }
    }
    flush_state(state, true);
    state.line[..carry_len].copy_from_slice(&carry[..carry_len]);
    state.len = carry_len;
    state.line[state.len] = next;
    state.len += 1;
}

/// Emits the buffered row; `wrapped` is true when the logical line continues.
fn flush_state(state: &mut ScreenState, wrapped: bool) {
    let len = state.len.min(LINE_CAP);
    let mut buf = [0u8; LINE_CAP];
    buf[..len].copy_from_slice(&state.line[..len]);
    state.len = 0;
    state.drawn = 0;
    if state.y + FONT_HEIGHT > state.height.saturating_sub(MARGIN_BOTTOM) {
        scroll_half_page(state);
    }
    let text = core::str::from_utf8(&buf[..len]).unwrap_or("");
    let colour = draw_line(state, state.y, text, state.cont);
    if state.cont.is_none() {
        if text.starts_with("bot>") {
            state.speaker = Some(colour);
        } else if text.starts_with("you>") || text.starts_with("BMLLM:") {
            state.speaker = None;
        }
    }
    state.cont = if wrapped { Some(colour) } else { None };
    state.y = state.y.saturating_add(LINE_HEIGHT);
}

/// Clears the framebuffer to the neon background and makes subsequent
/// console writes draw lines with the PC 8x8 font at 3x.
///
/// # Safety
///
/// `base` must be the start of a live, identity-mapped, Normal-NC (or
/// otherwise coherent) framebuffer region of at least
/// `info.stride_bytes * info.height` bytes that stays mapped for the kernel
/// lifetime, lies outside the heap and other kernel allocations, and is not
/// concurrently written by any other owner. `info` must describe that
/// backing range with 4 bytes per pixel (`stride_bytes >= width * 4`) and
/// non-zero geometry.
pub unsafe fn init(base: u64, info: FramebufferInfo) {
    let base = base as usize;
    let Some(len) = (info.stride_bytes as usize).checked_mul(info.height as usize) else {
        return;
    };
    let Some(width_bytes) = (info.width as usize).checked_mul(4) else {
        return;
    };
    if base == 0
        || len == 0
        || info.width == 0
        || info.height == 0
        || (info.stride_bytes as usize) < width_bytes
        || !base.is_multiple_of(4)
    {
        return;
    }
    with_state(|state| {
        state.base = base;
        state.width = info.width;
        state.height = info.height;
        state.stride = info.stride_bytes;
        state.format = info.format;
        state.y = MARGIN_TOP;
        state.len = 0;
        state.cont = None;
        state.speaker = None;
        clear_screen(state);
    });
    ACTIVE.store(true, Ordering::Release);
}

/// Stops console drawing so a full-screen mode (TUI) owns the framebuffer.
pub fn suspend() {
    ACTIVE.store(false, Ordering::Release);
    with_state(|state| {
        state.len = 0;
    });
}

/// Writes `s` to the on-screen console. The unfinished row is redrawn live
/// (streamed tokens, typed input; 0x08/0x7f erase one character) and committed at a
/// newline, word-wrap inside the page margins (41 columns at 1080 px), and scroll by clearing the screen (there is
/// no heap or framebuffer copy). Non-ASCII bytes render as '?'.
pub fn write_str(s: &str) {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    with_state(|state| write_locked(state, s));
}

/// Whether [`write_str`] goes to the screen now.
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Best-effort, non-blocking console write for IRQ context. Returns `false`
/// and drops the message if another execution context holds the screen lock
/// (the caller must not wait for that lock from an interrupt).
pub fn try_write_str(s: &str) -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    try_with_state(|state| write_locked(state, s)).is_some()
}

fn write_locked(state: &mut ScreenState, s: &str) {
    for &b in s.as_bytes() {
        if b == b'\r' {
            continue;
        }
        if b == b'\n' {
            flush_state(state, false);
            continue;
        }
        if b == 0x08 || b == 0x7f {
            state.len = state.len.saturating_sub(1);
            continue;
        }
        let c = if (0x20..=0x7e).contains(&b) { b } else { b'?' };
        if state.len >= columns(state.width) {
            wrap_at_word(state, c);
            continue;
        }
        state.line[state.len] = c;
        state.len += 1;
    }
    draw_pending(state);
}

/// Draws the unfinished row in place (without advancing), so streamed text
/// and typed input appear as they arrive rather than at the newline.
fn draw_pending(state: &mut ScreenState) {
    if state.len == 0 && state.cont.is_none() {
        return;
    }
    if state.y + FONT_HEIGHT > state.height.saturating_sub(MARGIN_BOTTOM) {
        scroll_half_page(state);
    }
    let len = state.len.min(LINE_CAP);
    let mut buf = [0u8; LINE_CAP];
    buf[..len].copy_from_slice(&state.line[..len]);
    let text = core::str::from_utf8(&buf[..len]).unwrap_or("");
    let same_row = state.drawn_y == state.y && state.drawn > 0;
    if same_row && len == state.drawn {
        return;
    }
    let colour = row_colour(state, text);
    // Append-only (typed input, streamed tokens): draw just the new
    // characters, past the 6-character "BMLLM:" prefix, when the row colour
    // has not changed. Anything else (erase, colour change, new row) redraws.
    if same_row && len > state.drawn && state.drawn >= 6 && colour == state.drawn_colour {
        let pixels = framebuffer_slice(
            state.base,
            (state.stride as usize).saturating_mul(state.height as usize),
        );
        let mut canvas = Canvas::new(pixels, fb_info(state));
        let x = MARGIN_X + state.drawn as u32 * FONT.width();
        canvas.blit_text(FONT, x, state.y, &text[state.drawn..], colour, BG);
    } else {
        draw_line(state, state.y, text, state.cont);
    }
    state.drawn = len;
    state.drawn_y = state.y;
    state.drawn_colour = colour;
}

/// Body colour `draw_line` would use for `text` on the current row.
fn row_colour(state: &ScreenState, text: &str) -> u32 {
    if let Some(colour) = state.cont {
        return colour;
    }
    if let Some(colour) = state.speaker {
        if !text.starts_with("BMLLM:") && !text.starts_with("you>") {
            return colour;
        }
    }
    line_colour(text.strip_prefix("BMLLM:").unwrap_or(text).trim_start())
}
