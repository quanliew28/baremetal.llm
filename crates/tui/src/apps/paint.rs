//! What is drawn: a list of simple shapes. A part of the screen is drawn by
//! filling it and drawing every shape that reaches into it, so drawing only
//! what changed gives the same picture as drawing all of it.

use alloc::rc::Rc;
use alloc::vec::Vec;

use platform_api::Rect;

use crate::render::font::{self, BitmapFont};
use crate::render::{Canvas, Theme};
use crate::widgets::{self, ButtonState};

/// A rectangle that may begin above or left of the screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct IRect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl IRect {
    pub fn from_rect(r: Rect) -> Self {
        let n = |v: u32| v.min(1 << 20) as i32;
        Self {
            x: n(r.x),
            y: n(r.y),
            w: n(r.w),
            h: n(r.h),
        }
    }
    pub fn right(&self) -> i32 {
        self.x.saturating_add(self.w)
    }
    pub fn bottom(&self) -> i32 {
        self.y.saturating_add(self.h)
    }
    pub fn is_empty(&self) -> bool {
        self.w <= 0 || self.h <= 0
    }
    pub fn area(&self) -> u64 {
        self.w.max(0) as u64 * self.h.max(0) as u64
    }
    pub fn moved(&self, dx: i32, dy: i32) -> Self {
        Self {
            x: self.x.saturating_add(dx),
            y: self.y.saturating_add(dy),
            ..*self
        }
    }
    pub fn intersect(&self, o: Self) -> Self {
        let x = self.x.max(o.x);
        let y = self.y.max(o.y);
        Self {
            x,
            y,
            w: (self.right().min(o.right()).saturating_sub(x)).max(0),
            h: (self.bottom().min(o.bottom()).saturating_sub(y)).max(0),
        }
    }
    pub fn union(&self, o: Self) -> Self {
        let x = self.x.min(o.x);
        let y = self.y.min(o.y);
        Self {
            x,
            y,
            w: self.right().max(o.right()).saturating_sub(x),
            h: self.bottom().max(o.bottom()).saturating_sub(y),
        }
    }
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let (x, y) = (x as i64, y as i64);
        x >= self.x as i64
            && y >= self.y as i64
            && x < self.x as i64 + self.w as i64
            && y < self.y as i64 + self.h as i64
    }
    /// The part on a screen, as the drawing code takes it.
    pub fn to_rect(self) -> Rect {
        let r = self.intersect(Self {
            x: 0,
            y: 0,
            w: i32::MAX,
            h: i32::MAX,
        });
        Rect {
            x: r.x.max(0) as u32,
            y: r.y.max(0) as u32,
            w: r.w as u32,
            h: r.h as u32,
        }
    }
}

/// One of the fonts, each pixel drawn `scale` wide and high.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Face {
    pub font: u8,
    pub scale: i32,
}

impl Face {
    pub fn bitmap(self) -> BitmapFont {
        match self.font {
            0 => BitmapFont::Spleen8x16,
            1 => BitmapFont::Spleen12x24,
            _ => BitmapFont::Spleen16x32,
        }
    }
    pub fn cw(self) -> i32 {
        self.bitmap().width() as i32 * self.scale
    }
    pub fn ch(self) -> i32 {
        self.bitmap().height() as i32 * self.scale
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Fill(u32),
    /// Color and thickness, inside the rectangle.
    Frame(u32, i32),
    /// One line from the rectangle's corner, cut with a mark if too wide.
    Text(Rc<str>, Face, u32),
    Button {
        label: Rc<str>,
        face: Face,
        fg: u32,
        bg: u32,
        border: u32,
    },
    /// Fills the circle that fits the rectangle.
    Circle(u32),
    /// Ends relative to the rectangle, thickness, color.
    Line((i32, i32), (i32, i32), i32, u32),
    /// Thousandths done, and whether it is darkened.
    Progress(u32, bool),
    /// The close cross and the menu's three bars.
    Cross(u32),
    Menu(u32),
    /// A key of the on-screen keyboard: label, pressed.
    Key(&'static str, bool),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Op {
    pub rect: IRect,
    /// Nothing is drawn outside this either.
    pub clip: IRect,
    pub kind: Kind,
}

/// The colour at half its strength.
fn half(c: u32) -> u32 {
    (c & 0xFEFEFE) >> 1
}

impl Op {
    pub fn visible(&self) -> IRect {
        self.rect.intersect(self.clip)
    }

    /// Darkens what lies behind a dialog.
    pub fn dim(&mut self) {
        match &mut self.kind {
            Kind::Fill(c)
            | Kind::Frame(c, _)
            | Kind::Text(_, _, c)
            | Kind::Circle(c)
            | Kind::Line(_, _, _, c)
            | Kind::Cross(c)
            | Kind::Menu(c) => *c = half(*c),
            Kind::Button { fg, bg, border, .. } => {
                *fg = half(*fg);
                *bg = half(*bg);
                *border = half(*border);
            }
            Kind::Progress(_, dimmed) => *dimmed = true,
            // Nothing lies over the keyboard.
            Kind::Key(..) => {}
        }
    }
}

fn fill(canvas: &mut Canvas, r: IRect, color: u32) {
    let r = r.to_rect();
    if r.w > 0 && r.h > 0 {
        canvas.fill_rect(r, color);
    }
}

/// Draws one glyph's set pixels as squares of `scale`.
fn glyph(canvas: &mut Canvas, face: Face, x: i32, y: i32, ch: char, color: u32) {
    if face.scale == 1 && x >= 0 && y >= 0 {
        canvas.blit_glyph_fg(face.bitmap(), x as u32, y as u32, ch, color);
        return;
    }
    let g = face.bitmap().glyph(ch);
    let bits = g.bitmap;
    // A glyph stored smaller than its cell is stretched over it.
    let cell_w = face.cw() * g.width_cells.max(1) as i32;
    let (gw, gh) = (bits.width.max(1) as i32, bits.height.max(1) as i32);
    let clip = IRect::from_rect(canvas.clip());
    for row in 0..gh {
        let top = y + row * face.ch() / gh;
        let bottom = y + (row + 1) * face.ch() / gh;
        if bottom <= clip.y || top >= clip.bottom() {
            continue;
        }
        let set = bits.row_bits(row as u32);
        let mut col = 0;
        while col < gw {
            let on = |c: i32| set & (1 << (gw - 1 - c)) != 0;
            if !on(col) {
                col += 1;
                continue;
            }
            let from = col;
            while col < gw && on(col) {
                col += 1;
            }
            let left = x + from * cell_w / gw;
            let right = x + col * cell_w / gw;
            fill(
                canvas,
                IRect {
                    x: left,
                    y: top,
                    w: right - left,
                    h: bottom - top,
                },
                color,
            );
        }
    }
}

/// How many characters of `text` fit `width`, and whether a mark is needed.
fn fit(text: &str, face: Face, width: i32) -> (usize, bool) {
    let room = (width / face.cw()).max(0) as usize;
    let mut used = 0;
    let mut n = 0;
    let mut before_mark = 0;
    for ch in text.chars() {
        used += font::char_cells(ch);
        if used > room {
            return (before_mark, true);
        }
        n += 1;
        if used < room {
            before_mark = n;
        }
    }
    (n, false)
}

pub fn text_width(text: &str, face: Face, width: i32) -> i32 {
    let (n, mark) = fit(text, face, width);
    let cells: usize = text.chars().take(n).map(font::char_cells).sum();
    (cells + usize::from(mark && width >= face.cw())) as i32 * face.cw()
}

fn line_of_text(canvas: &mut Canvas, r: IRect, text: &str, face: Face, color: u32) {
    let (n, mark) = fit(text, face, r.w);
    let mut x = r.x;
    let end = canvas.clip().x as i64 + canvas.clip().w as i64;
    let mark = (mark && r.w >= face.cw()).then_some('\u{2026}');
    for ch in text.chars().take(n).chain(mark) {
        if x as i64 >= end {
            break;
        }
        if font::is_zero_width(ch) {
            continue;
        }
        let w = face.cw() * font::char_cells(ch) as i32;
        if x + w > 0 {
            glyph(canvas, face, x, r.y, ch, color);
        }
        x += w;
    }
}

fn circle(canvas: &mut Canvas, r: IRect, color: u32) {
    let clip = IRect::from_rect(canvas.clip());
    let d = r.w.min(r.h) as i64;
    if d <= 0 {
        return;
    }
    // In half pixels from the centre.
    for y in r.y.max(clip.y)..r.bottom().min(clip.bottom()) {
        let dy = 2 * (y as i64 - r.y as i64) + 1 - d;
        if dy.abs() > d {
            continue;
        }
        let half = ((d * d - dy * dy) as u64).isqrt() as i64;
        let left = r.x as i64 + (d - half) / 2;
        let row = IRect {
            x: left as i32,
            y,
            w: ((half + 1) as i32).min(r.w),
            h: 1,
        };
        fill(canvas, row, color);
    }
}

/// Squares of side `t` along the line, only where the clip is.
fn line(canvas: &mut Canvas, a: (i32, i32), b: (i32, i32), t: i32, color: u32) {
    let clip = IRect::from_rect(canvas.clip());
    let steep = (b.1 as i64 - a.1 as i64).abs() > (b.0 as i64 - a.0 as i64).abs();
    let swap = |p: (i32, i32)| if steep { (p.1, p.0) } else { p };
    let (mut a, mut b) = (swap(a), swap(b));
    if a.0 > b.0 {
        core::mem::swap(&mut a, &mut b);
    }
    let (lo, hi) = if steep {
        (clip.y, clip.bottom())
    } else {
        (clip.x, clip.right())
    };
    let span = (b.0 as i64 - a.0 as i64).max(1);
    let rise = b.1 as i64 - a.1 as i64;
    for u in a.0.max(lo.saturating_sub(t))..=b.0.min(hi.saturating_add(t)) {
        let v = a.1 as i64 + (u as i64 - a.0 as i64) * rise / span;
        let (x, y) = swap((u, v as i32));
        let dot = IRect {
            x: x - t / 2,
            y: y - t / 2,
            w: t,
            h: t,
        };
        fill(canvas, dot, color);
    }
}

/// Draws `op` within `dirty`. The canvas's clip is changed.
pub fn draw(canvas: &mut Canvas, theme: &Theme, op: &Op, dirty: IRect) {
    let clip = op.visible().intersect(dirty);
    if clip.is_empty() {
        return;
    }
    canvas.set_clip(clip.to_rect());
    let r = op.rect;
    match &op.kind {
        Kind::Fill(c) => fill(canvas, r, *c),
        Kind::Frame(c, t) => {
            let t = (*t).min(r.w).min(r.h);
            fill(canvas, IRect { h: t, ..r }, *c);
            let low = IRect {
                y: r.bottom() - t,
                h: t,
                ..r
            };
            fill(canvas, low, *c);
            fill(canvas, IRect { w: t, ..r }, *c);
            let right = IRect {
                x: r.right() - t,
                w: t,
                ..r
            };
            fill(canvas, right, *c);
        }
        Kind::Text(text, face, c) => line_of_text(canvas, r, text, *face, *c),
        Kind::Button {
            label,
            face,
            fg,
            bg,
            border,
        } => {
            fill(canvas, r, *border);
            let t = 1 + r.h / 160;
            let inner = IRect {
                x: r.x + t,
                y: r.y + t,
                w: r.w - 2 * t,
                h: r.h - 2 * t,
            };
            fill(canvas, inner, *bg);
            // A narrow button takes a smaller font before it cuts.
            let mut face = *face;
            while text_width(label, face, i32::MAX) > inner.w {
                if face.scale > 1 {
                    face.scale -= 1;
                } else if face.font > 0 {
                    face.font -= 1;
                } else {
                    break;
                }
            }
            let w = text_width(label, face, inner.w);
            let at = IRect {
                x: r.x + (r.w - w) / 2,
                y: r.y + (r.h - face.ch()) / 2,
                w: inner.w,
                h: face.ch(),
            };
            line_of_text(canvas, at, label, face, *fg);
        }
        Kind::Circle(c) => circle(canvas, r, *c),
        Kind::Line(a, b, t, c) => line(
            canvas,
            (r.x + a.0, r.y + a.1),
            (r.x + b.0, r.y + b.1),
            *t,
            *c,
        ),
        Kind::Progress(permille, dimmed) => {
            let mut theme = *theme;
            if *dimmed {
                theme.surface = half(theme.surface);
                theme.accent = half(theme.accent);
            }
            widgets::progress_bar(canvas, r.to_rect(), u64::from(*permille), 1000, &theme);
        }
        Kind::Cross(c) => {
            let s = r.w.min(r.h) / 3;
            let (x, y) = (r.x + (r.w - s) / 2, r.y + (r.h - s) / 2);
            let t = (s / 7).max(2);
            line(canvas, (x, y), (x + s, y + s), t, *c);
            line(canvas, (x + s, y), (x, y + s), t, *c);
        }
        Kind::Menu(c) => {
            let s = r.w.min(r.h) / 3;
            let (x, y) = (r.x + (r.w - s) / 2, r.y + (r.h - s) / 2);
            let t = (s / 7).max(2);
            for i in 0..3 {
                let bar = IRect {
                    x,
                    y: y + i * (s - t) / 2,
                    w: s,
                    h: t,
                };
                fill(canvas, bar, *c);
            }
        }
        Kind::Key(label, pressed) => {
            let state = if *pressed {
                ButtonState::Pressed
            } else {
                ButtonState::Normal
            };
            widgets::button(
                canvas,
                r.to_rect(),
                BitmapFont::Spleen8x16,
                theme,
                "",
                state,
            );
            // The biggest font the key has room for.
            // Words are all written one size under single characters.
            let biggest = usize::from(label.len() > 1);
            let face = [(2, 2), (2, 1), (1, 1), (0, 1)]
                .into_iter()
                .skip(biggest)
                .map(|(font, scale)| Face { font, scale })
                .find(|f| r.h >= f.ch() * 3 / 2 && text_width(label, *f, i32::MAX) + f.cw() <= r.w)
                .unwrap_or(Face { font: 0, scale: 1 });
            let w = text_width(label, face, r.w);
            let at = IRect {
                x: r.x + (r.w - w) / 2,
                y: r.y + (r.h - face.ch()) / 2,
                w: r.w,
                h: face.ch(),
            };
            let color = if *pressed { theme.accent } else { theme.text };
            line_of_text(canvas, at, label, face, color);
        }
    }
}

/// The parts of the screen still to be drawn.
#[derive(Clone, Debug, Default)]
pub struct Dirty {
    rects: Vec<IRect>,
}

/// Rectangles kept apart before they are joined.
const MOST_RECTS: usize = 24;

impl Dirty {
    pub fn add(&mut self, r: IRect) {
        if r.is_empty() {
            return;
        }
        let mut r = r;
        // Join what overlaps, so that nothing is drawn twice.
        while let Some(i) = self.rects.iter().position(|o| !o.intersect(r).is_empty()) {
            r = r.union(self.rects.swap_remove(i));
        }
        if self.rects.len() >= MOST_RECTS {
            let grow = |o: &IRect| o.union(r).area() - o.area();
            if let Some(i) = (0..self.rects.len()).min_by_key(|&i| grow(&self.rects[i])) {
                let other = self.rects.swap_remove(i);
                self.add(r.union(other));
                return;
            }
        }
        self.rects.push(r);
    }

    pub fn is_empty(&self) -> bool {
        self.rects.is_empty()
    }

    pub fn clear(&mut self) {
        self.rects.clear();
    }

    /// Takes a piece of at most `pixels` pixels (a row at least).
    pub fn take(&mut self, pixels: u64) -> Option<IRect> {
        let r = self.rects.pop()?;
        let rows = (pixels / r.w.max(1) as u64).clamp(1, i32::MAX as u64) as i32;
        if rows >= r.h {
            return Some(r);
        }
        self.rects.push(IRect {
            y: r.y + rows,
            h: r.h - rows,
            ..r
        });
        Some(IRect { h: rows, ..r })
    }
}

/// Marks what differs between two sorted lists of ops.
pub fn diff(old: &[Op], new: &[Op], dirty: &mut Dirty) {
    let (mut i, mut j) = (0, 0);
    loop {
        match (old.get(i), new.get(j)) {
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            (Some(a), Some(b)) if a < b => {
                dirty.add(a.visible());
                i += 1;
            }
            (_, Some(b)) => {
                dirty.add(b.visible());
                j += 1;
            }
            (Some(a), None) => {
                dirty.add(a.visible());
                i += 1;
            }
            (None, None) => break,
        }
    }
}
