//! The view on the screen: input, scrolling, the keyboard and painting.

use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::vm::Node;
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, Key, Rect, TouchPhase};

use super::layout::{lay_out, Data, Editing, Hit, Metrics, Model, Page, Range, Touch};
use super::paint::{diff, draw, Dirty, Face, IRect, Kind, Op};
use super::{Action, BoxInfo, Target, TargetKind, MAX_TEXT_CHARS};
use crate::app::FontChoice;
use crate::input::hwkeys::map_key;
use crate::input::{
    min_touch_target_px, Gesture, GestureConfig, GestureRecognizer, KeyboardConfig, UiAction,
    VirtualKeyboard,
};
use crate::render::{Canvas, Theme};

/// Pixels one call of [`AppView::paint`] fills, about.
const PAINT_BUDGET: u64 = 700_000;
/// Actions kept until they are taken; more are dropped, oldest first.
const MOST_ACTIONS: usize = 64;

const GLIDE_FRAME_NS: u64 = 33_000_000;
const GLIDE_LONG_NS: u64 = 150_000_000;
const GLIDE_DECAY_NS: i64 = 400_000_000;
const GLIDE_START_PX_S: i64 = 2_000;
const GLIDE_STOP_PX_S: i64 = 80;
const GLIDE_MAX_PX_S: i64 = 6_000;

#[derive(Clone, Copy, Debug)]
struct Glide {
    region: usize,
    /// Pixels per second, positive downwards.
    velocity: i64,
    last_ns: u64,
}

/// What the finger on the screen is doing.
#[derive(Debug)]
enum Finger {
    None,
    /// Touching; on a target or not.
    Still {
        target: Option<usize>,
        /// The target looks pressed and fires if the finger lifts on it.
        armed: bool,
        x: u32,
        y: u32,
    },
    Scroll {
        region: usize,
        last_ns: u64,
        velocity: i64,
    },
    Slide {
        target: usize,
    },
    /// On the keyboard, which has its own rules.
    Keys,
    /// Nothing more comes of it.
    Spent,
}

/// An app's view on a screen.
#[derive(Debug)]
pub struct AppView {
    info: FramebufferInfo,
    area: Rect,
    theme: Theme,
    font: FontChoice,
    dpi: Option<u32>,
    metrics: Metrics,
    model: Model,
    page: Page,
    /// Scrolled by, for each key of a region.
    offsets: BTreeMap<usize, i32>,
    /// What is on the screen, in the order it is drawn, and sorted.
    ops: Vec<Op>,
    sorted: Vec<Op>,
    dirty: Dirty,
    recognizer: GestureRecognizer,
    finger: Finger,
    glide: Option<Glide>,
    editing: Editing,
    keyboard: Option<VirtualKeyboard>,
    key_slot: Option<u8>,
    /// The target chosen with a real keyboard, and what was typed for it.
    chosen: Option<usize>,
    typed: String,
    actions: Vec<Action>,
}

fn metrics(info: FramebufferInfo, font: FontChoice, dpi: Option<u32>) -> Metrics {
    let touch = min_touch_target_px(info.width, info.height, dpi).clamp(16, 400) as i32;
    let short = info.width.min(info.height);
    let face = |font, scale| Face { font, scale };
    // Small, normal, large, huge.
    let (small, big) = (
        [face(0, 1), face(0, 1), face(2, 1), face(2, 2)],
        [face(2, 1), face(1, 2), face(2, 2), face(2, 3)],
    );
    let middle = [face(1, 1), face(2, 1), face(2, 2), face(2, 3)];
    let faces = match font {
        FontChoice::Small if short >= 1000 => middle,
        FontChoice::Small => small,
        FontChoice::Large if short >= 1000 => [face(1, 2), face(2, 2), face(2, 3), face(2, 4)],
        FontChoice::Large => middle,
        FontChoice::Auto if short >= 1000 => big,
        FontChoice::Auto if info.width >= 640 && info.height >= 384 => middle,
        FontChoice::Auto => small,
    };
    Metrics {
        touch,
        margin: (touch / 6).max(4),
        gap: (touch / 10).max(2),
        faces,
    }
}

impl AppView {
    /// `area` is the part of the screen the view may draw on.
    pub fn new(
        info: FramebufferInfo,
        area: Rect,
        theme: Theme,
        font: FontChoice,
        dpi: Option<u32>,
    ) -> Self {
        let mut view = Self {
            info,
            area,
            theme,
            font,
            dpi,
            metrics: metrics(info, font, dpi),
            model: Model::default(),
            page: Page::default(),
            offsets: BTreeMap::new(),
            ops: Vec::new(),
            sorted: Vec::new(),
            dirty: Dirty::default(),
            recognizer: GestureRecognizer::new(GestureConfig::for_screen(
                info.width.min(info.height),
            )),
            finger: Finger::None,
            glide: None,
            editing: None,
            keyboard: None,
            key_slot: None,
            chosen: None,
            typed: String::new(),
            actions: Vec::new(),
        };
        view.relayout();
        view.invalidate();
        view
    }

    /// Rotation, the safe area or a keyboard of the system changed.
    pub fn set_area(&mut self, area: Rect) {
        if area == self.area {
            return;
        }
        self.area = area;
        self.drop_touch();
        self.relayout();
        self.show_field();
        self.invalidate();
    }

    /// Something else drew over the area: all of it is drawn again.
    pub fn invalidate(&mut self) {
        let screen = self.screen();
        self.dirty.clear();
        self.dirty.add(screen);
    }

    /// Takes the tree of [`applang::vm::Vm::view`]; `states` gives the value
    /// of the state with an index.
    pub fn show(&mut self, title: &str, nodes: &[Node], states: &dyn Fn(usize) -> Option<Value>) {
        // What the finger holds must still be there afterwards.
        let held = match self.finger {
            Finger::Still {
                target: Some(t), ..
            }
            | Finger::Slide { target: t } => self.page.touches.get(t).map(identity),
            _ => None,
        };
        self.model = Model::build(title, nodes, states);
        if let Some((state, cursor)) = self.editing {
            match self.input_text(state) {
                Some(text) => {
                    self.editing = Some((state, cursor.min(text.chars().count())));
                }
                None => {
                    self.editing = None;
                    self.close_keyboard();
                }
            }
        }
        self.lay_out_page();
        if let Some(held) = held {
            let found = self.page.touches.iter().position(|t| identity(t) == held);
            match (&mut self.finger, found) {
                (Finger::Still { target, .. }, Some(i)) => *target = Some(i),
                (Finger::Slide { target }, Some(i)) => *target = i,
                _ => self.finger = Finger::Spent,
            }
        }
        self.rebuild();
    }

    /// The actions since the last call, oldest first.
    pub fn take_actions(&mut self) -> Vec<Action> {
        core::mem::take(&mut self.actions)
    }

    /// Whether [`AppView::paint`] has something left to draw.
    pub fn needs_paint(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// Whether a flick is still moving the page, so [`AppView::tick`] is due.
    pub fn is_gliding(&self) -> bool {
        self.glide.is_some()
    }

    /// The field being typed into, by its state.
    pub fn editing(&self) -> Option<usize> {
        self.editing.map(|e| e.0)
    }

    /// The keys of the on-screen keyboard while it is open.
    pub fn keycaps(&self) -> &[crate::input::KeyCap] {
        self.keyboard.as_ref().map_or(&[], |k| k.keycaps())
    }

    /// Draws part of what changed and presents it. Call while
    /// [`AppView::needs_paint`] is true.
    pub fn paint(&mut self, fb: &mut dyn Framebuffer) {
        let info = fb.info();
        if info != self.info {
            self.info = info;
            self.metrics = metrics(info, self.font, self.dpi);
            self.relayout();
            self.invalidate();
        }
        let screen = self.screen();
        let mut budget = PAINT_BUDGET;
        while budget > 0 {
            let Some(piece) = self.dirty.take(budget) else {
                break;
            };
            let piece = piece.intersect(screen);
            if piece.is_empty() {
                continue;
            }
            budget = budget.saturating_sub(piece.area());
            let mut canvas = Canvas::new(fb.pixels_mut(), info);
            canvas.set_clip(piece.to_rect());
            canvas.fill_rect(piece.to_rect(), self.theme.background);
            for op in &self.ops {
                draw(&mut canvas, &self.theme, op, piece);
            }
            fb.present(piece.to_rect());
        }
    }

    pub fn input(&mut self, event: InputEvent) {
        match event {
            InputEvent::Touch {
                slot,
                phase,
                x,
                y,
                t_ns,
            } => self.touch(slot, phase, x, y, t_ns, event),
            InputEvent::Key { key, pressed, .. } => self.key(key, pressed),
        }
    }

    /// Moves a glide on and repeats a held Backspace.
    pub fn tick(&mut self, now_ns: u64) {
        self.recognizer.tick(now_ns);
        if let Some(action) = self.keyboard.as_mut().and_then(|k| k.tick(now_ns)) {
            self.edit(action);
        }
        let Some(mut glide) = self.glide else {
            return;
        };
        let elapsed = now_ns.saturating_sub(glide.last_ns);
        if elapsed < GLIDE_FRAME_NS {
            return;
        }
        let dt = elapsed.min(GLIDE_LONG_NS) as i64;
        let distance = glide.velocity * dt / 1_000_000_000;
        glide.velocity -= glide.velocity * dt / GLIDE_DECAY_NS;
        glide.last_ns = now_ns;
        let moved = self.scroll(glide.region, distance as i32);
        self.glide = (moved && glide.velocity.abs() >= GLIDE_STOP_PX_S).then_some(glide);
    }

    // ------------------------------------------------------------- queries

    /// Every place that takes touches now, those scrolled away too.
    pub fn targets(&self) -> Vec<Target> {
        let origins = self.origins();
        let top = self.page.layers;
        let mut out = Vec::new();
        for (kind, rect) in self.bar_buttons() {
            out.push(Target {
                id: usize::MAX - usize::from(kind == TargetKind::Menu),
                kind,
                label: String::new(),
                visible: rect.to_rect(),
                width: rect.w.max(0) as u32,
                height: rect.h.max(0) as u32,
            });
        }
        for (id, t) in self.page.touches.iter().enumerate() {
            let Some(region) = self.page.regions.get(t.region) else {
                continue;
            };
            if region.layer != top {
                continue;
            }
            out.push(Target {
                id,
                kind: match t.hit {
                    Hit::Press(..) => TargetKind::Button,
                    Hit::Item(..) => TargetKind::Item,
                    Hit::Input { .. } => TargetKind::Input,
                    Hit::Slider { .. } => TargetKind::Slider,
                    Hit::Toggle { .. } => TargetKind::Toggle,
                },
                label: t.label.to_string(),
                visible: self.visible(t, &origins).to_rect(),
                width: t.rect.w.max(0) as u32,
                height: t.rect.h.max(0) as u32,
            });
        }
        out
    }

    /// Scrolls until the target with this id is on the screen, as far as that
    /// can be done.
    pub fn reveal(&mut self, id: usize) {
        if let Some(t) = self.page.touches.get(id) {
            let (region, rect) = (t.region, t.rect);
            self.reveal_in(region, rect);
            self.rebuild();
        }
    }

    /// The laid out widgets, parents before their children.
    pub fn boxes(&self) -> Vec<BoxInfo> {
        // Where each region begins with every offset zero.
        let mut at: Vec<(i32, i32)> = Vec::new();
        for r in &self.page.regions {
            let base = r.parent.and_then(|p| at.get(p).copied()).unwrap_or((0, 0));
            at.push((base.0 + r.view.x, base.1 + r.view.y));
        }
        let tuple = |r: IRect| (r.x, r.y, r.w, r.h);
        self.page
            .boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                let (x, y) = at.get(b.region).copied().unwrap_or((0, 0));
                let rect = b.rect.moved(x, y);
                let inner = self
                    .page
                    .regions
                    .iter()
                    .enumerate()
                    .find(|(_, r)| r.owner == Some(i))
                    .map_or(rect, |(n, r)| {
                        let (x, y) = at.get(n).copied().unwrap_or((0, 0));
                        IRect {
                            x,
                            y,
                            w: r.view.w,
                            h: r.content_h,
                        }
                    });
                BoxInfo {
                    parent: b.parent,
                    layer: self.page.regions.get(b.region).map_or(0, |r| r.layer),
                    rect: tuple(rect),
                    inner: tuple(inner),
                }
            })
            .collect()
    }

    // ------------------------------------------------------------ geometry

    fn screen(&self) -> IRect {
        IRect::from_rect(self.area).intersect(IRect {
            x: 0,
            y: 0,
            w: self.info.width.min(1 << 20) as i32,
            h: self.info.height.min(1 << 20) as i32,
        })
    }

    fn bar(&self) -> IRect {
        let screen = self.screen();
        let h = (self.metrics.normal().ch() + 2 * self.metrics.gap)
            .max(self.metrics.touch)
            .min(screen.h / 3);
        IRect { h, ..screen }
    }

    fn bar_buttons(&self) -> [(TargetKind, IRect); 2] {
        let bar = self.bar();
        let w = self.metrics.touch.max(bar.h).min(bar.w / 3);
        let close = IRect {
            x: bar.right() - w,
            w,
            ..bar
        };
        let menu = IRect {
            x: close.x - w,
            ..close
        };
        [(TargetKind::Close, close), (TargetKind::Menu, menu)]
    }

    fn keyboard_rect(&self) -> IRect {
        if self.editing.is_none() {
            return IRect::default();
        }
        let screen = self.screen();
        let bar = self.bar();
        let cfg = self.keyboard_config();
        let want = (cfg.min_target_px as i32)
            .saturating_mul(4)
            .saturating_add(5 * self.metrics.gap);
        // At least a touch target stays for the field.
        let room = screen.h - bar.h;
        let h = want
            .min(screen.h / 2)
            .min(room - self.metrics.touch.min(room / 2));
        IRect {
            y: screen.bottom() - h.max(0),
            h: h.max(0),
            ..screen
        }
    }

    fn keyboard_config(&self) -> KeyboardConfig {
        KeyboardConfig::for_font(
            self.metrics.normal().ch() as u32,
            self.info.width,
            self.info.height,
            self.dpi,
            false,
        )
    }

    /// Between the bar and the keyboard.
    fn body(&self) -> IRect {
        let screen = self.screen();
        let bar = self.bar();
        let keys = self.keyboard_rect();
        IRect {
            y: bar.bottom(),
            h: (screen.h - bar.h - keys.h).max(0),
            ..screen
        }
    }

    /// Lays the page out again and brings offsets within bounds.
    fn lay_out_page(&mut self) {
        let body = self.body();
        let chosen = self.chosen.and_then(|i| self.page.touches.get(i));
        let chosen = chosen.map(|t| t.label.clone());
        self.page = lay_out(&self.model, self.theme, self.metrics, body, self.editing);
        // The choice stays only on the target it was made for.
        let same = |i: &usize| self.page.touches.get(*i).map(|t| &t.label) == chosen.as_ref();
        self.chosen = self.chosen.filter(same);
        if self.chosen.is_none() {
            self.typed.clear();
        }
        // Offsets of parts that are gone go too, and none stays past the end.
        let regions = &self.page.regions;
        self.offsets.retain(|key, offset| {
            let part = regions.iter().find(|r| r.key == *key);
            if let Some(r) = part {
                *offset = (*offset).min((r.content_h - r.view.h).max(0));
            }
            part.is_some()
        });
    }

    fn relayout(&mut self) {
        self.lay_out_page();
        let keys = self.keyboard_rect();
        if let Some(k) = self.keyboard.as_mut() {
            k.set_config(KeyboardConfig::for_font(
                self.metrics.normal().ch() as u32,
                self.info.width,
                self.info.height,
                self.dpi,
                false,
            ));
            k.set_rect(keys.to_rect());
        }
        self.rebuild();
    }

    fn offset(&self, region: usize) -> i32 {
        self.page
            .regions
            .get(region)
            .and_then(|r| self.offsets.get(&r.key))
            .copied()
            .unwrap_or(0)
    }

    /// For each region, where its content's corner is on the screen and what
    /// part of the screen shows it.
    fn origins(&self) -> Vec<(i32, i32, IRect)> {
        let mut out: Vec<(i32, i32, IRect)> = Vec::new();
        let body = self.body();
        for (i, r) in self.page.regions.iter().enumerate() {
            let (x, y, clip) = r
                .parent
                .and_then(|p| out.get(p).copied())
                .unwrap_or((0, 0, body));
            let view = r.view.moved(x, y);
            out.push((view.x, view.y - self.offset(i), view.intersect(clip)));
        }
        out
    }

    fn visible(&self, t: &Touch, origins: &[(i32, i32, IRect)]) -> IRect {
        origins
            .get(t.region)
            .map_or_else(IRect::default, |&(x, y, clip)| {
                t.rect.moved(x, y).intersect(clip)
            })
    }

    /// The list of ops for the screen as it now is; marks what differs.
    fn rebuild(&mut self) {
        let origins = self.origins();
        let top = self.page.layers;
        let pressed = match self.finger {
            Finger::Still {
                target: Some(t),
                armed: true,
                ..
            }
            | Finger::Slide { target: t } => Some(t),
            _ => self.chosen,
        };
        let bar_pressed = pressed.filter(|&t| t >= usize::MAX - 1);
        let face = pressed
            .and_then(|t| self.page.touches.get(t))
            .map(|t| t.face);
        let mut ops = Vec::new();
        for (i, item) in self.page.items.iter().enumerate() {
            let Some(&(x, y, clip)) = origins.get(item.region) else {
                continue;
            };
            let mut op = Op {
                rect: item.op.rect.moved(x, y),
                clip: item.op.clip.moved(x, y).intersect(clip),
                kind: item.op.kind.clone(),
            };
            if op.visible().is_empty() {
                continue;
            }
            if face == Some(i) {
                match &mut op.kind {
                    Kind::Button { bg, border, .. } => {
                        *bg = self.theme.pressed;
                        *border = self.theme.accent;
                    }
                    Kind::Fill(c) => *c = self.theme.pressed,
                    _ => {}
                }
            }
            let layer = self.page.regions.get(item.region).map_or(0, |r| r.layer);
            if layer < top {
                op.dim();
            }
            ops.push(op);
        }
        self.scroll_marks(&origins, &mut ops);
        self.bar_ops(bar_pressed, &mut ops);
        self.keyboard_ops(&mut ops);

        let mut sorted = ops.clone();
        sorted.sort_unstable();
        diff(&self.sorted, &sorted, &mut self.dirty);
        self.sorted = sorted;
        self.ops = ops;
    }

    /// A thumb at the right of each part that has more than it shows.
    fn scroll_marks(&self, origins: &[(i32, i32, IRect)], ops: &mut Vec<Op>) {
        let w = (self.metrics.margin / 2).clamp(2, 12);
        for (i, r) in self.page.regions.iter().enumerate() {
            if r.content_h <= r.view.h || r.view.h <= 0 {
                continue;
            }
            let Some(&(x, y, clip)) = origins.get(i) else {
                continue;
            };
            let top = y + self.offset(i);
            let thumb =
                ((r.view.h as i64 * r.view.h as i64 / r.content_h as i64) as i32).max(w * 2);
            let span = (r.view.h - thumb).max(0) as i64;
            let at = (self.offset(i) as i64 * span / (r.content_h - r.view.h) as i64) as i32;
            let rect = IRect {
                x: x + r.view.w - w,
                y: top + at,
                w,
                h: thumb.min(r.view.h),
            };
            ops.push(Op {
                rect,
                clip,
                kind: Kind::Fill(self.theme.text_dim),
            });
        }
    }

    fn bar_ops(&self, pressed: Option<usize>, ops: &mut Vec<Op>) {
        let bar = self.bar();
        let theme = self.theme;
        let mut push = |rect: IRect, kind| {
            ops.push(Op {
                rect,
                clip: bar,
                kind,
            });
        };
        push(bar, Kind::Fill(theme.surface));
        let line = (self.metrics.gap / 4).max(1);
        push(
            IRect {
                y: bar.bottom() - line,
                h: line,
                ..bar
            },
            Kind::Fill(theme.border),
        );
        let buttons = self.bar_buttons();
        for (i, (kind, r)) in buttons.iter().enumerate() {
            if pressed == Some(usize::MAX - i) {
                push(*r, Kind::Fill(theme.pressed));
            }
            let mark = if *kind == TargetKind::Close {
                Kind::Cross(theme.accent)
            } else {
                Kind::Menu(theme.accent)
            };
            push(*r, mark);
        }
        let face = self.metrics.normal();
        let pad = self.metrics.margin;
        let room = (buttons[1].1.x - bar.x - 2 * pad).max(0);
        let at = IRect {
            x: bar.x + pad,
            y: bar.y + (bar.h - face.ch()) / 2,
            w: room,
            h: face.ch(),
        };
        push(
            at,
            Kind::Text(Rc::from(self.model.title.as_str()), face, theme.accent),
        );
    }

    fn keyboard_ops(&self, ops: &mut Vec<Op>) {
        let Some(k) = &self.keyboard else {
            return;
        };
        let rect = self.keyboard_rect();
        ops.push(Op {
            rect,
            clip: rect,
            kind: Kind::Fill(self.theme.surface),
        });
        for cap in k.keycaps() {
            let r = IRect::from_rect(cap.rect);
            ops.push(Op {
                rect: r,
                clip: r,
                kind: Kind::Key(cap.label, cap.active),
            });
        }
    }

    // ----------------------------------------------------------- scrolling

    /// Moves the content of `region`, or of what holds it when it is at its
    /// end, down by `dy`. Whether anything moved.
    fn scroll(&mut self, region: usize, dy: i32) -> bool {
        let mut at = Some(region);
        while let Some(i) = at {
            let Some(r) = self.page.regions.get(i) else {
                break;
            };
            let most = (r.content_h - r.view.h).max(0);
            let old = self.offset(i);
            let new = old.saturating_sub(dy).clamp(0, most);
            if new != old {
                self.offsets.insert(r.key, new);
                self.rebuild();
                return true;
            }
            at = r.parent;
        }
        false
    }

    /// The innermost part of the top layer under a point.
    fn region_at(&self, x: u32, y: u32) -> Option<usize> {
        let top = self.page.layers;
        let origins = self.origins();
        self.page
            .regions
            .iter()
            .enumerate()
            .rev()
            .find(|&(i, r)| r.layer == top && origins.get(i).is_some_and(|o| o.2.contains(x, y)))
            .map(|(i, _)| i)
    }

    fn reveal_in(&mut self, region: usize, rect: IRect) {
        let mut region = region;
        let mut rect = rect;
        while let Some(&r) = self.page.regions.get(region) {
            let old = self.offset(region);
            let most = (r.content_h - r.view.h).max(0);
            let new = old.max(rect.bottom() - r.view.h).min(rect.y).clamp(0, most);
            self.offsets.insert(r.key, new);
            let Some(parent) = r.parent else {
                break;
            };
            rect = rect.moved(r.view.x, r.view.y - new);
            region = parent;
        }
    }

    // --------------------------------------------------------------- touch

    fn hit(&self, x: u32, y: u32) -> Option<usize> {
        for (i, (_, r)) in self.bar_buttons().iter().enumerate() {
            if r.contains(x, y) {
                return Some(usize::MAX - i);
            }
        }
        let top = self.page.layers;
        let origins = self.origins();
        self.page.touches.iter().position(|t| {
            self.page
                .regions
                .get(t.region)
                .is_some_and(|r| r.layer == top)
                && self.visible(t, &origins).contains(x, y)
        })
    }

    fn on_target(&self, target: usize, x: u32, y: u32) -> bool {
        if target >= usize::MAX - 1 {
            return self
                .bar_buttons()
                .get(usize::MAX - target)
                .is_some_and(|b| b.1.contains(x, y));
        }
        let origins = self.origins();
        self.page
            .touches
            .get(target)
            .is_some_and(|t| self.visible(t, &origins).contains(x, y))
    }

    fn drop_touch(&mut self) {
        self.recognizer.reset();
        self.finger = Finger::None;
        self.glide = None;
        self.key_slot = None;
        if let Some(k) = self.keyboard.as_mut() {
            k.press_cancel();
        }
    }

    fn touch(&mut self, slot: u8, phase: TouchPhase, x: u32, y: u32, t_ns: u64, ev: InputEvent) {
        if self.keyboard_touch(slot, phase, x, y, t_ns) {
            return;
        }
        if slot != 0 {
            return;
        }
        let gesture = self.recognizer.handle(ev);
        match phase {
            TouchPhase::Down => {
                if !self.recognizer.is_down() || !matches!(self.finger, Finger::None) {
                    return;
                }
                self.glide = None;
                let target = self.hit(x, y);
                self.finger = Finger::Still {
                    target,
                    armed: target.is_some(),
                    x,
                    y,
                };
                self.rebuild();
            }
            TouchPhase::Move => self.moved(x, y, t_ns, gesture),
            TouchPhase::Up => {
                let finger = core::mem::replace(&mut self.finger, Finger::None);
                match finger {
                    Finger::Still {
                        target: Some(t),
                        armed: true,
                        ..
                    } if self.on_target(t, x, y) => self.fire(t, x),
                    Finger::Scroll {
                        region,
                        velocity,
                        last_ns,
                    } => {
                        let velocity = velocity.clamp(-GLIDE_MAX_PX_S, GLIDE_MAX_PX_S);
                        // A finger that rested before lifting does not flick.
                        let flick = t_ns.saturating_sub(last_ns) < GLIDE_LONG_NS
                            && velocity.abs() >= GLIDE_START_PX_S;
                        self.glide = flick.then_some(Glide {
                            region,
                            velocity,
                            last_ns: t_ns,
                        });
                    }
                    _ => {}
                }
                self.rebuild();
            }
        }
    }

    fn moved(&mut self, x: u32, y: u32, t_ns: u64, gesture: Option<Gesture>) {
        let drag = match gesture {
            Some(Gesture::Drag { dx, dy, .. }) => Some((dx, dy)),
            _ => None,
        };
        match self.finger {
            Finger::Still {
                target,
                armed,
                x: x0,
                y: y0,
            } => {
                let inside = armed && target.is_some_and(|t| self.on_target(t, x, y));
                let Some((dx, dy)) = drag else {
                    if armed && !inside {
                        self.finger = Finger::Still {
                            target,
                            armed: false,
                            x: x0,
                            y: y0,
                        };
                        self.rebuild();
                    }
                    return;
                };
                let slider = target.filter(|&t| {
                    matches!(
                        self.page.touches.get(t).map(|t| &t.hit),
                        Some(Hit::Slider { .. })
                    )
                });
                if let Some(t) = slider.filter(|_| dx.unsigned_abs() >= dy.unsigned_abs()) {
                    self.finger = Finger::Slide { target: t };
                    self.slide(t, x);
                    self.rebuild();
                    return;
                }
                let region = self.region_at(x0, y0);
                let scrolls = region.is_some_and(|r| {
                    let mut at = Some(r);
                    while let Some(i) = at {
                        let Some(r) = self.page.regions.get(i) else {
                            break;
                        };
                        if r.content_h > r.view.h {
                            return true;
                        }
                        at = r.parent;
                    }
                    false
                });
                match region.filter(|_| scrolls && dy.unsigned_abs() >= dx.unsigned_abs()) {
                    Some(region) => {
                        self.finger = Finger::Scroll {
                            region,
                            last_ns: t_ns,
                            velocity: 0,
                        };
                        self.scroll(region, dy);
                        self.rebuild();
                    }
                    // Nothing scrolls: the press holds while on the target.
                    None => {
                        self.finger = Finger::Still {
                            target,
                            armed: inside,
                            x: x0,
                            y: y0,
                        };
                        self.rebuild();
                    }
                }
            }
            Finger::Scroll {
                region,
                last_ns,
                velocity,
            } => {
                if let Some((_, dy)) = drag {
                    let dt = t_ns.saturating_sub(last_ns).clamp(1_000_000, 1_000_000_000) as i64;
                    let now = i64::from(dy).saturating_mul(1_000_000_000) / dt;
                    self.finger = Finger::Scroll {
                        region,
                        last_ns: t_ns,
                        velocity: if velocity == 0 {
                            now
                        } else {
                            (velocity + now) / 2
                        },
                    };
                    self.scroll(region, dy);
                }
            }
            Finger::Slide { target } => {
                self.slide(target, x);
                self.rebuild();
            }
            _ => {}
        }
    }

    fn fire(&mut self, target: usize, x: u32) {
        if target >= usize::MAX - 1 {
            let action = if target == usize::MAX {
                Action::Close
            } else {
                Action::Menu
            };
            self.finish_editing();
            self.push(action);
            return;
        }
        let Some(hit) = self.page.touches.get(target).map(|t| t.hit.clone()) else {
            return;
        };
        match hit {
            Hit::Press(handler, argument) | Hit::Item(handler, argument) => {
                self.finish_editing();
                self.push(Action::Event { handler, argument });
            }
            Hit::Toggle { state, on } => {
                self.finish_editing();
                self.set_model(state, |data| {
                    if let Data::Toggle { on: o, .. } = data {
                        *o = !on;
                    }
                });
                self.push(Action::Set {
                    state,
                    value: Value::Bool(!on),
                });
                self.lay_out_page();
            }
            Hit::Slider { .. } => self.slide(target, x),
            Hit::Input { state } => {
                let end = self.input_text(state).map_or(0, |t| t.chars().count());
                self.editing = Some((state, end));
                if self.keyboard.is_none() {
                    self.keyboard = Some(VirtualKeyboard::with_config(
                        Rect::default(),
                        self.keyboard_config(),
                    ));
                }
                self.relayout();
                self.show_field();
            }
        }
    }

    fn slide(&mut self, target: usize, x: u32) {
        let origins = self.origins();
        let Some(t) = self.page.touches.get(target) else {
            return;
        };
        let Hit::Slider {
            state,
            range,
            track,
        } = t.hit
        else {
            return;
        };
        let left = origins.get(t.region).map_or(0, |o| o.0) + track.0;
        let at = (i64::from(x.min(1 << 20)) - i64::from(left)).clamp(0, i64::from(track.1));
        let span = range.max as i128 - range.min as i128;
        let value = (range.min as i128 + span * at as i128 / i128::from(track.1.max(1))) as i64;
        self.set_slider(state, range, range.snap(value));
    }

    fn set_slider(&mut self, state: usize, range: Range, value: i64) {
        let mut changed = false;
        self.set_model(state, |data| {
            if let Data::Slider { value: v, .. } = data {
                changed |= *v != value;
                *v = value;
            }
        });
        if changed {
            self.push(Action::Set {
                state,
                value: range.value(value),
            });
            self.lay_out_page();
        }
    }

    fn set_model(&mut self, state: usize, mut change: impl FnMut(&mut Data)) {
        for spec in &mut self.model.specs {
            match spec.data {
                Data::Input { state: s, .. }
                | Data::Slider { state: s, .. }
                | Data::Toggle { state: s, .. }
                    if s == state =>
                {
                    change(&mut spec.data)
                }
                _ => {}
            }
        }
    }

    fn push(&mut self, action: Action) {
        // Only the last value of a field being edited matters.
        if let (Action::Set { state, .. }, Some(Action::Set { state: last, .. })) =
            (&action, self.actions.last())
        {
            if state == last {
                self.actions.pop();
            }
        }
        if self.actions.len() >= MOST_ACTIONS {
            self.actions.remove(0);
        }
        self.actions.push(action);
    }

    // ------------------------------------------------------------- editing

    fn input_text(&self, state: usize) -> Option<Rc<str>> {
        self.model.specs.iter().find_map(|s| match &s.data {
            Data::Input {
                state: at, text, ..
            } if *at == state => Some(text.clone()),
            _ => None,
        })
    }

    /// Scrolls the field being typed into onto the screen.
    fn show_field(&mut self) {
        let Some((state, _)) = self.editing else {
            return;
        };
        let at = self.page.touches.iter().find_map(|t| match t.hit {
            Hit::Input { state: s } if s == state => Some((t.region, t.rect)),
            _ => None,
        });
        if let Some((region, rect)) = at {
            self.reveal_in(region, rect);
            self.rebuild();
        }
    }

    fn close_keyboard(&mut self) {
        self.keyboard = None;
        self.key_slot = None;
    }

    fn finish_editing(&mut self) {
        if self.editing.take().is_some() {
            self.close_keyboard();
            self.relayout();
        }
    }

    fn edit(&mut self, action: UiAction) {
        let Some((state, cursor)) = self.editing else {
            return;
        };
        match action {
            UiAction::Submit | UiAction::Back | UiAction::ToggleKeyboard => {
                self.finish_editing();
                return;
            }
            _ => {}
        }
        let Some(text) = self.input_text(state) else {
            return;
        };
        let mut chars: Vec<char> = text.chars().collect();
        let mut at = cursor.min(chars.len());
        match action {
            UiAction::Insert(c) if !c.is_control() && chars.len() < MAX_TEXT_CHARS => {
                chars.insert(at, c);
                at += 1;
            }
            UiAction::Backspace if at > 0 => {
                at -= 1;
                chars.remove(at);
            }
            UiAction::Delete if at < chars.len() => {
                chars.remove(at);
            }
            UiAction::CursorLeft => at = at.saturating_sub(1),
            UiAction::CursorRight => at = (at + 1).min(chars.len()),
            UiAction::CursorHome => at = 0,
            UiAction::CursorEnd => at = chars.len(),
            _ => return,
        }
        let new: String = chars.into_iter().collect();
        self.editing = Some((state, at));
        if *new != *text {
            let new: Rc<str> = Rc::from(new.as_str());
            self.set_model(state, |data| {
                if let Data::Input { text, .. } = data {
                    *text = new.clone();
                }
            });
            self.push(Action::Set {
                state,
                value: Value::Text(new),
            });
        }
        self.lay_out_page();
        self.show_field();
        self.rebuild();
    }

    /// Whether the touch was the keyboard's.
    fn keyboard_touch(&mut self, slot: u8, phase: TouchPhase, x: u32, y: u32, t_ns: u64) -> bool {
        let on = self.keyboard_rect().contains(x, y);
        let Some(k) = self.keyboard.as_mut() else {
            return false;
        };
        let action = match phase {
            TouchPhase::Down => {
                if !on {
                    return false;
                }
                // A second finger types the first key.
                let first = self.key_slot.take().and_then(|_| k.press_commit(t_ns));
                if k.press_start(x, y, t_ns) {
                    self.key_slot = Some(slot);
                }
                if slot == 0 {
                    self.finger = Finger::Keys;
                }
                first
            }
            TouchPhase::Move | TouchPhase::Up => {
                let mine = self.key_slot == Some(slot);
                let keys = slot == 0 && matches!(self.finger, Finger::Keys);
                if !mine && !keys {
                    return false;
                }
                let mut action = None;
                if phase == TouchPhase::Up {
                    if keys {
                        self.finger = Finger::None;
                    }
                    if mine {
                        self.key_slot = None;
                        action = k.press_end(x, y, t_ns);
                    }
                } else if mine && !k.press_move(x, y) {
                    self.key_slot = None;
                }
                action
            }
        };
        if let Some(action) = action {
            self.edit(action);
        }
        self.rebuild();
        true
    }

    /// Chooses a target by keyboard: the first whose words begin with what is
    /// typed, or with the arrows the one before or after. Enter uses it.
    fn choose(&mut self, key: Key) -> bool {
        let top = self.page.layers;
        let on_top = |t: &Touch| {
            let region = self.page.regions.get(t.region);
            region.is_some_and(|r| r.layer == top)
        };
        let all = || self.page.touches.iter().enumerate();
        let mut usable = all().filter(|(_, t)| on_top(t)).map(|(i, _)| i);
        let next = match key {
            Key::Char(c) => {
                if self.typed.len() < 64 {
                    self.typed.push(c);
                }
                let typed = self.typed.to_lowercase();
                let fits = |t: &Touch| t.label.to_lowercase().starts_with(&typed);
                let mut found = all().filter(|(_, t)| on_top(t) && fits(t));
                found.next().map(|(i, _)| i)
            }
            Key::Right => match self.chosen {
                Some(at) => usable.find(|&i| i > at).or(Some(at)),
                None => usable.next(),
            },
            Key::Left => match self.chosen {
                Some(at) => usable.take_while(|&i| i < at).last().or(Some(at)),
                None => usable.next_back(),
            },
            Key::Backspace => None,
            Key::Enter => {
                self.typed.clear();
                let Some(target) = self.chosen.take() else {
                    return true;
                };
                let x = self.page.touches.get(target).map_or(0, |t| t.rect.x);
                self.fire(target, x.max(0) as u32);
                self.rebuild();
                return true;
            }
            _ => return false,
        };
        if !matches!(key, Key::Char(_)) {
            self.typed.clear();
        }
        self.chosen = next;
        match next {
            Some(target) => self.reveal(target),
            None => self.rebuild(),
        }
        true
    }

    fn key(&mut self, key: Key, pressed: bool) {
        if pressed && self.editing.is_none() && self.choose(key) {
            return;
        }
        let Some(action) = map_key(key, pressed) else {
            return;
        };
        if self.editing.is_some() && !matches!(key, Key::VolumeUp | Key::VolumeDown) {
            // Tab and Escape end the field as Enter does.
            self.edit(action);
            return;
        }
        let body = self.body();
        let region = self
            .page
            .regions
            .iter()
            .position(|r| r.layer == self.page.layers && r.content_h > r.view.h)
            .unwrap_or(0);
        match action {
            UiAction::ScrollUp => {
                self.scroll(region, body.h / 2);
            }
            UiAction::ScrollDown => {
                self.scroll(region, -(body.h / 2));
            }
            UiAction::Back => self.push(Action::Close),
            _ => {}
        }
    }
}

/// What makes a target the same one in the next view.
fn identity(t: &Touch) -> (usize, usize, Rc<str>, core::mem::Discriminant<Hit>) {
    let label = match t.hit {
        // Their words change as they are used.
        Hit::Slider { .. } | Hit::Input { .. } => Rc::from(""),
        _ => t.label.clone(),
    };
    (t.node, t.sub, label, core::mem::discriminant(&t.hit))
}
