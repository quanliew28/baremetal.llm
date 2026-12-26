//! From a tree of nodes to places on a page. [`Model`] is a bounded copy of the
//! tree with every argument read; [`lay_out`] gives it places.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use applang::vm::Node;
use applang::widgets::Widget;
use applang::Value;

use super::paint::{Face, IRect, Kind, Op};
use super::{MAX_COLUMNS, MAX_DEPTH, MAX_ENTRIES, MAX_NODES, MAX_TEXT_CHARS};
use crate::render::wrap::wrap_line;
use crate::render::Theme;

/// Characters of all texts of one view together.
const TEXT_BUDGET: usize = 64 * 1024;
/// List items, buttons and table rows of one view together.
const ENTRY_BUDGET: usize = 1024;
/// Wrapped lines of one view together.
const LINE_BUDGET: usize = 2048;
/// Numbers are kept in millionths.
pub const ONE: i64 = 1_000_000;

type Words = Rc<str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Size {
    Small,
    Normal,
    Large,
    Huge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tint {
    Plain,
    Accent,
    Good,
    Warn,
    Bad,
    Dim,
}

impl Tint {
    pub fn color(self, theme: &Theme) -> u32 {
        match self {
            Self::Plain => theme.text,
            Self::Accent => theme.accent,
            Self::Good => theme.graph_line,
            Self::Warn => theme.warning,
            Self::Bad => theme.error,
            Self::Dim => theme.text_dim,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub label: Words,
    pub value: Value,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub min: i64,
    pub max: i64,
    pub step: i64,
    /// Values are given as whole numbers.
    pub whole: bool,
}

impl Range {
    /// The step nearest to `value`, within the bounds.
    pub fn snap(&self, value: i64) -> i64 {
        let (min, max, step) = (self.min as i128, self.max as i128, self.step as i128);
        let off = (value as i128).clamp(min, max) - min;
        let k = (off + step / 2) / step;
        let snapped = (min + k * step).min(max);
        // The upper bound is reachable even between two steps.
        let v = if (max - min - off) * 2 < (snapped - min - off).abs() * 2 {
            max
        } else {
            snapped
        };
        v as i64
    }
    pub fn value(&self, v: i64) -> Value {
        if self.whole {
            Value::Int(v / ONE)
        } else {
            Value::Float(v as f64 / ONE as f64)
        }
    }
}

#[derive(Clone, Debug)]
pub enum Data {
    Text(Words, Size, Tint),
    Title(Words),
    Button(Entry, u16, Option<Size>, Tint),
    Buttons(Vec<Entry>, u16, Option<Size>, Tint),
    Input {
        state: usize,
        text: Words,
        hint: Words,
    },
    Slider {
        state: usize,
        range: Range,
        value: i64,
    },
    Toggle {
        state: usize,
        label: Words,
        on: bool,
    },
    List(Vec<Entry>, Option<u16>),
    Table(Vec<Vec<Words>>),
    Progress(u32),
    Chart(Vec<i64>, bool),
    Gap,
    Row,
    Column,
    Grid(u32),
    Card(Option<Words>),
    Scroll,
    Dialog(Option<Words>),
    Canvas(i64),
    Line([i64; 4], Tint),
    Rect([i64; 4], Tint),
    Circle([i64; 3], Tint),
    Label([i64; 2], Words, Tint),
    Bad(String),
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub data: Data,
    pub children: Vec<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Model {
    pub title: String,
    pub specs: Vec<Spec>,
    pub roots: Vec<usize>,
    /// Widgets or entries were left out.
    pub cut: bool,
}

struct Builder<'a> {
    model: Model,
    states: &'a dyn Fn(usize) -> Option<Value>,
    chars: usize,
    entries: usize,
}

fn number(value: &Value) -> Option<i64> {
    match value {
        Value::Int(n) => Some(n.saturating_mul(ONE)),
        // `as` saturates.
        Value::Float(f) if !f.is_nan() => Some((f * ONE as f64) as i64),
        _ => None,
    }
}

fn index(value: &Value) -> Option<usize> {
    match value {
        Value::Int(n) => usize::try_from(*n).ok(),
        _ => None,
    }
}

/// At most `limit` characters, and a word that there were more.
fn shortened(text: &Words, limit: usize) -> Words {
    match text.char_indices().nth(limit) {
        None => text.clone(),
        Some((end, _)) => {
            let mut s = String::from(text.get(..end).unwrap_or(""));
            s.push_str(" [cut]");
            Rc::from(s.as_str())
        }
    }
}

impl Builder<'_> {
    fn cut_text(&mut self, text: &str) -> Words {
        let limit = MAX_TEXT_CHARS.min(self.chars);
        match text.char_indices().nth(limit) {
            None => {
                self.chars -= text.chars().count();
                Rc::from(text)
            }
            Some(_) => {
                self.chars -= limit;
                shortened(&Rc::from(text), limit)
            }
        }
    }

    fn words(&mut self, value: &Value) -> Words {
        match value {
            Value::Text(t) => self.cut_text(t),
            Value::Int(n) => self.cut_text(&n.to_string()),
            Value::Bool(b) => self.cut_text(if *b { "true" } else { "false" }),
            _ => {
                let s = value.show(MAX_TEXT_CHARS * 4);
                self.cut_text(&s)
            }
        }
    }

    fn entry(&mut self) -> bool {
        match self.entries.checked_sub(1) {
            Some(n) => {
                self.entries = n;
                true
            }
            None => {
                self.model.cut = true;
                false
            }
        }
    }

    fn entries(&mut self, items: &[Value], value_is_label: bool) -> Vec<Entry> {
        let mut out = Vec::new();
        for (i, item) in items.iter().enumerate() {
            if i >= MAX_ENTRIES || !self.entry() {
                self.model.cut = true;
                break;
            }
            let label = self.words(item);
            let value = match item {
                Value::Text(_) => Value::Text(label.clone()),
                _ if value_is_label => Value::Text(label.clone()),
                _ => item.clone(),
            };
            out.push(Entry { label, value });
        }
        out
    }

    fn state(&self, arg: &Value) -> Option<(usize, Value)> {
        let i = index(arg)?;
        Some((i, (self.states)(i)?))
    }

    fn size(arg: &Value) -> Option<Option<Size>> {
        match arg {
            Value::None => Some(None),
            Value::Text(t) => match &**t {
                "small" => Some(Some(Size::Small)),
                "normal" => Some(Some(Size::Normal)),
                "large" => Some(Some(Size::Large)),
                "huge" => Some(Some(Size::Huge)),
                _ => None,
            },
            _ => None,
        }
    }

    fn tint(arg: &Value) -> Option<Tint> {
        match arg {
            Value::None => Some(Tint::Plain),
            Value::Text(t) => match &**t {
                "accent" => Some(Tint::Accent),
                "good" => Some(Tint::Good),
                "warn" => Some(Tint::Warn),
                "bad" => Some(Tint::Bad),
                "dim" => Some(Tint::Dim),
                _ => None,
            },
            _ => None,
        }
    }

    fn title_of(&mut self, arg: &Value) -> Option<Words> {
        match arg {
            Value::None => None,
            v => Some(self.words(v)),
        }
    }

    /// `Err` is what is wrong, after the widget's name.
    fn data(&mut self, node: &Node) -> Result<Data, &'static str> {
        const NONE: Value = Value::None;
        let a = |i: usize| node.args.get(i).unwrap_or(&NONE);
        let size = |v| Self::size(v).ok_or("size is small, normal, large or huge");
        let tint = |v| Self::tint(v).ok_or("color is accent, good, warn, bad or dim");
        let handler = |v| {
            index(v)
                .and_then(|i| u16::try_from(i).ok())
                .ok_or("needs an event")
        };
        let num = |v| number(v).ok_or("needs numbers");
        Ok(match node.widget {
            Widget::Text => Data::Text(
                self.words(a(0)),
                size(a(1))?.unwrap_or(Size::Normal),
                tint(a(2))?,
            ),
            Widget::Title => Data::Title(self.words(a(0))),
            Widget::Button => {
                let h = handler(a(1))?;
                let (s, c) = (size(a(2))?, tint(a(3))?);
                if !self.entry() {
                    return Err("is one button too many");
                }
                let label = self.words(a(0));
                let value = Value::Text(label.clone());
                Data::Button(Entry { label, value }, h, s, c)
            }
            Widget::Buttons => {
                let h = handler(a(1))?;
                let (s, c) = (size(a(2))?, tint(a(3))?);
                let entries = match a(0) {
                    Value::Text(t) => {
                        let words: Vec<Value> = t
                            .split_whitespace()
                            .take(MAX_ENTRIES + 1)
                            .map(Value::text)
                            .collect();
                        self.entries(&words, true)
                    }
                    Value::List(l) => self.entries(l, true),
                    _ => return Err("needs a text or a list"),
                };
                Data::Buttons(entries, h, s, c)
            }
            Widget::Input => {
                let (state, value) = self.state(a(0)).ok_or("needs a state")?;
                let text = match value {
                    Value::None => Rc::from(""),
                    // Whole, since what is typed changes the value itself.
                    Value::Text(t) => t,
                    v => self.words(&v),
                };
                let hint = match a(1) {
                    Value::None => Rc::from(""),
                    v => self.words(v),
                };
                Data::Input { state, text, hint }
            }
            Widget::Slider => {
                let (state, value) = self.state(a(0)).ok_or("needs a state")?;
                let min = num(a(1))?;
                let max = num(a(2))?;
                if min >= max {
                    return Err("needs a low bound under the high one");
                }
                let whole = matches!(a(1), Value::Int(_))
                    && matches!(a(2), Value::Int(_))
                    && matches!(a(3), Value::Int(_) | Value::None);
                let step = match a(3) {
                    Value::None if whole => ONE,
                    Value::None => (((max as i128 - min as i128) / 100) as i64).max(1),
                    v => num(v)?,
                };
                if step <= 0 {
                    return Err("needs a step above 0");
                }
                let range = Range {
                    min,
                    max,
                    step,
                    whole,
                };
                Data::Slider {
                    state,
                    range,
                    value: num(&value)?.clamp(min, max),
                }
            }
            Widget::Toggle => {
                let (state, value) = self.state(a(0)).ok_or("needs a state")?;
                Data::Toggle {
                    state,
                    label: self.words(a(1)),
                    on: value.is_true(),
                }
            }
            Widget::List => {
                let Value::List(l) = a(0) else {
                    return Err("needs a list");
                };
                let h = match a(1) {
                    Value::None => None,
                    v => Some(handler(v)?),
                };
                Data::List(self.entries(l, false), h)
            }
            Widget::Table => {
                let Value::List(l) = a(0) else {
                    return Err("needs a list of lists");
                };
                let mut rows = Vec::new();
                for (i, row) in l.iter().enumerate() {
                    if i >= MAX_ENTRIES || !self.entry() {
                        self.model.cut = true;
                        break;
                    }
                    let cells = match row {
                        Value::List(cells) => cells.as_slice(),
                        _ => return Err("needs a list of lists"),
                    };
                    self.model.cut |= cells.len() > MAX_COLUMNS;
                    rows.push(
                        cells
                            .iter()
                            .take(MAX_COLUMNS)
                            .map(|c| self.words(c))
                            .collect(),
                    );
                }
                Data::Table(rows)
            }
            Widget::Progress => {
                let v = num(a(0))?.clamp(0, ONE);
                Data::Progress((v / (ONE / 1000)) as u32)
            }
            Widget::Chart => {
                let Value::List(l) = a(0) else {
                    return Err("needs a list of numbers");
                };
                let bar = match a(1) {
                    Value::None => false,
                    Value::Text(t) if &**t == "line" => false,
                    Value::Text(t) if &**t == "bar" => true,
                    _ => return Err("kind is line or bar"),
                };
                self.model.cut |= l.len() > MAX_NODES;
                let values = l
                    .iter()
                    .take(MAX_NODES)
                    .map(|v| number(v).ok_or("needs a list of numbers"))
                    .collect::<Result<_, _>>()?;
                Data::Chart(values, bar)
            }
            Widget::Gap => Data::Gap,
            Widget::Row => Data::Row,
            Widget::Column => Data::Column,
            Widget::Grid => match a(0) {
                Value::Int(n) if *n >= 1 => Data::Grid((*n).min(12) as u32),
                _ => return Err("needs a number of columns"),
            },
            Widget::Card => Data::Card(self.title_of(a(0))),
            Widget::Scroll => Data::Scroll,
            Widget::Dialog => Data::Dialog(self.title_of(a(1))),
            Widget::Canvas => {
                let h = num(a(0))?;
                if h <= 0 {
                    return Err("needs a height above 0");
                }
                Data::Canvas(h.min(10_000 * ONE))
            }
            Widget::Line => Data::Line(
                [num(a(0))?, num(a(1))?, num(a(2))?, num(a(3))?],
                tint(a(4))?,
            ),
            Widget::Rect => Data::Rect(
                [num(a(0))?, num(a(1))?, num(a(2))?, num(a(3))?],
                tint(a(4))?,
            ),
            Widget::Circle => Data::Circle([num(a(0))?, num(a(1))?, num(a(2))?], tint(a(3))?),
            Widget::Label => {
                let at = [num(a(0))?, num(a(1))?];
                Data::Label(at, self.words(a(2)), tint(a(3))?)
            }
        })
    }

    /// `None`: the node was cut, or is a dialog whose condition does not hold.
    fn add(&mut self, node: &Node, depth: usize, in_canvas: bool) -> Option<usize> {
        if node.widget == Widget::Dialog && !node.args.first().is_some_and(Value::is_true) {
            return None;
        }
        if self.model.specs.len() >= MAX_NODES {
            self.model.cut = true;
            return None;
        }
        let shape = matches!(
            node.widget,
            Widget::Line | Widget::Rect | Widget::Circle | Widget::Label
        );
        let data = if depth >= MAX_DEPTH {
            Err("is nested too deep")
        } else if shape != in_canvas {
            Err(if shape {
                "belongs in a canvas"
            } else {
                "cannot be in a canvas"
            })
        } else {
            self.data(node)
        };
        let data = data.unwrap_or_else(|why| {
            let name = applang::widgets::WIDGETS
                .get(node.widget as usize)
                .map_or("widget", |w| w.name);
            Data::Bad(format!("{name} {why}"))
        });
        let holds = matches!(
            data,
            Data::Row
                | Data::Column
                | Data::Grid(_)
                | Data::Card(_)
                | Data::Scroll
                | Data::Dialog(_)
                | Data::Canvas(_)
        );
        let canvas = matches!(data, Data::Canvas(_));
        let at = self.model.specs.len();
        self.model.specs.push(Spec {
            data,
            children: Vec::new(),
        });
        if holds {
            let mut children = Vec::new();
            for child in &node.children {
                if self.model.specs.len() >= MAX_NODES {
                    self.model.cut = true;
                    break;
                }
                children.extend(self.add(child, depth + 1, canvas));
            }
            if let Some(spec) = self.model.specs.get_mut(at) {
                spec.children = children;
            }
        }
        Some(at)
    }
}

impl Model {
    pub fn build(title: &str, nodes: &[Node], states: &dyn Fn(usize) -> Option<Value>) -> Self {
        let mut b = Builder {
            model: Model::default(),
            states,
            chars: TEXT_BUDGET,
            entries: ENTRY_BUDGET,
        };
        b.model.title = title.chars().take(128).collect();
        for node in nodes {
            if b.model.specs.len() >= MAX_NODES {
                b.model.cut = true;
                break;
            }
            let at = b.add(node, 0, false);
            b.model.roots.extend(at);
        }
        b.model
    }
}

/// The measures everything is placed by.
#[derive(Clone, Copy, Debug)]
pub struct Metrics {
    /// Smallest touch target.
    pub touch: i32,
    pub margin: i32,
    pub gap: i32,
    pub faces: [Face; 4],
}

impl Metrics {
    pub fn face(&self, size: Size) -> Face {
        self.faces[size as usize]
    }
    pub fn normal(&self) -> Face {
        self.face(Size::Normal)
    }
}

/// What a touch on a place does.
#[derive(Clone, Debug)]
pub enum Hit {
    Press(u16, Value),
    Item(u16, Value),
    Input {
        state: usize,
    },
    Slider {
        state: usize,
        range: Range,
        /// Where the track begins and how long it is, in page coordinates.
        track: (i32, i32),
    },
    Toggle {
        state: usize,
        on: bool,
    },
}

#[derive(Clone, Debug)]
pub struct Touch {
    pub region: usize,
    pub rect: IRect,
    pub node: usize,
    pub sub: usize,
    pub hit: Hit,
    pub label: Words,
    /// The item drawn pressed.
    pub face: usize,
}

/// A part that scrolls by itself. Region 0 is the page; a dialog's has no
/// parent either.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub parent: Option<usize>,
    /// In the parent, or on the screen.
    pub view: IRect,
    pub content_h: i32,
    /// Keeps the offset from one view to the next.
    pub key: usize,
    /// 0 is the page, each dialog one more.
    pub layer: usize,
    /// The box it is, in `boxes`.
    pub owner: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub parent: Option<usize>,
    pub region: usize,
    pub rect: IRect,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub region: usize,
    pub op: Op,
}

#[derive(Clone, Debug, Default)]
pub struct Page {
    pub regions: Vec<Region>,
    pub items: Vec<Item>,
    pub touches: Vec<Touch>,
    pub boxes: Vec<Placed>,
    /// Behind each dialog: the layer, and its panel.
    pub layers: usize,
}

/// The input being typed into, and where the cursor is in characters.
pub type Editing = Option<(usize, usize)>;

#[derive(Clone, Copy)]
struct At {
    region: usize,
    parent: Option<usize>,
    /// Tallest a control or a scrolling part may be, so that it can be
    /// scrolled wholly into view.
    max_h: i32,
    /// Keypads grow, or shrink, by this much a row.
    stretch: i32,
}

/// A child, or one button of a `buttons`.
#[derive(Clone, Copy)]
struct Unit {
    node: usize,
    sub: Option<usize>,
}

struct Layouter<'a> {
    model: &'a Model,
    theme: Theme,
    m: Metrics,
    editing: Editing,
    page: Page,
    lines: usize,
    grid_rows: i32,
    dialogs: VecDeque<usize>,
}

fn max_part(viewport: i32, touch: i32) -> i32 {
    (viewport / 3 * 2).max(touch * 2).min(viewport).max(1)
}

fn cells(text: &str) -> i32 {
    text.chars()
        .take(MAX_TEXT_CHARS)
        .map(crate::render::font::char_cells)
        .sum::<usize>() as i32
}

impl Layouter<'_> {
    fn op(&mut self, at: At, rect: IRect, clip: IRect, kind: Kind) -> usize {
        self.page.items.push(Item {
            region: at.region,
            op: Op { rect, clip, kind },
        });
        self.page.items.len() - 1
    }

    fn fill(&mut self, at: At, rect: IRect, color: u32) -> usize {
        self.op(at, rect, rect, Kind::Fill(color))
    }

    fn frame(&mut self, at: At, rect: IRect, color: u32) {
        self.op(at, rect, rect, Kind::Frame(color, 1 + self.m.touch / 64));
    }

    /// One line, cut to the width of `rect` when it is drawn.
    fn line(&mut self, at: At, rect: IRect, text: Words, face: Face, color: u32) {
        let rect = IRect {
            w: rect.w.min(cells(&text).saturating_mul(face.cw())),
            ..rect
        };
        self.op(at, rect, rect, Kind::Text(text, face, color));
    }

    fn wrap(&mut self, text: &str, face: Face, w: i32, most: usize) -> Vec<Words> {
        let cols = (w / face.cw()).max(1) as usize;
        let most = most.min(self.lines);
        let mut out: Vec<Words> = Vec::new();
        let mut cut = false;
        for part in text.split('\n') {
            if out.len() >= most {
                cut = true;
                break;
            }
            wrap_line(part, cols, |l| {
                if out.len() < most {
                    out.push(Rc::from(l));
                } else {
                    cut = true;
                }
            });
        }
        if cut {
            if let Some(last) = out.last_mut() {
                let keep: String = last.chars().take(cols.saturating_sub(1)).collect();
                *last = Rc::from(format!("{keep}\u{2026}").as_str());
            }
        }
        self.lines -= out.len();
        out
    }

    /// Wrapped text from `y` down; its height.
    fn paragraph(
        &mut self,
        at: At,
        (x, y, w): (i32, i32, i32),
        text: &str,
        face: Face,
        color: u32,
    ) -> i32 {
        let lines = self.wrap(text, face, w, usize::MAX);
        let mut h = 0;
        for l in lines {
            let r = IRect {
                x,
                y: y + h,
                w,
                h: face.ch(),
            };
            self.line(at, r, l, face, color);
            h += face.ch();
        }
        h
    }

    /// A grid's button takes the large font if its words fit the cell, and
    /// the biggest if the label is short and the cell is big.
    fn button_face(&self, size: Option<Size>, label: &str, cell: Option<(i32, i32)>) -> Face {
        if let Some(size) = size {
            return self.m.face(size);
        }
        let Some((w, h)) = cell else {
            return self.m.normal();
        };
        let fits = |f: Face| cells(label).saturating_mul(f.cw()) + 4 * self.m.gap <= w;
        let (large, huge) = (self.m.face(Size::Large), self.m.face(Size::Huge));
        if cells(label) <= 2 && fits(huge) && h >= huge.ch() * 5 / 2 {
            huge
        } else if fits(large) && h >= large.ch() + self.m.gap {
            large
        } else {
            self.m.normal()
        }
    }

    fn button_h(&self, at: At, face: Face) -> i32 {
        (face.ch() + 2 * self.m.gap).max(self.m.touch).min(at.max_h)
    }

    /// The width a node would like.
    fn natural(&self, unit: Unit, depth: usize) -> i32 {
        const WIDE: i32 = 4000;
        let Some(spec) = self.model.specs.get(unit.node) else {
            return 0;
        };
        let pad = 2 * self.m.gap;
        let n = self.m.normal();
        let text = |t: &str, f: Face| {
            t.split('\n')
                .map(|l| cells(l).saturating_mul(f.cw()))
                .max()
                .unwrap_or(0)
                .min(WIDE)
        };
        let button = |e: &Entry, s: Option<Size>| {
            (text(&e.label, self.button_face(s, &e.label, None)) + 2 * pad).max(self.m.touch)
        };
        let children = || {
            spec.children.iter().map(|&node| {
                if depth >= MAX_DEPTH {
                    0
                } else {
                    self.natural(Unit { node, sub: None }, depth + 1)
                }
            })
        };
        let sum = || children().fold(0i32, |a, b| a.saturating_add(b + self.m.gap).min(WIDE));
        let widest = || children().max().unwrap_or(0);
        match &spec.data {
            Data::Text(t, s, _) => text(t, self.m.face(*s)),
            Data::Title(t) => text(t, self.m.face(Size::Large)),
            Data::Button(e, _, s, _) => button(e, *s),
            Data::Buttons(es, _, s, _) => match unit.sub.and_then(|i| es.get(i)) {
                Some(e) => button(e, *s),
                None => es
                    .iter()
                    .fold(0, |a: i32, e| (a + button(e, *s) + self.m.gap).min(WIDE)),
            },
            Data::Toggle { label, .. } => text(label, n) + 2 * self.m.touch + 2 * pad,
            Data::List(es, _) => es
                .iter()
                .map(|e| text(&e.label, n) + pad)
                .max()
                .unwrap_or(0),
            Data::Table(rows) => rows
                .iter()
                .map(|r| {
                    r.iter()
                        .fold(0, |a: i32, c| (a + text(c, n) + pad).min(WIDE))
                })
                .max()
                .unwrap_or(0),
            Data::Input { .. } | Data::Slider { .. } | Data::Progress(_) => n.cw() * 24,
            Data::Chart(..) | Data::Canvas(_) => WIDE,
            Data::Row => sum(),
            Data::Grid(c) => widest()
                .saturating_add(self.m.gap)
                .saturating_mul(*c as i32),
            Data::Column | Data::Scroll => widest(),
            Data::Card(title) => widest()
                .max(title.as_ref().map_or(0, |t| text(t, n)))
                .saturating_add(2 * pad),
            Data::Gap | Data::Dialog(_) => 0,
            Data::Bad(why) => text(why, n) + pad,
            Data::Line(..) | Data::Rect(..) | Data::Circle(..) | Data::Label(..) => 0,
        }
        .min(WIDE)
    }

    fn units(&mut self, children: &[usize]) -> Vec<Unit> {
        let mut out = Vec::new();
        for &node in children {
            match self.model.specs.get(node).map(|s| &s.data) {
                Some(Data::Dialog(_)) => self.dialogs.push_back(node),
                Some(Data::Buttons(es, ..)) => {
                    out.extend((0..es.len()).map(|i| Unit { node, sub: Some(i) }))
                }
                Some(_) => out.push(Unit { node, sub: None }),
                None => {}
            }
        }
        out
    }

    fn button(
        &mut self,
        at: At,
        (x, y, w): (i32, i32, i32),
        unit: Unit,
        in_grid: Option<i32>,
    ) -> Option<i32> {
        let model = self.model;
        let (entry, handler, size, tint) = match &model.specs.get(unit.node)?.data {
            Data::Button(e, h, s, c) => (e, *h, *s, *c),
            Data::Buttons(es, h, s, c) => (es.get(unit.sub?)?, *h, *s, *c),
            _ => return None,
        };
        let face = self.button_face(size, &entry.label, in_grid.map(|tall| (w, tall)));
        let h = self
            .button_h(at, face)
            .max(in_grid.unwrap_or(0))
            .min(at.max_h);
        let rect = IRect { x, y, w, h };
        let border = match tint {
            Tint::Plain => self.theme.border,
            t => t.color(&self.theme),
        };
        let kind = Kind::Button {
            label: entry.label.clone(),
            face,
            fg: tint.color(&self.theme),
            bg: self.theme.surface,
            border,
        };
        let item = self.op(at, rect, rect, kind);
        self.page.touches.push(Touch {
            region: at.region,
            rect,
            node: unit.node,
            sub: unit.sub.unwrap_or(0),
            hit: Hit::Press(handler, entry.value.clone()),
            label: entry.label.clone(),
            face: item,
        });
        Some(h)
    }

    /// Places a child and records its box; its height.
    fn unit(
        &mut self,
        at: At,
        place: (i32, i32, i32),
        unit: Unit,
        in_grid: Option<i32>,
        depth: usize,
    ) -> i32 {
        let (x, y, w) = place;
        let slot = self.page.boxes.len();
        let rect = IRect { x, y, w, h: 0 };
        self.page.boxes.push(Placed {
            parent: at.parent,
            region: at.region,
            rect,
        });
        let inside = At {
            parent: Some(slot),
            ..at
        };
        let h = match self.button(at, place, unit, in_grid) {
            Some(h) => h,
            None => self.node(inside, place, unit.node, depth),
        };
        if let Some(b) = self.page.boxes.get_mut(slot) {
            b.rect.h = h;
        }
        h
    }

    /// Moves what was placed since `from` down by `dy`.
    fn shift(&mut self, region: usize, from: (usize, usize, usize, usize), dy: i32) {
        for i in self.page.items.iter_mut().skip(from.0) {
            if i.region == region {
                i.op.rect.y += dy;
                i.op.clip.y += dy;
            }
        }
        for t in self.page.touches.iter_mut().skip(from.1) {
            if t.region == region {
                t.rect.y += dy;
            }
        }
        for b in self.page.boxes.iter_mut().skip(from.2) {
            if b.region == region {
                b.rect.y += dy;
            }
        }
        for r in self.page.regions.iter_mut().skip(from.3) {
            if r.parent == Some(region) {
                r.view.y += dy;
            }
        }
    }

    fn is_button(&self, unit: Unit) -> bool {
        matches!(
            self.model.specs.get(unit.node).map(|s| &s.data),
            Some(Data::Button(..) | Data::Buttons(..))
        )
    }

    fn mark(&self) -> (usize, usize, usize, usize) {
        (
            self.page.items.len(),
            self.page.touches.len(),
            self.page.boxes.len(),
            self.page.regions.len(),
        )
    }

    /// Children side by side in `widths`, all as high as the highest; buttons
    /// and their faces fill that height, the rest sits in the middle of it.
    fn line_of(
        &mut self,
        at: At,
        (x, y): (i32, i32),
        units: &[Unit],
        widths: &[i32],
        in_grid: Option<i32>,
        depth: usize,
    ) -> i32 {
        let mut placed = Vec::new();
        let mut cx = x;
        let mut high = 0;
        for (&unit, &w) in units.iter().zip(widths) {
            let from = self.mark();
            let h = self.unit(at, (cx, y, w), unit, in_grid, depth);
            high = high.max(h);
            placed.push((from, self.is_button(unit), h));
            cx += w + self.m.gap;
        }
        // Each shift reaches only what that child placed, so go from the last
        // and drop it from the lists' view by working on tails.
        let mut to = self.mark();
        for &(from, button, h) in placed.iter().rev() {
            let end = core::mem::replace(&mut to, from);
            if h >= high {
                continue;
            }
            if button {
                // Never so tall that it cannot be scrolled wholly into view.
                let high = high.min(at.max_h).max(h);
                if let Some(i) = self.page.items.get_mut(from.0) {
                    i.op.rect.h = high;
                    i.op.clip.h = high;
                }
                if let Some(t) = self.page.touches.get_mut(from.1) {
                    t.rect.h = high;
                }
                if let Some(b) = self.page.boxes.get_mut(from.2) {
                    b.rect.h = high;
                }
            } else {
                let dy = (high - h) / 2;
                let tail_items = self.page.items.split_off(end.0);
                let tail_touches = self.page.touches.split_off(end.1);
                let tail_boxes = self.page.boxes.split_off(end.2);
                let tail_regions = self.page.regions.split_off(end.3);
                self.shift(at.region, from, dy);
                self.page.items.extend(tail_items);
                self.page.touches.extend(tail_touches);
                self.page.boxes.extend(tail_boxes);
                self.page.regions.extend(tail_regions);
            }
        }
        high
    }

    fn row(&mut self, at: At, (x, y, w): (i32, i32, i32), units: &[Unit], depth: usize) -> i32 {
        let gap = self.m.gap;
        let least = self.m.touch.min(w).max(1);
        let most = ((w + gap) / (least + gap)).max(1) as usize;
        let mut h = 0;
        for line in units.chunks(most) {
            let n = line.len() as i32;
            let room = (w - gap * (n - 1)).max(n);
            let spacer = |u: &Unit| {
                matches!(
                    self.model.specs.get(u.node).map(|s| &s.data),
                    Some(Data::Gap)
                )
            };
            let need: Vec<i32> = line
                .iter()
                .map(|&u| self.natural(u, depth).clamp(least, w.max(least)))
                .collect();
            let sum: i64 = need.iter().map(|&v| v as i64).sum();
            let spacers = line.iter().filter(|u| spacer(u)).count() as i64;
            let floor = least.min(room / n);
            // Buttons alone are all as wide, if their words allow.
            let even =
                line.iter().all(|&u| self.is_button(u)) && need.iter().all(|&v| v <= room / n);
            let widths: Vec<i32> = if even {
                line.iter().map(|_| room / n).collect()
            } else if sum <= room as i64 {
                let extra = room as i64 - sum;
                line.iter()
                    .zip(&need)
                    .map(|(u, &v)| {
                        let share = if spacers == 0 {
                            extra * v as i64 / sum.max(1)
                        } else if spacer(u) {
                            extra / spacers
                        } else {
                            0
                        };
                        v + share as i32
                    })
                    .collect()
            } else {
                let spare = (room - floor * n) as i64;
                let over: i64 = need.iter().map(|&v| (v - floor) as i64).sum();
                need.iter()
                    .map(|&v| floor + (spare * (v - floor) as i64 / over.max(1)) as i32)
                    .collect()
            };
            if h > 0 {
                h += gap;
            }
            h += self.line_of(at, (x, y + h), line, &widths, None, depth);
        }
        h
    }

    fn grid(
        &mut self,
        at: At,
        (x, y, w): (i32, i32, i32),
        cols: u32,
        units: &[Unit],
        depth: usize,
    ) -> i32 {
        let gap = self.m.gap;
        let least = self.m.touch.min(w).max(1);
        let cols = (cols as i32).min((w + gap) / (least + gap)).max(1);
        let cell = ((w - gap * (cols - 1)) / cols).max(1);
        let buttons = units.iter().all(|&u| self.is_button(u));
        // Three rows of buttons or more are a keypad, which fills the page.
        let keypad = buttons && units.len() > 2 * cols as usize;
        let mut tall = (cell * 2 / 3).clamp(self.m.touch, self.m.touch * 3 / 2);
        if keypad {
            tall = tall
                .saturating_add(at.stretch)
                .clamp(self.m.touch, (cell + cell / 4).max(self.m.touch));
        }
        let widths: Vec<i32> = (0..cols).map(|_| cell).collect();
        let mut h = 0;
        for line in units.chunks(cols as usize) {
            if h > 0 {
                h += gap;
            }
            if keypad {
                self.grid_rows += 1;
            }
            h += self.line_of(
                at,
                (x, y + h),
                line,
                &widths,
                buttons.then_some(tall),
                depth,
            );
        }
        h
    }

    fn column(
        &mut self,
        at: At,
        (x, y, w): (i32, i32, i32),
        children: &[usize],
        depth: usize,
    ) -> i32 {
        let mut h = 0;
        for &node in children {
            let data = self.model.specs.get(node).map(|s| &s.data);
            if matches!(data, Some(Data::Dialog(_))) {
                self.dialogs.push_back(node);
                continue;
            }
            if h > 0 {
                h += self.m.gap;
            }
            let unit = Unit { node, sub: None };
            h += if matches!(data, Some(Data::Buttons(..))) {
                // Its buttons flow like a row, inside one box.
                let slot = self.page.boxes.len();
                let rect = IRect {
                    x,
                    y: y + h,
                    w,
                    h: 0,
                };
                self.page.boxes.push(Placed {
                    parent: at.parent,
                    region: at.region,
                    rect,
                });
                let inside = At {
                    parent: Some(slot),
                    ..at
                };
                let units = self.units(&[node]);
                let used = self.row(inside, (x, y + h, w), &units, depth);
                if let Some(b) = self.page.boxes.get_mut(slot) {
                    b.rect.h = used;
                }
                used
            } else {
                self.unit(at, (x, y + h, w), unit, None, depth)
            };
        }
        h
    }

    fn bad(&mut self, at: At, (x, y, w): (i32, i32, i32), why: &str) -> i32 {
        let face = self.m.normal();
        let pad = self.m.gap.min(w / 4);
        let lines = self.wrap(&format!("! {why}"), face, w - 2 * pad, 4);
        let h = lines.len() as i32 * face.ch() + 2 * pad;
        let color = self.theme.error;
        self.frame(at, IRect { x, y, w, h }, color);
        for (i, l) in lines.into_iter().enumerate() {
            let r = IRect {
                x: x + pad,
                y: y + pad + i as i32 * face.ch(),
                w: w - 2 * pad,
                h: face.ch(),
            };
            self.line(at, r, l, face, color);
        }
        h
    }

    fn node(&mut self, at: At, place: (i32, i32, i32), node: usize, depth: usize) -> i32 {
        let model = self.model;
        let Some(spec) = model.specs.get(node) else {
            return 0;
        };
        if depth >= MAX_DEPTH {
            return self.bad(at, place, "nested too deep");
        }
        let (x, y, w) = place;
        let theme = self.theme;
        let m = self.m;
        let n = m.normal();
        let pad = m.gap;
        let control_h = (n.ch() + 2 * pad).max(m.touch).min(at.max_h);
        match &spec.data {
            Data::Text(t, size, tint) => {
                // A big text that would wrap takes a smaller size first,
                // down to the normal one.
                let mut size = *size;
                while matches!(size, Size::Large | Size::Huge)
                    && cells(t).saturating_mul(m.face(size).cw()) > w
                {
                    size = if size == Size::Huge {
                        Size::Large
                    } else {
                        Size::Normal
                    };
                }
                let color = tint.color(&theme);
                self.paragraph(at, place, t, m.face(size), color)
            }
            Data::Title(t) => {
                let face = m.face(Size::Large);
                self.paragraph(at, place, t, face, theme.accent)
            }
            Data::Button(..) | Data::Buttons(..) => 0,
            Data::Input { state, text, hint } => {
                let rect = IRect {
                    x,
                    y,
                    w,
                    h: control_h,
                };
                let editing = self.editing.filter(|e| e.0 == *state);
                let face_item = self.fill(at, rect, theme.surface);
                let border = if editing.is_some() {
                    theme.accent
                } else {
                    theme.border
                };
                self.frame(at, rect, border);
                let pad = pad.min(w / 4);
                let cols = ((w - 2 * pad) / n.cw()).max(1) as usize;
                let ty = y + (control_h - n.ch()) / 2;
                let (shown, color) = if text.is_empty() && editing.is_none() {
                    (hint.clone(), theme.text_dim)
                } else {
                    (text.clone(), theme.text)
                };
                // The part around the cursor.
                let cursor = editing.map_or(0, |e| e.1);
                let start = cursor.saturating_sub(cols.saturating_sub(1));
                let part: String = shown.chars().skip(start).take(cols).collect();
                let line = IRect {
                    x: x + pad,
                    y: ty,
                    w: w - 2 * pad,
                    h: n.ch(),
                };
                self.line(at, line, Rc::from(part.as_str()), n, color);
                if editing.is_some() {
                    let before: String = part.chars().take(cursor - start).collect();
                    let c = IRect {
                        x: (x + pad + cells(&before) * n.cw()).min(x + w - n.scale * 2),
                        y: ty,
                        w: n.scale * 2,
                        h: n.ch(),
                    };
                    self.fill(at, c, theme.accent);
                }
                self.page.touches.push(Touch {
                    region: at.region,
                    rect,
                    node,
                    sub: 0,
                    hit: Hit::Input { state: *state },
                    label: shortened(text, MAX_TEXT_CHARS),
                    face: face_item,
                });
                control_h
            }
            Data::Slider {
                state,
                range,
                value,
            } => {
                let rect = IRect {
                    x,
                    y,
                    w,
                    h: control_h,
                };
                let face_item = self.fill(at, rect, theme.surface);
                let shown = match range.value(*value) {
                    Value::Int(i) => i.to_string(),
                    _ => decimal(*value),
                };
                let label_w = (cells(&shown).max(4) * n.cw()).min(w / 2);
                let knob = (control_h / 2).min(w / 6).max(1);
                let track = (x + knob / 2, (w - label_w - pad - knob).max(1));
                let span = (range.max as i128 - range.min as i128).max(1);
                let done = ((*value as i128 - range.min as i128) * track.1 as i128 / span) as i32;
                let bar_h = (control_h / 8).max(2);
                let bar = IRect {
                    x: track.0,
                    y: y + (control_h - bar_h) / 2,
                    w: track.1,
                    h: bar_h,
                };
                self.fill(at, bar, theme.border);
                self.fill(at, IRect { w: done, ..bar }, theme.accent);
                let k = IRect {
                    x: track.0 + done - knob / 2,
                    y: y + (control_h - knob) / 2,
                    w: knob,
                    h: knob,
                };
                self.op(at, k, k, Kind::Circle(theme.accent));
                let text = IRect {
                    x: x + w - label_w,
                    y: y + (control_h - n.ch()) / 2,
                    w: label_w,
                    h: n.ch(),
                };
                self.line(at, text, Rc::from(shown.as_str()), n, theme.text);
                self.page.touches.push(Touch {
                    region: at.region,
                    rect,
                    node,
                    sub: 0,
                    hit: Hit::Slider {
                        state: *state,
                        range: *range,
                        track,
                    },
                    label: Rc::from(shown.as_str()),
                    face: face_item,
                });
                control_h
            }
            Data::Toggle { state, label, on } => {
                let rect = IRect {
                    x,
                    y,
                    w,
                    h: control_h,
                };
                let face_item = self.fill(at, rect, theme.surface);
                let sw_h = control_h * 5 / 8;
                let sw_w = (sw_h * 2).min(w / 2);
                let sw = IRect {
                    x: x + w - sw_w - pad.min(w / 8),
                    y: y + (control_h - sw_h) / 2,
                    w: sw_w,
                    h: sw_h,
                };
                let text = IRect {
                    x: x + pad,
                    y: y + (control_h - n.ch()) / 2,
                    w: (sw.x - x - 2 * pad).max(0),
                    h: n.ch(),
                };
                self.line(at, text, label.clone(), n, theme.text);
                self.fill(at, sw, if *on { theme.accent } else { theme.border });
                let knob = (sw_h - 4).clamp(1, sw_w.max(1));
                let k = IRect {
                    x: if *on {
                        sw.x + sw.w - knob - 2
                    } else {
                        sw.x + 2
                    },
                    y: sw.y + 2,
                    w: knob,
                    h: knob,
                };
                let color = if *on { theme.background } else { theme.text };
                self.op(at, k, k, Kind::Circle(color));
                self.page.touches.push(Touch {
                    region: at.region,
                    rect,
                    node,
                    sub: 0,
                    hit: Hit::Toggle {
                        state: *state,
                        on: *on,
                    },
                    label: label.clone(),
                    face: face_item,
                });
                control_h
            }
            Data::List(entries, handler) => {
                let pad = pad.min(w / 4);
                let most = ((at.max_h - 2 * pad) / n.ch()).clamp(1, 3) as usize;
                let mut h = 0;
                for (sub, e) in entries.iter().enumerate() {
                    let lines = self.wrap(&e.label, n, w - 2 * pad, most);
                    let text_h = lines.len().max(1) as i32 * n.ch();
                    let row_h = if handler.is_some() {
                        (text_h + 2 * pad).max(m.touch).min(at.max_h)
                    } else {
                        text_h + pad
                    };
                    let rect = IRect {
                        x,
                        y: y + h,
                        w,
                        h: row_h,
                    };
                    let face_item = self.fill(at, rect, theme.surface);
                    let mut ty = rect.y + (row_h - text_h).max(0) / 2;
                    for l in lines {
                        let r = IRect {
                            x: x + pad,
                            y: ty,
                            w: w - 2 * pad,
                            h: n.ch(),
                        };
                        self.line(at, r, l, n, theme.text);
                        ty += n.ch();
                    }
                    if let Some(handler) = handler {
                        self.page.touches.push(Touch {
                            region: at.region,
                            rect,
                            node,
                            sub,
                            hit: Hit::Item(*handler, e.value.clone()),
                            label: e.label.clone(),
                            face: face_item,
                        });
                    }
                    h += row_h + 1 + m.gap / 4;
                }
                h
            }
            Data::Table(rows) => {
                let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
                if cols == 0 {
                    return 0;
                }
                let pad = pad.min(w / 16);
                let mut need = Vec::new();
                need.resize(cols, 2 * pad + n.cw());
                for row in rows {
                    for (c, cell) in need.iter_mut().zip(row) {
                        *c = (*c).max(cells(cell).min(200) * n.cw() + 2 * pad);
                    }
                }
                let sum: i64 = need.iter().map(|&v| v as i64).sum();
                let widths: Vec<i32> = need
                    .iter()
                    .map(|&v| (v as i64 * w as i64 / sum.max(1)) as i32)
                    .collect();
                let row_h = n.ch() + pad;
                let mut h = 0;
                for (r, row) in rows.iter().enumerate() {
                    let bg = if r % 2 == 0 {
                        theme.surface
                    } else {
                        theme.background
                    };
                    self.fill(
                        at,
                        IRect {
                            x,
                            y: y + h,
                            w,
                            h: row_h,
                        },
                        bg,
                    );
                    let mut cx = x;
                    for (cell, &cw) in row.iter().zip(&widths) {
                        let r = IRect {
                            x: cx + pad,
                            y: y + h + pad / 2,
                            w: (cw - 2 * pad).max(0),
                            h: n.ch(),
                        };
                        self.line(at, r, cell.clone(), n, theme.text);
                        cx += cw;
                    }
                    h += row_h;
                }
                h
            }
            Data::Progress(permille) => {
                let h = n.ch() / 2 + pad;
                let r = IRect { x, y, w, h };
                self.op(at, r, r, Kind::Progress(*permille, false));
                h
            }
            Data::Chart(values, bar) => {
                let low = (n.ch() * 4).min(at.max_h);
                let h = (w / 2).clamp(low, (at.max_h / 2).max(low));
                let rect = IRect { x, y, w, h };
                self.fill(at, rect, theme.surface);
                self.chart(at, rect, values, *bar);
                h
            }
            Data::Gap => m.gap * 3,
            Data::Row => {
                let units = self.units(&spec.children);
                self.row(at, place, &units, depth + 1)
            }
            Data::Grid(cols) => {
                let units = self.units(&spec.children);
                self.grid(at, place, *cols, &units, depth + 1)
            }
            Data::Column => self.column(at, place, &spec.children, depth + 1),
            Data::Card(title) => {
                // No padding where it would squeeze the touch targets.
                let pad = if w - 4 * pad >= 2 * m.touch {
                    2 * pad
                } else {
                    0
                };
                let back = self.fill(at, IRect { x, y, w, h: 0 }, theme.surface);
                let edge = self.page.items.len();
                self.frame(at, IRect { x, y, w, h: 0 }, theme.border);
                let mut h = pad;
                if let Some(title) = title {
                    h += self.paragraph(at, (x + pad, y + h, w - 2 * pad), title, n, theme.accent)
                        + m.gap;
                }
                h += self.column(at, (x + pad, y + h, w - 2 * pad), &spec.children, depth + 1);
                h += pad.max(1);
                for i in [back, edge] {
                    if let Some(item) = self.page.items.get_mut(i) {
                        item.op.rect.h = h;
                        item.op.clip.h = h;
                    }
                }
                h
            }
            Data::Scroll => {
                let region = self.page.regions.len();
                self.page.regions.push(Region {
                    parent: Some(at.region),
                    view: IRect { x, y, w, h: 0 },
                    content_h: 0,
                    key: node + 1,
                    layer: self.page.regions.get(at.region).map_or(0, |r| r.layer),
                    owner: at.parent,
                });
                let inside = At {
                    region,
                    stretch: 0,
                    ..at
                };
                let content = self.column(inside, (0, 0, w), &spec.children, depth + 1);
                let h = content.min(at.max_h);
                if let Some(r) = self.page.regions.get_mut(region) {
                    r.view.h = h;
                    r.content_h = content;
                }
                h
            }
            // Laid over the page afterwards.
            Data::Dialog(_) => {
                self.dialogs.push_back(node);
                0
            }
            Data::Canvas(height) => self.canvas(at, place, *height, &spec.children),
            Data::Line(..) | Data::Rect(..) | Data::Circle(..) | Data::Label(..) => 0,
            Data::Bad(why) => self.bad(at, place, why),
        }
    }

    fn chart(&mut self, at: At, rect: IRect, values: &[i64], bar: bool) {
        let pad = self.m.gap.min(rect.w / 8).min(rect.h / 8);
        let inner = IRect {
            x: rect.x + pad,
            y: rect.y + pad,
            w: (rect.w - 2 * pad).max(1),
            h: (rect.h - 2 * pad).max(1),
        };
        let (Some(&lo), Some(&hi)) = (values.iter().min(), values.iter().max()) else {
            return;
        };
        // Bars stand on zero.
        let lo = if bar { lo.min(0) } else { lo };
        let hi = if bar { hi.max(0) } else { hi };
        let span = (hi as i128 - lo as i128).max(1);
        let y_of = |v: i64| {
            inner.y + inner.h - 1 - ((v as i128 - lo as i128) * (inner.h - 1) as i128 / span) as i32
        };
        let n = values.len() as i32;
        let color = self.theme.graph_line;
        let t = (self.m.touch / 24).max(2);
        if bar {
            let slot = (inner.w / n).max(1);
            let zero = y_of(0);
            for (i, &v) in values.iter().enumerate() {
                let x = inner.x + (i as i64 * inner.w as i64 / n as i64) as i32;
                let top = y_of(v);
                let r = IRect {
                    x,
                    y: top.min(zero),
                    w: (slot - (slot / 5).min(t)).max(1),
                    h: (top - zero).abs().max(1),
                };
                self.op(at, r, inner, Kind::Fill(color));
            }
        } else {
            let point = |i: usize| {
                let x = if n <= 1 {
                    inner.x + inner.w / 2
                } else {
                    inner.x + (i as i64 * (inner.w - 1) as i64 / (n - 1) as i64) as i32
                };
                (x, y_of(values.get(i).copied().unwrap_or(0)))
            };
            if n == 1 {
                let (x, y) = point(0);
                let r = IRect { x, y, w: t, h: t };
                self.op(at, r, rect, Kind::Fill(color));
            }
            for i in 1..values.len() {
                self.segment(at, point(i - 1), point(i), t, rect, color);
            }
        }
    }

    fn segment(&mut self, at: At, a: (i32, i32), b: (i32, i32), t: i32, clip: IRect, color: u32) {
        let r = IRect {
            x: a.0.min(b.0) - t / 2,
            y: a.1.min(b.1) - t / 2,
            w: (a.0 - b.0).abs() + t,
            h: (a.1 - b.1).abs() + t,
        };
        let from = (a.0 - r.x, a.1 - r.y);
        let to = (b.0 - r.x, b.1 - r.y);
        self.op(at, r, clip, Kind::Line(from, to, t, color));
    }

    fn canvas(
        &mut self,
        at: At,
        (x, y, w): (i32, i32, i32),
        height: i64,
        children: &[usize],
    ) -> i32 {
        // Screen pixels of a canvas unit, in millionths.
        let wide = w as i128 * ONE as i128 / 100;
        let h = (wide * height as i128 / (ONE as i128 * ONE as i128)).clamp(1, at.max_h as i128);
        let unit = wide
            .min(h * ONE as i128 * ONE as i128 / height as i128)
            .max(1);
        let h = h as i32;
        let dw = (unit * 100 / ONE as i128) as i32;
        let rect = IRect {
            x: x + (w - dw) / 2,
            y,
            w: dw,
            h,
        };
        self.fill(at, rect, self.theme.surface);
        let px = |v: i64| {
            (v as i128 * unit / (ONE as i128 * ONE as i128)).clamp(-100_000, 100_000) as i32
        };
        let model = self.model;
        for &c in children {
            let Some(spec) = model.specs.get(c) else {
                continue;
            };
            let theme = self.theme;
            let color = |t: Tint| t.color(&theme);
            match &spec.data {
                Data::Line(p, tint) => {
                    let a = (rect.x + px(p[0]), rect.y + px(p[1]));
                    let b = (rect.x + px(p[2]), rect.y + px(p[3]));
                    let t = (px(ONE) / 2).clamp(1, 16);
                    self.segment(at, a, b, t, rect, color(*tint));
                }
                Data::Rect(p, tint) => {
                    let r = IRect {
                        x: rect.x + px(p[0]),
                        y: rect.y + px(p[1]),
                        w: px(p[2]).max(0),
                        h: px(p[3]).max(0),
                    };
                    self.op(at, r, rect, Kind::Fill(color(*tint)));
                }
                Data::Circle(p, tint) => {
                    let radius = px(p[2]).max(0);
                    let r = IRect {
                        x: rect.x + px(p[0]) - radius,
                        y: rect.y + px(p[1]) - radius,
                        w: 2 * radius,
                        h: 2 * radius,
                    };
                    self.op(at, r, rect, Kind::Circle(color(*tint)));
                }
                Data::Label(p, text, tint) => {
                    let face = self.m.normal();
                    let r = IRect {
                        x: rect.x + px(p[0]),
                        y: rect.y + px(p[1]),
                        w: cells(text).saturating_mul(face.cw()).min(4000),
                        h: face.ch(),
                    };
                    self.op(at, r, rect, Kind::Text(text.clone(), face, color(*tint)));
                }
                Data::Bad(why) => {
                    let why = why.clone();
                    let mark = self.mark();
                    self.bad(at, (rect.x, rect.y, rect.w), &why);
                    for i in self.page.items.iter_mut().skip(mark.0) {
                        i.op.clip = i.op.clip.intersect(rect);
                    }
                }
                _ => {}
            }
        }
        h
    }

    fn dialog(&mut self, node: usize, body: IRect) {
        let model = self.model;
        let Some(spec) = model.specs.get(node) else {
            return;
        };
        let Data::Dialog(title) = &spec.data else {
            return;
        };
        let m = self.m;
        let n = m.normal();
        // On a low screen the margins and the title give way to the controls.
        let edge = m.margin.min(body.w / 16).min((body.h - m.touch).max(0) / 4);
        let pad = edge;
        let w = (body.w - 2 * edge).max(1);
        let inner_w = (w - 2 * pad).max(1);
        let spare = body.h - 2 * edge - 2 * pad - m.gap - m.touch;
        let most = (spare / n.ch()).clamp(0, 2) as usize;
        let title_lines = title
            .as_ref()
            .map_or_else(Vec::new, |t| self.wrap(t, n, inner_w, most));
        let title_h = title_lines.len() as i32 * n.ch();
        let head = pad + title_h + if title_h > 0 { m.gap } else { 0 };
        let room = (body.h - 2 * edge - head - pad).max(1);

        self.page.layers += 1;
        let layer = self.page.layers;
        let frame_region = self.page.regions.len();
        self.page.regions.push(Region {
            parent: None,
            view: body,
            content_h: body.h,
            key: usize::MAX,
            layer,
            owner: None,
        });
        // The panel, then what scrolls in it.
        let region = frame_region + 1;
        self.page.regions.push(Region {
            parent: Some(frame_region),
            view: IRect {
                x: edge + pad,
                y: 0,
                w: inner_w,
                h: 0,
            },
            content_h: 0,
            key: node + 1,
            layer,
            owner: None,
        });
        let back_at = At {
            region: frame_region,
            parent: None,
            max_h: max_part(room, m.touch),
            stretch: 0,
        };
        let back = self.fill(back_at, IRect::default(), self.theme.surface);
        let edge_item = self.page.items.len();
        self.frame(back_at, IRect::default(), self.theme.accent);
        let slot = self.page.boxes.len();
        self.page.boxes.push(Placed {
            parent: None,
            region,
            rect: IRect::default(),
        });
        let inside = At {
            region,
            parent: Some(slot),
            ..back_at
        };
        let content = self.column(inside, (0, 0, inner_w), &spec.children, 1);
        let h = content.min(room);
        let panel_h = head + h + pad;
        let top = ((body.h - panel_h) / 2).max(0);
        for i in [back, edge_item] {
            if let Some(item) = self.page.items.get_mut(i) {
                let r = IRect {
                    x: edge,
                    y: top,
                    w,
                    h: panel_h,
                };
                item.op.rect = r;
                item.op.clip = r;
            }
        }
        for (i, l) in title_lines.into_iter().enumerate() {
            let r = IRect {
                x: edge + pad,
                y: top + pad + i as i32 * n.ch(),
                w: inner_w,
                h: n.ch(),
            };
            self.line(back_at, r, l, n, self.theme.accent);
        }
        if let Some(r) = self.page.regions.get_mut(region) {
            r.view.y = top + head;
            r.view.h = h;
            r.content_h = content;
        }
        if let Some(b) = self.page.boxes.get_mut(slot) {
            let whole = IRect {
                x: 0,
                y: 0,
                w: inner_w,
                h: content,
            };
            b.rect = whole;
        }
    }
}

/// A number in millionths with what follows the point, trailing zeros cut.
fn decimal(v: i64) -> String {
    let a = v.unsigned_abs();
    let (whole, part) = (a / ONE as u64, a % ONE as u64);
    let sign = if v < 0 { "-" } else { "" };
    if part == 0 {
        return format!("{sign}{whole}");
    }
    let part = format!("{part:06}");
    format!("{sign}{whole}.{}", part.trim_end_matches('0'))
}

/// Places the model in `body`, the screen under the title bar.
pub fn lay_out(model: &Model, theme: Theme, m: Metrics, body: IRect, editing: Editing) -> Page {
    let build = |stretch: i32| {
        let mut l = Layouter {
            model,
            theme,
            m,
            editing,
            page: Page::default(),
            lines: LINE_BUDGET,
            grid_rows: 0,
            dialogs: VecDeque::new(),
        };
        l.page.regions.push(Region {
            parent: None,
            view: body,
            content_h: 0,
            key: 0,
            layer: 0,
            owner: None,
        });
        let margin = m.margin.min(body.w / 16);
        let w = (body.w - 2 * margin).max(1);
        let at = At {
            region: 0,
            parent: None,
            max_h: max_part(body.h, m.touch),
            stretch,
        };
        let mut h = margin;
        if model.cut {
            h += l.paragraph(
                at,
                (margin, h, w),
                "Cut: the view is too large to show whole.",
                m.normal(),
                theme.warning,
            ) + m.gap;
        }
        h += l.column(at, (margin, h, w), &model.roots, 0) + margin;
        if let Some(r) = l.page.regions.first_mut() {
            r.content_h = h;
        }
        (l, h)
    };
    let (mut l, h) = build(0);
    if l.grid_rows > 0 && h != body.h {
        // Rounded down when growing, up when shrinking.
        let stretch = (body.h - h).div_euclid(l.grid_rows);
        l = build(stretch).0;
    }
    while let Some(node) = l.dialogs.pop_front() {
        l.dialog(node, body);
    }
    l.page
}
