//! Properties of the layout over many random trees: nothing leaves its parent
//! or overlaps a sibling, every control can be reached and is large enough,
//! and nothing panics.
#![cfg(feature = "apps")]

use std::time::{Duration, Instant};

use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, PixelFormat, Rect};
use tui::app::FontChoice;
use tui::apps::{AppView, TargetKind};
use tui::input::min_touch_target_px;
use tui::render::Theme;

struct Fb(FramebufferInfo, Vec<u8>);

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.0
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.1
    }
    fn present(&mut self, dirty: Rect) {
        assert!(dirty.x + dirty.w <= self.0.width && dirty.y + dirty.h <= self.0.height);
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize].clone()
    }
}

fn number(r: &mut Rng) -> Value {
    match r.below(12) {
        0 => Value::Int(i64::MAX),
        1 => Value::Int(i64::MIN),
        2 => Value::Float(f64::NAN),
        3 => Value::Float(1e300),
        4 => Value::Float(-0.5),
        5 => Value::Float(0.25),
        _ => Value::Int(r.below(120) as i64 - 10),
    }
}

fn text(r: &mut Rng) -> Value {
    let s = match r.below(9) {
        0 => String::new(),
        1 => "x".repeat(r.below(200) as usize),
        2 => "a few short words here ".repeat(r.below(8) as usize),
        3 => "line\nline\n\nline\twith tab".into(),
        4 => "中文 é \u{301} \u{fffd}".into(),
        5 => "7 8 9 / 4 5 6 * 1 2 3 - 0 . = +".into(),
        _ => r
            .pick(&["OK", "C", "=", "Reset", "A rather long label"])
            .into(),
    };
    Value::text(&s)
}

fn any(r: &mut Rng, depth: u32) -> Value {
    match r.below(if depth > 1 { 5 } else { 7 }) {
        0 => Value::None,
        1 => Value::Bool(r.below(2) == 0),
        2 => number(r),
        3 | 4 => text(r),
        _ => Value::list((0..r.below(6)).map(|_| any(r, depth + 1)).collect()),
    }
}

fn option(r: &mut Rng, of: &[&str]) -> Value {
    match r.below(8) {
        0 => any(r, 0),
        1..=3 => Value::text(r.pick(of)),
        _ => Value::None,
    }
}

const SIZES: &[&str] = &["small", "normal", "large", "huge"];
const COLORS: &[&str] = &["accent", "good", "warn", "bad", "dim"];

fn numbers(r: &mut Rng) -> Value {
    Value::list((0..r.below(12)).map(|_| number(r)).collect())
}

/// Arguments that are mostly of the right kind.
fn args(r: &mut Rng, widget: Widget) -> Vec<Value> {
    let handler = Value::Int(r.below(5) as i64);
    let state = Value::Int(r.below(6) as i64);
    let mut a = match widget {
        Widget::Text => vec![text(r), option(r, SIZES), option(r, COLORS)],
        Widget::Title => vec![text(r)],
        Widget::Button | Widget::Buttons => {
            let what = if widget == Widget::Buttons && r.below(2) == 0 {
                Value::list((0..r.below(9)).map(|_| text(r)).collect())
            } else {
                text(r)
            };
            vec![what, handler, option(r, SIZES), option(r, COLORS)]
        }
        Widget::Input => vec![state, text(r)],
        Widget::Slider => vec![state, number(r), number(r), number(r)],
        Widget::Toggle => vec![state, text(r)],
        Widget::List => vec![
            Value::list((0..r.below(7)).map(|_| any(r, 1)).collect()),
            if r.below(2) == 0 {
                handler
            } else {
                Value::None
            },
        ],
        Widget::Table => vec![Value::list(
            (0..r.below(5))
                .map(|_| Value::list((0..r.below(10)).map(|_| text(r)).collect()))
                .collect(),
        )],
        Widget::Progress => vec![number(r)],
        Widget::Chart => vec![numbers(r), option(r, &["line", "bar"])],
        Widget::Gap | Widget::Row | Widget::Column | Widget::Scroll => vec![],
        Widget::Grid => vec![Value::Int(r.below(8) as i64)],
        Widget::Card => vec![option(r, &["Title"])],
        Widget::Dialog => vec![Value::Bool(r.below(3) != 0), option(r, &["Sure?"])],
        Widget::Canvas => vec![number(r)],
        Widget::Line | Widget::Rect => {
            vec![
                number(r),
                number(r),
                number(r),
                number(r),
                option(r, COLORS),
            ]
        }
        Widget::Circle => vec![number(r), number(r), number(r), option(r, COLORS)],
        Widget::Label => vec![number(r), number(r), text(r), option(r, COLORS)],
    };
    // Now and then a wrong kind, or too few.
    if !a.is_empty() && r.below(10) == 0 {
        let i = r.below(a.len() as u64) as usize;
        a[i] = any(r, 0);
    }
    if r.below(30) == 0 {
        a.truncate(r.below(3) as usize);
    }
    a
}

fn tree(r: &mut Rng, budget: &mut u32, depth: u32, canvas: bool) -> Node {
    *budget = budget.saturating_sub(1);
    let widget = if canvas && r.below(10) != 0 {
        WIDGETS[19 + r.below(4) as usize].widget
    } else if r.below(3) == 0 {
        // Containers.
        WIDGETS[12 + r.below(7) as usize].widget
    } else {
        let kinds = if r.below(20) == 0 { 23 } else { 12 };
        WIDGETS[r.below(kinds) as usize].widget
    };
    let mut children = Vec::new();
    if WIDGETS[widget as usize].holds && depth < 20 {
        for _ in 0..r.below(6) {
            if *budget > 0 {
                children.push(tree(r, budget, depth + 1, widget == Widget::Canvas));
            }
        }
    }
    Node {
        widget,
        args: args(r, widget),
        children,
        line: 0,
    }
}

const SCREENS: &[(u32, u32)] = &[
    (320, 240),
    (240, 320),
    (640, 480),
    (1024, 768),
    (768, 1024),
    (1080, 2400),
    (2400, 1080),
];

type Box4 = (i32, i32, i32, i32);

fn inside(a: Box4, b: Box4) -> bool {
    a.0 >= b.0 && a.1 >= b.1 && a.0 + a.2 <= b.0 + b.2 && a.1 + a.3 <= b.1 + b.3
}

fn overlap(a: Box4, b: Box4) -> bool {
    a.2 > 0
        && a.3 > 0
        && b.2 > 0
        && b.3 > 0
        && a.0 < b.0 + b.2
        && b.0 < a.0 + a.2
        && a.1 < b.1 + b.3
        && b.1 < a.1 + a.3
}

fn run(seed: u64, trees: u32) {
    let mut r = Rng(seed);
    let started = Instant::now();
    let mut slowest = Duration::ZERO;
    let mut checked_buttons = 0u32;
    let fonts = [FontChoice::Auto, FontChoice::Small, FontChoice::Large];
    for n in 0..trees {
        let (w, h) = r.pick(SCREENS);
        let dpi = r.pick(&[None, None, Some(160), Some(395)]);
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: PixelFormat::Xrgb8888,
        };
        let area = Rect { x: 0, y: 0, w, h };
        let font = r.pick(&fonts);
        let mut view = AppView::new(info, area, Theme::PHOSPHOR_GREEN, font, dpi);
        // Now and then more than a view holds.
        let mut budget = if n % 997 == 0 {
            900
        } else {
            1 + r.below(30) as u32
        };
        let mut nodes = Vec::new();
        while budget > 0 {
            nodes.push(tree(&mut r, &mut budget, 0, false));
        }
        let states: Vec<Value> = (0..5).map(|_| any(&mut r, 0)).collect();
        let t = Instant::now();
        view.show("Random app", &nodes, &|i| states.get(i).cloned());
        slowest = slowest.max(t.elapsed());

        let boxes = view.boxes();
        let at = format!("seed {seed} tree {n} at {w}x{h}");
        for (i, b) in boxes.iter().enumerate() {
            assert!(b.rect.2 >= 0 && b.rect.3 >= 0, "{at}: box {i}");
            assert!(
                b.rect.0 >= 0 && b.rect.0 + b.rect.2 <= w as i32,
                "{at}: {b:?}"
            );
            if let Some(p) = b.parent {
                assert!(p < i, "{at}");
                assert!(
                    inside(b.rect, boxes[p].inner),
                    "{at}: box {i} {b:?} leaves {:?}",
                    boxes[p]
                );
            }
        }
        // Siblings.
        let mut order: Vec<usize> = (0..boxes.len()).collect();
        order.sort_by_key(|&i| (boxes[i].layer, boxes[i].parent, boxes[i].rect.1));
        for (k, &i) in order.iter().enumerate() {
            let a = boxes[i];
            for &j in &order[k + 1..] {
                let b = boxes[j];
                if (b.layer, b.parent) != (a.layer, a.parent) || b.rect.1 >= a.rect.1 + a.rect.3 {
                    break;
                }
                assert!(
                    !overlap(a.rect, b.rect),
                    "{at}: boxes {i} {a:?} and {j} {b:?} overlap"
                );
            }
        }

        let least = min_touch_target_px(w, h, dpi);
        let targets = view.targets();
        for t in &targets {
            if t.kind == TargetKind::Button {
                assert!(t.width >= least, "{at}: {t:?} narrower than {least}");
                // The title bar takes at most a third of a low screen.
                let most = least.min(h * 2 / 3);
                assert!(t.height >= most, "{at}: {t:?} lower than {most}");
            }
        }
        if n % 8 == 0 {
            for t in targets.iter().filter(|t| t.id < usize::MAX - 1).take(24) {
                view.reveal(t.id);
                let now = view.targets();
                let now = now.iter().find(|x| x.id == t.id).unwrap();
                assert_eq!(
                    (now.visible.w, now.visible.h),
                    (now.width, now.height),
                    "{at}: {now:?} cannot be scrolled onto the screen"
                );
                checked_buttons += 1;
            }
        }
        if n % 64 == 0 {
            let mut fb = Fb(info, vec![0; (w * h * 4) as usize]);
            let mut calls = 0;
            while view.needs_paint() {
                view.paint(&mut fb);
                calls += 1;
                assert!(calls < 100, "{at}: painting does not end");
            }
        }
    }
    assert!(checked_buttons > trees / 20, "too few controls were tried");
    assert!(
        slowest < Duration::from_secs(1),
        "a layout took {slowest:?}"
    );
    println!(
        "{trees} trees in {:?}, slowest layout {slowest:?}, {checked_buttons} controls reached",
        started.elapsed()
    );
}

#[test]
fn random_trees_a() {
    run(0x9e37_79b9_7f4a_7c15, 6000);
}

#[test]
fn random_trees_b() {
    run(0x0123_4567_89ab_cdef, 6000);
}

#[test]
fn random_trees_c() {
    run(0xdead_beef_cafe_f00d, 6000);
}

#[test]
fn hostile_sizes_and_areas_do_not_panic() {
    let mut r = Rng(77);
    for _ in 0..600 {
        let w = r.pick(&[0, 1, 7, 40, 320, 1080]);
        let h = r.pick(&[0, 1, 9, 60, 240, 2400]);
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: r.pick(&[PixelFormat::Xrgb8888, PixelFormat::Rgb565]),
        };
        let area = Rect {
            x: r.pick(&[0, 10, u32::MAX]),
            y: r.pick(&[0, 10, u32::MAX - 1]),
            w: r.pick(&[0, 5, w, u32::MAX]),
            h: r.pick(&[0, 5, h, u32::MAX]),
        };
        let mut view = AppView::new(
            info,
            area,
            Theme::MONOCHROME,
            FontChoice::Auto,
            r.pick(&[None, Some(u32::MAX), Some(1)]),
        );
        let mut budget = 20;
        let nodes = vec![tree(&mut r, &mut budget, 0, false)];
        view.show("t", &nodes, &|_| Some(Value::Int(3)));
        for t in view.targets() {
            view.reveal(t.id);
        }
        let mut fb = Fb(info, vec![0; (w * h * 4) as usize]);
        for _ in 0..10_000 {
            if !view.needs_paint() {
                break;
            }
            view.paint(&mut fb);
        }
        assert!(!view.needs_paint());
    }
}
