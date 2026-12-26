//! What touches and keys do to an app's view, and that drawing only what
//! changed gives the same picture as drawing all of it.
#![cfg(feature = "apps")]

use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, Key, PixelFormat, Rect, TouchPhase};
use tui::app::FontChoice;
use tui::apps::{Action, AppView, Target, TargetKind, MAX_NODES};
use tui::render::Theme;

struct Fb(FramebufferInfo, Vec<u8>);

impl Fb {
    fn new(w: u32, h: u32) -> Self {
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: PixelFormat::Xrgb8888,
        };
        Self(info, vec![0; (w * h * 4) as usize])
    }
    fn has_color(&self, rgb: u32) -> bool {
        self.1
            .chunks_exact(4)
            .any(|p| p[0] == rgb as u8 && p[1] == (rgb >> 8) as u8 && p[2] == (rgb >> 16) as u8)
    }
}

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.0
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.1
    }
    fn present(&mut self, _dirty: Rect) {}
}

fn node(widget: Widget, args: &[Value], children: Vec<Node>) -> Node {
    let mut args = args.to_vec();
    args.resize(WIDGETS[widget as usize].params.len(), Value::None);
    Node {
        widget,
        args,
        children,
        line: 0,
    }
}
fn leaf(widget: Widget, args: &[Value]) -> Node {
    node(widget, args, Vec::new())
}
fn t(s: &str) -> Value {
    Value::text(s)
}
fn i(n: i64) -> Value {
    Value::Int(n)
}
fn words(w: &[&str]) -> Value {
    Value::list(w.iter().map(|s| t(s)).collect())
}
fn button(label: &str, handler: i64) -> Node {
    leaf(Widget::Button, &[t(label), i(handler)])
}
fn label(s: &str) -> Node {
    leaf(Widget::Text, &[t(s)])
}

fn calculator() -> Vec<Node> {
    vec![
        label("0"),
        node(
            Widget::Grid,
            &[i(4)],
            vec![
                leaf(
                    Widget::Buttons,
                    &[t("7 8 9 / 4 5 6 * 1 2 3 - 0 . = +"), i(0)],
                ),
                button("C", 1),
            ],
        ),
    ]
}

/// A view and the finger on it.
struct Screen {
    view: AppView,
    fb: Fb,
    now: u64,
    states: Vec<Value>,
}

impl Screen {
    fn new(w: u32, h: u32, nodes: &[Node], states: &[Value]) -> Self {
        let fb = Fb::new(w, h);
        let area = Rect { x: 0, y: 0, w, h };
        let dpi = (w == 1080).then_some(395);
        let view = AppView::new(fb.0, area, Theme::PHOSPHOR_GREEN, FontChoice::Auto, dpi);
        let mut s = Self {
            view,
            fb,
            now: 1_000_000_000,
            states: states.to_vec(),
        };
        s.show(nodes);
        s
    }
    fn show(&mut self, nodes: &[Node]) {
        let states = self.states.clone();
        self.view.show("Test", nodes, &|i| states.get(i).cloned());
    }
    fn paint(&mut self) {
        while self.view.needs_paint() {
            self.view.paint(&mut self.fb);
        }
    }
    fn touch(&mut self, phase: TouchPhase, x: u32, y: u32) {
        // A moving finger reports more often than it lands and lifts.
        self.now += if phase == TouchPhase::Move {
            12_000_000
        } else {
            60_000_000
        };
        self.view.input(InputEvent::Touch {
            slot: 0,
            phase,
            x,
            y,
            t_ns: self.now,
        });
    }
    fn tap(&mut self, x: u32, y: u32) {
        self.touch(TouchPhase::Down, x, y);
        self.touch(TouchPhase::Up, x, y);
    }
    fn drag(&mut self, from: (u32, u32), to: (u32, u32)) {
        self.touch(TouchPhase::Down, from.0, from.1);
        for k in 1..=8i64 {
            let at = |a: u32, b: u32| (a as i64 + (b as i64 - a as i64) * k / 8) as u32;
            self.touch(TouchPhase::Move, at(from.0, to.0), at(from.1, to.1));
        }
        self.touch(TouchPhase::Up, to.0, to.1);
    }
    fn target(&self, kind: TargetKind, label: &str) -> Target {
        self.view
            .targets()
            .into_iter()
            .find(|t| t.kind == kind && (label.is_empty() || t.label == label))
            .unwrap_or_else(|| panic!("no {kind:?} {label:?}"))
    }
    fn middle(t: &Target) -> (u32, u32) {
        let r = t.visible;
        assert!(r.w > 0 && r.h > 0, "{t:?} is not on the screen");
        (r.x + r.w / 2, r.y + r.h / 2)
    }
    fn press(&mut self, kind: TargetKind, label: &str) {
        let id = self.target(kind, label).id;
        self.view.reveal(id);
        let (x, y) = Self::middle(&self.target(kind, label));
        self.tap(x, y);
    }
    /// Taps the key with this label on the on-screen keyboard.
    fn key(&mut self, label: &str) {
        let cap = *self
            .view
            .keycaps()
            .iter()
            .find(|c| c.label == label)
            .unwrap_or_else(|| panic!("no key {label}"));
        self.tap(cap.rect.x + cap.rect.w / 2, cap.rect.y + cap.rect.h / 2);
    }
    /// What is on the screen equals a drawing from nothing.
    fn assert_whole(&mut self, what: &str) {
        self.paint();
        let mut fresh = Fb::new(self.fb.0.width, self.fb.0.height);
        self.view.invalidate();
        while self.view.needs_paint() {
            self.view.paint(&mut fresh);
        }
        let differ = self
            .fb
            .1
            .chunks_exact(4)
            .zip(fresh.1.chunks_exact(4))
            .position(|(a, b)| a != b);
        let width = self.fb.0.width as usize;
        assert_eq!(
            differ.map(|p| (p % width, p / width)),
            None,
            "{what}: the screen differs from a full drawing"
        );
    }
}

#[test]
fn every_button_gives_exactly_its_event() {
    for (w, h) in [(320, 240), (1024, 768), (1080, 2400)] {
        let mut s = Screen::new(w, h, &calculator(), &[]);
        let keys: Vec<Target> = s
            .view
            .targets()
            .into_iter()
            .filter(|t| t.kind == TargetKind::Button)
            .collect();
        assert_eq!(keys.len(), 17);
        for k in keys {
            s.press(TargetKind::Button, &k.label);
            let handler = u16::from(k.label == "C");
            assert_eq!(
                s.view.take_actions(),
                [Action::Event {
                    handler,
                    argument: t(&k.label)
                }],
                "{w}x{h}"
            );
        }
    }
}

#[test]
fn a_press_that_leaves_does_nothing_and_shows_at_once() {
    let mut s = Screen::new(1080, 2400, &calculator(), &[]);
    let seven = s.target(TargetKind::Button, "7");
    let (x, y) = Screen::middle(&seven);
    s.paint();
    let before = s.fb.1.clone();
    s.touch(TouchPhase::Down, x, y);
    s.assert_whole("pressed");
    assert_ne!(before, s.fb.1, "no pressed look");
    s.touch(TouchPhase::Move, x + seven.width, y);
    s.assert_whole("left");
    assert_eq!(before, s.fb.1, "still looks pressed");
    s.touch(TouchPhase::Move, x, y);
    s.touch(TouchPhase::Up, x, y);
    assert_eq!(s.view.take_actions(), []);
    // A small slide that stays on the button still presses it.
    s.drag((x, y), (x + 10, y + 10));
    assert_eq!(s.view.take_actions().len(), 1);
}

#[test]
fn the_bar_closes_and_opens_the_menu() {
    let mut s = Screen::new(1080, 2400, &calculator(), &[]);
    s.press(TargetKind::Close, "");
    s.press(TargetKind::Menu, "");
    assert_eq!(s.view.take_actions(), [Action::Close, Action::Menu]);
    s.view.input(InputEvent::Key {
        key: Key::Escape,
        pressed: true,
        t_ns: 0,
    });
    assert_eq!(s.view.take_actions(), [Action::Close]);
    let close = s.target(TargetKind::Close, "");
    assert!(close.width >= 109 && close.height >= 109, "{close:?}");
}

#[test]
fn lists_toggles_and_sliders() {
    let nodes = [
        leaf(Widget::List, &[words(&["first", "second"]), i(3)]),
        leaf(Widget::Toggle, &[i(0), t("Sound")]),
        leaf(Widget::Slider, &[i(1), i(0), i(10), i(2)]),
        leaf(
            Widget::Slider,
            &[
                i(2),
                Value::Float(0.0),
                Value::Float(1.0),
                Value::Float(0.25),
            ],
        ),
    ];
    let states = [Value::Bool(false), i(0), Value::Float(0.0)];
    let mut s = Screen::new(1024, 768, &nodes, &states);
    s.press(TargetKind::Item, "second");
    assert_eq!(
        s.view.take_actions(),
        [Action::Event {
            handler: 3,
            argument: t("second")
        }]
    );
    s.press(TargetKind::Toggle, "Sound");
    s.assert_whole("toggled");
    s.press(TargetKind::Toggle, "Sound");
    // Both values are kept only as the last one.
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 0,
            value: Value::Bool(false)
        }]
    );

    let sliders: Vec<Target> = s
        .view
        .targets()
        .into_iter()
        .filter(|t| t.kind == TargetKind::Slider)
        .collect();
    let r = sliders[0].visible;
    let y = r.y + r.h / 2;
    s.drag((r.x + 2, y), (r.x + r.w - 1, y));
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 1,
            value: i(10)
        }]
    );
    s.assert_whole("slid");
    // Every value on the way is a step.
    s.touch(TouchPhase::Down, r.x + r.w - 1, y);
    let mut seen = Vec::new();
    for x in (r.x..r.x + r.w).rev().step_by(7) {
        s.touch(TouchPhase::Move, x, y);
        for a in s.view.take_actions() {
            let Action::Set {
                value: Value::Int(v),
                ..
            } = a
            else {
                panic!("{a:?}");
            };
            assert_eq!(v % 2, 0);
            seen.push(v);
        }
    }
    s.touch(TouchPhase::Up, r.x, y);
    assert_eq!(seen, [8, 6, 4, 2, 0]);

    let r = sliders[1].visible;
    s.tap(r.x + r.w - 1, r.y + r.h / 2);
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 2,
            value: Value::Float(1.0)
        }]
    );
}

fn note() -> Vec<Node> {
    let mut nodes: Vec<Node> = (0..30).map(|n| label(&format!("line {n}"))).collect();
    nodes.push(leaf(Widget::Input, &[i(0), t("Write here")]));
    nodes.push(button("Save", 0));
    nodes
}

#[test]
fn typing_on_the_screen_keyboard() {
    for (w, h) in [(1080, 2400), (320, 240), (1024, 768)] {
        let mut s = Screen::new(w, h, &note(), &[t("")]);
        assert!(s.view.keycaps().is_empty());
        s.press(TargetKind::Input, "");
        assert_eq!(s.view.editing(), Some(0));
        let field = s.target(TargetKind::Input, "");
        let keys_top = s.view.keycaps().iter().map(|c| c.rect.y).min().unwrap();
        assert_eq!(field.visible.h, field.height, "{w}x{h}: the field is cut");
        assert!(field.visible.y + field.visible.h <= keys_top, "{w}x{h}");
        s.assert_whole("keyboard open");

        s.key("SHIFT");
        for k in ["H", "i", "SPACE", "a", "l", "l", "x", "DEL"] {
            s.key(k);
        }
        s.key("?123");
        s.key("4");
        s.key("2");
        s.assert_whole("typed");
        assert_eq!(
            s.view.take_actions(),
            [Action::Set {
                state: 0,
                value: t("Hi all42")
            }]
        );
        // The cursor moves and typing goes there.
        s.key("<");
        s.key("<");
        s.key("ABC");
        s.key("s");
        assert_eq!(
            s.view.take_actions(),
            [Action::Set {
                state: 0,
                value: t("Hi alls42")
            }]
        );
        s.key("ENTER");
        assert_eq!(s.view.editing(), None);
        assert!(s.view.keycaps().is_empty());
        assert_eq!(s.view.take_actions(), []);
        s.assert_whole("keyboard shut");
        assert_eq!(s.target(TargetKind::Input, "").label, "Hi alls42");
    }
}

#[test]
fn hardware_keys_held_delete_and_a_state_set_by_the_app() {
    let mut s = Screen::new(1080, 2400, &note(), &[t("abcdef")]);
    s.press(TargetKind::Input, "");
    let press = |s: &mut Screen, key| {
        s.view.input(InputEvent::Key {
            key,
            pressed: true,
            t_ns: s.now,
        })
    };
    press(&mut s, Key::Char('g'));
    press(&mut s, Key::Home);
    press(&mut s, Key::Delete);
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 0,
            value: t("bcdefg")
        }]
    );
    press(&mut s, Key::End);
    let del = *s.view.keycaps().iter().find(|c| c.label == "DEL").unwrap();
    s.touch(TouchPhase::Down, del.rect.x + 5, del.rect.y + 5);
    for _ in 0..4 {
        s.now += 500_000_000;
        s.view.tick(s.now);
    }
    s.touch(TouchPhase::Up, del.rect.x + 5, del.rect.y + 5);
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 0,
            value: t("bc")
        }]
    );
    // A handler emptied the field; the view follows.
    s.states[0] = t("");
    s.show(&note());
    assert_eq!(s.view.editing(), Some(0));
    press(&mut s, Key::Char('z'));
    assert_eq!(
        s.view.take_actions(),
        [Action::Set {
            state: 0,
            value: t("z")
        }]
    );
    // The field is gone: so is the keyboard.
    s.show(&[label("done")]);
    assert_eq!(s.view.editing(), None);
    assert!(s.view.keycaps().is_empty());
    s.assert_whole("field gone");
}

#[test]
fn a_long_page_drags_and_glides_without_pressing() {
    let nodes: Vec<Node> = (0..40).map(|n| button(&format!("b{n}"), n)).collect();
    let mut s = Screen::new(1080, 2400, &nodes, &[]);
    let top = s.target(TargetKind::Button, "b0").visible;
    assert_eq!(s.target(TargetKind::Button, "b39").visible.h, 0);
    s.drag((540, 2000), (540, 1400));
    assert_eq!(s.view.take_actions(), []);
    assert!(s.target(TargetKind::Button, "b0").visible.y < top.y || top.h == 0);
    s.assert_whole("dragged");
    assert!(s.view.is_gliding(), "a fast drag glides on");
    let before = s.fb.1.clone();
    for _ in 0..200 {
        s.now += 33_000_000;
        s.view.tick(s.now);
    }
    assert!(!s.view.is_gliding());
    s.assert_whole("glided");
    assert_ne!(before, s.fb.1);
    // To the end by dragging alone, and the last button works.
    for _ in 0..30 {
        s.drag((540, 2000), (540, 600));
    }
    let last = s.target(TargetKind::Button, "b39");
    assert_eq!(last.visible.h, last.height);
    let (x, y) = Screen::middle(&last);
    s.now += 1_000_000_000;
    s.tap(x, y);
    assert_eq!(s.view.take_actions().len(), 1);
}

#[test]
fn a_scroll_part_scrolls_by_itself_and_keeps_its_place() {
    let rows: Vec<Node> = (0..40).map(|n| button(&format!("r{n}"), n)).collect();
    let nodes = [button("above", 0), node(Widget::Scroll, &[], rows)];
    let mut s = Screen::new(1080, 2400, &nodes, &[]);
    let above = s.target(TargetKind::Button, "above").visible;
    let (x, y) = Screen::middle(&s.target(TargetKind::Button, "r5"));
    s.drag((x, y), (x, y - 500));
    assert_eq!(s.target(TargetKind::Button, "above").visible, above);
    assert_eq!(s.target(TargetKind::Button, "r0").visible.h, 0);
    let moved = s.target(TargetKind::Button, "r8").visible;
    s.show(&nodes);
    assert_eq!(s.target(TargetKind::Button, "r8").visible, moved);
    s.assert_whole("inner scroll");
    assert_eq!(s.view.take_actions(), []);
}

#[test]
fn a_dialog_covers_the_rest() {
    let dialog = |open: bool| {
        vec![
            button("under", 0),
            node(
                Widget::Dialog,
                &[Value::Bool(open), t("Sure?")],
                vec![button("yes", 1)],
            ),
        ]
    };
    let mut s = Screen::new(1080, 2400, &dialog(false), &[]);
    let (x, y) = Screen::middle(&s.target(TargetKind::Button, "under"));
    s.paint();
    s.show(&dialog(true));
    s.assert_whole("dialog open");
    s.tap(x, y);
    assert_eq!(s.view.take_actions(), []);
    assert!(s.view.targets().iter().all(|t| t.label != "under"));
    s.press(TargetKind::Button, "yes");
    assert_eq!(s.view.take_actions().len(), 1);
    s.show(&dialog(false));
    s.assert_whole("dialog shut");
    s.now += 1_000_000_000;
    s.tap(x, y);
    assert_eq!(s.view.take_actions().len(), 1);
}

#[test]
fn drawing_what_changed_equals_drawing_all() {
    let mut seed = 0x5eed_u64;
    let mut below = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 9) % n.max(1)
    };
    for (w, h, rounds) in [(320, 240, 400), (640, 480, 150), (1080, 2400, 15)] {
        let states = [t("note"), Value::Bool(true), i(3)];
        let mut s = Screen::new(w, h, &[], &states);
        for round in 0..rounds {
            match below(8) {
                0 => {
                    let mut nodes = vec![label(&format!("value {}", below(100)))];
                    for _ in 0..below(8) {
                        nodes.push(match below(9) {
                            0 => leaf(Widget::Input, &[i(0)]),
                            1 => leaf(Widget::Toggle, &[i(1), t("on")]),
                            2 => leaf(Widget::Slider, &[i(2), i(0), i(9)]),
                            3 => leaf(Widget::Progress, &[Value::Float(0.3)]),
                            4 => node(
                                Widget::Card,
                                &[t("card")],
                                vec![label(&"word ".repeat(below(30) as usize))],
                            ),
                            5 => node(
                                Widget::Scroll,
                                &[],
                                (0..below(20))
                                    .map(|n| button(&format!("s{n}"), 1))
                                    .collect(),
                            ),
                            6 => node(
                                Widget::Dialog,
                                &[Value::Bool(below(3) == 0)],
                                vec![button("ok", 0)],
                            ),
                            7 => node(
                                Widget::Canvas,
                                &[i(40)],
                                vec![leaf(Widget::Circle, &[i(below(100) as i64), i(20), i(15)])],
                            ),
                            _ => button(&format!("b{}", below(5)), 0),
                        });
                    }
                    s.show(&nodes);
                }
                1 => {
                    let at =
                        |b: &mut dyn FnMut(u64) -> u64| (b(w as u64) as u32, b(h as u64) as u32);
                    let (a, b) = (at(&mut below), at(&mut below));
                    s.drag(a, b);
                }
                2 => s.tap(below(w as u64) as u32, below(h as u64) as u32),
                3 => {
                    s.now += 50_000_000;
                    s.view.tick(s.now);
                }
                4 => {
                    // A finger left down, and part of the painting done.
                    s.touch(
                        TouchPhase::Down,
                        below(w as u64) as u32,
                        below(h as u64) as u32,
                    );
                    s.view.paint(&mut s.fb);
                }
                5 => s.touch(
                    TouchPhase::Up,
                    below(w as u64) as u32,
                    below(h as u64) as u32,
                ),
                _ => {
                    let targets = s.view.targets();
                    if !targets.is_empty() {
                        let t = &targets[below(targets.len() as u64) as usize];
                        let id = t.id;
                        s.view.reveal(id);
                        if let Some(t) = s.view.targets().into_iter().find(|t| t.id == id) {
                            if t.visible.w > 0 && t.visible.h > 0 {
                                let (x, y) = Screen::middle(&t);
                                s.tap(x, y);
                            }
                        }
                    }
                }
            }
            s.view.take_actions();
            if below(3) != 0 || round + 1 == rounds {
                s.assert_whole(&format!("{w}x{h} round {round}"));
            } else {
                s.view.paint(&mut s.fb);
            }
        }
    }
}

#[test]
fn a_changed_label_redraws_only_its_line() {
    struct Count(Fb, u64);
    impl Framebuffer for Count {
        fn info(&self) -> FramebufferInfo {
            self.0 .0
        }
        fn pixels_mut(&mut self) -> &mut [u8] {
            &mut self.0 .1
        }
        fn present(&mut self, d: Rect) {
            self.1 += u64::from(d.w) * u64::from(d.h);
        }
    }
    let mut s = Screen::new(1080, 2400, &calculator(), &[]);
    let mut fb = Count(Fb::new(1080, 2400), 0);
    let mut calls = 0;
    while s.view.needs_paint() {
        s.view.paint(&mut fb);
        calls += 1;
    }
    assert!(calls > 1, "one call does a bounded part");
    assert_eq!(fb.1, 1080 * 2400);
    fb.1 = 0;
    let mut nodes = calculator();
    nodes[0] = label("1");
    s.show(&nodes);
    while s.view.needs_paint() {
        s.view.paint(&mut fb);
    }
    assert!(fb.1 > 0 && fb.1 < 1080 * 100, "{} pixels", fb.1);
    // Nothing changed, nothing to draw.
    s.show(&nodes);
    assert!(!s.view.needs_paint());
}

#[test]
fn rotation_keeps_the_view_usable() {
    let mut s = Screen::new(1080, 2400, &note(), &[t("kept")]);
    s.press(TargetKind::Input, "");
    let fb = Fb::new(2400, 1080);
    s.view.set_area(Rect {
        x: 0,
        y: 0,
        w: 2400,
        h: 1080,
    });
    s.fb = fb;
    s.paint();
    let field = s.target(TargetKind::Input, "");
    assert_eq!(field.visible.h, field.height);
    assert!(s
        .view
        .keycaps()
        .iter()
        .all(|c| c.rect.x + c.rect.w <= 2400 && c.rect.y + c.rect.h <= 1080));
    s.assert_whole("rotated");
}

#[test]
fn what_is_too_much_is_cut_and_said() {
    let theme = Theme::PHOSPHOR_GREEN;
    let many: Vec<Node> = (0..5000).map(|_| label("x")).collect();
    let mut s = Screen::new(640, 480, &many, &[]);
    assert!(s.view.boxes().len() <= MAX_NODES);
    s.paint();
    assert!(s.fb.has_color(theme.warning), "the cut is not said");

    let long = "a".repeat(100_000);
    let mut s = Screen::new(640, 480, &[leaf(Widget::Input, &[i(0)])], &[t(&long)]);
    let shown = s.target(TargetKind::Input, "").label;
    assert!(shown.ends_with("[cut]"), "{}", shown.len());
    assert_eq!(shown.chars().count(), 4096 + " [cut]".len());
    s.paint();
}

#[test]
fn a_bad_argument_shows_a_marked_box() {
    let theme = Theme::PHOSPHOR_GREEN;
    let bad = [
        leaf(Widget::Chart, &[t("not numbers")]),
        leaf(Widget::Button, &[t("no handler"), t("x")]),
        leaf(Widget::Slider, &[i(0), i(5), i(5)]),
        leaf(Widget::Line, &[i(0), i(0), i(1), i(1)]),
        node(Widget::Grid, &[t("three")], vec![]),
    ];
    for n in bad {
        let mut s = Screen::new(640, 480, std::slice::from_ref(&n), &[i(0)]);
        s.paint();
        assert!(s.fb.has_color(theme.error), "{:?}", n.widget);
        assert!(s
            .view
            .targets()
            .iter()
            .all(|t| matches!(t.kind, TargetKind::Close | TargetKind::Menu)));
    }
}

#[test]
fn every_widget_draws() {
    let numbers = Value::list(vec![i(1), i(5), i(2)]);
    let table = Value::list(vec![words(&["a", "b"]), words(&["c", "d"])]);
    let nodes = [
        label("text"),
        leaf(Widget::Title, &[t("title")]),
        button("button", 0),
        leaf(Widget::Buttons, &[words(&["x", "y"]), i(0)]),
        leaf(Widget::Input, &[i(0), t("hint")]),
        leaf(Widget::Slider, &[i(1), i(0), i(9)]),
        leaf(Widget::Toggle, &[i(1), t("toggle")]),
        leaf(Widget::List, &[words(&["item"]), i(0)]),
        leaf(Widget::Table, &[table]),
        leaf(Widget::Progress, &[Value::Float(0.5)]),
        leaf(Widget::Chart, std::slice::from_ref(&numbers)),
        leaf(Widget::Chart, &[numbers, t("bar")]),
        leaf(Widget::Gap, &[]),
        node(Widget::Row, &[], vec![label("in a row")]),
        node(Widget::Column, &[], vec![label("in a column")]),
        node(Widget::Grid, &[i(2)], vec![label("in a grid")]),
        node(Widget::Card, &[t("card")], vec![label("in a card")]),
        node(Widget::Scroll, &[], vec![label("in a scroll")]),
        node(
            Widget::Canvas,
            &[i(50)],
            vec![
                leaf(Widget::Line, &[i(0), i(0), i(100), i(50)]),
                leaf(Widget::Rect, &[i(1), i(1), i(9), i(9)]),
                leaf(Widget::Circle, &[i(50), i(25), i(9)]),
                leaf(Widget::Label, &[i(2), i(30), t("label")]),
            ],
        ),
        node(
            Widget::Dialog,
            &[Value::Bool(true), t("dialog")],
            vec![label("in a dialog")],
        ),
    ];
    let used: std::collections::BTreeSet<usize> = {
        fn walk(n: &Node, into: &mut std::collections::BTreeSet<usize>) {
            into.insert(n.widget as usize);
            n.children.iter().for_each(|c| walk(c, into));
        }
        let mut set = Default::default();
        nodes.iter().for_each(|n| walk(n, &mut set));
        set
    };
    assert_eq!(used.len(), WIDGETS.len());
    let theme = Theme::PHOSPHOR_GREEN;
    let mut s = Screen::new(1080, 2400, &nodes, &[t("v"), i(4)]);
    s.paint();
    assert!(!s.fb.has_color(theme.error), "a widget was marked bad");
}
