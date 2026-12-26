//! Draws hand-built app views to PPM files under `target/app-screens/`.
//! Convert them with `tools/ppm2png.py`.
//!
//! `cargo run -p tui --features apps --example app_screens`

use std::fs;
use std::time::Instant;

use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, PixelFormat, Rect, TouchPhase};
use tui::app::FontChoice;
use tui::apps::{AppView, TargetKind};
use tui::render::Theme;

struct Fb {
    info: FramebufferInfo,
    buf: Vec<u8>,
}

impl Fb {
    fn new(width: u32, height: u32) -> Self {
        let info = FramebufferInfo {
            width,
            height,
            stride_bytes: width * 4,
            format: PixelFormat::Xrgb8888,
        };
        Self {
            info,
            buf: vec![0; (width * height * 4) as usize],
        }
    }
    fn ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.info.width, self.info.height).into_bytes();
        for p in self.buf.chunks_exact(4) {
            out.extend_from_slice(&[p[2], p[1], p[0]]);
        }
        out
    }
}

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.info
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }
    fn present(&mut self, _dirty: Rect) {}
}

/// A node with every argument of its widget; those not given are `none`.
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
fn list(items: &[Value]) -> Value {
    Value::list(items.to_vec())
}
fn words(items: &[&str]) -> Value {
    Value::list(items.iter().map(|s| t(s)).collect())
}
fn text(s: &str, size: &str, color: &str) -> Node {
    let opt = |v: &str| if v.is_empty() { Value::None } else { t(v) };
    leaf(Widget::Text, &[t(s), opt(size), opt(color)])
}
fn button(label: &str, handler: i64, color: &str) -> Node {
    let color = if color.is_empty() {
        Value::None
    } else {
        t(color)
    };
    leaf(Widget::Button, &[t(label), i(handler), Value::None, color])
}

struct App {
    name: &'static str,
    title: &'static str,
    nodes: Vec<Node>,
    states: Vec<Value>,
}

fn apps() -> Vec<App> {
    let calculator = vec![
        text("12 * 34 + 5", "huge", ""),
        node(
            Widget::Grid,
            &[i(4)],
            vec![
                leaf(
                    Widget::Buttons,
                    &[t("7 8 9 / 4 5 6 * 1 2 3 - 0 . = +"), i(0)],
                ),
                button("C", 1, "warn"),
                button("( )", 1, ""),
                button("Ans", 1, ""),
                button("Del", 1, "bad"),
            ],
        ),
        leaf(
            Widget::List,
            &[words(&["6 * 7 = 42", "100 / 8 = 12.5", "2 + 2 = 4"]), i(2)],
        ),
    ];
    let notes = vec![
        node(
            Widget::Row,
            &[],
            vec![
                leaf(Widget::Input, &[i(0), t("New note")]),
                button("Add", 0, "accent"),
            ],
        ),
        leaf(
            Widget::List,
            &[
                words(&[
                    "Buy bread, eggs and coffee on the way home",
                    "Call the dentist about Thursday",
                    "Read the chapter on page tables and write down what is unclear",
                    "Water the plants",
                ]),
                i(1),
            ],
        ),
        node(
            Widget::Card,
            &[t("Settings")],
            vec![
                leaf(Widget::Toggle, &[i(1), t("Newest first")]),
                leaf(Widget::Slider, &[i(2), i(1), i(10), Value::None]),
            ],
        ),
    ];
    let stopwatch = vec![
        node(
            Widget::Card,
            &[],
            vec![
                text("00:42.7", "huge", "accent"),
                text("Running", "", "dim"),
            ],
        ),
        leaf(Widget::Progress, &[Value::Float(0.71)]),
        node(
            Widget::Row,
            &[],
            vec![
                button("Start", 0, "good"),
                button("Lap", 1, ""),
                button("Reset", 2, "bad"),
            ],
        ),
        node(
            Widget::Card,
            &[t("Laps")],
            vec![leaf(
                Widget::Table,
                &[list(&[
                    words(&["Lap", "Time", "Total"]),
                    words(&["1", "00:14.2", "00:14.2"]),
                    words(&["2", "00:13.9", "00:28.1"]),
                    words(&["3", "00:14.6", "00:42.7"]),
                ])],
            )],
        ),
        node(
            Widget::Canvas,
            &[i(36)],
            vec![
                leaf(Widget::Circle, &[i(50), i(18), i(17), t("dim")]),
                leaf(Widget::Line, &[i(50), i(18), i(50), i(4), t("accent")]),
                leaf(Widget::Line, &[i(50), i(18), i(60), i(24), t("warn")]),
                leaf(Widget::Rect, &[i(2), i(30), i(20), i(4), t("good")]),
                leaf(Widget::Label, &[i(72), i(2), t("sweep")]),
            ],
        ),
    ];
    let converter = vec![
        leaf(Widget::Title, &[t("Length")]),
        leaf(Widget::Input, &[i(0), t("Value")]),
        node(
            Widget::Grid,
            &[i(3)],
            vec![leaf(Widget::Buttons, &[words(&["m", "km", "mile"]), i(0)])],
        ),
        leaf(Widget::Slider, &[i(1), i(0), i(100), Value::None]),
        node(
            Widget::Card,
            &[t("Result")],
            vec![
                text("26.2 miles", "large", "accent"),
                text("42.165 km, 42165 m", "", "dim"),
            ],
        ),
        leaf(Widget::Gap, &[]),
        text(
            "Type a value, pick its unit and read the result. The slider sets the number of digits shown after the point.",
            "",
            "dim",
        ),
        node(
            Widget::Dialog,
            &[Value::Bool(false)],
            vec![button("Close", 1, "")],
        ),
    ];
    let numbers = |v: &[i64]| Value::list(v.iter().map(|&n| i(n)).collect());
    let monitor = vec![
        node(
            Widget::Grid,
            &[i(2)],
            vec![
                node(
                    Widget::Card,
                    &[t("CPU")],
                    vec![text("63 %", "large", "good")],
                ),
                node(
                    Widget::Card,
                    &[t("Heat")],
                    vec![text("41 C", "large", "warn")],
                ),
            ],
        ),
        leaf(
            Widget::Chart,
            &[numbers(&[20, 35, 30, 55, 63, 48, 70, 66, 52, 63])],
        ),
        leaf(
            Widget::Chart,
            &[numbers(&[5, 9, 4, 12, 8, 15, 11]), t("bar")],
        ),
        leaf(
            Widget::Table,
            &[list(&[
                words(&["Core", "MHz", "Load"]),
                words(&["0", "1804", "41 %"]),
                words(&["4", "2419", "88 %"]),
                words(&["7", "3187", "12 %"]),
            ])],
        ),
        node(
            Widget::Scroll,
            &[],
            (1..=12)
                .map(|n| text(&format!("log line {n}: all is well"), "small", "dim"))
                .collect(),
        ),
    ];
    let dialog = vec![
        button("Delete all", 0, "bad"),
        node(
            Widget::Dialog,
            &[Value::Bool(true), t("Delete every note?")],
            vec![
                text("This cannot be undone.", "", ""),
                node(
                    Widget::Row,
                    &[],
                    vec![button("Keep", 1, ""), button("Delete", 2, "bad")],
                ),
            ],
        ),
    ];
    let app = |name, title, nodes, states: &[Value]| App {
        name,
        title,
        nodes,
        states: states.to_vec(),
    };
    vec![
        app("calculator", "Calculator", calculator, &[]),
        app("notes", "Notes", notes, &[t(""), Value::Bool(true), i(4)]),
        app("stopwatch", "Stopwatch", stopwatch, &[]),
        app("converter", "Converter", converter, &[t("42.165"), i(40)]),
        app("monitor", "Monitor", monitor, &[]),
        app("dialog", "Notes", dialog, &[]),
    ]
}

fn paint(view: &mut AppView, fb: &mut Fb) {
    while view.needs_paint() {
        view.paint(fb);
    }
}

fn view_of(app: &App, width: u32, height: u32) -> (AppView, Fb) {
    let fb = Fb::new(width, height);
    // The phone's panel is about 395 dots to the inch.
    let dpi = (width == 1080 || height == 1080).then_some(395);
    let area = Rect {
        x: 0,
        y: 0,
        w: width,
        h: height,
    };
    let mut view = AppView::new(fb.info, area, Theme::PHOSPHOR_GREEN, FontChoice::Auto, dpi);
    view.show(app.title, &app.nodes, &|n| app.states.get(n).cloned());
    (view, fb)
}

fn touch(view: &mut AppView, phase: TouchPhase, x: u32, y: u32, t_ns: u64) {
    view.input(InputEvent::Touch {
        slot: 0,
        phase,
        x,
        y,
        t_ns,
    });
}

fn main() -> std::io::Result<()> {
    let dir = "target/app-screens";
    fs::create_dir_all(dir)?;
    let apps = apps();
    for (w, h) in [(1080, 2400), (1024, 768), (320, 240)] {
        for app in &apps {
            let (mut view, mut fb) = view_of(app, w, h);
            paint(&mut view, &mut fb);
            fs::write(format!("{dir}/{}-{w}x{h}.ppm", app.name), fb.ppm())?;
            if app.name != "notes" {
                continue;
            }
            // The keyboard open in the note field.
            let field = view
                .targets()
                .into_iter()
                .find(|t| t.kind == TargetKind::Input);
            if let Some(f) = field {
                let (x, y) = (f.visible.x + f.visible.w / 2, f.visible.y + f.visible.h / 2);
                touch(&mut view, TouchPhase::Down, x, y, 1_000_000_000);
                touch(&mut view, TouchPhase::Up, x, y, 1_050_000_000);
                paint(&mut view, &mut fb);
                fs::write(format!("{dir}/keyboard-{w}x{h}.ppm"), fb.ppm())?;
            }
        }
    }

    // Times of a whole picture and of one changed line.
    let monitor = &apps[4];
    let (mut view, mut fb) = view_of(monitor, 1080, 2400);
    paint(&mut view, &mut fb);
    let runs = 100;
    let start = Instant::now();
    for _ in 0..runs {
        view.invalidate();
        paint(&mut view, &mut fb);
    }
    let full = start.elapsed() / runs;
    let mut nodes = monitor.nodes.clone();
    let start = Instant::now();
    for n in 0..runs {
        nodes[0].children[0].children[0].args[0] = t(if n % 2 == 0 { "64 %" } else { "63 %" });
        view.show(monitor.title, &nodes, &|_| None);
        paint(&mut view, &mut fb);
    }
    let one = start.elapsed() / runs;
    println!("1080x2400 on this computer: full paint {full:?}, one label changed {one:?}");
    Ok(())
}
