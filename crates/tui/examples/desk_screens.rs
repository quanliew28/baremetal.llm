//! Draws the launcher and the built-in apps to PPM files under
//! `target/desk-screens/`. Convert them with `tools/ppm2png.py`.
//!
//! `cargo run --release -p tui --features apps --example desk_screens`
//!
//! It also says how long the longest turn of the desk took with each app.

use std::fs;
use std::time::{Duration, Instant};

use persist::RamStore;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, PixelFormat, Rect, TouchPhase};
use tui::apps::desk::Desk;
use tui::apps::TargetKind;
use tui::guest::{Guest, GuestContext};

/// Handlers that run until stopped, each heavy in its own way.
const LOOPS: [(&str, &str); 4] = [
    ("plain", "    while true:\n        pass\n"),
    (
        "sums",
        "    l = range(4000)\n    while true:\n        x = sum(l)\n",
    ),
    (
        "sorts",
        "    l = range(4000)\n    while true:\n        x = sort(l)\n",
    ),
    (
        "texts",
        "    s = \"abcdefgh\"\n    for i in range(12):\n        s = s + s\n    while true:\n        x = upper(s)\n",
    ),
];

struct Fb(FramebufferInfo, Vec<u8>);

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.0
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.1
    }
    fn present(&mut self, _: Rect) {}
}

struct Run<'d, 'a> {
    desk: &'d mut Desk<'a>,
    fb: Fb,
    now: u64,
    dir: String,
    worst: Duration,
}

impl Run<'_, '_> {
    fn context(&self) -> GuestContext {
        GuestContext {
            now_ns: self.now,
            temp_mc: Some(41_500),
            heap_total: 8 << 30,
            heap_free: 6 << 30,
            heap_largest: 1 << 30,
            battery_percent: Some(80),
        }
    }

    fn step(&mut self) {
        let context = self.context();
        let begun = Instant::now();
        self.desk.step(&mut self.fb, &context);
        self.worst = self.worst.max(begun.elapsed());
    }

    fn settle(&mut self) {
        for _ in 0..200 {
            self.now += 20_000_000;
            self.step();
            if !self.desk.is_busy() {
                break;
            }
        }
    }

    fn touch(&mut self, r: Rect) {
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            self.now += 60_000_000;
            self.desk.input(InputEvent::Touch {
                slot: 0,
                phase,
                x: r.x + r.w / 2,
                y: r.y + r.h / 2,
                t_ns: self.now,
            });
        }
        self.settle();
    }

    /// The `nth` button or item with this label.
    fn tap(&mut self, label: &str, nth: usize) {
        let view = self.desk.view().expect("a screen");
        let found = view
            .targets()
            .into_iter()
            .filter(|t| t.label == label && t.kind != TargetKind::Input)
            .nth(nth);
        let Some(id) = found.map(|t| t.id) else {
            eprintln!("no \"{label}\"");
            return;
        };
        self.desk.reveal(id);
        self.settle();
        let targets = self.desk.view().expect("a screen").targets();
        if let Some(t) = targets.into_iter().find(|t| t.id == id) {
            self.touch(t.visible);
        }
    }

    fn shot(&self, name: &str) {
        let info = self.fb.0;
        let mut out = format!("P6\n{} {}\n255\n", info.width, info.height).into_bytes();
        for p in self.fb.1.chunks_exact(4) {
            out.extend_from_slice(&[p[2], p[1], p[0]]);
        }
        fs::write(format!("{}/{name}.ppm", self.dir), out).expect("write");
    }
}

fn main() {
    let dir = "target/desk-screens".to_string();
    fs::create_dir_all(&dir).expect("dir");
    for (w, h) in [(320, 240), (1024, 768), (1080, 2400)] {
        let mut files = RamStore::new(8 << 20);
        let mut desk = Desk::new(&mut files);
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: PixelFormat::Xrgb8888,
        };
        let mut run = Run {
            desk: &mut desk,
            fb: Fb(info, vec![0; (w * h * 4) as usize]),
            now: 1_000_000_000,
            dir: dir.clone(),
            worst: Duration::ZERO,
        };
        let context = run.context();
        run.desk.open("", &mut run.fb, &context).expect("opens");
        run.settle();
        let size = format!("{w}x{h}");
        run.shot(&format!("{size}-launcher"));
        run.tap("More", 0);
        run.shot(&format!("{size}-menu"));
        run.tap("Source", 0);
        run.shot(&format!("{size}-source"));
        run.tap("Back", 0);
        run.tap("Versions", 0);
        run.shot(&format!("{size}-versions"));
        for name in ["calculator", "notes", "stopwatch", "converter", "monitor"] {
            run.desk.open_app(name).expect("an app");
            run.worst = Duration::ZERO;
            run.settle();
            match name {
                "calculator" => {
                    for key in ["1", "2", "*", "3", "4", "=", "1", "/", "0", "="] {
                        run.tap(key, 0);
                    }
                }
                "notes" => {
                    // Entered through the app, as typing would.
                    let manager = run.desk.manager().expect("apps");
                    manager.enter(0, applang::Value::text("buy oat milk"));
                    run.settle();
                    run.tap("Add", 0);
                }
                "stopwatch" => {
                    run.tap("Start", 0);
                    run.now += 75_000_000_000;
                    run.settle();
                    run.tap("Lap", 0);
                }
                "monitor" => {
                    for _ in 0..40 {
                        run.now += 200_000_000;
                        run.settle();
                    }
                }
                _ => {}
            }
            run.shot(&format!("{size}-{name}"));
            for _ in 0..300 {
                run.now += 100_000_000;
                run.step();
            }
            println!("{size} {name}: worst turn {:?}", run.worst);
        }
        for (what, body) in LOOPS {
            let source = format!(
                "app \"{what}\"\nstate s = \"\"\nstate l = []\nview:\n    button(\"go\", go)\non go():\n{body}"
            );
            run.desk
                .install(&source, app_host::model::Origin::User, "measure")
                .expect("installs");
            run.desk.open_app(what).expect("opens");
            run.settle();
            run.worst = Duration::ZERO;
            run.tap("go", 0);
            println!("{size} loop {what}: worst turn {:?}", run.worst);
        }
        let loops = "app \"Looper\"\nview:\n    button(\"go\", go)\non go():\n    while true:\n        pass\n";
        run.desk
            .install(loops, app_host::model::Origin::User, "loops")
            .expect("installs");
        run.desk.open_app("looper").expect("opens");
        run.settle();
        run.tap("go", 0);
        run.shot(&format!("{size}-trouble"));
    }
}
