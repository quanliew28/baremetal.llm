//! Real apps: compiled, run by the machine, drawn on a phone's screen and
//! used by touch.
#![cfg(feature = "apps")]

use std::rc::Rc;

use applang::builtins::HostCall;
use applang::program::Use;
use applang::vm::{Entry, Host, Limits, Run, Vm};
use applang::Value;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, PixelFormat, Rect, TouchPhase};
use tui::app::FontChoice;
use tui::apps::{Action, AppView, TargetKind};
use tui::render::Theme;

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

struct Clock(f64);

impl Host for Clock {
    fn call(&mut self, call: HostCall, _: &[Value]) -> Result<Value, String> {
        match call {
            HostCall::Now => Ok(Value::Float(self.0)),
            _ => Ok(Value::Int(1)),
        }
    }
}

struct Phone {
    vm: Vm,
    view: AppView,
    fb: Fb,
    clock: Clock,
    now: u64,
}

impl Phone {
    fn open(name: &str) -> Self {
        let path = format!(
            "{}/../applang/tests/apps/{name}.tap",
            env!("CARGO_MANIFEST_DIR")
        );
        let program = applang::compile::compile(&std::fs::read_to_string(path).unwrap()).unwrap();
        let uses = [Use::Storage, Use::Time, Use::Telemetry];
        let (w, h) = (1080, 2400);
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: PixelFormat::Xrgb8888,
        };
        let area = Rect { x: 0, y: 0, w, h };
        let mut phone = Self {
            vm: Vm::new(Rc::new(program), &uses, Limits::default()).unwrap(),
            view: AppView::new(
                info,
                area,
                Theme::PHOSPHOR_GREEN,
                FontChoice::Auto,
                Some(395),
            ),
            fb: Fb(info, vec![0; (w * h * 4) as usize]),
            clock: Clock(100.0),
            now: 0,
        };
        phone.run(Entry::Init, Value::None);
        phone.show();
        phone
    }

    fn run(&mut self, entry: Entry, argument: Value) {
        self.vm.start(entry, argument);
        loop {
            match self.vm.run(20_000, &mut self.clock) {
                Run::Done => return,
                Run::Paused => {}
                Run::Trapped(trap) => panic!("{trap:?}"),
            }
        }
    }

    fn show(&mut self) {
        self.run(Entry::View, Value::None);
        let names = self.vm.program().states.clone();
        let vm = &self.vm;
        self.view.show("App", vm.view(), &|i| {
            names.get(i).and_then(|n| vm.state(n)).cloned()
        });
        while self.view.needs_paint() {
            self.view.paint(&mut self.fb);
        }
    }

    fn act(&mut self) {
        for action in self.view.take_actions() {
            match action {
                Action::Event { handler, argument } => self.run(Entry::Event(handler), argument),
                Action::Set { state, value } => assert!(self.vm.set_state(state, value)),
                other => panic!("{other:?}"),
            }
        }
        self.show();
    }

    fn touch(&mut self, r: Rect) {
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            self.now += 60_000_000;
            self.view.input(InputEvent::Touch {
                slot: 0,
                phase,
                x: r.x + r.w / 2,
                y: r.y + r.h / 2,
                t_ns: self.now,
            });
        }
        self.act();
    }

    fn press(&mut self, kind: TargetKind, label: &str) {
        let find = |view: &AppView| {
            view.targets()
                .into_iter()
                .find(|t| t.kind == kind && (label.is_empty() || t.label == label))
                .unwrap_or_else(|| panic!("no {kind:?} {label:?}: {:?}", view.targets()))
        };
        let id = find(&self.view).id;
        self.view.reveal(id);
        self.touch(find(&self.view).visible);
    }

    fn write(&mut self, keys: &[&str]) {
        for key in keys {
            let caps = self.view.keycaps();
            let cap = caps.iter().find(|c| c.label == *key).unwrap();
            self.touch(cap.rect);
        }
    }

    fn state(&self, name: &str) -> String {
        let value = self.vm.state(name).unwrap();
        value.show(1000)
    }
}

#[test]
fn calculator() {
    let mut p = Phone::open("calculator");
    for key in ["1", "2", "*", "3", "4", "="] {
        p.press(TargetKind::Button, key);
    }
    assert_eq!(p.state("shown"), "408");
    assert!(p.state("history").contains("12*34 = 408"));
    p.press(TargetKind::Button, "C");
    assert_eq!(p.state("shown"), "");
}

#[test]
fn stopwatch() {
    let mut p = Phone::open("stopwatch");
    p.press(TargetKind::Button, "Start");
    p.clock.0 += 75.0;
    p.press(TargetKind::Button, "Lap");
    assert!(p.state("laps").contains("01:15"));
    p.press(TargetKind::Button, "Stop");
    p.clock.0 += 60.0;
    p.press(TargetKind::Button, "Lap");
    assert!(!p.state("laps").contains("02:15"));
}

#[test]
fn notes() {
    let mut p = Phone::open("notes");
    p.press(TargetKind::Input, "");
    p.write(&["m", "i", "l", "k"]);
    assert_eq!(p.state("draft"), "milk");
    p.press(TargetKind::Button, "Save");
    assert!(p.state("notes").contains("milk"));
    p.press(TargetKind::Item, "milk");
    assert!(!p.state("notes").contains("milk"));
}

#[test]
fn every_sample_app_opens() {
    for name in [
        "canvas",
        "chart",
        "converter",
        "countdown",
        "dice",
        "monitor",
        "scientific",
        "tip",
        "todo",
    ] {
        let mut p = Phone::open(name);
        assert!(p.fb.1.iter().any(|b| *b != 0), "{name}");
        p.show();
    }
}
