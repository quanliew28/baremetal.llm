//! The launcher and the built-in apps used by touch, on a phone's screen,
//! over a store in memory.
#![cfg(feature = "apps")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use app_host::manager::Manager;
use app_host::model::{AppId, Origin};
use persist::RamStore;
use platform_api::{Framebuffer, FramebufferInfo, InputEvent, Key, PixelFormat, Rect, TouchPhase};
use storage_api::FileStore;
use tui::apps::desk::{Desk, Face};
use tui::apps::TargetKind;
use tui::guest::{Guest, GuestContext};

struct Counting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn count(by: isize) {
    let _ = LIVE.try_with(|l| l.set(l.get() + by));
}

// Counts the bytes this thread holds.
// SAFETY: every request goes on to `System` unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: a block `System` gave with this layout.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn live() -> isize {
    LIVE.with(Cell::get)
}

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

struct Phone<'a> {
    desk: Desk<'a>,
    fb: Fb,
    now: u64,
}

impl<'a> Phone<'a> {
    fn sized(files: &'a mut RamStore, width: u32, height: u32) -> Self {
        let info = FramebufferInfo {
            width,
            height,
            stride_bytes: width * 4,
            format: PixelFormat::Xrgb8888,
        };
        Self {
            desk: Desk::new(files),
            fb: Fb(info, vec![0; (width * height * 4) as usize]),
            now: 1_000_000_000,
        }
    }

    fn new(files: &'a mut RamStore) -> Self {
        let mut phone = Self::sized(files, 480, 1000);
        phone.open("");
        phone
    }

    fn context(&self) -> GuestContext {
        GuestContext {
            now_ns: self.now,
            temp_mc: Some(40_000),
            heap_total: 8 << 30,
            heap_free: 6 << 30,
            heap_largest: 1 << 30,
            battery_percent: None,
        }
    }

    fn open(&mut self, argument: &str) {
        let context = self.context();
        self.desk.open(argument, &mut self.fb, &context).unwrap();
        self.settle();
    }

    fn step(&mut self) -> bool {
        self.now += 5_000_000;
        let context = self.context();
        self.desk.step(&mut self.fb, &context)
    }

    /// Turns until nothing is left to do; false if the desk closed.
    fn settle(&mut self) -> bool {
        for _ in 0..2000 {
            if !self.step() {
                return false;
            }
            if !self.desk.is_busy() {
                return true;
            }
        }
        true
    }

    fn touch(&mut self, r: Rect) -> bool {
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
        self.settle()
    }

    fn labels(&self) -> Vec<String> {
        let view = self.desk.view().unwrap();
        view.targets().into_iter().map(|t| t.label).collect()
    }

    fn has(&self, label: &str) -> bool {
        self.labels().iter().any(|l| l == label)
    }

    /// Touches the `nth` target of this kind and label, after scrolling to it.
    fn tap_nth(&mut self, kind: TargetKind, label: &str, nth: usize) -> bool {
        let find = |p: &Self| {
            p.desk
                .view()
                .unwrap()
                .targets()
                .into_iter()
                .filter(|t| t.kind == kind && (label.is_empty() || t.label == label))
                .nth(nth)
        };
        let id = find(self)
            .unwrap_or_else(|| panic!("no {kind:?} {label:?} in {:?}", self.labels()))
            .id;
        self.desk.reveal(id);
        self.settle();
        let at = find(self).unwrap().visible;
        assert!(at.w > 0 && at.h > 0, "{label} is not on the screen");
        self.touch(at)
    }

    fn tap(&mut self, label: &str) -> bool {
        self.tap_nth(TargetKind::Button, label, 0)
    }

    fn tap_item(&mut self, label: &str) {
        self.tap_nth(TargetKind::Item, label, 0);
    }

    fn bar(&mut self, kind: TargetKind) -> bool {
        self.tap_nth(kind, "", 0)
    }

    fn type_keys(&mut self, keys: &str) {
        for key in keys.chars() {
            let key = key.to_string();
            let caps = self.desk.view().unwrap().keycaps();
            let rect = caps.iter().find(|c| c.label == key).unwrap().rect;
            self.touch(rect);
        }
    }

    fn state(&self, app: &str, name: &str) -> String {
        let id = AppId::new(app).unwrap();
        self.desk
            .apps()
            .unwrap()
            .state(&id, name)
            .unwrap_or_else(|| panic!("{app} has no {name}"))
            .show(2000)
    }

    fn app(&mut self, name: &str) {
        self.tap(name);
        assert_eq!(
            self.desk.face(),
            &Face::App(AppId::from_name(name)),
            "{name}"
        );
    }

    fn launcher(&mut self) {
        self.bar(TargetKind::Menu);
        assert_eq!(self.desk.face(), &Face::Launcher);
    }

    fn manager(&mut self) -> &mut Manager<'a> {
        self.desk.manager().unwrap()
    }
}

fn store() -> RamStore {
    RamStore::new(8 << 20)
}

fn id(name: &str) -> AppId {
    AppId::new(name).unwrap()
}

#[test]
fn the_launcher_lists_the_built_in_apps() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    for name in ["Calculator", "Notes", "Stopwatch", "Converter", "Monitor"] {
        assert!(p.has(name), "{name}: {:?}", p.labels());
    }
    let calc = p.manager().manifest(&id("calculator")).unwrap().clone();
    assert_eq!(calc.active, 1);
    let v = p.manager().version(&id("calculator"), 1).unwrap();
    assert_eq!(v.origin, Origin::Template);
    assert!(v.tested.trusted_passed >= 5);
    assert!(!p.bar(TargetKind::Close));
    assert_eq!(p.desk.face(), &Face::Closed);
}

#[test]
fn calculator_by_touch_keeps_its_state() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Calculator");
    for key in ["1", "2", "*", "3", "4", "="] {
        p.tap(key);
    }
    assert_eq!(p.state("calculator", "shown"), "408");
    assert!(p.has("12*34 = 408"), "the history is on the screen");
    for key in ["C", "7", "/", "0", "="] {
        p.tap(key);
    }
    assert_eq!(p.state("calculator", "note"), "Cannot divide by zero");
    assert_eq!(p.desk.face(), &Face::App(id("calculator")));
    p.launcher();
    assert!(p.manager().is_open(&id("calculator")));
    p.app("Calculator");
    assert_eq!(p.state("calculator", "shown"), "7/0");
    p.bar(TargetKind::Close);
    assert!(!p.manager().is_open(&id("calculator")));
    p.app("Calculator");
    assert!(p.state("calculator", "history").contains("12*34 = 408"));
    p.tap_item("12*34 = 408");
    assert_eq!(p.state("calculator", "shown"), "408");
}

#[test]
fn notes_by_typing() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Notes");
    p.tap_nth(TargetKind::Input, "", 0);
    p.type_keys("milk");
    assert_eq!(p.state("notes", "draft"), "milk");
    p.tap("Add");
    assert_eq!(p.state("notes", "notes"), "[\"milk\"]");
    p.tap_item("milk");
    p.tap("Delete");
    assert_eq!(p.state("notes", "notes"), "[]");
}

#[test]
fn stopwatch_converter_and_monitor_by_touch() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Stopwatch");
    p.tap("Start");
    p.now += 75_000_000_000;
    p.settle();
    p.tap("Lap");
    p.tap("Stop");
    assert!(p.state("stopwatch", "laps").contains("01:15"));
    assert_eq!(p.state("stopwatch", "running"), "false");
    p.launcher();

    p.app("Converter");
    p.tap("Temp");
    p.tap("F");
    assert_eq!(p.state("converter", "group"), "Temp");
    assert_eq!(p.state("converter", "unit"), "F");
    p.launcher();

    p.app("Monitor");
    p.now += 2_000_000_000;
    p.tap("Measure now");
    assert_eq!(p.state("monitor", "temp"), "40");
    // The platform cannot tell the battery: said, not made up.
    assert_eq!(p.state("monitor", "charge"), "unknown");
    assert_eq!(p.state("monitor", "total"), (8u64 << 30).to_string());
}

#[test]
fn two_apps_stay_open() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Calculator");
    p.tap("5");
    p.launcher();
    p.app("Stopwatch");
    p.tap("Start");
    p.launcher();
    assert!(p.manager().is_open(&id("calculator")));
    assert!(p.manager().is_open(&id("stopwatch")));
    p.app("Calculator");
    assert_eq!(p.state("calculator", "shown"), "5");
    assert_eq!(p.state("stopwatch", "running"), "true");
}

#[test]
fn a_broken_update_is_refused_and_the_old_one_goes_on() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Calculator");
    p.tap("9");
    // Adds wrongly: its own tests are gone, the trusted ones are not.
    let broken = app_host::builtin::APPS[0]
        .1
        .replace("result = calc(shown)", "result = 1")
        .split("test \"adds\"")
        .next()
        .unwrap()
        .to_string();
    let refused = p.desk.install(&broken, Origin::Model, "broken");
    assert!(refused.unwrap_err().contains("trusted test"));
    assert_eq!(p.manager().manifest(&id("calculator")).unwrap().active, 1);
    p.settle();
    p.tap("+");
    p.tap("1");
    p.tap("=");
    assert_eq!(p.state("calculator", "shown"), "10");
}

const LOOPER: &str = "app \"Looper\"\nview:\n    button(\"spin\", spin)\n    button(\"grow\", grow)\nstate s = \"x\"\non spin():\n    while true:\n        pass\non grow():\n    while true:\n        s = s + s\n";

#[test]
fn an_app_that_loops_or_eats_memory_leaves_the_desk_usable() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.desk.install(LOOPER, Origin::User, "bad").unwrap();
    p.settle();
    for (button, said) in [("spin", "OutOfFuel"), ("grow", "OutOfMemory")] {
        if p.desk.face() != &Face::App(id("looper")) {
            p.app("Looper");
        }
        p.tap(button);
        let Face::Trouble(who, what) = p.desk.face().clone() else {
            panic!("{button}: {:?}", p.desk.face());
        };
        assert_eq!(who, id("looper"));
        assert!(what.contains(said), "{what}");
        assert!(p.has("Restart") && p.has("Close"));
        p.tap("Restart");
        assert_eq!(p.desk.face(), &Face::App(id("looper")));
        p.launcher();
    }
    p.app("Calculator");
    p.tap("3");
    assert_eq!(p.state("calculator", "shown"), "3");
    p.launcher();
    // The third failure: it is not started by itself any more.
    p.app("Looper");
    p.tap("spin");
    p.tap("Close");
    p.tap("Looper");
    assert!(matches!(p.desk.face(), Face::Trouble(..)));
    p.tap("Restart");
    assert_eq!(p.desk.face(), &Face::App(id("looper")));
}

#[test]
fn a_long_loop_is_cut_into_turns() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.desk.install(LOOPER, Origin::User, "bad").unwrap();
    p.settle();
    p.app("Looper");
    let r = p.desk.view().unwrap().targets();
    let r = r.iter().find(|t| t.label == "spin").unwrap().visible;
    for phase in [TouchPhase::Down, TouchPhase::Up] {
        p.desk.input(InputEvent::Touch {
            slot: 0,
            phase,
            x: r.x + 1,
            y: r.y + 1,
            t_ns: p.now,
        });
    }
    p.step();
    p.step();
    // Still running, and the desk goes on taking turns and input.
    assert!(p.desk.is_busy());
    assert_eq!(p.desk.face(), &Face::App(id("looper")));
    p.bar(TargetKind::Menu);
    assert_eq!(p.desk.face(), &Face::Launcher);
}

#[test]
fn go_back_a_version_and_take_back_by_touch() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    let second = app_host::builtin::APPS[1]
        .1
        .replace("\"Add\", keep", "\"Put\", keep")
        .split("test \"adds")
        .next()
        .unwrap()
        .to_string();
    // The trusted tests press "Add", so this is another app.
    let second = second.replace("app \"Notes\"", "app \"Jot\"");
    p.desk.install(&second, Origin::User, "first").unwrap();
    let third = second.replace("\"Put\", keep", "\"Store\", keep");
    p.desk.install(&third, Origin::Model, "renamed").unwrap();
    p.settle();
    assert_eq!(p.manager().manifest(&id("jot")).unwrap().active, 2);
    let at = p.manager().list().iter().position(|m| m.id == id("jot"));
    p.tap_nth(TargetKind::Button, "More", at.unwrap());
    assert_eq!(p.desk.face(), &Face::Menu(id("jot")));
    p.tap("Versions");
    p.tap("Go back to 1");
    assert_eq!(p.desk.face(), &Face::ConfirmVersion(id("jot"), 1));
    p.tap("Cancel");
    assert_eq!(p.manager().manifest(&id("jot")).unwrap().active, 2);
    p.tap("Go back to 1");
    p.tap("Yes");
    assert_eq!(p.manager().manifest(&id("jot")).unwrap().active, 1);
    p.launcher();
    p.app("Jot");
    assert!(p.has("Put"));
    p.launcher();
    p.tap_nth(TargetKind::Button, "More", at.unwrap());
    p.tap("Versions");
    p.tap("Use version 2");
    p.tap("Yes");
    assert_eq!(p.manager().manifest(&id("jot")).unwrap().active, 2);
    p.tap("Back");
    p.tap("Take back");
    assert_eq!(p.manager().manifest(&id("jot")).unwrap().active, 1);
}

#[test]
fn source_is_shown_and_remove_asks_first() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    // Apps are listed by id: Calculator is the first.
    p.tap_nth(TargetKind::Button, "More", 0);
    p.tap("Source");
    assert_eq!(p.desk.face(), &Face::Source(id("calculator")));
    assert_eq!(p.labels().iter().filter(|l| *l == "Back").count(), 1);
    p.tap("Back");
    p.tap("Remove");
    p.tap("Cancel");
    assert!(p.manager().manifest(&id("calculator")).is_ok());
    p.tap("Remove");
    p.tap("Yes, remove");
    assert_eq!(p.desk.face(), &Face::Launcher);
    assert!(!p.has("Calculator"));
    drop(p);
    // It stays removed.
    let p = Phone::new(&mut files);
    assert!(!p.has("Calculator"));
    assert!(p.has("Notes"));
}

#[test]
fn no_apps_and_thirty_two_apps() {
    for (width, height) in [(320, 240), (1024, 768), (1080, 2400)] {
        let mut files = store();
        let mut p = Phone::sized(&mut files, width, height);
        p.open("");
        let ids: Vec<AppId> = p.manager().list().iter().map(|m| m.id.clone()).collect();
        for app in &ids {
            p.manager().remove(app).unwrap();
        }
        p.settle();
        assert_eq!(p.labels().len(), 6, "{:?}", p.labels());
        p.tap("Add the built-in apps");
        assert_eq!(p.manager().list().len(), ids.len());
        for app in &ids {
            p.manager().remove(app).unwrap();
        }
        p.settle();
        p.desk.install(LOOPER, Origin::User, "one").unwrap();
        p.settle();
        assert!(p.has("Looper"));
        for _ in 1..32 {
            p.manager()
                .install_new(LOOPER, Origin::User, "more", &[])
                .unwrap();
        }
        p.settle();
        assert_eq!(p.labels().iter().filter(|l| *l == "More").count(), 32);
        p.tap_nth(TargetKind::Button, "More", 31);
        assert!(matches!(p.desk.face(), Face::Menu(_)), "{width}x{height}");
    }
}

#[test]
fn an_app_is_named_by_enough_of_its_name() {
    let mut files = store();
    let mut p = Phone::sized(&mut files, 480, 1000);
    p.open("calc");
    assert_eq!(p.desk.face(), &Face::App(id("calculator")));
    for (asked, app) in [("Stopwatch", "stopwatch"), ("conveter", "converter")] {
        p.open(asked);
        assert_eq!(p.desk.face(), &Face::App(id(app)), "{asked}");
    }
    let context = p.context();
    let why = p.desk.open("o", &mut p.fb, &context).unwrap_err();
    assert!(why.contains("several") && why.contains("notes"), "{why}");
    let why = p.desk.open("chess", &mut p.fb, &context).unwrap_err();
    assert!(why.contains("calculator, converter"), "{why}");
}

#[test]
fn a_new_desk_on_the_same_store_finds_everything() {
    let mut files = store();
    {
        let mut p = Phone::new(&mut files);
        p.desk.install(LOOPER, Origin::User, "mine").unwrap();
        p.settle();
        p.app("Calculator");
        p.tap("8");
        p.desk.close();
    }
    let mut p = Phone::new(&mut files);
    assert_eq!(p.manager().list().len(), 6);
    p.app("Calculator");
    assert_eq!(p.state("calculator", "shown"), "8");
    let refused = p.desk.install(
        "app \"Calculator\"\nview:\n    text(\"no\")\n",
        Origin::User,
        "after a restart",
    );
    assert!(refused.unwrap_err().contains("trusted test"));
}

#[test]
fn opening_and_closing_a_thousand_times_does_not_grow() {
    let mut files = store();
    let mut p = Phone::sized(&mut files, 160, 128);
    p.open("");
    // One app, so that the launcher is quick to draw a thousand times.
    for other in ["notes", "stopwatch", "converter", "monitor"] {
        p.manager().remove(&id(other)).unwrap();
    }
    p.desk.close();
    let cycle = |p: &mut Phone| {
        p.open("");
        p.tap("Calculator");
        p.bar(TargetKind::Close);
        assert!(!p.bar(TargetKind::Close));
        p.desk.close();
    };
    cycle(&mut p);
    let before = live();
    for _ in 0..1000 {
        cycle(&mut p);
    }
    assert!(live() - before < 4096, "{} bytes more", live() - before);
}

#[test]
fn closing_gives_the_memory_back_and_an_outside_call_is_refused() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.desk.close();
    let before = live();
    p.open("calculator");
    p.tap("1");
    assert!(live() - before > 10_000);
    p.desk.close();
    assert!(live() - before < 4096, "{} bytes more", live() - before);

    let asker =
        "app \"Asker\"\nuses ai\nview:\n    button(\"ask\", go)\non go():\n    ask(\"hi\")\n";
    p.open("");
    p.manager()
        .install(asker, Origin::User, "asks", &[applang::program::Use::Ai])
        .unwrap();
    p.settle();
    p.app("Asker");
    p.tap("ask");
    let Face::Trouble(_, what) = p.desk.face() else {
        panic!("{:?}", p.desk.face());
    };
    assert!(what.contains("not possible yet"), "{what}");
}

#[test]
fn a_notice_goes_away_by_itself() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Calculator");
    // Twenty events without a fault: the version is kept, and said so.
    for _ in 0..21 {
        p.tap("1");
    }
    assert_eq!(
        p.manager().manifest(&id("calculator")).unwrap().good,
        Some(1)
    );
    let pixels = p.fb.1.clone();
    p.now += 5_000_000_000;
    p.settle();
    assert_ne!(pixels, p.fb.1, "the title is the app's name again");
}

#[test]
fn a_version_that_crashes_is_taken_back_from_its_screen() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    let good = "app \"Dial\"\nstate n = 0\nview:\n    button(\"go\", go)\non go():\n    n += 1\n";
    p.desk.install(good, Origin::User, "first").unwrap();
    let bad = good.replace("n += 1", "n = [1][5]");
    p.desk.install(&bad, Origin::Model, "worse").unwrap();
    p.settle();
    p.app("Dial");
    p.tap("go");
    assert!(matches!(p.desk.face(), Face::Trouble(..)));
    p.tap("Take back");
    assert_eq!(p.desk.face(), &Face::App(id("dial")));
    p.tap("go");
    assert_eq!(p.state("dial", "n"), "1");
}

#[test]
fn a_version_that_crashes_again_and_again_gives_way_to_the_one_before() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    let good = "app \"Dial\"\nuses storage\nstate n = 0\nview:\n    button(\"go\", go)\non go():\n    n += 1\n";
    p.desk.install(good, Origin::User, "first").unwrap();
    p.settle();
    p.app("Dial");
    p.tap("go");
    p.tap("go");
    let bad = good.replace("n += 1", "n = [1][5]");
    p.desk.install(&bad, Origin::Model, "worse").unwrap();
    p.settle();
    for _ in 1..app_host::model::MAX_FAILURES {
        p.tap("go");
        assert!(matches!(p.desk.face(), Face::Trouble(..)));
        p.tap("Restart");
    }
    p.tap("go");
    assert_eq!(p.manager().manifest(&id("dial")).unwrap().active, 1);
    assert_eq!(p.desk.face(), &Face::App(id("dial")), "it is open again");
    assert_eq!(p.state("dial", "n"), "2");
    p.tap("go");
    assert_eq!(p.state("dial", "n"), "3");
}

#[test]
fn a_damaged_app_is_shown_and_can_be_removed() {
    let mut files = store();
    Phone::new(&mut files).desk.close();
    for file in files.list("apps/notes").unwrap() {
        let path = format!("apps/notes/{}", file.name);
        files.write_atomic(&path, b"not a record").unwrap();
    }
    let mut p = Phone::new(&mut files);
    assert!(!p.has("Notes"));
    assert!(p.has("Calculator"));
    p.tap("Remove");
    p.tap("Yes, remove");
    assert!(p.manager().damaged().is_empty());
}

#[test]
fn an_app_removed_from_outside_leaves_the_screen() {
    let mut files = store();
    let mut p = Phone::new(&mut files);
    p.app("Calculator");
    p.manager().remove(&id("calculator")).unwrap();
    p.settle();
    assert_eq!(p.desk.face(), &Face::Launcher);
    assert!(!p.has("Calculator"));
}

#[test]
fn an_app_is_improved_only_after_a_yes_and_everything_is_on_the_dashboard() {
    let mut files = RamStore::new(8 << 20);
    let mut p = Phone::new(&mut files);
    // Counts the same thing again and again in every view.
    let slow = include_str!("../../app-host/tests/apps/slow.tap");
    let made = p.desk.install(slow, Origin::Fixture, "a slow one").unwrap();
    p.open("");
    p.desk.improve(made.id.clone()).unwrap();
    for _ in 0..200_000 {
        p.step();
        if matches!(p.desk.face(), Face::Experiment(_)) {
            break;
        }
    }
    p.settle();
    assert!(matches!(p.desk.face(), Face::Experiment(_)));
    let active = |p: &mut Phone<'_>| p.manager().manifest(&made.id).unwrap().active;
    assert_eq!(active(&mut p), made.version);
    let yes = p
        .labels()
        .into_iter()
        .find(|l| l.starts_with("Approve"))
        .unwrap();
    p.tap(&yes);
    p.settle();
    let better = active(&mut p);
    assert!(better > made.version);
    let origin = p.manager().version(&made.id, better).unwrap().origin;
    assert_eq!(origin, Origin::Evolution);
    p.tap("History");
    p.settle();
    assert_eq!(p.desk.face(), &Face::History);
    // And back again by hand.
    p.manager().take_back(&made.id).unwrap();
    assert_eq!(active(&mut p), made.version);
}

#[test]
fn an_app_is_used_with_a_real_keyboard() {
    let mut files = RamStore::new(8 << 20);
    let mut p = Phone::new(&mut files);
    let keys = |p: &mut Phone<'_>, text: &str| {
        for c in text.chars() {
            let key = match c {
                '\n' => Key::Enter,
                '>' => Key::Right,
                c => Key::Char(c),
            };
            for pressed in [true, false] {
                let t_ns = p.now;
                p.desk.input(InputEvent::Key { key, pressed, t_ns });
            }
            p.settle();
        }
    };
    keys(&mut p, "calc\n");
    assert_eq!(p.desk.face(), &Face::App(AppId::from_name("Calculator")));
    keys(&mut p, "6\n*\n7\n=\n");
    let line = p.desk.trace().unwrap();
    assert!(line.contains("42"), "{line}");
    // Words that fit nothing choose nothing.
    keys(&mut p, "zz\n");
    assert_eq!(p.desk.trace().unwrap(), line);
}
