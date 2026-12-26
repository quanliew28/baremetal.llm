//! The chat screen's camera against a made-up one.

use super::*;
use crate::camera::{Camera, NO_FRAME_NS, OPEN_LIMIT_NS, TAKE_PIXELS};
use crate::engine::Picture;

const MS: u64 = 1_000_000;

type Ending = (&'static str, fn(&mut Rig));

#[derive(Default)]
struct Log {
    open: bool,
    opens: usize,
    closes: usize,
    silent: bool,
    refuse: bool,
    dies: bool,
    asked: Vec<usize>,
}

struct Fake(Rc<RefCell<Log>>);

impl Camera for Fake {
    fn open(&mut self) -> Result<(), String> {
        let mut log = self.0.borrow_mut();
        assert!(!log.open, "opened twice");
        if log.refuse {
            return Err(String::from("no table on the disk"));
        }
        log.open = true;
        log.opens += 1;
        Ok(())
    }

    fn picture(&mut self, max_pixels: usize) -> Result<Option<Picture>, String> {
        let mut log = self.0.borrow_mut();
        assert!(log.open);
        log.asked.push(max_pixels);
        if log.dies {
            return Err(String::from("the sensor did not answer"));
        }
        Ok((!log.silent).then(|| Picture {
            width: 4,
            height: 6,
            rgb: vec![0x20; 72],
        }))
    }

    fn close(&mut self) {
        let mut log = self.0.borrow_mut();
        log.closes += usize::from(log.open);
        log.open = false;
    }
}

struct Rig {
    app: Harness,
    log: Rc<RefCell<Log>>,
    given: Rc<RefCell<Vec<(usize, usize)>>>,
    fb: MemFb,
    now: u64,
}

impl Rig {
    fn new(width: u32, height: u32) -> Rig {
        let mut engine = FakeEngine::new(&["ok"]);
        engine.sees = Some(true);
        let given = engine.given.clone();
        let mut app = make_app(engine);
        let log = Rc::new(RefCell::new(Log::default()));
        app.set_camera(Box::new(Fake(log.clone())));
        let mut rig = Rig {
            app,
            log,
            given,
            fb: MemFb::new(width, height),
            now: 0,
        };
        rig.app.navigate(Screen::Chat);
        rig.turn(1);
        rig
    }

    fn turn(&mut self, ms: u64) {
        self.now += ms * MS;
        self.app.tick(self.now);
        self.app.render(&mut self.fb);
    }

    fn tap(&mut self, action: HitAction) -> bool {
        let hit = tap_hit(&mut self.app, action);
        self.turn(200);
        hit
    }

    fn offered(&self) -> bool {
        self.app
            .hits
            .iter()
            .any(|h| h.action == HitAction::CameraOpen)
    }

    /// Open, with a picture on the screen.
    fn opened(&mut self) {
        assert!(self.tap(HitAction::CameraOpen), "no button");
        self.turn(200);
        assert!(self.app.camera_open());
    }
}

#[test]
fn nothing_offers_a_camera_without_one_or_a_model_that_sees() {
    for (camera, sees) in [(false, Some(true)), (true, None), (false, None)] {
        let mut engine = FakeEngine::new(&[]);
        engine.sees = sees;
        let mut app = make_app(engine);
        let log = Rc::new(RefCell::new(Log::default()));
        if camera {
            app.set_camera(Box::new(Fake(log.clone())));
        }
        let mut fb = MemFb::new(1080, 2400);
        app.tick(0);
        app.render(&mut fb);
        assert!(!app.hits.iter().any(|h| h.action == HitAction::CameraOpen));
        app.on_action(UiAction::CameraOpen);
        assert!(!app.camera_open());
        assert_eq!(log.borrow().opens, 0);
    }
}

#[test]
fn a_take_goes_with_the_next_question_and_closes_the_camera() {
    for (w, h) in [(1080, 2400), (2400, 1080)] {
        let mut rig = Rig::new(w, h);
        assert!(rig.offered());
        assert_eq!(rig.log.borrow().opens, 0, "nothing opens it but a press");
        rig.opened();
        assert!(count_pixel_color(&rig.fb, 0x00ff_0000) >= 1000, "no mark");
        assert!(count_pixel_color(&rig.fb, 0x0020_2020) >= 1000, "no view");
        assert!(rig.tap(HitAction::CameraTake));
        assert!(!rig.app.camera_open());
        assert_eq!(rig.log.borrow().closes, 1);
        assert_eq!(rig.log.borrow().asked.last(), Some(&TAKE_PIXELS));
        assert_eq!(count_pixel_color(&rig.fb, 0x00ff_0000), 0);
        assert!(!rig.offered(), "the button drops the waiting picture");
        type_line(&mut rig.app, "what is this?");
        assert_eq!(*rig.given.borrow(), [(4, 6)]);
        rig.turn(200);
        rig.turn(200);
        rig.turn(200);
        assert!(rig.offered());
    }
}

#[test]
fn a_waiting_picture_is_dropped_with_the_chat() {
    let drops: [fn(&mut Rig); 3] = [
        |rig| {
            assert!(rig.tap(HitAction::CameraDrop));
        },
        |rig| type_line(&mut rig.app, "/new"),
        |rig| {
            assert!(rig.tap(HitAction::ChatNew));
        },
    ];
    for drop in drops {
        let mut rig = Rig::new(1080, 2400);
        rig.opened();
        assert!(rig.tap(HitAction::CameraTake));
        drop(&mut rig);
        rig.turn(200);
        type_line(&mut rig.app, "hello");
        assert!(rig.given.borrow().is_empty());
    }
}

#[test]
fn it_closes_on_close_cancel_leaving_time_no_frame_and_errors() {
    let ends: [Ending; 7] = [
        ("close", |rig| {
            assert!(rig.tap(HitAction::CameraClose));
        }),
        ("cancel", |rig| rig.app.on_action(UiAction::Cancel)),
        ("leaving", |rig| rig.app.navigate(Screen::Config)),
        ("time", |rig| rig.turn(OPEN_LIMIT_NS / MS)),
        ("no frame", |rig| {
            rig.log.borrow_mut().silent = true;
            for _ in 0..=NO_FRAME_NS / MS / 200 {
                rig.turn(200);
            }
        }),
        ("error", |rig| {
            rig.log.borrow_mut().dies = true;
            rig.turn(200);
        }),
        ("a question", |rig| type_line(&mut rig.app, "hi")),
    ];
    for (name, end) in ends {
        let mut rig = Rig::new(1080, 2400);
        rig.opened();
        end(&mut rig);
        assert!(!rig.app.camera_open(), "{name}");
        assert_eq!((rig.log.borrow().opens, rig.log.borrow().closes), (1, 1));
        assert!(rig.given.borrow().is_empty(), "{name}");
    }
}

#[test]
fn it_is_open_until_just_before_its_time() {
    let mut rig = Rig::new(1080, 2400);
    rig.opened();
    for _ in 0..(OPEN_LIMIT_NS / MS / 1000 - 2) {
        rig.turn(1000);
    }
    assert!(rig.app.camera_open());
    rig.turn(2000);
    assert!(!rig.app.camera_open());
}

#[test]
fn nothing_is_taken_before_anything_is_seen_and_a_refusal_is_told() {
    let mut rig = Rig::new(1080, 2400);
    rig.log.borrow_mut().silent = true;
    rig.opened();
    assert!(rig.tap(HitAction::CameraTake));
    assert!(rig.app.camera_open());
    assert!(rig.tap(HitAction::CameraClose));

    rig.log.borrow_mut().refuse = true;
    assert!(rig.tap(HitAction::CameraOpen));
    assert!(!rig.app.camera_open());
    let last = rig.app.chat.lines.last().expect("a line");
    assert_eq!(last.text, "camera: no table on the disk");
}

#[test]
fn a_hundred_openings_keep_nothing() {
    let mut rig = Rig::new(360, 800);
    for _ in 0..100 {
        rig.app.on_action(UiAction::CameraOpen);
        rig.turn(200);
        rig.app.on_action(UiAction::CameraTake);
        rig.turn(200);
    }
    let log = rig.log.borrow();
    assert_eq!((log.opens, log.closes, log.open), (100, 100, false));
    // One picture waits, not a hundred.
    assert!(rig.app.picture_waiting());
}
