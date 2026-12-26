//! The Files page on the phone's screen, driven by taps as over USB serial.

use super::*;
use crate::files_host::{
    DiskState, DiskView, DiskWish, FileRow, FilesHost, FilesStatus, Space, Upload,
};
use alloc::collections::BTreeMap;

#[derive(Default)]
struct Fs {
    /// Path to (folder, size, busy).
    entries: BTreeMap<String, (bool, u64, bool)>,
    uploads: Vec<Upload>,
    disk: Option<DiskView>,
    /// What every change is refused with.
    refuse: Option<&'static str>,
    /// Folders that cannot be listed any more.
    gone: Vec<&'static str>,
    done: Vec<String>,
    largest_list: usize,
}

impl Fs {
    fn file(&mut self, path: &str, size: u64) {
        self.entries.insert(path.into(), (false, size, false));
    }
    fn dir(&mut self, path: &str) {
        self.entries.insert(path.into(), (true, 0, false));
    }
    fn act(&mut self, what: String) -> Result<(), &'static str> {
        if let Some(why) = self.refuse {
            return Err(why);
        }
        self.done.push(what);
        Ok(())
    }
}

struct Host(Rc<RefCell<Fs>>);

impl FilesHost for Host {
    fn status(&mut self) -> Result<FilesStatus, &'static str> {
        let fs = self.0.borrow();
        Ok(FilesStatus {
            memory: Space {
                total: 512 << 20,
                free: 500 << 20,
            },
            disk: fs.disk.clone(),
            uploads: fs.uploads.clone(),
        })
    }

    fn list(
        &mut self,
        path: &str,
        after: Option<&str>,
        max: usize,
    ) -> Result<Vec<FileRow>, &'static str> {
        let mut fs = self.0.borrow_mut();
        fs.largest_list = fs.largest_list.max(max);
        if fs.gone.contains(&path) {
            return Err("That folder is gone.");
        }
        let prefix = match path {
            "" => String::new(),
            _ => format!("{path}/"),
        };
        Ok(fs
            .entries
            .iter()
            .filter_map(|(full, &(directory, size, busy))| {
                let name = full.strip_prefix(&prefix)?;
                (!name.contains('/') && after.is_none_or(|a| name > a)).then(|| FileRow {
                    name: name.into(),
                    directory,
                    size,
                    busy,
                })
            })
            .take(max)
            .collect())
    }

    fn remove(&mut self, path: &str, directory: bool) -> Result<(), &'static str> {
        let mut fs = self.0.borrow_mut();
        fs.act(format!("remove {path} {directory}"))?;
        fs.entries.remove(path);
        Ok(())
    }

    fn cancel(&mut self, upload: u32) -> Result<(), &'static str> {
        let mut fs = self.0.borrow_mut();
        fs.act(format!("cancel {upload}"))?;
        fs.uploads.retain(|u| u.id != upload);
        Ok(())
    }

    fn disk(&mut self, wish: DiskWish) -> Result<(), &'static str> {
        self.0.borrow_mut().act(format!("disk {}", wish.as_str()))
    }
}

struct Page {
    app: App,
    fb: MemFb,
    rig: SerialRig,
    fs: Rc<RefCell<Fs>>,
    models: Rc<RefCell<FakeHostState>>,
    now: u64,
}

impl Page {
    fn new(fs: Fs) -> Self {
        let fs = Rc::new(RefCell::new(fs));
        let models = Rc::new(RefCell::new(FakeHostState::default()));
        let (host, state) = (Host(fs.clone()), models.clone());
        let harness = make_app_with(FakeEngine::new(&[]), move |cfg| {
            cfg.files_host = Some(Box::new(host));
            cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
        });
        let mut page = Page {
            app: harness.app,
            // The phone's screen inside its safe-area margins.
            fb: MemFb::new(984, 2200),
            rig: SerialRig::new(),
            fs,
            models,
            now: 1_000_000_000,
        };
        page.app
            .set_web_line(Some("web page: http://192.168.77.1  code: 123456".into()));
        page.app.navigate(Screen::System);
        page.frame(0);
        page.tap(HitAction::SystemTab(SystemView::Files));
        page
    }

    fn frame(&mut self, after_ms: u64) {
        self.now += after_ms * 1_000_000;
        self.app.tick(self.now);
        self.app.render(&mut self.fb);
    }

    fn tap(&mut self, action: HitAction) {
        self.now += 100_000_000;
        self.rig.tap(&mut self.app, action, self.now);
        self.frame(0);
    }

    fn has(&self, action: HitAction) -> bool {
        self.app.hits.iter().any(|h| h.action == action)
    }

    fn names(&self) -> Vec<&str> {
        self.app
            .files
            .rows
            .iter()
            .map(|r| r.name.as_str())
            .collect()
    }

    fn row(&self, name: &str) -> HitAction {
        HitAction::FilesRow(
            self.names()
                .iter()
                .position(|n| *n == name)
                .unwrap_or_else(|| panic!("no row {name}: {:?}", self.names())),
        )
    }

    fn done(&self) -> Vec<String> {
        self.fs.borrow().done.clone()
    }

    fn message(&self) -> &str {
        self.app.files.message.as_ref().map_or("", |m| &m.0)
    }
}

fn some_files() -> Fs {
    let mut fs = Fs::default();
    fs.dir("docs");
    fs.file("docs/note.txt", 12);
    fs.file("a.gguf", 4096);
    fs.file("z.txt", 1);
    fs
}

fn disk(state: DiskState) -> Option<DiskView> {
    Some(DiskView {
        state,
        why: (state == DiskState::Recovery).then_some("the computer did not eject it"),
        space: (state == DiskState::Phone).then_some(Space {
            total: 64 << 20,
            free: 60 << 20,
        }),
    })
}

fn assert_apart(app: &App) {
    for (i, a) in app.hits.iter().enumerate() {
        let r = a.rect;
        assert!(r.x + r.w <= 984 && r.y + r.h <= 2200, "{:?}", a.action);
        for b in &app.hits[i + 1..] {
            let o = b.rect;
            let over = r.x < o.x + o.w && o.x < r.x + r.w && r.y < o.y + o.h && o.y < r.y + r.h;
            assert!(!over, "{:?} over {:?}", a.action, b.action);
        }
    }
}

#[test]
fn without_shared_files_there_is_no_files_page() {
    let mut harness = make_app(FakeEngine::new(&[]));
    let mut fb = MemFb::new(1080, 2400);
    harness.app.navigate(Screen::System);
    harness.app.render(&mut fb);
    let lines = harness.app.debug_hit_lines().join("\n");
    assert!(!lines.contains("files"), "{lines}");
    let tabs = harness
        .app
        .hits
        .iter()
        .filter(|h| matches!(h.action, HitAction::SystemTab(_)));
    assert_eq!(tabs.count(), 4);
}

#[test]
fn layout_on_the_phone_has_separate_finger_sized_targets() {
    let mut fs = some_files();
    fs.disk = disk(DiskState::Recovery);
    for id in 1..=4 {
        fs.uploads.push(Upload {
            id,
            path: format!("up{id}.bin"),
            written: 10,
            size: Some(100),
        });
    }
    for i in 0..80 {
        fs.file(&format!("file-{i:03}"), i);
    }
    let page = Page::new(fs);
    assert_apart(&page.app);
    let layout = page.app.last_layout.unwrap();
    for hit in &page.app.hits {
        assert!(hit.rect.h + 8 >= layout.min_touch, "{:?}", hit.action);
    }
    for action in [
        HitAction::FilesDisk(DiskWish::Accept),
        HitAction::FilesDisk(DiskWish::Repair),
        HitAction::FilesDisk(DiskWish::Reformat),
        HitAction::FilesCancel(1),
        HitAction::FilesCancel(2),
        HitAction::FilesRow(0),
        HitAction::FilesNext,
    ] {
        assert!(page.has(action), "{action:?}");
    }
    assert!(!page.has(HitAction::FilesCancel(3)));
}

#[test]
fn folders_open_and_pages_turn_without_reading_the_whole_folder() {
    let mut fs = some_files();
    for i in 0..200 {
        fs.file(&format!("f{i:03}"), 1);
    }
    let mut page = Page::new(fs);
    let first: Vec<String> = page.names().iter().map(|n| String::from(*n)).collect();
    assert_eq!(first[..2], ["a.gguf", "docs"]);
    assert!(!page.has(HitAction::FilesPrev) && !page.has(HitAction::FilesUp));
    page.tap(HitAction::FilesNext);
    assert!(!page.names().contains(&"a.gguf"));
    assert!(page.has(HitAction::FilesPrev));
    page.tap(HitAction::FilesPrev);
    assert_eq!(page.names(), first);
    assert!(page.fs.borrow().largest_list < 40);

    page.tap(page.row("docs"));
    assert_eq!(page.names(), ["note.txt"]);
    page.tap(HitAction::FilesUp);
    assert_eq!(page.names(), first);
}

#[test]
fn delete_needs_a_second_tap_and_says_why_it_was_refused() {
    let mut page = Page::new(some_files());
    assert!(!page.has(HitAction::FilesDelete), "nothing is chosen");
    page.tap(page.row("z.txt"));
    page.tap(HitAction::FilesDelete);
    assert!(page.done().is_empty());
    // Another file is chosen: the first tap counts no more.
    page.tap(page.row("a.gguf"));
    page.tap(HitAction::FilesDelete);
    assert!(page.done().is_empty());
    // Too late also does not count.
    page.frame(60_000);
    page.tap(HitAction::FilesDelete);
    assert!(page.done().is_empty());
    page.tap(HitAction::FilesDelete);
    assert_eq!(page.done(), ["remove a.gguf false"]);
    assert_eq!(page.names(), ["docs", "z.txt"]);
    assert_eq!(page.message(), "Deleted a.gguf");

    page.fs.borrow_mut().refuse = Some("It is read-only.");
    page.tap(page.row("z.txt"));
    page.tap(HitAction::FilesDelete);
    page.tap(HitAction::FilesDelete);
    assert_eq!(page.message(), "It is read-only.");
    assert_eq!(page.names(), ["docs", "z.txt"]);

    // Inside a folder with nothing chosen, the folder itself goes.
    page.fs.borrow_mut().refuse = None;
    page.tap(page.row("docs"));
    page.tap(HitAction::FilesDelete);
    page.tap(HitAction::FilesDelete);
    assert_eq!(page.done()[1], "remove docs true");
    assert_eq!(page.app.files.path, "");
}

#[test]
fn a_busy_file_and_the_disks_own_folder_cannot_be_deleted() {
    let mut fs = some_files();
    fs.entries.insert("model.gguf".into(), (false, 9, true));
    fs.dir("USB disk");
    let mut page = Page::new(fs);
    page.tap(page.row("model.gguf"));
    assert!(!page.has(HitAction::FilesDelete));
    page.tap(page.row("USB disk"));
    assert!(!page.has(HitAction::FilesDelete));
}

#[test]
fn an_upload_is_cancelled_with_two_taps() {
    let mut fs = some_files();
    fs.uploads.push(Upload {
        id: 7,
        path: "big.gguf".into(),
        written: 1,
        size: None,
    });
    let mut page = Page::new(fs);
    page.tap(HitAction::FilesCancel(7));
    assert!(page.done().is_empty());
    page.tap(HitAction::FilesCancel(7));
    assert_eq!(page.done(), ["cancel 7"]);
    assert!(!page.has(HitAction::FilesCancel(7)));
}

#[test]
fn disk_buttons_follow_who_has_it_and_ask_before_they_destroy() {
    let cases: [(DiskState, &[DiskWish]); 5] = [
        (DiskState::Computer, &[DiskWish::Take, DiskWish::Force]),
        (DiskState::Phone, &[DiskWish::Give, DiskWish::Reformat]),
        (DiskState::ReadOnly, &[DiskWish::Repair, DiskWish::Reformat]),
        (
            DiskState::Recovery,
            &[DiskWish::Accept, DiskWish::Repair, DiskWish::Reformat],
        ),
        (DiskState::Busy, &[]),
    ];
    for (state, wishes) in cases {
        for &wish in wishes {
            let mut fs = some_files();
            fs.disk = disk(state);
            let mut page = Page::new(fs);
            let offered = page
                .app
                .hits
                .iter()
                .filter(|h| matches!(h.action, HitAction::FilesDisk(_)));
            assert_eq!(offered.count(), wishes.len(), "{state:?}");
            page.tap(HitAction::FilesDisk(wish));
            assert_eq!(page.done().is_empty(), wish.destroys(), "{wish:?}");
            if wish.destroys() {
                page.tap(HitAction::FilesDisk(wish));
            }
            assert_eq!(page.done(), [format!("disk {}", wish.as_str())]);
        }
    }
    let mut fs = some_files();
    fs.disk = disk(DiskState::Phone);
    fs.refuse = Some("The USB disk is in use.");
    let mut page = Page::new(fs);
    page.tap(HitAction::FilesDisk(DiskWish::Give));
    assert_eq!(page.message(), "The USB disk is in use.");
}

#[test]
fn a_folder_that_goes_away_leads_back_to_the_top() {
    let mut fs = some_files();
    fs.disk = disk(DiskState::Phone);
    fs.dir("USB disk");
    fs.file("USB disk/x", 1);
    let mut page = Page::new(fs);
    page.tap(page.row("USB disk"));
    assert_eq!(page.names(), ["x"]);
    {
        let mut fs = page.fs.borrow_mut();
        fs.gone.push("USB disk");
        fs.disk = disk(DiskState::Computer);
    }
    page.frame(500);
    assert_eq!(page.app.files.path, "");
    assert_eq!(page.message(), "That folder is gone.");
    assert!(page.has(HitAction::FilesDisk(DiskWish::Take)));
}

#[test]
fn progress_redraws_only_the_top_and_nothing_when_nothing_moves() {
    let mut fs = some_files();
    fs.uploads.push(Upload {
        id: 1,
        path: "big".into(),
        written: 1 << 20,
        size: Some(8 << 20),
    });
    let mut page = Page::new(fs);
    // Within one second of the clock, so that the status line stays.
    page.now = 10_000_000_000;
    page.frame(0);
    let epoch = page.app.hits_epoch();
    page.fb.presents.clear();
    page.frame(450);
    assert!(page.fb.presents.is_empty(), "{:?}", page.fb.presents);

    page.fs.borrow_mut().uploads[0].written = 4 << 20;
    // Not looked at again so soon.
    page.frame(100);
    assert!(page.fb.presents.is_empty());
    page.frame(350);
    let first_row = page
        .app
        .hits
        .iter()
        .find(|h| h.action == HitAction::FilesRow(0));
    let top = first_row.unwrap().rect.y;
    assert_eq!(page.fb.presents.len(), 1);
    assert!(page.fb.presents[0].y + page.fb.presents[0].h <= top);
    assert_eq!(page.app.hits_epoch(), epoch);
}

fn gguf(path: &str, supported: bool) -> ModelEntry {
    ModelEntry {
        id: 9,
        model_id: format!("files:{path}"),
        name: path.into(),
        supported,
        note: (!supported).then(|| "an unknown architecture".into()),
        source: ModelSourceKind::Memory,
        ..fake_entries().remove(1)
    }
}

#[test]
fn a_gguf_is_loaded_through_the_model_switch() {
    let mut fs = some_files();
    fs.file("bad.GGUF", 1);
    fs.file("part-2.gguf", 1);
    let mut page = Page::new(fs);
    page.models.borrow_mut().entries = vec![gguf("a.gguf", true), gguf("bad.GGUF", false)];

    page.tap(page.row("z.txt"));
    assert!(!page.has(HitAction::FilesLoad));

    page.tap(page.row("bad.GGUF"));
    page.tap(HitAction::FilesLoad);
    page.tap(HitAction::FilesLoad);
    assert_eq!(page.message(), "an unknown architecture");

    page.tap(page.row("part-2.gguf"));
    page.tap(HitAction::FilesLoad);
    page.tap(HitAction::FilesLoad);
    assert!(page.message().contains("first part"), "{}", page.message());
    assert_eq!(page.models.borrow().select_calls, 0);

    page.tap(page.row("a.gguf"));
    page.tap(HitAction::FilesLoad);
    assert_eq!(page.models.borrow().select_calls, 0);
    page.tap(HitAction::FilesLoad);
    assert_eq!(page.models.borrow().select_calls, 1);
    assert_eq!(page.app.selected_model_id(), "files:a.gguf");
    assert!(
        page.message().starts_with("selected "),
        "{}",
        page.message()
    );
    assert_eq!(page.app.screen, Screen::System);
}

#[test]
fn long_and_wide_names_draw_inside_their_rows() {
    let mut fs = Fs::default();
    fs.file(&"n".repeat(255), u64::MAX);
    fs.file(&"模".repeat(85), 1);
    fs.dir(&"d".repeat(200));
    let mut page = Page::new(fs);
    assert_eq!(page.names().len(), 3);
    assert_apart(&page.app);
    page.tap(page.row(&"d".repeat(200)));
    assert_eq!(page.app.files.path.len(), 200);
    assert!(page.names().is_empty());
}
