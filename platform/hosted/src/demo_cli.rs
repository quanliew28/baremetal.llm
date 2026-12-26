//! `bmllm app-demo`: the app launcher driven by touch and command with a real
//! model on this computer, in memory. A picture of every step is kept.

use std::path::{Path, PathBuf};
use std::time::Instant;

use app_host::model::{AppId, Origin};
use persist::RamStore;
use platform_api::{
    BootEnvironment, CpuFeatures, Framebuffer, FramebufferInfo, InputEvent, PixelFormat,
    PlatformInfo, Rect, TouchPhase,
};
use storage_api::FileStore;
use tui::app::{App, AppConfig};
use tui::apps::desk::{Desk, Face};
use tui::engine::{BenchRequest, BenchRunner, BenchStatus};
use tui::guest::{Guest, GuestContext};

const USAGE: &str = "usage: bmllm app-demo MODEL.gguf [--context N] [--workers N] [--out DIR]";
const WIDTH: u32 = 540;
const HEIGHT: u32 = 1200;
/// The longest a model may take for one request.
const PATIENCE_S: u64 = 600;

struct NoBench;
impl BenchRunner for NoBench {
    fn start(&mut self, _: &BenchRequest) -> Result<(), String> {
        Err("not here".into())
    }
    fn step(&mut self, _: u64) -> BenchStatus {
        BenchStatus::Idle
    }
    fn cancel(&mut self) {}
}

struct Screen(Vec<u8>);
impl Framebuffer for Screen {
    fn info(&self) -> FramebufferInfo {
        FramebufferInfo {
            width: WIDTH,
            height: HEIGHT,
            stride_bytes: WIDTH * 4,
            format: PixelFormat::Xrgb8888,
        }
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn present(&mut self, _: Rect) {}
}

struct Phone<'a> {
    app: &'a mut App,
    desk: Desk<'a>,
    screen: Screen,
    begun: Instant,
    out: Option<PathBuf>,
    pictures: &'a mut u32,
}

impl<'a> Phone<'a> {
    fn start(
        app: &'a mut App,
        files: &'a mut dyn FileStore,
        begun: Instant,
        out: Option<&Path>,
        pictures: &'a mut u32,
    ) -> Self {
        Self {
            app,
            desk: Desk::new(files),
            screen: Screen(vec![0; (WIDTH * HEIGHT * 4) as usize]),
            begun,
            out: out.map(Path::to_path_buf),
            pictures,
        }
    }

    fn now(&self) -> u64 {
        // The clock of a machine that has run for a second.
        1_000_000_000 + u64::try_from(self.begun.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn context(&self) -> GuestContext {
        GuestContext {
            now_ns: self.now(),
            ..GuestContext::default()
        }
    }

    fn turn(&mut self) {
        let now = self.now();
        self.app.tick(now);
        let context = self.context();
        self.desk.turn(self.app, &mut self.screen, &context);
    }

    /// Turns until nothing is left to do, and says how long it took.
    fn settle(&mut self) -> Result<f64, String> {
        let from = Instant::now();
        loop {
            self.turn();
            if !self.desk.is_busy() {
                return Ok(from.elapsed().as_secs_f64());
            }
            if from.elapsed().as_secs() > PATIENCE_S {
                return Err("it takes too long".into());
            }
        }
    }

    fn command(&mut self, words: &str) -> Result<f64, String> {
        println!("  > /apps {words}");
        let context = self.context();
        self.desk.open(words, &mut self.screen, &context)?;
        let took = self.settle()?;
        self.picture(words)?;
        Ok(took)
    }

    fn touch(&mut self, label: &str) -> Result<(), String> {
        let find = |desk: &Desk<'_>| {
            let targets = desk.view().map(|v| v.targets()).unwrap_or_default();
            targets.into_iter().find(|t| t.label == label)
        };
        let id = find(&self.desk)
            .ok_or_else(|| format!("no button {label:?} on {:?}", self.desk.face()))?
            .id;
        self.desk.reveal(id);
        self.settle()?;
        let at = find(&self.desk).ok_or("the button went away")?.visible;
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            self.desk.input(InputEvent::Touch {
                slot: 0,
                phase,
                x: at.x + at.w / 2,
                y: at.y + at.h / 2,
                t_ns: self.now(),
            });
            self.turn();
        }
        self.settle()?;
        // Faster touches count as one that bounces.
        std::thread::sleep(std::time::Duration::from_millis(50));
        Ok(())
    }

    /// Writes the screen as a PPM file.
    fn picture(&mut self, name: &str) -> Result<(), String> {
        let Some(dir) = &self.out else {
            return Ok(());
        };
        *self.pictures += 1;
        let clean = |c: char| if c.is_ascii_alphanumeric() { c } else { '-' };
        let name: String = name.chars().take(40).map(clean).collect();
        let path = dir.join(format!("{:02}-{name}.ppm", *self.pictures));
        let mut bytes = format!("P6 {WIDTH} {HEIGHT} 255\n").into_bytes();
        for p in self.screen.0.chunks_exact(4) {
            bytes.extend([p[2], p[1], p[0]]);
        }
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn state(&self, id: &AppId, name: &str) -> String {
        let apps = self.desk.apps();
        apps.and_then(|a| a.state(id, name))
            .map_or_else(String::new, |v| v.show(400))
    }

    fn active(&mut self, id: &AppId) -> Result<u32, String> {
        let manager = self.desk.manager()?;
        Ok(manager.manifest(id).map_err(|e| e.to_string())?.active)
    }

    /// What the model and the program each did for the app on the screen.
    fn trace(&self) -> String {
        let mut line = self.desk.trace().unwrap_or_default();
        if let Some(at) = line.find(" source ") {
            line.truncate(at);
        }
        line
    }
}

#[derive(Default)]
struct Report {
    failed: u32,
}

impl Report {
    fn check(&mut self, ok: bool, what: &str) {
        println!("  {} {what}", if ok { "ok  " } else { "FAIL" });
        self.failed += u32::from(!ok);
    }
}

/// Damages one byte of every stored file whose path has `part`.
fn damage(files: &mut RamStore, part: &str) -> usize {
    let mut dirs = vec![String::new()];
    let mut hit = 0;
    while let Some(dir) = dirs.pop() {
        for entry in files.list(&dir).unwrap_or_default() {
            let path = match dir.as_str() {
                "" => entry.name,
                _ => format!("{dir}/{}", entry.name),
            };
            if entry.is_dir {
                dirs.push(path);
            } else if path.contains(part) {
                let mut bytes = files.read_all(&path).unwrap_or_default();
                let middle = bytes.len() / 2;
                if let Some(byte) = bytes.get_mut(middle) {
                    *byte ^= 0x40;
                    hit += usize::from(files.write_atomic(&path, &bytes).is_ok());
                }
            }
        }
    }
    hit
}

/// Passes its own test and stops at the sixth press.
fn faulty(counter: &str) -> String {
    counter.replace(
        "    count += step\n",
        "    count += step\n    if count > 5:\n        gone = [1]\n        count = gone[count]\n",
    )
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut plain = Vec::new();
    let (mut context, mut workers, mut out) = (4096, 4, None);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        let number = |v: &str| v.parse::<usize>().map_err(|_| format!("{v}: no number"));
        match arg.as_str() {
            "--context" => context = number(value()?)?,
            "--workers" => workers = number(value()?)?,
            "--out" => out = Some(PathBuf::from(value()?)),
            other if other.starts_with("--") => return Err(format!("{other}?\n{USAGE}")),
            _ => plain.push(arg.as_str()),
        }
    }
    let [path] = plain[..] else {
        return Err(USAGE.into());
    };
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let platform = PlatformInfo {
        device: "this computer",
        boot_env: BootEnvironment::MacosHosted,
        cpu_features: CpuFeatures::default(),
        cpu_count: workers,
        ram_total_bytes: None,
    };
    let engine = crate::agent_cli::engine(path, context, workers)?;
    let mut config = AppConfig::new(platform, Box::new(engine), Box::new(NoBench));
    config.model_name = "demo".into();
    let mut app = App::new(config);
    let mut files = RamStore::new(16 << 20);
    let mut report = Report::default();
    let (begun, mut pictures) = (Instant::now(), 0);
    let id = AppId::from_name("Calculator");

    let mut phone = Phone::start(&mut app, &mut files, begun, out.as_deref(), &mut pictures);
    phone.command("")?;
    // The one that comes along would take the name.
    let manager = phone.desk.manager()?;
    manager.remove(&id).map_err(|e| e.to_string())?;

    println!("1. Create a scientific calculator.");
    let took = phone.command("make Create a scientific calculator.")?;
    println!("  {took:.1} s; {}", phone.trace());
    report.check(phone.desk.face() == &Face::Made(None), "made and tested");
    phone.touch("Add it")?;
    for key in ["sqrt(", "8", "1", ")", "="] {
        if let Err(why) = phone.touch(key) {
            report.check(false, &why);
        }
    }
    phone.picture("used")?;
    let line = phone.trace();
    println!("  {line}");
    report.check(line.contains("=9"), "installed, opened: sqrt(81) is 9");

    println!("2. Make the buttons bigger and add calculation history.");
    let before = phone.state(&id, "shown");
    let first = phone.active(&id)?;
    let took =
        phone.command("change calculator: Make the buttons bigger and add calculation history.")?;
    println!("  {took:.1} s; {}", phone.trace());
    report.check(matches!(phone.desk.face(), Face::Made(Some(_))), "changed");
    phone.touch("Use it")?;
    report.check(phone.state(&id, "shown") == before, "its state is kept");
    for key in ["C", "6", "*", "7", "="] {
        if let Err(why) = phone.touch(key) {
            report.check(false, &why);
        }
    }
    phone.picture("changed")?;
    let history = phone.state(&id, "history");
    report.check(
        history.contains("42"),
        &format!("the history has {history}"),
    );
    let versions = phone.desk.manager()?.versions(&id).unwrap_or_default();
    report.check(
        versions.iter().any(|v| v.number == first),
        "the version before is still there",
    );

    println!("3. Make the application faster.");
    let slow = include_str!("../../../crates/app-host/tests/apps/slow.tap");
    let slow = phone
        .desk
        .install(slow, Origin::Fixture, "a slow app, written by hand")?;
    let took = phone.command("improve slow")?;
    let waiting = matches!(phone.desk.face(), Face::Experiment(_));
    println!("  {took:.1} s; {}", phone.trace());
    report.check(
        waiting,
        "something faster was found, tested and is proposed",
    );
    if waiting {
        phone.touch("Approve")?;
        let now = phone.active(&slow.id)?;
        report.check(now > slow.version, "promoted after the yes");
    }
    // Nothing better is a right answer too.
    let took = phone.command("improve calculator")?;
    println!("  {took:.1} s; {}", phone.trace());

    println!("4. A faulty version.");
    let counter = include_str!("../../../crates/app-host/catalogue/counter.tap");
    let good = phone.desk.install(counter, Origin::Fixture, "by hand")?;
    phone.command("counter")?;
    phone.touch("+")?;
    phone.touch("+")?;
    let before = phone.state(&good.id, "count");
    let manager = phone.desk.manager()?;
    let wrong = counter.replace("count += step", "count -= step");
    let refused = manager.update(&good.id, &wrong, Origin::Fixture, "wrong", &[]);
    report.check(refused.is_err(), "one that fails its test is refused");
    manager
        .update(&good.id, &faulty(counter), Origin::Fixture, "faulty", &[])
        .map_err(|e| format!("the faulty one was not even tried: {e}"))?;
    // Up to five it is right, then it stops; a user opens it again.
    for _ in 0..16 {
        if phone.active(&good.id)? == good.version {
            break;
        }
        if matches!(phone.desk.face(), Face::App(_)) {
            phone.touch("+")?;
        } else {
            println!("  {}", phone.trace());
            phone.picture("trouble")?;
            phone.command("counter")?;
        }
    }
    phone.picture("faulty")?;
    let now = phone.active(&good.id)?;
    report.check(
        now == good.version,
        "one that stops is taken back by itself",
    );
    // The version put back starts in the next turns.
    for _ in 0..8 {
        phone.turn();
    }
    let count = phone.state(&good.id, "count");
    report.check(
        before == "2" && count == before,
        &format!("its count from before the change is back: {before}, {count}"),
    );
    phone.touch("+")?;
    let count = phone.state(&good.id, "count");
    report.check(count == "3", &format!("and it goes on: {count}"));
    phone.command("notes")?;
    let open = matches!(phone.desk.face(), Face::App(a) if a.as_str() == "notes");
    report.check(open, "another app opens");
    phone.command("ask How much memory do the model weights use, and what is three times that?")?;
    let answer = phone.trace();
    println!("  {answer}");
    report.check(
        answer.contains("Verified"),
        "a task with tools, its numbers checked",
    );

    println!("6. A restart on the same files, and damaged files.");
    let apps = |phone: &mut Phone<'_>| -> Result<Vec<(AppId, u32)>, String> {
        let list = phone.desk.manager()?.list();
        Ok(list.iter().map(|m| (m.id.clone(), m.active)).collect())
    };
    let had = apps(&mut phone)?;
    let shown = phone.state(&id, "history");
    drop(phone);
    let mut phone = Phone::start(&mut app, &mut files, begun, out.as_deref(), &mut pictures);
    phone.command("calculator")?;
    report.check(apps(&mut phone)? == had, "all apps and versions are there");
    report.check(phone.state(&id, "history") == shown, "and the history");
    phone.command("")?;
    phone.touch("Dashboard")?;
    phone.touch("History")?;
    phone.picture("history")?;
    drop(phone);
    let hit = damage(&mut files, "slow");
    let mut phone = Phone::start(&mut app, &mut files, begun, out.as_deref(), &mut pictures);
    phone.command("calculator")?;
    report.check(
        hit > 0 && phone.state(&id, "history") == shown,
        &format!("{hit} files of one app damaged: the others are whole"),
    );
    let refused = phone.command("slow").is_err() || !matches!(phone.desk.face(), Face::App(_));
    report.check(refused, "the damaged app is not run");
    phone.picture("damaged")?;
    println!("(5, tuning, is `bmllm` with its own command: docs/self-evolution/AUTOTUNING.md)");
    match report.failed {
        0 => Ok(()),
        n => Err(format!("{n} checks failed")),
    }
}
