//! What each part takes of the heap, at most. The bounds are the targets of the
//! project; `--nocapture` prints the figures. The model's own memory is not in
//! them.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, From, Model, ModelStep, Turn};
use agent::tools::basic::Calculator;
use app_host::evolve::{Evolution, Policy, Rules, Stage};
use app_host::experience::Experience;
use app_host::manager::Manager;
use app_host::model::Origin;
use app_host::score::Objective;
use persist::testing::MemStore;

struct Counting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn count_bytes(bytes: isize) {
    let _ = LIVE.try_with(|live| {
        live.set(live.get() + bytes);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(live.get())));
    });
}

// SAFETY: passes every request on to the system allocator unchanged and only
// counts the sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_bytes(layout.size() as isize);
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count_bytes(-(layout.size() as isize));
        // SAFETY: the pointer came from `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Runs `work`, prints and bounds the most it held beyond what was there.
fn at_most<T>(name: &str, mib: f64, work: impl FnOnce() -> T) -> T {
    let before = LIVE.with(Cell::get);
    PEAK.with(|p| p.set(before));
    let out = work();
    let mebi = |bytes: isize| bytes as f64 / f64::from(1 << 20);
    let peak = mebi(PEAK.with(Cell::get) - before);
    let kept = mebi(LIVE.with(Cell::get) - before);
    println!("{name}: at most {peak:.3} MiB, {kept:.3} MiB kept");
    assert!(peak <= mib, "{name}: {peak:.3} MiB, more than {mib}");
    out
}

const SLOW: &str = include_str!("apps/slow.tap");

/// The longest app that comes along.
fn longest() -> &'static str {
    let all = app_host::builtin::APPS.iter().map(|a| a.1);
    all.max_by_key(|s| s.len()).unwrap()
}

/// Calls the calculator over and over, then answers.
struct Caller(u32, Option<String>);

impl Model for Caller {
    fn open(&mut self, _: &str) -> Result<bool, String> {
        Ok(true)
    }
    fn say(
        &mut self,
        _: &str,
        _: From,
        _: Option<agent::grammar::Grammar>,
        _: usize,
        _: u64,
    ) -> Result<(), String> {
        self.0 += 1;
        self.1 = Some(match self.0 {
            1..=6 => format!(
                "<tool_call>\n<function=calculator.evaluate>\n<parameter=expression>\n{}+1\n\
                 </parameter>\n</function>\n</tool_call>",
                self.0
            ),
            _ => String::from("7"),
        });
        Ok(())
    }
    fn step(&mut self, _: u64) -> ModelStep {
        match self.1.take() {
            Some(text) => ModelStep::Text(text),
            None => ModelStep::Done { cut: false },
        }
    }
    fn written(&self) -> usize {
        1
    }
    fn room(&self) -> usize {
        100_000
    }
    fn cancel(&mut self) {}
}

#[test]
fn every_part_stays_within_its_target() {
    at_most("agent, a task of six calls", 8.0, || {
        let mut tools = Registry::new(vec![Box::new(Calculator)]).unwrap();
        let mut model = Caller(0, None);
        let mut agent = Agent::new();
        agent
            .start("add", Caps::NONE, Budget::default(), None)
            .unwrap();
        let ended = (0..10_000).any(|now| agent.turn(now, &mut model, &mut tools) == Turn::Ended);
        assert!(ended && model.0 >= 7);
    });
    let source = longest();
    at_most("compiler, the longest app that comes along", 16.0, || {
        applang::compile(source).unwrap();
    });
    // The files are the medium's, not the manager's.
    let mut files = MemStore::default();
    {
        let mut m = at_most("app manager, started", 8.0, || {
            Manager::start(&mut files, app_host::manager::Config::default()).unwrap()
        });
        for (_, source, _) in app_host::builtin::APPS {
            m.install_new(source, Origin::Fixture, "", common::ALL)
                .unwrap();
        }
    }
    let mut m = at_most("app manager, with the apps that come along", 8.0, || {
        Manager::start(&mut files, app_host::manager::Config::default()).unwrap()
    });
    let ids: Vec<_> = m.list().iter().map(|m| m.id.clone()).collect();
    for id in &ids {
        at_most(&format!("app {} open", id.as_str()), 32.0, || {
            m.open(id).unwrap();
            settle(&mut m);
        });
    }
    let slow = m
        .install_new(SLOW, Origin::Fixture, "", common::ALL)
        .unwrap()
        .id;
    at_most("evolution, one session on a slow app", 16.0, || {
        let mut session = Evolution::new(slow, Objective::Latency, Policy::Suggest);
        assert!(session.start(true));
        let mut rules = Rules::default();
        for now in 0..100_000u64 {
            let stage = session.step(&mut m, &mut rules, now * 1_000_000).stage;
            if matches!(stage, Stage::Finished | Stage::Waiting) {
                return;
            }
        }
        panic!("no end");
    });
    at_most("experience, loaded", 32.0, || Experience::load(m.files()));
}

fn settle(m: &mut Manager<'_>) {
    let mut clock = common::Clock::default();
    clock.settle(m);
}

mod common;
