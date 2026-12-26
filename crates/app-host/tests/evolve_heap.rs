//! A hundred cycles of the engine leave no more on the heap or in the store
//! than the first records did. Alone in its file: the count is of the process.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use app_host::evolve::{Evolution, Policy, Script, Stage, KEPT};
use app_host::manager::Manager;
use app_host::score::Objective;
use common::*;
use persist::RamStore;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: passes every request on to the system allocator unchanged and only
// counts the sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the pointer came from `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn a_hundred_cycles_do_not_grow() {
    let slow = include_str!("apps/slow.tap");
    let fast = slow.replace(
        "    for i in range(50):\n        total += weight()",
        "    w = weight()\n    for i in range(50):\n        total += w",
    );
    let mut files = RamStore::new(32 << 20);
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, slow);
    let count = |m: &mut Manager<'_>| {
        ["evolve", "experience"]
            .iter()
            .map(|d| m.files().list(d).map_or(0, |e| e.len()))
            .sum::<usize>()
    };
    let mut warm = (0, 0);
    for n in 0..100u32 {
        // Every other one is good.
        let candidate = if n % 2 == 0 {
            fast.clone()
        } else {
            slow.replace("total += weight()", "total += 1")
        };
        let mut e = Evolution::new(id.clone(), Objective::Instructions, Policy::Evaluate);
        assert!(e.start(true));
        let mut p = Script::of([candidate]);
        for turn in 0..50 {
            e.step(&mut m, &mut p, turn);
        }
        assert_eq!(e.progress().stage, Stage::Finished);
        drop((e, p));
        if n as usize == KEPT + 15 {
            warm = (LIVE.load(Ordering::Relaxed), count(&mut m));
        }
    }
    assert_eq!(count(&mut m), warm.1);
    let now = LIVE.load(Ordering::Relaxed);
    assert!(now <= warm.0 + 4096, "{} -> {now}", warm.0);
}
